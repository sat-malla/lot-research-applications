import os
import polars as pl
import seaborn as sns
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)
sns.set_theme(style="whitegrid")

df = pl.read_csv("results/budget_sweep.csv")

base_flops = df.filter(pl.col("mode") == "baseline")["flops"].mean()
df = df.with_columns((pl.col("flops") / base_flops).alias("rel_compute"))

agg = (
    df.group_by(["mode", "target_budget"])
      .agg(pl.col("rel_compute").mean(),
           pl.col("class_acc").mean().alias("acc"))
      .sort(["mode", "rel_compute"])
      .to_pandas()
)
raw = df.to_pandas()

fig, ax = plt.subplots(figsize=(6.5, 4.5))
sns.lineplot(data=agg, x="rel_compute", y="acc", hue="mode", marker="o", ax=ax)
sns.scatterplot(data=raw, x="rel_compute", y="class_acc", hue="mode", alpha=0.3, legend=False, ax=ax)
ax.set_xlabel("transformer compute per forward pass (1.0 = baseline)")
ax.set_ylabel("digit accuracy (classifier)")
fig.tight_layout()
fig.savefig("results/figures/accuracy_vs_compute.png", dpi=150)
plt.close(fig)