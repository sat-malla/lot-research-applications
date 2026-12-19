import os
import polars as pl
import seaborn as sns
import matplotlib.pyplot as plt

os.makedirs("results/figures", exist_ok=True)
sns.set_theme(style="whitegrid")

df = pl.read_csv("results/budget_sweep.csv")

agg = (
    df.group_by(["mode", "target_budget"])
      .agg(pl.col("actual_budget").mean(),
           pl.col("class_acc").mean().alias("acc"),
           pl.col("seconds").mean().alias("sec"))
      .sort(["mode", "actual_budget"])
      .to_pandas()
)
raw = df.to_pandas()

for y_agg, y_raw, ylabel, fname in [
    ("acc", "class_acc", "digit accuracy (classifier)", "accuracy_vs_budget.png"),
    ("sec", "seconds", "seconds per generation", "seconds_vs_budget.png"),
]:
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    sns.lineplot(data=agg, x="actual_budget", y=y_agg, hue="mode", marker="o", ax=ax)
    sns.scatterplot(data=raw, x="actual_budget", y=y_raw, hue="mode", alpha=0.3, legend=False, ax=ax)
    ax.set_xlabel("fraction of full tokens (actual)")
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    fig.savefig(f"results/figures/{fname}", dpi=150)
    plt.close(fig)