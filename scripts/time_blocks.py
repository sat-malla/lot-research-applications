import os
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from LoT_Implementation.src.config import Config
from LoT_Implementation.src.model import DiTBlock
from LoT_Implementation.src.utils import Timer, pick_device

os.makedirs("results/figures", exist_ok=True)
sns.set_theme(style="whitegrid")

cfg = Config(canvas_size=32, digit_size=28, min_region=32, max_region=32)
device = pick_device()
blocks = torch.nn.ModuleList(
    [DiTBlock(cfg.width, cfg.heads, cfg.mlp_ratio) for _ in range(cfg.depth)]
).to(device).eval()

B = 64
token_counts = [16, 28, 52, 64]
runs = 50
results = []

with torch.no_grad():
    for N in token_counts:
        x = torch.randn(B, N, cfg.width, device=device)
        c = torch.randn(B, cfg.width, device=device)
        for _ in range(10):
            h = x
            for blk in blocks:
                h = blk(h, c)
        with Timer() as t:
            for _ in range(runs):
                h = x
                for blk in blocks:
                    h = blk(h, c)
        ms = t.elapsed / runs * 1000
        results.append((N, ms))
        print(f"N={N:3d}: {ms:.2f} ms per pass through the blocks")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.plot([n for n, _ in results], [m for _, m in results], marker="o")
ax.set_xlabel("number of tokens (N)")
ax.set_ylabel("ms per pass through the transformer blocks")
fig.tight_layout()
fig.savefig("results/figures/block_time_vs_tokens.png", dpi=150)