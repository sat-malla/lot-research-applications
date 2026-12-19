import torch
import matplotlib.pyplot as plt

import LoT_Implementation.src.layout as L
from LoT_Implementation.src.budget_sweep import layout_for_region, sample_images
from LoT_Implementation.src.data import CanvasSampler
from LoT_Implementation.src.train import load_checkpoint
from LoT_Implementation.src.utils import pick_device, save_image_grid

device = pick_device()
labels = torch.arange(10).repeat(2).to(device) # 2 sets of digits 0-9

_, _, _, cfg0 = load_checkpoint("results/lot_direct.pt", "lot_direct", device)
region = CanvasSampler(cfg0, train=False).sample_region(torch.Generator().manual_seed(0))
print("Fine region (r0, c0, r1, c1): ", region)

# 1 baseline, 2 lot_directs, 2 lot_asym runs
runs = [("baseline", 1.0), ("lot_direct", 1.0), ("lot_direct", 0.5), ("lot_asym", 1.0), ("lot_asym", 0.5)]
# runs = [("baseline", 1.0)]

for mode, budget in runs:
    model, bases, scales, cfg = load_checkpoint(f"results/{mode}.pt", mode, device)
    cfg.sample_steps = 100

    # for budget 1.0, every cell is its own token
    if mode == "baseline" or budget == 1.0:
        layout = L.uniform_layout(cfg.grid)
    else:
        layout = layout_for_region(region, cfg, budget) # half the tokens

    gen = torch.Generator(device=device).manual_seed(0)
    imgs = sample_images(mode, model, bases, scales, cfg, layout, labels, device, gen=gen)

    name = f"{mode}_budget{budget}"
    save_image_grid(imgs, f"results/samples_{name}.png", nrow=10)
    print(f"{name}: {layout.num_tokens} tokens ({layout.budget:.0%} of full)")

    if budget < 1.0:
        L.plot_layout(layout, cfg)
        plt.savefig(f"results/layout_{name}.png", dpi=150)
        plt.close()




