import torch
import LoT_Implementation.src.layout as L
import LoT_Implementation.src.metrics as metrics
from LoT_Implementation.src.budget_sweep import layout_for_region, sample_images
from LoT_Implementation.src.data import CanvasSampler
from LoT_Implementation.src.train import load_checkpoint
from LoT_Implementation.src.utils import pick_device, save_image_grid

device = pick_device()
mode = "lot_asym"
model, bases, scales, cfg = load_checkpoint(f"results/{mode}.pt", mode, device)
model.eval()
sampler = CanvasSampler(cfg, train=False)
region = sampler.sample_region(torch.Generator().manual_seed(0))

def gen(layout, labels, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    return sample_images(mode, model, bases, scales, cfg, layout, labels, device, gen=g)

labels = torch.tensor([3] * 8, device=device)
rows = []
for budget in [1.0, 0.81, 0.44, 0.25]:
    lay = L.uniform_layout(cfg.grid) if budget == 1.0 else layout_for_region(region, cfg, budget)
    rows.append(gen(lay, labels))
    print(f"budget {budget}: {lay.num_tokens} tokens")
save_image_grid(torch.cat(rows), "results/dial_strip2.png", nrow=8)

classifier = metrics.train_classifier(CanvasSampler(cfg, train=True), cfg, device)

good = layout_for_region((8, 8, 24, 24), cfg, 0.44)
g = good.grid
bad = L.Layout(g, [L.Rect((rc.r + 4) % g, (rc.c + 4) % g, rc.h, rc.w) for rc in good.rects])
L.validate_layout(bad, cfg.allowed_extents)
assert bad.num_tokens == good.num_tokens
print("tokens (same for both):", good.num_tokens)

for seed in range(3):
    labels = torch.randint(0, cfg.num_classes, (128,), generator=torch.Generator().manual_seed(seed)).to(device)
    a = metrics.class_accuracy(classifier, gen(good, labels, seed), labels)
    b = metrics.class_accuracy(classifier, gen(bad, labels, seed), labels)
    print(f"seed {seed}: good layout {a:.3f} | misplaced layout {b:.3f}")