import time
import torch
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from torchvision.utils import make_grid

import LoT_Implementation.src.layout as L
from LoT_Implementation.src.budget_sweep import layout_for_region, sample_images
from LoT_Implementation.src.train import load_checkpoint
from LoT_Implementation.src.utils import pick_device

device = pick_device()
MODES = ("baseline", "lot_asym", "lot_direct")
M = {}
for mode in MODES:
    model, bases, scales, cfg = load_checkpoint(f"results/{mode}.pt", mode, device)
    M[mode] = (model.eval(), bases, scales)
region = (0, 0, cfg.canvas_size, cfg.canvas_size)

reachable = {cfg.grid ** 2: L.uniform_layout(cfg.grid)}
for target in [i / 40 for i in range(10, 41)]:
    lay = layout_for_region(region, cfg, target)
    reachable.setdefault(lay.num_tokens, lay)
layouts = [reachable[n] for n in sorted(reachable)]
print("layouts available:", [l.num_tokens for l in layouts])

fig, axes = plt.subplots(1, 3, figsize=(13, 5.5))
plt.subplots_adjust(bottom=0.28)
s_digit = Slider(plt.axes([0.15, 0.17, 0.7, 0.03]), "digit", 0, 9, valinit=3, valstep=1)
s_level = Slider(plt.axes([0.15, 0.12, 0.7, 0.03]), "tokens", 0, len(layouts) - 1,
                 valinit=len(layouts) // 2, valstep=1)
s_seed = Slider(plt.axes([0.15, 0.07, 0.7, 0.03]), "seed", 0, 50, valinit=0, valstep=1)
button = Button(plt.axes([0.42, 0.01, 0.16, 0.045]), "Generate")
status = fig.text(0.5, 0.96, "ready: set the sliders, then click Generate", ha="center")

def show_tokens(val):
    s_level.valtext.set_text(f"{layouts[int(val)].num_tokens} tokens")
    fig.canvas.draw_idle()

s_level.on_changed(show_tokens)
show_tokens(s_level.val)

cache = {}

def update(_=None):
    digit, seed, lvl = int(s_digit.val), int(s_seed.val), int(s_level.val)
    status.set_text("generating... (a few seconds, the window may freeze)")
    fig.canvas.draw()
    fig.canvas.flush_events()
    t0 = time.time()
    lay_lot = layouts[lvl]
    labels = torch.full((4,), digit, device=device)
    for ax, mode in zip(axes, MODES):
        key = (mode, digit, -1 if mode == "baseline" else lvl, seed)
        if key not in cache:
            model, bases, scales = M[mode]
            lay = L.uniform_layout(cfg.grid) if mode == "baseline" else lay_lot
            g = torch.Generator(device=device).manual_seed(seed)
            imgs = sample_images(mode, model, bases, scales, cfg, lay, labels, device, gen=g)
            cache[key] = (imgs.clamp(-1, 1).cpu(), lay.num_tokens, lay.budget)
        imgs, n_tok, bud = cache[key]
        grid = make_grid((imgs + 1) / 2, nrow=2)
        ax.clear()
        ax.imshow(grid[0], cmap="gray")
        ax.axis("off")
        ax.set_title(f"{mode}\n{n_tok} tokens ({bud:.0%})")
    status.set_text(f"done in {time.time() - t0:.1f}s")
    fig.canvas.draw_idle()

button.on_clicked(update)
plt.show()