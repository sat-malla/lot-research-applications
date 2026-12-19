# Denoise check for baseline
import torch
import LoT_Implementation.src.flow as flow
from LoT_Implementation.src.data import CanvasSampler
from LoT_Implementation.src.train import load_checkpoint
from LoT_Implementation.src.utils import pick_device, save_image_grid

device = pick_device()
model, _, _, cfg = load_checkpoint("results/baseline.pt", "baseline", device)
model.eval()
b = CanvasSampler(cfg, train=False).sample_batch(10)
x0, y = b["image"].to(device), b["label"].to(device)
eps = torch.randn(x0.shape, generator=torch.Generator().manual_seed(0)).to(device)

rows = [x0]
with torch.no_grad():
    for tv in (0.2, 0.5, 0.8):
        t = torch.full((10,), tv, device=device)
        x_t = flow.add_noise(x0, eps, t)
        rows += [x_t, flow.x0_from_velocity(x_t, model(x_t, t, y), t)]

save_image_grid(torch.cat(rows), "results/denoise_check.png", nrow=10)

