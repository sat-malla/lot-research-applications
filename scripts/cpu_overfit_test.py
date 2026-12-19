import sys
import torch
import LoT_Implementation.src.flow as flow
from LoT_Implementation.src.config import Config
from LoT_Implementation.src.data import CanvasSampler
from LoT_Implementation.src.model import BaselineDiT
from LoT_Implementation.src.utils import save_image_grid

device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cpu")   # run once with cpu, once with mps
torch.manual_seed(0)
cfg = Config()
b = CanvasSampler(cfg, train=True).sample_batch(16)
x0, y = b["image"].to(device), b["label"].to(device)

model = BaselineDiT(cfg).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
for step in range(3001):
    eps = torch.randn_like(x0)
    t = flow.sample_t(16, device)
    loss = (model(flow.add_noise(x0, eps, t), t, y) - flow.velocity_target(x0, eps)).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 500 == 0:
        print(device, step, loss.item())

model.eval()
rows = [x0]                                   # row 1: the training images
with torch.no_grad():
    for tv in (0.9, 0.6):                     # rows 2 and 3: one-shot clean guess from noised training images
        t = torch.full((16,), tv, device=device)
        x_t = flow.add_noise(x0, torch.randn_like(x0), t)
        rows.append(flow.x0_from_velocity(x_t, model(x_t, t, y), t))
    z = torch.randn_like(x0)                  # row 4: full sampling from pure noise
    ts = torch.linspace(1, 0, 101)
    for i in range(100):
        t = torch.full((16,), ts[i].item(), device=device)
        z = z + (ts[i + 1] - ts[i]).item() * model(z, t, y)
    rows.append(z)
save_image_grid(torch.cat(rows), f"results/overfit_{device.type}.png", nrow=16)