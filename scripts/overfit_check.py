import torch
import LoT_Implementation.src.flow as flow
from LoT_Implementation.src.config import Config
from LoT_Implementation.src.data import CanvasSampler
from LoT_Implementation.src.model import BaselineDiT
from LoT_Implementation.src.utils import pick_device, save_image_grid

device = pick_device()
torch.manual_seed(0)
cfg = Config()
b = CanvasSampler(cfg, train=True).sample_batch(16)
x0, y = b["image"].to(device), b["label"].to(device)

model = BaselineDiT(cfg).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
for step in range(3000):
    eps = torch.randn_like(x0)
    t = flow.sample_t(16, device)
    loss = (model(flow.add_noise(x0, eps, t), t, y) - flow.velocity_target(x0, eps)).pow(2).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 500 == 0: 
        print(step, loss.item())

model.eval()
z = torch.randn_like(x0)
ts = torch.linspace(1, 0, 101)
with torch.no_grad():
    for i in range(100):
        t = torch.full((16,), ts[i].item(), device=device)
        z = z + (ts[i + 1] - ts[i]).item() * model(z, t, y)
save_image_grid(torch.cat([x0, z]), "results/overfit_check.png", nrow=16)