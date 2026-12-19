import torch
import LoT_Implementation.src.flow as flow

from LoT_Implementation.src.config import Config
from LoT_Implementation.src.data import CanvasSampler
from LoT_Implementation.src.model import BaselineDiT
from LoT_Implementation.src.utils import pick_device

cfg, device = Config(), pick_device()
model = BaselineDiT(cfg).to(device)
opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
b = CanvasSampler(cfg).sample_batch(16)
x0, y = b["image"].to(device), b["label"].to(device)

print(model(x0, torch.rand(16, device=device), y).shape) # expect [16, 1, 64, 64]
for step in range(200):
    eps = torch.randn_like(x0); t = flow.sample_t(16, device)
    loss = (model(flow.add_noise(x0, eps, t), t, y) - flow.velocity_target(x0, eps)).pow(2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 50 == 0: print(step, loss.item())