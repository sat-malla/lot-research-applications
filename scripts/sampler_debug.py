import torch
import LoT_Implementation.src.flow as flow
from LoT_Implementation.src.data import CanvasSampler
from LoT_Implementation.src.train import load_checkpoint
from LoT_Implementation.src.utils import pick_device, save_image_grid

device = pick_device()
model, _, _, cfg = load_checkpoint("results/baseline.pt", "baseline", device)
model.eval()

# ---- Part A: are positions used? ----
print("pos:", tuple(model.pos.shape), "std", model.pos.std().item(),
      "unique rows", model.pos.unique(dim=0).shape[0], "(should be 256)")

g = torch.Generator().manual_seed(0)
b = CanvasSampler(cfg, train=False).sample_batch(256, generator=g)
x0, y = b["image"].to(device), b["label"].to(device)
eps = torch.randn(x0.shape, generator=g).to(device)

def val_mse(t_val):
    t = torch.full((len(x0),), t_val, device=device)
    with torch.no_grad():
        u_hat = model(flow.add_noise(x0, eps, t), t, y)
    return (u_hat - flow.velocity_target(x0, eps)).pow(2).mean().item()

saved = model.pos.clone()
print("t     real_pos   zeroed_pos")
for tv in (0.1, 0.3, 0.5, 0.7, 0.9):
    real = val_mse(tv)
    model.pos.zero_()
    zeroed = val_mse(tv)
    model.pos.copy_(saved)
    print(f"{tv:.1f}   {real:.4f}     {zeroed:.4f}")

# ---- Part B: where does the digit form during sampling? ----
labels = torch.arange(10).to(device)
z = torch.randn(10, 1, 64, 64, generator=torch.Generator().manual_seed(0)).to(device)
steps, rows = 50, []
ts = torch.linspace(1, 0, steps + 1)
with torch.no_grad():
    for i in range(steps):
        t_cur, t_next = ts[i].item(), ts[i + 1].item()
        u = model(z, torch.full((10,), t_cur, device=device), labels)
        if i in (0, 10, 20, 30, 40, 49):
            rows.append(z - t_cur * u)
        z = z + (t_next - t_cur) * u
rows.append(z)
save_image_grid(torch.cat(rows), "results/trajectory.png", nrow=10)