import torch
from LoT_Implementation.src.train import load_checkpoint
from LoT_Implementation.src.utils import pick_device, save_image_grid

device = pick_device()
model, _, _, cfg = load_checkpoint("results/baseline.pt", "baseline", device)
model.eval()
labels = torch.arange(10).repeat(2).to(device)

@torch.no_grad()
def reference_sample(steps=100, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(len(labels), 1, 64, 64, generator=g).to(device)
    ts = torch.linspace(1, 0, steps + 1)
    for i in range(steps):
        t_cur, t_next = ts[i].item(), ts[i + 1].item()
        t = torch.full((len(labels),), t_cur, device=device)
        z = z + (t_next - t_cur) * model(z, t, labels)
    return z

save_image_grid(reference_sample(), "results/reference_samples.png", nrow=10)