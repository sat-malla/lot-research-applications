import torch
from torchvision import datasets
import math
import torch.nn.functional as F

from LoT_Implementation.src.config import Config

"""
Using MNIST dataset

One layout per batch, each batch gets random pixel region + all digits in that batch are placed inside it.
Batch-level region describes where detail is for every sample.
All four paper's layout sources:
- semantic mask -> the digit's ink mask
- bounding box -> the digit's placement square
- texture variance -> per-cell pixel variance of the image
- depth of field -> a synthetic depth map (digit near, background far)
"""

class CanvasSampler:
    def __init__(self, cfg, train=True):
       # assert cfg.digit_size == 28 # 28x28 digits
        ds = datasets.MNIST(cfg.data_root, train=train, download=True)
        self.digits = ds.data.float() / 255.0
        self.labels = ds.targets
        self.cfg = cfg

        d = cfg.digit_size
        self.digits = F.interpolate(self.digits[:, None], size=(d, d), mode="area")[:, 0]

    def sample_region(self, generator=None):
        P = self.cfg.patch
        n_rows = n_cols = self.cfg.canvas_size // P

        def draw(lo, hi):
            return torch.randint(lo, hi, (1,), generator=generator).item() # unpack to return int

        lo = self.cfg.min_region // P
        hi = min(self.cfg.max_region // P, n_rows)
        
        h = draw(lo, hi + 1)
        w = draw(lo, hi + 1)

        r0 = draw(0, n_rows - h + 1)
        c0 = draw(0, n_cols - w + 1)

        return r0 * P, c0 * P, (r0 + h) * P, (c0 + w) * P

    def sample_batch(self, batch_size, region=None, generator=None):
        if region is None:
            r0, c0, r1, c1 = self.sample_region(generator=generator)
        else:
            r0, c0, r1, c1 = region

        indices = torch.randint(0, len(self.digits), (batch_size,), generator=generator)
        
        image = torch.full((batch_size, 1, self.cfg.canvas_size, self.cfg.canvas_size), -1.0)
        label = torch.zeros(batch_size, dtype=torch.long)
        mask = torch.zeros((batch_size, self.cfg.canvas_size, self.cfg.canvas_size), dtype=torch.bool)
        box = torch.zeros((batch_size, 4), dtype=torch.long)
        depth = torch.linspace(12.0, 4.0, self.cfg.canvas_size).view(1, self.cfg.canvas_size, 1).expand(batch_size, self.cfg.canvas_size, self.cfg.canvas_size).clone()

        for i, idx in enumerate(indices):
            digit = self.digits[idx]
            labels = self.labels[idx]
            r = r0 + torch.randint(0, (r1 - r0) - self.cfg.digit_size + 1, (1,), generator=generator).item()
            c = c0 + torch.randint(0, (c1 - c0) - self.cfg.digit_size + 1, (1,), generator=generator).item()

            mask[i, r:r+self.cfg.digit_size, c:c+self.cfg.digit_size] = digit > 0.1

            digit = digit * 2 - 1

            image[i, 0, r:r+self.cfg.digit_size, c:c+self.cfg.digit_size] = digit
            label[i] = labels
            box[i] = torch.tensor([r, c, r+self.cfg.digit_size, c+self.cfg.digit_size])

            d_obj = 1.5 + 1.5 * torch.rand(1, generator=generator).item() # U[1.5, 3)
            depth[i, r:r+self.cfg.digit_size, c:c+self.cfg.digit_size] = d_obj

        return {
            "image": image,
            "label": label,
            "mask": mask,
            "box": box,
            "depth": depth,
            "region": (r0, c0, r1, c1)
        }

def gaussian_blur(x, sigma):
    if sigma <= 0:
        return x
    C = x.shape[1]
    rad = max(1, int(math.ceil(3 * sigma)))
    coords = torch.arange(-rad, rad + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-coords ** 2 / (2 * sigma ** 2)) # gaussian dist
    k = k / k.sum()
    kh = k.view(1, 1, 1, -1).repeat(C, 1, 1, 1)
    kv = k.view(1, 1, -1, 1).repeat(C, 1, 1, 1)
    x = F.pad(x, (rad, rad, 0, 0), mode="reflect")
    x = F.conv2d(x, kh, groups=C)
    x = F.pad(x, (0, 0, rad, rad), mode="reflect")
    return F.conv2d(x, kv, groups=C)

@torch.no_grad()
def render_bokeh(image, depth, focal_depth, r_target):
    from LoT_Implementation.src.layout import blur_radius_field
    
    B, C, H, W = image.shape
    radius = torch.stack([blur_radius_field(depth[i], focal_depth, r_target) for i in range(B)]) # blur radius per pixel
    r_cap = 2.0 * r_target
    radius = radius.clamp(0.0, r_cap)
    n_levels = int(math.ceil(r_cap)) + 1
    if n_levels < 2:
        return image.clone()

    # pre-blur whole image at each level
    stack = torch.stack([gaussian_blur(image, lvl / 2.0) for lvl in range(n_levels)], dim=-1)
    lo = radius.floor().long().clamp(max=n_levels - 2) # linearly interpolate between two nearest levels
    frac = (radius - lo.to(radius.dtype)).clamp(0.0, 1.0)

    idx_lo = lo[:, None, :, :, None].expand(B, C, H, W, 1)
    a = stack.gather(-1, idx_lo)[..., 0]
    b = stack.gather(-1, idx_lo + 1)[..., 0]
    return (1 - frac[:, None]) * a + frac[:, None] * b

if __name__ == "__main__":
    from LoT_Implementation.src.utils import save_image_grid

    cfg = Config()
    sampler = CanvasSampler(cfg)
    batch = sampler.sample_batch(16)
    print({k: (v.shape if hasattr(v, "shape") else v) for k, v in batch.items()})
    save_image_grid(batch["image"], "results/canvas_check.png", nrow=4)
    



