import torch

def coarsen_and_restore(img, layout, cfg):
    out = torch.empty_like(img)
    p = cfg.patch
    for rc in layout.rects:
        r0, r1 = rc.r * p, (rc.r + rc.h) * p
        c0, c1 = rc.c * p, (rc.c + rc.w) * p
        out[:, r0:r1, c0:c1] = img[:, r0:r1, c0:c1].mean()
    return out

def psnr(a, b):
    mse = ((a - b) ** 2).mean()
    return (10 * torch.log10(4.0 / mse)).item()