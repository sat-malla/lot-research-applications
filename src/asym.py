"""
Patch-wise asymmetric flow
"""
import torch
import torch.nn.functional as F

from LoT_Implementation.src.config import Config
from LoT_Implementation.src.layout import Layout, Rect
from LoT_Implementation.src.tokens import patchify_rect, place_rect

def region_pairs(sampler, extent: tuple, cfg: Config, n: int):
    h, w = extent
    p = cfg.patch
    grid = cfg.grid
    xs, zs = [], []
    count = 0

    while count < n:
        batch = sampler.sample_batch(cfg.batch_size)
        imgs = batch["image"]
        for img in imgs:
            if count >= n:
                break
            r = int(torch.randint(0, grid // h, (1,))) * h
            c = int(torch.randint(0, grid // w, (1,))) * w
            img = img[None]

            x = patchify_rect(img, Rect(r, c, h, w), p)
            crop = img[:, :, r*p:(r+h)*p, c*p:(c+w)*p]
            z = F.avg_pool2d(crop, kernel_size=(h, w)).flatten(1)
            xs.append(x)
            zs.append(z)
            count += 1

    return torch.cat(xs, dim=0), torch.cat(zs, dim=0)

def fit_procrustes_basis(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    M = x.double().T @ z.double()
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    A = U @ Vh
    return A.to(x.dtype)
 
def random_semi_orthonormal(D_e: int, D: int, generator=None) -> torch.Tensor:
    G = torch.randn(D_e, D, generator=generator)
    Q, _ = torch.linalg.qr(G, mode="reduced")
    return Q
 
def fit_scale(A: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> float:
    proj = x @ A
    rms_proj = proj.pow(2).sum(dim=1).mean().sqrt()
    rms_z = z.pow(2).sum(dim=1).mean().sqrt()
    return (rms_proj / rms_z.clamp_min(1e-8)).item()

def build_bases(sampler, cfg: Config, kind: str = "procrustes", n: int = 20000):
    D = cfg.patch_dim((1, 1))
    bases, scales = {}, {}

    for (h, w) in cfg.allowed_extents:
        x, z = region_pairs(sampler, (h, w), cfg, n)
        if kind == "procrustes":
            A = fit_procrustes_basis(x, z)
            if (h, w) == (1, 1):
                A = torch.eye(D)
        elif kind == "random":
            A = random_semi_orthonormal(x.shape[1], D)
        else:
            raise ValueError(f"Unknown Kind: {kind}")

        bases[(h, w)] = A
        scales[(h, w)] = 1.0 if (h, w) == (1, 1) else fit_scale(A, x, z)

    return bases, scales

def scale_map(layout: Layout, scales: dict, cfg: Config, device) -> torch.Tensor:
    p = cfg.patch
    s = torch.ones(1, 1, cfg.canvas_size, cfg.canvas_size, device=device)
    for rect in layout.rects:
        s[:, :, rect.r * p:(rect.r + rect.h) * p, rect.c * p:(rect.c + rect.w) * p] = scales[(rect.h, rect.w)]
    return s

def asym_target(eps: torch.Tensor, y0: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    return (eps @ A) @ A.T - y0
 
def recover_patch(u_a: torch.Tensor, y_t: torch.Tensor, t: torch.Tensor, A: torch.Tensor, clamp: float = 1e-6) -> torch.Tensor:
    sigma = t.clamp_min(clamp)[:, None]
    v = y_t + u_a
    Pu = (u_a @ A) @ A.T
    Pv = (v @ A) @ A.T
    return Pu + (v - Pv) / sigma
 
def recover_dense(u_a_dense: torch.Tensor, y_t: torch.Tensor, t: torch.Tensor, layout: Layout, bases: dict, cfg: Config) -> torch.Tensor:
    p = cfg.patch
    out = torch.zeros_like(u_a_dense)

    for rect in layout.rects:
        A = bases[(rect.h, rect.w)].to(device=u_a_dense.device, dtype=u_a_dense.dtype)
        u_a = patchify_rect(u_a_dense, rect, p)
        y = patchify_rect(y_t, rect, p)
        place_rect(out, recover_patch(u_a, y, t, A), rect, p)

    return out



