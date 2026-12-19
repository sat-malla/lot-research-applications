"""
Multi-size tokenization

A linear map of its region's dense pixels ->
One linear head per extent w/ asymmetric velocity for all cells in rectangle

"""
import math
import torch
import torch.nn as nn
from LoT_Implementation.src.config import Config
from LoT_Implementation.src.layout import Layout, Rect

def patchify_rect(x: torch.Tensor, rect: Rect, patch: int) -> torch.Tensor:
    """
    Extract one rectangle's pixels and flatten them.
    """
    r0 = rect.r * patch
    r1 = (rect.r + rect.h) * patch
    c0 = rect.c * patch
    c1 = (rect.c + rect.w) * patch

    crop = x[:, :, r0:r1, c0:c1]
    return crop.flatten(1)

def place_rect(canvas: torch.Tensor, flat: torch.Tensor, rect: Rect, patch: int) -> None:
    """
    Inverse of patchify_rect. Write `flat` ([B, D_e]) INTO canvas
    """
    B, C = canvas.shape[0], canvas.shape[1]
    r0 = rect.r * patch
    r1 = (rect.r + rect.h) * patch
    c0 = rect.c * patch
    c1 = (rect.c + rect.w) * patch

    crop = flat.reshape(B, C, r1-r0, c1-c0)
    canvas[:, :, r0:r1, c0:c1] = crop
 
def group_order(layout: Layout, allowed_extents) -> list:
    """Indices of layout.rects grouped by extent, in allowed_extents order. Given."""
    order = []
    for ext in allowed_extents:
        order.extend(i for i, rc in enumerate(layout.rects) if (rc.h, rc.w) == tuple(ext))
    assert len(order) == layout.num_tokens, "layout contains a rect with a disallowed extent"
    return order
 
def rect_center(rect: Rect) -> tuple:
    return (rect.r + (rect.h - 1) / 2, rect.c + (rect.w - 1) / 2)
 
def sincos_pos_embed_2d(coords, width):
    assert width % 4 == 0
    def embed_1d(positions, dim):
        n_freqs = dim / 2
        exponents = torch.arange(n_freqs, device=positions.device, dtype=positions.dtype) / n_freqs
        freqs = 1.0 / (10000 ** exponents)
        angles = positions[:, None] * freqs[None, :]
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)

    row_part = embed_1d(coords[:, 0], width / 2)
    col_part = embed_1d(coords[:, 1], width / 2)
    return torch.concat([row_part, col_part], dim=1)
 
def shape_features(extent: tuple) -> torch.Tensor:
    """
    The paper's patch-shape features (Eq. 11):
    """
    h, w = extent
    return torch.tensor(
        [math.log2(h), math.log2(w), math.log2(h*w), math.log2(h / w)],
        dtype=torch.float32
    )
 
class ShapeMLP(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.embed1 = nn.Linear(4, width)
        self.act = nn.SiLU()
        self.embed2 = nn.Linear(width, width)

        nn.init.zeros_(self.embed2.weight)
        nn.init.zeros_(self.embed2.bias)
 
    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.embed2(self.act(self.embed1(feats)))
 
class ExtentTokenizer(nn.Module):
    """
    Dense image -> token sequence, with per-extent input heads, patch-shape conditioning,
    and finest-grid positions.
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.proj = nn.ModuleDict()
        for (h, w) in cfg.allowed_extents:
            D_e = cfg.channels * (h * cfg.patch) * (w * cfg.patch)
            self.proj[f"{h}x{w}"] = nn.Linear(D_e, cfg.width)
        self.shape_mlp = ShapeMLP(cfg.width)
        self.cfg = cfg
 
    def forward(self, x: torch.Tensor, layout: Layout):
        order = group_order(layout, self.cfg.allowed_extents)
        order = [layout.rects[i] for i in order]
        dev = x.device

        tokens = []
        for rect in order:
            flat = patchify_rect(x, rect, self.cfg.patch)
            token = self.proj[f"{rect.h}x{rect.w}"](flat)
            feats = shape_features((rect.h, rect.w)).to(dev)
            token += self.shape_mlp(feats)
            center = rect_center(rect)
            coords = torch.tensor([center], dtype=torch.float32, device=dev)
            token += sincos_pos_embed_2d(coords, self.cfg.width)

            tokens.append(token)

        tokens = torch.stack(tokens, dim=1)
        return tokens, order
 
class ExtentHeads(nn.Module):
    """
    Token sequence -> dense output, with a separate output head per extent (Eq. 10).
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm = nn.LayerNorm(cfg.width, elementwise_affine=False)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cfg.width, 2 * cfg.width))
        self.proj = nn.ModuleDict()
        for (h, w) in cfg.allowed_extents:
            D_e = cfg.channels * (h * cfg.patch) * (w * cfg.patch)
            self.proj[f"{h}x{w}"] = nn.Linear(cfg.width, D_e)
        self.cfg = cfg
 
    def forward(self, tokens: torch.Tensor, c: torch.Tensor, layout: Layout, order: list, out_shape):
        shift, scale = self.adaLN(c).chunk(2, dim=1)
        t = self.norm(tokens)
        t = t * (1 + scale[:, None, :]) + shift[:, None, :]
        canvas = torch.zeros(out_shape, device=tokens.device, dtype=tokens.dtype)
        for i, rect in enumerate(order):
            flat = self.proj[f"{rect.h}x{rect.w}"](t[:, i])
            place_rect(canvas, flat, rect, self.cfg.patch)

        return canvas




