"""
LoT layout - partitions grid into rectangles as individual tokens
"""
from dataclasses import dataclass
from typing import NamedTuple
from LoT_Implementation.src.config import Config
from LoT_Implementation.src.data import CanvasSampler

import torch
import torch.nn.functional as F
import warnings
import os
import matplotlib.pyplot as plt

K_QUARTER = 2.13

class Rect(NamedTuple):
    r: int
    c: int
    h: int
    w: int

@dataclass
class Layout:
    grid: int
    rects: list

    @property
    def num_tokens(self): return len(self.rects)

    @property
    def budget(self): return self.num_tokens / (self.grid * self.grid)

    @property
    def compression(self): return (self.grid * self.grid) / self.num_tokens

    def extents(self): return {(rc.h, rc.w) for rc in self.rects}

def uniform_layout(grid):
    return Layout(grid, [Rect(r, c, 1, 1) for r in range(grid) for c in range(grid)])

def validate_layout(layout: Layout, allowed_extents) -> None:
    grid = layout.grid
    allowed = set(allowed_extents)
    coverage = torch.zeros(grid, grid, dtype=torch.int64)

    for rect in layout.rects:
        r, c, h, w = rect.r, rect.c, rect.h, rect.w

        if (h, w) not in allowed:
            raise ValueError(f"rect {rect} has extent {(h, w)}, not in allowed_extents")
        if r < 0 or c < 0 or r + h > grid or c + w > grid:
            raise ValueError(f"rect {rect} lies outside the {grid}x{grid} grid")
        coverage[r:r+h, c:c+w] += 1

    overlap = (coverage > 1).nonzero()
    if len(overlap) > 0:
        raise ValueError(f"{len(overlap)} cells are covered more than once, e.g. {overlap[0].tolist()}")
    gaps = (coverage == 0).nonzero()
    if len(gaps) > 0:
        raise ValueError(f"{len(gaps)} cells are not covered, e.g. {gaps[0].tolist()}")
 
# Semantic masks and bounding boxes (A.3, Eq. 19)
def cells_from_boxes(boxes: torch.Tensor, cfg: Config) -> torch.Tensor:
    p = cfg.patch
    grid = cfg.canvas_size // p
    cells = torch.zeros(grid, grid, dtype=torch.bool, device=boxes.device)

    for r0, c0, r1, c1 in boxes.tolist():
        if r1 <= r0 or c1 <= c0:
            continue
        i0 = max(r0 // p, 0)
        i1 = min((r1 + p - 1) // p, grid)
        j0 = max(c0 // p, 0)
        j1 = min((c1 + p - 1) // p, grid)
        cells[i0:i1, j0:j1] = True

    return cells
 
def cells_from_masks(masks: torch.Tensor, cfg: Config) -> torch.Tensor:
    p = cfg.patch
    B, H, W = masks.shape
    grid = H // p

    blocks = masks.reshape(B, grid, p, grid, p)
    return blocks.any(dim=4).any(dim=2).any(dim=0)
 
def extent_map_from_regions(region_cells: list, region_levels: list, bg_level: int,
                            cfg: Config) -> torch.Tensor:
    grid = cfg.canvas_size // cfg.patch
    level = torch.full((grid, grid), bg_level, dtype=torch.long)

    for cells, lvl in zip(region_cells, region_levels):
        level = torch.where(cells, torch.clamp(level, min=lvl), level)

    lookup = torch.tensor([cfg.extent_of_level(l) for l in range(cfg.max_level+1)])
    return lookup[level]
 
def tile_from_extent_map(extent_map: torch.Tensor, cfg: Config) -> Layout:
    """
    Turns a per-cell desired-extent map into a valid lattice-aligned Layout.
    """
    grid = extent_map.shape[0]
    rects = []

    def recurse(r, c, b):
        if b == 1 or extent_map[r:r + b, c:c + b].min().item() >= b:
            rects.append(Rect(r, c, b, b))
            return
        half = b // 2
        for dr in (0, half):
            for dc in (0, half):
                recurse(r + dr, c + dc, half)

    top = cfg.max_extent
    for r in range(0, grid, top):
        for c in range(0, grid, top):
            recurse(r, c, top)

    return Layout(grid=grid, rects=rects)
 
# Custom detail maps, and a simplified texture-variance map  (A.3, Eq. 23)
def detail_map_from_scores(scores: torch.Tensor, smooth_sigma: float, gain: float) -> torch.Tensor:
    """
    Detail field D(q) in [0, 1] on the finest lattice.
    """
    d = scores
    if smooth_sigma > 0:
        radius = max(1, int(round(3 * smooth_sigma)))
        coords = torch.arange(-radius, radius + 1, dtype=d.dtype, device=d.device) # type: ignore
        k1d = torch.exp(-coords ** 2 / (2 * smooth_sigma ** 2))
        k1d = k1d / k1d.sum()
        k2d = (k1d[:, None] * k1d[None, :])[None, None]
        d = F.conv2d(d[None, None], k2d, padding=radius)[0, 0]
    return (d * gain).clamp(0.0, 1.0)
 
def texture_scores(images: torch.Tensor, cfg: Config) -> torch.Tensor:
    """
    Simplified texture-variance scores
    """
    p = cfg.patch
    B, _, H, W = images.shape
    grid = H // p

    cells = (images[:, 0].reshape(B, grid, p, grid, p).permute(0, 1, 3, 2, 4).reshape(B, grid, grid, p * p))
    var = cells.var(dim=-1, unbiased=False)
    score = var.mean(dim=0)
    return score / score.max().clamp_min(1e-8)
 
def tile_from_detail_map(detail: torch.Tensor, thresholds: tuple, cfg: Config) -> Layout:
    """
    LoT Eq. 23 - the lattice-aligned quadtree.
    """
    grid = detail.shape[0]
    rects = []

    def recurse(r, c, b, k):
        if b == 1 or detail[r:r + b, c:c + b].max().item() < thresholds[k]:
            rects.append(Rect(r, c, b, b))
            return
        half = b // 2
        for dr in (0, half):
            for dc in (0, half):
                recurse(r + dr, c + dc, half, k + 1)

    top = cfg.max_extent
    for r in range(0, grid, top):
        for c in range(0, grid, top):
            recurse(r, c, top, 0)

    return Layout(grid=grid, rects=rects)
 
# Depth of field  (A.3, Eq. 21-22)
def blur_radius_field(depth: torch.Tensor, focal_depth: float, r_target: float) -> torch.Tensor:
    inv_diff = (1.0 / depth.clamp_min(1e-6) - 1.0 / focal_depth).abs()
    p95 = torch.quantile(inv_diff.flatten(), 0.95) # for all pixels in depth map
    K = r_target / p95.clamp_min(1e-8)
    return K * inv_diff

def extent_map_from_blur(radius: torch.Tensor, cfg: Config, merge_factor: float = 1.0) -> torch.Tensor:
    p = cfg.patch
    grid = radius.shape[0] // p

    r_min = radius.reshape(grid, p, grid, p).amin(dim=(1, 3)) # min radius in each cell
    raw = (merge_factor * r_min / p).clamp_min(1.0)
    exponent = torch.floor(torch.log2(raw)).long()
    extent = 2 ** exponent
    return extent.clamp(max=cfg.max_extent)

# Stretch: the real VRS rule (non-square tokens) - Yang et al. 2019
def vrs_layout_directional(luminance: torch.Tensor, s: float, a: float, cfg: Config) -> Layout:
    """
    VRS - Variable Rate Shading - similar GPU graphics trick to shade one value per block.
    Can be larger than 1x1 block size
    """
    cells = F.avg_pool2d(luminance[None, None], cfg.patch)[0, 0]
    grid = cells.shape[0]
    top = cfg.max_extent
    rects = []

    def pick_rate(err, tau):
        if err >= tau: return 1
        if K_QUARTER * err < tau: return min(4, top)
        return 2

    for r in range(0, grid, top):
        for c in range(0, grid, top):
            blk = cells[r:r + top, c:c + top]
            tau = s * (blk.mean().item() + a)
            ex = ((blk[:, 1:] - blk[:, :-1]) / 2).pow(2).mean().sqrt().item()
            ey = ((blk[1:, :] - blk[:-1, :]) / 2).pow(2).mean().sqrt().item()
            rx = pick_rate(ex, tau)
            ry = pick_rate(ey, tau)
            for i in range(0, top, ry):
                for j in range(0, top, rx):
                    rects.append(Rect(r + i, c + j, ry, rx))

    return Layout(grid=grid, rects=rects)
 
def budget_search(make_layout, target_budget: float, lo: float, hi: float, iters: int = 20,
                  increasing: bool = True) -> Layout:
    def score(dial):
        layout = make_layout(dial)
        return layout, layout.budget

    lo_layout, b_lo = score(lo)
    hi_layout, b_hi = score(hi)

    best_layout, best_b = min(
        [(lo_layout, b_lo), (hi_layout, b_hi)],
        key=lambda lb: abs(lb[1] - target_budget)
    )

    if (b_hi - b_lo) * (1 if increasing else -1) < 0:
        warnings.warn(f"budget goes {'down' if increasing else 'up'} as the dial rises "
                      f"(b(lo)={b_lo}, b(hi)={b_hi}); check `increasing`")

    # Binary search
    for _ in range(iters):
        mid = (lo + hi) / 2
        layout, b = score(mid)

        if abs(b - target_budget) < abs(best_b - target_budget):
            best_layout, best_b = layout, b
        if b == target_budget:
            break

        too_high = b > target_budget
        if too_high == increasing:
            hi = mid
        else:
            lo = mid

    gap = abs(best_b - target_budget)
    if gap > 0:
        warnings.warn(f"budget_search: closest budget {best_b} vs target {target_budget} (|diff| = {gap})")
    return best_layout

def plot_layout(layout, cfg, image = None, title = None, ax = None):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    size = layout.grid * cfg.patch
    if image is not None:
        ax.imshow(image.squeeze().cpu().numpy(), cmap="gray", vmin=-1, vmax=1, extent=(0, size, size, 0))
    else:
        ax.set_xlim(0, size)
        ax.set_ylim(size, 0)
    for rc in layout.rects:
        ax.add_patch(Rectangle((rc.c * cfg.patch, rc.r * cfg.patch),
                            rc.w * cfg.patch, rc.h * cfg.patch,
                            fill=False, edgecolor="tab:red", linewidth=0.8))
    ax.set_aspect("equal")
    ax.set_title(title or f"{layout.num_tokens} tokens ({layout.compression:.2f}x compression)")
    ax.axis("off")
    return ax

if __name__ == "__main__":
    cfg = Config()
    sampler = CanvasSampler(cfg)
    batch = sampler.sample_batch(16)

    depth = batch["depth"]
    subject = torch.cat([depth[i, r0:r1, c0:c1].flatten() for i, (r0, c0, r1, c1) in enumerate(batch["box"].tolist())])
    focal = subject.median().item()

    box_cells = cells_from_boxes(batch["box"], cfg)
    mask_cells = cells_from_masks(batch["mask"], cfg)
    scores = texture_scores(batch["image"], cfg)

    def from_cells(cells, fg, bg):
        return tile_from_extent_map(extent_map_from_regions([cells], [fg], bg, cfg), cfg)

    def from_gain(g):
        return tile_from_detail_map(detail_map_from_scores(scores, cfg.smooth_sigma, g), cfg.detail_thresholds, cfg)

    def from_blur(r):
        radius = torch.stack([blur_radius_field(d, focal, r) for d in depth]).amin(dim=0)
        return tile_from_extent_map(extent_map_from_blur(radius, cfg), cfg)

    rows = [
        ("box", [(f"fg{fg} bg{bg}", lambda fg=fg, bg=bg: from_cells(box_cells, fg, bg)) for fg, bg in [(2, 0), (2, 1), (1, 0)]]),
        ("mask", [(f"fg{fg} bg{bg}", lambda fg=fg, bg=bg: from_cells(mask_cells, fg, bg)) for fg, bg in [(2, 0), (2, 1), (1, 0)]]),
        ("texture", [(f"gain {g}", lambda g=g: from_gain(g)) for g in (0.5, 2.0, 8.0)]),
        ("depth", [(f"r {r}", lambda r=r: from_blur(r)) for r in (1.0, 3.0, 6.0)]),
    ]

    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 13))
    for i, (name, cols) in enumerate(rows):
        for j, (title, make) in enumerate(cols):
            layout = make()
            validate_layout(layout, cfg.allowed_extents)
            plt.sca(axes[i, j])
            plot_layout(layout, cfg)
            axes[i, j].set_title(f"{name}: {title}\n{len(layout.rects)} tokens", fontsize=9)

    os.makedirs("results", exist_ok=True)
    fig.tight_layout()
    fig.savefig("results/layout_gallery.png", dpi=150)
