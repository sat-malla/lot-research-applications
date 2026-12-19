import pytest
import torch
import LoT_Implementation.src.layout as L
from LoT_Implementation.src.config import Config
from LoT_Implementation.src.layout import Layout, Rect

def rect_covering(layout: Layout, r: int, c: int):
    for rc in layout.rects:
        if rc.r <= r < rc.r + rc.h and rc.c <= c < rc.c + rc.w:
            return rc
    raise AssertionError(f"cell ({r}, {c}) is not convered.")

def test_uniform_layout_is_valid():
    cfg = Config()
    lay = L.uniform_layout(cfg.grid)
    L.validate_layout(lay, cfg.allowed_extents)
    assert lay.num_tokens == cfg.grid ** 2
    assert lay.budget == pytest.approx(1.0)
    assert lay.compression == pytest.approx(1.0)

def test_validator_rejects_bad_layouts():
    cfg = Config()
    g = cfg.grid
    base = L.uniform_layout(g).rects

    overlap = Layout(g, base + [Rect(0, 0, 1, 1)])
    gap = Layout(g, base[1:])
    outside = Layout(g, base + [Rect(g, 0, 1, 1)])
    for bad in (overlap, gap, outside):
        with pytest.raises(ValueError):
            L.validate_layout(bad, cfg.allowed_extents)

    tall = Layout(4, [Rect(r, c, 1, 2) for r in range(4) for c in (0, 2)])
    L.validate_layout(tall, ((1, 1), (1, 2)))
    with pytest.raises(ValueError):
        L.validate_layout(tall, ((1, 1), (2, 2)))

def test_cells_from_boxes_and_masks():
    cfg = Config()
    g = cfg.grid

    cells = L.cells_from_boxes(torch.tensor([[4, 8, 8, 16]]), cfg)
    assert cells.shape == (g, g)
    assert cells.sum().item() == 2
    assert cells[1, 2] and cells[1, 3]

    cells = L.cells_from_boxes(torch.tensor([[0, 0, 4, 4], [60, 60, 64, 64]]), cfg)
    assert cells.sum().item() == 2
    assert cells[0, 0] and cells[g - 1, g - 1]

    masks = torch.zeros(1, cfg.canvas_size, cfg.canvas_size, dtype=torch.bool)
    masks[0, 5, 9] = True
    cells = L.cells_from_masks(masks, cfg)
    assert cells.sum().item() == 1
    assert cells[1, 2]

def test_extent_map_finer_level_wins():
    cfg = Config()
    g = cfg.grid
    a = torch.zeros(g, g, dtype=torch.bool)
    a[0:4, 0:4] = True
    b = torch.zeros(g, g, dtype=torch.bool)
    b[2:6, 2:6] = True

    emap = L.extent_map_from_regions([a, b], [1, 2], 0, cfg)
    assert emap.shape == (g, g)
    assert emap[0, 0].item() == 2
    assert emap[2, 2].item() == 1
    assert emap[5, 5].item() == 1
    assert emap[10, 10].item() == 4

def test_tile_from_extent_map_valid_and_respects_extents():
    torch.manual_seed(0)
    cfg = Config()
    g = cfg.grid
    choices = torch.tensor([1, 2, 4])

    for _ in range(200):
        emap = choices[torch.randint(0, 3, (g, g))]
        lay = L.tile_from_extent_map(emap, cfg)
        L.validate_layout(lay, cfg.allowed_extents)
        for rc in lay.rects:
            assert rc.h == rc.w
            assert emap[rc.r:rc.r + rc.h, rc.c:rc.c + rc.w].min().item() >= rc.h

    all4 = L.tile_from_extent_map(torch.full((g, g), 4, dtype=torch.long), cfg)
    assert all4.num_tokens == (g // 4) ** 2
    assert all(rc.h == 4 for rc in all4.rects)

    all1 = L.tile_from_extent_map(torch.ones(g, g, dtype=torch.long), cfg)
    assert all1.num_tokens == g * g

def test_tile_from_detail_map_quadtree():
    torch.manual_seed(0)
    cfg = Config()
    g, th = cfg.grid, cfg.detail_thresholds

    assert L.tile_from_detail_map(torch.zeros(g, g), th, cfg).num_tokens == (g // 4) ** 2
    assert L.tile_from_detail_map(torch.ones(g, g), th, cfg).num_tokens == g * g

    hot = torch.zeros(g, g)
    hot[5, 6] = 1.0
    lay = L.tile_from_detail_map(hot, th, cfg)
    L.validate_layout(lay, cfg.allowed_extents)
    assert lay.num_tokens == (g // 4) ** 2 - 1 + 7
    assert Rect(5, 6, 1, 1) in lay.rects
    assert Rect(4, 4, 2, 2) in lay.rects
    assert Rect(6, 6, 2, 2) in lay.rects
    assert Rect(4, 6, 2, 2) not in lay.rects

    for _ in range(100):
        L.validate_layout(L.tile_from_detail_map(torch.rand(g, g), th, cfg), cfg.allowed_extents)

    scores = torch.rand(g, g)
    counts = []
    for gain in [0.0, 0.5, 1.0, 2.0, 4.0]:
        d = L.detail_map_from_scores(scores, cfg.smooth_sigma, gain)
        counts.append(L.tile_from_detail_map(d, th, cfg).num_tokens)
    assert counts == sorted(counts), counts

def test_blur_radius_field():
    torch.manual_seed(0)
    depth = 1.0 + 9.0 * torch.rand(64, 64)
    focal, r_target = 3.0, 8.0
    depth[10, 10] = focal

    r = L.blur_radius_field(depth, focal, r_target)
    assert r.shape == depth.shape
    assert (r >= 0).all()
    assert r[10, 10].item() == pytest.approx(0.0, abs=1e-6)
    assert torch.quantile(r.flatten(), 0.95).item() == pytest.approx(r_target, rel=1e-3)

    flat = torch.full((64, 64), focal)
    r0 = L.blur_radius_field(flat, focal, r_target)
    assert torch.isfinite(r0).all()
    assert torch.allclose(r0, torch.zeros_like(r0))

def test_budget_search_hits_target():
    cfg = Config()
    g = cfg.grid
    ramp = torch.linspace(0, 1, g)
    scores = (ramp[:, None] + ramp[None, :]) / 2

    def make(gain):
        d = L.detail_map_from_scores(scores, cfg.smooth_sigma, gain)
        return L.tile_from_detail_map(d, cfg.detail_thresholds, cfg)

    tol = 0.1
    for target in [0.25, 0.5, 0.75]:
        lay = L.budget_search(make, target, lo=0.0, hi=8.0, increasing=True)
        assert abs(lay.budget - target) <= tol, (target, lay.budget)

def test_depth_dial_direction():
    cfg = Config()
    size = cfg.canvas_size

    def layout_for(depth, focal, r_target):
        radius = L.blur_radius_field(depth, focal, r_target)
        return L.tile_from_extent_map(L.extent_map_from_blur(radius, cfg), cfg)

    depth = torch.full((size, size), 8.0)
    depth[24:40, 24:40] = 2.0
    counts = [layout_for(depth, 2.0, r).num_tokens for r in [0.0, 2.0, 4.0, 8.0, 16.0, 32.0]]
    assert all(b <= a for a, b in zip(counts, counts[1:])), counts   # bigger r_target never adds tokens
    assert counts[-1] < counts[0]

    depth = torch.full((size, size), 8.0)
    depth[20:24, 20:24] = 2.
    lay = layout_for(depth, 2.0, 32.0)
    rc = rect_covering(lay, 5, 5)
    assert (rc.h, rc.w) == (1, 1)
    assert rect_covering(lay, 12, 12).h >= 2  


