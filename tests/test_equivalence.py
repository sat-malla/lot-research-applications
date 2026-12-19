"""
Phase 4 tests. Run: pytest tests/test_equivalence.py -v
"""
import pytest
import torch

import LoT_Implementation.src.layout as L
import LoT_Implementation.src.tokens as tokens
from LoT_Implementation.src.config import Config
from LoT_Implementation.src.layout import Rect
from LoT_Implementation.src.model import BaselineDiT, LotDiT

def test_patchify_place_roundtrip():
    torch.manual_seed(0)
    cfg = Config()
    p = cfg.patch
    x = torch.randn(2, cfg.channels, cfg.canvas_size, cfg.canvas_size)

    for rect in [Rect(0, 0, 1, 1), Rect(3, 5, 2, 4), Rect(8, 4, 4, 4)]:
        flat = tokens.patchify_rect(x, rect, p)
        assert flat.shape == (2, cfg.patch_dim((rect.h, rect.w)))

        canvas = torch.zeros_like(x)
        tokens.place_rect(canvas, flat, rect, p)

        expected = torch.zeros_like(x)
        sl = (slice(None), slice(None),
              slice(rect.r * p, (rect.r + rect.h) * p),
              slice(rect.c * p, (rect.c + rect.w) * p))
        expected[sl] = x[sl]
        assert torch.equal(canvas, expected)

def test_rect_center_convention():
    assert tokens.rect_center(Rect(3, 7, 1, 1)) == pytest.approx((3, 7))
    assert tokens.rect_center(Rect(0, 0, 2, 2)) == pytest.approx((0.5, 0.5))
    assert tokens.rect_center(Rect(4, 6, 4, 2)) == pytest.approx((5.5, 6.5))

def test_shape_features_and_zero_init():
    f = lambda e: torch.as_tensor(tokens.shape_features(e), dtype=torch.float32)
    assert torch.allclose(f((1, 1)), torch.zeros(4))
    assert torch.allclose(f((2, 2)), torch.tensor([1.0, 1.0, 2.0, 0.0]))
    assert torch.allclose(f((4, 2)), torch.tensor([2.0, 1.0, 3.0, 1.0]))

    mlp = tokens.ShapeMLP(128)
    out = mlp(torch.randn(5, 4))
    assert out.shape == (5, 128)
    assert torch.equal(out, torch.zeros_like(out))

def test_pos_embed_shapes_and_distinct():
    coords = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [2.5, 3.5]])
    emb = tokens.sincos_pos_embed_2d(coords, 128)
    assert emb.shape == (5, 128)
    for i in range(5):
        for j in range(i + 1, 5):
            assert not torch.allclose(emb[i], emb[j])
    with pytest.raises(AssertionError):
        tokens.sincos_pos_embed_2d(coords, 6)

def test_uniform_layout_equals_baseline():
    torch.manual_seed(0)
    cfg = Config(width=64, depth=2, heads=4)
    base = BaselineDiT(cfg).eval()
    lot = LotDiT(cfg).eval()

    lot.t_embed.load_state_dict(base.t_embed.state_dict())
    lot.y_embed.load_state_dict(base.y_embed.state_dict())
    for lb, bb in zip(lot.blocks, base.blocks):
        lb.load_state_dict(bb.state_dict())

    # ADJUST these three lines to YOUR attribute names inside ExtentTokenizer / ExtentHeads:
    lot.tokenizer.proj["1x1"].load_state_dict(base.embed.state_dict())
    lot.heads.proj["1x1"].load_state_dict(base.layer2.state_dict())
    lot.heads.adaLN.load_state_dict(base.adaLN.state_dict())

    x_t = torch.randn(2, cfg.channels, cfg.canvas_size, cfg.canvas_size)
    t = torch.rand(2)
    y = torch.randint(0, cfg.num_classes, (2,))
    layout = L.uniform_layout(cfg.grid)

    with torch.no_grad():
        out_base = base(x_t, t, y)
        out_lot = lot(x_t, t, y, layout)

    assert out_base.shape == out_lot.shape == x_t.shape
    assert torch.allclose(out_base, out_lot, atol=1e-5), (out_base - out_lot).abs().max().item()

def test_nonuniform_layout_covers_every_pixel(monkeypatch):
    torch.manual_seed(0)
    cfg = Config(width=64, depth=2, heads=4)
    model = LotDiT(cfg).eval()

    g, p = cfg.grid, cfg.patch
    emap = torch.full((g, g), 4, dtype=torch.long)
    emap[0:4, 0:4] = 1
    emap[8:10, 8:10] = 2
    layout = L.tile_from_extent_map(emap, cfg)
    assert len(layout.extents()) >= 2

    writes = torch.zeros(1, 1, cfg.canvas_size, cfg.canvas_size)
    real_place = tokens.place_rect

    def counting_place(canvas, flat, rect, patch):
        writes[:, :, rect.r * patch:(rect.r + rect.h) * patch,
                     rect.c * patch:(rect.c + rect.w) * patch] += 1
        real_place(canvas, flat, rect, patch)

    monkeypatch.setattr(tokens, "place_rect", counting_place)

    x_t = torch.randn(2, cfg.channels, cfg.canvas_size, cfg.canvas_size)
    t = torch.rand(2)
    y = torch.randint(0, cfg.num_classes, (2,))
    with torch.no_grad():
        out = model(x_t, t, y, layout)

    assert out.shape == x_t.shape
    assert torch.all(writes == 1)