"""
Phase 6 tests. Run: pytest tests/test_asym.py -v
The first few use real canvases (MNIST), so run check_setup.py once first so the data is downloaded.
"""

import pytest
import torch

import LoT_Implementation.src.asym as asym
import LoT_Implementation.src.layout as L
import LoT_Implementation.src.tokens as tokens
from LoT_Implementation.src.config import Config
from LoT_Implementation.src.data import CanvasSampler


@pytest.fixture(scope="module")
def cfg():
    return Config()

@pytest.fixture(scope="module")
def sampler(cfg):
    return CanvasSampler(cfg, train=True)

def mixed_layout(cfg):
    g = cfg.grid
    emap = torch.full((g, g), 4, dtype=torch.long)
    emap[0:4, 0:4] = 1
    emap[8:10, 8:10] = 2
    return L.tile_from_extent_map(emap, cfg)

def random_bases(cfg):
    D = cfg.patch_dim((1, 1))
    return {e: asym.random_semi_orthonormal(cfg.patch_dim(e), D) for e in cfg.allowed_extents}

@pytest.mark.parametrize("extent", [(1, 1), (2, 2), (4, 2)])
def test_bases_are_semi_orthonormal(cfg, sampler, extent):
    D, De = cfg.patch_dim((1, 1)), cfg.patch_dim(extent)
    x, z = asym.region_pairs(sampler, extent, cfg, 2000)
    for A in (asym.fit_procrustes_basis(x, z), asym.random_semi_orthonormal(De, D)):
        assert A.shape == (De, D)
        assert torch.allclose(A.T @ A, torch.eye(D), atol=1e-4)

def test_unit_extent_is_identity(cfg, sampler):
    D = cfg.patch_dim((1, 1))
    x, z = asym.region_pairs(sampler, (1, 1), cfg, 5000)
    assert torch.allclose(x, z)
    A = asym.fit_procrustes_basis(x, z)
    assert torch.allclose(A, torch.eye(D), atol=1e-3)
    assert asym.fit_scale(A, x, z) == pytest.approx(1.0, abs=1e-3)

def test_procrustes_beats_random(cfg, sampler):
    ext = (2, 2)
    D, De = cfg.patch_dim((1, 1)), cfg.patch_dim(ext)
    x, z = asym.region_pairs(sampler, ext, cfg, 3000)

    def err(A):
        return ((x - z @ A.T) ** 2).mean().item()

    fitted = err(asym.fit_procrustes_basis(x, z))
    for _ in range(20):
        assert fitted <= err(asym.random_semi_orthonormal(De, D))

def test_scale_matches_rms(cfg, sampler):
    x, z = asym.region_pairs(sampler, (2, 2), cfg, 3000)
    A = asym.fit_procrustes_basis(x, z)
    s = asym.fit_scale(A, x, z)

    proj = (x @ A) / s
    rms = lambda m: m.pow(2).sum(dim=1).mean().sqrt().item()
    assert rms(proj) == pytest.approx(rms(z), rel=1e-4)

@pytest.mark.parametrize("De,D", [(2, 1), (6, 2), (16, 16), (64, 16)])
def test_recovery_identity(De, D):
    torch.manual_seed(0)
    B = 32
    A = asym.random_semi_orthonormal(De, D)
    y0, eps = torch.randn(B, De), torch.randn(B, De)
    t = 0.1 + 0.9 * torch.rand(B)
    y_t = (1 - t[:, None]) * y0 + t[:, None] * eps

    u_a = asym.asym_target(eps, y0, A)
    u_rec = asym.recover_patch(u_a, y_t, t, A, clamp=1e-6)
    assert torch.allclose(u_rec, eps - y0, atol=1e-4)

def test_clamp_only_affects_tiny_noise():
    torch.manual_seed(0)
    De, D, B = 16, 4, 8
    A = asym.random_semi_orthonormal(De, D)
    y0, eps = torch.randn(B, De), torch.randn(B, De)
    exact = eps - y0

    def recover(t_val, clamp):
        t = torch.full((B,), t_val)
        y_t = (1 - t[:, None]) * y0 + t[:, None] * eps
        return asym.recover_patch(asym.asym_target(eps, y0, A), y_t, t, A, clamp=clamp)

    assert torch.allclose(recover(0.5, 1e-6), exact, atol=1e-4)
    assert torch.allclose(recover(0.5, 0.04), exact, atol=1e-4)
    assert torch.allclose(recover(1e-3, 1e-6), exact, atol=1e-2)
    assert not torch.allclose(recover(1e-3, 0.04), exact, atol=1e-2)

def test_recover_dense_matches_per_patch(cfg):
    torch.manual_seed(0)
    layout = mixed_layout(cfg)
    bases = random_bases(cfg)
    p, B = cfg.patch, 2
    shape = (B, cfg.channels, cfg.canvas_size, cfg.canvas_size)
    u_a = torch.randn(shape, requires_grad=True)
    y_t = torch.randn(shape)
    t = 0.1 + 0.9 * torch.rand(B)

    out = asym.recover_dense(u_a, y_t, t, layout, bases, cfg)
    assert out.shape == shape

    ref = torch.zeros(shape)
    with torch.no_grad():
        for rc in layout.rects:
            A = bases[(rc.h, rc.w)]
            rec = asym.recover_patch(tokens.patchify_rect(u_a, rc, p),
                                     tokens.patchify_rect(y_t, rc, p), t, A, cfg.sigma_clamp)
            tokens.place_rect(ref, rec, rc, p)
    assert torch.allclose(out.detach(), ref, atol=1e-5)

    out.sum().backward()
    assert u_a.grad is not None
    assert u_a.grad.abs().sum() > 0

def test_scale_map(cfg):
    layout = mixed_layout(cfg)
    scales = {e: 1.0 + 0.1 * i for i, e in enumerate(cfg.allowed_extents)}
    p = cfg.patch
    cpu = torch.device("cpu")

    sm = asym.scale_map(layout, scales, cfg, cpu)
    assert sm.shape == (1, 1, cfg.canvas_size, cfg.canvas_size)
    for rc in layout.rects:
        region = sm[0, 0, rc.r * p:(rc.r + rc.h) * p, rc.c * p:(rc.c + rc.w) * p]
        assert torch.allclose(region, torch.full_like(region, scales[(rc.h, rc.w)]))

    uni = asym.scale_map(L.uniform_layout(cfg.grid), scales, cfg, cpu)
    assert torch.allclose(uni, torch.ones_like(uni))