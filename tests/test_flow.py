import pytest
import torch

import LoT_Implementation.src.flow as flow

def test_x0_roundtrip():
    torch.manual_seed(0)
    x0 = torch.randn(4, 1, 8, 8) # (B, C, H, W) format - Batch size, color channels (1 is grayscale, 3 is RGB), height, width 
    eps = torch.randn(4, 1, 8, 8) # 4 8x8 tiny grayscale images
    t = 0.01 + 0.99 * torch.rand(4)

    x_t = flow.add_noise(x0, eps, t)
    u = flow.velocity_target(x0, eps)
    x0_back = flow.x0_from_velocity(x_t, u, t)

    assert torch.allclose(x0_back, x0, atol=1e-5)

    x0 = torch.tensor([[[[0.8]]]])
    eps = torch.tensor([[[[-0.5]]]])
    t = torch.tensor([0.3])

    x_t = flow.add_noise(x0, eps, t)
    u = flow.velocity_target(x0, eps)

    assert flow.add_noise(x0, eps, t).item() == pytest.approx(0.41, abs=1e-6)
    assert flow.velocity_target(x0, eps).item() == pytest.approx(-1.3, abs=1e-6)
    assert flow.x0_from_velocity(x_t, u, t).item() == pytest.approx(0.8, abs=1e-6)


def test_t_range_and_shape():
    t = flow.sample_t(1000, "cpu", t_min=1e-3)
    assert t.shape == (1000,)
    assert t.min().item() >= 1e-3
    assert t.max().item() <= 1.0
    assert 0.4 < t.mean().item() < 0.6

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    a = flow.sample_t(16, "cpu", generator=g1)
    b = flow.sample_t(16, "cpu", generator=g2)
    assert torch.equal(a, b)  


def test_broadcasting_is_per_example():
    torch.manual_seed(0)
    x0 = torch.randn(2, 1, 8, 8)
    eps = torch.randn(2, 1, 8, 8)
    t = torch.tensor([0.0, 1.0])

    x_t = flow.add_noise(x0, eps, t)
    assert torch.allclose(x_t[0], x0[0])
    assert torch.allclose(x_t[1], eps[1]) 

@pytest.mark.parametrize("t_val", [0.05, 0.3, 1.0, 0.025, 0.01])
def test_clean_data_loss_equals_velocity_loss_above_clamp(t_val):
    torch.manual_seed(0)
    x0 = torch.randn(4, 1, 8, 8)
    eps = torch.randn(4, 1, 8, 8)
    u_hat = torch.randn(4, 1, 8, 8)
    t = torch.full((4,), t_val)

    y_t = flow.add_noise(x0, eps, t)
    u = flow.velocity_target(x0, eps)
    y0_hat = flow.x0_from_velocity(y_t, u_hat, t)
    loss = flow.clean_data_loss(y0_hat, x0, t, clamp=0.05)

    ref = ((u_hat - u) ** 2).mean()

    factor = min(1.0, (t_val / 0.05) ** 2)
    assert float(loss) == pytest.approx(float(ref * factor), rel=1e-4)

def test_euler_sampler_with_exact_velocity():
    torch.manual_seed(1)
    shape = (2, 1, 8, 8)

    eps = torch.randn(shape, generator=torch.Generator().manual_seed(0))
    x0 = torch.randn(shape)
    u_const = eps - x0 

    def velocity_fn(z_t, t):
        return u_const

    g = torch.Generator().manual_seed(0)
    out = flow.euler_sample(velocity_fn, shape, steps=10, device="cpu", generator=g)

    assert torch.allclose(out, x0, atol=1e-4)







