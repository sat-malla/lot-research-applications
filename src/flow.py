import torch

def sample_t(batch_size, device, t_min=1e-3, shift=1.0, generator=None):
    u = torch.rand(batch_size, generator=generator, device=device)
    t = shift * u / (1 + (shift - 1) * u)
    return (1 - t_min) * t + t_min

def add_noise(x0, eps, t):
    # This is our x_t from the formula
    t = t.reshape(t.shape[0], 1, 1, 1)
    return (1 - t) * x0 + t * eps

def velocity_target(x0, eps):
    # Our u from the formula - velocity
    return eps - x0

def x0_from_velocity(x_t, u, t):
    # Estimate noise x0 based on time t
    t = t.reshape(t.shape[0], 1, 1, 1)
    return x_t - t * u

def clean_data_loss(y0_hat, y0, t, clamp=0.05):
    # Measures error of clean image generated from noise, in clean-image space
    # y0_hat = y_t - sigma_t * u_hat <=> y0 = y_t - sigma_t * u
    t = t.reshape(t.shape[0], 1, 1, 1)
    return torch.mean(((y0_hat - y0)**2) / (torch.clamp(t, min=clamp) ** 2))

@torch.no_grad()
def euler_sample(velocity_fn, shape, steps, device, shift=1.0, generator=None):
    # Integrate from noise (t=1) to data (t=0) with Euler
    # velocity_fn(z_t, t) -> u_hat

    z = torch.randn(shape, generator=generator, device=device)
    times = torch.linspace(1, 0, steps + 1, device=device)
    times = shift * times / (1 + (shift - 1) * times)

    for i in range(len(times)-1):
        u_hat = velocity_fn(z, times[i].expand(shape[0])) # u points to noise, want to move away from it
        z = z + (times[i+1] - times[i]) * u_hat

    return z










