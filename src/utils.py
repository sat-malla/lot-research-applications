import random
import time
import numpy as np
import torch

def seed_everything(seed):
    # Python torch seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def pick_device():
    if torch.cuda.is_available():
        return 'cuda'
    elif torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'

class Timer:
    # Wall-clock timing
    def __enter__(self):
        self._sync()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self._sync()
        self.elapsed = time.perf_counter() - self.start

    @staticmethod
    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elif hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.synchronize()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def save_image_grid(images, path, nrow=8):
    from torchvision.utils import make_grid, save_image

    grid = make_grid((images.detach().cpu().clamp(-1, 1) + 1) / 2, nrow=nrow)
    save_image(grid, path)


