from LoT_Implementation.src.config import Config
from LoT_Implementation.src.data import CanvasSampler
from LoT_Implementation.src.utils import save_image_grid

cfg = Config(canvas_size=32, digit_size=16, min_region=16, max_region=24)
b = CanvasSampler(cfg).sample_batch(16)
save_image_grid(b["image"], "results/data_check_32_16.png", nrow=8)
print(b["image"].shape, b["image"].min().item(), b["image"].max().item())
print("ink pixels per image:", b["mask"].flatten(1).sum(1).tolist())