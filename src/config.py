import json
from dataclasses import asdict, dataclass

@dataclass
class Config:
    canvas_size: int = 64
    digit_size: int = 28 # MNIST native size
    channels: int = 1
    num_classes: int = 10
    patch: int = 4
    min_regions: int = 10
    patch: int = 4 # 4x4 patch
    min_region: int = 32
    max_region: int = 48
    data_root: str = "data"

    width: int = 128
    depth: int = 4
    heads: int = 4
    mlp_ratio: float = 4.0
    # Token extents (h, w) in cells.
    # {1, 2, 4, 8} for images, {1, 2, 4} for video
    # Each extent gets input and output head
    allowed_extents: tuple = tuple((h, w) for h in (1, 2, 4) for w in (1, 2, 4))
    max_level: int = 2 # Levels 0, 1, 2 -> Extents 4, 2, 1
    t_shift: float = 1.0

    sigma_clamp: float = 1e-6
    loss_sigma_clamp: float = 0.05
    basis: str = "procrustes" # or "random" (ablation)
    sample_steps: int = 30

    detail_thresholds: tuple = (0.2, 0.5)
    smooth_sigma: float = 1.0 # Guassian smoothing of region detail maps

    # Training
    lr: float = 3e-4
    batch_size: int = 64
    steps: int = 10000
    eval_every: int = 250
    seed: int = 0

    def __post__init(self):
        assert self.canvas_size % self.patch == 0, "canvas_size must be divisible by patch"
        assert self.canvas_size // self.patch % self.max_extent == 0, \
            "grid must be divisible by the largest extent (lattice-aligned quadtree)"
        assert (1, 1) in self.allowed_extents, "a 1x1 token must always be allowed"
        assert len(self.detail_thresholds) == self.max_level, \
            "need one quadtree threshold per splittable block size"

    @property
    def grid(self):
        return self.canvas_size // self.patch

    @property
    def max_extent(self):
        return 2 ** self.max_level

    def extent_of_level(self, level):
        return 2 ** (self.max_level - level)

    def patch_dim(self, extent=(1, 1)):
        h, w = extent
        return self.channels * (h * self.patch) * (w * self.patch)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)



