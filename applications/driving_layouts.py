"""Autonomous Driving - Layouts from semantic segmentation"""
import csv
import os
from pathlib import Path
import polars as pl
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torchvision.io import read_image, ImageReadMode

import LoT_Implementation.src.layout as L
from applications.app_utils import coarsen_and_restore, psnr

CLASS_LEVELS = {
    "animal": 2, 
    "archway": 1, 
    "bicyclist": 2, 
    "bridge": 0, 
    "building": 0, 
    "car": 2, 
    "cartluggagepram": 2, 
    "child": 2, 
    "column_pole": 2, 
    "fence": 2, 
    "lanemkgsdriv": 2, 
    "lanemkgsnondriv": 2, 
    "misc_text": 1, 
    "motorcyclescooter": 2, 
    "othermoving": 1, 
    "parkingblock": 1, 
    "pedestrian": 2, 
    "road": 0, 
    "roadshoulder": 1, 
    "sidewalk": 0, 
    "signsymbol": 2, 
    "sky": 0, 
    "suvpickuptruck": 2, 
    "trafficcone": 2, 
    "trafficlight": 2, 
    "train": 2, 
    "tree": 0, 
    "tunnel": 1, 
    "vegetationmisc": 2, 
    "void": 0, 
    "wall": 0
}
DEFAULT_LEVEL = 0

def load_class_dict(path):
    names, colors = [], []
    with open(path) as f:
        reader = csv.reader(f)
        next(reader)
        for row in reader:
            names.append(row[0].strip().lower())
            colors.append(tuple(int(v) for v in row[1:4]))
    return {n: i for i, n in enumerate(names)}, colors

def rgb_to_ids(rgb, colors):
    ids = torch.full(rgb.shape[1:], -1, dtype=torch.long)
    for i, (r, g, b) in enumerate(colors):
        ids[(rgb[0] == r) & (rgb[1] == g) & (rgb[2] == b)] = i
    return ids

def level_map_from_labels(labels, class_ids, cfg):
    levels = torch.full_like(labels, DEFAULT_LEVEL)
    for name, lvl in CLASS_LEVELS.items():
        levels[labels == class_ids[name]] = lvl
    p, g = cfg.patch, cfg.grid
    return levels.reshape(g, p, g, p).amax(dim=(1, 3))

def layout_from_labels(labels, class_ids, cfg):
    cell_levels = level_map_from_labels(labels, class_ids, cfg)
    extent_map = (2 ** (cfg.max_level - cell_levels)).long()
    return L.tile_from_extent_map(extent_map, cfg)

def important_mask(labels, class_ids, cfg):
    mask = torch.zeros_like(labels, dtype=torch.bool)
    for name, lvl in CLASS_LEVELS.items():
        if lvl == cfg.max_level:
            mask |= labels == class_ids[name]
    return mask

def psnr_masked(a, b, mask):
    if mask.sum() == 0:
        return float("nan")
    mse = ((a - b) ** 2)[:, mask].mean().clamp_min(1e-10)
    return (10 * torch.log10(4.0 / mse)).item()

def analyze_frames(root, split, cfg, max_figs=10, limit=None):
    root = Path(root)
    class_ids, colors = load_class_dict(root / "class_dict.csv")
    os.makedirs("results/driving", exist_ok=True)
    gen_rand = torch.Generator().manual_seed(0)
    S = cfg.canvas_size
    rows, n_figs = [], 0

    for img_path in sorted((root / split).glob("*.png"))[:limit]:
        lbl_path = root / f"{split}_labels" / f"{img_path.stem}_L.png"
        if not lbl_path.exists():
            continue

        img = read_image(str(img_path), mode=ImageReadMode.GRAY).float() / 255.0
        img = F.interpolate(img[None], size=(S, S), mode="area") * 2 - 1
        rgb = read_image(str(lbl_path), mode=ImageReadMode.RGB)[None].float()
        rgb = F.interpolate(rgb, size=(S, S), mode="nearest")[0].long()
        labels = rgb_to_ids(rgb, colors)
        img0 = img[0]

        layout_sem = layout_from_labels(labels, class_ids, cfg)
        target = layout_sem.budget

        scores_tex = L.texture_scores(img, cfg)
        make_tex = lambda gain: L.tile_from_detail_map(L.detail_map_from_scores(scores_tex, cfg.smooth_sigma, gain), cfg.detail_thresholds, cfg)
        layout_tex = L.budget_search(make_tex, target, lo=0.1, hi=20, increasing=True)

        flat = scores_tex.flatten()
        scores_rand = flat[torch.randperm(flat.numel(), generator=gen_rand)].reshape(scores_tex.shape)
        make_rand = lambda gain: L.tile_from_detail_map(L.detail_map_from_scores(scores_rand, cfg.smooth_sigma, gain), cfg.detail_thresholds, cfg)
        layout_rand = L.budget_search(make_rand, target, lo=0.1, hi=20, increasing=True)

        layouts = {"sem": layout_sem, "tex": layout_tex, "rand": layout_rand}
        counts = [len(lay.rects) for lay in layouts.values()]
        imp = important_mask(labels, class_ids, cfg)
        row = {
            "name": img_path.name,
            "tokens_sem": counts[0], 
            "tokens_tex": counts[1], 
            "tokens_rand": counts[2],
            "compression_sem": cfg.grid * cfg.grid / counts[0],
            "frac_important": imp.float().mean().item(),
            "matched": max(counts) / min(counts) <= 1.05,
        }
        for name, lay in layouts.items():
            rec = coarsen_and_restore(img0, lay, cfg)
            row[f"psnr_all_{name}"] = psnr(img0, rec)
            row[f"psnr_imp_{name}"] = psnr_masked(img0, rec, imp)
        rows.append(row)

        if n_figs < max_figs:
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            for ax, (name, lay) in zip(axes, layouts.items()):
                L.plot_layout(lay, cfg, image=img0, ax=ax, title=f"{name}: {len(lay.rects)} tokens")
            fig.tight_layout()
            fig.savefig(f"results/driving/{img_path.stem}.png", dpi=120)
            plt.close(fig)
            n_figs += 1

    table = pl.DataFrame(rows)
    table.write_csv("results/driving/frames.csv")
    ok = table.filter(pl.col("matched"))
    print(f"Frames compared: {ok.height} of {table.height} (token counts matched within 5%)")
    print(ok.select(pl.col("compression_sem").mean().alias("mean_compression"),
                    pl.col("compression_sem").median().alias("median_compression"),
                    pl.col("compression_sem").min().alias("min"), 
                    pl.col("compression_sem").max().alias("max")))
    cols = [f"psnr_{k}_{n}" for k in ("all", "imp") for n in ("sem", "tex", "rand")]
    print(ok.select([pl.col(c).fill_nan(None).mean() for c in cols]))
    return table        

if __name__ == "__main__":
    from LoT_Implementation.src.config import Config
    cfg = Config(canvas_size=256, patch=8)
    analyze_frames("data/CamVid", "train", cfg, limit=20) 
