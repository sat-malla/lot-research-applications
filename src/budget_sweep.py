"""
Sweep token budgets and compare 3 modes, then
run layout-controllability test
3 modes: baseline, lot_direct, lot_asym
"""
import argparse
import polars as pl
import torch
import LoT_Implementation.src.flow as flow
import LoT_Implementation.src.layout as L
import LoT_Implementation.src.metrics as metrics
from LoT_Implementation.src.config import Config
from LoT_Implementation.src.data import CanvasSampler
from LoT_Implementation.src.train import MODES, load_checkpoint, make_scale_map, predict_velocity
from LoT_Implementation.src.utils import Timer, pick_device, seed_everything

BUDGETS = [1.0, 0.75, 0.5, 0.35, 0.25]

def layout_for_region(region, cfg, budget):
    box = torch.tensor([region])
    cells = L.cells_from_boxes(box, cfg).float()

    def make(gain):
        detail = L.detail_map_from_scores(cells, cfg.smooth_sigma, gain)
        return L.tile_from_detail_map(detail, cfg.detail_thresholds, cfg)

    return L.budget_search(make, budget, lo=0.0, hi=4.0, increasing=True)

def layout_for_depth(depth, focal_depth, budget, cfg):
    def make(r_target):
        radius = L.blur_radius_field(depth, focal_depth, r_target)
        return L.tile_from_extent_map(L.extent_map_from_blur(radius, cfg), cfg)

    return L.budget_search(make, budget, lo=0.0, hi=32.0, increasing=False)

def sample_images(mode, model, bases, scales, cfg, layout, labels, device, gen=None):
    s = make_scale_map(mode, layout, scales, cfg, device)

    def velocity_fn(z_t, t):
        return predict_velocity(mode, model, z_t, t, labels, layout, bases, cfg)

    shape = (len(labels), cfg.channels, cfg.canvas_size, cfg.canvas_size)
    y0_hat = flow.euler_sample(velocity_fn, shape, cfg.sample_steps, device, shift=cfg.t_shift, generator=gen)
    return s * y0_hat

def run_one(mode, model, bases, scales, cfg, classifier, budget, seed, device, n_samples=256):
    seed_everything(seed)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    sampler = CanvasSampler(cfg, train=False)
    region = sampler.sample_region(gen)
    labels = torch.randint(0, cfg.num_classes, (n_samples,), generator=gen).to(device)
    layout = L.uniform_layout(cfg.grid) if mode == "baseline" else layout_for_region(region, cfg, budget)

    with Timer() as timer:
        samples = sample_images(mode, model, bases, scales, cfg, layout, labels, device)

    return {
        "mode": mode,
        "target_budget": budget,
        "actual_budget": layout.budget,
        "compression": layout.compression,
        "tokens": layout.num_tokens,
        "flops": metrics.estimate_transformer_flops(layout.num_tokens, cfg.width, cfg.depth, cfg.mlp_ratio),
        "seconds": timer.elapsed,
        "class_acc": metrics.class_accuracy(classifier, samples, labels),
        "seed": seed,
    }

def run_controllability(mode, model, bases, scales, cfg, classifier, seed, device, n_samples=256):
    sampler = CanvasSampler(cfg, train=False)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    r0, c0, r1, c1 = sampler.sample_region(gen)
    h, w = r1 - r0, c1 - c0
    # lattice-aligned
    r0b = int(torch.randint(0, cfg.canvas_size - h + 1, (1,), generator=gen)) // cfg.patch ** 2
    c0b = int(torch.randint(0, cfg.canvas_size - w + 1, (1,), generator=gen)) // cfg.patch ** 2
    regions = {
        "original": (r0, c0, r1, c1),
        "reloacted": (r0b, c0b, r0b + h, c0b + w)
    }

    labels = torch.randint(0, cfg.num_classes, (n_samples,), generator=gen).to(device)
    out = {}
    for name, region in regions.items():
        layout = L.uniform_layout(cfg.grid) if mode == "baseline" else layout_for_region(region, cfg, 0.5)
        noise_gen = torch.Generator(device=device).manual_seed(seed)
        samples = sample_images(mode, model, bases, scales, cfg, layout, labels, device, gen=noise_gen)
        for target_name, target in regions.items():
            boxes = torch.tensor([target]).repeat(n_samples, 1)
            out[(name, target_name)] = metrics.target_region_coverage(samples, boxes, classifier)
        return out

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--controllability", action="store_true")
    args = parser.parse_args()

    device = pick_device()
    rows, classifier = [], None
    for mode in MODES:
        model, bases, scales, cfg = load_checkpoint(f"results/{mode}.pt", mode, device)
        model.eval()
        if classifier is None:
            classifier = metrics.train_classifier(CanvasSampler(cfg, train=True), cfg, device)
        if args.controllability:
            print(mode, run_controllability(mode, model, bases, scales, cfg, classifier, args.seeds[0], device))
            continue
        budgets = [1.0] if mode == "baseline" else BUDGETS
        for budget in budgets:
            for seed in args.seeds:
                rows.append(run_one(mode, model, bases, scales, cfg, classifier, budget, seed, device))
                print(rows[-1])

    if rows:
        df = pl.DataFrame(rows)
        df.write_csv("results/budget_sweep.csv")
        summary = df.group_by(["mode", "target_budget"]).agg(
            pl.col("class_acc").mean().alias("acc_mean"),
            pl.col("class_acc").std().alias("acc_sd"),
            pl.col("seconds").mean().alias("sec_mean"),
            pl.col("compression").mean().alias("compression"),
        ).sort(["mode", "target_budget"])
        print(summary)

if __name__ == "__main__":
    main()



