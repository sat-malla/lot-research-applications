"""
Training for all 3 models:
1. Baseline - BaselineDiT, velocity prediction
2. lot_direct - LotDiT
3. lot_asym - LotDit with asymmetric velocity u_A

"""
from dataclasses import asdict
from LoT_Implementation.src.config import Config
from LoT_Implementation.src.model import BaselineDiT, LotDiT
from LoT_Implementation.src.utils import count_params, pick_device, seed_everything
from LoT_Implementation.src.data import CanvasSampler, render_bokeh
from LoT_Implementation.src.tokens import ExtentTokenizer

import torch
import LoT_Implementation.src.flow as flow
import argparse
import os
import LoT_Implementation.src.layout as L
import LoT_Implementation.src.asym as asym
import math
import csv
import time
import polars as pl
import seaborn as sns
import matplotlib.pyplot as plt
import copy

MODES = ("baseline", "lot_direct", "lot_asym")
LAYOUT_SOURCES = ("box", "mask", "texture", "depth")

def build_model(mode, cfg, device):
    assert mode in MODES
    model = BaselineDiT(cfg) if mode == "baseline" else LotDiT(cfg)
    return model.to(device)

def make_scale_map(mode, layout, scales, cfg, device):
    if mode == "baseline":
        return torch.ones(1, 1, cfg.canvas_size, cfg.canvas_size, device=device)
    if mode in ("lot_direct", "lot_asym"):
        return asym.scale_map(layout, scales, cfg, device)
    raise ValueError(f"Unknown Mode: {mode}")

def predict_velocity(mode, model, z_t, t, y, layout, bases, cfg):
    match mode:
        case "baseline":
            return model(z_t, t, y)
        case "lot_direct":
            return model(z_t, t, y, layout)
        case "lot_asym":
            u_a = model(z_t, t, y, layout)
            return asym.recover_dense(u_a, z_t, t, layout, bases, cfg)
        case _:
            raise ValueError(f"Unknown Mode: {mode}")

def sample_training_layout(batch, cfg, generator=None):
    batch = dict(batch)

    def rand_float(lo, hi):
        return lo + (hi - lo) * torch.rand(1, generator=generator).item() # type: ignore
    def rand_int(lo, hi):
        return int(torch.randint(lo, hi + 1, (1,), generator=generator).item()) # type: ignore

    source = ("box", "mask", "texture", "depth")[rand_int(0, 3)]

    if source in ("box", "mask"):
        if source == "box":
            cells = L.cells_from_boxes(batch["box"], cfg)
        else:
            cells = L.cells_from_masks(batch["mask"], cfg)
        bg_level = rand_int(0, cfg.max_level - 1)
        fg_level = rand_int(bg_level + 1, cfg.max_level)
        extent_map = L.extent_map_from_regions([cells], [fg_level], bg_level, cfg)
        layout = L.tile_from_extent_map(extent_map, cfg)
    elif source == "texture":
        scores = L.texture_scores(batch["image"], cfg)
        gain = math.exp(rand_float(math.log(0.5), math.log(8.0)))
        detail = L.detail_map_from_scores(scores, cfg.smooth_sigma, gain)
        layout = L.tile_from_detail_map(detail, cfg.detail_thresholds, cfg)
    else:
        depth = batch["depth"]
        boxes = batch["box"].tolist()
        subject = torch.cat([depth[i, r0:r1, c0:c1].flatten() for i, (r0, c0, r1, c1) in enumerate(boxes)])
        focal_depth = subject.median().item()
        r_target = rand_float(1.0, 6.0)

        radius = torch.stack([L.blur_radius_field(d, focal_depth, r_target) for d in depth]).amin(dim=0)
        extent_map = L.extent_map_from_blur(radius, cfg)
        layout = L.tile_from_extent_map(extent_map, cfg)
        batch["image"] = render_bokeh(batch["image"], batch["depth"], focal_depth, r_target)

    return layout, batch

def train_step(mode, model, optimizer, sampler, bases, scales, cfg, device):
    batch = sampler.sample_batch(cfg.batch_size)
    if mode == "baseline":
        layout = L.uniform_layout(cfg.grid)
    elif mode in ("lot_direct", "lot_asym"):
        layout, batch = sample_training_layout(batch, cfg)
    
    s = make_scale_map(mode, layout, scales, cfg, device)
    x0 = batch["image"].to(device)
    y0 = x0 / s
    eps = torch.randn_like(y0)
    t = flow.sample_t(cfg.batch_size, device, shift=cfg.t_shift)
    y_t = flow.add_noise(y0, eps, t)
    label = batch["label"].to(device)
    u_hat = predict_velocity(mode, model, y_t, t, label, layout, bases, cfg)
    
    if mode in ("baseline", "lot_direct"):
        u = flow.velocity_target(y0, eps)
        loss = (u_hat - u).pow(2).mean()
    elif mode == "lot_asym":
        y0_hat = flow.x0_from_velocity(y_t, u_hat, t)
        loss = flow.clean_data_loss(y0_hat, y0, t, cfg.loss_sigma_clamp)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()

@torch.no_grad()
def eval_step(mode, model, sampler, bases, scales, cfg, device):
    was_training = model.training
    model.eval()
    try:
        with torch.random.fork_rng(devices=[device] if device != "cpu" else []):
            torch.manual_seed(12345)
            batch = sampler.sample_batch(cfg.batch_size)
            if mode == "baseline":
                layout = L.uniform_layout(cfg.grid)
            elif mode in ("lot_direct", "lot_asym"):
                layout, batch = sample_training_layout(batch, cfg)
            else:
                raise ValueError(mode)

            x0 = batch["image"].to(device)
            label = batch["label"].to(device)
            s = make_scale_map(mode, layout, scales, cfg, device)
            y0 = x0 / s
            eps = torch.randn_like(y0)
            t = flow.sample_t(cfg.batch_size, device)
            y_t = flow.add_noise(y0, eps, t)

            u_hat = predict_velocity(mode, model, y_t, t, label, layout, bases, cfg)
            y0_hat = flow.x0_from_velocity(y_t, u_hat, t)
            x0_hat = y0_hat * s
            return (x0_hat - x0).pow(2).mean().item()
    finally:
        if was_training:
            model.train()

def init_from_baseline(lot_model, baseline, bases, cfg):
    lot_model.blocks.load_state_dict(baseline.blocks.state_dict())
    lot_model.t_embed.load_state_dict(baseline.t_embed.state_dict())
    lot_model.y_embed.load_state_dict(baseline.y_embed.state_dict())
    lot_model.heads.adaLN.load_state_dict(baseline.adaLN.state_dict())

    W_in, b_in = baseline.embed.weight, baseline.embed.bias
    W_out, b_out = baseline.layer2.weight, baseline.layer2.bias

    with torch.no_grad():
        for (h, w) in cfg.allowed_extents:
            key = f"{h}x{w}"
            A = bases[(h, w)]
            lot_model.tokenizer.proj[key].weight.copy_(W_in @ A.T)
            lot_model.tokenizer.proj[key].bias.copy_(b_in)
            lot_model.heads.proj[key].weight.copy_(A @ W_out)
            lot_model.heads.proj[key].bias.copy_(A @ b_out)

    last = [m for m in lot_model.tokenizer.shape_mlp.modules() if isinstance(m, torch.nn.Linear)][-1]
    assert last.weight.abs().sum() == 0 and last.bias.abs().sum() == 0

def set_trainable(model, parts):
    if parts == "all":
        for p in model.parameters():
            p.requires_grad_(True)
    elif parts == "adapters":
        for p in model.parameters():
            p.requires_grad_(False)
        for module in (model.tokenizer, model.heads):
            for p in module.parameters():
                p.requires_grad_(True)
    else:
        raise ValueError(f"Unknown Parts: {parts}")

def save_checkpoint(path, model, bases, scales, cfg):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "bases": bases,
        "scales": scales,
        "cfg": asdict(cfg)
    }, path)

def load_checkpoint(path, mode, device):
    ckpt = torch.load(path, map_location=device)
    raw = ckpt["cfg"]
    cfg = Config(**{k: (tuple(tuple(e) for e in v) if k == "allowed_extents" else tuple(v) 
                        if k == "detail_thresholds" else v) 
                        for k, v in raw.items()}) # type: ignore
    model = build_model(mode, cfg, device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt["bases"], ckpt["scales"], cfg

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--basis", choices=["procrustes", "random"], default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--init", choices=["scratch", "pretrained"], default="scratch",
                        help="pretrained = Phase 7: initialize LoT from a trained baseline checkpoint")
    parser.add_argument("--baseline_ckpt", default="results/baseline.pt")
    parser.add_argument("--train_parts", choices=["all", "adapters"], default="all")
    args = parser.parse_args()

    cfg = Config(canvas_size=32, digit_size=28, min_region=32, max_region=32, t_shift=1.0)
    if args.steps is not None:
        cfg.steps = args.steps
    if args.basis is not None:
        cfg.basis = args.basis
    if args.seed is not None:
        cfg.seed = args.seed

    run_id = f"{args.mode}_{cfg.basis}_{args.init}_seed{cfg.seed}"

    seed_everything(cfg.seed)
    device = pick_device()
    train_sampler = CanvasSampler(cfg, train=True)
    test_sampler = CanvasSampler(cfg, train=False)

    model = build_model(args.mode, cfg, device)
    bases = scales = None
    ema = copy.deepcopy(model).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    if args.mode != "baseline":
        bases, scales = asym.build_bases(train_sampler, cfg, kind=cfg.basis)
        bases = {k: v.to(device) for k, v in bases.items()}
        if args.init == "pretrained":
            base_model, _, _, _ = load_checkpoint(args.baseline_ckpt, "baseline", device)
            init_from_baseline(model, base_model, bases, cfg)
            with torch.no_grad():
                lay = L.uniform_layout(cfg.grid)
                x = torch.randn(2, cfg.channels, cfg.canvas_size, cfg.canvas_size, device=device)
                t = torch.rand(2, device=device)
                y = torch.randint(0, cfg.num_classes, (2,), device=device)
                print((model(x, t, y, lay) - base_model(x, t, y)).abs().max())
        set_trainable(model, args.train_parts)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)

    print(f"mode={args.mode} device={device} params={count_params(model):,} "
          f"steps={cfg.steps} basis={cfg.basis} init={args.init}")
    os.makedirs("results", exist_ok=True)
    cfg.save(f"results/{args.mode}_config.json")

    os.makedirs("results/runs", exist_ok=True)
    log_path = f"results/runs/{run_id}.csv"
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["run_id", "mode", "basis", "init", "seed", "step", "train_loss", "val_loss", "seconds"])
    start = time.time()
 
    for step in range(1, cfg.steps + 1):
        loss = train_step(args.mode, model, optimizer, train_sampler, bases, scales, cfg, device)
        if step % cfg.eval_every == 0:
            model.eval()
            val = eval_step(args.mode, model, test_sampler, bases, scales, cfg, device)
            model.train()
            print(f"Epoch: {step:6d} | Train loss: {loss:.4f} | Val: {val:.4f}")
            save_checkpoint(f"results/{args.mode}.pt", model, bases, scales, cfg)

            with torch.no_grad():
                for pe, p in zip(ema.parameters(), model.parameters()):
                    pe.mul_(0.999).add_(p, alpha=0.001)

            with open(log_path, "a", newline="") as f:
                csv.writer(f).writerow([run_id, args.mode, cfg.basis, args.init, cfg.seed, step, loss, val, time.time() - start])

    df = pl.read_csv("results/runs/*.csv").filter(pl.col("mode") == "lot_asym")
    sns.lineplot(data=df.to_pandas(), x="step", y="val_loss", hue="init")
    plt.savefig("results/loss_curves.png", dpi=150, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()
