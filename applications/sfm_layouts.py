from dataclasses import dataclass
import torch
import torch.nn.functional as F
from torchvision.io import read_image, ImageReadMode
import os
import matplotlib.pyplot as plt
import polars as pl
from pathlib import Path

from LoT_Implementation.src.config import Config
import LoT_Implementation.src.layout as L
from app_utils import coarsen_and_restore, psnr

@dataclass
class Camera:
    camera_id: int
    model: str
    width: int
    height: int
    params: list

@dataclass
class ImageRecord:
    image_id: int
    qvec: list # world -> camera
    tvec: list
    camera_id: int
    name: str
    xys: torch.Tensor
    point3d_ids: torch.Tensor

def read_cameras_txt(path):
    cameras = {}

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if line == "" or line.startswith("#"):
                continue

            parts = line.split(" ")
            camera_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(p) for p in parts[4:]]

            cameras[camera_id] = Camera(camera_id, model, width, height, params)

    return cameras

def read_image_txt(path):
    images = {}
    lines = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line.startswith("#"):
                continue
            lines.append(line)

    i = 0
    while i + 1 < len(lines):
        pose_line = lines[i]
        pts_line = lines[i + 1]
        i += 2

        parts = pose_line.split(" ", maxsplit=9)
        image_id = int(parts[0])
        qvec = [float(v) for v in parts[1:5]]
        tvec = [float(v) for v in parts[5:8]]
        camera_id = int(parts[8])
        name = parts[9]
        nums = pts_line.split(" ")

        xys = []
        point3d_ids = []
        for k in range(0, len(nums), 3):
            xys.append((float(nums[k]), float(nums[k + 1])))
            point3d_ids.append(int(nums[k + 2]))
        xys = torch.tensor(xys, dtype=torch.float32).reshape(-1, 2)
        point3d_ids = torch.tensor(point3d_ids, dtype=torch.long)
        images[image_id] = ImageRecord(image_id, qvec, tvec, camera_id, name, xys, point3d_ids)

    return images

def read_points3d_txt(path):
    points = {}

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line == "" or line.startswith("#"):
                continue

            parts = line.split(" ")
            point_id = int(parts[0])
            xyz = torch.tensor([float(parts[1]), float(parts[2]), float(parts[3])])
            error = float(parts[7])
            track = parts[8:]
            track_length = len(track) // 2
            points[point_id] = (xyz, track_length, error)

    return points

def keypoint_density_scores(image: ImageRecord, camera: Camera, points3d, cfg: Config, min_track):
    grid = cfg.grid
    keep_xy = [] # reliable keypoints
    for k in range(len(image.point3d_ids)):
        pid = int(image.point3d_ids[k])
        if pid == -1: continue
        if pid not in points3d: continue
        if points3d[pid][1] < min_track: continue
        keep_xy.append(image.xys[k])

    if len(keep_xy) == 0:
        return torch.zeros(grid, grid)
    
    xy = torch.stack(keep_xy)
    col_px = xy[:, 0] * (cfg.canvas_size / camera.width)
    row_px = xy[:, 1] * (cfg.canvas_size / camera.height)
    col = torch.floor(col_px / cfg.patch).long().clamp(0, grid - 1)
    row = torch.floor(row_px / cfg.patch).long().clamp(0, grid - 1)
    flat = row * grid + col
    counts = torch.bincount(flat, minlength=grid*grid).reshape(grid, grid).float()

    counts = counts.float()
    nonzero = counts[counts > 0]
    p95 = torch.quantile(nonzero, 0.95)
    print(len(keep_xy), counts.sum().item())
    return (counts / p95).clamp(max=1.0)

def project_points(xyz, image: ImageRecord, camera: Camera):
    q = torch.tensor(image.qvec, dtype=torch.float32)
    q = q / torch.linalg.norm(q)
    w, x, y, z = q
    R = torch.tensor([[1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y)],
         [2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
         [2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)]])
    t = image.tvec

    cam = xyz @ R.T + t
    depth = cam[:, 2]

    xn = cam[:, 0] / depth
    yn = cam[:, 1] / depth

    if camera.model == "SIMPLE_PINHOLE" or camera.model == "SIMPLE_RADIAL":
        f, cx, cy = camera.params[0:3]
        u = f * xn + cx
        v = f * yn + cy
    elif camera.model == "PINHOLE":
        fx, fy, cx, cy = camera.params[0:4]
        u = fx * xn + cx
        v = fy * yn + cy
    else:
        raise ValueError("Unsupported Camera Model")

    valid = (depth > 0) and (0 <= u < camera.width) and (0 <= v < camera.height)
    return torch.stack([u, v], dim=1), valid

def boxes_from_3d_region(region_xyz, images, cameras):
    boxes = {}
    for image_id, image in images.items():
        camera = cameras[image.camera_id]
        uv, valid = project_points(region_xyz, image, camera)

        if not valid:
            boxes[image_id] = None
            continue
        u_min, u_max = min(uv[:, 0]), max(uv[:, 0])
        v_min, v_max = min(uv[:, 1]), max(uv[:, 1])
        c0, c1 = max(u_min, 0), min(u_max, camera.width)
        r0, r1 = max(v_min, 0), min(v_max, camera.height)

        if c1 <= c0 or r1 <= r0:
            boxes[image_id] = None
        else:
            boxes[image_id] = (r0, c0, r1, c1) # bounding box

    return boxes

def layout_from_depth(depth, focal_depth, r_target, cfg: Config):
    if depth.shape != (cfg.canvas_size, cfg.canvas_size):
        depth = F.interpolate(depth[None, None], size=(cfg.canvas_size, cfg.canvas_size), mode="nearest")[0, 0]

    holes = torch.isnan(depth) or (depth <= 0)
    depth = torch.where(holes, torch.full_like(depth, focal_depth), depth)
    radius = L.blur_radius_field(depth, focal_depth, r_target)
    extent_map = L.extent_map_from_blur(radius, cfg)
    layout = L.tile_from_extent_map(extent_map, cfg)

    return layout

def fine_cells(layout, cfg):
    fine = torch.zeros(cfg.grid, cfg.grid, dtype=torch.bool)
    for rect in layout.rects:
        if rect.h * rect.w == 1:
            fine[rect.r:rect.r + rect.h, rect.c:rect.c + rect.w] = True
    return fine

def analyze_scene(model_dir, image_dir, cfg):
    cameras = read_cameras_txt(Path(model_dir)/"cameras.txt")
    images = read_image_txt(Path(model_dir)/"images.txt")
    points3d = read_points3d_txt(Path(model_dir)/"points3D.txt")

    os.makedirs("results/sfm", exist_ok=True)
    gen_rand = torch.Generator().manual_seed(0)

    rows = []
    for _, image in images.items():
        camera = cameras[image.camera_id]
        img = read_image(str(Path(image_dir)/image.name), mode=ImageReadMode.GRAY)
        img = img.float() / 255.0
        img = F.interpolate(img[None], size=(cfg.canvas_size, cfg.canvas_size), mode="area")
        img = img * 2 - 1

        scores_tex = L.texture_scores(img, cfg)
        make_tex = lambda gain: L.tile_from_detail_map(L.detail_map_from_scores(scores_tex, cfg.smooth_sigma, gain), cfg.detail_thresholds, cfg)
        layout_tex = make_tex(gain=2.0)
        target = layout_tex.budget

        scores_kp = keypoint_density_scores(image, camera, points3d, cfg, min_track=4)
        if not scores_kp.any():
            continue
        make_kp = lambda gain: L.tile_from_detail_map(L.detail_map_from_scores(scores_kp, cfg.smooth_sigma, gain), cfg.detail_thresholds, cfg)
        layout_kp = L.budget_search(make_kp, target, lo=0.1, hi=20, increasing=True)

        flat = scores_tex.flatten()
        scores_rand = flat[torch.randperm(flat.numel(), generator=gen_rand)].reshape(scores_tex.shape)
        make_rand = lambda gain: L.tile_from_detail_map(L.detail_map_from_scores(scores_rand, cfg.smooth_sigma, gain), cfg.detail_thresholds, cfg)
        layout_rand = L.budget_search(make_rand, target, lo=0.1, hi=20, increasing=True)

        counts = [len(layout_tex.rects), len(layout_kp.rects), len(layout_rand.rects)]
        matched = max(counts) / min(counts) <= 1.05

        img0 = img[0]
        psnr_tex = psnr(img0, coarsen_and_restore(img0, layout_tex, cfg))
        psnr_kp = psnr(img0, coarsen_and_restore(img0, layout_kp, cfg))
        psnr_rand = psnr(img0, coarsen_and_restore(img0, layout_rand, cfg))

        fine_tex = fine_cells(layout_tex, cfg)
        fine_kp = fine_cells(layout_kp, cfg)
        def iou(a, b):
            return ((a & b).sum() / (a | b).sum().clamp_min(1)).item()

        overlap = iou(fine_tex, fine_kp)

        chance = []
        gen = torch.Generator().manual_seed(0)
        flat_kp = fine_kp.flatten()
        for _ in range(200):
            perm = torch.randperm(flat.numel(), generator=gen)
            shuffled = flat_kp[perm].reshape(fine_kp.shape)
            chance.append(iou(fine_tex, shuffled))
        chance_mean = sum(chance) / len(chance)

        n_points_used = sum(1 for pid in image.point3d_ids.tolist() if pid != -1 and points3d[pid][1] >= 4)

        rows.append({
            "name": image.name,
            "tokens_tex": len(layout_tex.rects),
            "tokens_kp": len(layout_kp.rects),
            "tokens_rand": len(layout_rand.rects),
            "compression_tex": cfg.grid * cfg.grid / len(layout_tex.rects),
            "compression_kp": cfg.grid * cfg.grid / len(layout_kp.rects),
            "overlap": overlap,
            "chance": chance_mean,
            "n_points_used": n_points_used,
            "matched": matched,
            "psnr_tex": psnr_tex,
            "psnr_kp": psnr_kp,
            "psnr_rand": psnr_rand,
        })

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(img[0, 0], cmap="gray")
        axes[0].set_title(image.name)

        L.plot_layout(layout_tex, cfg, ax=axes[1])
        axes[1].set_title(f"Texture: {len(layout_tex.rects)} tokens")

        L.plot_layout(layout_kp, cfg, ax=axes[2])
        axes[2].set_title(f"Keypoints: {len(layout_kp.rects)} tokens")

        fig.tight_layout()
        fig.savefig(f"results/sfm/{os.path.splitext(image.name)[0]}.png", dpi=120)
        plt.close(fig)

    table = pl.DataFrame(rows)
    table.write_csv("results/sfm/views.csv")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(table["chance"], table["overlap"])
    ax.plot([0, 1], [0, 1], "k--", label="overlap = chance")
    ax.set_xlabel("Overlap expected by chance")
    ax.set_ylabel("Actual overlap (IoU)")
    ax.legend()
    fig.savefig("results/sfm/overlap_vs_chance.png", dpi=150)
    plt.close(fig)

    return {"table": table}

if __name__ == "__main__":
    cfg = Config(canvas_size=256, patch=8)
    analyze_scene("data/text", "data/sfm_images", cfg)