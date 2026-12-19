"""
Evaluation metrics:
1. Classifier accuracy on class-conditional samples: Is digit recognizable?
2. Foreground vs. background denoising error at noise levels
3. Does subject land in fine-token region?
4. Cost: parameter count, analytic FLOPs, measured wall-clock
"""
import torch
import torch.nn as nn
import torch.optim as optim
from LoT_Implementation.src.config import Config
from pathlib import Path
from LoT_Implementation.src.data import CanvasSampler
import LoT_Implementation.src.flow as flow

def make_classifier(cfg: Config) -> nn.Module:
    feat = 64 * (cfg.canvas_size // 8) ** 2
    return nn.Sequential(
        nn.Conv2d(in_channels=cfg.channels, out_channels=16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(feat, cfg.num_classes)
    )
 
def train_classifier(sampler, cfg: Config, device, steps: int = 1000) -> nn.Module:
    path = Path("results/classifier.pt")
    model = make_classifier(cfg).to(device)

    if path.is_file():
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        return model

    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()

    for _ in range(steps):
        batch = sampler.sample_batch(cfg.batch_size)
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits = model(images)
        loss = loss_fn(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    test_sampler = CanvasSampler(cfg, train=False)
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for _ in range(20):
            batch = test_sampler.sample_batch(cfg.batch_size)
            preds = model(batch["image"].to(device)).argmax(dim=1)
            correct += (preds == batch["label"].to(device)).sum()
            total += cfg.batch_size
    print("Held-out accuracy: ", correct / total)

    torch.save(model.state_dict(), path)
    return model
 
@torch.no_grad()
def class_accuracy(classifier: nn.Module, samples: torch.Tensor, labels: torch.Tensor) -> float:
    classifier.eval()
    device = next(classifier.parameters()).device

    logits = classifier(samples.to(device))
    preds = logits.argmax(dim=1)
    matches = (preds == labels.to(device))
    return matches.float().mean().item()
 
@torch.no_grad()
def foreground_background_error(velocity_fn, batch: dict, t_values, device, generator=None) -> dict:
    x0 = batch["image"].to(device)
    mask = batch["mask"].to(device)[:, None]
    B = x0.shape[0]
    eps = torch.randn(x0.shape, generator=generator).to(device)
    result = {"fg": {}, "bg": {}}

    for t_val in t_values:
        t = torch.full(B, t_val, device=device)
        z_t = flow.add_noise(x0, eps, t)
        u_hat = velocity_fn(z_t, t)
        x0_hat = flow.x0_from_velocity(z_t, u_hat, t)
        sq_err = (x0_hat - x0) ** 2

        result["fg"][t_val] = sq_err[mask].mean().item() # fg - digit pixels
        result["bg"][t_val] = sq_err[~mask].mean().item() # bg - background

    return result

@torch.no_grad()
def target_region_coverage(samples: torch.Tensor, target_boxes, classifier: nn.Module, ink_threshold: float = -0.5) -> dict:
    B = samples.shape[0]
    M = samples[:, 0] > ink_threshold
    coverages = [] # coverage of pixels of digit (identifying if ink is the real digit)
    detected = []

    for i in range(B):
        r0, c0, r1, c1 = target_boxes[i].tolist()
        area = M[i].sum()
        logits = classifier(samples[i:i+1]).to(next(classifier.parameters()).device)
        is_detected = bool(area >= 30 and torch.softmax(logits, dim=1).max() > 0.5)
        if is_detected:
            inside = M[i, r0:r1, c0:c1].sum() # ink pixels within the target box defined
            cov = inside / area
        else:
            cov = 0
        detected.append(is_detected)
        coverages.append(cov)

    return {"detection": torch.tensor(detected).float().mean(), "coverage": torch.tensor(coverages).float().mean()}
 
def estimate_transformer_flops(num_tokens: int, width: int, depth: int, mlp_ratio: float) -> float:
    # Convention: one multiply-add as 1 MAC instead of 2 FLOPs
    N, d, r = num_tokens, width, mlp_ratio
    # per block in MACs
    proj = 4 * N * d * d # Q, K, V, output
    scores = N * N * d # Q*K^T
    mix = N * N * d # V
    mlp = 2 * N * d * (r * d)

    per_block = proj + scores + mix + mlp
    return depth * per_block



