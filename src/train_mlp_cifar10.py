"""Matched CIFAR-10 MLP experiment: baseline first, then curvature-guided skip growth.

Run:
    ~/torch/bin/python train_mlp_cifar10.py

The two runs use the same saved initialization and stratified train/validation split.
The test set is evaluated only after both runs finish. Growth connects linear layers
two layers apart through epoch 75, then permits distances two and three.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import CIFAR10

from curvature_growth import CurvatureGrowth


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--out-dir", default="./runs/mlp_cifar10_comparison")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 23, 42],
                        help="matched seeds; baseline and growth share each seed's exact initialization")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--plateau-patience", type=int, default=5)
    parser.add_argument("--max-new-edges", type=int, default=2_000)
    parser.add_argument("--new-init-scale", type=float, default=0.01,
                        help="scale for He initialization of added edge weights")
    parser.add_argument("--new-lr-mult", type=float, default=10.0,
                        help="initial new-edge LR as a multiple of the base LR")
    parser.add_argument("--new-lr-ramp-epochs", type=int, default=10,
                        help="linearly ramp new-edge LR down to the base LR")
    parser.add_argument("--curv-samples", type=int, default=16)
    parser.add_argument("--curv-batches", type=int, default=2)
    parser.add_argument("--curv-probes", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


class ReLULinear(nn.Linear):
    def forward(self, input):
        return torch.relu(super().forward(input))


def make_model():
    # 4.6M parameters: a substantial but still modest fully-connected CIFAR-10 model.
    return nn.Sequential(OrderedDict([
        ("fc1", ReLULinear(3 * 32 * 32, 1024)),
        ("fc2", ReLULinear(1024, 768)),
        ("fc3", ReLULinear(768, 512)),
        ("fc4", ReLULinear(512, 384)),
        ("fc5", ReLULinear(384, 256)),
        ("classifier", nn.Linear(256, 10)),
    ]))


def stratified_split(targets, val_fraction: float, seed: int):
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1")
    labels = torch.as_tensor(targets)
    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices = [], []
    for label in torch.unique(labels, sorted=True):
        indices = torch.where(labels == label)[0]
        indices = indices[torch.randperm(len(indices), generator=generator)].tolist()
        n_val = max(1, round(len(indices) * val_fraction))
        val_indices.extend(indices[:n_val])
        train_indices.extend(indices[n_val:])
    return sorted(train_indices), sorted(val_indices)


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loaders(args):
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)
    train_transform = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
    eval_transform = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    base = CIFAR10(args.data_dir, train=True, download=True, transform=train_transform)
    train_indices, val_indices = stratified_split(base.targets, args.val_fraction, args.seed)
    val_base = copy.copy(base)
    val_base.transform = eval_transform
    test = CIFAR10(args.data_dir, train=False, download=True, transform=eval_transform)

    kw = {
        "num_workers": args.workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.workers > 0,
        "worker_init_fn": seed_worker,
    }
    if args.workers > 0:
        kw["prefetch_factor"] = 2
    train_generator = torch.Generator().manual_seed(args.seed)
    curv_generator = torch.Generator().manual_seed(args.seed + 1)
    train_loader = DataLoader(
        Subset(base, train_indices), batch_size=args.batch_size, shuffle=True, drop_last=True,
        generator=train_generator, **kw,
    )
    val_loader = DataLoader(Subset(val_base, val_indices), batch_size=args.batch_size * 2, **kw)
    test_loader = DataLoader(test, batch_size=args.batch_size * 2, **kw)
    curv_loader = DataLoader(
        Subset(base, train_indices), batch_size=args.curv_samples, shuffle=True, drop_last=True,
        num_workers=0, generator=curv_generator,
    )
    return train_loader, val_loader, test_loader, curv_loader


def model_batch_loss(model, batch, criterion):
    images, labels = batch[0], batch[1]
    return criterion(model(images.flatten(1)), labels)


def run_epoch(model, loader, criterion, device, use_amp, amp_dtype, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss = torch.zeros((), device=device)
    total_correct = torch.zeros((), device=device)
    total = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(images.flatten(1))
                loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            total_loss += loss.detach().float() * labels.shape[0]
            total_correct += (logits.argmax(dim=1) == labels).sum()
            total += labels.shape[0]
    if total == 0:
        raise RuntimeError("DataLoader produced no samples")
    return total_loss.item() / total, total_correct.item() / total


def atomic_save(obj, path):
    temporary_path = f"{path}.tmp"
    torch.save(obj, temporary_path)
    os.replace(temporary_path, path)


def normalized_args(args):
    result = vars(args).copy()
    result["resume"] = False
    return result


def growth_lr_multiplier(age: int, ramp_epochs: int, initial_multiplier: float):
    progress = min(max(age, 0) / ramp_epochs, 1.0)
    return 1.0 + (initial_multiplier - 1.0) * (1.0 - progress)


def update_growth_lrs(optimizer, epoch: int, newly_added: set[int], ramp_epochs: int, initial_multiplier: float):
    base_lr = optimizer.param_groups[0]["lr"]
    for index, group in enumerate(optimizer.param_groups[1:], start=1):
        if index in newly_added:
            group["growth_start_epoch"] = epoch
            group["growth_lr_mult"] = initial_multiplier
            group["growth_lr_ramp_epochs"] = ramp_epochs
        if "growth_start_epoch" in group:
            age = epoch - group["growth_start_epoch"]
            multiplier = growth_lr_multiplier(age, ramp_epochs, initial_multiplier)
            group["lr"] = base_lr * multiplier


def make_growth(model, criterion, args):
    return CurvatureGrowth(
        model,
        loss_fn=lambda m, batch: model_batch_loss(m, batch, criterion),
        every=1,
        curvature_batches=args.curv_batches,
        curvature_samples=args.curv_samples,
        hutchinson_probes=args.curv_probes,
        min_layer_gap=2,
        max_layer_gap=2,
        max_new_edges=args.max_new_edges,
        init="kaiming_normal",
        init_scale=args.new_init_scale,
        lr_mult=args.new_lr_mult,
        seed=args.seed,
    )


def safe_grow(growth, epoch, curv_loader, optimizer, scheduler):
    while True:
        try:
            return growth.on_epoch_end(epoch, curv_loader, optimizer, scheduler)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            current = growth.curvature_samples or curv_loader.batch_size
            if current <= 1:
                print("  [growth] OOM at one curvature sample; skipping this event")
                return None
            growth.curvature_samples = max(1, current // 2)
            print(f"  [growth] OOM; retrying with {growth.curvature_samples} curvature sample(s)")


def train_phase(name, initial_state, args, device):
    phase_dir = Path(args.out_dir) / name
    phase_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, _, curv_loader = make_loaders(args)
    seed_everything(args.seed)
    model = make_model().to(device)
    model.load_state_dict(initial_state)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=args.plateau_patience, min_lr=1e-6,
    )
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    growth = make_growth(model, criterion, args) if name == "growth" else None
    last_path, best_path = phase_dir / "last.pt", phase_dir / "best.pt"
    start_epoch, best_acc = 0, -1.0

    if args.resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        if checkpoint["args"] != normalized_args(args):
            raise SystemExit(f"{name} checkpoint settings differ from this run; use matching settings")
        model.load_state_dict(checkpoint["model"])
        if growth is not None and checkpoint["growth"] is not None:
            growth.load_state_dict(checkpoint["growth"], optimizer=optimizer, scheduler=scheduler)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch, best_acc = checkpoint["epoch"] + 1, checkpoint["best_acc"]
        print(f"[{name}] resumed at epoch {start_epoch}")

    print(f"[{name}] parameters={sum(p.numel() for p in model.parameters()):,} device={device}")
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, use_amp, amp_dtype, optimizer, scaler,
        )
        new_group_indices = set()
        if growth is not None and epoch + 1 < args.epochs:
            growth.max_layer_gap = 2 if epoch + 1 <= 75 else 3
            old_group_count = len(optimizer.param_groups)
            info = safe_grow(growth, epoch, curv_loader, optimizer, scheduler)
            new_group_indices = set(range(old_group_count, len(optimizer.param_groups)))
            if info is not None:
                print(f"  [growth] epoch={epoch + 1} max_gap={growth.max_layer_gap} "
                      f"new_edges={info['n_new_edges']:,}")
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, use_amp, amp_dtype)
        scheduler.step(val_acc)
        update_growth_lrs(
            optimizer, epoch, new_group_indices, args.new_lr_ramp_epochs, args.new_lr_mult,
        )
        elapsed = time.time() - started
        print(
            f"[{name}] {epoch + 1:3d}/{args.epochs} "
            f"train={train_loss:.4f}/{train_acc * 100:.2f}% "
            f"val={val_loss:.4f}/{val_acc * 100:.2f}% "
            f"lr={optimizer.param_groups[0]['lr']:.6g} time={elapsed:.1f}s"
        )
        if val_acc > best_acc:
            best_acc = val_acc
            atomic_save({
                "model": model.state_dict(),
                "growth": growth.state_dict() if growth is not None else None,
                "epoch": epoch,
                "best_acc": best_acc,
                "args": normalized_args(args),
            }, best_path)
        atomic_save({
            "model": model.state_dict(),
            "growth": growth.state_dict() if growth is not None else None,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_acc": best_acc,
            "args": normalized_args(args),
        }, last_path)
    return best_path


def evaluate_checkpoint(name, checkpoint_path, args, device):
    _, _, test_loader, _ = make_loaders(args)
    model = make_model().to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    if checkpoint["growth"] is not None:
        growth = make_growth(model, nn.CrossEntropyLoss(), args)
        growth.load_state_dict(checkpoint["growth"])
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    loss, accuracy = run_epoch(
        model, test_loader, nn.CrossEntropyLoss(), device, use_amp, amp_dtype,
    )
    print(f"[{name}] held-out test: loss={loss:.4f} accuracy={accuracy * 100:.2f}%")
    return {"loss": loss, "accuracy": accuracy, "best_val_accuracy": checkpoint["best_acc"]}


def main():
    args = parse_args()
    if args.epochs < 77:
        raise ValueError("use at least 77 epochs so the distance-3 growth phase is trained")
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("batch-size must be positive; workers cannot be negative")
    if args.curv_samples < 1 or args.curv_batches < 1 or args.curv_probes < 1:
        raise ValueError("curvature sample, batch, and probe counts must be positive")
    if args.max_new_edges < 1 or args.new_lr_mult < 1 or args.new_lr_ramp_epochs < 1:
        raise ValueError("max-new-edges and LR ramp must be positive; new-lr-mult must be >= 1")
    if args.new_init_scale <= 0 or args.lr <= 0 or args.weight_decay < 0:
        raise ValueError("new-init-scale and lr must be positive; weight-decay cannot be negative")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction must be between 0 and 1")
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must contain unique integer seeds")
    os.makedirs(args.data_dir, exist_ok=True)
    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    config = normalized_args(args)
    if config_path.exists():
        existing_config = json.loads(config_path.read_text())
        if existing_config != config:
            raise SystemExit(f"experiment settings differ from {config_path}; choose a fresh --out-dir")
    else:
        temporary_path = config_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(config, indent=2) + "\n")
        os.replace(temporary_path, config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    summary_path = root / "summary.json"
    if args.resume and summary_path.exists():
        print(f"Existing final results: {summary_path}; test sets will not be evaluated again.")
        return

    seed_results = []
    checkpoints = []
    for seed in args.seeds:
        seed_args = copy.copy(args)
        seed_args.seed = seed
        seed_args.out_dir = str(root / f"seed_{seed}")
        seed_root = Path(seed_args.out_dir)
        initial_path = seed_root / "initial.pt"
        seed_root.mkdir(parents=True, exist_ok=True)
        if args.resume and initial_path.exists():
            initial_state = torch.load(initial_path, map_location="cpu", weights_only=True)["model"]
        else:
            seed_everything(seed)
            initial_state = make_model().state_dict()
            atomic_save({"model": initial_state, "seed": seed}, initial_path)

        baseline_path = train_phase("baseline", initial_state, seed_args, device)
        growth_path = train_phase("growth", initial_state, seed_args, device)
        checkpoints.append((seed, baseline_path, growth_path, seed_args))

    for seed, baseline_path, growth_path, seed_args in checkpoints:
        seed_result = {
            "seed": seed,
            "baseline": evaluate_checkpoint("baseline", baseline_path, seed_args, device),
            "growth": evaluate_checkpoint("growth", growth_path, seed_args, device),
        }
        seed_result["growth_minus_baseline_percentage_points"] = (
            seed_result["growth"]["accuracy"] - seed_result["baseline"]["accuracy"]
        ) * 100
        seed_results.append(seed_result)
        results_path = Path(seed_args.out_dir) / "results.json"
        temporary_path = results_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(seed_result, indent=2) + "\n")
        os.replace(temporary_path, results_path)

    deltas = [result["growth_minus_baseline_percentage_points"] for result in seed_results]
    summary = {
        "seeds": seed_results,
        "mean_growth_minus_baseline_percentage_points": float(np.mean(deltas)),
        "std_growth_minus_baseline_percentage_points": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
        "growth_policy": {
            "epochs_1_to_75_max_layer_gap": 2,
            "epochs_76_onward_max_layer_gap": 3,
            "min_layer_gap": 2,
            "edge_cap_per_event": args.max_new_edges,
            "new_init_scale": args.new_init_scale,
            "new_lr_multiplier": args.new_lr_mult,
            "new_lr_ramp_epochs": args.new_lr_ramp_epochs,
        },
        "determinism_note": "CUDA scatter-add used by injected edges may be nondeterministic.",
    }
    temporary_path = summary_path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(summary, indent=2) + "\n")
    os.replace(temporary_path, summary_path)
    print(f"mean growth minus baseline test accuracy: "
          f"{summary['mean_growth_minus_baseline_percentage_points']:+.2f} percentage points")
    print(f"Results and checkpoints: {root}")


if __name__ == "__main__":
    main()
