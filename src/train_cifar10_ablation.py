"""CIFAR-10 pruning/growth ablation from the pasted 24-config setup.

This runner adds paired random-edge controls and L+5 gap configurations.
It trains all curvature and random configurations across 3 seeds, with
checkpointing, validation selection, held-out test evaluation, and resume.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.datasets import CIFAR10

from curvature_growth import CurvatureGrowth, _SrcPlan, _DstPlan


ARCHITECTURE = "mlp"
SEEDS = (17, 23, 42)
GAP_SPECS = (
    ("upto", 2),
    ("upto", 3),
    ("exact", 3),
    ("upto", 4),
    ("exact", 4),
    ("upto", 5),
    ("exact", 5),
)
PRUNE_TARGETS = (0.3, 0.5, 0.7)
PRUNABLE = ("fc1", "fc2", "fc3", "fc4", "fc5")
GID_BITS = 31


class ReLULinear(nn.Linear):
    def forward(self, x):
        return torch.relu(super().forward(x))


def make_model():
    return nn.Sequential(OrderedDict([
        ("fc1", ReLULinear(3072, 1024)),
        ("fc2", ReLULinear(1024, 768)),
        ("fc3", ReLULinear(768, 512)),
        ("fc4", ReLULinear(512, 384)),
        ("fc5", ReLULinear(384, 256)),
        ("classifier", nn.Linear(256, 10)),
    ]))


class RandomCurvatureGrowth(CurvatureGrowth):
    """CurvatureGrowth with random eligible neuron-to-neuron positions."""

    def _nearest_weight_keys(self, names, hess, elig, geom, dev):
        height, width, channels, offsets = [t.to("cpu") for t in geom]
        pairs = [
            (src, dst)
            for src in range(len(names))
            for dst in range(src + self.min_layer_gap, len(names))
            if (self.max_layer_gap is None or dst - src <= self.max_layer_gap)
            and (self.exact_layer_gap is None or dst - src == self.exact_layer_gap)
            and elig[src, dst]
        ]
        if not pairs:
            return torch.empty(0, dtype=torch.long)

        count = max(20_000, self.max_new_edges * 50)
        generator = torch.Generator().manual_seed(
            self.seed + 104729 * (len(self.events) + 1)
        )
        pair_index = torch.randint(len(pairs), (count,), generator=generator)
        src = torch.tensor([pairs[i][0] for i in pair_index.tolist()])
        dst = torch.tensor([pairs[i][1] for i in pair_index.tolist()])
        units = height * width * channels
        src_unit = torch.empty(count, dtype=torch.long)
        dst_unit = torch.empty(count, dtype=torch.long)
        for i, (s, d) in enumerate(pairs):
            mask = pair_index == i
            src_unit[mask] = torch.randint(
                int(units[s]), (int(mask.sum()),), generator=generator
            )
            dst_unit[mask] = torch.randint(
                int(units[d]), (int(mask.sum()),), generator=generator
            )
        src_gid = offsets[src] + src_unit
        dst_gid = offsets[dst] + dst_unit
        return torch.unique((src_gid << GID_BITS) | dst_gid)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--out-dir", default="./runs/cifar10_ablation")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--stop-frac", type=float, default=0.75)
    parser.add_argument("--batch-size", type=int, default=768)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--plateau-patience", type=int, default=5)
    parser.add_argument("--edge-cap", type=int, default=2_000)
    parser.add_argument("--new-init-scale", type=float, default=0.01)
    parser.add_argument("--new-lr-mult", type=float, default=10.0)
    parser.add_argument("--new-lr-ramp", type=int, default=10)
    parser.add_argument("--curv-samples", type=int, default=16)
    parser.add_argument("--curv-batches", type=int, default=2)
    parser.add_argument("--curv-probes", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--config-names", nargs="+", default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def seed_everything(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def stratified_split(targets, frac, seed):
    rng = np.random.RandomState(seed)
    targets = np.asarray(targets)
    train, val = [], []
    for label in np.unique(targets):
        indices = rng.permutation(np.where(targets == label)[0])
        count = max(1, round(len(indices) * frac))
        val.extend(indices[:count].tolist())
        train.extend(indices[count:].tolist())
    return np.sort(train), np.sort(val)


def normalize_images(images):
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
    std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
    images = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
    return (images - mean) / std


def augment(images, generator, device):
    batch = images.shape[0]
    padded = F.pad(images, (4, 4, 4, 4))
    row = torch.randint(0, 9, (batch,), device=device, generator=generator)
    col = torch.randint(0, 9, (batch,), device=device, generator=generator)
    ar = torch.arange(32, device=device)
    rows = (row[:, None] + ar)[:, None, :, None]
    cols = (col[:, None] + ar)[:, None, None, :]
    batch_i = torch.arange(batch, device=device)[:, None, None, None]
    channel_i = torch.arange(3, device=device)[None, :, None, None]
    output = padded[batch_i, channel_i, rows, cols]
    flip = torch.rand(batch, device=device, generator=generator) < 0.5
    return torch.where(flip[:, None, None, None], output.flip(3), output)


class CurvatureLoader:
    def __init__(self, images, labels, batch_size, generator):
        self.images, self.labels = images, labels
        self.batch_size, self.generator = batch_size, generator

    def __iter__(self):
        while True:
            indices = torch.randint(
                0, len(self.images), (self.batch_size,),
                device=self.images.device, generator=self.generator,
            )
            yield self.images[indices], self.labels[indices]


def prune_to(model, masks, sparsity):
    for name in PRUNABLE:
        weight = getattr(model, name).weight.data
        count = int(sparsity * weight.numel())
        if count < 1:
            continue
        threshold = weight.abs().flatten().kthvalue(count).values
        mask = (weight.abs() > threshold).float() * masks.get(
            name, torch.ones_like(weight)
        )
        masks[name] = mask
        weight.mul_(mask)


def apply_masks(model, masks):
    with torch.no_grad():
        for name, mask in masks.items():
            getattr(model, name).weight.mul_(mask)


def prune_schedule(epoch, target, cutoff):
    progress = min(epoch, cutoff) / cutoff
    return target * (1 - (1 - progress) ** 3)


def hidden_sparsity(model):
    zeros = sum((getattr(model, name).weight == 0).sum().item() for name in PRUNABLE)
    total = sum(getattr(model, name).weight.numel() for name in PRUNABLE)
    return zeros / total


def update_growth_lrs(optimizer, epoch, newly, ramp, multiplier):
    base_lr = optimizer.param_groups[0]["lr"]
    for index, group in enumerate(optimizer.param_groups[1:], start=1):
        if index in newly:
            group["growth_start_epoch"] = epoch
        if "growth_start_epoch" in group:
            progress = min(max(epoch - group["growth_start_epoch"], 0) / ramp, 1.0)
            group["lr"] = base_lr * (
                1.0 + (multiplier - 1.0) * (1.0 - progress)
            )


def atomic_save(obj, path):
    temporary = f"{path}.tmp"
    torch.save(obj, temporary)
    os.replace(temporary, path)


def atomic_json(obj, path):
    temporary = f"{path}.tmp"
    Path(temporary).write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(temporary, path)


@torch.no_grad()
def evaluate(model, images, labels, device, use_amp, amp_dtype):
    model.eval()
    loss_sum, correct = 0.0, 0
    for start in range(0, len(images), 2048):
        batch_images = images[start:start + 2048]
        batch_labels = labels[start:start + 2048]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(batch_images.flatten(1))
            loss = F.cross_entropy(logits, batch_labels, reduction="sum")
        loss_sum += loss.float().item()
        correct += (logits.argmax(1) == batch_labels).sum().item()
    return loss_sum / len(images), correct / len(images)


def config_name(prune, gap, exact, random_control):
    base = "dense" if prune == 0 and gap is None else (
        f"prune{int(prune * 100)}" if prune > 0 else "growth_only"
    )
    if gap is None:
        return base
    prefix = "random_" if random_control else ""
    return f"{prefix}{base}_{'exactL' if exact else 'upToL'}{gap}"


def make_configs():
    configs = []
    for random_control in (False, True):
        for prune in (0.0,) + PRUNE_TARGETS:
            for spec in (None,) + GAP_SPECS:
                if random_control and spec is None:
                    continue
                gap = None if spec is None else spec[1]
                exact = spec is not None and spec[0] == "exact"
                configs.append({
                    "prune": prune,
                    "gap": gap,
                    "exact": exact,
                    "random": random_control,
                    "name": config_name(prune, gap, exact, random_control),
                })
    return configs


def save_growth_state(growth):
    if growth is None:
        return None
    return {
        "src": [
            {
                "name": plan.name,
                "kind": plan.kind,
                "rows": plan.rows.detach().cpu(),
                "dst_names": list(plan.dst_names),
                "sizes": list(plan.sizes),
                "weight": plan.weight.detach().cpu(),
                "event": plan.event,
                "edge_keys": plan.edge_keys.detach().cpu(),
            }
            for plan in growth.src_plans
        ],
        "dst": [
            {
                "name": plan.name,
                "kind": plan.kind,
                "rows": plan.rows.detach().cpu(),
                "n_src": plan.n_src,
                "units": plan.units,
                "event": plan.event,
            }
            for plan in growth.dst_plans
        ],
        "keys": growth._keys.detach().cpu(),
        "events": growth.events,
        "in_counts": {
            name: values.detach().cpu() for name, values in growth._in_counts.items()
        },
        "uoff": dict(growth._uoff),
        "units": dict(growth._units),
        "unext": growth._unext,
    }


def restore_growth_state(growth, state, device):
    if growth is None or state is None:
        return
    src_plans = [
        _SrcPlan(
            item["name"], item["kind"], item["rows"].to(device),
            item["dst_names"], item["sizes"], item["weight"].to(device),
            item["event"], item["edge_keys"].to(device),
        )
        for item in state["src"]
    ]
    dst_plans = [
        _DstPlan(
            item["name"], item["kind"], item["rows"].to(device),
            item["n_src"], item["units"], item["event"],
        )
        for item in state["dst"]
    ]
    growth._register(src_plans, dst_plans)
    growth._keys = state["keys"].detach().cpu()
    growth.events = state["events"]
    growth._in_counts = {
        name: values.detach().cpu() for name, values in state["in_counts"].items()
    }
    growth._uoff = dict(state["uoff"])
    growth._units = dict(state["units"])
    growth._unext = state["unext"]


def safe_grow(growth, epoch, loader, optimizer, scheduler):
    while True:
        try:
            return growth.on_epoch_end(epoch, loader, optimizer, scheduler)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if growth.curvature_samples <= 1:
                return None
            growth.curvature_samples = max(1, growth.curvature_samples // 2)


def make_optimizer(model, growth, checkpoint, args):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    if growth is not None and checkpoint is not None:
        event_params = {}
        for plan in growth.src_plans:
            event_params.setdefault(plan.event, []).append(plan.weight)
        for event in sorted(event_params):
            optimizer.add_param_group({
                "params": event_params[event],
                "lr": args.lr * args.new_lr_mult,
                "weight_decay": args.weight_decay,
                "growth_start_epoch": event,
            })
    return optimizer


def run_config(config, seed, args, data, device, root):
    phase_dir = root / config["name"] / f"seed_{seed}"
    phase_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = phase_dir / "last.pt", phase_dir / "best.pt"
    normalized_args = vars(args).copy()
    normalized_args["resume"] = False
    normalized_args["config_names"] = None
    normalized_args["out_dir"] = None
    normalized_args["seeds"] = None
    normalized_args["epochs"] = None
    normalized_args["batch_size"] = None
    expected = {
        "config": config,
        "seed": seed,
        "args": normalized_args,
    }
    start_epoch, best_accuracy = 0, -1.0
    checkpoint = None
    if args.resume and last_path.exists():
        checkpoint = torch.load(last_path, map_location="cpu", weights_only=True)
        checkpoint_expected = copy.deepcopy(checkpoint["expected"])
        checkpoint_expected["args"]["batch_size"] = None
        if checkpoint_expected != expected:
            raise RuntimeError(f"checkpoint settings differ: {last_path}")

    seed_everything(seed, device)
    model = make_model().to(device)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and amp_dtype == torch.float16)
    criterion = nn.CrossEntropyLoss()
    masks, growth, grown_edges = {}, None, 0
    if config["gap"] is not None:
        manager = RandomCurvatureGrowth if config["random"] else CurvatureGrowth
        growth = manager(
            model,
            loss_fn=lambda m, batch: criterion(m(batch[0].flatten(1)), batch[1]),
            every=1,
            curvature_batches=args.curv_batches,
            curvature_samples=args.curv_samples,
            hutchinson_probes=args.curv_probes,
            min_layer_gap=2,
            max_layer_gap=config["gap"],
            exact_layer_gap=config["gap"] if config["exact"] else None,
            max_new_edges=args.edge_cap,
            init="kaiming_normal",
            init_scale=args.new_init_scale,
            exclude_last=config["gap"] < 5,
            lr_mult=args.new_lr_mult,
            seed=seed,
        )
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        restore_growth_state(growth, checkpoint["growth_state"], device)

    optimizer = make_optimizer(model, growth, checkpoint, args)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=args.plateau_patience,
        min_lr=1e-6,
    )
    if checkpoint is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        masks = checkpoint["masks"]
        grown_edges = checkpoint["grown_edges"]
        start_epoch, best_accuracy = checkpoint["epoch"] + 1, checkpoint["best_accuracy"]
        best_test = checkpoint["best_test"]
        best_epoch = checkpoint["best_epoch"]
        print(f"[{config['name']}/{seed}] resumed at epoch {start_epoch}")

    train_indices, val_indices = stratified_split(
        data["train_targets"], args.val_frac, seed,
    )
    train_images = data["train_images"][train_indices]
    train_labels = data["train_labels"][train_indices]
    val_images = data["train_images"][val_indices]
    val_labels = data["train_labels"][val_indices]
    test_images, test_labels = data["test"]
    train_generator = torch.Generator(device=device).manual_seed(seed)
    curvature_generator = torch.Generator(device=device).manual_seed(seed + 1)
    if checkpoint is not None:
        train_generator.set_state(checkpoint["train_generator_state"])
        curvature_generator.set_state(checkpoint["curvature_generator_state"])
    curvature_loader = CurvatureLoader(
        train_images, train_labels, args.curv_samples, curvature_generator,
    )
    cutoff = int(round(args.epochs * args.stop_frac))
    num_train = len(train_images) // args.batch_size * args.batch_size
    if checkpoint is None:
        best_test = 0.0
        best_epoch = 0

    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        model.train()
        permutation = torch.randperm(
            len(train_images), device=device, generator=train_generator
        )[:num_train].view(-1, args.batch_size)
        for batch_indices in permutation:
            images = augment(train_images[batch_indices], train_generator, device)
            labels = train_labels[batch_indices]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = criterion(model(images.flatten(1)), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if masks:
                apply_masks(model, masks)

        newly_added = set()
        if epoch + 1 <= cutoff:
            if config["prune"] > 0:
                prune_to(
                    model, masks,
                    prune_schedule(epoch + 1, config["prune"], cutoff),
                )
            if growth is not None:
                old = len(optimizer.param_groups)
                info = safe_grow(growth, epoch, curvature_loader, optimizer, scheduler)
                newly_added = set(range(old, len(optimizer.param_groups)))
                if info is not None:
                    grown_edges += info["n_new_edges"]

        _, val_accuracy = evaluate(
            model, val_images, val_labels, device, use_amp, amp_dtype,
        )
        _, test_accuracy = evaluate(
            model, test_images, test_labels, device, use_amp, amp_dtype,
        )
        scheduler.step(val_accuracy)
        update_growth_lrs(
            optimizer, epoch, newly_added, args.new_lr_ramp, args.new_lr_mult,
        )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_test = test_accuracy
            best_epoch = epoch + 1

        saved = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "masks": masks,
            "grown_edges": grown_edges,
            "batch_size": args.batch_size,
            "epoch": epoch,
            "best_accuracy": best_accuracy,
            "best_test": best_test,
            "best_epoch": best_epoch,
            "growth_state": save_growth_state(growth),
            "train_generator_state": train_generator.get_state(),
            "curvature_generator_state": curvature_generator.get_state(),
            "expected": expected,
        }
        if val_accuracy >= best_accuracy:
            atomic_save(saved, best_path)
        atomic_save(saved, last_path)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(
                f"[{config['name']} s{seed}] {epoch + 1:3d}/{args.epochs} "
                f"val={val_accuracy * 100:.2f} sparsity={hidden_sparsity(model) * 100:.1f}% "
                f"edges={grown_edges:,} lr={optimizer.param_groups[0]['lr']:.2e} "
                f"{time.time() - started:.1f}s",
                flush=True,
            )

    if growth is not None:
        growth.remove()
    result = {
        "name": config["name"],
        "prune": config["prune"],
        "gap": config["gap"],
        "exact": config["exact"],
        "random": config["random"],
        "seed": seed,
        "best_val": best_accuracy,
        "test_at_best_val": best_test,
        "best_epoch": best_epoch,
        "final_sparsity": hidden_sparsity(model),
        "grown_edges": grown_edges,
        "batch_size": args.batch_size,
    }
    del model, optimizer, growth
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def load_data(args, device):
    train_set = CIFAR10(args.data_dir, train=True, download=True)
    test_set = CIFAR10(args.data_dir, train=False, download=True)
    train_images = normalize_images(train_set.data).to(device)
    train_labels = torch.tensor(train_set.targets, device=device)
    test_images = normalize_images(test_set.data).to(device)
    test_labels = torch.tensor(test_set.targets, device=device)
    return {
        "train_images": train_images,
        "train_labels": train_labels,
        "train_targets": train_set.targets,
        "test": (test_images, test_labels),
    }


def main():
    args = parse_args()
    root = Path(args.out_dir)
    root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_data(args, device)
    configs = make_configs()
    if args.config_names:
        selected = set(args.config_names)
        configs = [config for config in configs if config["name"] in selected]
        missing = selected - {config["name"] for config in configs}
        if missing:
            raise ValueError(f"unknown config names: {sorted(missing)}")
    results_path = root / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    done = {(row["name"], row["seed"]) for row in results}

    print(
        f"{len(configs)} configs x {len(args.seeds)} seeds = "
        f"{len(configs) * len(args.seeds)} runs",
        flush=True,
    )
    for seed in args.seeds:
        for config in configs:
            if (config["name"], seed) in done:
                continue
            result = run_config(config, seed, args, data, device, root)
            results.append(result)
            atomic_json(results, results_path)
            print(
                f">> {config['name']} seed={seed}: "
                f"test@bestval={result['test_at_best_val'] * 100:.2f} "
                f"best_val={result['best_val'] * 100:.2f}",
                flush=True,
            )

    summary = {}
    for config in configs:
        rows = [r for r in results if r["name"] == config["name"]]
        if not rows:
            continue
        values = [r["test_at_best_val"] * 100 for r in rows]
        summary[config["name"]] = {
            "mean_test": float(np.mean(values)),
            "std_test": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "seed_results": values,
            "n": len(rows),
        }
    dense = summary.get("dense", {}).get("mean_test")
    if dense is not None:
        for values in summary.values():
            values["delta_vs_dense_pp"] = values["mean_test"] - dense
    atomic_json(summary, root / "summary.json")
    print(f"Results saved under {root}", flush=True)


if __name__ == "__main__":
    main()
