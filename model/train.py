"""M2: training entry point. Runs on one process or under torchrun (DDP).

    python -m model.train --data datasets/v1 --out runs/video_aux
    torchrun --nproc_per_node=2 -m model.train --data datasets/v1 --out runs/ddp   # DDP
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from model.dataset import DrivingDataset
from model.net import DrivingPolicy


def split_files(data_dirs: list[str], val_fraction: float, seed: int) -> tuple[list[Path], list[Path]]:
    """Split by TRACK so validation towns are never seen in training."""
    files = sorted(f for d in data_dirs for f in Path(d).glob("*.npz"))
    tracks = sorted({f.name.split("_")[0] for f in files})
    rng = np.random.default_rng(seed)
    n_val = max(1, int(round(len(tracks) * val_fraction)))
    val_tracks = set(rng.choice(tracks, size=n_val, replace=False))
    return ([f for f in files if f.name.split("_")[0] not in val_tracks],
            [f for f in files if f.name.split("_")[0] in val_tracks])


def loss_fn(out: tuple, b: dict[str, torch.Tensor], t: dict) -> torch.Tensor:
    path, v, aux = out
    F = torch.nn.functional
    loss = F.l1_loss(path, b["path"]) + t["speed_weight"] * F.l1_loss(v, b["target_speed"])
    if aux is not None:
        loss = loss + t["aux_weight"] * F.l1_loss(aux, b["aux"])
    return loss


def git_hash() -> str:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        return subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "no-git"


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader) -> dict[str, float]:
    """Open-loop metrics: path ADE/FDE (m) and target-speed MAE (m/s)."""
    model.eval()
    sums = {"ade": 0.0, "fde": 0.0, "speed_mae": 0.0}
    n = 0
    for b in loader:
        path, v, _ = model(b["image"], b["speed"])
        err = torch.linalg.norm(path - b["path"], dim=-1)
        sums["ade"] += float(err.mean(1).sum())
        sums["fde"] += float(err[:, -1].sum())
        sums["speed_mae"] += float((v - b["target_speed"]).abs().sum())
        n += len(path)
    return {k: x / n for k, x in sums.items()}


def train(cfg: dict, data_dirs: list[str], out: Path, init: Path | None = None) -> dict:
    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    torch.manual_seed(cfg["seed"] + rank)
    np.random.seed(cfg["seed"] + rank)
    if distributed:
        torch.set_num_threads(max(1, (os.cpu_count() or 1) // world))

    m, t = cfg["model"], cfg["train"]
    tr_files, va_files = split_files(data_dirs, t["val_fraction"], cfg["seed"])
    tr_ds = DrivingDataset(tr_files, m["frames"], m["frame_stride"], augment=True)
    va_ds = DrivingDataset(va_files, m["frames"], m["frame_stride"])
    sampler: DistributedSampler | None = DistributedSampler(tr_ds, seed=cfg["seed"]) if distributed else None
    tr_dl = DataLoader(tr_ds, batch_size=t["batch_size"] // world, shuffle=sampler is None, sampler=sampler,
                       num_workers=0, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=256)

    model = DrivingPolicy(frames=m["frames"], aux=m["aux"])
    if init is not None:
        model.load_state_dict(torch.load(init, map_location="cpu")["model"])
    net = DDP(model) if distributed else model
    opt = torch.optim.AdamW(net.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=t["lr"], total_steps=t["epochs"] * len(tr_dl))

    history = []
    for epoch in range(t["epochs"]):
        if sampler is not None:
            sampler.set_epoch(epoch)
        net.train()
        t0, loss_sum = time.time(), 0.0
        for b in tr_dl:
            loss = loss_fn(net(b["image"], b["speed"]), b, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item()
        if rank == 0:
            val = evaluate(model, va_dl)
            history.append({"epoch": epoch, "train_loss": loss_sum / len(tr_dl), **val, "sec": time.time() - t0})
            print(json.dumps(history[-1]), flush=True)

    result = {}
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "cfg": cfg}, out / "model.pt")
        result = {"final": history[-1], "history": history, "config": cfg, "git": git_hash(),
                  "world_size": world, "train_frames": len(tr_ds), "val_frames": len(va_ds),
                  "data": data_dirs, "params": sum(p.numel() for p in model.parameters())}
        (out / "metrics.json").write_text(json.dumps(result, indent=2))
    if distributed:
        dist.destroy_process_group()
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, help="override model.frames")
    ap.add_argument("--no-aux", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--init", help="checkpoint to fine-tune from")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.frames:
        cfg["model"]["frames"] = a.frames
    if a.no_aux:
        cfg["model"]["aux"] = False
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    train(cfg, a.data, Path(a.out), Path(a.init) if a.init else None)


if __name__ == "__main__":
    main()
