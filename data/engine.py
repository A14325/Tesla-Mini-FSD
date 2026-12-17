"""M4: data engine loop = DAgger + hard-example re-collection + fine-tuning.

Each iteration:
  1. DAgger: the current policy drives on training tracks; the expert labels every state
     the POLICY visits (so the data covers the policy's own mistakes).
  2. Hard examples: episodes where the policy scored < 1.0 are re-driven by the noisy
     expert with new seeds on the same track, giving more recovery data where it failed.
  3. Fine-tune from the current checkpoint on all data collected so far.
  4. Closed-loop evaluation on the unseen tracks, logged per iteration.

    python -m data.engine --ckpt runs/video_aux/model.pt --out runs/engine
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import yaml

from data.collect import run_episode
from eval.closed_loop import evaluate
from eval.metrics import aggregate
from eval.policy import TorchPolicy
from model.train import train

_POLICY: TorchPolicy | None = None


def _init(ckpt: str) -> None:
    global _POLICY
    torch.set_num_threads(1)
    _POLICY = TorchPolicy(ckpt)


def _dagger_job(args: tuple[int, int, dict, float, str]) -> tuple[int, float, str]:
    track, ep_seed, cfg, beta, out = args
    ep = run_episode(track, ep_seed, cfg, policy=_POLICY, beta=beta, noise=False)
    path = Path(out) / f"t{track:04d}_e{ep_seed}.npz"
    np.savez_compressed(path, **ep)  # type: ignore[arg-type]  # numpy stub limitation
    return track, float(ep["driving_score"]), str(path)


def _expert_job(args: tuple[int, int, dict, str]) -> str:
    track, ep_seed, cfg, out = args
    path = Path(out) / f"t{track:04d}_e{ep_seed}.npz"
    ep = run_episode(track, ep_seed, cfg, noise=True)
    np.savez_compressed(path, **ep)  # type: ignore[arg-type]  # numpy stub limitation
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", nargs="+", default=["datasets/v1"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--hard-repeats", type=int, default=2)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    d = cfg["dagger"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dirs, ckpt, log = list(a.data), a.ckpt, []
    rng = np.random.default_rng(cfg["seed"])
    lo, hi = cfg["train_tracks"]
    for it in range(d["iterations"]):
        dag_dir, hard_dir = out / f"iter{it}_dagger", out / f"iter{it}_hard"
        dag_dir.mkdir(exist_ok=True)
        hard_dir.mkdir(exist_ok=True)
        tracks = rng.integers(lo, hi, size=d["episodes_per_iter"])
        jobs = [(int(t), 500_000 + it * 10_000 + i, cfg, d["beta"], str(dag_dir)) for i, t in enumerate(tracks)]
        with Pool(a.workers, initializer=_init, initargs=(ckpt,)) as pool:
            rolled = pool.map(_dagger_job, jobs)
        failed = sorted({t for t, score, _ in rolled if score < 1.0})
        hard_jobs = [(t, 900_000 + it * 10_000 + t * 10 + r, cfg, str(hard_dir))
                     for t in failed for r in range(a.hard_repeats)]
        with Pool(a.workers) as pool:
            pool.map(_expert_job, hard_jobs)
        data_dirs += [str(dag_dir), str(hard_dir)]
        run_dir = out / f"iter{it}_model"
        ft_cfg = {**cfg, "train": {**cfg["train"], "epochs": d["finetune_epochs"], "lr": d["finetune_lr"]}}
        train(ft_cfg, data_dirs, run_dir, init=Path(ckpt))
        ckpt = str(run_dir / "model.pt")
        summary = aggregate(evaluate(TorchPolicy(ckpt), cfg))
        entry = {"iteration": it, "policy_rollout_score_train": float(np.mean([s for _, s, _ in rolled])),
                 "failed_tracks": failed, "hard_episodes": len(hard_jobs), "eval": summary}
        log.append(entry)
        (out / "engine_log.json").write_text(json.dumps(log, indent=2))
        print(json.dumps({"iteration": it, **summary["overall"]}), flush=True)


if __name__ == "__main__":
    main()
