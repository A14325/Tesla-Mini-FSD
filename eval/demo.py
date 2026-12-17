"""Render one closed-loop episode to mp4 (expert by default, or a checkpoint)."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from eval.closed_loop import drive
from eval.render import save_video

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt")
    ap.add_argument("--track", type=int, default=1000)
    ap.add_argument("--episode", type=int, default=777_001)
    ap.add_argument("--out", default="reports/demo.mp4")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    policy = None
    if a.ckpt:
        from eval.policy import TorchPolicy

        policy = TorchPolicy(a.ckpt)
    rec = drive(policy, a.track, a.episode, cfg, record=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    save_video(rec, Path(a.out))
    print({k: v for k, v in rec.items() if not k.startswith("_")})
