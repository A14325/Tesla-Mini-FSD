"""M1: dataset statistics report (markdown)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def summarize(data_dir: str) -> str:
    files = sorted(Path(data_dir).glob("*.npz"))
    eps = [dict(np.load(f)) for f in files]
    sp = np.concatenate([e["speed"] for e in eps])
    vt = np.concatenate([e["target_speed"] for e in eps])
    aux = np.concatenate([e["aux"] for e in eps])
    path_end = np.concatenate([e["path"][:, -1] for e in eps])
    bearing = np.arctan2(path_end[:, 1], path_end[:, 0])
    n = len(sp)
    lines = [
        f"# Dataset stats: `{data_dir}`", "",
        f"- episodes: {len(eps)} (with lead vehicle: {sum(int(e['has_lead']) for e in eps)})",
        f"- frames: {n} ({n * 0.1 / 3600:.2f} h of driving at 10 Hz)",
        f"- ego speed m/s: mean {sp.mean():.2f}, p5 {np.percentile(sp, 5):.2f}, p95 {np.percentile(sp, 95):.2f}",
        f"- target speed m/s: mean {vt.mean():.2f}; frames with target < 2 m/s (stopping): {(vt < 2).mean():.1%}",
        f"- |lateral offset| m: mean {np.abs(aux[:, 0]).mean():.2f}, p95 {np.percentile(np.abs(aux[:, 0]), 95):.2f}",
        f"- frames with a lead car within 40 m: {(aux[:, 2] < 40).mean():.1%}",
        f"- lane departures from injected noise: {sum(int(e['lane_departures']) for e in eps)}, "
        f"off-road: {sum(int(e['crashed']) for e in eps)}, collisions: {sum(int(e['collided']) for e in eps)}",
        "", "| path direction (15 m ahead) | frames | share |", "|---|---|---|",
    ]
    for name, mask in (("left", bearing > 0.15), ("straight", np.abs(bearing) <= 0.15), ("right", bearing < -0.15)):
        lines.append(f"| {name} | {int(mask.sum())} | {mask.mean():.1%} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    text = summarize(a.data_dir)
    print(text)
    if a.out:
        Path(a.out).write_text(text)
