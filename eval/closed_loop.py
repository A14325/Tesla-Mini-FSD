"""M3: closed-loop evaluation on unseen tracks, with per-scenario metrics and failure videos.

    python -m eval.closed_loop --ckpt runs/video_aux/model.pt --out reports/m3_video_aux
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from data.collect import make_env
from eval.metrics import aggregate, scenario_of
from eval.render import save_video
from sim.env import driving_score, route_completion
from sim.expert import control, expert_plan
from sim.track import make_track


def drive(policy, track_seed: int, episode_seed: int, cfg: dict, record: bool = False) -> dict:
    """One lap with `policy` (None = expert). Returns metrics and optionally frames."""
    rng = np.random.default_rng(episode_seed)
    track = make_track(track_seed)
    env = make_env(track, rng, episode_seed, cfg)
    history: list[np.ndarray] = []
    preds: list[tuple[np.ndarray, float]] = []
    leads: list = []
    while not env.done:
        history.append(env.observe())
        plan = expert_plan(track, env.state, env.lead) if policy is None else policy(env, history)
        preds.append(plan)
        leads.append(env.lead_box())
        env.step(*control(plan[0], plan[1], env.state.v))
    s = env.stats
    out = {
        "track_seed": track_seed, "episode_seed": episode_seed,
        "route_completion": route_completion(s, env.route_length),
        "driving_score": driving_score(s, env.route_length),
        "lane_departures": s.lane_departures, "crashed": s.crashed, "collided": s.collided,
        "timed_out": s.timed_out, "steps": s.steps,
        "scenario": scenario_of(track, env.weather, env.lead is not None),
    }
    if record:
        out.update(_frames=history, _preds=preds, _traj=s.trajectory, _track=track, _leads=leads)
    return out


def evaluate(policy, cfg: dict, episodes_per_track: int = 3) -> list[dict]:
    lo, hi = cfg["eval_tracks"]
    return [drive(policy, t, 777_000 + t * 10 + e, cfg) for t in range(lo, hi) for e in range(episodes_per_track)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--ckpt", help="omit to evaluate the privileged expert")
    ap.add_argument("--onnx", help="run this ONNX model instead of PyTorch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--episodes-per-track", type=int, default=3)
    ap.add_argument("--videos", type=int, default=3, help="worst episodes to render")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    policy = None
    if a.ckpt:
        from eval.policy import OnnxPolicy, TorchPolicy

        policy = OnnxPolicy(a.ckpt, a.onnx) if a.onnx else TorchPolicy(a.ckpt)
    results = evaluate(policy, cfg, a.episodes_per_track)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = aggregate(results)
    (out / "episodes.json").write_text(json.dumps(results, indent=1))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["overall"]))
    # Re-drive the worst episodes with recording on and save them as failure videos.
    worst = sorted(results, key=lambda r: r["driving_score"])[: a.videos]
    for r in worst:
        if r["driving_score"] >= 1.0:
            continue
        rec = drive(policy, r["track_seed"], r["episode_seed"], cfg, record=True)
        save_video(rec, out / f"fail_t{r['track_seed']}_e{r['episode_seed']}.mp4")


if __name__ == "__main__":
    main()
