"""M1: expert data collection with automatic labels.

Each episode saves one .npz with frames (T, 64, 64) uint8, speed (T,) odometry,
labels from the privileged expert: path (T, K, 2) in the ego frame and target_speed (T,),
auxiliary labels aux (T, 3) = lateral offset, heading error, gap to lead vehicle
(capped at 40 m), plus episode metrics. Steering noise is injected into the EXECUTED action only (labels stay
the clean expert plan), so the data contains recovery situations.
"""
from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from sim.camera import sample_weather
from sim.env import DrivingEnv, driving_score, route_completion
from sim.expert import control, expert_plan, gap_to_lead
from sim.track import Track, make_track

Policy = Callable[[DrivingEnv, list[np.ndarray]], tuple[np.ndarray, float]]
GAP_CAP = 40.0


def make_env(track: Track, rng: np.random.Generator, episode_seed: int, cfg: dict) -> DrivingEnv:
    """Same episode setup for collection, DAgger and evaluation (start, weather, lead car)."""
    return DrivingEnv(track, sample_weather(rng), dt=cfg["sim"]["dt"], max_steps=cfg["sim"]["max_steps"],
                      start_s=float(rng.uniform(0, track.length)), seed=episode_seed,
                      route_m=cfg["sim"]["route_m"], lead_prob=cfg["sim"]["lead_prob"])


def aux_labels(env: DrivingEnv) -> tuple[float, float, float]:
    lat, head = env.lane_state()
    _, _, s = env.track.project(env.state.xy)
    gap = min(gap_to_lead(env.track, s, env.lead), GAP_CAP)
    return lat, head, gap


def run_episode(track_seed: int, episode_seed: int, cfg: dict, policy: Policy | None = None,
                beta: float = 1.0, noise: bool = True) -> dict[str, np.ndarray]:
    """Drive one lap. The car follows `policy` (or the expert); the expert always labels."""
    rng = np.random.default_rng(episode_seed)
    track = make_track(track_seed)
    env = make_env(track, rng, episode_seed, cfg)
    c = cfg["collect"]
    frames, speeds, paths, vts, aux = [], [], [], [], []
    noise_left, noise_val = 0, 0.0
    while not env.done:
        frame = env.observe()
        path, v_t = expert_plan(track, env.state, env.lead)
        frames.append(frame)
        speeds.append(env.state.v)
        paths.append(path)
        vts.append(v_t)
        aux.append(aux_labels(env))
        use_expert = policy is None or rng.random() < beta
        if not use_expert:
            assert policy is not None
            path, v_t = policy(env, frames)
        steer, accel = control(path, v_t, env.state.v)
        if noise:
            if noise_left == 0 and rng.random() < c["noise_prob"]:
                noise_left = int(rng.integers(*c["noise_duration"]))
                noise_val = float(rng.choice([-1, 1]) * rng.uniform(0.5, 1.0) * c["noise_steer"])
            if noise_left > 0:
                steer += noise_val
                noise_left -= 1
        env.step(steer, accel)
    return {
        "frames": np.stack(frames),
        "speed": np.asarray(speeds, np.float32),
        "path": np.stack(paths).astype(np.float32),
        "target_speed": np.asarray(vts, np.float32),
        "aux": np.asarray(aux, np.float32),
        "track_seed": np.array(track_seed),
        "route_completion": np.array(route_completion(env.stats, env.route_length)),
        "driving_score": np.array(driving_score(env.stats, env.route_length)),
        "lane_departures": np.array(env.stats.lane_departures),
        "crashed": np.array(env.stats.crashed),
        "collided": np.array(env.stats.collided),
        "has_lead": np.array(env.lead is not None),
    }


def _job(args: tuple[int, int, dict, str]) -> str:
    track_seed, ep_seed, cfg, out = args
    ep = run_episode(track_seed, ep_seed, cfg)
    path = Path(out) / f"t{track_seed:04d}_e{ep_seed}.npz"
    np.savez_compressed(path, **ep)  # type: ignore[arg-type]  # numpy stub limitation
    return str(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="datasets/v1")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = cfg["train_tracks"]
    jobs = [(t, t * 100 + e, cfg, str(out)) for t in range(lo, hi)
            for e in range(cfg["collect"]["episodes_per_track"])]
    with Pool(a.workers) as pool:
        paths = pool.map(_job, jobs)
    print(json.dumps({"episodes": len(paths), "out": str(out)}))


if __name__ == "__main__":
    main()
