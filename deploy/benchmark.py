"""M5: latency benchmark (batch 1, single thread, warm-up then timed runs).

Reports p50 / p99 / mean in ms and throughput for:
  * model only: PyTorch FP32, ONNX Runtime FP32, ONNX Runtime INT8
  * full control tick: render camera -> preprocess -> infer -> controller
"""
from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from deploy.export_onnx import load
from sim.camera import Weather, render
from sim.expert import control
from sim.track import make_track


def timeit(fn: Callable[[], object], warmup: int = 50, iters: int = 1000) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    ts = np.empty(iters)
    for i in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        ts[i] = (time.perf_counter_ns() - t0) / 1e6
    return {"p50_ms": float(np.percentile(ts, 50)), "p99_ms": float(np.percentile(ts, 99)),
            "mean_ms": float(ts.mean()), "throughput_hz": float(1000.0 / ts.mean())}


def session(path: str) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--int8", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iters", type=int, default=1000)
    a = ap.parse_args()
    torch.set_num_threads(1)
    m = load(a.ckpt)
    img = np.random.rand(1, m.frames, 64, 64).astype(np.float32)
    spd = np.array([[0.5]], np.float32)
    feeds = {"image": img, "speed": spd}
    ti, ts = torch.from_numpy(img), torch.from_numpy(spd)
    s32, s8 = session(a.fp32), session(a.int8)

    def torch_fp32() -> object:
        with torch.inference_mode():
            return m(ti, ts)

    track = make_track(1000)
    weather = Weather(0.9, 5.0, 2, 1)
    rng = np.random.default_rng(0)
    ring = [np.zeros((64, 64), np.uint8) for _ in range(5)]
    p = track.points[100]

    def full_tick() -> object:
        ring.append(render(track, p[0], p[1], 0.3, weather, rng))
        ring.pop(0)
        x = np.stack([ring[0], ring[2], ring[4]]).astype(np.float32)[None] * (1.0 / 255.0)
        path, v = s8.run(None, {"image": x, "speed": spd})
        return control(path[0], float(v[0]), 5.0)

    res = {
        "model_torch_fp32": timeit(torch_fp32, iters=a.iters),
        "model_ort_fp32": timeit(lambda: s32.run(None, feeds), iters=a.iters),
        "model_ort_int8": timeit(lambda: s8.run(None, feeds), iters=a.iters),
        "full_tick_ort_int8": timeit(full_tick, iters=a.iters),
        "model_size_mb": {"fp32": Path(a.fp32).stat().st_size / 1e6, "int8": Path(a.int8).stat().st_size / 1e6},
        "hardware": "CPU, 1 thread (see reports for machine)",
        "versions": {"torch": torch.__version__, "onnxruntime": ort.__version__},
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
