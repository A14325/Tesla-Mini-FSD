"""M5 (GPU only): build TensorRT FP32 / FP16 / INT8 engines from the ONNX model and time them.

NOT run in the CPU environment where this repo was verified. Intended for a Colab T4:
    pip install tensorrt   # check that the wheel matches the Colab CUDA version
    python -m deploy.build_trt --onnx artifacts/policy_fp32.onnx --data datasets/v1

TensorRT's Python API changes between major versions; this targets the 10.x API
(build_serialized_network, set_memory_pool_limit, execute_async_v3). If an attribute
is missing, print `tensorrt.__version__` and compare with the TensorRT 10 docs.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def build(onnx_path: str, precision: str, calib: list[dict] | None = None) -> bytes:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError([parser.get_error(i) for i in range(parser.num_errors)])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    if precision in ("fp16", "int8"):
        config.set_flag(trt.BuilderFlag.FP16)
    if precision == "int8":
        # Simplest route: build from the ONNX Runtime QDQ model (deploy/quantize.py), which
        # carries its own scales, so no TensorRT calibrator is needed.
        config.set_flag(trt.BuilderFlag.INT8)
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("engine build failed")
    return bytes(engine)


def bench(engine_bytes: bytes, frames: int, iters: int = 1000) -> dict[str, float]:
    import tensorrt as trt
    import torch

    rt = trt.Runtime(trt.Logger(trt.Logger.WARNING))
    eng = rt.deserialize_cuda_engine(engine_bytes)
    ctx = eng.create_execution_context()
    bufs = {
        "image": torch.rand(1, frames, 64, 64, device="cuda"),
        "speed": torch.rand(1, 1, device="cuda"),
        "path": torch.empty(1, 5, 2, device="cuda"),
        "target_speed": torch.empty(1, device="cuda"),
    }
    for name, t in bufs.items():
        ctx.set_tensor_address(name, t.data_ptr())
    stream = torch.cuda.Stream()
    for _ in range(100):
        ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(stream)
        ctx.execute_async_v3(stream.cuda_stream)
        e.record(stream)
        e.synchronize()
        ts.append(s.elapsed_time(e))
    a = np.array(ts)
    return {"p50_ms": float(np.percentile(a, 50)), "p99_ms": float(np.percentile(a, 99))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="FP32 ONNX model")
    ap.add_argument("--int8-onnx", help="QDQ INT8 ONNX model from deploy/quantize.py")
    ap.add_argument("--frames", type=int, default=3)
    a = ap.parse_args()
    res = {}
    for prec in ("fp32", "fp16"):
        res[prec] = bench(build(a.onnx, prec), a.frames)
    if a.int8_onnx:
        res["int8"] = bench(build(a.int8_onnx, "int8"), a.frames)
    print(json.dumps(res, indent=2))
