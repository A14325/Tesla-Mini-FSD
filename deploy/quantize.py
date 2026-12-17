"""M5: static INT8 post-training quantization with ONNX Runtime (QDQ format).

Calibration uses real driving frames from the dataset, not random noise, so the
activation ranges match what the model sees on the road.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from model.dataset import SPEED_NORM, stack_indices


class FrameReader(CalibrationDataReader):
    def __init__(self, data_dir: str, frames: int, stride: int, n: int = 300, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        files = sorted(Path(data_dir).glob("*.npz"))
        self.items = []
        for _ in range(n):
            ep = np.load(files[rng.integers(len(files))])
            t = int(rng.integers(len(ep["speed"])))
            img = ep["frames"][stack_indices(t, frames, stride)].astype(np.float32)[None] / 255.0
            self.items.append({"image": img, "speed": np.array([[ep["speed"][t] / SPEED_NORM]], np.float32)})
        self.it = iter(self.items)

    def get_next(self) -> dict | None:
        return next(self.it, None)


def quantize(fp32: str, out: str, data_dir: str, frames: int, stride: int) -> None:
    pre = str(Path(out).with_suffix(".pre.onnx"))
    quant_pre_process(fp32, pre)
    quantize_static(pre, out, FrameReader(data_dir, frames, stride), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, per_channel=True)
    Path(pre).unlink()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="datasets/v1")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--stride", type=int, default=2)
    a = ap.parse_args()
    quantize(a.fp32, a.out, a.data, a.frames, a.stride)
    print("wrote", a.out)
