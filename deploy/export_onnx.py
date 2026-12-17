"""M5: export the policy to ONNX (batch 1, opset 17) and check parity with PyTorch."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from model.net import DrivingPolicy


class _Export(torch.nn.Module):
    """Drop the auxiliary head: deployment only needs the plan."""

    def __init__(self, m: DrivingPolicy) -> None:
        super().__init__()
        self.m = m

    def forward(self, image: torch.Tensor, speed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        path, v, _ = self.m(image, speed)
        return path, v


def load(ckpt: str) -> DrivingPolicy:
    state = torch.load(ckpt, map_location="cpu")
    mc = state["cfg"]["model"]
    m = DrivingPolicy(frames=mc["frames"], aux=mc["aux"])
    m.load_state_dict(state["model"])
    return m.eval()


def export(ckpt: str, out: str) -> float:
    """Write the ONNX file and return max |torch - onnxruntime| on random inputs."""
    m = load(ckpt)
    img = torch.rand(1, m.frames, 64, 64)
    spd = torch.rand(1, 1)
    torch.onnx.export(_Export(m).eval(), (img, spd), out, input_names=["image", "speed"],
                      output_names=["path", "target_speed"], opset_version=17, dynamo=False)
    sess = ort.InferenceSession(out, providers=["CPUExecutionProvider"])
    err = 0.0
    for _ in range(20):
        img = torch.rand(1, m.frames, 64, 64)
        spd = torch.rand(1, 1)
        with torch.no_grad():
            p, v, _ = m(img, spd)
        po, vo = sess.run(None, {"image": img.numpy(), "speed": spd.numpy()})
        err = max(err, float(np.abs(po - p.numpy()).max()), float(np.abs(vo - v.numpy()).max()))
    return err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    print(f"max abs diff torch vs onnxruntime: {export(a.ckpt, a.out):.2e}")
