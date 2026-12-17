"""Wrap a trained network (PyTorch or ONNX Runtime) as a closed-loop policy."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from model.dataset import SPEED_NORM, stack_indices
from model.net import DrivingPolicy
from sim.env import DrivingEnv


class TorchPolicy:
    def __init__(self, ckpt: str | Path) -> None:
        state = torch.load(ckpt, map_location="cpu")
        m = state["cfg"]["model"]
        self.frames, self.stride = m["frames"], m["frame_stride"]
        self.model = DrivingPolicy(frames=self.frames, aux=m["aux"])
        self.model.load_state_dict(state["model"])
        self.model.eval()

    def inputs(self, env: DrivingEnv, history: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        idx = stack_indices(len(history) - 1, self.frames, self.stride)
        img = np.stack([history[i] for i in idx]).astype(np.float32)[None] / 255.0
        return img, np.array([[env.state.v / SPEED_NORM]], np.float32)

    @torch.no_grad()
    def __call__(self, env: DrivingEnv, history: list[np.ndarray]) -> tuple[np.ndarray, float]:
        img, spd = self.inputs(env, history)
        path, v, _ = self.model(torch.from_numpy(img), torch.from_numpy(spd))
        return path[0].numpy(), float(v[0])


class OnnxPolicy(TorchPolicy):
    """Same inputs, run through ONNX Runtime (FP32 or INT8 model file)."""

    def __init__(self, ckpt: str | Path, onnx_path: str | Path) -> None:
        super().__init__(ckpt)  # reuse frame settings
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])

    def __call__(self, env: DrivingEnv, history: list[np.ndarray]) -> tuple[np.ndarray, float]:
        img, spd = self.inputs(env, history)
        path, v = self.sess.run(["path", "target_speed"], {"image": img, "speed": spd})
        return path[0], float(v[0])
