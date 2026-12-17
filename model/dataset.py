"""Episode .npz files -> training samples (frame stack, odometry speed, labels)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# Auxiliary targets are rescaled to similar ranges: lateral m, heading rad x5, gap m / 10.
AUX_SCALE = np.array([1.0, 5.0, 0.1], dtype=np.float32)
SPEED_NORM = 10.0


def stack_indices(t: int, frames: int, stride: int) -> np.ndarray:
    """Indices of the frames fed at time t, oldest first, clamped at episode start."""
    return np.maximum(t - stride * np.arange(frames - 1, -1, -1), 0)


class DrivingDataset(Dataset):
    def __init__(self, files: list[Path], frames: int = 3, stride: int = 2, augment: bool = False) -> None:
        self.frames, self.stride, self.augment = frames, stride, augment
        self.episodes = [dict(np.load(f)) for f in files]
        self.index = [(e, t) for e, ep in enumerate(self.episodes) for t in range(len(ep["speed"]))]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        e, t = self.index[i]
        ep = self.episodes[e]
        img = ep["frames"][stack_indices(t, self.frames, self.stride)].astype(np.float32) / 255.0
        path = ep["path"][t].copy()
        aux = ep["aux"][t] * AUX_SCALE
        if self.augment and np.random.random() < 0.5:
            # Mirror the world: image left/right; lateral offset, heading and path y flip sign.
            img = img[:, :, ::-1].copy()
            path[:, 1] *= -1
            aux = aux * np.array([-1.0, -1.0, 1.0], dtype=np.float32)
        return {
            "image": torch.from_numpy(img),
            "speed": torch.tensor([ep["speed"][t] / SPEED_NORM], dtype=torch.float32),
            "path": torch.from_numpy(path),
            "target_speed": torch.tensor(ep["target_speed"][t], dtype=torch.float32),
            "aux": torch.from_numpy(aux.astype(np.float32)),
        }
