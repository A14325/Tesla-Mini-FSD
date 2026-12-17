"""Vision-only video E2E driving policy (multi-task).

frames (B, T, 64, 64) -> shared per-frame CNN -> temporal fusion (1D conv across T)
-> concat odometry speed -> heads:
  * path (K x 2, ego frame)      planning output
  * target speed (m/s)           planning output
  * aux (lateral, heading, gap)  auxiliary perception tasks (multi-task learning)

With T=1 the temporal conv sees a single feature vector: the single-frame baseline.
Motion between frames is the only way to see how fast the gap to a lead car is closing.
"""
from __future__ import annotations

import torch
from torch import nn


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride=2, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                         nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class FrameEncoder(nn.Module):
    """(N, 1, 64, 64) -> (N, dim). Shared across time steps."""

    def __init__(self, dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(_block(1, 16), _block(16, 32), _block(32, 64), _block(64, 96))  # 4x4
        self.proj = nn.Linear(96 * 4 * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.proj(self.net(x).flatten(1)))


class DrivingPolicy(nn.Module):
    def __init__(self, frames: int = 3, k: int = 5, aux: bool = True, dim: int = 128) -> None:
        super().__init__()
        self.frames, self.k = frames, k
        self.encoder = FrameEncoder(dim)
        self.temporal = nn.Sequential(nn.Conv1d(dim, dim, kernel_size=frames), nn.ReLU(inplace=True))
        self.trunk = nn.Sequential(nn.Linear(dim + 1, 256), nn.ReLU(inplace=True))
        self.path_head = nn.Linear(256, k * 2)
        self.speed_head = nn.Linear(256, 1)
        self.aux_head = nn.Linear(256, 3) if aux else None

    def forward(self, image: torch.Tensor, speed: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        b, t, h, w = image.shape
        feats = self.encoder(image.reshape(b * t, 1, h, w)).reshape(b, t, -1)
        fused = self.temporal(feats.transpose(1, 2)).squeeze(-1)
        z = self.trunk(torch.cat([fused, speed], dim=1))
        path = self.path_head(z).reshape(b, self.k, 2)
        v = torch.relu(self.speed_head(z)).squeeze(-1)  # m/s, never negative
        aux = self.aux_head(z) if self.aux_head is not None else None
        return path, v, aux
