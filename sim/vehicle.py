"""Kinematic bicycle model."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WHEELBASE = 2.7
MAX_STEER = 0.6  # rad
MAX_ACCEL = 3.0
MAX_BRAKE = 6.0


@dataclass
class VehicleState:
    x: float
    y: float
    yaw: float
    v: float

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])


def step(state: VehicleState, steer: float, accel: float, dt: float) -> VehicleState:
    steer = float(np.clip(steer, -MAX_STEER, MAX_STEER))
    accel = float(np.clip(accel, -MAX_BRAKE, MAX_ACCEL))
    x = state.x + state.v * np.cos(state.yaw) * dt
    y = state.y + state.v * np.sin(state.yaw) * dt
    yaw = state.yaw + state.v / WHEELBASE * np.tan(steer) * dt
    v = max(0.0, state.v + accel * dt)
    return VehicleState(x, y, float(np.arctan2(np.sin(yaw), np.cos(yaw))), v)
