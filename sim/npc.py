"""Lead vehicle that drives along the centerline with random cruise and hard-braking events."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.track import Track

LENGTH = 4.5
WIDTH = 2.0


@dataclass
class LeadVehicle:
    s: float  # arc length of its centre
    v: float
    cruise: float
    rng: np.random.Generator
    brake_left: int = 0
    stop_left: int = 0

    def step(self, dt: float) -> None:
        if self.brake_left == 0 and self.stop_left == 0 and self.rng.random() < 0.006:
            self.brake_left = int(self.rng.integers(15, 40))  # hard brake for 1.5-4 s
        if self.brake_left > 0:
            self.v = max(0.0, self.v - 5.0 * dt)
            self.brake_left -= 1
            if self.brake_left == 0:
                self.stop_left = int(self.rng.integers(0, 30))
        elif self.stop_left > 0:
            self.stop_left -= 1
        else:
            self.v += float(np.clip(self.cruise - self.v, -2.0 * dt, 2.0 * dt))
        self.s += self.v * dt

    def pose(self, track: Track) -> tuple[np.ndarray, float]:
        p = track.point_at(np.array(self.s))
        i = int(np.searchsorted(track.s, np.mod(self.s, track.length), side="right") - 1)
        t = track.tangent[i]
        return p, float(np.arctan2(t[1], t[0]))


def spawn_lead(rng: np.random.Generator, ego_s: float, prob: float = 0.7) -> LeadVehicle | None:
    if rng.random() > prob:
        return None
    cruise = float(rng.uniform(4.0, 10.0))
    return LeadVehicle(s=ego_s + float(rng.uniform(15.0, 40.0)), v=cruise, cruise=cruise, rng=rng)
