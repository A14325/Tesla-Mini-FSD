"""Closed-loop driving environment with CARLA-style route metrics."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sim import vehicle
from sim.camera import Weather, render
from sim.npc import LENGTH, WIDTH, LeadVehicle, spawn_lead
from sim.track import Track

CAR_HALF_WIDTH = 1.0


@dataclass
class EpisodeStats:
    progress_m: float = 0.0
    lane_departures: int = 0
    collided: bool = False
    crashed: bool = False
    timed_out: bool = False
    steps: int = 0
    trajectory: list[tuple[float, float]] = field(default_factory=list)


class DrivingEnv:
    """Drive `route_m` metres from `start_s`. Ends on finish, crash, collision or timeout.

    With probability `lead_prob` a lead vehicle is spawned ahead that cruises and brakes hard
    at random times, so the ego car must estimate the closing speed to keep its distance.
    """

    def __init__(self, track: Track, weather: Weather | None = None, dt: float = 0.1,
                 max_steps: int = 2500, start_s: float = 0.0, seed: int = 0,
                 route_m: float = 500.0, lead_prob: float = 0.7) -> None:
        self.track, self.weather, self.dt, self.max_steps = track, weather, dt, max_steps
        self.rng = np.random.default_rng(seed)
        self._route_m = min(route_m, track.length)
        self.lead: LeadVehicle | None = spawn_lead(self.rng, start_s, lead_prob)
        p = track.point_at(np.array(start_s))
        i, _, _ = track.project(p)
        t = track.tangent[i]
        self.state = vehicle.VehicleState(float(p[0]), float(p[1]), float(np.arctan2(t[1], t[0])), 0.0)
        self._idx = i
        self._outside = False
        self.stats = EpisodeStats()
        self.done = False

    @property
    def route_length(self) -> float:
        return self._route_m

    def lead_box(self) -> tuple[np.ndarray, float] | None:
        return self.lead.pose(self.track) if self.lead is not None else None

    def observe(self) -> np.ndarray:
        s = self.state
        return render(self.track, s.x, s.y, s.yaw, self.weather, self.rng, self.lead_box())

    def lane_state(self) -> tuple[float, float]:
        """(lateral offset m, heading error rad) relative to the centerline."""
        i, lat, _ = self.track.project(self.state.xy)
        t = self.track.tangent[i]
        err = self.state.yaw - np.arctan2(t[1], t[0])
        return lat, float(np.arctan2(np.sin(err), np.cos(err)))

    def step(self, steer: float, accel: float) -> bool:
        """Advance one tick. Returns True when the episode is over."""
        assert not self.done
        self.state = vehicle.step(self.state, steer, accel, self.dt)
        if self.lead is not None:
            self.lead.step(self.dt)
            (lx, ly), lyaw = self.lead.pose(self.track)
            c, s_ = np.cos(lyaw), np.sin(lyaw)
            dx, dy = self.state.x - lx, self.state.y - ly
            lon, lat_ = dx * c + dy * s_, -dx * s_ + dy * c
            if abs(lon) < LENGTH and abs(lat_) < WIDTH:  # both cars are 4.5 m x 2 m
                self.stats.collided = True
        i, lat, _ = self.track.project(self.state.xy)
        n = len(self.track.points)
        di = (i - self._idx + n // 2) % n - n // 2  # signed index change, handles wrap
        self.stats.progress_m += di * (self.track.length / n)
        self._idx = i
        self.stats.steps += 1
        self.stats.trajectory.append((self.state.x, self.state.y))

        outside = abs(lat) > self.track.half_width - CAR_HALF_WIDTH
        if outside and not self._outside:
            self.stats.lane_departures += 1
        self._outside = outside
        if abs(lat) > self.track.half_width + CAR_HALF_WIDTH:
            self.stats.crashed = True  # fully off the road
        if self.stats.steps >= self.max_steps and self.stats.progress_m < self.route_length:
            self.stats.timed_out = True
        st = self.stats
        self.done = st.crashed or st.collided or st.timed_out or st.progress_m >= self.route_length
        return self.done


def route_completion(stats: EpisodeStats, route_length: float) -> float:
    return float(np.clip(stats.progress_m / route_length, 0.0, 1.0))


def driving_score(stats: EpisodeStats, route_length: float) -> float:
    """CARLA-leaderboard-style: completion x penalties.

    Lane departure x0.8 each, leaving the road x0.5, vehicle collision x0.6.
    """
    penalty = 0.8 ** stats.lane_departures * (0.5 if stats.crashed else 1.0) * (0.6 if stats.collided else 1.0)
    return route_completion(stats, route_length) * penalty
