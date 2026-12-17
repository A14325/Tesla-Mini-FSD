"""Privileged expert planner and the shared path-following controller.

The plan is a PATH of K points at fixed arc distances ahead (ego frame) plus a TARGET
SPEED. The expert computes both from privileged state (true centerline, true lead-vehicle
speed). The same controller drives for both the expert and the learned policy, so the
network only has to learn the plan.
"""
from __future__ import annotations

import numpy as np

from sim.npc import LENGTH, LeadVehicle
from sim.track import Track
from sim.vehicle import WHEELBASE, VehicleState

K = 5
PATH_S = np.array([3.0, 6.0, 9.0, 12.0, 15.0])  # metres ahead along the centerline
V_MAX = 14.0
A_LAT = 3.0
TIME_GAP = 1.2  # s, following distance
STANDSTILL_GAP = 5.0  # m, bumper to bumper when stopped


def curve_speed(track: Track, s: float, horizon: float = 40.0) -> float:
    ss = s + np.arange(0.0, horizon, 1.0)
    idx = np.searchsorted(track.s, np.mod(ss, track.length), side="right") - 1
    kappa = np.abs(track.curvature[idx]).max()
    return float(min(V_MAX, np.sqrt(A_LAT / max(kappa, 1e-4))))


def gap_to_lead(track: Track, ego_s: float, lead: LeadVehicle | None) -> float:
    if lead is None:
        return np.inf
    return float(np.mod(lead.s - ego_s, track.length) - LENGTH)


def follow_speed(gap: float, lead_v: float) -> float:
    """Constant-time-gap following: aim for gap = standstill + time_gap * v."""
    if not np.isfinite(gap):
        return np.inf
    return float(max(0.0, lead_v + 0.6 * (gap - STANDSTILL_GAP - TIME_GAP * lead_v)))


def world_to_ego(pts: np.ndarray, state: VehicleState) -> np.ndarray:
    """World xy -> ego frame (x forward, y left)."""
    c, s = np.cos(state.yaw), np.sin(state.yaw)
    d = pts - state.xy
    return np.stack([d[..., 0] * c + d[..., 1] * s, -d[..., 0] * s + d[..., 1] * c], axis=-1)


def expert_plan(track: Track, state: VehicleState, lead: LeadVehicle | None) -> tuple[np.ndarray, float]:
    """(K, 2) ego-frame path on the centerline, and the target speed in m/s."""
    _, _, s = track.project(state.xy)
    path = world_to_ego(track.point_at(s + PATH_S), state).astype(np.float32)
    v = min(curve_speed(track, s), follow_speed(gap_to_lead(track, s, lead), lead.v if lead else 0.0))
    return path, float(v)


def control(path: np.ndarray, v_target: float, speed: float) -> tuple[float, float]:
    """Pure pursuit on the path (lookahead grows with speed) + P-control on speed."""
    pts = np.vstack([[0.0, 0.0], path])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.cumsum(seg)
    lookahead = float(np.clip(0.8 * speed + 3.0, 4.0, cum[-1]))
    j = min(int(np.searchsorted(cum, lookahead)), len(seg) - 1)
    frac = (lookahead - (cum[j] - seg[j])) / max(seg[j], 1e-6)
    target = pts[j] + frac * (pts[j + 1] - pts[j])
    alpha = np.arctan2(target[1], target[0])
    steer = float(np.arctan2(2.0 * WHEELBASE * np.sin(alpha), max(float(np.linalg.norm(target)), 1e-3)))
    accel = 2.0 * (v_target - speed)
    return steer, accel
