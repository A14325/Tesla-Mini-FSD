"""Procedurally generated closed-loop tracks ("towns").

A track is a closed centerline polyline plus a constant lane half-width. Each integer
seed gives a different track, so train and evaluation maps are disjoint by seed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt

RASTER_RES = 0.25  # metres per raster pixel


@dataclass
class Track:
    """Closed centerline sampled densely (about every 0.25 m)."""

    seed: int
    points: np.ndarray  # (M, 2) world xy
    half_width: float
    s: np.ndarray = field(init=False)  # (M,) arc length at each point
    tangent: np.ndarray = field(init=False)  # (M, 2) unit tangent
    curvature: np.ndarray = field(init=False)  # (M,) signed curvature, 1/m
    length: float = field(init=False)
    raster: np.ndarray = field(init=False)  # (H, W) uint8 road image
    origin: np.ndarray = field(init=False)  # world xy of raster pixel (0, 0)

    def __post_init__(self) -> None:
        nxt = np.roll(self.points, -1, axis=0)
        seg = nxt - self.points
        seg_len = np.linalg.norm(seg, axis=1)
        self.s = np.concatenate([[0.0], np.cumsum(seg_len)[:-1]])
        self.length = float(seg_len.sum())
        self.tangent = seg / seg_len[:, None]
        heading = np.arctan2(self.tangent[:, 1], self.tangent[:, 0])
        dh = np.roll(heading, -1) - heading
        dh = np.arctan2(np.sin(dh), np.cos(dh))  # wrap to [-pi, pi]
        self.curvature = dh / np.maximum(seg_len, 1e-6)
        self._build_raster()

    def _build_raster(self) -> None:
        margin = self.half_width + 20.0
        lo = self.points.min(axis=0) - margin
        hi = self.points.max(axis=0) + margin
        h, w = np.ceil((hi - lo)[::-1] / RASTER_RES).astype(int)
        center = np.ones((h, w), dtype=bool)
        px = np.round((self.points - lo) / RASTER_RES).astype(int)
        center[px[:, 1], px[:, 0]] = False
        dist = distance_transform_edt(center) * RASTER_RES
        img = np.zeros((h, w), dtype=np.uint8)
        img[dist < self.half_width] = 110  # asphalt
        img[np.abs(dist - self.half_width) < 0.2] = 255  # edge lines
        dashed = (np.floor(self.s / 3.0) % 2 == 0)  # 3 m dashes on the center line
        img[px[dashed, 1], px[dashed, 0]] = 200
        self.raster = img
        self.origin = lo

    def project(self, xy: np.ndarray) -> tuple[int, float, float]:
        """Nearest centerline index, signed lateral offset (left +), arc length."""
        d = self.points - xy
        i = int(np.argmin(np.einsum("ij,ij->i", d, d)))
        t = self.tangent[i]
        rel = xy - self.points[i]
        lat = float(t[0] * rel[1] - t[1] * rel[0])
        return i, lat, float(self.s[i])

    def point_at(self, s: np.ndarray) -> np.ndarray:
        """World xy at arc length(s), wrapping around the loop."""
        s = np.mod(s, self.length)
        idx = np.searchsorted(self.s, s, side="right") - 1
        frac = (s - self.s[idx])[..., None]
        return self.points[idx] + frac * self.tangent[idx]


MAX_CURVATURE = 0.14  # reject tracks with turns tighter than ~8 m radius


def make_track(seed: int, half_width: float = 3.0) -> Track:
    """Random star-shaped loop. Deterministic per seed; redraws until drivable."""
    rng = np.random.default_rng(seed)
    while True:
        track = _random_loop(seed, rng, half_width)
        if np.abs(track.curvature).max() <= MAX_CURVATURE:
            return track


def _random_loop(seed: int, rng: np.random.Generator, half_width: float) -> Track:
    """Radius is a base value plus a few random sinusoids."""
    base = rng.uniform(70.0, 110.0)
    theta = np.linspace(0.0, 2 * np.pi, 4000, endpoint=False)
    r = np.full_like(theta, base)
    for k in range(2, 7):
        r += rng.uniform(0.0, base * 0.5 / k) * np.sin(k * theta + rng.uniform(0, 2 * np.pi))
    pts = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    # Resample to uniform 0.25 m spacing so arc length lookups are cheap.
    seg = np.linalg.norm(np.diff(np.vstack([pts, pts[:1]]), axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    s_new = np.arange(0.0, s[-1] - 0.125, 0.25)  # avoid a near-duplicate closing point
    closed = np.vstack([pts, pts[:1]])
    xs = np.interp(s_new, s, closed[:, 0])
    ys = np.interp(s_new, s, closed[:, 1])
    return Track(seed=seed, points=np.stack([xs, ys], axis=1), half_width=half_width)
