"""Ego-centric top-down camera: a 64x64 crop of the road raster that rotates with the car.

The car sits near the bottom centre of the image and always faces up, like a
bird's-eye-view (BEV) camera mounted above the vehicle.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sim.track import RASTER_RES, Track

IMG = 64
M_PER_PX = 0.5  # 32 m x 32 m field of view
EGO_ROW = 56  # car position in the image (8 px = 4 m of road behind the car)

_rows, _cols = np.mgrid[0:IMG, 0:IMG]
_FWD = (EGO_ROW - _rows) * M_PER_PX  # metres ahead
_LEFT = (IMG / 2 - _cols) * M_PER_PX  # metres to the left


@dataclass
class Weather:
    """Per-episode appearance change (brightness, contrast, sensor noise, shadows)."""

    brightness: float = 1.0
    noise: float = 0.0
    shadows: int = 0
    seed: int = 0


def sample_weather(rng: np.random.Generator) -> Weather:
    return Weather(
        brightness=float(rng.uniform(0.6, 1.3)),
        noise=float(rng.uniform(0.0, 12.0)),
        shadows=int(rng.integers(0, 4)),
        seed=int(rng.integers(1 << 30)),
    )


def render(track: Track, x: float, y: float, yaw: float, weather: Weather | None = None,
           rng: np.random.Generator | None = None,
           lead: tuple[np.ndarray, float] | None = None) -> np.ndarray:
    """Return a (64, 64) uint8 image. `lead` = ((x, y), yaw) of another car to draw."""
    c, s = np.cos(yaw), np.sin(yaw)
    wx = x + _FWD * c - _LEFT * s
    wy = y + _FWD * s + _LEFT * c
    px = np.round((wx - track.origin[0]) / RASTER_RES).astype(int)
    py = np.round((wy - track.origin[1]) / RASTER_RES).astype(int)
    h, w = track.raster.shape
    inside = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    img = np.zeros((IMG, IMG), dtype=np.float32)
    img[inside] = track.raster[py[inside], px[inside]]
    if lead is not None:
        (lx, ly), lyaw = lead
        lc, ls = np.cos(lyaw), np.sin(lyaw)
        dx, dy = wx - lx, wy - ly
        lon, lat = dx * lc + dy * ls, -dx * ls + dy * lc
        img[(np.abs(lon) < 2.25) & (np.abs(lat) < 1.0)] = 235
        img[(lon > 1.0) & (lon < 1.6) & (np.abs(lat) < 0.9)] = 40  # windshield shows heading
    if weather is not None:
        img = img * weather.brightness
        if weather.shadows:
            # Shadows are fixed in the world (seeded by weather), like trees by the road.
            srng = np.random.default_rng(weather.seed)
            for _ in range(weather.shadows):
                cx, cy = srng.uniform(-150, 150, size=2)
                rad = srng.uniform(4, 10)
                img[(wx - cx) ** 2 + (wy - cy) ** 2 < rad**2] *= 0.5
        if weather.noise > 0:
            r = rng if rng is not None else np.random.default_rng()
            img = img + r.normal(0.0, weather.noise, size=img.shape)  # type: ignore[assignment]
    return np.clip(img, 0, 255).astype(np.uint8)
