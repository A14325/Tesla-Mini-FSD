"""Failure video: map view with trajectory (left) + camera with predicted waypoints (right)."""
from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from sim.camera import EGO_ROW, IMG, M_PER_PX
from sim.track import RASTER_RES

SCALE = 5  # camera upscaling


def _map_panel(rec: dict, t: int, size: int = 320) -> np.ndarray:
    tr = rec["_track"]
    small = tr.raster[::4, ::4]
    h, w = small.shape
    s = size / max(h, w)
    ys = (np.arange(size) / s).astype(int).clip(0, h - 1)
    xs = (np.arange(size) / s).astype(int).clip(0, w - 1)
    pan = np.repeat(small[np.ix_(ys, xs)][..., None], 3, axis=2).copy()
    traj = np.asarray(rec["_traj"][: t + 1])
    if len(traj):
        px = ((traj[:, 0] - tr.origin[0]) / (RASTER_RES * 4) * s).astype(int).clip(0, size - 1)
        py = ((traj[:, 1] - tr.origin[1]) / (RASTER_RES * 4) * s).astype(int).clip(0, size - 1)
        pan[py, px] = (255, 60, 60)
        pan[max(py[-1] - 2, 0): py[-1] + 3, max(px[-1] - 2, 0): px[-1] + 3] = (255, 220, 0)
    return pan[::-1]  # world y up


def _cam_panel(frame: np.ndarray, plan: tuple[np.ndarray, float]) -> np.ndarray:
    wp = plan[0]
    big = np.repeat(np.repeat(frame, SCALE, 0), SCALE, 1)
    pan = np.repeat(big[..., None], 3, axis=2).copy()
    for x, y in wp:
        r = int((EGO_ROW - x / M_PER_PX) * SCALE)
        c = int((IMG / 2 - y / M_PER_PX) * SCALE)
        if 2 <= r < IMG * SCALE - 2 and 2 <= c < IMG * SCALE - 2:
            pan[r - 2: r + 3, c - 2: c + 3] = (0, 255, 120)
    return pan


def _speed_strip(ego_v: float, target_v: float, width: int, h: int = 24, v_max: float = 15.0) -> np.ndarray:
    """Two horizontal bars: ego speed (white, top) and predicted target speed (green, bottom)."""
    strip = np.zeros((h, width, 3), dtype=np.uint8)
    strip[3:10, : int(width * min(ego_v / v_max, 1.0))] = (230, 230, 230)
    strip[14:21, : int(width * min(target_v / v_max, 1.0))] = (0, 255, 120)
    return strip


def save_video(rec: dict, path: Path, fps: int = 20) -> None:
    """Left: map with driven trajectory. Right: model input with predicted path.
    Bottom bars: ego speed (white) and predicted target speed (green), 0-15 m/s."""
    traj = np.asarray(rec["_traj"])
    dt = 0.1
    with imageio.get_writer(path, fps=fps, macro_block_size=1) as w:
        for t in range(len(rec["_frames"])):
            top = np.concatenate([_map_panel(rec, t), _cam_panel(rec["_frames"][t], rec["_preds"][t])], axis=1)
            ego_v = float(np.linalg.norm(traj[t] - traj[t - 1]) / dt) if 0 < t < len(traj) else 0.0
            w.append_data(  # type: ignore[attr-defined]
                np.concatenate([top, _speed_strip(ego_v, rec["_preds"][t][1], top.shape[1])], axis=0))
