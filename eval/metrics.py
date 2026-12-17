"""Scenario tags and aggregate driving metrics."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from sim.camera import Weather
from sim.track import Track


def scenario_of(track: Track, weather: Weather | None, has_lead: bool) -> dict[str, str]:
    kmax = float(np.abs(track.curvature).max())
    weather = weather or Weather()
    return {
        "traffic": "lead_vehicle" if has_lead else "free_road",
        "curvature": "sharp" if kmax > 0.07 else "gentle",
        "lighting": "dark" if weather.brightness < 0.8 else ("bright" if weather.brightness > 1.1 else "normal"),
        "noise": "noisy" if weather.noise > 8 else "clean",
        "shadows": "shadows" if weather.shadows > 0 else "no_shadows",
    }


def _summ(rs: list[dict]) -> dict[str, float]:
    return {
        "episodes": len(rs),
        "driving_score": float(np.mean([r["driving_score"] for r in rs])),
        "route_completion": float(np.mean([r["route_completion"] for r in rs])),
        "lane_departures_per_ep": float(np.mean([r["lane_departures"] for r in rs])),
        "off_road_rate": float(np.mean([r["crashed"] for r in rs])),
        "collision_rate": float(np.mean([r["collided"] for r in rs])),
    }


def aggregate(results: list[dict]) -> dict:
    by: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in results:
        for k, v in r["scenario"].items():
            by[k][v].append(r)
    return {"overall": _summ(results),
            "by_scenario": {k: {v: _summ(rs) for v, rs in d.items()} for k, d in by.items()}}
