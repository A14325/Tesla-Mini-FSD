"""Simulator, expert and metric sanity checks."""
from __future__ import annotations

import numpy as np
import pytest

from sim.env import DrivingEnv, EpisodeStats, driving_score
from sim.expert import control, expert_plan, follow_speed, world_to_ego
from sim.track import MAX_CURVATURE, make_track
from sim.vehicle import VehicleState


def test_track_is_deterministic_and_drivable() -> None:
    a, b = make_track(7), make_track(7)
    np.testing.assert_array_equal(a.points, b.points)
    assert np.abs(a.curvature).max() <= MAX_CURVATURE
    assert not np.array_equal(a.points, make_track(8).points)


def test_project_signed_lateral_offset() -> None:
    tr = make_track(3)
    p, t = tr.points[200], tr.tangent[200]
    left = np.array([-t[1], t[0]])
    _, lat, _ = tr.project(p + 1.5 * left)
    assert lat == pytest.approx(1.5, abs=0.05)


def test_world_to_ego_frame() -> None:
    st = VehicleState(10.0, 5.0, np.pi / 2, 0.0)  # facing +y
    ego = world_to_ego(np.array([[10.0, 8.0], [9.0, 5.0]]), st)
    np.testing.assert_allclose(ego, [[3.0, 0.0], [0.0, 1.0]], atol=1e-9)  # ahead; to the left


def test_follow_speed_stops_when_close() -> None:
    assert follow_speed(np.inf, 0.0) == np.inf
    assert follow_speed(2.0, 0.0) == 0.0
    assert follow_speed(40.0, 8.0) > 8.0


@pytest.mark.parametrize("seed", [1000, 1003])
def test_expert_completes_route_without_infractions(seed: int) -> None:
    tr = make_track(seed)
    env = DrivingEnv(tr, start_s=5.0, seed=seed, route_m=200.0, lead_prob=1.0)
    while not env.done:
        path, v = expert_plan(tr, env.state, env.lead)
        env.step(*control(path, v, env.state.v))
    assert env.stats.progress_m >= 200.0
    assert driving_score(env.stats, env.route_length) == 1.0


def test_driving_score_penalties() -> None:
    s = EpisodeStats(progress_m=50.0, lane_departures=2, collided=True)
    assert driving_score(s, 100.0) == pytest.approx(0.5 * 0.8**2 * 0.6)
