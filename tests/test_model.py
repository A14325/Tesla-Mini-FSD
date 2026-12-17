"""Model, dataset and export checks (small random weights, no trained checkpoint needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from data.collect import run_episode
from model.dataset import DrivingDataset, stack_indices
from model.net import DrivingPolicy

CFG = {
    "sim": {"dt": 0.1, "max_steps": 300, "route_m": 100.0, "lead_prob": 1.0},
    "collect": {"noise_prob": 0.05, "noise_steer": 0.2, "noise_duration": [3, 6]},
}


def test_stack_indices_clamps_at_start() -> None:
    np.testing.assert_array_equal(stack_indices(0, 3, 2), [0, 0, 0])
    np.testing.assert_array_equal(stack_indices(5, 3, 2), [1, 3, 5])


@pytest.mark.parametrize("frames,aux", [(1, False), (3, True)])
def test_policy_shapes(frames: int, aux: bool) -> None:
    m = DrivingPolicy(frames=frames, aux=aux)
    path, v, a = m(torch.rand(4, frames, 64, 64), torch.rand(4, 1))
    assert path.shape == (4, 5, 2) and v.shape == (4,)
    assert (a is None) == (not aux)
    assert (v >= 0).all()


@pytest.fixture(scope="module")
def episode_file(tmp_path_factory: pytest.TempPathFactory) -> Path:
    ep = run_episode(1, 42, CFG)
    f = tmp_path_factory.mktemp("data") / "t0001_e42.npz"
    np.savez_compressed(f, **ep)
    return f


def test_collected_labels_are_consistent(episode_file: Path) -> None:
    d = np.load(episode_file)
    t = len(d["speed"])
    assert d["frames"].shape == (t, 64, 64) and d["frames"].dtype == np.uint8
    assert d["path"].shape == (t, 5, 2)
    assert (d["path"][:, :, 0] > 0).mean() > 0.95  # path points lie ahead of the car


def test_mirror_augmentation_flips_lateral_terms(episode_file: Path) -> None:
    plain = DrivingDataset([episode_file], augment=False)[30]
    ds = DrivingDataset([episode_file], augment=True)
    np.random.seed(0)
    flipped = None
    for _ in range(20):
        s = ds[30]
        if not torch.equal(s["image"], plain["image"]):
            flipped = s
            break
    assert flipped is not None
    torch.testing.assert_close(flipped["image"], plain["image"].flip(-1))
    torch.testing.assert_close(flipped["path"][:, 1], -plain["path"][:, 1])
    torch.testing.assert_close(flipped["aux"][2], plain["aux"][2])  # gap does not flip


def test_onnx_export_matches_torch(tmp_path: Path) -> None:
    pytest.importorskip("onnxruntime")
    from deploy.export_onnx import export

    m = DrivingPolicy(frames=3, aux=True).eval()
    ckpt = tmp_path / "m.pt"
    torch.save({"model": m.state_dict(), "cfg": {"model": {"frames": 3, "aux": True}}}, ckpt)
    assert export(str(ckpt), str(tmp_path / "m.onnx")) < 1e-4
