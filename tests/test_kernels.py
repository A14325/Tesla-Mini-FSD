"""Triton preprocessing kernel vs PyTorch reference, run in Triton's CPU interpreter."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("TRITON_INTERPRET", "1")
torch = pytest.importorskip("torch")
pytest.importorskip("triton")


@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_preprocess_kernel_matches_torch(dtype: str) -> None:
    from deploy.kernels.preprocess_triton import preprocess_torch, preprocess_triton

    dt = getattr(torch, dtype)
    ring = torch.randint(0, 256, (5, 64, 64), dtype=torch.uint8)
    idx = torch.tensor([4, 1, 3], dtype=torch.int32)
    torch.testing.assert_close(preprocess_triton(ring, idx, dt), preprocess_torch(ring, idx, dt))
