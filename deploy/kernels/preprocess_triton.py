"""M5: fused preprocessing kernel in Triton.

One launch gathers the T frames the model needs from the uint8 camera ring buffer,
converts to float and scales to [0, 1] (optionally FP16 for a TensorRT FP16 engine).
The PyTorch reference does the same with index_select + .float() + divide, which runs
as several kernels and writes intermediate tensors.

Correctness can be checked on CPU with TRITON_INTERPRET=1 (the test suite does this).
Speed must be measured on a GPU (e.g. Colab T4): `python -m deploy.kernels.preprocess_triton`.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _gather_normalize(ring_ptr, idx_ptr, out_ptr, n_pix, scale, BLOCK: tl.constexpr):
    f = tl.program_id(0)  # which output frame
    blk = tl.program_id(1)  # which block of pixels
    slot = tl.load(idx_ptr + f)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_pix
    x = tl.load(ring_ptr + slot * n_pix + offs, mask=mask, other=0)
    y = x.to(tl.float32) * scale
    tl.store(out_ptr + f * n_pix + offs, y.to(out_ptr.dtype.element_ty), mask=mask)


def preprocess_triton(ring: torch.Tensor, idx: torch.Tensor, dtype: torch.dtype = torch.float32,
                      block: int = 1024) -> torch.Tensor:
    """ring (R, H, W) uint8, idx (T,) int32 -> (1, T, H, W) in [0, 1]."""
    r, h, w = ring.shape
    t = idx.numel()
    out = torch.empty((1, t, h, w), dtype=dtype, device=ring.device)
    n_pix = h * w
    _gather_normalize[(t, triton.cdiv(n_pix, block))](ring, idx, out, n_pix, 1.0 / 255.0, BLOCK=block)
    return out


def preprocess_torch(ring: torch.Tensor, idx: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return (ring.index_select(0, idx.long()).to(dtype) / 255.0).unsqueeze(0)


def _bench() -> None:  # pragma: no cover - needs a GPU
    assert torch.cuda.is_available(), "run on a CUDA GPU (e.g. Colab T4)"
    ring = torch.randint(0, 256, (5, 64, 64), dtype=torch.uint8, device="cuda")
    idx = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    for dt in (torch.float32, torch.float16):
        torch.testing.assert_close(preprocess_triton(ring, idx, dt), preprocess_torch(ring, idx, dt))
        t_tri = triton.testing.do_bench(lambda dt=dt: preprocess_triton(ring, idx, dt))
        t_ref = triton.testing.do_bench(lambda dt=dt: preprocess_torch(ring, idx, dt))
        print(f"{dt}: triton {t_tri * 1e3:.1f} us, torch {t_ref * 1e3:.1f} us")


if __name__ == "__main__":
    _bench()
