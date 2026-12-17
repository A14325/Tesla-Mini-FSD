"""M0: NumPy-only 2D convolution (forward / backward).

Layout follows PyTorch: x is (N, C_in, H, W), weight is (C_out, C_in, KH, KW).
Like torch.nn.functional.conv2d, this computes cross-correlation (no kernel flip).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Conv2dCache(NamedTuple):
    """Values saved in forward that backward needs."""

    cols: np.ndarray  # (N, C_in, KH, KW, OH, OW) patches of the padded input
    weight: np.ndarray
    x_shape: tuple[int, int, int, int]
    stride: int
    padding: int


def _out_size(size: int, k: int, stride: int, padding: int) -> int:
    return (size + 2 * padding - k) // stride + 1


def conv2d_forward(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray | None = None,
    stride: int = 1,
    padding: int = 0,
) -> tuple[np.ndarray, Conv2dCache]:
    """Return (out, cache). out has shape (N, C_out, OH, OW)."""
    n, c_in, h, w = x.shape
    c_out, c_in_w, kh, kw = weight.shape
    if c_in != c_in_w:
        raise ValueError(f"channel mismatch: x has {c_in}, weight expects {c_in_w}")
    oh = _out_size(h, kh, stride, padding)
    ow = _out_size(w, kw, stride, padding)
    if oh <= 0 or ow <= 0:
        raise ValueError("kernel larger than padded input")

    x_p = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))

    # im2col: one strided slice per kernel offset (i, j) instead of a loop per output pixel.
    cols = np.empty((n, c_in, kh, kw, oh, ow), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            cols[:, :, i, j] = x_p[:, :, i : i + stride * oh : stride, j : j + stride * ow : stride]

    # out[n,o,y,x] = sum_{c,i,j} cols[n,c,i,j,y,x] * weight[o,c,i,j]
    out = np.einsum("ncijyx,ocij->noyx", cols, weight, optimize=True)
    if bias is not None:
        out = out + bias[None, :, None, None]
    return out, Conv2dCache(cols, weight, (n, c_in, h, w), stride, padding)


def conv2d_backward(
    dout: np.ndarray, cache: Conv2dCache
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Given dL/dout, return (dx, dweight, dbias)."""
    cols, weight, (n, c_in, h, w), stride, padding = cache
    _, _, kh, kw = weight.shape
    oh, ow = dout.shape[2], dout.shape[3]

    dbias = dout.sum(axis=(0, 2, 3))
    dweight = np.einsum("noyx,ncijyx->ocij", dout, cols, optimize=True)
    dcols = np.einsum("noyx,ocij->ncijyx", dout, weight, optimize=True)

    # col2im: scatter each patch gradient back. Within one (i, j) the strided
    # positions don't overlap, so "+=" is safe; overlaps across (i, j) accumulate.
    dx_p = np.zeros((n, c_in, h + 2 * padding, w + 2 * padding), dtype=dout.dtype)
    for i in range(kh):
        for j in range(kw):
            dx_p[:, :, i : i + stride * oh : stride, j : j + stride * ow : stride] += dcols[:, :, i, j]

    dx = dx_p[:, :, padding : padding + h, padding : padding + w]
    return dx, dweight, dbias
