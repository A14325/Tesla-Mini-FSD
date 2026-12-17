"""Compare NumPy conv2d against PyTorch (forward and all three gradients)."""
from __future__ import annotations

import numpy as np
import pytest

from fundamentals.conv2d import conv2d_backward, conv2d_forward

torch = pytest.importorskip("torch")
F = torch.nn.functional

ATOL = 1e-5
RTOL = 1e-5

# (N, C_in, H, W, C_out, K, stride, padding)
CASES = [
    (2, 3, 8, 8, 4, 3, 1, 0),
    (2, 3, 8, 8, 4, 3, 1, 1),
    (1, 2, 9, 7, 5, 3, 2, 1),  # non-square input, stride 2
    (3, 1, 5, 5, 2, 1, 1, 0),  # 1x1 kernel
    (2, 4, 10, 10, 3, 5, 3, 2),  # stride doesn't divide evenly
]


@pytest.mark.parametrize("n,c_in,h,w,c_out,k,stride,padding", CASES)
def test_conv2d_matches_torch(n, c_in, h, w, c_out, k, stride, padding) -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((n, c_in, h, w))  # float64 to keep the comparison tight
    weight = rng.standard_normal((c_out, c_in, k, k))
    bias = rng.standard_normal(c_out)

    out, cache = conv2d_forward(x, weight, bias, stride=stride, padding=padding)
    dout = rng.standard_normal(out.shape)
    dx, dw, db = conv2d_backward(dout, cache)

    xt = torch.tensor(x, requires_grad=True)
    wt = torch.tensor(weight, requires_grad=True)
    bt = torch.tensor(bias, requires_grad=True)
    out_t = F.conv2d(xt, wt, bt, stride=stride, padding=padding)
    out_t.backward(torch.tensor(dout))

    np.testing.assert_allclose(out, out_t.detach().numpy(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(dx, xt.grad.numpy(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(dw, wt.grad.numpy(), rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(db, bt.grad.numpy(), rtol=RTOL, atol=ATOL)


def test_channel_mismatch_raises() -> None:
    x = np.zeros((1, 3, 5, 5))
    weight = np.zeros((2, 4, 3, 3))
    with pytest.raises(ValueError):
        conv2d_forward(x, weight)
