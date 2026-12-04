"""``cap · tanh(x / cap)`` as one Triton pass each way, where eager autograd makes three passes each way (divide, tanh,
multiply), over Inkling 2's fp32 logits about 1.5% of a 16k-token step. The backward recomputes the tanh from the saved
input: the output feeds a fused cross-entropy, which writes its gradient over the logits in place."""

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

_BLOCK = 4096


@triton.jit
def _softcap_fwd(x_ptr, y_ptr, n, inv_cap, cap, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask).to(tl.float32)
    tl.store(y_ptr + offs, tanh(x * inv_cap) * cap, mask=mask)


@triton.jit
def _softcap_bwd(x_ptr, dy_ptr, dx_ptr, n, inv_cap, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    t = tanh(tl.load(x_ptr + offs, mask=mask).to(tl.float32) * inv_cap)
    dy = tl.load(dy_ptr + offs, mask=mask).to(tl.float32)
    tl.store(dx_ptr + offs, dy * (1.0 - t * t), mask=mask)


class _Softcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cap):
        x = x.contiguous()
        y = torch.empty_like(x)
        _softcap_fwd[(triton.cdiv(x.numel(), _BLOCK),)](x, y, x.numel(), 1.0 / cap, cap, BLOCK=_BLOCK)
        ctx.save_for_backward(x)
        ctx.cap = cap
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        dy = dy.contiguous()
        dx = torch.empty_like(x)
        _softcap_bwd[(triton.cdiv(x.numel(), _BLOCK),)](x, dy, dx, x.numel(), 1.0 / ctx.cap, BLOCK=_BLOCK)
        return dx, None


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """``torch.tanh(x / cap) * cap``, fused on CUDA; on the CPU that expression as written."""
    if not x.is_cuda:
        return torch.tanh(x / cap) * cap
    return _Softcap.apply(x, cap)
