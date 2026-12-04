"""``cap · tanh(x / cap)`` as one Triton pass each way, where eager autograd makes three passes each way (divide, tanh,
multiply), over Inkling 2's fp32 logits about 1.5% of a 16k-token step. The backward recomputes the tanh from the saved
input: the output feeds a fused cross-entropy, which writes its gradient over the logits in place. Logits the padded head
tags with their bf16 source are capped in place and keep only that source, two fp32 logit buffers fewer at the peak."""

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.padded_head import BF16_LOGITS_ATTR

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


@triton.jit
def _logit_softcap_fwd(x16_ptr, y_ptr, cols, x16_row_stride, inv_cap, cap, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < cols
    x = tl.load(x16_ptr + row * x16_row_stride + offs, mask=mask).to(tl.float32)
    tl.store(y_ptr + row * cols + offs, tanh(x * inv_cap) * cap, mask=mask)


@triton.jit
def _logit_softcap_bwd(x16_ptr, g_ptr, cols, x16_row_stride, inv_cap, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < cols
    t = tanh(tl.load(x16_ptr + row * x16_row_stride + offs, mask=mask).to(tl.float32) * inv_cap)
    g = tl.load(g_ptr + row * cols + offs, mask=mask)
    tl.store(g_ptr + row * cols + offs, g * (1.0 - t * t), mask=mask)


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


class _LogitSoftcap(torch.autograd.Function):
    """Over the fp32 logits in place, from ``x16``, their bf16 source. The backward scales the incoming gradient in place
    where it lies over the logits, as a fused cross-entropy writes it, and into a new buffer otherwise."""

    @staticmethod
    def forward(ctx, x, x16, cap):
        rows, cols = x16.numel() // x16.shape[-1], x16.shape[-1]
        flat16 = x16.reshape(rows, cols)  # a view: the head's padded rows keep their stride
        grid = (rows, triton.cdiv(cols, _BLOCK))
        _logit_softcap_fwd[grid](flat16, x, cols, flat16.stride(0), 1.0 / cap, cap, BLOCK=_BLOCK)
        ctx.mark_dirty(x)
        ctx.save_for_backward(flat16)
        ctx.cap, ctx.logits_ptr = cap, x.data_ptr()
        return x

    @staticmethod
    def backward(ctx, dy):
        (flat16,) = ctx.saved_tensors
        rows, cols = flat16.shape
        in_place = dy.is_contiguous() and dy.data_ptr() == ctx.logits_ptr
        dx = dy if in_place else dy.clone(memory_format=torch.contiguous_format)
        grid = (rows, triton.cdiv(cols, _BLOCK))
        _logit_softcap_bwd[grid](flat16, dx, cols, flat16.stride(0), 1.0 / ctx.cap, BLOCK=_BLOCK)
        return dx, None, None


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    """``torch.tanh(x / cap) * cap``, fused on CUDA; on the CPU that expression as written. Logits the padded head
    tagged are capped in place."""
    if not x.is_cuda:
        return torch.tanh(x / cap) * cap
    x16 = x.__dict__.pop(BF16_LOGITS_ATTR, None)
    if x16 is not None and x.dtype == torch.float32 and x.is_contiguous() and x16.shape == x.shape:
        return _LogitSoftcap.apply(x, x16, cap)
    return _Softcap.apply(x, cap)
