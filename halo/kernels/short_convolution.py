"""Inkling 2's static short convolution, ``(depthwise_causal_conv(x) + x) / sqrt(K + 1)`` over ``[batch, seq, hidden]``,
as one Triton kernel per direction that reads the activations in place. A tap at lag ``l`` reads token ``t - l`` only
while ``t >= l`` and, given document positions, while the token's position is at least ``l``: it never crosses into
the previous packed document. The convolution rounds through its weight's dtype as ``F.conv1d`` at that dtype does."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

# Channels per program, and tokens per program.
_BLOCK_C = 256
_TOKENS = 4


def short_convolution_eager(
    x: torch.Tensor, weight: torch.Tensor, positions: torch.Tensor | None, mask: torch.Tensor | None
) -> torch.Tensor:
    """The reference the kernel is tested against: ``weight`` ``[hidden, K]``, ``positions`` ``[1, seq]``, ``mask``
    ``[batch, seq]``."""
    kernel_size, (batch, seq, _) = weight.shape[-1], x.shape
    residual = x.float()
    context = residual if mask is None else residual * mask[:, :, None]
    context = context.to(weight.dtype)
    index = torch.arange(seq, device=x.device)
    out = torch.zeros_like(residual)
    for lag in range(kernel_size):
        valid = index >= lag
        if positions is not None:
            valid = valid & (positions >= lag)
        shifted = torch.zeros_like(context)
        shifted[:, lag:] = context[:, : seq - lag]
        out = out + weight[:, kernel_size - 1 - lag].float() * shifted.float() * valid.expand(batch, seq)[..., None]
    out = out.to(weight.dtype).float()
    return ((out + residual) / math.sqrt(kernel_size + 1)).to(x.dtype)


@triton.jit
def _tap_valid(positions_ptr, b, t, seq, lag, stride_pb, HAS_POSITIONS: tl.constexpr):
    """Whether the tap at ``lag`` of token ``t`` reads a token of its own row and document."""
    valid = (t >= lag) & (t < seq)
    if HAS_POSITIONS:
        valid = valid & (tl.load(positions_ptr + b * stride_pb + t, mask=valid, other=0) >= lag)
    return valid


# The token count changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["seq"])
def _fwd_kernel(
    x_ptr,
    weight_ptr,
    positions_ptr,
    mask_ptr,
    out_ptr,
    seq,
    hidden,
    stride_pb,
    scale,
    K: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    TOKENS: tl.constexpr,
):
    b = tl.program_id(2).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_in = cols < hidden
    w_dtype = weight_ptr.dtype.element_ty
    for i in tl.static_range(TOKENS):
        t = tl.program_id(0).to(tl.int64) * TOKENS + i
        if t < seq:
            row = x_ptr + (b * seq + t) * hidden
            acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for lag in tl.static_range(K):
                if _tap_valid(positions_ptr, b, t, seq, lag, stride_pb, HAS_POSITIONS):
                    src = tl.load(row - lag * hidden + cols, mask=c_in, other=0.0).to(tl.float32)
                    if HAS_MASK:
                        src = src * tl.load(mask_ptr + b * seq + t - lag).to(tl.float32)
                    w = tl.load(weight_ptr + cols * K + (K - 1 - lag), mask=c_in, other=0.0).to(tl.float32)
                    acc += w * src.to(w_dtype).to(tl.float32)
            x = tl.load(row + cols, mask=c_in, other=0.0).to(tl.float32)
            out = (acc.to(w_dtype).to(tl.float32) + x) * scale
            tl.store(out_ptr + (b * seq + t) * hidden + cols, out, mask=c_in)


@triton.jit(do_not_specialize=["seq"])
def _bwd_kernel(
    dout_ptr,
    weight_ptr,
    positions_ptr,
    mask_ptr,
    dx_ptr,
    seq,
    hidden,
    stride_pb,
    scale,
    K: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_C: tl.constexpr,
    TOKENS: tl.constexpr,
):
    # dx[u] = scale * dout[u] + mask[u] * sum_l w[K-1-l] * scale * dout[u + l], over the taps that read u.
    b = tl.program_id(2).to(tl.int64)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    c_in = cols < hidden
    w_dtype = weight_ptr.dtype.element_ty
    for i in tl.static_range(TOKENS):
        u = tl.program_id(0).to(tl.int64) * TOKENS + i
        if u < seq:
            acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for lag in tl.static_range(K):
                t = u + lag
                if _tap_valid(positions_ptr, b, t, seq, lag, stride_pb, HAS_POSITIONS):
                    g = tl.load(dout_ptr + (b * seq + t) * hidden + cols, mask=c_in, other=0.0).to(tl.float32)
                    w = tl.load(weight_ptr + cols * K + (K - 1 - lag), mask=c_in, other=0.0).to(tl.float32)
                    acc += w * (g * scale).to(w_dtype).to(tl.float32)
            through = acc.to(w_dtype).to(tl.float32)
            if HAS_MASK:
                through = through * tl.load(mask_ptr + b * seq + u).to(tl.float32)
            g_u = tl.load(dout_ptr + (b * seq + u) * hidden + cols, mask=c_in, other=0.0).to(tl.float32)
            tl.store(dx_ptr + (b * seq + u) * hidden + cols, through + g_u * scale, mask=c_in)


def _grid(batch: int, seq: int, hidden: int) -> tuple[int, int, int]:
    return (triton.cdiv(seq, _TOKENS), triton.cdiv(hidden, _BLOCK_C), batch)


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, positions, mask):
        x = x.contiguous()
        batch, seq, hidden = x.shape
        kernel_size = weight.shape[-1]
        weight = weight.contiguous()
        out = torch.empty_like(x)
        args = (
            seq,
            hidden,
            0 if positions is None or positions.shape[0] == 1 else positions.stride(0),
            1 / math.sqrt(kernel_size + 1),
        )
        flags = {"K": kernel_size, "HAS_POSITIONS": positions is not None, "HAS_MASK": mask is not None}
        if x.numel():
            _fwd_kernel[_grid(batch, seq, hidden)](
                x, weight, positions, mask, out, *args, **flags, BLOCK_C=_BLOCK_C, TOKENS=_TOKENS
            )
        ctx.save_for_backward(weight, positions, mask)
        ctx.args, ctx.flags, ctx.shape = args, flags, x.shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        weight, positions, mask = ctx.saved_tensors
        batch, seq, hidden = ctx.shape
        grad_out = grad_out.contiguous()
        dx = torch.empty_like(grad_out)
        if grad_out.numel():
            _bwd_kernel[_grid(batch, seq, hidden)](
                grad_out, weight, positions, mask, dx, *ctx.args, **ctx.flags, BLOCK_C=_BLOCK_C, TOKENS=_TOKENS
            )
        return dx, None, None, None


def short_convolution(
    x: torch.Tensor, weight: torch.Tensor, positions: torch.Tensor | None, mask: torch.Tensor | None
) -> torch.Tensor:
    """The fused convolution of CUDA ``x`` ``[batch, seq, hidden]`` by a frozen ``weight`` ``[hidden, K]``: it computes
    no weight gradient, and raises on a weight that trains."""
    if weight.requires_grad:
        raise ValueError(
            "short_convolution computes no weight gradient; run the module's own forward for a trained weight"
        )
    return _ShortConvolution.apply(x, weight, positions, None if mask is None else mask.float().contiguous())
