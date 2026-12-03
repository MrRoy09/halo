"""Inkling 2's short convolutions over ``[batch, seq, hidden]``, as one Triton kernel per direction that reads the
activations in place: the static ``(depthwise_causal_conv(x) + x) / sqrt(K + 1)``, which rounds through its weight's
dtype as ``F.conv1d`` at that dtype does, and the dynamic one of the keys and values, whose tap at lag ``l`` weighs
``static[l] + dynamic[t, head, l]`` in fp32, over ``/ sqrt(2K + 1)``. A tap at lag ``l`` reads token ``t - l`` only
while ``t >= l`` and, given document positions, while the token's position is at least ``l``: it never crosses into
the previous packed document."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

# Channels per program, and tokens per program.
_BLOCK_C = 256
_TOKENS = 4
# Tokens per program of the dynamic convolution, whose program spans one head's channels.
_DYNAMIC_TOKENS = 16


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


@triton.jit(do_not_specialize=["seq"])
def _dynamic_fwd_kernel(
    x_ptr,
    static_ptr,
    dynamic_ptr,
    positions_ptr,
    mask_ptr,
    out_ptr,
    seq,
    stride_pb,
    denominator,
    HIDDEN: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    b, h = tl.program_id(2).to(tl.int64), tl.program_id(1)
    t = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.arange(0, BLOCK_D)
    cols = (h * HEAD_DIM + d)[None, :]
    d_in = (d < HEAD_DIM)[None, :]
    t_in = t < seq
    acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for lag in tl.static_range(K):
        valid = _tap_valid(positions_ptr, b, t, seq, lag, stride_pb, HAS_POSITIONS)
        src = tl.load(x_ptr + (b * seq + t - lag)[:, None] * HIDDEN + cols, mask=valid[:, None] & d_in, other=0.0)
        src = src.to(tl.float32)
        if HAS_MASK:
            src = src * tl.load(mask_ptr + b * seq + t - lag, mask=valid, other=0.0)[:, None]
        static = tl.load(static_ptr + lag * HIDDEN + cols, mask=d_in, other=0.0).to(tl.float32)
        dynamic = tl.load(dynamic_ptr + ((b * seq + t) * HEADS + h) * K + lag, mask=t_in, other=0.0)
        acc += src * (static + dynamic[:, None])
    rows = (b * seq + t)[:, None] * HIDDEN + cols
    x = tl.load(x_ptr + rows, mask=t_in[:, None] & d_in, other=0.0).to(tl.float32)
    tl.store(out_ptr + rows, (acc + x) / denominator, mask=t_in[:, None] & d_in)


@triton.jit(do_not_specialize=["seq"])
def _dynamic_bwd_kernel(
    dout_ptr,
    x_ptr,
    static_ptr,
    dynamic_ptr,
    positions_ptr,
    mask_ptr,
    dx_ptr,
    ddynamic_ptr,
    seq,
    stride_pb,
    denominator,
    HIDDEN: tl.constexpr,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    # With g = dout / denominator: dx[u] = g[u] + mask[u] * sum_l g[u + l] * (static[l] + dynamic[u + l, l]) over the
    # taps that read u, and ddynamic[u, l] = sum over the head's channels of g[u] * mask[u - l] * x[u - l].
    b, h = tl.program_id(2).to(tl.int64), tl.program_id(1)
    u = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    d = tl.arange(0, BLOCK_D)
    cols = (h * HEAD_DIM + d)[None, :]
    d_in = (d < HEAD_DIM)[None, :]
    u_in = u < seq
    g_u = tl.load(dout_ptr + (b * seq + u)[:, None] * HIDDEN + cols, mask=u_in[:, None] & d_in, other=0.0)
    g_u = g_u.to(tl.float32) / denominator
    through = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    for lag in tl.static_range(K):
        t = u + lag
        reads_u = _tap_valid(positions_ptr, b, t, seq, lag, stride_pb, HAS_POSITIONS)
        g_t = tl.load(dout_ptr + (b * seq + t)[:, None] * HIDDEN + cols, mask=reads_u[:, None] & d_in, other=0.0)
        static = tl.load(static_ptr + lag * HIDDEN + cols, mask=d_in, other=0.0).to(tl.float32)
        dynamic = tl.load(dynamic_ptr + ((b * seq + t) * HEADS + h) * K + lag, mask=reads_u, other=0.0)
        through += (g_t.to(tl.float32) / denominator) * (static + dynamic[:, None])
        valid = _tap_valid(positions_ptr, b, u, seq, lag, stride_pb, HAS_POSITIONS)
        src = tl.load(x_ptr + (b * seq + u - lag)[:, None] * HIDDEN + cols, mask=valid[:, None] & d_in, other=0.0)
        src = src.to(tl.float32)
        if HAS_MASK:
            src = src * tl.load(mask_ptr + b * seq + u - lag, mask=valid, other=0.0)[:, None]
        tl.store(ddynamic_ptr + ((b * seq + u) * HEADS + h) * K + lag, tl.sum(g_u * src, 1), mask=u_in)
    if HAS_MASK:
        through = through * tl.load(mask_ptr + b * seq + u, mask=u_in, other=0.0)[:, None]
    tl.store(dx_ptr + (b * seq + u)[:, None] * HIDDEN + cols, g_u + through, mask=u_in[:, None] & d_in)


class _DynamicShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, static, dynamic, positions, mask):
        x, dynamic = x.contiguous(), dynamic.contiguous()
        batch, seq, hidden = x.shape
        heads, kernel_size = dynamic.shape[-2:]
        static = static.contiguous()
        out = torch.empty_like(x)
        args = (
            0 if positions is None or positions.shape[0] == 1 else positions.stride(0),
            math.sqrt(2 * kernel_size + 1),
        )
        flags = {
            "HIDDEN": hidden,
            "HEADS": heads,
            "HEAD_DIM": hidden // heads,
            "K": kernel_size,
            "HAS_POSITIONS": positions is not None,
            "HAS_MASK": mask is not None,
            "BLOCK_D": triton.next_power_of_2(hidden // heads),
            "BLOCK_T": _DYNAMIC_TOKENS,
        }
        grid = (triton.cdiv(seq, _DYNAMIC_TOKENS), heads, batch)
        if x.numel():
            _dynamic_fwd_kernel[grid](x, static, dynamic, positions, mask, out, seq, *args, **flags)
        ctx.save_for_backward(x, static, dynamic, positions, mask)
        ctx.args, ctx.flags, ctx.grid = args, flags, grid
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, static, dynamic, positions, mask = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        dx, ddynamic = torch.empty_like(x), torch.empty_like(dynamic)
        if x.numel():
            _dynamic_bwd_kernel[ctx.grid](
                grad_out, x, static, dynamic, positions, mask, dx, ddynamic, x.shape[1], *ctx.args, **ctx.flags
            )
        return dx, None, ddynamic, None, None


def dynamic_short_convolution(
    x: torch.Tensor,
    static: torch.Tensor,
    dynamic: torch.Tensor,
    positions: torch.Tensor | None,
    mask: torch.Tensor | None,
) -> torch.Tensor:
    """The fused dynamic convolution of CUDA ``x`` ``[batch, seq, hidden]``: tap ``l`` of token ``t`` in head ``h``
    weighs ``static[l, channel] + dynamic[b, t, h, l]``, with a frozen ``static`` ``[K, hidden]`` and an fp32
    ``dynamic`` ``[batch, seq, heads, K]``. It computes no ``static`` gradient, and raises on one that trains."""
    if static.requires_grad:
        raise ValueError(
            "dynamic_short_convolution computes no static-weight gradient; run the module's own forward for a trained "
            "static weight"
        )
    return _DynamicShortConvolution.apply(
        x, static, dynamic.float(), positions, None if mask is None else mask.float().contiguous()
    )
