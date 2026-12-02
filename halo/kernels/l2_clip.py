"""Inkling 2's L2 clip of each head vector, optionally after a learned per-head scale: ``s = x * scale`` and
``s * min(1, threshold / (|s| + 1e-6))`` in fp32, cast back, as one Triton kernel per direction over rows of
``head_dim``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# The clip's denominator floor, upstream's literal.
_NORM_FLOOR = tl.constexpr(1e-6)
# Head vectors per program.
_ROWS = 8


def l2_clip_eager(x: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
    s = x.float() if scale is None else x.float() * scale.float()
    norm = torch.linalg.vector_norm(s, dim=-1, keepdim=True)
    return (s * (threshold / (norm + _NORM_FLOOR.value)).clamp(max=1.0)).to(x.dtype)


@triton.jit
def _scaled_rows(x_ptr, scale_ptr, row, n_rows, n_heads, head_dim, cols, HAS_SCALE: tl.constexpr):
    mask = (cols < head_dim) & (row < n_rows)
    x = tl.load(x_ptr + row * head_dim + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.full(x.shape, 1.0, tl.float32)
    if HAS_SCALE:
        w = tl.load(scale_ptr + (row % n_heads) * head_dim + cols, mask=mask, other=0.0).to(tl.float32)
    return x, w, mask


# The row count changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_rows"])
def _fwd_kernel(
    x_ptr,
    scale_ptr,
    out_ptr,
    n_rows,
    n_heads,
    head_dim,
    threshold,
    HAS_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    for r in tl.static_range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + r
        x, w, mask = _scaled_rows(x_ptr, scale_ptr, row, n_rows, n_heads, head_dim, cols, HAS_SCALE)
        s = x * w
        factor = tl.minimum(threshold / (tl.sqrt(tl.sum(s * s)) + _NORM_FLOOR), 1.0)
        tl.store(out_ptr + row * head_dim + cols, s * factor, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _bwd_kernel(
    x_ptr,
    scale_ptr,
    dout_ptr,
    dx_ptr,
    dscaled_ptr,
    n_rows,
    n_heads,
    head_dim,
    threshold,
    HAS_SCALE: tl.constexpr,
    SCALE_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    for r in tl.static_range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + r
        x, w, mask = _scaled_rows(x_ptr, scale_ptr, row, n_rows, n_heads, head_dim, cols, HAS_SCALE)
        dout = tl.load(dout_ptr + row * head_dim + cols, mask=mask, other=0.0).to(tl.float32)
        s = x * w
        norm = tl.sqrt(tl.sum(s * s))
        ratio = threshold / (norm + _NORM_FLOOR)
        # torch's clamp passes the gradient at the bound, so the factor depends on the norm wherever ratio <= 1.
        # d ratio/d s = -threshold / (norm + floor)^2 * s / norm; a clipped row has a norm far from zero.
        coef = tl.where(ratio <= 1.0, -ratio / (norm + _NORM_FLOOR) / norm * tl.sum(s * dout), 0.0)
        ds = tl.minimum(ratio, 1.0) * dout + coef * s
        tl.store(dx_ptr + row * head_dim + cols, ds * w, mask=mask)
        if SCALE_GRAD:
            tl.store(dscaled_ptr + row * head_dim + cols, ds * x, mask=mask)


def _launch_args(n_rows: int, head_dim: int) -> tuple[tuple[int], dict]:
    return (triton.cdiv(n_rows, _ROWS),), {"BLOCK": triton.next_power_of_2(head_dim), "ROWS": _ROWS}


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, threshold):
        head_dim = x.shape[-1]
        n_heads = 1 if scale is None else scale.shape[0]
        flat = x.contiguous().view(-1, head_dim)
        out = torch.empty_like(flat)
        grid, tile = _launch_args(flat.shape[0], head_dim)
        if flat.shape[0]:
            _fwd_kernel[grid](
                flat, scale, out, flat.shape[0], n_heads, head_dim, threshold, HAS_SCALE=scale is not None, **tile
            )
        ctx.save_for_backward(flat, scale)
        ctx.threshold, ctx.shape = threshold, x.shape
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out):
        flat, scale = ctx.saved_tensors
        n_rows, head_dim = flat.shape
        scale_grad = scale is not None and ctx.needs_input_grad[1]
        dx = torch.empty_like(flat)
        # Per-row ``ds * x``, summed over the rows of each head below.
        dscaled = torch.empty(flat.shape, device=flat.device, dtype=torch.float32) if scale_grad else dx
        grid, tile = _launch_args(n_rows, head_dim)
        if n_rows:
            _bwd_kernel[grid](
                flat,
                scale,
                grad_out.contiguous().view(-1, head_dim),
                dx,
                dscaled,
                n_rows,
                1 if scale is None else scale.shape[0],
                head_dim,
                ctx.threshold,
                HAS_SCALE=scale is not None,
                SCALE_GRAD=scale_grad,
                **tile,
            )
        dscale = dscaled.view(-1, *scale.shape).sum(0).to(scale.dtype) if scale_grad else None
        return dx.view(ctx.shape), dscale, None


def l2_clip(x: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
    """``x``'s head vectors (``[..., heads, head_dim]`` when ``scale`` is ``[heads, head_dim]``) clipped to L2 norm
    ``threshold`` after the scale; the fused kernel on CUDA, :func:`l2_clip_eager` elsewhere."""
    if x.is_cuda:
        return _L2Clip.apply(x, scale, float(threshold))
    return l2_clip_eager(x, scale, threshold)
