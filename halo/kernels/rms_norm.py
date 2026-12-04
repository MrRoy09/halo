"""An RMSNorm whose output is written in a narrower dtype than its input: ``x * rsqrt(mean(x²) + eps) * w`` in fp32,
rounded once to the output dtype, as one Triton kernel per direction. The backward takes the narrow gradient and
returns the input's dtype, so a caller that casts the norm's output skips the cast and its copy back."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Set on a norm module by the caller that casts its output: the dtype the norm writes it in.
OUTPUT_DTYPE_ATTR = "_halo_rms_norm_output_dtype"
# Rows per program.
_ROWS = 8


# The row count changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_rows"])
def _fwd_kernel(x_ptr, w_ptr, y_ptr, n_rows, dim, eps, BLOCK: tl.constexpr, ROWS: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    w = tl.load(w_ptr + cols, mask=cols < dim, other=0.0).to(tl.float32)
    for r in tl.static_range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + r
        mask = (cols < dim) & (row < n_rows)
        x = tl.load(x_ptr + row * dim + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x) / dim + eps)
        tl.store(y_ptr + row * dim + cols, (x * rstd * w).to(y_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _bwd_kernel(
    x_ptr, w_ptr, dy_ptr, dx_ptr, dw_ptr, n_rows, dim, eps, WEIGHT_GRAD: tl.constexpr, BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):  # fmt: skip
    cols = tl.arange(0, BLOCK)
    w = tl.load(w_ptr + cols, mask=cols < dim, other=0.0).to(tl.float32)
    dw = tl.zeros((BLOCK,), dtype=tl.float32)
    for r in tl.static_range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + r
        mask = (cols < dim) & (row < n_rows)
        x = tl.load(x_ptr + row * dim + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + row * dim + cols, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x) / dim + eps)
        g = dy * w
        dx = rstd * g - x * (rstd * rstd * rstd) * (tl.sum(g * x) / dim)
        tl.store(dx_ptr + row * dim + cols, dx.to(dx_ptr.dtype.element_ty), mask=mask)
        if WEIGHT_GRAD:
            dw += dy * x * rstd
    if WEIGHT_GRAD:
        tl.store(dw_ptr + tl.program_id(0).to(tl.int64) * dim + cols, dw, mask=cols < dim)


def _launch(n_rows: int, dim: int) -> tuple[tuple[int], dict]:
    return (triton.cdiv(n_rows, _ROWS),), {"BLOCK": triton.next_power_of_2(dim), "ROWS": _ROWS, "num_warps": 8}


class _NarrowedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, dtype):
        dim = x.shape[-1]
        flat = x.contiguous().view(-1, dim)
        out = torch.empty(flat.shape, device=x.device, dtype=dtype)
        grid, launch = _launch(flat.shape[0], dim)
        if flat.shape[0]:
            _fwd_kernel[grid](flat, weight, out, flat.shape[0], dim, eps, **launch)
        ctx.save_for_backward(flat, weight)
        ctx.eps, ctx.shape = eps, x.shape
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out):
        flat, weight = ctx.saved_tensors
        n_rows, dim = flat.shape
        weight_grad = ctx.needs_input_grad[1]
        grid, launch = _launch(n_rows, dim)
        dx = torch.empty_like(flat)
        # One partial weight gradient per program, summed below.
        dw = torch.empty(grid[0], dim, device=flat.device, dtype=torch.float32) if weight_grad else dx
        if n_rows:
            _bwd_kernel[grid](
                flat, weight, grad_out.contiguous().view(-1, dim), dx, dw, n_rows, dim, ctx.eps,
                WEIGHT_GRAD=weight_grad, **launch,
            )  # fmt: skip
        return dx.view(ctx.shape), dw.sum(0).to(weight.dtype) if weight_grad else None, None, None


def narrowed_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """``x``'s rows normalized and scaled by ``weight`` ``[dim]`` in fp32, returned in ``dtype``; CUDA only."""
    return _NarrowedRMSNorm.apply(x, weight, eps, dtype)
