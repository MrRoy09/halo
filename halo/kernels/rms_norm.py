"""An RMSNorm whose output is written in a narrower dtype than its input: ``x * rsqrt(mean(x²) + eps) * w`` in fp32,
rounded once to the output dtype, as one Triton kernel per direction. The backward takes the narrow gradient and
returns the input's dtype, so a caller that casts the norm's output skips the cast and its copy back. Under a frozen
weight with no zero it reads the narrow output, which the layer after the norm holds, in the wide input's place."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.utils.weak import WeakIdKeyDictionary

# Set on a norm module by the caller that casts its output: the dtype the norm writes it in.
OUTPUT_DTYPE_ATTR = "_halo_rms_norm_output_dtype"
# Rows and warps per program, by whether the width leaves a tail: measured at 2304, and as before on a power of two.
_SPLIT_ROWS, _WHOLE_ROWS = {"ROWS": 2, "num_warps": 4}, {"ROWS": 8, "num_warps": 8}

# Each frozen weight's version when it was read back from the device, and whether it then held no zero.
_zero_free: WeakIdKeyDictionary = WeakIdKeyDictionary()


def row_pieces(width: int) -> dict[str, int]:
    """A row as its largest power-of-two ``HEAD`` and the ``TAIL`` after it, padded to a power of two: a program that
    holds a whole row runs 2048 + 256 lanes at a width of 2304, and none of a 4096-lane block's idle ones."""
    head = 1 << (width.bit_length() - 1)
    return {"HEAD": head, "TAIL": triton.next_power_of_2(max(width - head, 1))}


# The row count changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_rows"])
def _fwd_kernel(
    x_ptr, w_ptr, y_ptr, rstd_ptr, n_rows, dim, eps, HEAD: tl.constexpr, TAIL: tl.constexpr, ROWS: tl.constexpr
):
    head = tl.arange(0, HEAD)
    tail = HEAD + tl.arange(0, TAIL)
    w_head = tl.load(w_ptr + head).to(tl.float32)
    w_tail = tl.load(w_ptr + tail, mask=tail < dim, other=0.0).to(tl.float32)
    for r in tl.static_range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + r
        in_head, in_tail = (head < dim) & (row < n_rows), (tail < dim) & (row < n_rows)
        x_head = tl.load(x_ptr + row * dim + head, mask=in_head, other=0.0).to(tl.float32)
        x_tail = tl.load(x_ptr + row * dim + tail, mask=in_tail, other=0.0).to(tl.float32)
        rstd = tl.rsqrt((tl.sum(x_head * x_head) + tl.sum(x_tail * x_tail)) / dim + eps)
        tl.store(rstd_ptr + row, rstd, mask=row < n_rows)
        tl.store(y_ptr + row * dim + head, (x_head * rstd * w_head).to(y_ptr.dtype.element_ty), mask=in_head)
        tl.store(y_ptr + row * dim + tail, (x_tail * rstd * w_tail).to(y_ptr.dtype.element_ty), mask=in_tail)


@triton.jit(do_not_specialize=["n_rows"])
def _bwd_kernel(
    x_ptr, w_ptr, rstd_ptr, dy_ptr, dx_ptr, dw_ptr, n_rows, dim, eps, WEIGHT_GRAD: tl.constexpr,
    FROM_OUTPUT: tl.constexpr, HEAD: tl.constexpr, TAIL: tl.constexpr, ROWS: tl.constexpr,
):  # fmt: skip
    """``x_ptr`` is the output under ``FROM_OUTPUT``, whose weight holds no zero: ``y / w`` is then ``x * rstd``."""
    head = tl.arange(0, HEAD)
    tail = HEAD + tl.arange(0, TAIL)
    w_head = tl.load(w_ptr + head).to(tl.float32)
    w_tail = tl.load(w_ptr + tail, mask=tail < dim, other=0.0).to(tl.float32)
    dw_head = tl.zeros((HEAD,), dtype=tl.float32)
    dw_tail = tl.zeros((TAIL,), dtype=tl.float32)
    for r in tl.static_range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + r
        in_head, in_tail = (head < dim) & (row < n_rows), (tail < dim) & (row < n_rows)
        x_head = tl.load(x_ptr + row * dim + head, mask=in_head, other=0.0).to(tl.float32)
        x_tail = tl.load(x_ptr + row * dim + tail, mask=in_tail, other=0.0).to(tl.float32)
        dy_head = tl.load(dy_ptr + row * dim + head, mask=in_head, other=0.0).to(tl.float32)
        dy_tail = tl.load(dy_ptr + row * dim + tail, mask=in_tail, other=0.0).to(tl.float32)
        g_head, g_tail = dy_head * w_head, dy_tail * w_tail
        if FROM_OUTPUT:
            rstd = tl.load(rstd_ptr + row, mask=row < n_rows, other=0.0)
            x_head, x_tail = x_head / w_head, tl.where(tail < dim, x_tail / w_tail, 0.0)
            projection = rstd * ((tl.sum(g_head * x_head) + tl.sum(g_tail * x_tail)) / dim)
        else:
            rstd = tl.rsqrt((tl.sum(x_head * x_head) + tl.sum(x_tail * x_tail)) / dim + eps)
            projection = (rstd * rstd * rstd) * ((tl.sum(g_head * x_head) + tl.sum(g_tail * x_tail)) / dim)
        dx_head, dx_tail = rstd * g_head - x_head * projection, rstd * g_tail - x_tail * projection
        tl.store(dx_ptr + row * dim + head, dx_head.to(dx_ptr.dtype.element_ty), mask=in_head)
        tl.store(dx_ptr + row * dim + tail, dx_tail.to(dx_ptr.dtype.element_ty), mask=in_tail)
        if WEIGHT_GRAD:
            dw_head += dy_head * x_head * rstd
            dw_tail += dy_tail * x_tail * rstd
    if WEIGHT_GRAD:
        tl.store(dw_ptr + tl.program_id(0).to(tl.int64) * dim + head, dw_head)
        tl.store(dw_ptr + tl.program_id(0).to(tl.int64) * dim + tail, dw_tail, mask=tail < dim)


def _launch(n_rows: int, dim: int) -> tuple[tuple[int], dict]:
    pieces = row_pieces(dim)
    shape = _WHOLE_ROWS if pieces["HEAD"] == dim else _SPLIT_ROWS
    return (triton.cdiv(n_rows, shape["ROWS"]),), {**pieces, **shape}


def _reads_output(weight: torch.Tensor) -> bool:
    """Whether the backward may read the input back from the output, as a frozen ``weight`` with no zero allows. The
    check reads the device back, so it runs once per weight: one whose version has moved since, as a frozen weight
    FSDP2 gathers in place does, keeps its input from then on."""
    if weight.requires_grad:
        return False
    version, zero_free = _zero_free.get(weight, (None, False))
    if version is None:
        zero_free = bool((weight != 0).all())
    _zero_free[weight] = (weight._version, zero_free and version in (None, weight._version))
    return _zero_free[weight][1]


class _NarrowedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, dtype):
        dim = x.shape[-1]
        flat = x.contiguous().view(-1, dim)
        out = torch.empty(flat.shape, device=x.device, dtype=dtype)
        rstd = torch.empty(flat.shape[0], device=x.device, dtype=torch.float32)
        grid, launch = _launch(flat.shape[0], dim)
        if flat.shape[0]:
            _fwd_kernel[grid](flat, weight, out, rstd, flat.shape[0], dim, eps, **launch)
        ctx.from_output = _reads_output(weight)
        ctx.save_for_backward(out if ctx.from_output else flat, weight, rstd)
        ctx.eps, ctx.shape, ctx.dtype = eps, x.shape, x.dtype
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out):
        flat, weight, rstd = ctx.saved_tensors
        n_rows, dim = flat.shape
        weight_grad = ctx.needs_input_grad[1]
        grid, launch = _launch(n_rows, dim)
        dx = torch.empty(flat.shape, device=flat.device, dtype=ctx.dtype)
        # One partial weight gradient per program, summed below.
        dw = torch.empty(grid[0], dim, device=flat.device, dtype=torch.float32) if weight_grad else dx
        if n_rows:
            _bwd_kernel[grid](
                flat, weight, rstd, grad_out.contiguous().view(-1, dim), dx, dw, n_rows, dim, ctx.eps,
                WEIGHT_GRAD=weight_grad, FROM_OUTPUT=ctx.from_output, **launch,
            )  # fmt: skip
        return dx.view(ctx.shape), dw.sum(0).to(weight.dtype) if weight_grad else None, None, None


def narrowed_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """``x``'s rows normalized and scaled by ``weight`` ``[dim]`` in fp32, returned in ``dtype``; CUDA only."""
    return _NarrowedRMSNorm.apply(x, weight, eps, dtype)
