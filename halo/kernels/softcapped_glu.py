"""Inkling 2's softcapped SwiGLU, ``softcap(gate, a) * sigmoid(gate) * softcap(up, b)`` in fp32 and cast back, as one
Triton kernel per direction over row-strided ``gate`` and ``up``, so the expert path's ``[gate | up]`` halves are read
in place. Each program takes a rows-by-columns tile; a column block that divides the width, as 128 does Inkling 2's 1152,
leaves no lane masked off and lets the loads vectorize."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.fused_glu import fused_glu_enabled

# The tile and warps were the fastest of 24 at Inkling 2's expert shape, within 1% in both directions.
_BLOCK_ROWS = 8
_BLOCK_COLS = 128
_WARPS = 4
# The routed backward holds whole rows: the fastest of 45 tiles and warp counts at the same shape, by 10%.
_ROUTED_WARPS = 8


def softcapped_glu_eager(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    g, u = gate.float(), up.float()
    return (torch.tanh(g / gate_cap) * gate_cap * torch.sigmoid(g) * (torch.tanh(u / up_cap) * up_cap)).to(gate.dtype)


# ``n_rows`` changes every step; specialized, each class of it would compile its own binary mid-run.
@triton.jit(do_not_specialize=["n_rows"])
def _fwd_kernel(
    gate_ptr,
    up_ptr,
    out_ptr,
    n_rows,
    stride_gate,
    stride_up,
    stride_out,
    gate_cap,
    up_cap,
    WIDTH: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    rows = (tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R))[:, None]
    cols = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C))[None, :]
    mask = rows < n_rows
    if WIDTH % BLOCK_C != 0:
        mask = mask & (cols < WIDTH)
    g = tl.load(gate_ptr + rows * stride_gate + cols, mask=mask).to(tl.float32)
    u = tl.load(up_ptr + rows * stride_up + cols, mask=mask).to(tl.float32)
    out = tanh(g / gate_cap) * gate_cap * tl.sigmoid(g) * (tanh(u / up_cap) * up_cap)
    tl.store(out_ptr + rows * stride_out + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    stride_gate,
    stride_up,
    stride_grad,
    gate_cap,
    up_cap,
    WIDTH: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    rows = (tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R))[:, None]
    cols = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C))[None, :]
    mask = rows < n_rows
    if WIDTH % BLOCK_C != 0:
        mask = mask & (cols < WIDTH)
    g = tl.load(gate_ptr + rows * stride_gate + cols, mask=mask).to(tl.float32)
    u = tl.load(up_ptr + rows * stride_up + cols, mask=mask).to(tl.float32)
    dout = tl.load(dout_ptr + rows * WIDTH + cols, mask=mask).to(tl.float32)
    tg, tu, s = tanh(g / gate_cap), tanh(u / up_cap), tl.sigmoid(g)
    gate_term, up_term = tg * gate_cap * s, tu * up_cap
    # d softcap(x, c)/dx = 1 - tanh(x/c)^2; d sigmoid/dx = s(1 - s).
    dgate = dout * up_term * ((1.0 - tg * tg) * s + tg * gate_cap * s * (1.0 - s))
    dup = dout * gate_term * (1.0 - tu * tu)
    tl.store(dgate_ptr + rows * stride_grad + cols, dgate, mask=mask)
    tl.store(dup_ptr + rows * stride_grad + cols, dup, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _routed_bwd_kernel(
    gate_up_ptr,
    dout_ptr,
    weight_ptr,
    grad_ptr,
    dweight_ptr,
    n_rows,
    gate_cap,
    up_cap,
    WIDTH: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """:func:`_bwd_kernel` over whole rows of a dense ``[gate | up]``, which also sums each row's
    ``<dout, out> / weight``."""
    rows = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    in_rows = rows < n_rows
    dot = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for start in tl.static_range(0, WIDTH, BLOCK_C):
        cols = (start + tl.arange(0, BLOCK_C))[None, :]
        mask = in_rows[:, None] & (cols < WIDTH)
        gate_at = rows[:, None] * (2 * WIDTH) + cols
        # A lane masked off reads zeros, which add nothing to the row's sum.
        g = tl.load(gate_up_ptr + gate_at, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gate_up_ptr + gate_at + WIDTH, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(dout_ptr + rows[:, None] * WIDTH + cols, mask=mask, other=0.0).to(tl.float32)
        tg, tu, s = tanh(g / gate_cap), tanh(u / up_cap), tl.sigmoid(g)
        gate_term, up_term = tg * gate_cap * s, tu * up_cap
        dgate = dout * up_term * ((1.0 - tg * tg) * s + tg * gate_cap * s * (1.0 - s))
        dup = dout * gate_term * (1.0 - tu * tu)
        tl.store(grad_ptr + gate_at, dgate, mask=mask)
        tl.store(grad_ptr + gate_at + WIDTH, dup, mask=mask)
        dot += tl.sum(dout * gate_term * up_term, axis=1)
    weight = tl.load(weight_ptr + rows, mask=in_rows, other=1.0).to(tl.float32)
    # A row weighted by zero sent no gradient here to read its weight's from.
    tl.store(dweight_ptr + rows, tl.where(weight != 0.0, dot / weight, 0.0), mask=in_rows)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _launch(kernel, gate: torch.Tensor, up: torch.Tensor, *buffers: torch.Tensor, caps: tuple[float, float]) -> None:
    """``buffers`` end with the tensors the kernel writes, which share a row stride."""
    n_rows, width = gate.shape
    kernel[(triton.cdiv(n_rows, _BLOCK_ROWS), triton.cdiv(width, _BLOCK_COLS))](
        gate,
        up,
        *buffers,
        n_rows,
        gate.stride(0),
        up.stride(0),
        buffers[-1].stride(0),
        *caps,
        WIDTH=width,
        BLOCK_R=_BLOCK_ROWS,
        BLOCK_C=_BLOCK_COLS,
        num_warps=_WARPS,
    )


class _SoftcappedGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        shape, gate2d, up2d = gate.shape, _as_rows(gate), _as_rows(up)
        out = torch.empty(gate2d.shape, device=gate.device, dtype=gate.dtype)
        _launch(_fwd_kernel, gate2d, up2d, out, caps=(gate_cap, up_cap))
        ctx.save_for_backward(gate2d, up2d)
        ctx.caps, ctx.shape = (gate_cap, up_cap), shape
        return out.view(shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate, up = ctx.saved_tensors
        dgate = torch.empty_like(gate, memory_format=torch.contiguous_format)
        dup = torch.empty_like(up, memory_format=torch.contiguous_format)
        _launch(_bwd_kernel, gate, up, grad_out.contiguous().view(gate.shape), dgate, dup, caps=ctx.caps)
        return dgate.view(ctx.shape), dup.view(ctx.shape), None, None


class _PackedSoftcappedGLU(torch.autograd.Function):
    """Over ``[gate | up]`` as one tensor: the backward writes its gradient's two halves in place, where autograd
    would concatenate the two the unpacked function returns."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        rows = gate_up.view(-1, gate_up.shape[-1])
        width = rows.shape[1] // 2
        out = torch.empty(rows.shape[0], width, device=rows.device, dtype=rows.dtype)
        _launch(_fwd_kernel, rows[:, :width], rows[:, width:], out, caps=(gate_cap, up_cap))
        ctx.save_for_backward(rows)
        ctx.caps, ctx.shape = (gate_cap, up_cap), gate_up.shape
        return out.view(*gate_up.shape[:-1], width)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (rows,) = ctx.saved_tensors
        width = rows.shape[1] // 2
        grad = torch.empty_like(rows)
        _launch(
            _bwd_kernel,
            rows[:, :width],
            rows[:, width:],
            grad_out.contiguous().view(-1, width),
            grad[:, :width],
            grad[:, width:],
            caps=ctx.caps,
        )
        return grad.view(ctx.shape), None, None


class _RoutedSoftcappedGLU(torch.autograd.Function):
    """The packed activation of rows the loss reads only as ``weights[row] * linear(out[row])``, a linear map with no
    bias. The gradient of ``weights[row]`` is then ``<grad_out[row], out[row]> / weights[row]``, which the backward
    kernel sums from the operands it reads, so nothing holds ``linear(out)`` for it."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, weights: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        width = gate_up.shape[1] // 2
        out = torch.empty(gate_up.shape[0], width, device=gate_up.device, dtype=gate_up.dtype)
        _launch(_fwd_kernel, gate_up[:, :width], gate_up[:, width:], out, caps=(gate_cap, up_cap))
        ctx.save_for_backward(gate_up, weights)
        ctx.caps = (gate_cap, up_cap)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_up, weights = ctx.saved_tensors
        n_rows, width = gate_up.shape[0], gate_up.shape[1] // 2
        grad, grad_weights = torch.empty_like(gate_up), torch.empty_like(weights)
        _routed_bwd_kernel[(triton.cdiv(n_rows, _BLOCK_ROWS),)](
            gate_up,
            grad_out.contiguous(),
            weights,
            grad,
            grad_weights,
            n_rows,
            *ctx.caps,
            WIDTH=width,
            BLOCK_R=_BLOCK_ROWS,
            BLOCK_C=_BLOCK_COLS,
            num_warps=_ROUTED_WARPS,
        )
        return grad, grad_weights, None, None


def routed_softcapped_glu(
    gate_up: torch.Tensor, weights: torch.Tensor, gate_cap: float, up_cap: float
) -> torch.Tensor:
    """:func:`softcapped_glu` over the CUDA rows ``[rows, gate | up]``, which also sends ``weights`` (``[rows]``) their
    gradient where the loss reads each output row only as ``weights[row] * linear(out[row])`` with no bias. The
    caller then hands whatever applies ``weights`` a detached copy."""
    return _RoutedSoftcappedGLU.apply(gate_up.contiguous(), weights.contiguous(), float(gate_cap), float(up_cap))


def _packed(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor | None:
    """The tensor ``gate`` and ``up`` are the two halves of, as one ``chunk`` of the expert path's ``[gate | up]``
    makes them, or None: a gradient sent to it is then the one autograd would send through the two halves."""
    base, width = gate._base, gate.shape[-1]
    if base is None or up._base is not base or not base.is_contiguous():
        return None
    halves = (
        gate.shape == up.shape
        and base.shape == (*gate.shape[:-1], 2 * width)
        and gate.stride() == up.stride() == base.stride()
        and gate.storage_offset() == base.storage_offset()
        and up.storage_offset() == base.storage_offset() + width
    )
    one_node = (
        gate.requires_grad == up.requires_grad == base.requires_grad
        and gate.grad_fn is up.grad_fn
        and gate._backward_hooks is None
        and up._backward_hooks is None
    )
    return base if halves and one_node else None


def softcapped_glu(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """The fused kernel on CUDA, the eager body elsewhere and under ``HALO_FUSED_GLU=0``."""
    if gate.is_cuda and fused_glu_enabled():
        gate_up = _packed(gate, up)
        if gate_up is not None:
            return _PackedSoftcappedGLU.apply(gate_up, float(gate_cap), float(up_cap))
        return _SoftcappedGLU.apply(gate, up, float(gate_cap), float(up_cap))
    return softcapped_glu_eager(gate, up, gate_cap, up_cap)
