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
