"""Inkling 2's softcapped SwiGLU, ``softcap(gate, a) * sigmoid(gate) * softcap(up, b)`` in fp32 and cast back, as one
Triton kernel per direction over row-strided ``gate`` and ``up``, so the expert path's ``[gate | up]`` halves are read
in place."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.fused_glu import fused_glu_enabled

# Rows per program; the whole expert width is one block.
_ROWS = 4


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
    width,
    stride_gate,
    stride_up,
    gate_cap,
    up_cap,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.arange(0, BLOCK)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < width) & (row < n_rows)
        g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        u = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        out = tanh(g / gate_cap) * gate_cap * tl.sigmoid(g) * (tanh(u / up_cap) * up_cap)
        tl.store(out_ptr + row * width + cols, out, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _bwd_kernel(
    gate_ptr,
    up_ptr,
    dout_ptr,
    dgate_ptr,
    dup_ptr,
    n_rows,
    width,
    stride_gate,
    stride_up,
    gate_cap,
    up_cap,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
):
    row0 = tl.program_id(0).to(tl.int64) * ROWS
    cols = tl.arange(0, BLOCK)
    for r in tl.static_range(ROWS):
        row = row0 + r
        mask = (cols < width) & (row < n_rows)
        g = tl.load(gate_ptr + row * stride_gate + cols, mask=mask).to(tl.float32)
        u = tl.load(up_ptr + row * stride_up + cols, mask=mask).to(tl.float32)
        dout = tl.load(dout_ptr + row * width + cols, mask=mask).to(tl.float32)
        tg, tu, s = tanh(g / gate_cap), tanh(u / up_cap), tl.sigmoid(g)
        gate_term, up_term = tg * gate_cap * s, tu * up_cap
        # d softcap(x, c)/dx = 1 - tanh(x/c)^2; d sigmoid/dx = s(1 - s).
        dgate = dout * up_term * ((1.0 - tg * tg) * s + tg * gate_cap * s * (1.0 - s))
        dup = dout * gate_term * (1.0 - tu * tu)
        tl.store(dgate_ptr + row * width + cols, dgate, mask=mask)
        tl.store(dup_ptr + row * width + cols, dup, mask=mask)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    if t.stride(-1) != 1:
        t = t.contiguous()
    return t.reshape(-1, t.shape[-1])


def _launch(kernel, gate: torch.Tensor, up: torch.Tensor, *buffers: torch.Tensor, caps: tuple[float, float]) -> None:
    n_rows, width = gate.shape
    kernel[(triton.cdiv(n_rows, _ROWS),)](
        gate,
        up,
        *buffers,
        n_rows,
        width,
        gate.stride(0),
        up.stride(0),
        *caps,
        BLOCK=triton.next_power_of_2(width),
        ROWS=_ROWS,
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


def softcapped_glu(gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
    """The fused kernel on CUDA, the eager body elsewhere and under ``HALO_FUSED_GLU=0``."""
    if gate.is_cuda and fused_glu_enabled():
        return _SoftcappedGLU.apply(gate, up, float(gate_cap), float(up_cap))
    return softcapped_glu_eager(gate, up, gate_cap, up_cap)
