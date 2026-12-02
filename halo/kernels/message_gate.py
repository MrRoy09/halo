"""Inkling-2-Mini's message gate around its three projections, as Triton kernels: the projection input
``cat([norm(hidden), norm(message)])`` written once at the projection's dtype, and the combine
``(1 - tanh(forget)) * hidden + tanh(gain) * message``; and Inkling 2's attention output gate,
``attn * sigmoid(gate)`` at the attention's dtype."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

# Elements per program of the elementwise kernels.
_BLOCK = 1024


def normed_pair_eager(hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    def norm(x):
        x = x.float()
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)

    return torch.cat([norm(hidden), norm(message)], dim=-1).to(dtype)


def gated_blend_eager(hidden, message, forget_logits, gain_logits) -> torch.Tensor:
    hidden, message = hidden.float(), message.float()
    return (1 - torch.tanh(forget_logits.float())) * hidden + torch.tanh(gain_logits.float()) * message


def sigmoid_gate_eager(attn: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    return (attn.float() * torch.sigmoid(gate_logits.float())).to(attn.dtype)


# The row count changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_rows"])
def _normed_pair_fwd_kernel(hidden_ptr, message_ptr, out_ptr, n_rows, width, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    for half in tl.static_range(2):
        src = hidden_ptr if half == 0 else message_ptr
        x = tl.load(src + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        y = x * tl.rsqrt(tl.sum(x * x) / width + eps)
        tl.store(out_ptr + row * 2 * width + half * width + cols, y, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _normed_pair_bwd_kernel(
    hidden_ptr, message_ptr, dout_ptr, dhidden_ptr, dmessage_ptr, n_rows, width, eps, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    for half in tl.static_range(2):
        src = hidden_ptr if half == 0 else message_ptr
        dst = dhidden_ptr if half == 0 else dmessage_ptr
        x = tl.load(src + row * width + cols, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dout_ptr + row * 2 * width + half * width + cols, mask=mask, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x) / width + eps)
        y = x * r
        tl.store(dst + row * width + cols, r * (dy - y * tl.sum(dy * y) / width), mask=mask)


@triton.jit
def _gated_blend_fwd_kernel(hidden_ptr, message_ptr, forget_ptr, gain_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    h = tl.load(hidden_ptr + offs, mask=mask).to(tl.float32)
    m = tl.load(message_ptr + offs, mask=mask).to(tl.float32)
    f = tanh(tl.load(forget_ptr + offs, mask=mask).to(tl.float32))
    g = tanh(tl.load(gain_ptr + offs, mask=mask).to(tl.float32))
    tl.store(out_ptr + offs, (1 - f) * h + g * m, mask=mask)


@triton.jit
def _gated_blend_bwd_kernel(
    hidden_ptr,
    message_ptr,
    forget_ptr,
    gain_ptr,
    dout_ptr,
    dh_ptr,
    dm_ptr,
    dforget_ptr,
    dgain_ptr,
    n,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    h = tl.load(hidden_ptr + offs, mask=mask).to(tl.float32)
    m = tl.load(message_ptr + offs, mask=mask).to(tl.float32)
    f = tanh(tl.load(forget_ptr + offs, mask=mask).to(tl.float32))
    g = tanh(tl.load(gain_ptr + offs, mask=mask).to(tl.float32))
    dout = tl.load(dout_ptr + offs, mask=mask).to(tl.float32)
    tl.store(dh_ptr + offs, (1 - f) * dout, mask=mask)
    tl.store(dm_ptr + offs, g * dout, mask=mask)
    tl.store(dforget_ptr + offs, -h * dout * (1 - f * f), mask=mask)
    tl.store(dgain_ptr + offs, m * dout * (1 - g * g), mask=mask)


@triton.jit
def _sigmoid_gate_fwd_kernel(attn_ptr, gate_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(attn_ptr + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(tl.load(gate_ptr + offs, mask=mask).to(tl.float32))
    tl.store(out_ptr + offs, a * s, mask=mask)


@triton.jit
def _sigmoid_gate_bwd_kernel(attn_ptr, gate_ptr, dout_ptr, dattn_ptr, dgate_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    a = tl.load(attn_ptr + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(tl.load(gate_ptr + offs, mask=mask).to(tl.float32))
    dout = tl.load(dout_ptr + offs, mask=mask).to(tl.float32)
    tl.store(dattn_ptr + offs, dout * s, mask=mask)
    tl.store(dgate_ptr + offs, dout * a * s * (1 - s), mask=mask)


def _flat_grid(n: int) -> tuple[int]:
    return (triton.cdiv(n, _BLOCK),)


class _NormedPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, eps, dtype):
        width = hidden.shape[-1]
        h, m = hidden.contiguous().view(-1, width), message.contiguous().view(-1, width)
        out = torch.empty(h.shape[0], 2 * width, device=h.device, dtype=dtype)
        if h.shape[0]:
            _normed_pair_fwd_kernel[(h.shape[0],)](
                h, m, out, h.shape[0], width, eps, BLOCK=triton.next_power_of_2(width)
            )
        ctx.save_for_backward(h, m)
        ctx.eps, ctx.shapes = eps, (hidden.shape, message.shape)
        return out.view(*hidden.shape[:-1], 2 * width)

    @staticmethod
    def backward(ctx, grad_out):
        h, m = ctx.saved_tensors
        dh, dm = torch.empty_like(h), torch.empty_like(m)
        if h.shape[0]:
            _normed_pair_bwd_kernel[(h.shape[0],)](
                h,
                m,
                grad_out.contiguous(),
                dh,
                dm,
                h.shape[0],
                h.shape[1],
                ctx.eps,
                BLOCK=triton.next_power_of_2(h.shape[1]),
            )
        return dh.view(ctx.shapes[0]), dm.view(ctx.shapes[1]), None, None


class _GatedBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, forget_logits, gain_logits):
        inputs = [t.contiguous() for t in (hidden, message, forget_logits, gain_logits)]
        out = torch.empty(hidden.shape, device=hidden.device, dtype=torch.float32)
        n = out.numel()
        if n:
            _gated_blend_fwd_kernel[_flat_grid(n)](*inputs, out, n, BLOCK=_BLOCK)
        ctx.save_for_backward(*inputs)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        inputs = ctx.saved_tensors
        grads = [torch.empty_like(t) for t in inputs]
        n = grad_out.numel()
        if n:
            _gated_blend_bwd_kernel[_flat_grid(n)](*inputs, grad_out.contiguous(), *grads, n, BLOCK=_BLOCK)
        return tuple(grads)


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn, gate_logits):
        attn, gate_logits = attn.contiguous(), gate_logits.contiguous()
        out = torch.empty_like(attn)
        n = out.numel()
        if n:
            _sigmoid_gate_fwd_kernel[_flat_grid(n)](attn, gate_logits, out, n, BLOCK=_BLOCK)
        ctx.save_for_backward(attn, gate_logits)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        attn, gate_logits = ctx.saved_tensors
        dattn, dgate = torch.empty_like(attn), torch.empty_like(gate_logits)
        n = attn.numel()
        if n:
            _sigmoid_gate_bwd_kernel[_flat_grid(n)](
                attn, gate_logits, grad_out.contiguous(), dattn, dgate, n, BLOCK=_BLOCK
            )
        return dattn, dgate


def normed_pair(hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """``cat([norm(hidden), norm(message)], -1)`` at ``dtype``, each half weightless-RMS-normed in fp32."""
    if hidden.is_cuda:
        return _NormedPair.apply(hidden, message, float(eps), dtype)
    return normed_pair_eager(hidden, message, eps, dtype)


def gated_blend(hidden, message, forget_logits, gain_logits) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden + tanh(gain_logits) * message`` in fp32, the four inputs of one shape."""
    if hidden.is_cuda:
        return _GatedBlend.apply(hidden, message, forget_logits, gain_logits)
    return gated_blend_eager(hidden, message, forget_logits, gain_logits)


def sigmoid_gate(attn: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``attn * sigmoid(gate_logits)`` in fp32, cast to ``attn``'s dtype."""
    if attn.is_cuda:
        return _SigmoidGate.apply(attn, gate_logits)
    return sigmoid_gate_eager(attn, gate_logits)
