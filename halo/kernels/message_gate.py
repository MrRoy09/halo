"""Inkling-2-Mini's message gate around its three projections, as Triton kernels: the projection input
``cat([norm(hidden), norm(message)])`` written once at the projection's dtype, and the combine
``(1 - tanh(forget)) * hidden + tanh(gain) * message``; and Inkling 2's attention output gate,
``attn * sigmoid(gate)`` at the attention's dtype. The message gate's kernels read ``hidden`` and ``message`` at their
row strides, so the views upstream unbinds from the stacked messages are read in place."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.rms_norm import row_pieces

# Elements per program of the elementwise kernels.
_BLOCK = 1024
# The gated blend's tile: 128 columns divide the hidden width of 2304.
_BLEND_ROWS = 8
_BLEND_COLS = 128
_BLEND_WARPS = 4
# Rows and warps per program of the blend that norms its rows, each held as its ``row_pieces``.
_NORMED_BLEND = {"ROWS": 1, "num_warps": 8}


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
def _normed_pair_fwd_kernel(
    hidden_ptr,
    message_ptr,
    out_ptr,
    rstd_ptr,
    n_rows,
    width,
    stride_h,
    stride_m,
    eps,
    HEAD: tl.constexpr,
    TAIL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, HEAD)
    tail = HEAD + tl.arange(0, TAIL)
    in_tail = tail < width
    for half in tl.static_range(2):
        src = hidden_ptr + row * stride_h if half == 0 else message_ptr + row * stride_m
        dst = out_ptr + row * 2 * width + half * width
        x_head = tl.load(src + head).to(tl.float32)
        x_tail = tl.load(src + tail, mask=in_tail, other=0.0).to(tl.float32)
        r = tl.rsqrt((tl.sum(x_head * x_head) + tl.sum(x_tail * x_tail)) / width + eps)
        tl.store(dst + head, x_head * r)
        tl.store(dst + tail, x_tail * r, mask=in_tail)
        tl.store(rstd_ptr + row * 2 + half, r)


@triton.jit(do_not_specialize=["n_rows"])
def _normed_pair_bwd_kernel(
    out_ptr,
    rstd_ptr,
    dout_ptr,
    carried_h_ptr,
    carried_m_ptr,
    dhidden_ptr,
    dmessage_ptr,
    n_rows,
    width,
    CARRIES: tl.constexpr,
    HEAD: tl.constexpr,
    TAIL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.arange(0, HEAD)
    tail = HEAD + tl.arange(0, TAIL)
    in_tail = tail < width
    for half in tl.static_range(2):
        y = out_ptr + row * 2 * width + half * width
        dy = dout_ptr + row * 2 * width + half * width
        dst = (dhidden_ptr if half == 0 else dmessage_ptr) + row * width
        y_head = tl.load(y + head).to(tl.float32)
        y_tail = tl.load(y + tail, mask=in_tail, other=0.0).to(tl.float32)
        dy_head = tl.load(dy + head).to(tl.float32)
        dy_tail = tl.load(dy + tail, mask=in_tail, other=0.0).to(tl.float32)
        r = tl.load(rstd_ptr + row * 2 + half)
        projection = (tl.sum(dy_head * y_head) + tl.sum(dy_tail * y_tail)) / width
        dx_head, dx_tail = r * (dy_head - y_head * projection), r * (dy_tail - y_tail * projection)
        if CARRIES:
            carried = (carried_h_ptr if half == 0 else carried_m_ptr) + row * width
            dx_head += tl.load(carried + head).to(tl.float32)
            dx_tail += tl.load(carried + tail, mask=in_tail, other=0.0).to(tl.float32)
        tl.store(dst + head, dx_head)
        tl.store(dst + tail, dx_tail, mask=in_tail)


@triton.jit
def _blend_tile(n_rows, WIDTH: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr):
    """The tile's row and column indices, ``[BLOCK_R, 1]`` and ``[1, BLOCK_C]``, and its mask."""
    rows = (tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R))[:, None]
    cols = (tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C))[None, :]
    mask = rows < n_rows
    if WIDTH % BLOCK_C != 0:
        mask = mask & (cols < WIDTH)
    return rows, cols, mask


@triton.jit(do_not_specialize=["n_rows"])
def _gated_blend_fwd_kernel(
    hidden_ptr,
    message_ptr,
    forget_ptr,
    gain_ptr,
    out_ptr,
    n_rows,
    stride_h,
    stride_m,
    WIDTH: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    rows, cols, mask = _blend_tile(n_rows, WIDTH, BLOCK_R, BLOCK_C)
    offs = rows * WIDTH + cols
    h = tl.load(hidden_ptr + rows * stride_h + cols, mask=mask).to(tl.float32)
    m = tl.load(message_ptr + rows * stride_m + cols, mask=mask).to(tl.float32)
    f = tanh(tl.load(forget_ptr + offs, mask=mask).to(tl.float32))
    g = tanh(tl.load(gain_ptr + offs, mask=mask).to(tl.float32))
    tl.store(out_ptr + offs, (1 - f) * h + g * m, mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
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
    n_rows,
    stride_h,
    stride_m,
    WIDTH: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    rows, cols, mask = _blend_tile(n_rows, WIDTH, BLOCK_R, BLOCK_C)
    offs = rows * WIDTH + cols
    h = tl.load(hidden_ptr + rows * stride_h + cols, mask=mask).to(tl.float32)
    m = tl.load(message_ptr + rows * stride_m + cols, mask=mask).to(tl.float32)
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
def _sigmoid_gate_bwd_kernel(out_ptr, gate_ptr, dout_ptr, dattn_ptr, dgate_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    out = tl.load(out_ptr + offs, mask=mask).to(tl.float32)
    s = tl.sigmoid(tl.load(gate_ptr + offs, mask=mask).to(tl.float32))
    dout = tl.load(dout_ptr + offs, mask=mask).to(tl.float32)
    tl.store(dattn_ptr + offs, dout * s, mask=mask)
    # attn * s is the output, which the projection after the gate holds for its own backward.
    tl.store(dgate_ptr + offs, dout * out * (1 - s), mask=mask)


@triton.jit
def _blended_row(hidden_ptr, message_ptr, logits_ptr, row, width, stride_h, stride_m, cols, mask, h_scale, m_scale):
    """One row's inputs and blend in fp32: ``h``, ``m``, ``tanh(forget)``, ``tanh(gain)`` and the blend, the logits
    one ``[rows, forget | gain]`` tensor. The scales turn a stored normed row back into the input it was made from."""
    h = tl.load(hidden_ptr + row * stride_h + cols, mask=mask, other=0.0).to(tl.float32) * h_scale
    m = tl.load(message_ptr + row * stride_m + cols, mask=mask, other=0.0).to(tl.float32) * m_scale
    logits = logits_ptr + row * 2 * width + cols
    f = tanh(tl.load(logits, mask=mask, other=0.0).to(tl.float32))
    g = tanh(tl.load(logits + width, mask=mask, other=0.0).to(tl.float32))
    return h, m, f, g, (1 - f) * h + g * m


@triton.jit(do_not_specialize=["n_rows"])
def _normed_blend_fwd_kernel(
    hidden_ptr,
    message_ptr,
    logits_ptr,
    weight_ptr,
    out_ptr,
    n_rows,
    width,
    stride_h,
    stride_m,
    eps,
    HEAD: tl.constexpr,
    TAIL: tl.constexpr,
    ROWS: tl.constexpr,
):
    head = tl.arange(0, HEAD)
    tail = HEAD + tl.arange(0, TAIL)
    w_head = tl.load(weight_ptr + head, mask=head < width, other=0.0).to(tl.float32)
    w_tail = tl.load(weight_ptr + tail, mask=tail < width, other=0.0).to(tl.float32)
    for r in tl.static_range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + r
        in_head, in_tail = (head < width) & (row < n_rows), (tail < width) & (row < n_rows)
        _, _, _, _, b_head = _blended_row(
            hidden_ptr, message_ptr, logits_ptr, row, width, stride_h, stride_m, head, in_head, 1.0, 1.0
        )
        _, _, _, _, b_tail = _blended_row(
            hidden_ptr, message_ptr, logits_ptr, row, width, stride_h, stride_m, tail, in_tail, 1.0, 1.0
        )
        rstd = tl.rsqrt((tl.sum(b_head * b_head) + tl.sum(b_tail * b_tail)) / width + eps)
        out = out_ptr + row * width
        tl.store(out + head, (b_head * rstd * w_head).to(out_ptr.dtype.element_ty), mask=in_head)
        tl.store(out + tail, (b_tail * rstd * w_tail).to(out_ptr.dtype.element_ty), mask=in_tail)


@triton.jit
def _store_blend_grads(dh_ptr, dm_ptr, dlogits_ptr, row, width, cols, mask, h, m, f, g, b, dy, rstd, projection):
    """The four input gradients of one piece of a row, from the gradient ``dy`` over its weighted norm's input."""
    db = rstd * dy - b * (rstd * rstd * rstd) * projection
    tl.store(dh_ptr + row * width + cols, (1 - f) * db, mask=mask)
    tl.store(dm_ptr + row * width + cols, g * db, mask=mask)
    dlogits = dlogits_ptr + row * 2 * width + cols
    tl.store(dlogits, -h * db * (1 - f * f), mask=mask)
    tl.store(dlogits + width, m * db * (1 - g * g), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _normed_blend_bwd_kernel(
    pair_ptr,
    rstd_ptr,
    logits_ptr,
    weight_ptr,
    dout_ptr,
    dh_ptr,
    dm_ptr,
    dlogits_ptr,
    n_rows,
    width,
    eps,
    HEAD: tl.constexpr,
    TAIL: tl.constexpr,
    ROWS: tl.constexpr,
):
    head = tl.arange(0, HEAD)
    tail = HEAD + tl.arange(0, TAIL)
    w_head = tl.load(weight_ptr + head, mask=head < width, other=0.0).to(tl.float32)
    w_tail = tl.load(weight_ptr + tail, mask=tail < width, other=0.0).to(tl.float32)
    for r in tl.static_range(ROWS):
        row = tl.program_id(0).to(tl.int64) * ROWS + r
        in_head, in_tail = (head < width) & (row < n_rows), (tail < width) & (row < n_rows)
        # The pair holds each input over its row's root mean square, whose inverse the pair stored.
        stored = tl.minimum(row, n_rows - 1) * 2
        h_rms, m_rms = 1.0 / tl.load(rstd_ptr + stored), 1.0 / tl.load(rstd_ptr + stored + 1)
        h1, m1, f1, g1, b1 = _blended_row(
            pair_ptr, pair_ptr + width, logits_ptr, row, width, 2 * width, 2 * width, head, in_head, h_rms, m_rms
        )
        h2, m2, f2, g2, b2 = _blended_row(
            pair_ptr, pair_ptr + width, logits_ptr, row, width, 2 * width, 2 * width, tail, in_tail, h_rms, m_rms
        )
        dy1 = tl.load(dout_ptr + row * width + head, mask=in_head, other=0.0).to(tl.float32) * w_head
        dy2 = tl.load(dout_ptr + row * width + tail, mask=in_tail, other=0.0).to(tl.float32) * w_tail
        rstd = tl.rsqrt((tl.sum(b1 * b1) + tl.sum(b2 * b2)) / width + eps)
        projection = (tl.sum(dy1 * b1) + tl.sum(dy2 * b2)) / width
        _store_blend_grads(
            dh_ptr, dm_ptr, dlogits_ptr, row, width, head, in_head, h1, m1, f1, g1, b1, dy1, rstd, projection
        )
        _store_blend_grads(
            dh_ptr, dm_ptr, dlogits_ptr, row, width, tail, in_tail, h2, m2, f2, g2, b2, dy2, rstd, projection
        )


def _flat_grid(n: int) -> tuple[int]:
    return (triton.cdiv(n, _BLOCK),)


def _as_rows(t: torch.Tensor) -> torch.Tensor:
    """``t`` as ``[rows, width]``, a view wherever its rows are evenly strided with unit-stride columns."""
    return (t if t.stride(-1) == 1 else t.contiguous()).reshape(-1, t.shape[-1])


class _NormedPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, eps, dtype):
        width = hidden.shape[-1]
        h, m = _as_rows(hidden), _as_rows(message)
        out = torch.empty(h.shape[0], 2 * width, device=h.device, dtype=dtype)
        rstd = torch.empty(h.shape[0], 2, device=h.device, dtype=torch.float32)
        if h.shape[0]:
            _normed_pair_fwd_kernel[(h.shape[0],)](
                h, m, out, rstd, h.shape[0], width, h.stride(0), m.stride(0), eps, **row_pieces(width)
            )
        # The output and each row's inverse root mean square, in place of the two inputs.
        ctx.save_for_backward(out, rstd)
        ctx.mark_non_differentiable(rstd)
        ctx.shapes, ctx.dtypes = (hidden.shape, message.shape), (hidden.dtype, message.dtype)
        # Unset, a backward reaching only the pair would be handed zeros for the two inputs it returns.
        ctx.set_materialize_grads(False)
        return out.view(*hidden.shape[:-1], 2 * width), hidden, message, rstd

    @staticmethod
    def backward(ctx, grad_out, grad_hidden, grad_message, _):
        if grad_out is None:
            return grad_hidden, grad_message, None, None
        out, rstd = ctx.saved_tensors
        carried = [grad_hidden, grad_message]
        # Both or neither, as the gate's blend sends them; one alone is added below.
        carries = all(g is not None for g in carried)
        n_rows, width = out.shape[0], out.shape[1] // 2
        dh, dm = (torch.empty(n_rows, width, device=out.device, dtype=dtype) for dtype in ctx.dtypes)
        if n_rows:
            _normed_pair_bwd_kernel[(n_rows,)](
                out,
                rstd,
                grad_out.contiguous(),
                *((g.contiguous().view(dh.shape) for g in carried) if carries else (None, None)),
                dh,
                dm,
                n_rows,
                width,
                CARRIES=carries,
                **row_pieces(width),
            )
        grads = [dh.view(ctx.shapes[0]), dm.view(ctx.shapes[1])]
        if not carries:
            grads = [d if g is None else d + g for d, g in zip(grads, carried, strict=True)]
        return *grads, None, None


def _launch_blend(kernel, h: torch.Tensor, m: torch.Tensor, *buffers: torch.Tensor) -> None:
    n_rows, width = h.shape
    kernel[(triton.cdiv(n_rows, _BLEND_ROWS), triton.cdiv(width, _BLEND_COLS))](
        h,
        m,
        *buffers,
        n_rows,
        h.stride(0),
        m.stride(0),
        WIDTH=width,
        BLOCK_R=_BLEND_ROWS,
        BLOCK_C=_BLEND_COLS,
        num_warps=_BLEND_WARPS,
    )


class _GatedBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, forget_logits, gain_logits):
        h, m = _as_rows(hidden), _as_rows(message)
        logits = [t.contiguous().view(h.shape) for t in (forget_logits, gain_logits)]
        out = torch.empty(hidden.shape, device=hidden.device, dtype=torch.float32)
        if out.numel():
            _launch_blend(_gated_blend_fwd_kernel, h, m, *logits, out)
        ctx.save_for_backward(h, m, *logits)
        ctx.shape = hidden.shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        h, m, forget, gain = ctx.saved_tensors
        grads = [torch.empty(h.shape, device=h.device, dtype=t.dtype) for t in (h, m, forget, gain)]
        if grad_out.numel():
            _launch_blend(_gated_blend_bwd_kernel, h, m, forget, gain, grad_out.contiguous(), *grads)
        return tuple(g.view(ctx.shape) for g in grads)


class _NormedGatedBlend(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, logits, weight, eps, dtype, pair, rstd, remade):
        h, m = _as_rows(hidden), _as_rows(message)
        n_rows, width = h.shape
        logits = logits.contiguous().view(n_rows, 2 * width)
        out = torch.empty(h.shape, device=h.device, dtype=dtype)
        ctx.launch = (
            (triton.cdiv(n_rows, _NORMED_BLEND["ROWS"]),),
            (n_rows, width, eps),
            {**row_pieces(width), **_NORMED_BLEND},
        )
        grid, _, tile = ctx.launch
        if n_rows:
            _normed_blend_fwd_kernel[grid](
                h, m, logits, weight, out, n_rows, width, h.stride(0), m.stride(0), eps, **tile
            )
        # Neither the blend, which the backward makes again, nor its two fp32 inputs, which it reads back from the
        # normed pair the gate's projections were handed, nor logits it can make again.
        ctx.save_for_backward(pair.reshape(n_rows, 2 * width), rstd, weight, *(() if remade else (logits,)))
        ctx.remade, ctx.shape, ctx.dtypes = remade, hidden.shape, (h.dtype, m.dtype)
        return out.view(hidden.shape)

    @staticmethod
    def backward(ctx, grad_out):
        pair, rstd, weight, *held = ctx.saved_tensors
        logits = held[0] if held else F.linear(*ctx.remade).view(pair.shape)
        grid, (n_rows, width, eps), tile = ctx.launch
        dh, dm = (torch.empty(n_rows, width, device=pair.device, dtype=dtype) for dtype in ctx.dtypes)
        dlogits = torch.empty_like(logits)
        if n_rows:
            _normed_blend_bwd_kernel[grid](
                pair, rstd, logits, weight, grad_out.contiguous().view(n_rows, width), dh, dm, dlogits,
                n_rows, width, eps, **tile,
            )  # fmt: skip
        grads = dh.view(ctx.shape), dm.view(ctx.shape), dlogits.view(*ctx.shape[:-1], 2 * width)
        return *grads, None, None, None, None, None, None


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, attn, gate_logits):
        attn, gate_logits = attn.contiguous(), gate_logits.contiguous()
        out = torch.empty_like(attn)
        n = out.numel()
        if n:
            _sigmoid_gate_fwd_kernel[_flat_grid(n)](attn, gate_logits, out, n, BLOCK=_BLOCK)
        ctx.save_for_backward(out, gate_logits)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        out, gate_logits = ctx.saved_tensors
        dattn, dgate = torch.empty_like(out), torch.empty_like(gate_logits)
        n = out.numel()
        if n:
            _sigmoid_gate_bwd_kernel[_flat_grid(n)](
                out, gate_logits, grad_out.contiguous(), dattn, dgate, n, BLOCK=_BLOCK
            )
        return dattn, dgate


def normed_pair(
    hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """``cat([norm(hidden), norm(message)], -1)`` at ``dtype``, each half weightless-RMS-normed in fp32, then ``hidden``
    and ``message`` again for the gate's blend to read: the gradient the blend sends each joins the norm's in the
    pair's backward kernel, where reading the inputs themselves would add the two in a kernel of its own. Last, on
    CUDA, each row's two inverse root mean squares, ``[rows, 2]``: the backward reads the pair and these, and holds
    neither input."""
    if hidden.is_cuda:
        return _NormedPair.apply(hidden, message, float(eps), dtype)
    return normed_pair_eager(hidden, message, eps, dtype), hidden, message, None


def gated_blend(hidden, message, forget_logits, gain_logits) -> torch.Tensor:
    """``(1 - tanh(forget_logits)) * hidden + tanh(gain_logits) * message`` in fp32, the four inputs of one shape."""
    if hidden.is_cuda:
        return _GatedBlend.apply(hidden, message, forget_logits, gain_logits)
    return gated_blend_eager(hidden, message, forget_logits, gain_logits)


def normed_gated_blend(
    hidden,
    message,
    logits: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    dtype: torch.dtype,
    pair: torch.Tensor,
    rstd: torch.Tensor,
    remade: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
) -> torch.Tensor:
    """:func:`gated_blend` then the weighted RMSNorm its reader runs on it, ``blend * rsqrt(mean(blend²) + eps) *
    weight`` in fp32 rounded once to ``dtype``, as one kernel per direction, the two logits one ``[..., forget |
    gain]`` tensor. It holds no blend: the backward makes it again from ``pair`` and ``rstd``, :func:`normed_pair`'s
    of the two inputs, so it holds neither input. With ``remade``, the input, weight and bias ``F.linear`` made
    ``logits`` from, none of them trained, it holds no logits either and makes them again. CUDA only, and ``weight``
    frozen: it computes no weight gradient and raises on one."""
    if weight.requires_grad:
        raise ValueError("normed_gated_blend computes no weight gradient; run the norm after gated_blend instead")
    return _NormedGatedBlend.apply(hidden, message, logits, weight, float(eps), dtype, pair.detach(), rstd, remade)


def sigmoid_gate(attn: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``attn * sigmoid(gate_logits)`` in fp32, cast to ``attn``'s dtype."""
    if attn.is_cuda:
        return _SigmoidGate.apply(attn, gate_logits)
    return sigmoid_gate_eager(attn, gate_logits)
