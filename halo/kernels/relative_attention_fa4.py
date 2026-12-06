"""Inkling 2's relative attention on FA4's SM100 kernels: the relative logits enter through FA4's score hooks, read
from copies skewed so a thread's scores are whole aligned vectors, the forward's built from the logits' two
rank-``d_rel`` factors, and the per-query sinks scale the output by ``sigmoid(lse - sink)``. Rows are single documents
with any padding on the right."""

from __future__ import annotations

import functools
from typing import NamedTuple

import cutlass
import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass import BFloat16, Float32, Int32
from flash_attn.cute.flash_bwd_sm100 import FlashAttentionBackwardSm100

# The autograd wrapper behind flash_attn_func hands the backward the forward's hooks and aux tensors; these reads
# differ by pass (a skew per pass, a gradient buffer), so the entry points are called directly.
from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd

# One aligned load or store: 16 bf16, two 16-byte vectors.
_VECTOR = 16
# Scores per forward hook call (two loads under one branch); 64 and 128 spill.
_FORWARD_WIDTH = 32
# Scores per backward hook call; wider measured slower.
_BACKWARD_WIDTH = 16
# Elements ahead along a bias row to prefetch: the next key (forward) or query (backward) tile.
_PREFETCH = 128
# FA4's 2-CTA backward pairs 128-key tiles, and whole tiles keep its out-of-range index wrap off the hooks.
_LENGTH_MULTIPLE = 256
# Flat bias buffers end in a zero run the hooks point skipped vectors at, plus room for the prefetch past it.
_TAIL = 2 * _PREFETCH


def _forward_row(length, extent):
    """Elements per (batch, head) of the forward skew: query ``q``'s distance ``d`` at ``q (extent + V - 1) + d +
    V - 1``, so key ``k``'s vector starts at ``q (extent + V) - k``, aligned; gap columns and the tail are zero."""
    return (length + 2) * (extent + _VECTOR)


def _backward_row(length, extent):
    """Elements per (batch, head) of the backward skew: key ``k``'s distance ``d`` at ``V + k (extent + V + 1) + d``,
    so query ``q``'s vector starts at ``V + k (extent + V) + q``, aligned; gap columns, the head and the tail are zero."""
    return (length + 3) * (extent + 2 * _VECTOR)


@cute.jit
def _first(ssa, dtype):
    frag = cute.make_rmem_tensor(cute.size(ssa.shape), dtype)
    frag.store(ssa)
    return frag[0]


@cute.jit
def _vector(flat, offset):
    """``_VECTOR`` elements of ``flat`` at ``offset``, a multiple of ``_VECTOR``."""
    address = (flat.iterator + offset).toint()
    pointer = cute.make_ptr(BFloat16, address, cute.AddressSpace.gmem, assumed_align=16)
    return cute.make_tensor(pointer, cute.make_layout(_VECTOR))


def _backward_offsets(b, h, query0, key, seqlen_info, heads, extent):
    """The (batch, head) row's zero run, and where query ``query0``'s vector of key ``key`` starts."""
    row = _backward_row(seqlen_info.seqlen_q, extent)
    base = (_first(b, Int32) * heads + _first(h, Int32)) * row
    return base + row - 2 * _VECTOR, base + _VECTOR + key * (extent + _VECTOR) + query0


class _Hooks(NamedTuple):
    forward: object
    backward: object
    gradient_skewed: object
    gradient_compact: object


@functools.cache
def _hooks(heads: int, extent: int) -> _Hooks:
    """FA4 keys its compile cache on a hook's source and closure, so each (heads, extent) compiles once."""

    @cute.jit
    def forward(score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
        # A thread holds one query and consecutive keys: distances fall along the vector, reversed in registers.
        bias = aux_tensors[0]
        query, key0 = _first(q_idx, Int32), _first(kv_idx, Int32)
        out = cute.make_rmem_tensor(_FORWARD_WIDTH, Float32)
        out.fill(0.0)
        if key0 <= query:  # noqa: SIM102 — CuTe DSL branches on each runtime condition separately
            if query - key0 - (_FORWARD_WIDTH - 1) < extent:
                row = _forward_row(seqlen_info.seqlen_q, extent)
                base = (_first(b, Int32) * heads + _first(h, Int32)) * row
                zero = base + row - 2 * _VECTOR
                start = base + query * (extent + _VECTOR) - key0
                loaded = cute.make_rmem_tensor(_FORWARD_WIDTH, BFloat16)
                for g in cutlass.range_constexpr(_FORWARD_WIDTH // _VECTOR):
                    key = key0 + g * _VECTOR
                    offset = cutlass.select_(key <= query, start - g * _VECTOR, zero)
                    offset = cutlass.select_(query - key - (_VECTOR - 1) < extent, offset, zero)
                    cute.arch.prefetch((bias.iterator + offset + _PREFETCH).llvm_ptr, cache_level="L2")
                    part = cute.make_tensor(loaded.iterator + g * _VECTOR, cute.make_layout(_VECTOR))
                    part.store(_vector(bias, offset).load())
                for g in cutlass.range_constexpr(_FORWARD_WIDTH // _VECTOR):
                    for j in cutlass.range_constexpr(_VECTOR):
                        out[g * _VECTOR + j] = loaded[g * _VECTOR + _VECTOR - 1 - j].to(Float32)
        return score + out.load()

    @cute.jit
    def backward(score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
        # A thread holds one key and consecutive queries: distances rise along the vector.
        bias = aux_tensors[0]
        query0, key = _first(q_idx, Int32), _first(kv_idx, Int32)
        out = cute.make_rmem_tensor(_BACKWARD_WIDTH, Float32)
        out.fill(0.0)
        if query0 + (_BACKWARD_WIDTH - 1) >= key:  # noqa: SIM102 — CuTe DSL branches on each runtime condition separately
            if query0 - key < extent:
                zero, start = _backward_offsets(b, h, query0, key, seqlen_info, heads, extent)
                loaded = cute.make_rmem_tensor(_BACKWARD_WIDTH, BFloat16)
                for g in cutlass.range_constexpr(_BACKWARD_WIDTH // _VECTOR):
                    query = query0 + g * _VECTOR
                    offset = cutlass.select_(query + (_VECTOR - 1) >= key, start + g * _VECTOR, zero)
                    offset = cutlass.select_(query - key < extent, offset, zero)
                    cute.arch.prefetch((bias.iterator + offset + _PREFETCH).llvm_ptr, cache_level="L2")
                    part = cute.make_tensor(loaded.iterator + g * _VECTOR, cute.make_layout(_VECTOR))
                    part.store(_vector(bias, offset).load())
                out.store(loaded.load().to(Float32))
        return score + out.load()

    @cute.jit
    def gradient_skewed(grad, score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
        # Vectors out of band go to the zero run's slot, which no one reads back from a gradient buffer.
        gradient = aux_tensors[1]
        query0, key = _first(q_idx, Int32), _first(kv_idx, Int32)
        if query0 + (_BACKWARD_WIDTH - 1) >= key:  # noqa: SIM102 — CuTe DSL branches on each runtime condition separately
            if query0 - key < extent:
                junk, start = _backward_offsets(b, h, query0, key, seqlen_info, heads, extent)
                narrow = cute.make_rmem_tensor(_BACKWARD_WIDTH, BFloat16)
                narrow.store(grad.to(BFloat16))
                for g in cutlass.range_constexpr(_BACKWARD_WIDTH // _VECTOR):
                    query = query0 + g * _VECTOR
                    offset = cutlass.select_(query + (_VECTOR - 1) >= key, start + g * _VECTOR, junk)
                    offset = cutlass.select_(query - key < extent, offset, junk)
                    part = cute.make_tensor(narrow.iterator + g * _VECTOR, cute.make_layout(_VECTOR))
                    _vector(gradient, offset).store(part.load())
        return grad

    @cute.jit
    def gradient_compact(grad, score, b, h, q_idx, kv_idx, seqlen_info, aux_tensors):
        # Element by element into [batch, length, heads, extent]: a warp's threads hold consecutive keys, so each
        # store is one contiguous run of the distance axis.
        gradient = aux_tensors[1]
        queries = cute.make_rmem_tensor(_BACKWARD_WIDTH, Int32)
        queries.store(q_idx)
        values = cute.make_rmem_tensor(_BACKWARD_WIDTH, Float32)
        values.store(grad)
        key = _first(kv_idx, Int32)
        row0 = _first(b, Int32) * seqlen_info.seqlen_q
        head = _first(h, Int32)
        for j in cutlass.range_constexpr(_BACKWARD_WIDTH):
            distance = queries[j] - key
            if distance >= 0:  # noqa: SIM102 — one runtime branch per condition, as the hooks above
                if distance < extent:
                    gradient[((row0 + queries[j]) * heads + head) * extent + distance] = values[j].to(BFloat16)
        return grad

    for hook, width in ((forward, _FORWARD_WIDTH), (backward, _BACKWARD_WIDTH)):
        hook.__vec_size__ = width
    for hook in (gradient_skewed, gradient_compact):
        hook.__vec_size__ = _BACKWARD_WIDTH
    return _Hooks(forward, backward, gradient_skewed, gradient_compact)


def patch_fa4_backward_hook_width() -> None:
    """FA4's backward calls a score hook one score at a time whenever aux tensors are present; a hook that declares
    ``__vec_size__`` gets that many, as the forward already gives it. Idempotent."""
    if getattr(FlashAttentionBackwardSm100.__init__, "_halo_hook_width", False):
        return
    upstream = FlashAttentionBackwardSm100.__init__

    @functools.wraps(upstream)
    def __init__(self, *args, **kwargs):
        upstream(self, *args, **kwargs)
        width = getattr(self.score_mod, "__vec_size__", None)
        if width:
            self.vec_size = width

    __init__._halo_hook_width = True
    FlashAttentionBackwardSm100.__init__ = __init__


patch_fa4_backward_hook_width()


@triton.jit
def _skew_forward(STATES, PROJ, SKEW, T, s_b, s_t, s_h, ROW, H: tl.constexpr, E: tl.constexpr, V: tl.constexpr,
                  R: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr):  # fmt: skip
    """Rows ``q < T`` of the skew, ``states[q] @ proj``, zero from ``T`` on and in the gap columns."""
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    q = tl.program_id(0) * BT + tl.arange(0, BT)
    r = tl.arange(0, R)
    row = STATES + b.to(tl.int64) * s_b + q[:, None].to(tl.int64) * s_t + h * s_h + r[None, :]
    states = tl.load(row, mask=q[:, None] < T, other=0.0)
    for c0 in range(0, E + V - 1, BC):
        c = c0 + tl.arange(0, BC)
        d = c - (V - 1)
        proj = tl.load(PROJ + r[:, None] * E + d[None, :], mask=(d[None, :] >= 0) & (d[None, :] < E), other=0.0)
        value = tl.dot(states, proj).to(SKEW.dtype.element_ty)
        target = SKEW + bh.to(tl.int64) * ROW + q[:, None].to(tl.int64) * (E + V - 1) + c[None, :]
        tl.store(target, value, mask=c[None, :] < E + V - 1)


@triton.jit
def _skew_backward(BIAS, SKEW, T, s_b, s_t, s_h, ROW, H: tl.constexpr, E: tl.constexpr, V: tl.constexpr,
                   BT: tl.constexpr, BC: tl.constexpr):  # fmt: skip
    """Row ``k`` holds ``bias[k + d, d]``, zero where ``k + d >= T`` and in the gap columns."""
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    k = tl.program_id(0) * BT + tl.arange(0, BT)
    for c0 in range(0, E + V + 1, BC):
        c = c0 + tl.arange(0, BC)
        q = k[:, None] + c[None, :]
        inside = c[None, :] < E + V + 1
        source = BIAS + b.to(tl.int64) * s_b + q.to(tl.int64) * s_t + h * s_h + c[None, :]
        value = tl.load(source, mask=inside & (c[None, :] < E) & (q < T), other=0.0)
        target = SKEW + bh.to(tl.int64) * ROW + V + k[:, None].to(tl.int64) * (E + V + 1) + c[None, :]
        tl.store(target, value, mask=inside)


@triton.jit
def _unskew_backward(SKEW, GRAD, T, ROW, H: tl.constexpr, E: tl.constexpr, V: tl.constexpr, BT: tl.constexpr,
                     BC: tl.constexpr):  # fmt: skip
    """The compact ``[B, T, H, E]`` gradient off the backward skew, zero where the key would precede the row."""
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    q = tl.program_id(0) * BT + tl.arange(0, BT)
    for d0 in range(0, E, BC):
        d = d0 + tl.arange(0, BC)
        k = q[:, None] - d[None, :]
        source = SKEW + bh.to(tl.int64) * ROW + V + k.to(tl.int64) * (E + V + 1) + d[None, :]
        value = tl.load(source, mask=(q[:, None] < T) & (k >= 0), other=0.0)
        tl.store(GRAD + ((b.to(tl.int64) * T + q[:, None]) * H + h) * E + d[None, :], value, mask=q[:, None] < T)


@triton.jit
def _scale_by_sink(ATTN, LSE, SINK, OUT, T, H: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    inside = t < T
    lse = tl.load(LSE + bh.to(tl.int64) * T + t, mask=inside, other=0.0)
    share = tl.sigmoid(lse - tl.load(SINK + bh.to(tl.int64) * T + t, mask=inside, other=0.0).to(tl.float32))
    offset = ((b.to(tl.int64) * T + t[:, None]) * H + h) * D + tl.arange(0, D)[None, :]
    attn = tl.load(ATTN + offset, mask=inside[:, None], other=0.0).to(tl.float32)
    tl.store(OUT + offset, (attn * share[:, None]).to(OUT.dtype.element_ty), mask=inside[:, None])


@triton.jit
def _scale_by_sink_backward(GRAD, ATTN, LSE, SINK, DATTN, DLSE, T, H: tl.constexpr, D: tl.constexpr,
                            BT: tl.constexpr):  # fmt: skip
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    inside = t < T
    lse = tl.load(LSE + bh.to(tl.int64) * T + t, mask=inside, other=0.0)
    share = tl.sigmoid(lse - tl.load(SINK + bh.to(tl.int64) * T + t, mask=inside, other=0.0).to(tl.float32))
    offset = ((b.to(tl.int64) * T + t[:, None]) * H + h) * D + tl.arange(0, D)[None, :]
    grad = tl.load(GRAD + offset, mask=inside[:, None], other=0.0).to(tl.float32)
    attn = tl.load(ATTN + offset, mask=inside[:, None], other=0.0).to(tl.float32)
    tl.store(DATTN + offset, (grad * share[:, None]).to(DATTN.dtype.element_ty), mask=inside[:, None])
    tl.store(DLSE + bh.to(tl.int64) * T + t, tl.sum(grad * attn, 1) * share * (1.0 - share), mask=inside)


# Tokens by columns per program: the fastest of 36 for each kernel at Inkling-2-Mini's 24 heads and extent of 1024,
# from 1k to 16k tokens on a B200.
_SKEW = {"BT": 32, "BC": 128, "num_warps": 4}
_UNSKEW = {"BT": 32, "BC": 64, "num_warps": 4}
_SINK = {"BT": 64, "num_warps": 4}


def _flat(rows: int, row: int, device: torch.device) -> torch.Tensor:
    flat = torch.empty(rows * row + _TAIL, dtype=torch.bfloat16, device=device)
    flat.__assumed_align__ = 16
    return flat


def _skewed_forward(states: torch.Tensor, proj: torch.Tensor, length: int) -> torch.Tensor:
    batch, rows, heads, rank = states.shape
    extent = proj.shape[-1]
    row = _forward_row(length, extent)
    flat = _flat(batch * heads, row, states.device)
    grid = (triton.cdiv(length, _SKEW["BT"]), batch * heads)
    _skew_forward[grid](states, proj, flat, rows, *states.stride()[:3], row, heads, extent, _VECTOR, rank, **_SKEW)
    flat[: batch * heads * row].view(batch * heads, row)[:, length * (extent + _VECTOR - 1) :].zero_()
    flat[batch * heads * row :].zero_()
    return flat


def _skewed_backward(bias: torch.Tensor, length: int) -> torch.Tensor:
    batch, rows, heads, extent = bias.shape
    row = _backward_row(length, extent)
    flat = _flat(batch * heads, row, bias.device)
    grid = (triton.cdiv(length, _SKEW["BT"]), batch * heads)
    _skew_backward[grid](bias, flat, rows, *bias.stride()[:3], row, heads, extent, _VECTOR, **_SKEW)
    per_head = flat[: batch * heads * row].view(batch * heads, row)
    per_head[:, :_VECTOR].zero_()
    per_head[:, _VECTOR + length * (extent + _VECTOR + 1) :].zero_()
    flat[batch * heads * row :].zero_()
    return flat


class _RelativeAttentionFA4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, states, proj, sinks, window, scale):
        """``query``/``key``/``value`` ``[B, L, heads, D]`` at a padded length ``L``; the relative logits of the
        ``T <= L`` real positions are ``states`` ``[B, T, heads, d_rel]`` times ``proj`` ``[d_rel, extent]``, built at
        full size only inside the backward; ``sinks`` ``[B, heads, L]``."""
        batch, length, heads, head_dim = query.shape
        hooks = _hooks(heads, proj.shape[-1])
        reach = (None, None) if window is None else (window - 1, 0)
        attn, lse, *_ = _flash_attn_fwd(
            query, key, value, softmax_scale=scale, causal=True, window_size_left=reach[0], window_size_right=reach[1],
            score_mod=hooks.forward, aux_tensors=[_skewed_forward(states, proj, length)], return_lse=True,
        )  # fmt: skip
        out = torch.empty_like(attn)
        _scale_by_sink[(triton.cdiv(length, _SINK["BT"]), batch * heads)](
            attn, lse, sinks, out, length, heads, head_dim, **_SINK
        )
        ctx.save_for_backward(query, key, value, states, proj, sinks, attn, lse)
        ctx.reach, ctx.scale = reach, scale
        return out

    @staticmethod
    def backward(ctx, grad):
        # The logits are rebuilt, not saved: the backward skew reads them along diagonals, which the factors make slow.
        query, key, value, states, proj, sinks, attn, lse = ctx.saved_tensors
        batch, length, heads, head_dim = query.shape
        rows, extent = states.shape[1], proj.shape[-1]
        hooks = _hooks(heads, extent)
        grad = grad.contiguous()
        grad_attn, grad_lse = torch.empty_like(attn), torch.empty_like(lse)
        _scale_by_sink_backward[(triton.cdiv(length, _SINK["BT"]), batch * heads)](
            grad, attn, lse, sinks, grad_attn, grad_lse, length, heads, head_dim, **_SINK
        )
        # Measured: a sliding layer stores its bias gradient in place faster, a full layer into the skew.
        sliding = ctx.reach[0] is not None
        if sliding:
            grad_bias = torch.empty(batch, length, heads, extent, device=proj.device, dtype=proj.dtype)
            grad_bias[:, :extent].zero_()  # distances past the query's own position, which no tile reaches
            grad_bias[..., ctx.reach[0] + 1 :].zero_()  # distances past the window
            grad_store, gradient_hook = grad_bias.view(-1), hooks.gradient_compact
        else:
            grad_store = _flat(batch * heads, _backward_row(length, extent), proj.device)
            gradient_hook = hooks.gradient_skewed
        grad_query, grad_key, grad_value = _flash_attn_bwd(
            query, key, value, attn, grad_attn, lse, ctx.scale, True, 0.0,
            window_size_left=ctx.reach[0], window_size_right=ctx.reach[1], score_mod=hooks.backward,
            score_mod_bwd=gradient_hook, aux_tensors=[_skewed_backward(states @ proj, length), grad_store], dlse=grad_lse,
        )  # fmt: skip
        if sliding:
            grad_bias = grad_bias[:, :rows]
        else:
            grad_bias = torch.empty(batch, rows, heads, extent, device=proj.device, dtype=proj.dtype)
            _unskew_backward[(triton.cdiv(rows, _UNSKEW["BT"]), batch * heads)](
                grad_store, grad_bias, rows, _backward_row(length, extent), heads, extent, _VECTOR, **_UNSKEW
            )
        grad_states = grad_bias @ proj.t()
        grad_proj = torch.einsum("bthr,bthe->re", states, grad_bias) if ctx.needs_input_grad[4] else None
        return grad_query, grad_key, grad_value, grad_states, grad_proj, -grad_lse.to(sinks.dtype), None, None


def relative_attention_fa4(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    states: torch.Tensor,
    proj: torch.Tensor,
    sinks: torch.Tensor,
    window: int | None,
    scale: float,
) -> torch.Tensor:
    """``query`` ``[B, heads, T, D]``, ``key``/``value`` ``[B, kv_heads, T, D]``, the relative logits ``states`` ``[B,
    T, heads, d_rel]`` @ ``proj`` ``[d_rel, extent]``, ``sinks`` ``[B, heads, T, 1]``; returns ``[B, T, heads, D]``.
    Each row is one document, any padding at its end: padding keys come after every real query, so causality alone
    keeps them out of reach."""
    length = query.shape[2]
    pad = -length % _LENGTH_MULTIPLE
    query, key, value = (t.transpose(1, 2) for t in (query, key, value))
    sinks = sinks.squeeze(-1)
    if pad:
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, 0, 0, pad)) for t in (query, key, value))
        sinks = torch.nn.functional.pad(sinks, (0, pad))
    query, key, value, sinks = (t.contiguous() for t in (query, key, value, sinks))
    states = states if states.stride(-1) == 1 else states.contiguous()
    out = _RelativeAttentionFA4.apply(query, key, value, states, proj.contiguous(), sinks, window, scale)
    return out[:, :length]
