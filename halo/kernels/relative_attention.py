"""Inkling 2's attention as Triton kernels: causal softmax attention back to each query's first key (its document's
start or its window's edge), plus a relative bias of compact ``[batch, heads, q_len, extent]`` size and a zero-valued
sink logit per query. One forward and two backward kernels (dq with the bias gradient, dk/dv summing each group's
query heads), so no atomics; the bias is read from a skewed copy whose tiles are rectangles, and queries, keys and
values in the ``[batch, length, heads, dim]`` layout the projections emit, so neither is masked per entry or copied."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

# Tiles (query rows, keys) and launch options per kernel.
_FWD = {"BLOCK_M": 128, "BLOCK_N": 128, "num_warps": 8, "num_stages": 2}
_DQ = {"BLOCK_M": 128, "BLOCK_N": 64, "num_warps": 8, "num_stages": 2}
_DKV = {"BLOCK_M": 64, "BLOCK_N": 128, "num_warps": 8, "num_stages": 2}
# Columns past distance zero in each skewed row: a tile's keys reach at most this far past its first query.
_DIAG_PAD = max(_FWD["BLOCK_M"], _DQ["BLOCK_M"], _DKV["BLOCK_N"])
# That bound holds only while each kernel's inner tile divides its outer one, so no tile overhangs the diagonal's.
assert all(c["BLOCK_M"] % c["BLOCK_N"] == 0 for c in (_FWD, _DQ)) and _DKV["BLOCK_N"] % _DKV["BLOCK_M"] == 0


# Scores run in base 2: exp2 is the hardware's exponential, and the scale folds into one multiply.
_LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _score_tile(
    q, k, pb_rows, first, VALID_ROW, offs_m, offs_n, m_in, q0, k0, first_last, T, qk_scale,
    EXTENT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HAS_PADDING: tl.constexpr,
):  # fmt: skip
    """Base-2 scores of query rows ``offs_m`` against keys ``offs_n`` (one tile, keys in reverse), -inf where a key is
    out of reach. A tile inside every row's reach skips the mask, and one past the bias's extent skips the bias."""
    s = tl.dot(q, tl.trans(k)) * qk_scale
    dist = offs_m[:, None] - offs_n[None, :]
    if k0 + BLOCK_N - 1 > q0 - EXTENT:
        if k0 + EXTENT > q0 + BLOCK_M - 1:
            bias = tl.load(pb_rows + offs_n[None, :], mask=m_in[:, None], other=0.0)
        else:
            bias = tl.load(pb_rows + offs_n[None, :], mask=(dist < EXTENT) & m_in[:, None], other=0.0)
        s += bias.to(tl.float32) * _LOG2E
    if (k0 + BLOCK_N > q0 + 1) | (k0 < first_last) | (k0 + BLOCK_N > T) | (q0 + BLOCK_M > T) | HAS_PADDING:
        keep = (dist >= 0) & (offs_n[None, :] >= first[:, None]) & (offs_n[None, :] < T)
        if HAS_PADDING:
            keep &= tl.load(VALID_ROW + offs_n, mask=offs_n < T, other=0)[None, :] > 0
        s = tl.where(keep, s, float("-inf"))
    return s


# The row length, and the strides that carry it without a factor of the head or bias width, change every step;
# specialized, each class of them would compile its own binary mid-run.
@triton.jit(do_not_specialize=["T", "s_sb", "s_sh", "s_st"])
def _attn_fwd(
    Q, K_DESC, V_DESC, PB, SINK, FIRST, VALID, OUT, LSE,
    s_qb, s_qh, s_qt, s_kb, s_kh, s_kt, s_pb, s_ph, s_sb, s_sh, s_st, s_ob, s_ot, s_oh,
    T, n_heads, scale,
    GROUP: tl.constexpr, D: tl.constexpr, EXTENT: tl.constexpr, DIAG: tl.constexpr, HAS_PADDING: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    pid_m, pid_bh = tl.program_id(0), tl.program_id(1)
    b, h = pid_bh // n_heads, pid_bh % n_heads
    q0 = pid_m * BLOCK_M
    offs_m = q0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    m_in = offs_m < T
    q = tl.load(Q + b * s_qb + h * s_qh + offs_m[:, None] * s_qt + offs_d[None, :], mask=m_in[:, None], other=0.0)
    first = tl.load(FIRST + b * T + offs_m, mask=m_in, other=0)
    first_last = tl.load(FIRST + b * T + tl.minimum(q0 + BLOCK_M, T) - 1)
    kv_lo = (tl.load(FIRST + b * T + q0) // BLOCK_N) * BLOCK_N
    kv_hi = tl.minimum(q0 + BLOCK_M, T)
    kv_col = (h // GROUP) * D
    pb_rows = PB + b.to(tl.int64) * s_pb + h.to(tl.int64) * s_ph + offs_m[:, None].to(tl.int64) * DIAG + EXTENT
    qk_scale = scale * _LOG2E

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    for k0 in range(kv_lo, kv_hi, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        k = K_DESC.load([b, k0, kv_col]).reshape(BLOCK_N, D)
        s = _score_tile(
            q, k, pb_rows, first, VALID + b * T, offs_m, offs_n, m_in, q0, k0, first_last, T, qk_scale,
            EXTENT, BLOCK_M, BLOCK_N, HAS_PADDING,
        )  # fmt: skip
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = V_DESC.load([b, k0, kv_col]).reshape(BLOCK_N, D)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        m_i = m_new

    # The sink is one more logit of value zero: lse = log(l e^m + e^sink), and out = acc e^(m - lse).
    sink = tl.load(SINK + b * s_sb + h * s_sh + offs_m * s_st, mask=m_in, other=0.0).to(tl.float32) * _LOG2E
    top = tl.maximum(m_i, sink)
    denom = l_i * tl.exp2(m_i - top) + tl.exp2(sink - top)
    out = acc * (tl.exp2(m_i - top) / denom)[:, None]
    tl.store(
        OUT + b * s_ob + offs_m[:, None] * s_ot + h * s_oh + offs_d[None, :],
        out.to(OUT.dtype.element_ty),
        mask=m_in[:, None],
    )
    tl.store(LSE + pid_bh * T + offs_m, (top + tl.log2(denom)) / _LOG2E, mask=m_in)


@triton.jit(do_not_specialize=["T"])
def _attn_bwd_dq(
    Q, K_DESC, V_DESC, PB, FIRST, VALID, DO, LSE, DELTA, DQ, DPB,
    s_qb, s_qh, s_qt, s_kb, s_kh, s_kt, s_pb, s_ph, s_ob, s_ot, s_oh,
    T, n_heads, scale,
    GROUP: tl.constexpr, D: tl.constexpr, EXTENT: tl.constexpr, DIAG: tl.constexpr, HAS_PADDING: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    pid_m, pid_bh = tl.program_id(0), tl.program_id(1)
    b, h = pid_bh // n_heads, pid_bh % n_heads
    q0 = pid_m * BLOCK_M
    offs_m = q0 + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, D)
    m_in = offs_m < T
    q_off = b * s_qb + h * s_qh + offs_m[:, None] * s_qt + offs_d[None, :]
    q = tl.load(Q + q_off, mask=m_in[:, None], other=0.0)
    do = tl.load(DO + b * s_ob + offs_m[:, None] * s_ot + h * s_oh + offs_d[None, :], mask=m_in[:, None], other=0.0)
    lse = tl.load(LSE + pid_bh * T + offs_m, mask=m_in, other=0.0) * _LOG2E
    delta = tl.load(DELTA + pid_bh * T + offs_m, mask=m_in, other=0.0)
    first = tl.load(FIRST + b * T + offs_m, mask=m_in, other=0)
    first_last = tl.load(FIRST + b * T + tl.minimum(q0 + BLOCK_M, T) - 1)
    kv_lo = (tl.load(FIRST + b * T + q0) // BLOCK_N) * BLOCK_N
    kv_hi = tl.minimum(q0 + BLOCK_M, T)
    kv_col = (h // GROUP) * D
    row_off = b.to(tl.int64) * s_pb + h.to(tl.int64) * s_ph + offs_m[:, None].to(tl.int64) * DIAG + EXTENT
    qk_scale = scale * _LOG2E

    dq = tl.zeros([BLOCK_M, D], tl.float32)
    for k0 in range(kv_lo, kv_hi, BLOCK_N):
        offs_n = k0 + tl.arange(0, BLOCK_N)
        k = K_DESC.load([b, k0, kv_col]).reshape(BLOCK_N, D)
        v = V_DESC.load([b, k0, kv_col]).reshape(BLOCK_N, D)
        s = _score_tile(
            q, k, PB + row_off, first, VALID + b * T, offs_m, offs_n, m_in, q0, k0, first_last, T, qk_scale,
            EXTENT, BLOCK_M, BLOCK_N, HAS_PADDING,
        )  # fmt: skip
        p = tl.exp2(s - lse[:, None])
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        # Each (query, distance) is one score's: the bias gradient is that score's gradient, stored once.
        if k0 + BLOCK_N - 1 > q0 - EXTENT:
            if k0 + EXTENT > q0 + BLOCK_M - 1:
                tl.store(DPB + row_off + offs_n[None, :], ds.to(DPB.dtype.element_ty), mask=m_in[:, None])
            else:
                near = (offs_m[:, None] - offs_n[None, :] < EXTENT) & m_in[:, None]
                tl.store(DPB + row_off + offs_n[None, :], ds.to(DPB.dtype.element_ty), mask=near)
        dq = tl.dot(ds.to(k.dtype), k, dq)
    tl.store(DQ + q_off, (dq * scale).to(DQ.dtype.element_ty), mask=m_in[:, None])


@triton.jit(do_not_specialize=["T", "n_kv_tiles"])
def _attn_bwd_dkdv(
    Q_DESC, K, V, PB, FIRST, VALID, DO_DESC, LSE, DELTA, Q_END, DK, DV,
    s_qb, s_qh, s_qt, s_kb, s_kh, s_kt, s_pb, s_ph, s_ob, s_ot, s_oh,
    T, n_heads, n_kv_heads, n_kv_tiles, scale,
    GROUP: tl.constexpr, D: tl.constexpr, EXTENT: tl.constexpr, DIAG: tl.constexpr, HAS_PADDING: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):  # fmt: skip
    pid_n, pid_bg = tl.program_id(0), tl.program_id(1)
    b, g = pid_bg // n_kv_heads, pid_bg % n_kv_heads
    k0 = pid_n * BLOCK_N
    offs_n = k0 + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, D)
    n_in = offs_n < T
    kv_off = b * s_kb + g * s_kh + offs_n[:, None] * s_kt + offs_d[None, :]
    k = tl.load(K + kv_off, mask=n_in[:, None], other=0.0)
    v = tl.load(V + kv_off, mask=n_in[:, None], other=0.0)
    if HAS_PADDING:
        valid = tl.load(VALID + b * T + offs_n, mask=n_in, other=0) > 0
    q_lo = (k0 // BLOCK_M) * BLOCK_M
    q_hi = tl.load(Q_END + b * n_kv_tiles + pid_n)
    qk_scale = scale * _LOG2E

    dk = tl.zeros([BLOCK_N, D], tl.float32)
    dv = tl.zeros([BLOCK_N, D], tl.float32)
    for hh in range(GROUP):
        h = g * GROUP + hh
        pb_head = PB + b.to(tl.int64) * s_pb + h.to(tl.int64) * s_ph + EXTENT
        for m0 in range(q_lo, q_hi, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            m_in = offs_m < T
            q = Q_DESC.load([b, m0, h * D]).reshape(BLOCK_M, D)
            do = DO_DESC.load([b, m0, h * D]).reshape(BLOCK_M, D)
            lse = tl.load(LSE + (b * n_heads + h) * T + offs_m, mask=m_in, other=0.0) * _LOG2E
            delta = tl.load(DELTA + (b * n_heads + h) * T + offs_m, mask=m_in, other=0.0)
            s_t = tl.dot(k, tl.trans(q)) * qk_scale
            dist = offs_m[None, :] - offs_n[:, None]
            if m0 - (k0 + BLOCK_N - 1) < EXTENT:
                cols = pb_head + offs_m[None, :].to(tl.int64) * DIAG + offs_n[:, None]
                if k0 + EXTENT > m0 + BLOCK_M - 1:
                    bias = tl.load(cols, mask=m_in[None, :], other=0.0)
                else:
                    bias = tl.load(cols, mask=(dist < EXTENT) & m_in[None, :], other=0.0)
                s_t += bias.to(tl.float32) * _LOG2E
            p_t = tl.exp2(s_t - lse[None, :])
            first_last = tl.load(FIRST + b * T + tl.minimum(m0 + BLOCK_M, T) - 1)
            if (k0 + BLOCK_N > m0 + 1) | (k0 < first_last) | (k0 + BLOCK_N > T) | (m0 + BLOCK_M > T) | HAS_PADDING:
                first = tl.load(FIRST + b * T + offs_m, mask=m_in, other=T)
                keep = (dist >= 0) & (offs_n[:, None] >= first[None, :]) & m_in[None, :] & n_in[:, None]
                if HAS_PADDING:
                    keep &= valid[:, None]
                p_t = tl.where(keep, p_t, 0.0)
            dv = tl.dot(p_t.to(do.dtype), do, dv)
            dp_t = tl.dot(v, tl.trans(do))
            ds_t = p_t * (dp_t - delta[None, :])
            dk = tl.dot(ds_t.to(q.dtype), q, dk)
    tl.store(DK + kv_off, (dk * scale).to(DK.dtype.element_ty), mask=n_in[:, None])
    tl.store(DV + kv_off, dv.to(DV.dtype.element_ty), mask=n_in[:, None])


@triton.jit(do_not_specialize=["T"])
def _attn_bwd_delta(DO, OUT, DELTA, T, n_heads, D: tl.constexpr, BLOCK_T: tl.constexpr):
    """Each query's ``sum(dO * O)`` over the head dimension in fp32, from ``[B, T, H, D]`` rows into ``[B, H, T]``."""
    pid_t, pid_bh = tl.program_id(0), tl.program_id(1)
    b, h = pid_bh // n_heads, pid_bh % n_heads
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_in = offs_t < T
    off = ((b * T + offs_t[:, None]).to(tl.int64) * n_heads + h) * D + tl.arange(0, D)[None, :]
    do = tl.load(DO + off, mask=t_in[:, None], other=0.0).to(tl.float32)
    o = tl.load(OUT + off, mask=t_in[:, None], other=0.0).to(tl.float32)
    tl.store(DELTA + pid_bh.to(tl.int64) * T + offs_t, tl.sum(do * o, 1), mask=t_in)


@triton.jit(do_not_specialize=["T"])
def _move_bias(
    COMPACT, SKEWED, FIRST, s_cb, s_ch, s_ct, s_kb, s_kh, T, n_heads,
    EXTENT: tl.constexpr, DIAG: tl.constexpr, UNSKEW: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_E: tl.constexpr,
):  # fmt: skip
    """Copies the compact bias into the skewed layout, or with ``UNSKEW`` a skewed gradient back, zero where the key
    precedes the query's first key, entries no kernel writes."""
    pid_t, pid_bh = tl.program_id(0), tl.program_id(1)
    b, h = pid_bh // n_heads, pid_bh % n_heads
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    t_in = offs_t < T
    compact = COMPACT + b.to(tl.int64) * s_cb + h.to(tl.int64) * s_ch + offs_t[:, None].to(tl.int64) * s_ct
    skewed = (
        SKEWED + b.to(tl.int64) * s_kb + h.to(tl.int64) * s_kh + offs_t[:, None].to(tl.int64) * (DIAG + 1) + EXTENT
    )
    first = tl.load(FIRST + b * T + offs_t, mask=t_in, other=0)
    for e0 in range(0, EXTENT, BLOCK_E):
        offs_e = e0 + tl.arange(0, BLOCK_E)
        inside = t_in[:, None] & (offs_e < EXTENT)[None, :]
        if UNSKEW:
            reached = inside & (offs_t[:, None] - offs_e[None, :] >= first[:, None])
            tl.store(
                compact + offs_e[None, :], tl.load(skewed - offs_e[None, :], mask=reached, other=0.0), mask=inside
            )
        else:
            tl.store(skewed - offs_e[None, :], tl.load(compact + offs_e[None, :], mask=inside), mask=inside)


def _rows_by_length(t: torch.Tensor) -> torch.Tensor:
    """``[B, heads, T, D]`` ``t`` as ``[B, T, heads * D]``: a view of the transposed layout, a copy of any other."""
    return t.transpose(1, 2).contiguous().view(t.shape[0], t.shape[2], -1)


def _launch_move_bias(compact: torch.Tensor, skewed: torch.Tensor, first: torch.Tensor, unskew: bool) -> None:
    batch, n_heads, length, extent = compact.shape
    _move_bias[(triton.cdiv(length, 4), batch * n_heads)](
        compact, skewed, first, *compact.stride()[:3], *skewed.stride()[:2], length, n_heads,
        EXTENT=extent, DIAG=extent + _DIAG_PAD, UNSKEW=unskew, BLOCK_T=4, BLOCK_E=512, num_warps=4,
    )  # fmt: skip


class _RelativeAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, position_bias, sinks, first, valid, scale):
        batch, n_heads, length, head_dim = query.shape
        n_kv_heads, extent = key.shape[1], position_bias.shape[-1]
        # The [B, T, H, D] layout the projections emit, of which the layers hand over transposed views.
        query, key, value = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in (query, key, value))
        # Contiguous, so its gradient, laid out alike, shares its strides.
        sinks = sinks.squeeze(-1).contiguous()
        out = torch.empty(batch, length, n_heads, head_dim, device=query.device, dtype=query.dtype)
        lse = torch.empty(batch, n_heads, length, device=query.device, dtype=torch.float32)
        # None when no key is padding: a host-side switch, as a read of the mask would sync every call.
        has_padding = valid is not None
        valid = first if valid is None else valid  # never read when HAS_PADDING is off
        meta = {
            "GROUP": n_heads // n_kv_heads, "D": head_dim, "EXTENT": extent, "DIAG": extent + _DIAG_PAD,
            "HAS_PADDING": has_padding,
        }  # fmt: skip
        # Row i of a head spans [i (DIAG + 1), (i + 1) (DIAG + 1)) and holds distance e at column extent - e, so query
        # i's bias for key j sits at i DIAG + extent + j. Columns past distance zero stay unwritten: the kernels mask
        # those scores with tl.where, which drops whatever they read.
        row = extent + _DIAG_PAD + 1
        skewed = torch.empty(
            batch, n_heads, triton.cdiv(length * row, 16) * 16, device=query.device, dtype=position_bias.dtype
        )
        _launch_move_bias(position_bias, skewed, first, unskew=False)
        kv_block = [1, _FWD["BLOCK_N"], head_dim]
        k_desc = TensorDescriptor.from_tensor(_rows_by_length(key), kv_block)
        v_desc = TensorDescriptor.from_tensor(_rows_by_length(value), kv_block)
        _attn_fwd[(triton.cdiv(length, _FWD["BLOCK_M"]), batch * n_heads)](
            query, k_desc, v_desc, skewed, sinks, first, valid, out, lse,
            *query.stride()[:3], *key.stride()[:3], *skewed.stride()[:2], *sinks.stride(),
            out.stride(0), out.stride(1), out.stride(2),
            length, n_heads, scale, **meta, **_FWD,
        )  # fmt: skip
        ctx.save_for_backward(query, key, value, skewed, sinks, first, valid, out, lse)
        ctx.scale, ctx.meta, ctx.bias_layout = scale, meta, (position_bias.shape, position_bias.stride())
        return out

    @staticmethod
    def backward(ctx, grad_out):
        query, key, value, skewed, sinks, first, valid, out, lse = ctx.saved_tensors
        batch, n_heads, length, _ = query.shape
        n_kv_heads = key.shape[1]
        grad_out = grad_out.contiguous()
        delta = torch.empty(batch, n_heads, length, device=out.device, dtype=torch.float32)
        _attn_bwd_delta[(triton.cdiv(length, 64), batch * n_heads)](
            grad_out, out, delta, length, n_heads, D=out.shape[-1], BLOCK_T=64
        )
        grad_sinks = (-torch.exp(sinks.float() - lse) * delta).to(sinks.dtype).unsqueeze(-1)
        grad_q, grad_k, grad_v = torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)
        grad_skewed = torch.empty_like(skewed)
        strides = (
            *query.stride()[:3], *key.stride()[:3], *skewed.stride()[:2],
            grad_out.stride(0), grad_out.stride(1), grad_out.stride(2),
        )  # fmt: skip
        head_dim = query.shape[-1]
        dq_block = [1, _DQ["BLOCK_N"], head_dim]
        k_desc = TensorDescriptor.from_tensor(_rows_by_length(key), dq_block)
        v_desc = TensorDescriptor.from_tensor(_rows_by_length(value), dq_block)
        _attn_bwd_dq[(triton.cdiv(length, _DQ["BLOCK_M"]), batch * n_heads)](
            query, k_desc, v_desc, skewed, first, valid, grad_out, lse, delta, grad_q, grad_skewed,
            *strides, length, n_heads, ctx.scale, **ctx.meta, **_DQ,
        )  # fmt: skip
        # The queries that reach each key tile end at the first query whose first key lies past the tile.
        n_kv_tiles = triton.cdiv(length, _DKV["BLOCK_N"])
        tile_last = (torch.arange(n_kv_tiles, device=first.device, dtype=torch.int32) + 1) * _DKV["BLOCK_N"] - 1
        q_end = torch.searchsorted(first, tile_last.expand(batch, -1).contiguous(), right=True).to(torch.int32)
        dkv_block = [1, _DKV["BLOCK_M"], head_dim]
        q_desc = TensorDescriptor.from_tensor(_rows_by_length(query), dkv_block)
        do_desc = TensorDescriptor.from_tensor(grad_out.view(batch, length, -1), dkv_block)
        _attn_bwd_dkdv[(n_kv_tiles, batch * n_kv_heads)](
            q_desc, key, value, skewed, first, valid, do_desc, lse, delta, q_end, grad_k, grad_v,
            *strides, length, n_heads, n_kv_heads, n_kv_tiles, ctx.scale, **ctx.meta, **_DKV,
        )  # fmt: skip
        grad_bias = torch.empty_strided(*ctx.bias_layout, device=skewed.device, dtype=skewed.dtype)
        _launch_move_bias(grad_bias, grad_skewed, first, unskew=True)
        return grad_q, grad_k, grad_v, grad_bias, grad_sinks, None, None, None


def relative_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    position_bias: torch.Tensor,
    sinks: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    """``query`` ``[B, H, T, D]``, ``key``/``value`` ``[B, KV, T, D]``, ``position_bias`` ``[B, H, T, extent]`` with
    unit stride on its last axis, ``sinks`` ``[B, H, T, 1]``, ``first`` (each query's first key, nondecreasing along
    a row) and ``valid`` (keys that are not padding, None when none is) int32 ``[B, T]``. Returns ``[B, T, H, D]``."""
    if position_bias.stride(-1) != 1:
        raise ValueError(f"relative_attention reads the bias rows contiguously; got strides {position_bias.stride()}")
    valid = None if valid is None else valid.contiguous()
    return _RelativeAttention.apply(query, key, value, position_bias, sinks, first.contiguous(), valid, float(scale))
