"""Inkling 2's attention residuals: per position, ``Q`` learned queries attend over that position's ``n`` block states
and its partial block, each weightless-RMS-normed, as one Triton kernel per direction. The ``[..., n + 1, hidden]``
stack and its normed copy are never materialized; each program reads its position's rows twice per direction."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# Columns per inner step and warps per position's program. A position's reductions are small, so one warp beats four,
# 1.6 times forward and 2.7 times backward over Inkling-2-Mini's stacks on a B200.
_FWD = {"BLOCK_H": 512, "num_warps": 1}
_BWD = {"BLOCK_H": 512, "num_warps": 1}


def block_attention_residual_eager(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., Q, hidden]`` in fp32: softmax over the blocks of the normed states' scores against ``queries``."""
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    hidden_size = stacked.shape[-1]
    weights = (stacked @ queries.float().T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


@triton.jit
def _load_row(block_ptr, partial_ptr, t, j, n_blocks, stride_bt, stride_bj, stride_pt, offs, mask):
    """Row ``j`` of position ``t``'s stack in fp32: a block state, or the partial block at ``j == n_blocks``."""
    if j < n_blocks:
        x = tl.load(block_ptr + t * stride_bt + j * stride_bj + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        x = tl.load(partial_ptr + t * stride_pt + offs, mask=mask, other=0.0).to(tl.float32)
    return x


# The token count changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_tokens"])
def _fwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    weight_ptr,
    rstd_ptr,
    n_tokens,
    n_blocks,
    hidden,
    stride_bt,
    stride_bj,
    stride_pt,
    eps,
    scale,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NB: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    qs, rows, cols = tl.arange(0, QP), tl.arange(0, NB), tl.arange(0, BLOCK_H)
    q_in = qs < Q
    scores = tl.zeros((NB, QP), dtype=tl.float32)
    rstd = tl.zeros((NB,), dtype=tl.float32)
    for j in range(n_blocks + 1):
        sq = tl.zeros((BLOCK_H,), dtype=tl.float32)
        dot = tl.zeros((QP, BLOCK_H), dtype=tl.float32)
        for h0 in range(0, hidden, BLOCK_H):
            h_in = h0 + cols < hidden
            x = _load_row(block_ptr, partial_ptr, t, j, n_blocks, stride_bt, stride_bj, stride_pt, h0 + cols, h_in)
            q_mask = q_in[:, None] & h_in[None, :]
            q = tl.load(query_ptr + qs[:, None] * hidden + h0 + cols[None, :], mask=q_mask, other=0.0)
            sq += x * x
            dot += q.to(tl.float32) * x[None, :]
        r = tl.rsqrt(tl.sum(sq) / hidden + eps)
        rstd = tl.where(rows == j, r, rstd)
        scores = tl.where(rows[:, None] == j, (tl.sum(dot, axis=1) * r * scale)[None, :], scores)
    valid = rows[:, None] <= n_blocks
    scores = tl.where(valid, scores, float("-inf"))
    weights = tl.exp(scores - tl.max(scores, axis=0)[None, :])
    weights = tl.where(valid, weights, 0.0)
    weights = weights / tl.sum(weights, axis=0)[None, :]
    tl.store(weight_ptr + t * NB * QP + rows[:, None] * QP + qs[None, :], weights)
    tl.store(rstd_ptr + t * NB + rows, rstd)
    mix = weights * rstd[:, None]  # [NB, QP]: what each row's raw values contribute to each query's output
    for h0 in range(0, hidden, BLOCK_H):
        h_in = h0 + cols < hidden
        acc = tl.zeros((QP, BLOCK_H), dtype=tl.float32)
        for j in range(n_blocks + 1):
            x = _load_row(block_ptr, partial_ptr, t, j, n_blocks, stride_bt, stride_bj, stride_pt, h0 + cols, h_in)
            acc += tl.sum(tl.where(rows[:, None] == j, mix, 0.0), axis=0)[:, None] * x[None, :]
        tl.store(out_ptr + t * Q * hidden + qs[:, None] * hidden + h0 + cols[None, :], acc, mask=q_in[:, None] & h_in)


@triton.jit(do_not_specialize=["n_tokens"])
def _bwd_kernel(
    block_ptr,
    partial_ptr,
    query_ptr,
    dout_ptr,
    weight_ptr,
    rstd_ptr,
    dblock_ptr,
    dpartial_ptr,
    dscore_ptr,
    n_tokens,
    n_blocks,
    hidden,
    stride_bt,
    stride_bj,
    stride_pt,
    scale,
    Q: tl.constexpr,
    QP: tl.constexpr,
    NB: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    qs, rows, cols = tl.arange(0, QP), tl.arange(0, NB), tl.arange(0, BLOCK_H)
    q_in = qs < Q
    weights = tl.load(weight_ptr + t * NB * QP + rows[:, None] * QP + qs[None, :])
    rstd = tl.load(rstd_ptr + t * NB + rows)
    dout_row = dout_ptr + t * Q * hidden
    # dw[j, q] = dout_q . y_j and score[j, q] = scale * query_q . y_j, with y_j = rstd_j * x_j.
    dw = tl.zeros((NB, QP), dtype=tl.float32)
    scores = tl.zeros((NB, QP), dtype=tl.float32)
    for j in range(n_blocks + 1):
        d_acc = tl.zeros((QP, BLOCK_H), dtype=tl.float32)
        s_acc = tl.zeros((QP, BLOCK_H), dtype=tl.float32)
        for h0 in range(0, hidden, BLOCK_H):
            h_in = h0 + cols < hidden
            mask = q_in[:, None] & h_in[None, :]
            x = _load_row(block_ptr, partial_ptr, t, j, n_blocks, stride_bt, stride_bj, stride_pt, h0 + cols, h_in)
            g = tl.load(dout_row + qs[:, None] * hidden + h0 + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            q = tl.load(query_ptr + qs[:, None] * hidden + h0 + cols[None, :], mask=mask, other=0.0).to(tl.float32)
            d_acc += g * x[None, :]
            s_acc += q * x[None, :]
        r = tl.sum(tl.where(rows == j, rstd, 0.0))
        dw = tl.where(rows[:, None] == j, (tl.sum(d_acc, axis=1) * r)[None, :], dw)
        scores = tl.where(rows[:, None] == j, (tl.sum(s_acc, axis=1) * r * scale)[None, :], scores)
    # Softmax over the blocks, per query; padded rows carry zero weight.
    dscore = weights * (dw - tl.sum(weights * dw, axis=0)[None, :])
    tl.store(dscore_ptr + t * NB * QP + rows[:, None] * QP + qs[None, :], dscore)
    # The norm's backward needs dy_j . y_j, which is this sum of scalars: no pass over the row.
    dot_dy_y = tl.sum(weights * dw + dscore * scores, axis=1)  # [NB]
    for h0 in range(0, hidden, BLOCK_H):
        h_in = h0 + cols < hidden
        mask = q_in[:, None] & h_in[None, :]
        g = tl.load(dout_row + qs[:, None] * hidden + h0 + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        q = tl.load(query_ptr + qs[:, None] * hidden + h0 + cols[None, :], mask=mask, other=0.0).to(tl.float32)
        for j in range(n_blocks + 1):
            at_j = rows[:, None] == j
            w_j = tl.sum(tl.where(at_j, weights, 0.0), axis=0)  # [QP]
            ds_j = tl.sum(tl.where(at_j, dscore, 0.0), axis=0)
            r = tl.sum(tl.where(rows == j, rstd, 0.0))
            c = tl.sum(tl.where(rows == j, dot_dy_y, 0.0))
            x = _load_row(block_ptr, partial_ptr, t, j, n_blocks, stride_bt, stride_bj, stride_pt, h0 + cols, h_in)
            dy = tl.sum(w_j[:, None] * g + (ds_j * scale)[:, None] * q, axis=0)
            dx = r * (dy - r * x * c / hidden)
            # The gradients are dense whatever the strides of the states read above.
            if j < n_blocks:
                tl.store(dblock_ptr + (t * n_blocks + j) * hidden + h0 + cols, dx, mask=h_in)
            else:
                tl.store(dpartial_ptr + t * hidden + h0 + cols, dx, mask=h_in)


def _launch_shape(n_blocks: int, n_queries: int) -> dict:
    # A floor of 8 blocks keeps the compiled variants to a handful as the stack grows.
    return {
        "Q": n_queries,
        "QP": max(triton.next_power_of_2(n_queries), 2),
        "NB": max(triton.next_power_of_2(n_blocks + 1), 8),
    }


def _unit_columns(t: torch.Tensor) -> torch.Tensor:
    """``t`` itself where its last dimension is unit-strided, as the kernels read it by its leading strides: a slice of
    the block states, the previous pass's that a message attends over, is read in place."""
    return t if t.stride(-1) == 1 else t.contiguous()


class _BlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial, queries, eps):
        lead, hidden, n_blocks = partial.shape[:-1], partial.shape[-1], block_states.shape[-2]
        part = _unit_columns(partial.reshape(-1, hidden))
        blocks = _unit_columns(block_states.reshape(part.shape[0], n_blocks, hidden))
        query = queries.reshape(-1, hidden).contiguous()
        n_tokens, shape = part.shape[0], _launch_shape(n_blocks, query.shape[0])
        out = torch.empty(n_tokens, shape["Q"], hidden, device=part.device, dtype=torch.float32)
        weights = torch.empty(n_tokens, shape["NB"], shape["QP"], device=part.device, dtype=torch.float32)
        rstd = torch.empty(n_tokens, shape["NB"], device=part.device, dtype=torch.float32)
        if n_tokens:
            _fwd_kernel[(n_tokens,)](
                blocks,
                part,
                query,
                out,
                weights,
                rstd,
                n_tokens,
                n_blocks,
                hidden,
                blocks.stride(0),
                blocks.stride(1),
                part.stride(0),
                eps,
                hidden**-0.5,
                **_FWD,
                **shape,
            )
        ctx.save_for_backward(blocks, part, query, weights, rstd)
        ctx.meta = (block_states.shape, partial.shape, queries.shape, queries.dtype, shape)
        return out.view(*lead, shape["Q"], hidden)

    @staticmethod
    def backward(ctx, grad_out):
        blocks, part, query, weights, rstd = ctx.saved_tensors
        block_shape, partial_shape, query_shape, query_dtype, shape = ctx.meta
        n_tokens, n_blocks, hidden = blocks.shape
        dblocks, dpart = (torch.empty(t.shape, device=t.device, dtype=t.dtype) for t in (blocks, part))
        dscore = torch.empty_like(weights)
        if n_tokens:
            _bwd_kernel[(n_tokens,)](
                blocks,
                part,
                query,
                grad_out.reshape(n_tokens, shape["Q"], hidden).contiguous(),
                weights,
                rstd,
                dblocks,
                dpart,
                dscore,
                n_tokens,
                n_blocks,
                hidden,
                blocks.stride(0),
                blocks.stride(1),
                part.stride(0),
                hidden**-0.5,
                **_BWD,
                **shape,
            )
        dquery = None
        if ctx.needs_input_grad[2]:
            # d query_q = scale * sum over positions and rows of dscore * y; y_j = rstd_j * x_j.
            coeff = (dscore * rstd[..., None])[:, : n_blocks + 1, : shape["Q"]] * hidden**-0.5
            dquery = torch.einsum("tjq,tjh->qh", coeff[:, :n_blocks], blocks.float())
            dquery += torch.einsum("tq,th->qh", coeff[:, n_blocks], part.float())
            dquery = dquery.reshape(query_shape).to(query_dtype)
        return dblocks.view(block_shape), dpart.view(partial_shape), dquery, None


def block_attention_residual(
    block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., Q, hidden]`` in fp32 for ``block_states`` ``[..., n, hidden]``, ``partial`` ``[..., hidden]`` and
    ``queries`` ``[Q, hidden]``; the fused kernel on CUDA, :func:`block_attention_residual_eager` elsewhere."""
    if partial.is_cuda:
        return _BlockAttentionResidual.apply(block_states, partial, queries, float(eps))
    return block_attention_residual_eager(block_states, partial, queries, eps)
