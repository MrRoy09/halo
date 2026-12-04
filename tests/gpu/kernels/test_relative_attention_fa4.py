#!/usr/bin/env python
"""Inkling 2's relative attention on FA4, fed the relative logits' two factors, matches Halo's Triton kernel on the
logits they multiply to, output and the gradients of the query, keys, values, both factors and sinks: full and sliding
rows off the 256-token multiple, scores past the bias's extent, a right-padded batch, the layers' transposed layout. A
new row length compiles nothing, and the attention routes single-document rows to FA4 and packed or left-padded ones,
or logits handed over multiplied out, to Triton."""

from unittest import mock

import torch

from halo.kernels.relative_attention import relative_attention
from halo.models.attention import inkling2_relative_flex as attention
from tests.common.harness import gpu_test_main, record_check, skip_unless_blackwell
from tests.common.numerics import max_abs_rel_err

skip_unless_blackwell("FA4's relative attention")

# Imported past the skip: flash_attn.cute loads only on Blackwell.
from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd  # noqa: E402

from halo.kernels.relative_attention_fa4 import relative_attention_fa4  # noqa: E402

HEADS, KV_HEADS, HEAD_DIM, EXTENT, RANK = 6, 2, 128, 256, 16
SCALE = HEAD_DIM**-0.5
# Two bf16 kernels with different accumulation orders; a misread bias or sink is O(1).
REL_TOL = 2e-2


def _inputs(batch, length, layout="heads"):
    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda") * scale).to(torch.bfloat16)

    if layout == "projection":  # the transposed [batch, length, heads, dim] views the layers hand over
        query, key, value = (rand(batch, length, h, HEAD_DIM).transpose(1, 2) for h in (HEADS, KV_HEADS, KV_HEADS))
    else:
        query, key, value = (rand(batch, h, length, HEAD_DIM) for h in (HEADS, KV_HEADS, KV_HEADS))
    # The relative-logits patch's factors: [batch, q_len, heads, d_rel] @ [d_rel, extent], logits of about 2.
    states, proj = rand(batch, length, HEADS, RANK), rand(RANK, EXTENT, scale=0.5)
    sinks = rand(batch, HEADS, length, 1, scale=2.0)
    return [query, key, value, states, proj, sinks]


def _bounds(batch, length, window, real):
    index = torch.arange(length, device="cuda", dtype=torch.int32)
    first = (index - (window - 1)).clamp_min(0) if window is not None else torch.zeros_like(index)
    valid = (index[None] < torch.tensor(real, device="cuda")[:, None]).to(torch.int32)
    return first.expand(batch, -1).contiguous(), valid


def _run(fn, inputs, grad):
    leaves = [t.detach().clone().requires_grad_() for t in inputs]
    out = fn(leaves)
    out.backward(grad)
    return [out.detach()] + [t.grad for t in leaves]


def test_fa4_is_the_triton_kernel(case):
    torch.manual_seed(0)
    batch, length, window, layout = 1, 1000, EXTENT, "heads"
    real = [length]
    if case == "full":
        length, window, real = 1300, None, [1300]
    elif case == "batch_padding":
        batch, real = 2, [length, 700]
    elif case == "projection_layout":
        layout = "projection"
    inputs = _inputs(batch, length, layout)
    first, valid = _bounds(batch, length, window, real)
    grad = torch.randn(batch, length, HEADS, HEAD_DIM, device="cuda").to(torch.bfloat16)
    grad = grad * valid[:, :, None, None]  # a loss reads no padding position
    got = _run(lambda t: relative_attention_fa4(*t, window, SCALE), inputs, grad)
    want = _run(
        lambda t: relative_attention(*t[:3], (t[3] @ t[4]).transpose(1, 2), t[5], first, valid, SCALE), inputs, grad
    )
    real_query = valid.bool()
    for name, g, w in zip(("out", "dq", "dk", "dv", "dstates", "dproj", "dsinks"), got, want, strict=True):
        assert g.shape == w.shape and g.dtype == w.dtype, f"{case} {name}: {g.shape}/{g.dtype} vs {w.shape}/{w.dtype}"
        if name == "out":  # a padding query attends padding keys on FA4 alone; nothing downstream reads it
            g, w = g[real_query], w[real_query]
        rel = max_abs_rel_err(g.float(), w.float())
        assert rel < REL_TOL, f"{case} {name} rel {rel:.2e}"
    if case == "full":
        assert length > EXTENT, "the case reaches no score past the bias's extent"


def _fa4_step(batch, length):
    for window in (EXTENT, None):
        grad = torch.ones(batch, length, HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
        _run(lambda t, w=window: relative_attention_fa4(*t, w, SCALE), _inputs(batch, length), grad)


def test_a_new_row_length_compiles_nothing():
    _fa4_step(1, 777)
    compiled = [set(fn.compile_cache.cache) for fn in (_flash_attn_fwd, _flash_attn_bwd)]
    _fa4_step(2, 2600)
    assert [set(fn.compile_cache.cache) for fn in (_flash_attn_fwd, _flash_attn_bwd)] == compiled


def test_single_document_rows_run_fa4_and_the_rest_triton():
    length = 600
    single = torch.arange(length, device="cuda")[None]
    packed = torch.cat([torch.arange(300), torch.arange(length - 300)]).cuda()[None]
    right = torch.ones(2, length, dtype=torch.long, device="cuda")
    left = right.clone()
    right[1, 500:] = 0
    left[1, :100] = 0
    cases = (
        ("single", 1, single, None, "fa4"),
        ("right_padding", 2, single.expand(2, -1), right, "fa4"),
        ("packed", 1, packed, None, "triton"),
        ("left_padding", 2, single.expand(2, -1), left, "triton"),
        ("multiplied_out", 1, single, None, "triton"),
    )
    for name, batch, position_ids, mask, expected in cases:
        ran = []
        query, key, value, states, proj, sinks = _inputs(batch, length)
        bias = attention.RelativeLogits(states, proj)
        if name == "multiplied_out":
            bias = bias.logits()
        with (
            mock.patch.object(attention, "_find_fa4_relative_attention", lambda: lambda *a: ran.append("fa4")),
            mock.patch.object(attention, "relative_attention", lambda *a: ran.append("triton")),
        ):
            attention.inkling2_relative_flex_attention(
                None, query, key, value, mask, SCALE, sliding_window=EXTENT, position_bias=bias, sinks=sinks,
                position_ids=position_ids.clone(),
            )  # fmt: skip
        assert ran == [expected], f"{name}: ran {ran}"


@gpu_test_main(exact_world_size=1, prefix="relative_attention_fa4", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for case in ("sliding", "full", "batch_padding", "projection_layout"):
        record_check(checks, f"fa4_is_triton[{case}]", lambda c=case: test_fa4_is_the_triton_kernel(c))
    record_check(checks, "new_length_compiles_nothing", test_a_new_row_length_compiles_nothing)
    record_check(checks, "routing", test_single_document_rows_run_fa4_and_the_rest_triton)
    return {"checks": checks}


if __name__ == "__main__":
    run()
