#!/usr/bin/env python
"""The grouped GEMM's QuACK kernel against torch's: one output and one pair of gradients, to the bit.

A B200 sends short groups of wide bf16 rows to QuACK's kernel and everything else to torch's. A training step replayed
as a CUDA graph meets new routing with each replay, so the kernel has to read its offsets on the device.
"""

import torch

from halo.kernels import grouped_mm as grouped_mm_module
from halo.kernels.grouped_mm import (
    QUACK_GATHER_MIN_MEAN_ROWS,
    QUACK_MAX_MEAN_ROWS,
    QUACK_MIN_WIDTH,
    gathered_grouped_mm,
    grouped_mm,
)
from halo.kernels.moe_permute import MoEGatherPermute
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
K, N = QUACK_MIN_WIDTH, QUACK_MIN_WIDTH + 128
# Empty groups inside and at the end, a lone row, and groups on both sides of torch's 128-row tile switch.
COUNTS = (7, 33, 0, 1, 300, 129, 64, 0)


def _operands(counts, requires_grad=True):
    generator = torch.Generator(device=DEV).manual_seed(sum(counts))
    x = torch.randn(sum(counts), K, device=DEV, dtype=torch.bfloat16, generator=generator)
    w = torch.randn(len(counts), K, N, device=DEV, dtype=torch.bfloat16, generator=generator) * 0.05
    offs = torch.cumsum(torch.tensor(counts, device=DEV), 0).to(torch.int32)
    return x.requires_grad_(requires_grad), w.requires_grad_(requires_grad), offs


def _run(counts, quack: bool):
    """Output, input gradient, weight gradient and how many GEMMs QuACK ran."""
    gemm, calls = grouped_mm_module._quack_gemm(), []
    original = grouped_mm_module._quack_gemm
    grouped_mm_module._quack_gemm = lambda: (lambda *a, **kw: (calls.append(1), gemm(*a, **kw))) if quack else None
    try:
        x, w, offs = _operands(counts)
        out = grouped_mm(x, w, offs=offs)
        grad = torch.randn(
            out.shape, device=DEV, dtype=out.dtype, generator=torch.Generator(device=DEV).manual_seed(1)
        )
        out.backward(grad)
        return out.detach(), x.grad, w.grad, len(calls)
    finally:
        grouped_mm_module._quack_gemm = original


def test_quack_makes_torchs_output_and_gradients():
    quack, torch_ = _run(COUNTS, quack=True), _run(COUNTS, quack=False)
    assert quack[3] == 2, f"the forward and the input gradient should each be a QuACK GEMM, got {quack[3]}"
    for name, a, b in zip(("output", "input gradient", "weight gradient"), quack, torch_, strict=False):
        assert torch.equal(a, b), f"{name} differs from torch's: max {(a.float() - b.float()).abs().max().item():.3e}"
    print(f"  counts={COUNTS} QuACK GEMMs {quack[3]} PASS")


def test_long_groups_stay_on_torch():
    counts = (QUACK_MAX_MEAN_ROWS + 1,) * 2
    assert _run(counts, quack=True)[3] == 0
    print(f"  {counts[0]} rows a group: torch PASS")


def test_a_replayed_graph_reads_new_offsets():
    x, w, offs = _operands(COUNTS, requires_grad=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = grouped_mm(x, w, offs=offs)
    moved = tuple(reversed(COUNTS))
    new_x, _, new_offs = _operands(moved, requires_grad=False)
    x.copy_(new_x * 2)
    offs.copy_(new_offs)
    graph.replay()
    assert torch.equal(out, _run_forward_on_torch(x, w, offs)), "a replay kept the routing it was captured at"
    print(f"  captured at {COUNTS}, replayed at {moved} PASS")


def test_the_gathering_gemm_is_the_gather_then_the_gemm():
    """Rows read through the index inside the kernel, and their gradient reduced back onto the tokens."""
    top_k = 2
    counts = tuple(c * 2 for c in COUNTS[1:]) + (QUACK_GATHER_MIN_MEAN_ROWS * len(COUNTS),)  # long on average
    tokens_n = sum(counts) // top_k
    _, w, offs = _operands(counts, requires_grad=False)
    slots = torch.randperm(tokens_n * top_k, device=DEV, generator=torch.Generator(device=DEV).manual_seed(3))
    idx = slots // top_k  # sorted row -> token
    inv_map = torch.argsort(slots).view(tokens_n, top_k)  # token slot -> sorted row
    grads, outs = [], []
    for fused in (True, False):
        generator = torch.Generator(device=DEV).manual_seed(4)
        tokens = torch.randn(tokens_n, K, device=DEV, dtype=torch.bfloat16, generator=generator).requires_grad_()
        if fused:
            out = gathered_grouped_mm(tokens, idx, inv_map, w, offs)
            assert out is not None, "the gathering GEMM declined long groups of wide bf16 rows"
        else:
            out = grouped_mm(MoEGatherPermute.apply(tokens, idx, inv_map), w, offs=offs)
        out.backward(torch.randn(out.shape, device=DEV, dtype=out.dtype, generator=generator))
        outs.append(out.detach())
        grads.append(tokens.grad)
    assert torch.equal(*outs), f"output differs: max {(outs[0].float() - outs[1].float()).abs().max().item():.3e}"
    assert torch.equal(*grads), f"gradient differs: max {(grads[0].float() - grads[1].float()).abs().max().item():.3e}"
    assert gathered_grouped_mm(tokens, idx, inv_map, w.clone().requires_grad_(), offs) is None, "a training weight"
    short = len(COUNTS) * QUACK_GATHER_MIN_MEAN_ROWS - 1
    assert gathered_grouped_mm(tokens, idx[:short], inv_map, w, offs) is None, "short groups"
    print(f"  {tokens_n} tokens, top-{top_k}, counts {counts}: output and token gradient equal PASS")


def _run_forward_on_torch(x, w, offs):
    original = grouped_mm_module._quack_gemm
    grouped_mm_module._quack_gemm = lambda: None
    try:
        return grouped_mm(x, w, offs=offs)
    finally:
        grouped_mm_module._quack_gemm = original


@gpu_test_main(exact_world_size=1, prefix="grouped_mm_quack", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    if grouped_mm_module._quack_gemm() is None:
        print("  no QuACK grouped GEMM on this GPU or image: nothing to compare")
        return {"checks": checks}
    record_check(checks, "quack_is_torch", test_quack_makes_torchs_output_and_gradients)
    record_check(checks, "long_groups_on_torch", test_long_groups_stay_on_torch)
    record_check(checks, "graph_replay_reads_offsets", test_a_replayed_graph_reads_new_offsets)
    record_check(checks, "gathering_gemm", test_the_gathering_gemm_is_the_gather_then_the_gemm)
    return {"checks": checks}


if __name__ == "__main__":
    run()
