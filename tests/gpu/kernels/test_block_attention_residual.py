#!/usr/bin/env python
"""The fused attention residual matches its eager reference, forward and the gradients of the block states, the partial
block and the queries, over block counts from none to past the kernel's smallest padded stack, every query count the
family uses, and the mixed dtypes the decoder hands it; a slice of a longer stack is read in place."""

import torch

from halo.kernels.block_attention_residual import block_attention_residual, block_attention_residual_eager
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

HIDDEN, EPS = 2304, 1e-6
# (block states, partial block): the blocks may be stored at the run dtype while the partial is fp32.
DTYPE_PAIRS = ((torch.float32, torch.float32), (torch.bfloat16, torch.float32), (torch.bfloat16, torch.bfloat16))


def _fwd_bwd(fn, blocks, partial, queries, grad):
    blocks, partial, queries = (t.clone().requires_grad_(True) for t in (blocks, partial, queries))
    out = fn(blocks, partial, queries, EPS)
    out.backward(grad)
    return out.detach(), blocks.grad, partial.grad, queries.grad


def test_the_kernel_is_the_eager_residual(n_blocks, n_queries, dtypes):
    generator = torch.Generator(device="cuda").manual_seed(100 * n_blocks + n_queries)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, generator=generator, device="cuda") * scale

    # Rows of very different scales, so the norm matters, and queries large enough to spread the softmax.
    blocks = (randn(2, 333, n_blocks, HIDDEN) * randn(2, 333, n_blocks, 1).exp()).to(dtypes[0])
    partial = (randn(2, 333, HIDDEN) * 4).to(dtypes[1])
    queries, grad = randn(n_queries, HIDDEN, scale=0.5), randn(2, 333, n_queries, HIDDEN)
    fused = _fwd_bwd(block_attention_residual, blocks, partial, queries, grad)
    eager = _fwd_bwd(block_attention_residual_eager, blocks, partial, queries, grad)
    tol = 1e-4 if dtypes == (torch.float32, torch.float32) else 2e-2
    names = ("out", "d_blocks", "d_partial", "d_queries")
    for name, f, e in zip(names, fused, eager, strict=True):
        assert f.dtype == e.dtype and f.shape == e.shape, f"{name}: {f.dtype} {f.shape} vs {e.dtype} {e.shape}"
        if not f.numel():  # no block states yet
            continue
        rel = max_abs_rel_err(f.float(), e.float())
        assert rel < tol, f"n={n_blocks} Q={n_queries} {dtypes} {name} rel {rel:.2e}"


def test_a_slice_of_the_stack_is_read_in_place():
    """A message attends over the previous pass's blocks, the tail of the stack: the kernel reads them at the stack's
    strides, and the gradient lands on those blocks of the stack alone."""
    generator = torch.Generator(device="cuda").manual_seed(3)
    stack = torch.randn(2, 333, 5, HIDDEN, generator=generator, device="cuda").bfloat16()
    partial = torch.randn(2, 333, HIDDEN, generator=generator, device="cuda") * 4
    queries = torch.randn(4, HIDDEN, generator=generator, device="cuda") * 0.5
    grad = torch.randn(2, 333, 4, HIDDEN, generator=generator, device="cuda")

    def run(fn):
        whole, part = stack.clone().requires_grad_(True), partial.clone().requires_grad_(True)
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        out = fn(whole[..., 3:, :], part, queries, EPS)
        rise = torch.cuda.max_memory_allocated() - before
        out.backward(grad)
        return (out.detach(), whole.grad, part.grad), rise

    (fused, rise), (eager, _) = run(block_attention_residual), run(block_attention_residual_eager)
    for name, f, e in zip(("out", "d_stack", "d_partial"), fused, eager, strict=True):
        rel = max_abs_rel_err(f.float(), e.float())
        assert rel < 2e-2, f"sliced {name} rel {rel:.2e}"
    assert fused[1][..., :3, :].abs().max() == 0, "a block outside the slice took a gradient"
    # The output, and the weights and norms kept for the backward (8 padded rows of 4 queries and a norm each).
    held = fused[0].numel() * 4 + 2 * 333 * 8 * (4 + 1) * 4
    assert rise < held + stack[..., 3:, :].numel(), f"the forward's peak rose {rise} bytes: it copied the slice"


@gpu_test_main(exact_world_size=1, prefix="block_attention_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for n_blocks in (0, 1, 5, 9):
        for n_queries in (1, 3, 4):
            for dtypes in DTYPE_PAIRS:
                record_check(
                    checks,
                    f"kernel_is_eager[n{n_blocks}-q{n_queries}-{dtypes[0]}-{dtypes[1]}]",
                    lambda n=n_blocks, q=n_queries, d=dtypes: test_the_kernel_is_the_eager_residual(n, q, d),
                )
    record_check(checks, "slice_read_in_place", test_a_slice_of_the_stack_is_read_in_place)
    return {"checks": checks}


if __name__ == "__main__":
    run()
