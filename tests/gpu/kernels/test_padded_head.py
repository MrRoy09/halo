#!/usr/bin/env python
"""The padded head equals ``F.linear(hidden, weight).float()`` to bf16 rounding: the fp32 logits, the hidden states' and
the weight's gradients, at a vocabulary off a multiple of 8 and at one on it. Its backward allocates the 16-bit gradient
and no zero gradient for the bf16 logits it also returns."""

import torch
import torch.nn.functional as F

from halo.kernels.padded_head import BF16_LOGITS_ATTR, padded_head_logits
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err


def test_the_padded_head_is_the_linear(vocab: int) -> None:
    torch.manual_seed(0)
    hidden = torch.randn(2, 300, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(vocab, 256, device="cuda", dtype=torch.bfloat16) * 0.05
    grad = torch.randn(2, 300, vocab, device="cuda")
    results = []
    for fn in (padded_head_logits, lambda h, w: F.linear(h, w).float()):
        h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
        logits = fn(h, w)
        logits.backward(grad)
        results.append((logits, h.grad, w.grad))
    (got, got_dh, got_dw), (want, want_dh, want_dw) = results
    assert got.dtype == torch.float32 and got.shape == want.shape, f"{got.dtype} {got.shape} vs {want.shape}"
    for name, g, w in (("logits", got, want), ("dhidden", got_dh, want_dh), ("dweight", got_dw, want_dw)):
        assert g.shape == w.shape and g.dtype == w.dtype, f"{name}: {g.shape}/{g.dtype} vs {w.shape}/{w.dtype}"
        rel = max_abs_rel_err(g.float(), w.float())
        assert rel < 2e-2, f"vocab {vocab} {name} rel {rel:.2e}"


def test_the_backward_allocates_one_logit_buffer() -> None:
    hidden = torch.randn(4, 1000, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(32003, 256, device="cuda", dtype=torch.bfloat16)
    logits = padded_head_logits(hidden, weight)
    del logits.__dict__[BF16_LOGITS_ATTR]  # as a softcap takes it, so the GEMM output is freed before the backward
    grad = torch.randn_like(logits)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    logits.backward(grad)
    torch.cuda.synchronize()
    rise, bf16 = torch.cuda.max_memory_allocated() - before, logits.numel() * 2
    assert rise < 1.5 * bf16, (
        f"the backward's peak rose {rise / 2**20:.0f} MiB, one bf16 gradient is {bf16 / 2**20:.0f}"
    )


@gpu_test_main(exact_world_size=1, prefix="padded_head", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for vocab in (1003, 1000):
        record_check(checks, f"padded_head_is_linear[{vocab}]", lambda v=vocab: test_the_padded_head_is_the_linear(v))
    record_check(checks, "backward_allocates_one_logit_buffer", test_the_backward_allocates_one_logit_buffer)
    return {"checks": checks}


if __name__ == "__main__":
    run()
