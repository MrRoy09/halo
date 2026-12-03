#!/usr/bin/env python
"""The padded head equals ``F.linear(hidden, weight).float()`` to bf16 rounding: the fp32 logits, the hidden states' and
the weight's gradients, at a vocabulary off a multiple of 8 and at one on it."""

import torch
import torch.nn.functional as F

from halo.kernels.padded_head import padded_head_logits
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


@gpu_test_main(exact_world_size=1, prefix="padded_head", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for vocab in (1003, 1000):
        record_check(checks, f"padded_head_is_linear[{vocab}]", lambda v=vocab: test_the_padded_head_is_the_linear(v))
    return {"checks": checks}


if __name__ == "__main__":
    run()
