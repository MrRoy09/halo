#!/usr/bin/env python
"""The fused softcap equals ``torch.tanh(x / cap) * cap`` and its autograd gradient, in fp32 and bf16, at a size off
the block, with values that saturate the tanh and values in its linear range, and keeps that gradient when its output
is overwritten in place before the backward, as a fused cross-entropy writes its gradient over the logits. Over the padded
head's logits it caps them in place from their bf16 source: the same logits and head gradients as the eager head and
softcap, whether the gradient arrives in a buffer of its own, which it leaves untouched, or over the logits, and a peak
at least one fp32 logit buffer under the untagged path."""

import torch
import torch.nn.functional as F

from halo.kernels.padded_head import BF16_LOGITS_ATTR, padded_head_logits
from halo.kernels.softcap import softcap
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err


def test_the_fused_softcap_is_the_eager_one(dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    x = (torch.randn(3, 1001, 997, device="cuda") * 40).to(dtype)
    grad = torch.randn_like(x)
    results = []
    for fn in (lambda t: softcap(t, 30.0), lambda t: torch.tanh(t / 30.0) * 30.0):
        t = x.clone().requires_grad_()
        y = fn(t)
        out = y.detach().clone()
        y.data.zero_()  # the in-place write autograd's version counter does not see
        y.backward(grad)
        results.append((out, t.grad))
    tol = 1e-5 if dtype == torch.float32 else 2e-2
    for name, got, want in zip(("out", "dx"), *results, strict=True):
        assert got.dtype == want.dtype, f"{name}: {got.dtype} vs {want.dtype}"
        rel = max_abs_rel_err(got.float(), want.float())
        assert rel < tol, f"{dtype} {name} rel {rel:.2e}"


def _head_step(hidden, weight, grad, *, fused: bool, over_logits: bool):
    """Logits, head gradients and peak bytes of head and softcap; ``over_logits`` writes the gradient over the logits."""
    h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    if fused:
        logits = padded_head_logits(h, w)
    else:
        logits = F.linear(h, w).float()
        logits.__dict__.pop(BF16_LOGITS_ATTR, None)
    y = softcap(logits, 30.0) if fused else torch.tanh(logits / 30.0) * 30.0
    out = y.detach().clone()
    if over_logits:
        y.data.copy_(grad)  # as the fused cross-entropy writes its gradient
        y.backward(y.detach())
    else:
        y.backward(grad)
    torch.cuda.synchronize()
    return out, h.grad, w.grad, torch.cuda.max_memory_allocated() - base


def test_the_head_softcap_is_the_eager_one(over_logits: bool) -> None:
    torch.manual_seed(0)
    hidden = torch.randn(2, 1000, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(4003, 256, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn(2, 1000, 4003, device="cuda")
    kept = grad.clone()
    *got, _ = _head_step(hidden, weight, grad, fused=True, over_logits=over_logits)
    assert torch.equal(grad, kept), "the softcap wrote over a gradient it does not own"
    *want, _ = _head_step(hidden, weight, grad, fused=False, over_logits=over_logits)
    for name, g, w in zip(("logits", "dhidden", "dweight"), got, want, strict=True):
        assert g.shape == w.shape and g.dtype == w.dtype, f"{name}: {g.shape}/{g.dtype} vs {w.shape}/{w.dtype}"
        rel = max_abs_rel_err(g.float(), w.float())
        assert rel < 2e-2, f"over_logits={over_logits} {name} rel {rel:.2e}"


def test_the_head_softcap_drops_a_logit_buffer() -> None:
    hidden = torch.randn(4, 1000, 256, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(32003, 256, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn(4, 1000, 32003, device="cuda")
    peaks = {}
    for tagged in (True, False):
        h, w = hidden.clone().requires_grad_(), weight.clone().requires_grad_()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        logits = padded_head_logits(h, w)
        if not tagged:
            logits.__dict__.pop(BF16_LOGITS_ATTR)
        y = softcap(logits, 30.0)
        y.data.copy_(grad)
        y.backward(y.detach())
        torch.cuda.synchronize()
        peaks[tagged] = torch.cuda.max_memory_allocated() - base
        del logits, y, h, w
    saved = peaks[False] - peaks[True]
    assert saved >= grad.numel() * 4, f"peak {peaks[True] / 2**30:.2f} GiB vs {peaks[False] / 2**30:.2f} GiB untagged"


@gpu_test_main(exact_world_size=1, prefix="softcap", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.float32, torch.bfloat16):
        record_check(checks, f"fused_is_eager[{dtype}]", lambda d=dtype: test_the_fused_softcap_is_the_eager_one(d))
    for over_logits in (False, True):
        record_check(
            checks,
            f"head_softcap_is_eager[{over_logits}]",
            lambda o=over_logits: test_the_head_softcap_is_the_eager_one(o),
        )
    record_check(checks, "head_softcap_drops_a_logit_buffer", test_the_head_softcap_drops_a_logit_buffer)
    return {"checks": checks}


if __name__ == "__main__":
    run()
