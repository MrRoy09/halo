#!/usr/bin/env python
"""The fused softcap equals ``torch.tanh(x / cap) * cap`` and its autograd gradient, in fp32 and bf16, at a size off
the block, with values that saturate the tanh and values in its linear range, and keeps that gradient when its output
is overwritten in place before the backward, as a fused cross-entropy writes its gradient over the logits."""

import torch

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


@gpu_test_main(exact_world_size=1, prefix="softcap", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.float32, torch.bfloat16):
        record_check(checks, f"fused_is_eager[{dtype}]", lambda d=dtype: test_the_fused_softcap_is_the_eager_one(d))
    return {"checks": checks}


if __name__ == "__main__":
    run()
