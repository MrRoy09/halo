#!/usr/bin/env python
"""A frozen router's tensor-core logits are fp32 ``F.linear``'s: the logits to the order of an fp32 sum, the same top-k
on every row, and the rows' gradient to 16-bit rounding. A trained weight, one the rows' dtype rounds, and fp32 rows
are declined, and a weight changed in place is read again."""

import torch
import torch.nn.functional as F

from halo.kernels.router_logits import frozen_router_logits
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

TOKENS, HIDDEN, EXPERTS, TOP_K = 3000, 2304, 128, 8


def _operands(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    rows = torch.randn(TOKENS, HIDDEN, device="cuda").to(dtype)
    weight = (torch.randn(EXPERTS, HIDDEN, device="cuda") * 0.02).to(dtype).float()  # fp32, as fp32_router holds it
    return rows, weight, torch.randn(TOKENS, EXPERTS, device="cuda")


def test_the_logits_are_the_fp32_linear(dtype: torch.dtype) -> None:
    rows, weight, grad = _operands(dtype)
    results = []
    for fn in (frozen_router_logits, lambda r, w: F.linear(r.float(), w)):
        r = rows.clone().requires_grad_()
        logits = fn(r, weight)
        logits.backward(grad)
        results.append((logits, r.grad))
    (got, got_grad), (want, want_grad) = results
    assert got.dtype == torch.float32 and got.shape == want.shape, f"{got.dtype} {got.shape} vs {want.shape}"
    rel = ((got - want).abs().max() / want.abs().max()).item()
    assert rel < 1e-5, f"logits off by {rel:.2e} of their largest: more than the order of an fp32 sum"
    picks = [torch.topk(torch.sigmoid(logits), TOP_K, dim=-1).indices.sort(-1).values for logits in (got, want)]
    assert torch.equal(*picks), f"{(picks[0] != picks[1]).any(-1).sum().item()} of {TOKENS} rows route elsewhere"
    assert got_grad.dtype == want_grad.dtype == dtype
    grad_rel = max_abs_rel_err(got_grad.float(), want_grad.float())
    # One 16-bit rounding of the gradient, as the fp32 path's cast applies: a head-only gradient would sit past it.
    assert grad_rel < 2.0 ** (-7 if dtype == torch.bfloat16 else -10), f"rows' gradient rel {grad_rel:.2e}"
    assert (got_grad.float() - want_grad.float()).norm() < 2e-3 * want_grad.float().norm()


def test_other_operands_are_declined() -> None:
    rows, weight, _ = _operands(torch.bfloat16)
    assert frozen_router_logits(rows, weight.clone().requires_grad_()) is None, "a trained weight"
    assert frozen_router_logits(rows, weight * 1.0001) is None, "a weight bf16 rounds"
    assert frozen_router_logits(rows.float(), weight) is None, "fp32 rows"
    assert frozen_router_logits(rows.cpu(), weight.cpu()) is None, "CPU rows"


def test_a_weight_changed_in_place_is_read_again() -> None:
    rows, weight, _ = _operands(torch.bfloat16)
    first = frozen_router_logits(rows, weight)
    weight.mul_(2)  # still exact in bf16
    assert torch.equal(frozen_router_logits(rows, weight), 2 * first), "the logits kept the weight's old values"
    weight.mul_(1.0001)
    assert frozen_router_logits(rows, weight) is None, "a weight bf16 now rounds kept its tensor-core path"


@gpu_test_main(exact_world_size=1, prefix="router_logits", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for dtype in (torch.bfloat16, torch.float16):
        record_check(
            checks, f"logits_are_fp32_linear[{dtype}]", lambda d=dtype: test_the_logits_are_the_fp32_linear(d)
        )
    record_check(checks, "other_operands_are_declined", test_other_operands_are_declined)
    record_check(checks, "weight_changed_in_place_is_read_again", test_a_weight_changed_in_place_is_read_again)
    return {"checks": checks}


if __name__ == "__main__":
    run()
