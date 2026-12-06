#!/usr/bin/env python
"""The narrowed RMSNorm equals torch's fp32 ``rms_norm`` cast to bf16, output and the input and weight gradients, at a
width off the block; where one output feeds three consumers, as Inkling 2's shared q/k/v norm does, its input
gradient stays as close to an fp64 reference as the cast path's. A tiny Inkling-2-Mini step runs its decoder layers'
weighted norms narrowed and matches the step with the cast path."""

import os
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer

from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.rms_norm import narrowed_rms_norm
from halo.model_loading.liger import fused_modules
from halo.model_loading.liger.dispatch import apply_liger_kernel
from halo.model_loading.parallel.loader import load_distributed_model
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import QWEN3_0_6B
from tests.common.numerics import max_abs_rel_err
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint

ROWS, DIM, EPS = 1031, 2304 + 40, 1e-6


def _cast(x, weight):
    return F.rms_norm(x, (x.shape[-1],), weight.float(), EPS).to(torch.bfloat16)


def _narrowed(x, weight):
    return narrowed_rms_norm(x, weight, EPS, torch.bfloat16)


def _grads(fn, x, weight, grad):
    x, weight = x.clone().requires_grad_(), weight.clone().requires_grad_()
    y = fn(x, weight)
    y.backward(grad)
    return y.detach(), x.grad, weight.grad


def test_the_narrowed_norm_is_the_cast_one() -> None:
    torch.manual_seed(0)
    x = torch.randn(ROWS, DIM, device="cuda") * 3
    weight = (torch.randn(DIM, device="cuda") * 0.5 + 1).to(torch.bfloat16)
    grad = torch.randn(ROWS, DIM, device="cuda").to(torch.bfloat16)
    got, want = _grads(_narrowed, x, weight, grad), _grads(_cast, x, weight, grad)
    for name, g, w in zip(("out", "dx", "dw"), got, want, strict=True):
        assert g.dtype == w.dtype, f"{name}: {g.dtype} vs {w.dtype}"
    # bf16 rounding of the same fp32 value, off by one ulp where the fp32 reductions round apart.
    assert max_abs_rel_err(got[0].float(), want[0].float()) < 1e-2
    assert (got[0] != want[0]).float().mean() < 1e-3, "more than a rounding-boundary share of outputs differ"
    for name, g, w in zip(("dx", "dw"), got[1:], want[1:], strict=True):
        rel = max_abs_rel_err(g.float(), w.float())
        assert rel < 1e-4, f"{name} rel {rel:.2e}"


def test_a_frozen_weight_reads_the_output_back() -> None:
    """Under a frozen weight the backward reads the bf16 output in the fp32 input's place: an input nothing else
    holds is freed by the forward's end, and the gradient is the cast norm's within bf16 rounding. A weight holding a
    zero cannot give the input back, so it keeps the input and the exact gradient."""
    torch.manual_seed(2)
    x = torch.randn(ROWS, DIM, device="cuda") * 3
    grad = torch.randn(ROWS, DIM, device="cuda").to(torch.bfloat16)
    weight = (torch.randn(DIM, device="cuda") * 0.5 + 1).to(torch.bfloat16)
    zeroed = weight.clone()
    zeroed[5] = 0

    def run(fn, weight):
        leaf = x.clone().requires_grad_()
        before = torch.cuda.memory_allocated()
        y = fn(leaf * 1, weight)
        held = torch.cuda.memory_allocated() - before
        y.backward(grad)
        return leaf.grad, held

    for name, frozen, tol, holds_input in (("zero-free", weight, 2e-2, False), ("zeroed", zeroed, 1e-4, True)):
        (got, held), (want, _) = run(_narrowed, frozen), run(_cast, frozen)
        rel = max_abs_rel_err(got, want)
        assert rel < tol, f"{name}: dx rel {rel:.2e}"
        assert (held >= x.numel() * x.element_size()) == holds_input, f"{name}: {held} bytes held past the forward"


def test_a_shared_output_keeps_the_input_gradient() -> None:
    """Three consumers of one norm output: the narrowed path sums their bf16 gradients in bf16, the cast path in
    fp32; both are measured against fp64."""
    torch.manual_seed(1)
    x = torch.randn(ROWS, DIM, device="cuda") * 3
    weight = (torch.randn(DIM, device="cuda") * 0.5 + 1).to(torch.bfloat16)
    grad = [torch.randn(ROWS, DIM, device="cuda").to(torch.bfloat16) for _ in range(3)]

    x64 = x.double().requires_grad_()
    F.rms_norm(x64, (DIM,), weight.double(), EPS).backward(sum(g.double() for g in grad))
    exact = x64.grad
    errors = {}
    for name, fn in (("narrowed", _narrowed), ("cast", _cast)):
        x_ = x.clone().requires_grad_()
        y = fn(x_, weight)
        outputs = [y.to(torch.bfloat16) for _ in grad] if name == "cast" else [y] * len(grad)
        sum((o * g).float().sum() for o, g in zip(outputs, grad, strict=True)).backward()
        errors[name] = ((x_.grad.double() - exact).norm() / exact.norm()).item()
    assert errors["narrowed"] < 4 * errors["cast"] + 1e-4, f"input gradient error {errors}"


def _tiny_step(path: str, ids: torch.Tensor, dtype: torch.dtype, *, narrowed: bool):
    """Loss, gradients and narrowed-norm calls of one step; the cast path reads an attribute nothing sets."""
    model, _ = load_distributed_model(
        model_name_or_path=path, parallelism_config=ParallelismConfig(), dtype=dtype, trust_remote_code=True
    )
    model.train()
    attr = fused_modules.OUTPUT_DTYPE_ATTR if narrowed else "_halo_not_read"
    with (
        mock.patch.object(fused_modules, "OUTPUT_DTYPE_ATTR", attr),
        mock.patch.object(fused_modules, "narrowed_rms_norm", wraps=narrowed_rms_norm) as calls,
        mock.patch.dict(os.environ, {"HALO_TRAINING_GRAPHS": "0"}),
    ):
        loss = model(input_ids=ids, use_cache=False).logits.float().square().mean()
        loss.backward()
    grads = {n: p.grad.double() for n, p in model.named_parameters() if p.grad is not None}
    return loss.detach().double(), grads, calls.call_count, model.config.get_text_config().num_hidden_layers


def test_a_tiny_inkling_step_runs_the_narrowed_norms(path: str) -> None:
    """bf16 steps through a tiny MoE differ by routing flips that amplify any last-bit change, so each path is held
    to its distance from the fp32 step instead of to the other."""
    config = AutoConfig.from_pretrained(path, trust_remote_code=True)
    apply_liger_kernel(config, {"rms_norm": True, "unweighted_rms_norm": True})
    ids = torch.randint(3, 1000, (2, 96), device="cuda")
    exact_loss, exact, _, layers = _tiny_step(path, ids, torch.float32, narrowed=True)
    distances = {}
    for narrowed in (True, False):
        loss, grads, calls, _ = _tiny_step(path, ids, torch.bfloat16, narrowed=narrowed)
        assert (calls >= 2 * layers) if narrowed else calls == 0, f"narrowed={narrowed}: {calls} narrowed calls"
        assert grads.keys() == exact.keys()
        error = sum((grads[n] - exact[n]).norm() ** 2 for n in grads) ** 0.5
        distances[narrowed] = (
            abs(loss - exact_loss).item(),
            (error / sum(g.norm() ** 2 for g in exact.values()) ** 0.5).item(),
        )
    (loss_n, grad_n), (loss_c, grad_c) = distances[True], distances[False]
    log(f"  (loss, gradient) off fp32: narrowed {distances[True]}, cast {distances[False]}")
    assert grad_n < 1.5 * grad_c + 1e-3 and loss_n < 1.5 * loss_c + 1e-3, (
        f"(loss, gradient) off fp32: narrowed {distances[True]}, cast {distances[False]}"
    )


@gpu_test_main(exact_world_size=1, prefix="rms_norm", partial_state=False)
def run(ctx) -> dict:
    path = os.path.join(ctx.output_dir, "tiny_inkling2_loop")
    build_tiny_family_checkpoint(
        TINY_MOE_FAMILIES["inkling2_loop_text"], path, AutoTokenizer.from_pretrained(QWEN3_0_6B), seed=0
    )
    checks: dict[str, bool] = {}
    record_check(checks, "narrowed_is_cast", test_the_narrowed_norm_is_the_cast_one)
    record_check(checks, "frozen_weight_reads_output", test_a_frozen_weight_reads_the_output_back)
    record_check(checks, "shared_output_gradient", test_a_shared_output_keeps_the_input_gradient)
    record_check(checks, "tiny_inkling_step", lambda: test_a_tiny_inkling_step_runs_the_narrowed_norms(path))
    return {"checks": checks}


if __name__ == "__main__":
    run()
