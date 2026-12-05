#!/usr/bin/env python
"""The fused short convolutions match the forwards they replace (Halo's, which stop each tap at a packed document's
start), output and gradients, on one-document and packed rows, several rows, a padding mask, and fp32 and bf16
weights; and a trained (static) weight keeps the module's own forward."""

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
    Inkling2LoopShortConvolution,
)

from halo.models.families.inkling2 import (
    _dynamic_short_convolution_forward,
    _fused_dynamic_short_convolution_forward,
    _fused_short_convolution_forward,
    _short_convolution_forward,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

HIDDEN, KERNEL, SEQ = 2304, 4, 777
UPSTREAM = Inkling2LoopShortConvolution.forward
REFERENCE = _short_convolution_forward(UPSTREAM)
FUSED = _fused_short_convolution_forward(REFERENCE)
# The keys' and values' dynamic convolution: 8 heads of 128 channels, taps projected from the layer's hidden states.
KV_HEADS, KV_HIDDEN = 8, 1024
DYNAMIC_UPSTREAM = Inkling2LoopDynamicShortConvolution.forward
DYNAMIC_REFERENCE = _dynamic_short_convolution_forward(DYNAMIC_UPSTREAM)
DYNAMIC_FUSED = _fused_dynamic_short_convolution_forward(DYNAMIC_REFERENCE)
CASES = ("one_document", "packed", "two_rows", "padding_mask", "no_positions")


def _packed_positions(seq: int, starts: tuple[int, ...]) -> torch.Tensor:
    """``[1, seq]`` positions restarting at each of ``starts``, including documents shorter than the kernel."""
    positions, last = torch.empty(seq, dtype=torch.long), 0
    for start in (*starts, seq):
        positions[last:start] = torch.arange(start - last)
        last = start
    return positions[None].cuda()


def _case_inputs(case):
    """``(batch, positions, mask)`` of one test case."""
    batch, mask = 1, None
    positions = torch.arange(SEQ, device="cuda")[None]
    if case == "packed":
        positions = _packed_positions(SEQ, (5, 6, 8, 300, 301, 650))
    elif case == "two_rows":
        batch, positions = 2, torch.arange(SEQ, device="cuda")[None].expand(2, SEQ)
    elif case == "padding_mask":
        batch = 2
        mask = torch.ones(batch, SEQ, device="cuda", dtype=torch.long)
        mask[1, 500:] = 0
    elif case == "no_positions":
        positions = None
    return batch, positions, mask


def _run(forward, module, x, mask, grad):
    x = x.clone().requires_grad_(True)
    out = forward(module, x, conv_mask=mask)
    out.backward(grad)
    return out.detach(), x.grad


def test_the_kernel_is_the_reference(case, weight_dtype, act_dtype):
    torch.manual_seed(0)
    module = Inkling2LoopShortConvolution(HIDDEN, KERNEL, layer_idx=0, conv_idx=2).cuda().to(weight_dtype)
    module.conv1d.weight.requires_grad_(False)
    batch, positions, mask = _case_inputs(case)
    module.document_positions = positions
    x = (torch.randn(batch, SEQ, HIDDEN, device="cuda") * 3).to(act_dtype)
    grad = torch.randn(batch, SEQ, HIDDEN, device="cuda").to(act_dtype)
    fused, reference = _run(FUSED, module, x, mask, grad), _run(REFERENCE, module, x, mask, grad)
    tol = 1e-5 if (weight_dtype, act_dtype) == (torch.float32, torch.float32) else 2e-2
    for name, f, r in zip(("out", "dx"), fused, reference, strict=True):
        assert f.dtype == r.dtype, f"{name}: {f.dtype} vs {r.dtype}"
        rel = max_abs_rel_err(f.float(), r.float())
        assert rel < tol, f"{case} w={weight_dtype} x={act_dtype} {name} rel {rel:.2e}"


def test_the_fused_residual_sum_is_the_eager_one(addend_dtype, out_dtype):
    """A decoder layer sums the convolution's bf16 output with a residual in fp32 and casts the sum: the convolution
    handed the residual returns those bits, and hands both inputs the gradients the eager casts and sum would."""
    torch.manual_seed(0)
    module = Inkling2LoopShortConvolution(HIDDEN, KERNEL, layer_idx=0, conv_idx=2).cuda().to(torch.bfloat16)
    module.conv1d.weight.requires_grad_(False)
    module.document_positions = _packed_positions(SEQ, (5, 6, 8, 300, 301, 650))
    x = (torch.randn(1, SEQ, HIDDEN, device="cuda") * 3).bfloat16()
    addend = None if addend_dtype is None else (torch.randn(1, SEQ, HIDDEN, device="cuda") * 3).to(addend_dtype)
    grad = torch.randn(1, SEQ, HIDDEN, device="cuda").to(out_dtype)  # in fp32, off the bf16 grid

    def run(fused):
        inputs = [t.clone().requires_grad_() for t in (x, addend) if t is not None]
        if fused:
            out = FUSED(module, inputs[0], addend=(inputs[1:] or [None])[0], out_dtype=out_dtype)
        else:
            out = FUSED(module, inputs[0]).float()
            out = (out if addend is None else inputs[1].float() + out).to(out_dtype)
        out.backward(grad)
        return [out.detach(), *(t.grad for t in inputs)]

    for name, got, want in zip(("out", "dx", "daddend"), run(True), run(False), strict=False):
        assert got.dtype == want.dtype and torch.equal(got, want), f"{name} differs from the eager sum"


def test_the_packed_case_reaches_across_documents_without_the_cut():
    """The packed rows above put taps across document starts: the unmasked convolution differs from the reference."""
    torch.manual_seed(0)
    module = Inkling2LoopShortConvolution(HIDDEN, KERNEL, layer_idx=0, conv_idx=2).cuda()
    module.conv1d.weight.requires_grad_(False)
    x = torch.randn(1, SEQ, HIDDEN, device="cuda")
    module.document_positions = _packed_positions(SEQ, (5, 6, 8, 300, 301, 650))
    cut = FUSED(module, x)
    module.document_positions = None
    assert not torch.allclose(cut, FUSED(module, x), atol=1e-3)


def test_a_trained_weight_runs_the_modules_forward():
    module = Inkling2LoopShortConvolution(HIDDEN, KERNEL, layer_idx=0, conv_idx=2).cuda()
    module.document_positions = None
    x = torch.randn(1, 33, HIDDEN, device="cuda")
    out = FUSED(module, x)
    out.sum().backward()
    assert module.conv1d.weight.grad is not None and module.conv1d.weight.grad.abs().sum() > 0


def _dynamic_module(weight_dtype):
    module = Inkling2LoopDynamicShortConvolution(KV_HIDDEN, HIDDEN, KV_HEADS, KERNEL, layer_idx=0, conv_idx=0).cuda()
    torch.nn.init.normal_(module.static_weight, std=0.5)
    torch.nn.init.normal_(module.weight_proj.weight, std=0.02)
    return module.to(weight_dtype)


def _run_dynamic(forward, module, x, dynamic_input, mask, grad):
    module.zero_grad(set_to_none=True)
    x, dynamic_input = x.clone().requires_grad_(True), dynamic_input.clone().requires_grad_(True)
    out = forward(module, x, dynamic_input, conv_mask=mask)
    out.backward(grad)
    return out.detach(), x.grad, dynamic_input.grad, module.weight_proj.weight.grad


def test_the_dynamic_kernel_is_the_reference(case, weight_dtype, act_dtype):
    torch.manual_seed(0)
    module = _dynamic_module(weight_dtype)
    module.static_weight.requires_grad_(False)
    batch, positions, mask = _case_inputs(case)
    module.document_positions = positions
    x = (torch.randn(batch, SEQ, KV_HIDDEN, device="cuda") * 3).to(act_dtype)
    # The taps' projection reads the layer's hidden states at its own weight's dtype.
    dynamic_input = torch.randn(batch, SEQ, HIDDEN, device="cuda").to(weight_dtype)
    grad = torch.randn(batch, SEQ, KV_HIDDEN, device="cuda").to(act_dtype)
    fused = _run_dynamic(DYNAMIC_FUSED, module, x, dynamic_input, mask, grad)
    reference = _run_dynamic(DYNAMIC_REFERENCE, module, x, dynamic_input, mask, grad)
    tol = 1e-5 if (weight_dtype, act_dtype) == (torch.float32, torch.float32) else 2e-2
    for name, f, r in zip(("out", "dx", "ddynamic_input", "dweight_proj"), fused, reference, strict=True):
        assert f.dtype == r.dtype, f"{name}: {f.dtype} vs {r.dtype}"
        rel = max_abs_rel_err(f.float(), r.float())
        assert rel < tol, f"dynamic {case} w={weight_dtype} x={act_dtype} {name} rel {rel:.2e}"


def test_a_trained_static_weight_runs_the_dynamic_modules_forward():
    module = _dynamic_module(torch.float32)
    module.document_positions = None
    out = DYNAMIC_FUSED(
        module, torch.randn(1, 33, KV_HIDDEN, device="cuda"), torch.randn(1, 33, HIDDEN, device="cuda")
    )
    out.sum().backward()
    assert module.static_weight.grad is not None and module.static_weight.grad.abs().sum() > 0


@gpu_test_main(exact_world_size=1, prefix="short_convolution", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    assert UPSTREAM.__module__.startswith("transformers"), "the module's forward is already patched"
    assert DYNAMIC_UPSTREAM.__module__.startswith("transformers"), "the dynamic module's forward is already patched"
    dtypes = ((torch.float32, torch.float32), (torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16))
    for case in CASES:
        for weight_dtype, act_dtype in dtypes:
            record_check(
                checks,
                f"kernel_is_reference[{case}-w{weight_dtype}-x{act_dtype}]",
                lambda c=case, w=weight_dtype, a=act_dtype: test_the_kernel_is_the_reference(c, w, a),
            )
    record_check(
        checks, "packed_case_crosses_documents", test_the_packed_case_reaches_across_documents_without_the_cut
    )
    record_check(checks, "trained_weight_runs_module_forward", test_a_trained_weight_runs_the_modules_forward)
    for addend_dtype, out_dtype in (
        (None, torch.float32),
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
    ):
        record_check(
            checks,
            f"fused_residual_sum_is_eager[{addend_dtype}-{out_dtype}]",
            lambda a=addend_dtype, o=out_dtype: test_the_fused_residual_sum_is_the_eager_one(a, o),
        )
    for case in CASES:
        for weight_dtype, act_dtype in dtypes:
            record_check(
                checks,
                f"dynamic_kernel_is_reference[{case}-w{weight_dtype}-x{act_dtype}]",
                lambda c=case, w=weight_dtype, a=act_dtype: test_the_dynamic_kernel_is_the_reference(c, w, a),
            )
    record_check(
        checks,
        "trained_static_weight_runs_dynamic_module_forward",
        test_a_trained_static_weight_runs_the_dynamic_modules_forward,
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
