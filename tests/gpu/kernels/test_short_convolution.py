#!/usr/bin/env python
"""The fused short convolution matches the forward it replaces (Halo's, which stops each tap at a packed document's
start), output and input gradient, on one-document and packed rows, several rows, a padding mask, and fp32 and bf16
weights; and a trained weight keeps the module's own forward."""

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopShortConvolution

from halo.models.families.inkling2 import _fused_short_convolution_forward, _short_convolution_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

HIDDEN, KERNEL, SEQ = 2304, 4, 777
UPSTREAM = Inkling2LoopShortConvolution.forward
REFERENCE = _short_convolution_forward(UPSTREAM)
FUSED = _fused_short_convolution_forward(REFERENCE)


def _packed_positions(seq: int, starts: tuple[int, ...]) -> torch.Tensor:
    """``[1, seq]`` positions restarting at each of ``starts``, including documents shorter than the kernel."""
    positions, last = torch.empty(seq, dtype=torch.long), 0
    for start in (*starts, seq):
        positions[last:start] = torch.arange(start - last)
        last = start
    return positions[None].cuda()


def _run(forward, module, x, mask, grad):
    x = x.clone().requires_grad_(True)
    out = forward(module, x, conv_mask=mask)
    out.backward(grad)
    return out.detach(), x.grad


def test_the_kernel_is_the_reference(case, weight_dtype, act_dtype):
    torch.manual_seed(0)
    module = Inkling2LoopShortConvolution(HIDDEN, KERNEL, layer_idx=0, conv_idx=2).cuda().to(weight_dtype)
    module.conv1d.weight.requires_grad_(False)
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
    module.document_positions = positions
    x = (torch.randn(batch, SEQ, HIDDEN, device="cuda") * 3).to(act_dtype)
    grad = torch.randn(batch, SEQ, HIDDEN, device="cuda").to(act_dtype)
    fused, reference = _run(FUSED, module, x, mask, grad), _run(REFERENCE, module, x, mask, grad)
    tol = 1e-5 if (weight_dtype, act_dtype) == (torch.float32, torch.float32) else 2e-2
    for name, f, r in zip(("out", "dx"), fused, reference, strict=True):
        assert f.dtype == r.dtype, f"{name}: {f.dtype} vs {r.dtype}"
        rel = max_abs_rel_err(f.float(), r.float())
        assert rel < tol, f"{case} w={weight_dtype} x={act_dtype} {name} rel {rel:.2e}"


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


@gpu_test_main(exact_world_size=1, prefix="short_convolution", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    assert UPSTREAM.__module__.startswith("transformers"), "the module's forward is already patched"
    dtypes = ((torch.float32, torch.float32), (torch.float32, torch.bfloat16), (torch.bfloat16, torch.bfloat16))
    for case in ("one_document", "packed", "two_rows", "padding_mask", "no_positions"):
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
    return {"checks": checks}


if __name__ == "__main__":
    run()
