#!/usr/bin/env python
"""The fused head-vector L2 clip matches its eager reference, forward and the gradients of the input and the learned
scale, over rows on both sides of the threshold; the family patch installs it on Inkling 2's and Mini's clips."""

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.l2_clip import l2_clip, l2_clip_eager
from halo.models.families.inkling2 import _l2_clip_forward, _scaled_l2_clip_forward, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

HEADS, HEAD_DIM, THRESHOLD = 6, 128, 8.0
DTYPE_TOLS = ((torch.float32, 1e-4), (torch.bfloat16, 2e-2))


def _fwd_bwd(fn, x, scale, grad):
    x = x.clone().requires_grad_(True)
    scale = None if scale is None else scale.clone().requires_grad_(True)
    out = fn(x, scale, THRESHOLD)
    out.backward(grad)
    return out.detach(), x.grad, None if scale is None else scale.grad


def test_the_kernel_is_the_eager_clip(with_scale, dtype, tol):
    generator = torch.Generator(device="cuda").manual_seed(7)
    # Row norms spread from well under the threshold to well over it, so both branches of the clip run.
    x = torch.randn(3, 517, HEADS, HEAD_DIM, generator=generator, device="cuda")
    x = (x * torch.rand(3, 517, HEADS, 1, generator=generator, device="cuda") * 2).to(dtype)
    scale = (torch.rand(HEADS, HEAD_DIM, generator=generator, device="cuda") + 0.5) if with_scale else None
    grad = torch.randn(x.shape, generator=generator, device="cuda").to(dtype)
    clipped = (
        (torch.linalg.vector_norm(x.float() * (1 if scale is None else scale), dim=-1) > THRESHOLD).float().mean()
    )
    assert 0.2 < clipped < 0.8, f"only {clipped:.0%} of rows are clipped; the input does not reach both branches"
    fused, eager = _fwd_bwd(l2_clip, x, scale, grad), _fwd_bwd(l2_clip_eager, x, scale, grad)
    for name, f, e in zip(("out", "dx", "dscale"), fused, eager, strict=True):
        if e is None:
            assert f is None, name
            continue
        assert f.dtype == e.dtype, f"{name}: {f.dtype} vs {e.dtype}"
        rel = max_abs_rel_err(f.float(), e.float())
        assert rel < tol, f"scale={with_scale} {dtype} {name} rel {rel:.2e}"


def test_the_patch_installs_the_kernel():
    apply_inkling2_patches()
    for modeling, prefix in ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop")):
        assert getattr(modeling, f"{prefix}L2Clip").forward is _l2_clip_forward, prefix
        assert getattr(modeling, f"{prefix}ScaledL2Clip").forward is _scaled_l2_clip_forward, prefix


@gpu_test_main(exact_world_size=1, prefix="l2_clip", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for with_scale in (True, False):
        for dtype, tol in DTYPE_TOLS:
            record_check(
                checks,
                f"kernel_is_eager[scale={with_scale}-{dtype}]",
                lambda s=with_scale, d=dtype, t=tol: test_the_kernel_is_the_eager_clip(s, d, t),
            )
    record_check(checks, "patch_installs_the_kernel", test_the_patch_installs_the_kernel)
    return {"checks": checks}


if __name__ == "__main__":
    run()
