#!/usr/bin/env python
"""The fused head-vector L2 clip matches its eager reference, forward and the gradients of the input and the learned
scale, over rows on both sides of the threshold, at the q/k head width and the relative states' 16, with a token count
off the kernel's run of tokens, and with the scale frozen, where the backward reads the output it holds in the input's
place; the family patch installs it on Inkling 2's and Mini's clips, and its log-scaled clip is upstream's module."""

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.l2_clip import l2_clip, l2_clip_eager
from halo.models.families.inkling2 import (
    _l2_clip_forward,
    _log_scaled_l2_clip_forward,
    _scaled_l2_clip_forward,
    apply_inkling2_patches,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

HEADS, THRESHOLD = 6, 8.0
UPSTREAM_LOG_SCALED = inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip.forward
# The q/k head width, and the relative-position states' width, ``d_rel``.
HEAD_DIMS = (128, 16)
DTYPE_TOLS = ((torch.float32, 1e-4), (torch.bfloat16, 2e-2))


def _fwd_bwd(fn, x, scale, grad, frozen):
    x = x.clone().requires_grad_(True)
    scale = None if scale is None else scale.clone().requires_grad_(not frozen)
    out = fn(x, scale, THRESHOLD)
    out.backward(grad)
    return out.detach(), x.grad, None if scale is None else scale.grad


def test_the_kernel_is_the_eager_clip(with_scale, dtype, tol, head_dim, frozen=False):
    generator = torch.Generator(device="cuda").manual_seed(7)
    # Row norms spread from well under the threshold to well over it, so both branches of the clip run.
    x = torch.randn(3, 517, HEADS, head_dim, generator=generator, device="cuda")
    x = (x * torch.rand(3, 517, HEADS, 1, generator=generator, device="cuda") * 2 * (128 / head_dim) ** 0.5).to(dtype)
    scale = (torch.rand(HEADS, head_dim, generator=generator, device="cuda") + 0.5) if with_scale else None
    grad = torch.randn(x.shape, generator=generator, device="cuda").to(dtype)
    clipped = (
        (torch.linalg.vector_norm(x.float() * (1 if scale is None else scale), dim=-1) > THRESHOLD).float().mean()
    )
    assert 0.2 < clipped < 0.8, f"only {clipped:.0%} of rows are clipped; the input does not reach both branches"
    fused, eager = _fwd_bwd(l2_clip, x, scale, grad, frozen), _fwd_bwd(l2_clip_eager, x, scale, grad, frozen)
    for name, f, e in zip(("out", "dx", "dscale"), fused, eager, strict=True):
        if e is None:
            assert f is None, name
            continue
        assert f.dtype == e.dtype, f"{name}: {f.dtype} vs {e.dtype}"
        rel = max_abs_rel_err(f.float(), e.float())
        assert rel < tol, f"scale={with_scale} {dtype} {name} rel {rel:.2e}"


def test_the_log_scaled_clip_is_upstreams(dtype, tol, head_dim, frozen=False):
    """Positions on both sides of the log scale's floor: the fused forward against the module's own, which runs the
    clip, the casts and the scale as separate kernels."""
    config = inkling2_loop_modeling.Inkling2LoopTextConfig(log_scaling_n_floor=256)
    module = inkling2_loop_modeling.Inkling2LoopLogScaledL2Clip(config, HEADS, head_dim, THRESHOLD).cuda()
    generator = torch.Generator(device="cuda").manual_seed(7)
    with torch.no_grad():
        module.scale.copy_(torch.rand(HEADS, head_dim, generator=generator, device="cuda") + 0.5)
    module.scale.requires_grad_(not frozen)
    x = torch.randn(2, 517, HEADS, head_dim, generator=generator, device="cuda")
    x = (x * torch.rand(2, 517, HEADS, 1, generator=generator, device="cuda") * 2 * (128 / head_dim) ** 0.5).to(dtype)
    grad = torch.randn(x.shape, generator=generator, device="cuda").to(dtype)
    positions = torch.arange(517, device="cuda")[None]  # one row of positions for both rows of the batch
    assert positions.max() + 1 > 2 * config.log_scaling_n_floor, "no position is past the log scale's floor"

    def run(forward):
        module.zero_grad()
        inputs = x.clone().requires_grad_(True)
        out = forward(module, inputs, positions)
        out.backward(grad)
        return out.detach(), inputs.grad, None if frozen else module.scale.grad.clone()

    fused, upstream = run(_log_scaled_l2_clip_forward), run(UPSTREAM_LOG_SCALED)
    for name, f, u in zip(("out", "dx", "dscale"), fused, upstream, strict=True):
        if u is None:
            assert f is None, name
            continue
        assert f.dtype == u.dtype, f"{name}: {f.dtype} vs {u.dtype}"
        rel = max_abs_rel_err(f.float(), u.float())
        assert rel < tol, f"{dtype} dim={head_dim} {name} rel {rel:.2e}"


def test_a_frozen_scale_holds_no_input():
    """An input nothing else holds is freed by the forward's end under a frozen scale, whose backward reads the output;
    a scale that takes a gradient keeps it."""
    x = torch.randn(2, 4096, HEADS, 128, device="cuda").bfloat16().requires_grad_(True)
    scale = torch.rand(HEADS, 128, device="cuda") + 0.5
    size = x.numel() * x.element_size()

    def held(scale):
        before = torch.cuda.memory_allocated()
        out = l2_clip(x * 1, scale, THRESHOLD)
        return torch.cuda.memory_allocated() - before, out

    frozen, trained = held(scale)[0], held(scale.clone().requires_grad_(True))[0]
    assert frozen < 1.25 * size <= 2 * size <= trained, f"held {frozen} frozen and {trained} trained of {size}"


def test_the_patch_installs_the_kernel():
    apply_inkling2_patches()
    for modeling, prefix in ((inkling2_modeling, "Inkling2"), (inkling2_loop_modeling, "Inkling2Loop")):
        assert getattr(modeling, f"{prefix}L2Clip").forward is _l2_clip_forward, prefix
        assert getattr(modeling, f"{prefix}ScaledL2Clip").forward is _scaled_l2_clip_forward, prefix
        assert getattr(modeling, f"{prefix}LogScaledL2Clip").forward is _log_scaled_l2_clip_forward, prefix


@gpu_test_main(exact_world_size=1, prefix="l2_clip", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for head_dim in HEAD_DIMS:
        for with_scale in (True, False):
            for dtype, tol in DTYPE_TOLS:
                record_check(
                    checks,
                    f"kernel_is_eager[dim={head_dim}-scale={with_scale}-{dtype}]",
                    lambda s=with_scale, d=dtype, t=tol, h=head_dim: test_the_kernel_is_the_eager_clip(s, d, t, h),
                )
        for dtype, tol in DTYPE_TOLS:
            record_check(
                checks,
                f"kernel_is_eager[dim={head_dim}-frozen-{dtype}]",
                lambda d=dtype, t=tol, h=head_dim: test_the_kernel_is_the_eager_clip(True, d, t, h, frozen=True),
            )
    assert UPSTREAM_LOG_SCALED.__module__.startswith("transformers"), "the module's forward is already patched"
    for head_dim in HEAD_DIMS:
        for dtype, tol in DTYPE_TOLS:
            record_check(
                checks,
                f"log_scaled_is_upstream[dim={head_dim}-{dtype}]",
                lambda d=dtype, t=tol, h=head_dim: test_the_log_scaled_clip_is_upstreams(d, t, h),
            )
            record_check(
                checks,
                f"log_scaled_is_upstream[dim={head_dim}-frozen-{dtype}]",
                lambda d=dtype, t=tol, h=head_dim: test_the_log_scaled_clip_is_upstreams(d, t, h, frozen=True),
            )
    record_check(checks, "frozen_scale_holds_no_input", test_a_frozen_scale_holds_no_input)
    record_check(checks, "patch_installs_the_kernel", test_the_patch_installs_the_kernel)
    return {"checks": checks}


if __name__ == "__main__":
    run()
