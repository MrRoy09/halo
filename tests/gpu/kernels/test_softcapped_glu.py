#!/usr/bin/env python
"""Inkling 2's fused softcapped SwiGLU matches the family's eager activation, forward and backward, over the halves of a
packed ``[gate | up]`` buffer as the EP layer hands them, and the Liger applier installs it on the activation class."""

import importlib
from types import SimpleNamespace

import torch

from halo.kernels.softcapped_glu import softcapped_glu, softcapped_glu_eager
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

WIDTH = 1152
DTYPE_TOLS = ((torch.float32, 1e-4), (torch.bfloat16, 2e-2))
SPECS = [spec for spec in LIGER_FAMILY_SPECS if spec.softcapped_glu]


def _eager_and_fused(spec):
    """The family's eager activation and the applier's swap of it, built at caps the inputs saturate."""
    module = importlib.import_module(spec.modeling_module)
    (name,) = spec.softcapped_glu
    staged = SimpleNamespace(__name__=module.__name__, **{name: getattr(module, name)})
    apply_fused_modules(staged, spec, {"swiglu": True})
    config = SimpleNamespace(mlp_gate_softcap=4.0, mlp_up_softcap=25.0)
    eager, fused = getattr(module, name)(config), getattr(staged, name)(config)
    assert type(fused) is not type(eager), f"{name}: the applier installed no fused activation"
    return eager, fused


def _fwd_bwd(fn, gate_up):
    gate_up = gate_up.clone().requires_grad_(True)
    out = fn(*gate_up.chunk(2, dim=-1))
    out.float().pow(2).sum().backward()
    return out.detach(), gate_up.grad


def test_the_installed_activation_is_the_eager_one(spec, dtype, tol):
    eager, fused = _eager_and_fused(spec)
    for n in (1, 333, 4096):
        generator = torch.Generator(device="cuda").manual_seed(n)
        gate_up = (torch.randn(n, 2 * WIDTH, generator=generator, device="cuda") * 30).to(dtype)
        (out_e, grad_e), (out_f, grad_f) = _fwd_bwd(eager, gate_up), _fwd_bwd(fused, gate_up)
        assert out_f.dtype == out_e.dtype == dtype and grad_f.dtype == dtype
        rels = [max_abs_rel_err(out_f, out_e), max_abs_rel_err(grad_f, grad_e)]
        assert all(rel < tol for rel in rels), f"{spec.model_types[0]} n={n} {dtype} rel fwd/grad={rels}"


def test_the_caps_are_not_swapped():
    """At unequal caps a kernel that read them the other way round is far off."""
    gate_up = torch.randn(64, 2 * WIDTH, device="cuda") * 30
    gate, up = gate_up.chunk(2, dim=-1)
    assert max_abs_rel_err(softcapped_glu(gate, up, 4.0, 25.0), softcapped_glu(gate, up, 25.0, 4.0)) > 0.1


def test_a_width_off_the_column_block_is_the_eager_one():
    """At 1000 columns the last column block is partly masked off."""
    gate_up = torch.randn(333, 2000, device="cuda") * 30
    gate, up = gate_up.chunk(2, dim=-1)
    rel = max_abs_rel_err(softcapped_glu(gate, up, 4.0, 25.0), softcapped_glu_eager(gate, up, 4.0, 25.0))
    assert rel < 1e-4, f"rel {rel:.2e}"


def test_the_halves_of_one_tensor_take_one_gradient():
    """``chunk``'s two halves run packed and match two separate tensors; a half cut from the graph, or one a hook
    watches, runs unpacked, so the cut and the hook hold."""
    torch.manual_seed(0)
    gate_up = (torch.randn(333, 2 * WIDTH, device="cuda") * 30).bfloat16()
    grad = torch.randn(333, WIDTH, device="cuda").bfloat16()

    def run(split):
        leaf = gate_up.clone().requires_grad_(True)
        out = softcapped_glu(*split(leaf), 4.0, 25.0)
        out.backward(grad)
        return out, leaf.grad

    def cut(leaf):
        gate, up = leaf.chunk(2, dim=-1)
        return gate.detach(), up

    def hooked(leaf):
        gate, up = leaf.chunk(2, dim=-1)
        gate.register_hook(lambda g: g * 0)
        return gate, up

    packed, packed_grad = run(lambda leaf: leaf.chunk(2, dim=-1))
    apart, apart_grad = run(lambda leaf: (leaf[:, :WIDTH].clone(), leaf[:, WIDTH:].clone()))
    assert "Packed" in type(packed.grad_fn).__name__ and "Packed" not in type(apart.grad_fn).__name__
    assert torch.equal(packed, apart) and torch.equal(packed_grad, apart_grad)
    for split in (cut, hooked):
        out, leaf_grad = run(split)
        assert "Packed" not in type(out.grad_fn).__name__
        assert torch.equal(out, apart) and torch.equal(leaf_grad[:, WIDTH:], apart_grad[:, WIDTH:])
        assert leaf_grad[:, :WIDTH].abs().max() == 0, "a gate cut from the graph or zeroed by its hook took a gradient"
    with torch.no_grad():
        assert torch.equal(softcapped_glu(*gate_up.chunk(2, dim=-1), 4.0, 25.0), apart)


@gpu_test_main(exact_world_size=1, prefix="softcapped_glu", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    assert SPECS, "no Liger family spec declares a softcapped GLU"
    for spec in SPECS:
        for dtype, tol in DTYPE_TOLS:
            record_check(
                checks,
                f"installed_activation_is_eager[{spec.model_types[0]}-{dtype}]",
                lambda spec=spec, dtype=dtype, tol=tol: test_the_installed_activation_is_the_eager_one(
                    spec, dtype, tol
                ),
            )
    record_check(checks, "caps_are_not_swapped", test_the_caps_are_not_swapped)
    record_check(checks, "halves_of_one_tensor_take_one_gradient", test_the_halves_of_one_tensor_take_one_gradient)
    record_check(checks, "width_off_the_column_block", test_a_width_off_the_column_block_is_the_eager_one)
    return {"checks": checks}


if __name__ == "__main__":
    run()
