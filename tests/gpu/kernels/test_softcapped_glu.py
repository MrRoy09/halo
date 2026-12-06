#!/usr/bin/env python
"""Inkling 2's fused softcapped SwiGLU matches the family's eager activation, forward and backward, over the halves of a
packed ``[gate | up]`` buffer as the EP layer hands them, and the Liger applier installs it on the activation class. Its
routed form sends the routing weights the gradient the combine would, alone and inside Inkling-2-Mini's EP layer."""

import importlib
import os
from types import SimpleNamespace
from unittest import mock

import torch
from transformers import AutoTokenizer

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.softcapped_glu import routed_softcapped_glu, softcapped_glu, softcapped_glu_eager
from halo.model_loading.liger import fused_modules
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules
from halo.model_loading.parallel.loader import load_distributed_model
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import QWEN3_0_6B
from tests.common.numerics import max_abs_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint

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


def test_the_routed_activation_sends_the_weights_their_gradient(dtype, tol):
    """Rows a linear map carries to a product with their weights: the routed activation, the product handed detached
    weights, gives both operands autograd's gradients through that product. A weight of zero takes none."""
    torch.manual_seed(0)
    gate_up = (torch.randn(333, 2 * WIDTH, device="cuda") * 3).to(dtype)
    down = (torch.randn(WIDTH, 256, device="cuda") / WIDTH**0.5).to(dtype)
    weights = (torch.rand(333, device="cuda") * 0.3 + 1e-3).to(dtype)
    weights[7] = 0
    grad = torch.randn(333, 256, device="cuda")

    def run(routed):
        rows, scale = gate_up.clone().requires_grad_(True), weights.clone().requires_grad_(True)
        if routed:
            out, applied = routed_softcapped_glu(rows, scale, 4.0, 25.0), scale.detach()
        else:
            out, applied = softcapped_glu(*rows.chunk(2, dim=-1), 4.0, 25.0), scale
        ((out @ down).float() * applied.float()[:, None]).backward(grad)
        return out.detach(), rows.grad, scale.grad

    (out, d_rows, d_weights), (want_out, want_rows, want_weights) = run(True), run(False)
    assert torch.equal(out, want_out) and d_rows.dtype == d_weights.dtype == dtype
    assert d_weights[7] == 0, "a weight of zero took a gradient"
    weighted = weights != 0
    rels = [max_abs_rel_err(d_rows, want_rows), max_abs_rel_err(d_weights[weighted], want_weights[weighted])]
    assert all(rel < tol for rel in rels), f"{dtype} rel d_rows/d_weights={rels}"


def test_the_ep_layer_takes_its_routing_gradient_from_the_activation(path):
    """An Inkling-2-Mini step under the installed activation: its EP layers hand the activation their routing weights,
    and every gradient is the one the combine's own routing gradient gives, within bf16 rounding."""
    model, _ = load_distributed_model(
        model_name_or_path=path,
        parallelism_config=ParallelismConfig(),
        dtype=torch.bfloat16,
        trust_remote_code=True,
        use_liger_kernel=True,
    )
    model.train()
    generator = torch.Generator(device="cuda").manual_seed(0)
    vocab = model.config.get_text_config().vocab_size
    input_ids = torch.randint(3, vocab, (2, 96), device="cuda", generator=generator)

    def grads():
        model.zero_grad(set_to_none=True)
        model(input_ids=input_ids, use_cache=False).logits.float().square().mean().backward()
        return {name: param.grad.float() for name, param in model.named_parameters() if param.grad is not None}

    # A captured step would replay the first path under the second's patch.
    with mock.patch.dict(os.environ, {"HALO_TRAINING_GRAPHS": "0"}):
        with mock.patch.object(
            fused_modules, "routed_softcapped_glu", wraps=fused_modules.routed_softcapped_glu
        ) as routed:
            got = grads()
            routed_calls = routed.call_count
            with mock.patch.object(EPInkling2MoELayer, "_routed_activation", return_value=None):
                want = grads()
    assert routed_calls and routed.call_count == routed_calls, f"{routed_calls} routed calls, then {routed.call_count}"
    assert got.keys() == want.keys() and any("mlp.gate" in name for name in got), sorted(got.keys() ^ want.keys())
    for name, grad in want.items():
        rel = ((got[name] - grad).norm() / grad.norm()).item()
        assert rel < 5e-2, f"{name}: rel {rel:.2e}"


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
    for dtype, tol in DTYPE_TOLS:
        record_check(
            checks,
            f"routed_weight_gradient[{dtype}]",
            lambda dtype=dtype, tol=tol: test_the_routed_activation_sends_the_weights_their_gradient(dtype, tol),
        )
    path = os.path.join(ctx.output_dir, "tiny_inkling2_loop")
    build_tiny_family_checkpoint(
        TINY_MOE_FAMILIES["inkling2_loop_text"], path, AutoTokenizer.from_pretrained(QWEN3_0_6B), seed=0
    )
    record_check(
        checks,
        "ep_layer_routing_gradient",
        lambda: test_the_ep_layer_takes_its_routing_gradient_from_the_activation(path),
    )
    return {"checks": checks}


if __name__ == "__main__":
    run()
