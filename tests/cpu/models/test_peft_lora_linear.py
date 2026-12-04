"""``patch_peft_lora_linear_forward``: a vanilla LoRA linear runs fused and matches PEFT's own forward, output and the
gradients of the input and both adapter matrices, and every call the fused path does not reproduce runs PEFT's."""

from unittest import mock

import peft
import pytest
import torch
from peft.tuners.lora.layer import Linear

from halo.models import peft_adapters

IN, OUT, RANK = 32, 24, 4


def _model(lora_alpha: int = 12, **config) -> peft.PeftModel:
    """Scaling 3 by default, which bf16 or fp32 does not multiply exactly, so a missed or doubled scale shows."""
    torch.manual_seed(0)
    lora = peft.LoraConfig(r=RANK, lora_alpha=lora_alpha, target_modules=["0"], **config)
    model = peft.get_peft_model(torch.nn.Sequential(torch.nn.Linear(IN, OUT)), lora)
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter)  # PEFT starts B at zero, which hides the adapter's term
    return model


def _step(model, x: torch.Tensor) -> list[torch.Tensor]:
    x = x.detach().clone().requires_grad_()
    out = model(x)
    out.backward(torch.linspace(-1, 1, out.numel()).view_as(out).to(out.dtype))
    grads = [p.grad for _, p in sorted(model.named_parameters()) if p.grad is not None]
    model.zero_grad(set_to_none=True)
    return [out.detach(), x.grad, *grads]


def _fused_and_stock(model, x) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
    peft_adapters.patch_peft_lora_linear_forward()
    with mock.patch.object(peft_adapters, "lora_linear", wraps=peft_adapters.lora_linear) as fused:
        got = _step(model, x)
    with mock.patch.object(Linear, "forward", Linear.forward.__wrapped__):
        want = _step(model, x)
    return got, want, fused.call_count


@pytest.mark.parametrize("shape", [(5, IN), (2, 3, IN)])
def test_vanilla_lora_runs_fused_and_matches_peft(shape):
    model = _model()
    got, want, calls = _fused_and_stock(model, torch.randn(*shape))
    assert calls == 1
    assert len(got) == len(want) == 4  # output, input, lora_A and lora_B gradients
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, rtol=1e-5, atol=1e-5)


def _two_adapters(model):
    model.add_adapter("other", peft.LoraConfig(r=RANK, target_modules=["0"]))
    model.base_model.set_adapter(["default", "other"])


# Each case leaves PEFT's forward in charge: a fused call would compute something PEFT does not.
_STOCK_CASES = {
    "dropout": ({"lora_dropout": 0.1}, lambda m: m.eval()),
    "dora": ({"use_dora": True}, None),
    "adapter_bias": ({"lora_bias": True}, None),
    "merged": ({}, lambda m: m.merge_adapter()),
    "trained_base": ({}, lambda m: m.base_model.model[0].base_layer.weight.requires_grad_()),
    "hooked_base": ({}, lambda m: m.base_model.model[0].base_layer.register_forward_hook(lambda *a: None)),
    "two_adapters": ({}, _two_adapters),
}


@pytest.mark.parametrize("case", sorted(_STOCK_CASES))
def test_calls_the_fused_path_cannot_reproduce_run_peft(case):
    config, prepare = _STOCK_CASES[case]
    model = _model(**config)
    if prepare is not None:
        prepare(model)
    got, want, calls = _fused_and_stock(model, torch.randn(5, IN))
    assert calls == 0, f"{case} ran fused"
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, rtol=0, atol=0)


def test_a_disabled_adapter_or_an_upcast_one_runs_peft():
    model = _model()
    peft_adapters.patch_peft_lora_linear_forward()
    with mock.patch.object(peft_adapters, "lora_linear", wraps=peft_adapters.lora_linear) as fused:
        with model.disable_adapter():
            model(torch.randn(5, IN))
        model.base_model.model[0].base_layer.to(torch.bfloat16)  # fp32 adapters over a bf16 base, PEFT's default
        model(torch.randn(5, IN, dtype=torch.bfloat16))
    assert fused.call_count == 0


def test_the_patch_is_idempotent():
    peft_adapters.patch_peft_lora_linear_forward()
    patched = Linear.forward
    peft_adapters.patch_peft_lora_linear_forward()
    assert Linear.forward is patched and Linear.forward.__wrapped__ is not patched


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
