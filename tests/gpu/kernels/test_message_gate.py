#!/usr/bin/env python
"""Inkling-2-Mini's fused message gate and Inkling 2's fused attention output gate match the eager forwards they
replace, forward and every input and weight gradient, at the dtypes the decoder runs them in."""

from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopGatedOutputProjection,
    Inkling2LoopMessageGate,
)

from halo.kernels.message_gate import normed_pair, normed_pair_eager
from halo.models.families.inkling2 import _gated_output_projection_forward, _message_gate_forward
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

HIDDEN, RANK, HEADS, HEAD_DIM, EPS = 2304, 64, 8, 128, 1e-6


def _eager_message_gate(gate, hidden, message):
    """The forward the fused one replaces: upstream's, with the projections at their weights' dtypes."""
    hidden, message = hidden.float(), message.float()

    def norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)

    gate_hidden = torch.cat([norm(hidden), norm(message)], dim=-1)
    gate_hidden = gate.down_proj(gate_hidden.to(gate.down_proj.weight.dtype)).float()
    forget = torch.tanh(gate.forget_gate_proj(gate_hidden.to(gate.forget_gate_proj.weight.dtype)).float())
    gain = torch.tanh(gate.message_gate_proj(gate_hidden.to(gate.message_gate_proj.weight.dtype)).float())
    return (1 - forget) * hidden + gain * message


def _eager_output_projection(proj, attn_output, hidden):
    gate = torch.sigmoid(proj.gate_proj(hidden).float())
    return proj.linear((attn_output.float() * gate).to(attn_output.dtype))


def _grads(module, forward, inputs, grad):
    module.zero_grad(set_to_none=True)
    inputs = [t.clone().requires_grad_(True) for t in inputs]
    out = forward(module, *inputs)
    out.backward(grad.to(out.dtype))
    return [out.detach()] + [t.grad for t in inputs] + [p.grad for p in module.parameters()]


def _compare(module, fused, eager, inputs, grad, tol, label):
    got, want = _grads(module, fused, inputs, grad), _grads(module, eager, inputs, grad)
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        assert g.dtype == w.dtype, f"{label} tensor {i}: {g.dtype} vs {w.dtype}"
        rel = max_abs_rel_err(g.float(), w.float())
        assert rel < tol, f"{label} tensor {i} rel {rel:.2e}"


def _message_gate(weight_dtype):
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN, loop_gate_rank=RANK, rms_norm_eps=EPS)
    gate = Inkling2LoopMessageGate(config).cuda()
    # The run casts the down projection to the run dtype and keeps or casts the two fp32-pinned gate projections.
    gate.down_proj.to(torch.bfloat16)
    gate.forget_gate_proj.to(weight_dtype)
    gate.message_gate_proj.to(weight_dtype)
    for proj in (gate.forget_gate_proj, gate.message_gate_proj):
        torch.nn.init.normal_(proj.weight, std=0.3)  # logits wide enough to saturate the tanh
    return gate


def test_the_message_gate_is_the_eager_one(weight_dtype, tol):
    gate = _message_gate(weight_dtype)
    hidden = torch.randn(3, 401, HIDDEN, device="cuda")
    message = torch.randn(3, 401, HIDDEN, device="cuda") * 5
    grad = torch.randn(3, 401, HIDDEN, device="cuda")
    _compare(gate, _message_gate_forward, _eager_message_gate, [hidden, message], grad, tol, f"gate {weight_dtype}")


def test_the_normed_pair_is_the_eager_one():
    """Directly in fp32: through the gate, the norm's backward is a few percent of the hidden gradient's peak."""
    torch.manual_seed(0)
    hidden, message = (torch.randn(3, 401, HIDDEN, device="cuda") * 3 for _ in range(2))
    grad = torch.randn(3, 401, 2 * HIDDEN, device="cuda")
    results = []
    for forward in (lambda *a: normed_pair(*a)[0], normed_pair_eager):
        inputs = [t.clone().requires_grad_(True) for t in (hidden, message)]
        out = forward(*inputs, EPS, torch.float32)
        out.backward(grad)
        results.append([out.detach(), *(t.grad for t in inputs)])
    for name, got, want in zip(("out", "dhidden", "dmessage"), *results, strict=True):
        rel = max_abs_rel_err(got, want)
        assert rel < 1e-4, f"normed pair {name} rel {rel:.2e}"


def test_the_normed_pair_carries_the_gradients_of_its_inputs(readers):
    """A reader of the inputs the pair hands back sends its gradient through the pair's backward: with both read, with
    one, and with the pair's own output unread, each input's gradient is the sum of what reached it."""
    torch.manual_seed(0)
    hidden, message = (torch.randn(3, 401, HIDDEN, device="cuda") * 3 for _ in range(2))
    weights = [torch.randn(3, 401, width, device="cuda") for width in (2 * HIDDEN, HIDDEN, HIDDEN)]
    results = []
    for carried in (True, False):
        inputs = [t.clone().requires_grad_(True) for t in (hidden, message)]
        outputs = list(normed_pair(*inputs, EPS, torch.float32))
        if not carried:
            outputs[1:] = inputs
        sum((o * w).sum() for o, w, read in zip(outputs, weights, readers, strict=True) if read).backward()
        results.append([t.grad for t in inputs])
    for name, got, want in zip(("dhidden", "dmessage"), *results, strict=True):
        assert (got is None) == (want is None), name
        if want is not None:
            rel = max_abs_rel_err(got, want)
            assert rel < 1e-4, f"normed pair read {readers} {name} rel {rel:.2e}"


def test_a_message_unbound_from_the_stack_is_read_in_place():
    """The decoder's messages are ``unbind(-2)`` views of one ``[..., 4, hidden]`` stack, rows 4 * hidden apart."""
    gate = _message_gate(torch.float32)
    hidden = torch.randn(3, 401, HIDDEN, device="cuda")
    messages = torch.randn(3, 401, 4, HIDDEN, device="cuda") * 5
    grad = torch.randn(3, 401, HIDDEN, device="cuda")
    results = []
    for forward in (_message_gate_forward, _eager_message_gate):
        h, stack = hidden.clone().requires_grad_(True), messages.clone().requires_grad_(True)
        out = forward(gate, h, stack.unbind(-2)[2])
        out.backward(grad)
        results.append((out.detach(), h.grad, stack.grad))
    for name, g, w in zip(("out", "dhidden", "dmessages"), *results, strict=True):
        rel = max_abs_rel_err(g, w)
        assert rel < 2e-2, f"{name} rel {rel:.2e}"


def test_the_output_projection_is_the_eager_one():
    torch.manual_seed(0)
    config = SimpleNamespace(hidden_size=HIDDEN)
    proj = Inkling2LoopGatedOutputProjection(config, HEADS, HEAD_DIM).cuda().to(torch.bfloat16)
    torch.nn.init.normal_(proj.gate_proj.weight, std=0.1)
    attn_output = torch.randn(3, 401, HEADS * HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(3, 401, HIDDEN, device="cuda", dtype=torch.bfloat16)
    grad = torch.randn(3, 401, HIDDEN, device="cuda")
    _compare(
        proj, _gated_output_projection_forward, _eager_output_projection, [attn_output, hidden], grad, 2e-2, "o_proj"
    )


@gpu_test_main(exact_world_size=1, prefix="message_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for weight_dtype, tol in ((torch.float32, 2e-2), (torch.bfloat16, 2e-2)):
        record_check(
            checks,
            f"message_gate_is_eager[{weight_dtype}]",
            lambda d=weight_dtype, t=tol: test_the_message_gate_is_the_eager_one(d, t),
        )
    record_check(checks, "normed_pair_is_eager", test_the_normed_pair_is_the_eager_one)
    for readers in ((True, True, True), (True, True, False), (False, True, True)):
        record_check(
            checks,
            f"normed_pair_carries_input_gradients[{readers}]",
            lambda r=readers: test_the_normed_pair_carries_the_gradients_of_its_inputs(r),
        )
    record_check(checks, "strided_message_in_place", test_a_message_unbound_from_the_stack_is_read_in_place)
    record_check(checks, "output_projection_is_eager", test_the_output_projection_is_the_eager_one)
    return {"checks": checks}


if __name__ == "__main__":
    run()
