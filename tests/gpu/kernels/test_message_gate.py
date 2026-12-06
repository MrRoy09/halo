#!/usr/bin/env python
"""Inkling-2-Mini's fused message gate and Inkling 2's fused attention output gate match the eager forwards they
replace, forward and every input and weight gradient, at the dtypes the decoder runs them in."""

from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopGatedOutputProjection,
    Inkling2LoopMessageGate,
    Inkling2LoopRMSNorm,
)

from halo.kernels.message_gate import normed_pair, normed_pair_eager, sigmoid_gate
from halo.kernels.rms_norm import OUTPUT_DTYPE_ATTR, narrowed_rms_norm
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
    return [out.detach()] + [t.grad for t in inputs] + [p.grad for p in module.parameters() if p.requires_grad]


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


class _LayerNorm(Inkling2LoopRMSNorm):
    """A decoder layer's weighted norm as the gate meets it: upstream's class as the toolkit runs it, fp32 and told
    to write bf16."""

    native_rms_casting_mode = "gemma"

    def __init__(self, trained: bool):
        super().__init__(HIDDEN, eps=EPS)
        self.weight = torch.nn.Parameter(torch.randn(HIDDEN, device="cuda") * 0.5 + 1, requires_grad=trained)
        setattr(self, OUTPUT_DTYPE_ATTR, torch.bfloat16)

    def forward(self, hidden):
        return narrowed_rms_norm(hidden, self.weight, self.variance_epsilon, torch.bfloat16)


def test_the_gate_handed_its_norm_is_the_norm_of_the_gate(trained_norm, frozen_gate=False):
    """The combine and a frozen norm as one kernel against the norm of the gate's output, and a trained norm, which
    the kernel does not cover, still taking its gradient. A frozen gate's two projections run as one, and its
    backward makes their logits again."""
    gate = _message_gate(torch.bfloat16).requires_grad_(not frozen_gate)
    norm = _LayerNorm(trained_norm)
    if trained_norm:
        gate.layer_norm = norm  # among the gate's parameters, so the comparison reads its weight's gradient
    hidden = torch.randn(3, 401, HIDDEN, device="cuda")
    messages = torch.randn(3, 401, 4, HIDDEN, device="cuda") * 5
    grad = torch.randn(3, 401, HIDDEN, device="cuda").bfloat16()

    def handed(gate, hidden, messages):
        return _message_gate_forward(gate, hidden, messages.unbind(-2)[1], norm=norm)

    def separate(gate, hidden, messages):
        return norm(_message_gate_forward(gate, hidden, messages.unbind(-2)[1]))

    label = f"normed gate trained={trained_norm} frozen={frozen_gate}"
    _compare(gate, handed, separate, [hidden, messages], grad, 2e-2, label)
    assert (norm.weight.grad is not None) == trained_norm


def test_a_frozen_gate_handed_its_norm_holds_its_projection_input_alone():
    """The backwards of the gate read the normed pair its projections were handed, so a hidden state and a message
    stack nothing else holds are freed by the forward's end, and a frozen gate's makes its logits again."""
    gate, norm = _message_gate(torch.bfloat16).requires_grad_(False), _LayerNorm(False)
    hidden = torch.randn(2, 4096, HIDDEN, device="cuda", requires_grad=True)
    messages = torch.randn(2, 4096, 4, HIDDEN, device="cuda", requires_grad=True)
    before = torch.cuda.memory_allocated()
    out = _message_gate_forward(gate, hidden * 1, (messages * 1).unbind(-2)[1], norm=norm)
    held, size = torch.cuda.memory_allocated() - before, out.numel() * out.element_size()
    # The bf16 output and the pair, twice its size: the logits are 2, the fp32 inputs 2 and 8 times its size.
    assert held < 3.5 * size, f"the gate holds {held} bytes past its forward, its output being {size}"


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
        outputs = list(normed_pair(*inputs, EPS, torch.float32)[:3])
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


def test_the_output_gate_holds_no_attention_output():
    """The gate's backward reads its output, which the projection after it holds: an attention output nothing else
    holds is freed by the forward's end."""
    attn = torch.randn(2, 4096, HEADS * HEAD_DIM, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    logits = torch.randn_like(attn)
    before = torch.cuda.memory_allocated()
    out = sigmoid_gate(attn * 1, logits)
    held, size = torch.cuda.memory_allocated() - before, out.numel() * out.element_size()
    assert held < 1.25 * size, f"the gate holds {held} bytes past its forward, its output being {size}"


@gpu_test_main(exact_world_size=1, prefix="message_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for weight_dtype, tol in ((torch.float32, 2e-2), (torch.bfloat16, 2e-2)):
        record_check(
            checks,
            f"message_gate_is_eager[{weight_dtype}]",
            lambda d=weight_dtype, t=tol: test_the_message_gate_is_the_eager_one(d, t),
        )
    for trained_norm in (False, True):
        record_check(
            checks,
            f"gate_handed_its_norm[trained={trained_norm}]",
            lambda t=trained_norm: test_the_gate_handed_its_norm_is_the_norm_of_the_gate(t),
        )
    record_check(
        checks,
        "gate_handed_its_norm[frozen gate]",
        lambda: test_the_gate_handed_its_norm_is_the_norm_of_the_gate(False, frozen_gate=True),
    )
    record_check(
        checks,
        "frozen_gate_holds_its_projection_input_alone",
        test_a_frozen_gate_handed_its_norm_holds_its_projection_input_alone,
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
    record_check(checks, "output_gate_holds_no_attention_output", test_the_output_gate_holds_no_attention_output)
    return {"checks": checks}


if __name__ == "__main__":
    run()
