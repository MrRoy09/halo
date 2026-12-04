#!/usr/bin/env python
"""The fused Inkling 2 attention matches a dense fp32 reference of the same math (the compact relative bias, the sink
logit, the first-key bound of a document or a sliding window, padding keys), output and the gradients of the query,
keys, values, bias and sinks: full and sliding rows, packed documents, scores past the bias's extent, a batch."""

import torch

from halo.kernels.relative_attention import relative_attention
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import max_abs_rel_err

HEADS, KV_HEADS, HEAD_DIM = 6, 2, 128


def _first_keys(position_ids, window):
    index = torch.arange(position_ids.shape[-1], device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first.to(torch.int32)


def _reference(query, key, value, bias, sinks, first, valid, scale):
    batch, heads, length, _ = query.shape
    group = heads // key.shape[1]
    key, value = key.float().repeat_interleave(group, 1), value.float().repeat_interleave(group, 1)
    scores = query.float() @ key.transpose(-1, -2) * scale
    index = torch.arange(length, device=query.device)
    distance = index[:, None] - index[None, :]
    extent = bias.shape[-1]
    dense = bias.float().gather(-1, distance.clamp(0, extent - 1).expand(batch, heads, -1, -1))
    scores = scores + torch.where((distance >= 0) & (distance < extent), dense, 0.0)
    keep = (distance >= 0) & (index[None, None, :] >= first[:, :, None]) & (valid[:, None, :] > 0)
    scores = scores.masked_fill(~keep[:, None], float("-inf"))
    scores = torch.cat([scores, sinks.float()], dim=-1)
    probs = scores.softmax(-1)[..., :-1]
    return (probs @ value).transpose(1, 2).to(query.dtype)


def _run(fn, inputs, grad, valid):
    inputs = [t.detach().clone().requires_grad_(t.is_floating_point()) for t in inputs]
    out = fn(*inputs[:6], valid, HEAD_DIM**-0.5)
    out.backward(grad)
    return [out.detach()] + [t.grad for t in inputs[:5]]


def test_the_kernel_is_the_reference(case):
    torch.manual_seed(0)
    batch, length, extent, window = 1, 777, 256, None
    position_ids = torch.arange(length)[None]
    if case == "sliding":
        window = extent = 200
    elif case == "packed":
        position_ids = torch.cat([torch.arange(5), torch.arange(300), torch.arange(length - 305)])[None]
    elif case in ("batch_padding", "projection_layout"):
        batch = 2
        position_ids = position_ids.expand(2, -1)
    elif case == "short":
        length, position_ids = 70, torch.arange(70)[None]
    position_ids = position_ids.cuda()
    first = _first_keys(position_ids, window).expand(batch, -1).contiguous()
    valid = torch.ones(batch, length, dtype=torch.int32, device="cuda")
    if case == "batch_padding":
        valid[1, 600:] = 0

    def rand(*shape, scale=1.0):
        return (torch.randn(*shape, device="cuda") * scale).to(torch.bfloat16)

    if case == "projection_layout":  # the transposed [batch, length, heads, dim] views the layers hand over
        query, key, value = (rand(batch, length, h, HEAD_DIM).transpose(1, 2) for h in (HEADS, KV_HEADS, KV_HEADS))
    else:
        query, key, value = (
            rand(batch, HEADS, length, HEAD_DIM),
            rand(batch, KV_HEADS, length, HEAD_DIM),
            rand(batch, KV_HEADS, length, HEAD_DIM),
        )
    # Laid out as the relative-logits patch emits it: [batch, q_len, heads, extent] seen as [batch, heads, ...].
    bias = rand(batch, length, HEADS, extent, scale=2.0).transpose(1, 2)
    sinks = rand(batch, HEADS, length, 1, scale=2.0)
    grad = rand(batch, length, HEADS, HEAD_DIM)
    inputs = [query, key, value, bias, sinks, first, valid]
    # The kernel takes None for a batch without padding, which selects its padding-free variant.
    got = _run(relative_attention, inputs, grad, valid if case == "batch_padding" else None)
    want = _run(_reference, inputs, grad, valid)
    for name, g, w in zip(("out", "dq", "dk", "dv", "dbias", "dsinks"), got, want, strict=True):
        assert g.shape == w.shape and g.dtype == w.dtype, f"{case} {name}: {g.shape}/{g.dtype} vs {w.shape}/{w.dtype}"
        rel = max_abs_rel_err(g.float(), w.float())
        assert rel < 2e-2, f"{case} {name} rel {rel:.2e}"
    if case in ("full", "packed"):
        assert bias.shape[-1] < length, "the case reaches no score past the bias's extent"


@gpu_test_main(exact_world_size=1, prefix="relative_attention", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for case in ("full", "sliding", "packed", "batch_padding", "projection_layout", "short"):
        record_check(checks, f"kernel_is_reference[{case}]", lambda c=case: test_the_kernel_is_the_reference(c))
    return {"checks": checks}


if __name__ == "__main__":
    run()
