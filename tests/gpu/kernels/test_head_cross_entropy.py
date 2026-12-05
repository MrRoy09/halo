#!/usr/bin/env python
"""The chunked head loss equals the unfused one, ``cross_entropy(softcap(head(hidden)))`` summed: the loss, the hidden
states' and the weight's gradients under a scaled loss and each supervised row's argmax, at a chunk that does not
divide the rows and a vocabulary off a multiple of 8, and it holds no plane the size of the logits. A tiny
Inkling-2-Mini forward told to skip the logits returns the unfused forward's loss, gradients and token accuracy without
them, over a frozen head and a trained one."""

import os
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.head_cross_entropy import head_cross_entropy
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models.families import inkling2
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import QWEN3_0_6B
from tests.common.numerics import max_abs_rel_err
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint

ROWS, HIDDEN, CAP = 700, 256, 30.0


def _unfused(hidden, weight, targets, cap):
    logits = F.linear(hidden, weight).float()
    logits = logits if cap is None else torch.tanh(logits / cap) * cap
    return F.cross_entropy(logits, targets, ignore_index=LABEL_IGNORE_INDEX, reduction="sum"), logits.argmax(-1)


def test_the_chunked_loss_is_the_unfused_one(vocab: int, cap: float | None, trained_head: bool) -> None:
    torch.manual_seed(0)
    # Logits wide enough that the softcap saturates on some and stays linear on others.
    hidden = torch.randn(ROWS, HIDDEN, device="cuda", dtype=torch.bfloat16) * 3
    weight = torch.randn(vocab, HIDDEN, device="cuda", dtype=torch.bfloat16) * 0.3
    targets = torch.randint(0, vocab, (ROWS,), device="cuda")
    targets[::7] = LABEL_IGNORE_INDEX
    supervised = targets != LABEL_IGNORE_INDEX

    got_h, want_h = hidden.clone().requires_grad_(), hidden.clone().requires_grad_()
    got_w, want_w = weight.clone().requires_grad_(trained_head), weight.clone().requires_grad_(trained_head)
    got, predicted = head_cross_entropy(got_h, got_w, targets, cap, chunk_rows=128)
    want, argmax = _unfused(want_h, want_w, targets, cap)
    (got * 0.25).backward()
    (want * 0.25).backward()
    assert got.dtype == torch.float32 and abs(got - want) < 1e-4 * want.abs(), f"loss {got.item()} vs {want.item()}"
    assert got_h.grad[~supervised].abs().max() == 0, "an ignored row received a gradient"
    rel = max_abs_rel_err(got_h.grad.float(), want_h.grad.float())
    assert rel < 2e-2, f"vocab {vocab} cap {cap} dhidden rel {rel:.2e}"
    assert (got_w.grad is None) == (not trained_head), "the head's gradient does not follow its requires_grad"
    if trained_head:
        assert got_w.grad.dtype == weight.dtype and got_w.grad.shape == weight.shape
        rel = max_abs_rel_err(got_w.grad.float(), want_w.grad.float())
        assert rel < 2e-2, f"vocab {vocab} cap {cap} dweight rel {rel:.2e}"
    # bf16 logits tie on some rows, where either argmax is right.
    assert (predicted == argmax)[supervised].float().mean() > 0.99

    with torch.no_grad():
        ungraded, _ = head_cross_entropy(hidden, weight, targets, cap, chunk_rows=128)
    assert ungraded == got.detach(), "the loss changed without a graph"


def test_the_chunked_loss_holds_no_logit_plane() -> None:
    rows, vocab = 4000, 32003
    hidden = torch.randn(rows, HIDDEN, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(vocab, HIDDEN, device="cuda", dtype=torch.bfloat16)
    targets = torch.randint(0, vocab, (rows,), device="cuda")
    head_cross_entropy(hidden[:8], weight, targets[:8])  # this thread's cuBLAS workspace, outside the measured step
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    loss, _ = head_cross_entropy(hidden, weight, targets, CAP, chunk_rows=500)
    loss.backward()
    torch.cuda.synchronize()
    rise, plane = torch.cuda.max_memory_allocated() - before, rows * vocab * 2
    assert rise < plane / 2, f"the peak rose {rise / 2**20:.0f} MiB, a bf16 logit plane is {plane / 2**20:.0f}"


def _step(model, ids: torch.Tensor, **forward):
    """Loss, token accuracy, logits and trainable gradients of one forward and backward, and its fused-loss calls."""
    model.zero_grad(set_to_none=True)
    with mock.patch.object(inkling2, "head_cross_entropy", wraps=head_cross_entropy) as fused:
        outputs = model(input_ids=ids, labels=ids, use_cache=False, **forward)
    outputs.loss.backward()
    grads = {n: p.grad.double() for n, p in model.named_parameters() if p.grad is not None}
    return outputs, grads, fused.call_count


def test_a_tiny_inkling_forward_skips_the_logits(path: str, trained_head: bool) -> None:
    model, _ = load_distributed_model(
        model_name_or_path=path, parallelism_config=ParallelismConfig(), dtype=torch.bfloat16, trust_remote_code=True
    )
    model.train()
    model.get_output_embeddings().weight.requires_grad_(trained_head)
    ids = torch.randint(3, 1000, (2, 96), device="cuda")
    with mock.patch.dict(os.environ, {"HALO_TRAINING_GRAPHS": "0"}):
        want, want_grads, calls = _step(model, ids)
        assert calls == 0 and want.logits is not None, "a forward not told to skip the logits took the fused loss"
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits
        accuracy = (logits[:, :-1].argmax(-1) == ids[:, 1:]).float().mean()
        got, got_grads, calls = _step(
            model, ids, skip_logits=True, return_token_accuracy=True, use_token_scaling=False
        )
    assert calls == 1 and got.logits is None, f"{calls} fused calls, logits {got.logits is not None}"
    assert abs(got.loss - want.loss) < 1e-3 * want.loss.abs(), f"loss {got.loss.item()} vs {want.loss.item()}"
    assert abs(got.token_accuracy - accuracy) < 0.02, f"accuracy {got.token_accuracy.item()} vs {accuracy.item()}"
    assert got_grads.keys() == want_grads.keys() and got_grads
    head_name = next(n for n, p in model.named_parameters() if p is model.get_output_embeddings().weight)
    assert (head_name in got_grads) == trained_head
    error = sum((got_grads[n] - want_grads[n]).norm() ** 2 for n in got_grads) ** 0.5
    norm = sum(g.norm() ** 2 for g in want_grads.values()) ** 0.5
    assert error < 2e-2 * norm, f"gradient off by {(error / norm).item():.2e}"


@gpu_test_main(exact_world_size=1, prefix="head_cross_entropy", partial_state=False)
def run(ctx) -> dict:
    path = os.path.join(ctx.output_dir, "tiny_inkling2_loop")
    build_tiny_family_checkpoint(
        TINY_MOE_FAMILIES["inkling2_loop_text"], path, AutoTokenizer.from_pretrained(QWEN3_0_6B), seed=0
    )
    checks: dict[str, bool] = {}
    for vocab, cap, trained_head in ((1003, CAP, False), (1003, None, True), (1000, CAP, True)):
        record_check(
            checks,
            f"chunked_is_unfused[{vocab},{cap},{trained_head}]",
            lambda v=vocab, c=cap, t=trained_head: test_the_chunked_loss_is_the_unfused_one(v, c, t),
        )
    record_check(checks, "holds_no_logit_plane", test_the_chunked_loss_holds_no_logit_plane)
    for trained_head in (False, True):
        record_check(
            checks,
            f"tiny_inkling_forward[{trained_head}]",
            lambda t=trained_head: test_a_tiny_inkling_forward_skips_the_logits(path, t),
        )
    return {"checks": checks}


if __name__ == "__main__":
    run()
