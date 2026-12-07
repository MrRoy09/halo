#!/usr/bin/env python
"""Inkling-2-Mini's training forward and backward replayed from a CUDA graph match the eager steps exactly: losses and
every gradient, over steps whose optimizer moves the weights in place, on Halo's deterministic Triton attention. The
graph is captured once and replays every step. A capture out of memory leaves the run eager, and so does a forward the
graph does not fit: a padded row, a new length, a checkpointed layer, a second forward accumulating into held
gradients, and a second forward before the first's backward, whose replay would overwrite what that backward reads."""

import os
from unittest import mock

import torch
from transformers import AutoTokenizer

from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.parallel.loader import load_distributed_model
from halo.models import training_graphs
from tests.common.harness import gpu_test_main, record_check
from tests.common.models import QWEN3_0_6B
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint

LENGTH = 96
STEPS = 4
LEARNING_RATE = 1e-2


def _load(path: str):
    model, _ = load_distributed_model(
        model_name_or_path=path, parallelism_config=ParallelismConfig(), dtype=torch.bfloat16, trust_remote_code=True
    )
    model.train()
    return model


def _rows(vocab: int, length: int = LENGTH, seed: int = 0) -> list[torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return [torch.randint(3, vocab, (1, length), device="cuda", generator=generator) for _ in range(STEPS)]


def _step(model, input_ids, **kwargs) -> torch.Tensor:
    logits = model(input_ids=input_ids, use_cache=False, **kwargs).logits
    loss = logits.float().square().mean()
    loss.backward()
    return loss.detach()


def _replays(model, rows, **kwargs) -> tuple[tuple[list[torch.Tensor], list[dict]], int]:
    """:func:`_train` with graphs on, and how many replays reached their backward."""
    with mock.patch.object(training_graphs, "_release", wraps=training_graphs._release) as released:
        trained = _train(model, rows, graphs=True, **kwargs)
    return trained, released.call_count


def _train(model, rows, *, graphs: bool, step=_step, **kwargs) -> tuple[list[torch.Tensor], list[dict]]:
    """Losses and gradients per step, each step's SGD update applied in place, as Halo's optimizers apply theirs."""
    losses, grads = [], []
    with mock.patch.dict(os.environ, {"HALO_TRAINING_GRAPHS": "1" if graphs else "0"}):
        for input_ids in rows:
            model.zero_grad(set_to_none=True)
            losses.append(step(model, input_ids, **kwargs))
            grads.append({n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None})
            with torch.no_grad():
                for p in model.parameters():
                    if p.grad is not None:
                        p.add_(p.grad, alpha=-LEARNING_RATE)
    return losses, grads


def _close(got: torch.Tensor, want: torch.Tensor, tolerance: float) -> bool:
    if not tolerance:
        return torch.equal(got, want)
    return bool((got - want).float().norm() <= tolerance * want.float().norm())


def _same(name, got, want, tolerance: float = 0.0) -> None:
    """Bit-identical, or within ``tolerance`` of eager's norm per tensor."""
    got_losses, got_grads = got
    want_losses, want_grads = want
    for index, (g, w) in enumerate(zip(got_losses, want_losses, strict=True)):
        assert _close(g, w, tolerance), f"{name}: step {index} loss {g.item()} vs eager {w.item()}"
    for index, (g, w) in enumerate(zip(got_grads, want_grads, strict=True)):
        assert g.keys() == w.keys() and g, f"{name}: step {index} gradients of {sorted(g.keys() ^ w.keys())}"
        for key in g:
            assert _close(g[key], w[key], tolerance), f"{name}: step {index} gradient of {key} differs from eager"


def check_graphed_steps_are_eager_steps(path: str) -> None:
    reference = _load(path)
    rows = _rows(reference.config.get_text_config().vocab_size)
    want = _train(reference, rows, graphs=False)
    model = _load(path)
    with mock.patch.object(torch.cuda, "make_graphed_callables", wraps=torch.cuda.make_graphed_callables) as captures:
        got, replays = _replays(model, rows)
    assert captures.call_count == 1, f"captured {captures.call_count} times over {STEPS} steps"
    assert replays == STEPS, f"{replays} of {STEPS} steps replayed"
    _same("graphed", got, want)
    log(f"  {STEPS} graphed steps bit-identical to eager")


def check_a_capture_out_of_memory_trains_eager(path: str) -> None:
    reference = _load(path)
    rows = _rows(reference.config.get_text_config().vocab_size)
    want = _train(reference, rows, graphs=False)
    model = _load(path)
    with mock.patch.object(torch.cuda, "make_graphed_callables", side_effect=torch.OutOfMemoryError) as captures:
        got, replays = _replays(model, rows)
    assert captures.call_count == 1, f"tried to capture {captures.call_count} times over {STEPS} steps"
    assert replays == 0, f"{replays} steps replayed after the capture ran out of memory"
    _same("capture_out_of_memory", got, want)
    log(f"  {STEPS} eager steps after a capture out of memory")


def check_steps_the_graph_does_not_fit_run_eager(path: str) -> None:
    vocab = _load(path).config.get_text_config().vocab_size
    padded = torch.ones(1, LENGTH, dtype=torch.long, device="cuda")
    padded[:, -5:] = 0

    def accumulate(model, input_ids, **kwargs):  # two forwards into one set of gradients
        _step(model, input_ids, **kwargs)
        return _step(model, input_ids.flip(-1), **kwargs)

    def two_forwards(model, input_ids, **kwargs):  # both forwards before the one backward
        first, second = (
            model(input_ids=ids, use_cache=False, **kwargs).logits for ids in (input_ids, input_ids.flip(-1))
        )
        loss = first.float().square().mean() + second.float().square().mean()
        loss.backward()
        return loss.detach()

    # (kwargs, step, rows, steps whose first forward replays, tolerance): the second forward of a step never replays.
    # Two forwards under one backward add their gradients in another order than eager's, a last-bit change in bf16
    # that can flip a routing choice a step later, so one step is compared; a replay overwriting the first forward's
    # activations would put its gradients off by their own size.
    cases = {
        "padded_row": ({"attention_mask": padded}, _step, _rows(vocab), 0, 0.0),
        "new_length": ({}, _step, _rows(vocab, LENGTH + 32), 0, 0.0),
        "checkpointed": ({}, _step, _rows(vocab), 0, 0.0),
        "accumulation": ({}, accumulate, _rows(vocab), STEPS, 0.0),
        "two_forwards": ({}, two_forwards, _rows(vocab)[:1], 1, 1e-2),
    }
    for name, (kwargs, step, rows, expected, tolerance) in cases.items():
        model = _load(path)
        _train(model, _rows(vocab, seed=1)[:1], graphs=True)  # a graph at LENGTH, captured beforehand
        reference = _load(path)
        reference.load_state_dict(model.state_dict())
        if name == "checkpointed":
            for m in (model, reference):
                m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        want = _train(reference, rows, graphs=False, step=step, **kwargs)
        got, replays = _replays(model, rows, step=step, **kwargs)
        assert replays == expected, f"{name}: {replays} replays over {len(rows)} steps, {expected} expected"
        _same(name, got, want, tolerance)
    log(f"  eager on {sorted(cases)}")


@gpu_test_main(exact_world_size=1, prefix="inkling2_training_graphs", partial_state=False)
def run(ctx) -> dict:
    path = os.path.join(ctx.output_dir, "tiny_inkling2_loop")
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_0_6B)  # the loader reads one beside the weights
    build_tiny_family_checkpoint(TINY_MOE_FAMILIES["inkling2_loop_text"], path, tokenizer, seed=0)
    checks: dict[str, bool] = {}
    record_check(checks, "graphed_steps_are_eager_steps", lambda: check_graphed_steps_are_eager_steps(path))
    record_check(
        checks, "capture_out_of_memory_trains_eager", lambda: check_a_capture_out_of_memory_trains_eager(path)
    )
    record_check(checks, "unfit_steps_run_eager", lambda: check_steps_the_graph_does_not_fit_run_eager(path))
    return {"checks": checks}


if __name__ == "__main__":
    run()
