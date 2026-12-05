"""A bias-free 16-bit head's summed cross-entropy, scored a chunk of rows at a time with no ``[rows, vocab]`` plane kept.
Each chunk runs the head GEMM over the vocabulary padded to a multiple of 8, then one Triton kernel that reads the
16-bit logits, softcaps and scores them in fp32 and writes the loss gradient over them, which the backward GEMMs
contract at once. Unfused, the fp32 logits and their 16-bit gradient hold 18 GiB at 16k tokens of Inkling-2-Mini."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.padded_head import pad_vocabulary

_LAUNCH = {"BLOCK": 2048, "num_warps": 4}
# Rows per head GEMM: fewer slow the GEMMs, more hold a larger plane of logits.
_CHUNK_ROWS = 1024


@triton.jit
def _score_rows(
    logits_ptr,
    target_ptr,
    loss_ptr,
    predicted_ptr,
    vocab,
    width,
    stride,
    inv_cap,
    cap,
    IGNORE: tl.constexpr,
    CAPPED: tl.constexpr,
    WRITE_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = logits_ptr + row * stride
    target = tl.load(target_ptr + row)
    scored = target != IGNORE
    target_logit = tl.load(base + target, mask=scored, other=0.0).to(tl.float32)
    if CAPPED:
        target_logit = tanh(target_logit * inv_cap) * cap
    # The running maximum and the sum of exponentials under it, one block of columns at a time.
    peak = float("-inf")
    total = 0.0
    predicted = 0
    for start in range(0, vocab, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(base + cols, mask=cols < vocab, other=0.0).to(tl.float32)
        if CAPPED:
            x = tanh(x * inv_cap) * cap
        x = tl.where(cols < vocab, x, float("-inf"))
        block_peak = tl.max(x, axis=0)
        if block_peak > peak:
            predicted = tl.min(tl.where(x == block_peak, cols, vocab), axis=0)
        new_peak = tl.maximum(peak, block_peak)
        total = total * tl.exp(peak - new_peak) + tl.sum(tl.exp(x - new_peak), axis=0)
        peak = new_peak
    log_sum = peak + tl.log(total)
    tl.store(loss_ptr + row, tl.where(scored, log_sum - target_logit, 0.0))
    tl.store(predicted_ptr + row, predicted)
    if WRITE_GRAD:
        # Over the padding columns too, which the backward GEMMs read: they take no gradient.
        for start in range(0, width, BLOCK):
            cols = start + tl.arange(0, BLOCK)
            x = tl.load(base + cols, mask=cols < width, other=0.0).to(tl.float32)
            slope = 1.0
            if CAPPED:
                capped = tanh(x * inv_cap)
                slope = 1.0 - capped * capped
                x = capped * cap
            grad = (tl.exp(x - log_sum) - tl.where(cols == target, 1.0, 0.0)) * slope
            grad = tl.where((cols < vocab) & scored, grad, 0.0)
            tl.store(base + cols, grad.to(logits_ptr.dtype.element_ty), mask=cols < width)


class _HeadCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, cap, chunk_rows):
        vocab = weight.shape[0]
        padded = pad_vocabulary(weight)
        for_hidden, for_weight = ctx.needs_input_grad[:2]
        loss = torch.empty(hidden.shape[0], device=hidden.device, dtype=torch.float32)
        predicted = torch.empty_like(targets)
        grad_hidden = torch.empty_like(hidden) if for_hidden else None
        # fp32: a 16-bit sum would round once per chunk.
        grad_weight = torch.zeros(weight.shape, device=weight.device, dtype=torch.float32) if for_weight else None
        for start in range(0, hidden.shape[0], chunk_rows):
            rows = slice(start, start + chunk_rows)
            logits = F.linear(hidden[rows], padded)
            _score_rows[(logits.shape[0],)](
                logits,
                targets[rows],
                loss[rows],
                predicted[rows],
                vocab,
                padded.shape[0],
                logits.stride(0),
                0.0 if cap is None else 1.0 / cap,
                0.0 if cap is None else cap,
                IGNORE=LABEL_IGNORE_INDEX,
                CAPPED=cap is not None,
                WRITE_GRAD=for_hidden or for_weight,
                **_LAUNCH,
            )
            if for_hidden:
                torch.mm(logits, padded, out=grad_hidden[rows])
            if for_weight:
                grad_weight += (logits.T @ hidden[rows])[:vocab]
        ctx.save_for_backward(grad_hidden, grad_weight)
        ctx.weight_dtype = weight.dtype
        ctx.mark_non_differentiable(predicted)
        # Unset, the backward is handed a zero gradient for ``predicted``.
        ctx.set_materialize_grads(False)
        return loss.sum(), predicted

    @staticmethod
    def backward(ctx, grad_loss, _):
        grad_hidden, grad_weight = ctx.saved_tensors
        if grad_loss is None:
            return None, None, None, None, None
        return (
            None if grad_hidden is None else grad_hidden * grad_loss,
            None if grad_weight is None else (grad_weight * grad_loss).to(ctx.weight_dtype),
            None,
            None,
            None,
        )


def head_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    cap: float | None = None,
    chunk_rows: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The fp32 cross-entropy of ``softcap(hidden @ weight.T, cap)`` summed over the rows of ``hidden`` ``[rows, H]``
    whose ``targets`` ``[rows]`` are not ignored, and each row's argmax. ``hidden`` and ``weight`` ``[vocab, H]`` share
    a 16-bit dtype on CUDA. The gradients equal the unfused ones to 16-bit rounding: each is rounded before the loss's
    scale multiplies it."""
    return _HeadCrossEntropy.apply(hidden, weight, targets, cap, chunk_rows or _CHUNK_ROWS)
