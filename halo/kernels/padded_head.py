"""fp32 logits of a bias-free 16-bit head whose vocabulary is off a multiple of 8, computed on operands padded to one.
cuBLAS has no SM100 kernel for a bf16 GEMM whose output width or inner dimension is off that multiple, and its fallback
runs Inkling 2's 200,058-token head about five times slower, forward and backward."""

import torch
import torch.nn.functional as F


def pad_vocabulary(weight: torch.Tensor) -> torch.Tensor:
    """``weight`` ``[vocab, hidden]`` with zero rows up to a vocabulary that is a multiple of 8."""
    return F.pad(weight, (0, 0, 0, -weight.shape[0] % 8))


class _PaddedHeadLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight):
        vocab = weight.shape[0]
        ctx.save_for_backward(hidden, weight)
        # The cast copies the first vocab columns out of the padded GEMM's output.
        return F.linear(hidden, pad_vocabulary(weight))[..., :vocab].float()

    @staticmethod
    def backward(ctx, grad_logits):
        hidden, weight = ctx.saved_tensors
        vocab = weight.shape[0]
        width = vocab + -vocab % 8
        # Cast straight into the padded layout, the size of the 16-bit gradient an unfused cast would allocate.
        grad = torch.empty(*grad_logits.shape[:-1], width, device=weight.device, dtype=weight.dtype)
        grad[..., :vocab].copy_(grad_logits)
        grad[..., vocab:].zero_()
        grad_hidden = grad_weight = None
        if ctx.needs_input_grad[0]:
            grad_hidden = (grad @ pad_vocabulary(weight)).to(hidden.dtype)
        if ctx.needs_input_grad[1]:
            grad_weight = (grad.reshape(-1, width).T @ hidden.reshape(-1, hidden.shape[-1]).to(weight.dtype))[:vocab]
        return grad_hidden, grad_weight


def padded_head_logits(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """``F.linear(hidden, weight).float()`` for a 16-bit CUDA ``weight`` ``[vocab, hidden]``, equal to bf16 rounding: the
    padded GEMM may pick a kernel that sums in another order. Other weights take that expression as written."""
    if not weight.is_cuda or weight.dtype not in (torch.bfloat16, torch.float16) or weight.shape[0] % 8 == 0:
        return F.linear(hidden, weight).float()
    return _PaddedHeadLogits.apply(hidden, weight)
