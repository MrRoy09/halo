"""A vanilla LoRA linear, ``x @ W.T + b + scaling * (x @ A.T) @ B.T``, with the adapter's product accumulated by the
GEMMs themselves (``addmm_`` with ``alpha``) into the base output and, in the backward, into the input gradient, where
PEFT runs a full-size scale and add each way."""

import torch


class _LoraLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, lora_a, lora_b, scaling):
        flat = x.reshape(-1, x.shape[-1])
        down = flat @ lora_a.t()
        out = torch.nn.functional.linear(flat, weight, bias)
        out.addmm_(down, lora_b.t(), alpha=scaling)
        ctx.save_for_backward(flat, down, weight, lora_a, lora_b)
        ctx.scaling, ctx.shape = scaling, x.shape
        return out.view(*x.shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, grad):
        flat, down, weight, lora_a, lora_b = ctx.saved_tensors
        grad = grad.reshape(-1, grad.shape[-1])
        grad_down = (grad @ lora_b).mul_(ctx.scaling)
        grad_x = (grad @ weight).addmm_(grad_down, lora_a).view(ctx.shape) if ctx.needs_input_grad[0] else None
        grad_a = grad_down.t() @ flat if ctx.needs_input_grad[3] else None
        grad_b = (grad.t() @ down).mul_(ctx.scaling) if ctx.needs_input_grad[4] else None
        return grad_x, None, None, grad_a, grad_b, None


def lora_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    scaling: float,
) -> torch.Tensor:
    """``x`` ``[..., in]``, a frozen base ``weight`` ``[out, in]`` and ``bias``, the adapter's ``lora_a`` ``[r, in]``
    and ``lora_b`` ``[out, r]``; returns ``[..., out]``. Gradients reach ``x`` and the adapter only."""
    return _LoraLinear.apply(x, weight, bias, lora_a, lora_b, scaling)
