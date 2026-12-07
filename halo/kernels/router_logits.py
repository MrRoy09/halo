"""A frozen router's fp32 logits from 16-bit rows, on tensor cores. Where the rows' dtype holds the weight exactly each
product of two 16-bit values is exact in fp32, so a 16-bit GEMM summing into fp32 gives ``F.linear``'s fp32 logits to
the order of its sums; the fp32 GEMM it replaces has no tensor-core kernel. The rows' gradient is a second such GEMM
over the logits' gradient split into a 16-bit head and its remainder."""

import torch

# Set on the weight: ((its version, a 16-bit dtype), its copy in that dtype, or None where the cast loses bits).
_NARROWED_ATTR = "_halo_router_logits_weight"


class _FrozenRouterLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, weight):
        ctx.save_for_backward(weight)
        return torch.mm(rows, weight.t(), out_dtype=torch.float32)

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        head = grad.to(weight.dtype)
        tail = (grad - head).to(weight.dtype)
        doubled = torch.cat([weight, weight])
        return torch.mm(torch.cat([head, tail], dim=1), doubled, out_dtype=torch.float32).to(weight.dtype), None


def _narrowed(weight: torch.Tensor, dtype: torch.dtype) -> torch.Tensor | None:
    """``weight`` in ``dtype`` where that loses no bit, else None. One host sync per version of the weight."""
    key = (weight._version, dtype)
    cached = getattr(weight, _NARROWED_ATTR, None)
    if cached is None or cached[0] != key:
        narrow = weight.detach().to(dtype)
        cached = (key, narrow if bool((narrow.to(weight.dtype) == weight).all()) else None)
        setattr(weight, _NARROWED_ATTR, cached)
    return cached[1]


def frozen_router_logits(rows: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """fp32 ``rows @ weight.T`` for 16-bit CUDA ``rows`` ``[tokens, hidden]`` and a frozen ``weight`` ``[experts,
    hidden]`` their dtype holds exactly; None for any other operands, which the caller's fp32 GEMM takes."""
    if not rows.is_cuda or rows.dim() != 2 or rows.dtype not in (torch.bfloat16, torch.float16):
        return None
    if weight.requires_grad or not weight.is_floating_point():
        return None
    narrow = _narrowed(weight, rows.dtype)
    return None if narrow is None else _FrozenRouterLogits.apply(rows, narrow)
