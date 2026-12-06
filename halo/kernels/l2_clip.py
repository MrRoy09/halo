"""Inkling 2's L2 clip of each head vector, optionally after a learned per-head scale: ``s = x * scale`` and
``s * min(1, threshold / (|s| + 1e-6))`` in fp32, cast back, then optionally a per-token factor, cast back again, as
one Triton kernel per direction over rows of ``head_dim``. With a frozen scale the backward reads the output, which the
attention after the clip holds, and each row's norm, in place of the input."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

# The clip's denominator floor, upstream's literal.
_NORM_FLOOR = tl.constexpr(1e-6)
# Per direction, elements per tile (one head's vectors over a run of tokens), tiles and warps per program; a
# backward program sums its share of the scale gradient once over its tiles. Measured best at 16k tokens on a B200.
_FWD_LAUNCH = (4096, 1, 4)
_BWD_LAUNCH = (512, 16, 2)


def l2_clip_eager(
    x: torch.Tensor, scale: torch.Tensor | None, threshold: float, tau: torch.Tensor | None = None
) -> torch.Tensor:
    s = x.float() if scale is None else x.float() * scale.float()
    norm = torch.linalg.vector_norm(s, dim=-1, keepdim=True)
    out = (s * (threshold / (norm + _NORM_FLOOR.value)).clamp(max=1.0)).to(x.dtype)
    return out if tau is None else (out.float() * tau[..., None, None]).to(x.dtype)


@triton.jit
def _scaled_rows(
    x_ptr,
    scale_ptr,
    first,
    n_tokens,
    n_heads,
    head_dim,
    HAS_SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
    TOKENS: tl.constexpr,
):
    """This program's head (axis 1) over ``TOKENS`` tokens from ``first``: ``[TOKENS, BLOCK]`` inputs and offsets."""
    head = tl.program_id(1)
    tokens = first + tl.arange(0, TOKENS)
    cols = tl.arange(0, BLOCK)
    mask = (tokens[:, None] < n_tokens) & (cols[None, :] < head_dim)
    offsets = (tokens[:, None] * n_heads + head) * head_dim + cols[None, :]
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.full((1, BLOCK), 1.0, tl.float32)
    if HAS_SCALE:
        w = tl.load(scale_ptr + head * head_dim + cols, mask=cols < head_dim, other=0.0).to(tl.float32)[None, :]
    return x, w, offsets, mask


@triton.jit
def _token_factor(tau_ptr, first, n_tokens, TOKENS: tl.constexpr):
    tokens = first + tl.arange(0, TOKENS)
    return tl.load(tau_ptr + tokens, mask=tokens < n_tokens, other=0.0)[:, None]


# The token count changes every step; specialized, each class of it would compile its own binary.
@triton.jit(do_not_specialize=["n_tokens"])
def _fwd_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    out_ptr,
    norm_ptr,
    n_tokens,
    n_heads,
    head_dim,
    threshold,
    HAS_SCALE: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK: tl.constexpr,
    TOKENS: tl.constexpr,
):
    first = tl.program_id(0).to(tl.int64) * TOKENS
    x, w, offsets, mask = _scaled_rows(x_ptr, scale_ptr, first, n_tokens, n_heads, head_dim, HAS_SCALE, BLOCK, TOKENS)
    s = x * w
    norm = tl.sqrt(tl.sum(s * s, axis=1))
    tokens = first + tl.arange(0, TOKENS)
    tl.store(norm_ptr + tokens * n_heads + tl.program_id(1), norm, mask=tokens < n_tokens)
    factor = tl.minimum(threshold / (norm + _NORM_FLOOR), 1.0)
    out = s * factor[:, None]
    if HAS_TAU:
        # The clip rounds to the output dtype before the factor multiplies it, as the two modules it stands for do.
        out = out.to(out_ptr.dtype.element_ty).to(tl.float32) * _token_factor(tau_ptr, first, n_tokens, TOKENS)
    tl.store(out_ptr + offsets, out, mask=mask)


@triton.jit(do_not_specialize=["n_tokens"])
def _bwd_kernel(
    x_ptr,
    scale_ptr,
    tau_ptr,
    norm_ptr,
    dout_ptr,
    dx_ptr,
    dscale_ptr,
    n_tokens,
    n_heads,
    head_dim,
    threshold,
    HAS_SCALE: tl.constexpr,
    HAS_TAU: tl.constexpr,
    SCALE_GRAD: tl.constexpr,
    BLOCK: tl.constexpr,
    TOKENS: tl.constexpr,
    TILES: tl.constexpr,
):
    """``x_ptr`` is the input where the scale takes a gradient, which reads it, and the output elsewhere."""
    dscale = tl.zeros((TOKENS, BLOCK), dtype=tl.float32)
    for tile in range(TILES):
        first = (tl.program_id(0).to(tl.int64) * TILES + tile) * TOKENS
        x, w, offsets, mask = _scaled_rows(
            x_ptr, scale_ptr, first, n_tokens, n_heads, head_dim, HAS_SCALE, BLOCK, TOKENS
        )
        dout = tl.load(dout_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        if HAS_TAU:
            dout = (dout * _token_factor(tau_ptr, first, n_tokens, TOKENS)).to(dx_ptr.dtype.element_ty).to(tl.float32)
        if SCALE_GRAD:
            s = x * w
            norm = tl.sqrt(tl.sum(s * s, axis=1))
            ratio = threshold / (norm + _NORM_FLOOR)
        else:
            tokens = first + tl.arange(0, TOKENS)
            norm = tl.load(norm_ptr + tokens * n_heads + tl.program_id(1), mask=tokens < n_tokens, other=1.0)
            ratio = threshold / (norm + _NORM_FLOOR)
            # The output is the scaled input times what the forward multiplied it by; times zero, no gradient passes.
            carried = tl.minimum(ratio, 1.0)[:, None]
            if HAS_TAU:
                carried = carried * _token_factor(tau_ptr, first, n_tokens, TOKENS)
            s = tl.where(carried != 0.0, x / carried, 0.0)
        # torch's clamp passes the gradient at the bound, so the factor depends on the norm wherever ratio <= 1.
        # d ratio/d s = -threshold / (norm + floor)^2 * s / norm; a clipped row has a norm far from zero.
        coef = tl.where(ratio <= 1.0, -ratio / (norm + _NORM_FLOOR) / norm * tl.sum(s * dout, axis=1), 0.0)
        ds = tl.minimum(ratio, 1.0)[:, None] * dout + coef[:, None] * s
        tl.store(dx_ptr + offsets, ds * w, mask=mask)
        if SCALE_GRAD:
            dscale += ds * x
    if SCALE_GRAD:
        # This program's share of the head's scale gradient, summed over programs below.
        cols = tl.arange(0, BLOCK)
        row = tl.program_id(0).to(tl.int64) * n_heads + tl.program_id(1)
        tl.store(dscale_ptr + row * head_dim + cols, tl.sum(dscale, axis=0), mask=cols < head_dim)


def _launch_args(n_tokens: int, n_heads: int, head_dim: int, launch: tuple[int, int, int]) -> tuple[tuple, dict]:
    tile, tiles, warps = launch
    block = triton.next_power_of_2(head_dim)
    tokens = max(1, tile // block)
    return (triton.cdiv(n_tokens, tokens * tiles), n_heads), {"BLOCK": block, "TOKENS": tokens, "num_warps": warps}


class _L2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale, threshold, tau):
        head_dim = x.shape[-1]
        n_heads = 1 if scale is None else scale.shape[0]
        flat = x.contiguous().view(-1, n_heads, head_dim)
        out = torch.empty_like(flat)
        norm = torch.empty(flat.shape[:2], device=flat.device, dtype=torch.float32)
        grid, tile = _launch_args(flat.shape[0], n_heads, head_dim, _FWD_LAUNCH)
        if flat.numel():
            _fwd_kernel[grid](
                flat,
                scale,
                tau,
                out,
                norm,
                flat.shape[0],
                n_heads,
                head_dim,
                threshold,
                HAS_SCALE=scale is not None,
                HAS_TAU=tau is not None,
                **tile,
            )
        ctx.scale_grad = scale is not None and ctx.needs_input_grad[1]
        ctx.save_for_backward(flat if ctx.scale_grad else out, scale, tau, norm)
        ctx.threshold, ctx.shape = threshold, x.shape
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, grad_out):
        flat, scale, tau, norm = ctx.saved_tensors
        n_tokens, n_heads, head_dim = flat.shape
        scale_grad = ctx.scale_grad
        dx = torch.empty_like(flat)
        grid, tile = _launch_args(n_tokens, n_heads, head_dim, _BWD_LAUNCH)
        # One partial scale gradient per program.
        dscale = torch.empty(grid[0], n_heads, head_dim, device=flat.device, dtype=torch.float32) if scale_grad else dx
        if flat.numel():
            _bwd_kernel[grid](
                flat,
                scale,
                tau,
                norm,
                grad_out.contiguous().view(flat.shape),
                dx,
                dscale,
                n_tokens,
                n_heads,
                head_dim,
                ctx.threshold,
                HAS_SCALE=scale is not None,
                HAS_TAU=tau is not None,
                SCALE_GRAD=scale_grad,
                TILES=_BWD_LAUNCH[1],
                **tile,
            )
        return dx.view(ctx.shape), dscale.sum(0).to(scale.dtype) if scale_grad else None, None, None


def l2_clip(
    x: torch.Tensor, scale: torch.Tensor | None, threshold: float, tau: torch.Tensor | None = None
) -> torch.Tensor:
    """``x``'s head vectors (``[..., heads, head_dim]`` when ``scale`` is ``[heads, head_dim]``) clipped to L2 norm
    ``threshold`` after the scale, then times ``tau``, a factor per token (broadcast over ``x``'s leading dimensions)
    that takes no gradient; the fused kernel on CUDA, :func:`l2_clip_eager` elsewhere."""
    if not x.is_cuda:
        return l2_clip_eager(x, scale, threshold, tau)
    if tau is not None:
        if scale is None:
            raise ValueError("l2_clip takes a per-token factor only with a per-head scale, which names the heads")
        tau = tau.detach().float().expand(x.shape[:-2]).reshape(-1).contiguous()
    return _L2Clip.apply(x, scale, float(threshold), tau)
