"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``) and offsets cast to the int32 the kernel requires. On a B200 short
groups of wide bf16 rows run QuACK's grouped GEMM at a narrower tile instead, to the same bits."""

import functools

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import env_flag
from halo.kernels.moe_permute import gather_reduce_rows

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128
# Where QuACK's tile was measured ahead of torch's on a B200 (hidden 2304, 128 experts): up to this many rows per group
# on average, both widths at least QUACK_MIN_WIDTH. Past the rows torch's 256-row tile is level or ahead.
QUACK_MAX_MEAN_ROWS = 256
QUACK_MIN_WIDTH = 1024
# From this many rows per group on average, QuACK's 256-row tile reading the rows through an index is ahead of a
# gather and torch's GEMM: the gather's copy has outgrown what the tile gives up. Level or behind below it.
QUACK_GATHER_MIN_MEAN_ROWS = 1024


@functools.cache
def _quack_gemm(tile_m: int = 128, tma_gather: bool = False):
    """QuACK's GEMM entry bound to a 2-CTA ``tile_m``x256 tile, or None: ``HALO_QUACK_GROUPED_MM=0``, no ``quack``
    package (it ships in the Blackwell image), or a GPU other than compute capability 10.0, the one it was measured
    on."""
    if not (env_flag("HALO_QUACK_GROUPED_MM", True) and torch.cuda.is_available()):
        return None
    if torch.cuda.get_device_capability() != (10, 0):
        return None
    try:
        from quack.gemm_config import GemmConfig  # noqa: PLC0415
        from quack.gemm_interface import gemm_tuned  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        if exc.name != "quack":
            raise
        return None
    tile = GemmConfig(
        tile_m=tile_m,
        tile_n=256,
        cluster_m=2,
        cluster_n=1,
        pingpong=False,
        is_dynamic_persistent=True,
        device_capacity=10,
        use_tma_gather=tma_gather,
    )
    # ``.fn`` is the entry under the autotuner, which would time every tile on the first call of each shape.
    return functools.partial(gemm_tuned.fn, config=tile)


def _grouped_mm(mat_a, mat_b, offs):
    """``F.grouped_mm``, or QuACK's kernel for the operands described at :data:`QUACK_MAX_MEAN_ROWS`. The rows are
    read off the shape, so the choice costs no sync, and both kernels read ``offs`` on the device."""
    rows, wide = mat_a.shape[0], mat_b.ndim == 3 and min(mat_b.shape[1:]) >= QUACK_MIN_WIDTH
    quack = offs is not None and mat_a.is_cuda and mat_a.ndim == 2 and mat_a.is_contiguous() and wide
    if not (
        quack and mat_a.dtype == mat_b.dtype == torch.bfloat16 and 0 < rows <= QUACK_MAX_MEAN_ROWS * mat_b.shape[0]
    ):
        return F.grouped_mm(mat_a, mat_b, offs=offs)
    gemm = _quack_gemm()
    if gemm is None:
        return F.grouped_mm(mat_a, mat_b, offs=offs)
    out = torch.empty((rows, mat_b.shape[-1]), dtype=mat_a.dtype, device=mat_a.device)
    gemm(mat_a, mat_b, out, cu_seqlens_m=F.pad(offs.to(torch.int32), (1, 0)))
    return out


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = _grouped_mm(grad_output, mat_b.transpose(-2, -1), offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        # Each operand is read only by the other's gradient: a frozen weight leaves its activations unsaved.
        needs_a, needs_b = ctx.needs_input_grad[:2]
        ctx.save_for_backward(mat_a if needs_b else None, mat_b if needs_a else None, offs)
        return _grouped_mm(mat_a, mat_b, offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


class _GatheredGroupedMM(Function):
    """``grouped_mm(tokens[sorted_token_idx], mat_b)`` over a frozen ``mat_b``, QuACK's kernel reading each row through
    the index, so the sorted copy of the rows is never written. The backward is the two it replaces: the input
    gradient of the GEMM, then the gather's atomic-free reduce over ``inv_map``."""

    @staticmethod
    def forward(ctx, tokens, mat_b, offs, sorted_token_idx, inv_map):
        ctx.save_for_backward(mat_b, offs, inv_map)
        out = torch.empty((sorted_token_idx.shape[0], mat_b.shape[-1]), dtype=tokens.dtype, device=tokens.device)
        gemm = _quack_gemm(256, tma_gather=True)
        gemm(tokens, mat_b, out, cu_seqlens_m=F.pad(offs, (1, 0)), A_idx=sorted_token_idx.to(torch.int32))
        return out

    @staticmethod
    def backward(ctx, grad_output):
        mat_b, offs, inv_map = ctx.saved_tensors
        grad_sorted, _ = grouped_mm_grads(None, mat_b, grad_output, offs, needs_a=True, needs_b=False)
        return gather_reduce_rows(grad_sorted, inv_map), None, None, None, None


def gathered_grouped_mm(tokens, sorted_token_idx, inv_map, mat_b, offs):
    """:class:`_GatheredGroupedMM`, or None where the caller gathers and multiplies itself: groups shorter than
    :data:`QUACK_GATHER_MIN_MEAN_ROWS`, no QuACK kernel, a weight that trains (its gradient reads the sorted rows), or
    operands outside the ones :func:`_grouped_mm` describes."""
    wide = mat_b.ndim == 3 and min(mat_b.shape[1:]) >= QUACK_MIN_WIDTH and not mat_b.requires_grad
    bf16 = tokens.dtype == mat_b.dtype == torch.bfloat16
    if not (wide and bf16 and tokens.is_cuda and tokens.ndim == 2 and tokens.is_contiguous()):
        return None
    if sorted_token_idx.shape[0] < QUACK_GATHER_MIN_MEAN_ROWS * mat_b.shape[0] or _quack_gemm() is None:
        return None
    return _GatheredGroupedMM.apply(tokens, mat_b, offs.to(torch.int32), sorted_token_idx, inv_map)
