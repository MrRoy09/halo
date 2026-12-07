"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.grouped_mm import QUACK_GATHER_MIN_MEAN_ROWS, gathered_grouped_mm
from halo.kernels.moe_permute import MoEGatherPermute, MoEWeightedUnpermute
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.kernels.router_logits import frozen_router_logits
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP


class EPInkling2MoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype. 16-bit rows a frozen weight is exact in take the tensor-core GEMM that sums them into fp32."""
        with torch.amp.autocast("cuda", enabled=False):
            logits = frozen_router_logits(flat, self.gate.weight)
            if logits is None:
                logits = F.linear(self._router_input(flat).float(), self.gate.weight.float())
            return logits

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = experts.act_fn.forward

    def _routed_activation(self, device: torch.device):
        """The fused activation's form that sends the routing weights their gradient, where the experts after it are
        one linear map: bf16 banks stored fused, so no expert TP and no quantized GEMM. None elsewhere."""
        linear = self._lowp is None and not self.has_frozen_banks and self._stores_fused_glu
        if not (linear and device.type == "cuda" and fused_glu_enabled()):
            return None
        return getattr(self.act_fn, "routed", None)

    def _compute_experts_grouped(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The combine keeps every ``[hidden]`` expert output row for one gradient, its routing weight's. Through
        :meth:`_routed_activation` the activation's backward forms that gradient from the operands it reads, and the
        combine, handed the weights detached, keeps no row."""
        routed = self._routed_activation(tokens.device) if weights.requires_grad else None
        if routed is None:
            return super()._compute_experts_grouped(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        counts = self._require_recv_counts(recv_counts) if self.ep_size > 1 else None
        sorted_token_idx, sorted_weights, _, offs, inv_map = sort_routing_by_expert(
            experts, weights, self.experts_per_rank, counts
        )
        sorted_weights = sorted_weights.to(output_dtype)
        with torch.amp.autocast("cuda", dtype=output_dtype):
            # The gate|up GEMM gathers long groups' rows itself; an adapter reads the sorted rows.
            adapted = self._expert_adapters_enabled and "gate_up_proj" in self._expert_lora_attrs
            bank = self.gate_up_proj.to(output_dtype)
            gate_up = None if adapted else gathered_grouped_mm(tokens, sorted_token_idx, inv_map, bank, offs)
            if gate_up is None:
                sorted_tokens = MoEGatherPermute.apply(tokens, sorted_token_idx, inv_map)
                gate_up = self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype)
            glu = routed(gate_up, sorted_weights)
            expert_out = self._expert_proj(glu, "down_proj", offs, output_dtype)
        return MoEWeightedUnpermute.apply(
            expert_out.to(output_dtype).contiguous(), sorted_weights.detach(), sorted_token_idx, inv_map
        )

    def _warm_expert_gemm(self, device: torch.device, dtype: torch.dtype, hidden: int) -> None:
        super()._warm_expert_gemm(device, dtype, hidden)
        routed = self._routed_activation(device)
        if routed is not None:
            gate_up = torch.zeros((1, 2 * self._expert_intermediate_width()), device=device, dtype=dtype)
            operands = [gate_up.requires_grad_(True), torch.ones(1, device=device, dtype=dtype, requires_grad=True)]
            torch.autograd.grad(routed(*operands).sum(), operands)
            # The gathering GEMM is a kernel of its own, taken from QUACK_GATHER_MIN_MEAN_ROWS rows an expert; its
            # backward is the two the base warm-up ran.
            rows = self.experts_per_rank * QUACK_GATHER_MIN_MEAN_ROWS
            offs = torch.arange(1, self.experts_per_rank + 1, device=device) * QUACK_GATHER_MIN_MEAN_ROWS
            tokens = torch.zeros((1, hidden), device=device, dtype=dtype)
            idx = torch.zeros(rows, dtype=torch.long, device=device)
            gathered_grouped_mm(tokens, idx, None, self.gate_up_proj.to(dtype), offs)


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
