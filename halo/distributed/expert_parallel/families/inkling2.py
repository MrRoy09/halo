"""EP layers for Inkling 2 (Thinking Machines): sigmoid-routed fused experts, softcapped SwiGLU, no shared expert;
and Inkling-2-Mini, whose MoE block is a copy of Inkling 2's."""

from __future__ import annotations

from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.moe_layer.expert_lora import ExpertLoraTarget
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.kernels.fused_glu import fused_glu_enabled
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, build_frozen_banks, frozen_bank_grouped_mm
from halo.kernels.moe_permute import MoEWeightedUnpermute
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP

# This layer's buffers per frozen projection: packed data, block scales, NVFP4's per-expert global scale.
_FROZEN_PARTS = ("_frozen_data", "_frozen_scales", "_frozen_global")


class EPInkling2MoELayer(EPGroupLimitedMoELayerBase):
    """``Inkling2TopKRouter`` selects top-k on ``sigmoid(logits)`` plus ``e_score_correction_bias``, renormalizes the
    unbiased scores and scales them by ``route_scale``: the group-limited template at one group. The expert activation
    takes gate and up together, so it is latched as the combine. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the release's NVFP4/MXFP8 layout."""

    HF_MODULE_NAMES = ("Inkling2SparseMoeBlock",)
    FAMILY = INKLING2
    SUPPORTS_FROZEN_BANKS = True
    _SHARED_EXPERT_REQUIRED = False
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32, as the upstream router; the weight is upcast too, since a loader may have cast it to the run
        dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            return F.linear(self._router_input(flat).float(), self.gate.weight.float())

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        """``Inkling2SoftcappedSwiGLU(gate, up)`` is the whole combine. The latch takes the bound ``forward``: assigning
        the module would register it as a submodule and leave the class-level ``None`` latch in place."""
        self.act_fn = experts.act_fn
        self._fused_glu_mul = experts.act_fn.forward

    def _adopt_expert_params(self, experts: nn.Module, weights_already_sharded: bool = False) -> None:
        slots = self.FAMILY.frozen_expert_slots
        # The frozen loader registers every slot's scales; a bf16 container holds none.
        if slots[0].scale not in experts._buffers:
            super()._adopt_expert_params(experts, weights_already_sharded=weights_already_sharded)
            return
        banks = build_frozen_banks(
            experts, slots, self.expert_start, self.expert_end, already_sharded=weights_already_sharded
        )
        self._frozen_formats = {name: bank.quant_format for name, bank in banks.items()}
        for name, bank in banks.items():
            # Not persistent: a bank reloads from the release, and no checkpoint of this layer may carry it.
            for part, tensor in zip(_FROZEN_PARTS, (bank.data, bank.scales, bank.global_scale), strict=True):
                if tensor is not None:
                    self.register_buffer(f"{name}{part}", tensor, persistent=False)

    @property
    def has_frozen_banks(self) -> bool:
        return bool(getattr(self, "_frozen_formats", None))

    def build_frozen_bank(self, name: str) -> FrozenExpertBank:
        """The bank over this layer's current buffers, so a device move is seen."""
        data, scales, global_scale = (getattr(self, f"{name}{part}", None) for part in _FROZEN_PARTS)
        return FrozenExpertBank(self._frozen_formats[name], data, scales, global_scale)

    def frozen_expert_banks(self) -> tuple[FrozenExpertBank, ...]:
        return tuple(self.build_frozen_bank(name) for name in getattr(self, "_frozen_formats", ()))

    def frozen_bank_weight_count(self) -> int:
        return sum(bank.num_experts * bank.out_features * bank.in_features for bank in self.frozen_expert_banks())

    def start_gather_expert_state_dict(self, **kwargs):
        if self.has_frozen_banks:
            raise ValueError(
                f"{type(self).__name__} holds frozen quantized expert banks, which no gather, merged save or weight "
                f"sync exports. Save the adapters, or train from a bf16 checkpoint without frozen_quantized_experts."
            )
        return super().start_gather_expert_state_dict(**kwargs)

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
        sorted_tokens, offs, sorted_token_idx, sorted_weights, _, inv_map = self._sort_tokens_for_grouped_mm(
            tokens, experts, weights, recv_counts=recv_counts
        )
        sorted_weights = sorted_weights.to(output_dtype)
        with torch.amp.autocast("cuda", dtype=output_dtype):
            glu = routed(self._expert_proj(sorted_tokens, "gate_up_proj", offs, output_dtype), sorted_weights)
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

    @property
    def _stores_fused_glu(self) -> bool:
        return self.has_frozen_banks or super()._stores_fused_glu

    def _expert_intermediate_width(self) -> int:
        if not self.has_frozen_banks:
            return super()._expert_intermediate_width()
        return self.build_frozen_bank("down_proj").in_features

    def _expert_base_proj(
        self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if not self.has_frozen_banks:
            return super()._expert_base_proj(x, weight_attr, offs, out_dtype)
        return frozen_bank_grouped_mm(x.to(out_dtype), self.build_frozen_bank(weight_attr), offs=offs)

    def _expert_base_proj_single(self, idx: int, x: torch.Tensor, weight_attr: str) -> torch.Tensor:
        if not self.has_frozen_banks:
            return super()._expert_base_proj_single(idx, x, weight_attr)
        with torch.no_grad():
            weight = self.build_frozen_bank(weight_attr).dequantize_linear(idx, idx + 1)[0]
        return x @ weight.to(x.dtype).t()

    def _expert_lora_targets(self) -> Iterator[ExpertLoraTarget]:
        """A bank's adapters take its matmul-convention ``[E, K, N]`` shape in bf16, in the family's root order so the
        adapter inits draw the RNG as the bf16 path does."""
        if not self.has_frozen_banks:
            yield from super()._expert_lora_targets()
            return
        for name in (root for root in self.FAMILY.expert_weight_roots if root in self._frozen_formats):
            bank = self.build_frozen_bank(name)
            yield ExpertLoraTarget(
                name, (bank.num_experts, bank.in_features, bank.out_features), torch.bfloat16, bank.data.device
            )


class EPInkling2LoopMoELayer(EPInkling2MoELayer):
    """Inkling-2-Mini's ``Inkling2LoopSparseMoeBlock``, a copy of Inkling 2's block. A looped layer's block runs once
    per pass, each call its own dispatch and combine, and under gradient checkpointing its own frame, which the
    recompute replays."""

    HF_MODULE_NAMES = ("Inkling2LoopSparseMoeBlock",)
    FAMILY = INKLING2_LOOP
