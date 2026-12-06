"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and as fused kernels the block and message attention residuals, the
head-vector L2 clips, the message gates, the attention output gate, the static and dynamic short convolutions and the
softcaps; the LM head runs padded to an aligned vocabulary, and scores chunk by chunk where the logits are skipped."""

from __future__ import annotations

import functools
import inspect
import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.kernels.block_attention_residual import block_attention_residual
from halo.kernels.head_cross_entropy import head_cross_entropy
from halo.kernels.l2_clip import l2_clip
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.message_gate import gated_blend, normed_gated_blend, normed_pair, sigmoid_gate
from halo.kernels.padded_head import padded_head_logits
from halo.kernels.rms_norm import OUTPUT_DTYPE_ATTR
from halo.kernels.short_convolution import dynamic_short_convolution, short_convolution
from halo.kernels.softcap import softcap
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, RelativeLogits
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.gradient_checkpointing_plan import PLANNED_BY_DEFAULT_ATTR
from halo.models.head_transform import LINEAR_HEAD_FORWARD_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.training_graphs import install_training_graphs
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"
# Upstream's expert blocks, which read their routing on the host; set on a text model: whether it still holds one.
_UPSTREAM_MOE = (inkling2_modeling.Inkling2SparseMoeBlock, inkling2_loop_modeling.Inkling2LoopSparseMoeBlock)
_UPSTREAM_MOE_ATTR = "_halo_upstream_moe"
# A decoder layer's weighted norms, whose fp32 output each layer kind only casts to its input dtype.
_CAST_NORMS = (
    "input_layernorm",
    "q_input_layernorm",
    "k_input_layernorm",
    "v_input_layernorm",
    "post_attention_layernorm",
)


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its normed block states, a softmax over the blocks, as one kernel per
    direction that never builds the stack. Under SDPA the memory-efficient kernel's backward holds a gradient tile of a
    whole query block per position, three times the eager peak at Inkling-2-Small's width."""
    queries = self.query.view(-1, partial_block_states.shape[-1])
    return block_attention_residual(block_states, partial_block_states, queries, self.norm.eps).unbind(-2)


def _l2_clip_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return l2_clip(hidden_states, None, self.threshold)


def _softcap_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return softcap(hidden_states, self.softcap)


def _scaled_l2_clip_forward(
    self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None
) -> torch.Tensor:
    return l2_clip(hidden_states, self.scale, self.threshold)


def _log_scaled_l2_clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    """Upstream's scaled clip then its log scale, ``tau = 1 + alpha * log(max((position + 1) / n_floor, 1))``, each
    rounded to the input dtype as its module rounds it, in the clip's one kernel."""
    log_scale = self.log_scale
    tau = 1.0 + log_scale.log_scaling_alpha * torch.log(
        ((position_ids + 1).float() / log_scale.log_scaling_n_floor).clamp(min=1.0)
    )
    return l2_clip(hidden_states, self.scale, self.l2_clip.threshold, tau)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet. The logits stay at that dtype; the fused combine reads them in fp32."""
    return linear(inputs.to(linear.weight.dtype))


def _is_frozen_linear(linear: nn.Module) -> bool:
    """A bare ``nn.Linear`` with nothing trained and no hook: its output is ``F.linear`` of its own tensors, which a
    PEFT adapter's or an FSDP2 group's would not be."""
    return (
        type(linear) is nn.Linear
        and not any(p.requires_grad for p in linear.parameters())
        and not (linear._forward_pre_hooks or linear._forward_hooks)
    )


def _message_gate_forward(
    self, hidden_states: torch.Tensor, message: torch.Tensor, norm: nn.Module | None = None
) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - tanh(forget)) * hidden + tanh(gain) * message``, the projection input and the combine as
    fused kernels. Upstream runs the two gate projections on fp32 inputs against the weights it pins to fp32, which
    the run dtype casts. With ``norm``, the weighted norm the decoder layer runs on the gate's output, it returns that
    norm's output: where the norm is the toolkit's fp32 one with a frozen weight, writing at the dtype the layer set
    on it, the combine and the norm are one kernel, which holds no combined states for the backward."""
    hidden_states, message = hidden_states.float(), message.float()
    gate_inputs, hidden_states, message, rstd = normed_pair(
        hidden_states, message, self.norm.eps, self.down_proj.weight.dtype
    )
    # The down projection's output at its own dtype: upstream's round trip through fp32 to the gate weights' dtype
    # changes no value.
    gate_hidden_states = self.down_proj(gate_inputs)
    projections = (self.forget_gate_proj, self.message_gate_proj)
    dtype = getattr(norm, OUTPUT_DTYPE_ATTR, None)
    fused = (
        hidden_states.is_cuda
        and dtype is not None
        and getattr(norm, "native_rms_casting_mode", None) == "gemma"
        and getattr(norm, "with_scale", True)
        and not norm.weight.requires_grad
    )
    if not fused:
        blend = gated_blend(hidden_states, message, *(_gate_projection(p, gate_hidden_states) for p in projections))
        return blend if norm is None else norm(blend)
    remade = None
    if (
        all(_is_frozen_linear(p) for p in projections)
        and len({(p.weight.dtype, p.bias is None) for p in projections}) == 1
    ):
        # One GEMM for both gates, which the blend's backward runs again in place of holding the logits.
        states = gate_hidden_states.to(projections[0].weight.dtype)
        biased = projections[0].bias is not None
        bias = torch.cat([p.bias for p in projections]) if biased else None
        remade = (states.detach(), torch.cat([p.weight for p in projections]), bias)
        logits = F.linear(states, *remade[1:])
    else:
        logits = torch.cat([_gate_projection(p, gate_hidden_states) for p in projections], dim=-1)
    return normed_gated_blend(
        hidden_states, message, logits, norm.weight, norm.variance_epsilon, dtype, gate_inputs, rstd, remade
    )


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The attention output gated by ``sigmoid(gate_proj(hidden))`` in one kernel, then projected."""
    return self.linear(sigmoid_gate(attn_output, self.gate_proj(hidden_states)))


class _LoopMessages(NamedTuple):
    """A looped layer's messages before they are made: the residual that makes them and what it was called with."""

    residual: nn.Module
    block_states: torch.Tensor
    partial_block_states: torch.Tensor
    loop_layer_idx: int


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages, left for the looped layer to make (:func:`_loop_layer_call`)."""
    return _LoopMessages(self, block_states, partial_block_states, loop_layer_idx)


def _loop_messages(residual, loop_layer_idx, block_states, partial_block_states):
    """A looped layer's four queries (query, key, value, MLP) attend over the previous pass's block states, as
    :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface, which under
    ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    return block_attention_residual(
        block_states, partial_block_states, residual.query[loop_layer_idx], residual.norm.eps
    )


def _loop_layer_call(self, *args, **kwargs):
    """A later pass's messages reach the layer as the two previous-pass states they are made from, each a positional
    input: a reentrant checkpoint returns a gradient to its positional tensors only. The layer makes the messages
    inside its checkpoint, which then holds states the model holds anyway in place of an fp32 ``[tokens, 4, hidden]``
    plane per looped layer and pass, 0.56 GiB at 16k tokens of Inkling-2-Mini."""
    if len(args) == 3 and isinstance(args[2], _LoopMessages):
        residual, block_states, partial_block_states, loop_layer_idx = args[2]
        args = (*args[:2], (residual, loop_layer_idx), block_states, partial_block_states)
    return GradientCheckpointingLayer.__call__(self, *args, **kwargs)


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the factors of the ``[batch, heads, q_len, rel_extent]`` logits in place of
    the dense ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # [batch, q_len, num_heads, d_rel] @ [d_rel, rel_extent], left unmultiplied for FA4's kernels
        return RelativeLogits(relative_states, self.proj)

    return forward


def _sliding_attention(self, hidden_states, block_states, messages, **attention):
    dtype = hidden_states.dtype
    if self.attention_input is not None:
        hidden_states = self.attention_input(block_states, hidden_states)[0]
    return self.self_attn(hidden_states=self.input_layernorm(hidden_states).to(dtype), **attention)[0]


def _full_attention(self, hidden_states, block_states, messages, **attention):
    dtype = hidden_states.dtype
    query = key = value = hidden_states
    if self.attention_input is not None:
        query, key, value = self.attention_input(block_states, hidden_states)
    return self.self_attn(
        hidden_states=self.q_input_layernorm(query).to(dtype),
        key_hidden_states=self.k_input_layernorm(key).to(dtype),
        value_hidden_states=self.v_input_layernorm(value).to(dtype),
        **attention,
    )[0]


def _sliding_loop_attention(self, hidden_states, block_states, messages, **attention):
    dtype = hidden_states.dtype
    hidden_states = self.attention_input(block_states, hidden_states)[0]
    norm = self.input_layernorm
    if messages is None:
        query = key = value = norm(hidden_states)
    else:
        query = self.q_message_gate(hidden_states, messages[0], norm=norm)
        key = self.k_message_gate(hidden_states, messages[1], norm=norm)
        value = self.v_message_gate(hidden_states, messages[2], norm=norm)
    return self.self_attn(
        hidden_states=query.to(dtype),
        key_hidden_states=key.to(dtype),
        value_hidden_states=value.to(dtype),
        **attention,
    )[0]


def _full_loop_attention(self, hidden_states, block_states, messages, **attention):
    dtype = hidden_states.dtype
    query, key, value = self.attention_input(block_states, hidden_states)
    if messages is None:
        query = self.q_input_layernorm(query)
        key = self.k_input_layernorm(key)
        value = self.v_input_layernorm(value)
    else:
        query = self.q_message_gate(query, messages[0], norm=self.q_input_layernorm)
        key = self.k_message_gate(key, messages[1], norm=self.k_input_layernorm)
        value = self.v_message_gate(value, messages[2], norm=self.v_input_layernorm)
    return self.self_attn(
        hidden_states=query.to(dtype),
        key_hidden_states=key.to(dtype),
        value_hidden_states=value.to(dtype),
        **attention,
    )[0]


# Each decoder layer kind's attention as its upstream forward runs it, from the layer's input to the attention's
# output, and the parameters that forward takes.
_PLAIN_LAYER = ("self", "hidden_states", "block_states", "attention_mask", "relative_distance", "conv_mask", "cache")
_LOOP_LAYER = (*_PLAIN_LAYER[:3], "messages", *_PLAIN_LAYER[3:], "cache_offset")
_LAYER_ATTENTION = {
    "SlidingDecoderLayer": (_sliding_attention, (*_PLAIN_LAYER, "kwargs")),
    "FullDecoderLayer": (_full_attention, (*_PLAIN_LAYER, "kwargs")),
    "SlidingLoopDecoderLayer": (_sliding_loop_attention, (*_LOOP_LAYER, "kwargs")),
    "FullLoopDecoderLayer": (_full_loop_attention, (*_LOOP_LAYER, "kwargs")),
}


def _decoder_layer_forward(upstream, attend):
    """The upstream decoder layer with each of its two residual sums, and the casts around it, made by the short
    convolution whose output it adds: ``attend`` runs the layer kind's attention and the rest is every kind's. It sets
    what the layer's patched modules read for this call: whether the relative logits stay compact, on each short
    convolution the ``position_ids`` of a full-sequence forward (None under a KV cache), and on each weighted norm the
    layer's input dtype, which upstream casts the norm's fp32 output to. Set per layer call, so a gradient-checkpoint
    recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""
    parameters = inspect.signature(inspect.unwrap(upstream)).parameters
    # The keywords upstream's forward fills when its caller leaves them out, and hands on by name.
    defaults = {name: p.default for name, p in parameters.items() if p.default is not p.empty and name != "messages"}

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, hidden_states, block_states, messages=None, *message_states, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        norms = [getattr(self, name) for name in _CAST_NORMS if hasattr(self, name)]
        dtype = hidden_states.dtype
        for norm in norms:
            setattr(norm, OUTPUT_DTYPE_ATTR, dtype)
        # Upstream hands the convolutions every keyword but the attention's own two.
        convolved = {**defaults, **kwargs}
        attended = {name: convolved.pop(name) for name in ("attention_mask", "relative_distance")}
        if message_states:
            messages = _loop_messages(*messages, *message_states)
        # One unbind, as upstream's: a second would stack a second gradient of the messages.
        gates = None if messages is None else messages.unbind(-2)
        try:
            states = attend(self, hidden_states, block_states, gates, **attended, **convolved)
            boundary = self.is_block_boundary
            residual = self.post_attention_convolution(
                states, addend=None if boundary else hidden_states, out_dtype=torch.float32, **convolved
            )
            if boundary:
                block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
            states, norm = self.mlp_input(block_states, residual)[0], self.post_attention_layernorm
            states = norm(states) if gates is None else self.mlp_message_gate(states, gates[3], norm=norm)
            states = self.mlp(states.to(dtype))
            return self.post_mlp_convolution(states, addend=residual, out_dtype=dtype, **convolved)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None
            for norm in norms:
                setattr(norm, OUTPUT_DTYPE_ATTR, None)

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _kernel_positions(module: nn.Module, hidden_states: torch.Tensor) -> torch.Tensor | None:
    """The ``[1, seq]`` document positions a fused convolution stops its taps at, or None where the row index alone
    bounds them. Raises on a batch whose rows the taps cannot tell apart."""
    _layer_crossing_taps(module, hidden_states)
    positions = getattr(module, "document_positions", None)
    # Several position rows never restart inside a row (checked above), so the row index alone bounds the taps.
    if positions is not None and (positions.dim() != 2 or positions.shape[0] != 1):
        return None
    return positions


def _fused_short_convolution_forward(fallback):
    """The fused convolution for a full-sequence forward of a frozen, bias-free convolution on CUDA, its taps stopped at
    document starts as ``fallback``'s are; ``fallback`` otherwise (a KV cache, a trained weight, the CPU). Either
    returns ``(addend.float() + convolution.float()).to(out_dtype)`` for a decoder layer that passes them, its residual
    sum, which the fused convolution makes in its own launch."""

    @takes_legacy_cache_names
    @functools.wraps(fallback)  # reads as the upstream signature, which a second apply verifies again
    def forward(
        self,
        hidden_states,
        dynamic_input=None,
        cache=None,
        conv_mask=None,
        cache_offset=0,
        *,
        addend=None,
        out_dtype=None,
        **kwargs,
    ):
        weight = self.conv1d.weight
        fusable = (
            cache is None
            and hidden_states.is_cuda
            and not weight.requires_grad
            and self.conv1d.bias is None
            and (conv_mask is None or conv_mask.dim() == 2)
        )
        if not fusable:
            out = fallback(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
            if addend is not None:
                out = addend.float() + out.float()
            return out.to(out_dtype or out.dtype)
        positions = _kernel_positions(self, hidden_states)
        return short_convolution(hidden_states, weight.squeeze(1), positions, conv_mask, addend, out_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


def _fused_dynamic_short_convolution_forward(fallback):
    """The fused dynamic convolution for a full-sequence forward with a frozen static weight on CUDA, its taps stopped
    at document starts as ``fallback``'s are; ``fallback`` otherwise (a KV cache, a trained static weight, the CPU)."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        fusable = (
            cache is None
            and hidden_states.is_cuda
            and not self.static_weight.requires_grad
            and (conv_mask is None or conv_mask.dim() == 2)
        )
        if not fusable:
            return fallback(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        positions = _kernel_positions(self, hidden_states)
        batch_size, seq_len, _ = hidden_states.shape
        dynamic = self.weight_proj(dynamic_input).float().view(batch_size, seq_len, self.num_heads, -1)
        return dynamic_short_convolution(hidden_states, self.static_weight, dynamic, positions, conv_mask)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


class _PaddedHead(nn.Linear):
    """The bias-free head of Inkling 2's causal LMs, which upcast its logits to fp32 at once: it returns them in fp32,
    computed over the 200,058-token vocabulary padded to a multiple of 8."""

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return padded_head_logits(hidden_states, self.weight)


setattr(_PaddedHead, LINEAR_HEAD_FORWARD_ATTR, True)


def _padded_head_init(upstream):
    """The upstream ``__init__``, its ``lm_head`` then running as :class:`_PaddedHead` with the same parameters."""

    @functools.wraps(upstream)
    def __init__(self, *args, **kwargs):
        upstream(self, *args, **kwargs)
        if self.lm_head.bias is not None:
            raise ValueError(f"{type(self).__name__}.lm_head carries a bias, which the padded head does not add.")
        self.lm_head.__class__ = _PaddedHead

    return __init__


_LM_PARAMETERS = ("attention_mask", "position_ids", "cache", "inputs_embeds", "labels", "use_cache", "logits_to_keep")
_CAUSAL_LM_PARAMETERS = {
    "ForCausalLM": ("self", "input_ids", *_LM_PARAMETERS, "kwargs"),
    "ForConditionalGeneration": (
        "self", "input_ids", "pixel_values", "image_grid_thw", *_LM_PARAMETERS, "mm_encoder_outputs", "kwargs"
    ),
}  # fmt: skip


def _causal_lm_forward(upstream):
    """The upstream forward, which also takes the fused-loss inputs a trainer sends under ``use_liger_kernel``. A call
    told to skip the logits (``skip_logits``, with labels), over a 16-bit padded head on CUDA, scores its hidden states
    through the chunked head loss: it returns the loss upstream's would and the token accuracy, and no logits."""

    @functools.wraps(upstream)
    def forward(
        self,
        *args,
        labels=None,
        logits_to_keep=0,
        skip_logits=None,
        return_token_accuracy=None,
        use_token_scaling=None,
        **kwargs,
    ):
        head = self.lm_head
        if (
            not skip_logits
            or labels is None
            or args
            or not isinstance(logits_to_keep, int)
            or logits_to_keep != 0
            or type(head) is not _PaddedHead
            or not head.weight.is_cuda
            or head.weight.dtype not in (torch.bfloat16, torch.float16)
        ):
            return upstream(self, *args, labels=labels, logits_to_keep=logits_to_keep, **kwargs)
        if use_token_scaling:
            raise ValueError(
                f"{type(self).__name__}'s chunked head loss does not scale tokens by their probability (loss_type "
                f"'dft'). Set fused_linear_cross_entropy: false in liger_kernel_config."
            )
        outputs = self.model(**kwargs)
        hidden_states = outputs.last_hidden_state
        targets = kwargs.get("shift_labels")
        if targets is None:
            targets = F.pad(labels, (0, 1), value=LABEL_IGNORE_INDEX)[..., 1:]
        targets = targets.reshape(-1).to(hidden_states.device)
        loss, predicted = head_cross_entropy(
            hidden_states.reshape(-1, hidden_states.shape[-1]), head.weight, targets, self.logit_softcap.softcap
        )
        supervised = targets != LABEL_IGNORE_INDEX
        tokens = supervised.sum()
        # transformers' causal-LM loss: the sum over a batch whose size the trainer counted, else the mean.
        num_items_in_batch = kwargs.get("num_items_in_batch")
        return LigerMoeCausalLMOutputWithPast(
            loss=loss / (tokens if num_items_in_batch is None else num_items_in_batch),
            token_accuracy=((predicted == targets) & supervised).sum() / tokens,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )

    # Read by a trainer that sends ``skip_logits`` only to a forward that declares it. Off the unwrapped function, which
    # a second application of the patches finds under this wrapper.
    signature = inspect.signature(inspect.unwrap(upstream))
    parameters = list(signature.parameters.values())
    skip_logits = inspect.Parameter("skip_logits", inspect.Parameter.KEYWORD_ONLY, default=None)
    forward.__signature__ = signature.replace(parameters=[*parameters[:-1], skip_logits, parameters[-1]])
    return forward


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(cls("L2Clip").forward, ("self", "hidden_states"), "_l2_clip_forward")
    verify_upstream_parameters(cls("Softcap").forward, ("self", "hidden_states"), "_softcap_forward")
    verify_upstream_parameters(
        cls("GatedOutputProjection").forward,
        ("self", "attn_output", "hidden_states"),
        "_gated_output_projection_forward",
    )
    verify_upstream_parameters(
        cls("ScaledL2Clip").forward, ("self", "hidden_states", "position_ids"), "_scaled_l2_clip_forward"
    )
    verify_upstream_parameters(
        cls("LogScaledL2Clip").forward, ("self", "hidden_states", "position_ids"), "_log_scaled_l2_clip_forward"
    )
    for name, parameters in _CAUSAL_LM_PARAMETERS.items():
        verify_upstream_parameters(inspect.unwrap(cls(name).forward), parameters, "_causal_lm_forward")
    patch_layer_forward(router, _router_forward)
    patch_layer_forward(cls("L2Clip"), _l2_clip_forward)
    patch_layer_forward(cls("Softcap"), _softcap_forward)
    patch_layer_forward(cls("GatedOutputProjection"), _gated_output_projection_forward)
    patch_layer_forward(cls("ScaledL2Clip"), _scaled_l2_clip_forward)
    patch_layer_forward(cls("LogScaledL2Clip"), _log_scaled_l2_clip_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(
        cls("ShortConvolution"),
        _fused_short_convolution_forward(_short_convolution_forward(upstream["short_convolution"])),
    )
    patch_layer_forward(
        cls("DynamicShortConvolution"),
        _fused_dynamic_short_convolution_forward(
            _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
        ),
    )
    for name in decoder_layers:
        layer = cls(name)
        attend, parameters = _LAYER_ATTENTION[name]
        verify_upstream_parameters(inspect.unwrap(layer.forward), parameters, "_decoder_layer_forward")
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward, attend))
    for name in _CAUSAL_LM_PARAMETERS:
        causal_lm = cls(name)
        causal_lm.__init__ = _padded_head_init(causal_lm.__init__)
        patch_layer_forward(causal_lm, _causal_lm_forward(causal_lm.forward))


def _capturable(model: nn.Module, embeds: torch.Tensor) -> bool:
    """16-bit rows on Halo's relative-attention kernels, and expert layers swapped for Halo's: upstream's block
    reads which experts a step routes to on the host. Compiled FlexAttention, fp32's, is not captured."""
    if embeds.dtype not in (torch.bfloat16, torch.float16):
        return False
    if model.config._attn_implementation != INKLING2_RELATIVE_FLEX:
        return False
    if _UPSTREAM_MOE_ATTR not in model.__dict__:
        model.__dict__[_UPSTREAM_MOE_ATTR] = any(isinstance(module, _UPSTREAM_MOE) for module in model.modules())
    return not model.__dict__[_UPSTREAM_MOE_ATTR]


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        getattr(inkling2_loop_modeling, f"Inkling2Loop{name}").__call__ = _loop_layer_call
    # Measured on Inkling-2-Mini's reference row: relaxing checkpointing where memory allows pays at every length.
    setattr(inkling2_loop_modeling.Inkling2LoopPreTrainedModel, PLANNED_BY_DEFAULT_ATTR, True)
    # Inkling 2's layers launch many small kernels; where no layer is recomputed a graph replays them in one launch.
    install_training_graphs(inkling2_modeling.Inkling2TextModel, _capturable)
    install_training_graphs(inkling2_loop_modeling.Inkling2LoopTextModel, _capturable)
