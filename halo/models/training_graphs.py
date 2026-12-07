"""CUDA graphs of a text model's training forward and backward: captured once per model, from input embeddings to the
last hidden state, and replayed on each later step whose rows match, so a short step stops waiting on the host's
kernel launches. One process, single-document unpadded rows, no layer checkpointed, no gradient held and no replay
awaiting its backward; any other call runs the model's own forward. ``HALO_TRAINING_GRAPHS=0`` turns it off."""

from __future__ import annotations

import functools
import gc
import logging
from collections.abc import Callable
from typing import NamedTuple

import torch
from transformers.modeling_outputs import MoeModelOutputWithPast

from halo.env import env_flag
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import is_multi_rank_run

logger = logging.getLogger(__name__)

_GRAPH_ATTR = "_halo_training_graph"
_INSTALLED_ATTR = "_halo_training_graphs"
# Set on the model: the replayed forward whose backward has not run, which a second replay would overwrite.
_PENDING_ATTR = "_halo_training_graph_pending"
# Set on the model: its modules holding state a forward reads or writes that a capture would freeze in place.
_STATEFUL_ATTR = "_halo_training_graph_stateful"
_RECORDED_OUTPUTS = ("output_hidden_states", "output_attentions", "output_router_logits")
_FORWARD_PARAMETERS = ("self", "input_ids", "attention_mask", "position_ids", "cache", "inputs_embeds", "use_cache")


class _Graph(NamedTuple):
    key: tuple | None  # None: the model cannot be captured, and no call matches
    replay: torch.nn.Module | None
    trainable: tuple[torch.nn.Parameter, ...]


class _Decoder(torch.nn.Module):
    """What the graph holds: the model's own forward, from input embeddings to its last hidden state, over one row
    of positions."""

    def __init__(self, model: torch.nn.Module, upstream, position_ids: torch.Tensor, kwargs: dict):
        super().__init__()
        self.model, self.upstream, self.position_ids, self.kwargs = model, upstream, position_ids, kwargs

    def forward(self, embeds: torch.Tensor) -> torch.Tensor:
        output = self.upstream(self.model, inputs_embeds=embeds, position_ids=self.position_ids, **self.kwargs)
        return output.last_hidden_state


def _runs_graph(model, device: torch.device, cache, use_cache, kwargs: dict) -> bool:
    """The host-side conditions, read without touching the device."""
    if not (env_flag("HALO_TRAINING_GRAPHS", True) and model.training and torch.is_grad_enabled()):
        return False
    if device.type != "cuda" or cache is not None or use_cache or torch.is_autocast_enabled():
        return False
    # Requested hidden states, attentions or router logits are recorded by hooks, which a replay does not run.
    if any(kwargs.get(field) or getattr(model.config, field, False) for field in _RECORDED_OUTPUTS):
        return False
    if any(torch.is_tensor(value) for value in kwargs.values()):
        return False
    # A capture stalls every peer; a graph also reads each parameter where it lay, which an FSDP unshard moves.
    if is_multi_rank_run():
        return False
    if model.__dict__.get(_PENDING_ATTR) or _holds_step_state(model):
        return False
    return not any(getattr(layer, "gradient_checkpointing", False) for layer in model.layers)


def _holds_step_state(model) -> bool:
    """An expert layer counting its routed tokens, whose counter a callback swaps, or computing in low precision,
    whose quantized weight it caches by the weight's version: a replay would keep the captured counter and copy."""
    if _STATEFUL_ATTR not in model.__dict__:
        model.__dict__[_STATEFUL_ATTR] = tuple(
            module for module in model.modules() if hasattr(module, "expert_load_counter") or hasattr(module, "_lowp")
        )
    return any(
        getattr(module, "expert_load_counter", None) is not None or getattr(module, "_lowp", None) is not None
        for module in model.__dict__[_STATEFUL_ATTR]
    )


def _release(model, grad: torch.Tensor) -> None:
    model.__dict__[_PENDING_ATTR] = False


def _single_unpadded_documents(attention_mask, position_ids, length: int) -> bool:
    """Every row one document with no padding: what the capture assumed of the rows it was made on. One host sync."""
    checks = []
    if attention_mask is not None:
        if attention_mask.dim() != 2:
            return False
        checks.append(attention_mask.bool().all())
    if position_ids is not None:
        checks.append((position_ids == torch.arange(length, device=position_ids.device)).all())
    return not checks or bool(torch.stack(checks).all())


def _capture(model, upstream, embeds: torch.Tensor, key: tuple, kwargs: dict) -> _Graph:
    parameters = tuple(model.parameters())
    # By exact type: a sharded parameter (a DTensor) moves on each unshard, and this layer imports no torch.distributed.
    if any(type(parameter) is not torch.nn.Parameter for parameter in parameters):
        return _Graph(None, None, ())
    trainable = tuple(parameter for parameter in parameters if parameter.requires_grad)
    position_ids = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
    sample = embeds.detach().clone().requires_grad_(embeds.requires_grad)
    try:
        replay = torch.cuda.make_graphed_callables(
            _Decoder(model, upstream, position_ids, kwargs), (sample,), allow_unused_input=True
        )
    except torch.OutOfMemoryError:
        replay = None
    except Exception as error:
        raise RuntimeError(
            f"Capturing {type(model).__name__}'s training step as a CUDA graph failed ({error}); a kernel in it syncs "
            "with the host or allocates outside the capture. Set HALO_TRAINING_GRAPHS=0 to train without graphs."
        ) from error
    if replay is None:
        # Outside the handler, whose traceback holds the capture's tensors: the eager step needs their memory back.
        gc.collect()
        torch.cuda.empty_cache()
        logger.warning(
            f"{type(model).__name__}'s training step at {tuple(embeds.shape)} did not fit in memory as a CUDA graph; "
            "this run trains without graphs."
        )
        return _Graph(None, None, ())
    logger.info(f"Captured {type(model).__name__}'s training forward and backward at {tuple(embeds.shape)}.")
    return _Graph(key, replay, trainable)


def install_training_graphs(
    cls: type[torch.nn.Module], capturable: Callable[[torch.nn.Module, torch.Tensor], bool]
) -> None:
    """Wrap ``cls.forward``, a text model's, with the graphed path, taken where ``capturable(model, embeds)`` holds:
    the family's word that every kernel the forward reaches leaves the host alone. Idempotent."""
    upstream = cls.forward
    if getattr(upstream, _INSTALLED_ATTR, False):
        return
    verify_upstream_parameters(upstream, (*_FORWARD_PARAMETERS, "kwargs"), "install_training_graphs")

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None, use_cache=None,
        **kwargs,
    ):  # fmt: skip
        def eager(input_ids, inputs_embeds):
            return upstream(
                self, input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                inputs_embeds=inputs_embeds, use_cache=use_cache, **kwargs,
            )  # fmt: skip

        source = input_ids if input_ids is not None else inputs_embeds
        graph = self.__dict__.get(_GRAPH_ATTR)
        # A gradient already held means accumulation, which would read and overwrite the graph's gradient buffers.
        held = graph is not None and any(parameter.grad is not None for parameter in graph.trainable)
        if source is None or held or not _runs_graph(self, source.device, cache, use_cache, kwargs):
            return eager(input_ids, inputs_embeds)
        embeds = inputs_embeds if inputs_embeds is not None else self.embed_tokens(input_ids)
        if not capturable(self, embeds):
            return eager(None, embeds)
        settings = {"use_cache": use_cache, **kwargs}  # what the eager forward would take, defaults included
        key = (tuple(embeds.shape), embeds.dtype, embeds.requires_grad, tuple(sorted(settings.items())))
        if (graph is not None and graph.key != key) or not _single_unpadded_documents(
            attention_mask, position_ids, embeds.shape[1]
        ):
            return eager(None, embeds)
        if graph is None:
            graph = self.__dict__[_GRAPH_ATTR] = _capture(self, upstream, embeds, key, settings)
            if graph.replay is None:
                return eager(None, embeds)
        hidden = graph.replay(embeds)
        if hidden.requires_grad:
            self.__dict__[_PENDING_ATTR] = True
            hidden.register_hook(functools.partial(_release, self))
        return MoeModelOutputWithPast(last_hidden_state=hidden)

    setattr(forward, _INSTALLED_ATTR, True)
    patch_layer_forward(cls, forward)
