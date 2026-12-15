"""AdamW construction and parameter-group policy for MoMGQE (docs/03 §6).

The optimizer updates the FP32 *latent* master weights and never the quantized value, and
its moments are FP32 (docs/03 §6.4). Fake quantization is a forward-pass phenomenon only,
so every trainable tensor here is already FP32 by construction (the quantized layers store a
latent FP32 weight).

Weight decay is DECOUPLED and applied per the documented policy (docs/03 §6.3):

* ``weight_decay`` for 2-D weight matrices (attention projections, expert SwiGLU matrices,
  the untied LM head);
* ``router_weight_decay`` for the router gate, so routing capacity is regularized on its own
  schedule rather than being tied to the feedforward decay;
* ``0.0`` for everything else — RMSNorm gains, any bias, and the embedding table, since
  shrinking embedding vectors to zero has no regularization benefit and biases/gains are few.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Set

import torch
from torch import nn

from momgqe.config.schema import OptimConfig
from momgqe.models.router import TopKRouter
from momgqe.quantization.layers import QuantEmbedding

__all__ = ["build_adamw", "param_groups"]


def param_groups(
    model: nn.Module, optim_cfg: OptimConfig
) -> List[Dict[str, object]]:
    """Split ``model`` parameters into the three decay groups.

    Args:
        model: The MoMGQE model.
        optim_cfg: Provides ``weight_decay`` and ``router_weight_decay``.

    Returns:
        A list of AdamW group dicts, each with ``params`` and ``weight_decay``. Empty groups
        are omitted so AdamW never sees an empty parameter list.
    """
    embedding_ids: Set[int] = _embedding_param_ids(model)
    router_ids: Set[int] = _router_param_ids(model)

    decay: List[torch.nn.Parameter] = []
    router: List[torch.nn.Parameter] = []
    no_decay: List[torch.nn.Parameter] = []

    for param in _trainable_parameters(model):
        pid = id(param)
        if pid in embedding_ids or pid in router_ids:
            (router if pid in router_ids else no_decay).append(param)
        elif param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)

    groups: List[Dict[str, object]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": optim_cfg.weight_decay, "name": "decay"})
    if router:
        groups.append(
            {"params": router, "weight_decay": optim_cfg.router_weight_decay, "name": "router"}
        )
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "name": "no_decay"})
    return groups


def build_adamw(model: nn.Module, optim_cfg: OptimConfig) -> torch.optim.Optimizer:
    """Construct an AdamW optimizer over the decay-grouped FP32 master weights.

    Args:
        model: The MoMGQE model.
        optim_cfg: Optimizer hyperparameters from ``training.optim``.

    Returns:
        A configured :class:`torch.optim.AdamW`.

    Raises:
        ValueError: If ``optim_cfg.optimizer`` is not ``"adamw"``; other optimizers are not
            part of the reference design.
    """
    if optim_cfg.optimizer.lower() != "adamw":
        raise ValueError(
            f"training.optim.optimizer MUST be 'adamw', got {optim_cfg.optimizer!r}"
        )
    return torch.optim.AdamW(
        param_groups(model, optim_cfg),
        lr=optim_cfg.lr,
        betas=tuple(optim_cfg.betas),
        eps=optim_cfg.eps,
    )


def _trainable_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    """Yield unique parameters with ``requires_grad`` set.

    Args:
        model: The model to walk.

    Yields:
        Each trainable :class:`torch.nn.Parameter` exactly once.
    """
    seen: Set[int] = set()
    for param in model.parameters():
        if param.requires_grad and id(param) not in seen:
            seen.add(id(param))
            yield param


def _embedding_param_ids(model: nn.Module) -> Set[int]:
    """Collect the ids of every embedding-table parameter (no weight decay).

    Args:
        model: The model to inspect.

    Returns:
        A set of ``id(param)`` for the ``weight`` of each
        :class:`~momgqe.quantization.layers.QuantEmbedding` and :class:`torch.nn.Embedding`.
    """
    ids: Set[int] = set()
    for module in model.modules():
        if isinstance(module, (QuantEmbedding, nn.Embedding)):
            for param in module.parameters(recurse=False):
                ids.add(id(param))
    return ids


def _router_param_ids(model: nn.Module) -> Set[int]:
    """Collect the ids of every router-gate parameter (own weight decay).

    Args:
        model: The model to inspect.

    Returns:
        A set of ``id(param)`` for the ``gate`` weight of each
        :class:`~momgqe.models.router.TopKRouter`.
    """
    ids: Set[int] = set()
    for module in model.modules():
        if isinstance(module, TopKRouter):
            for param in module.gate.parameters(recurse=False):
                ids.add(id(param))
    return ids
