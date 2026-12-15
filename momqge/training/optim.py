"""AdamW construction and parameter-group policy for MoMQGE-LP (docs/03 §6, §14.6).

The optimizer updates the FP32 *latent* master weights and never the quantized value, and
its moments are FP32 (docs/03 §6.4). Fake quantization is a forward-pass phenomenon only,
so every trainable tensor here is already FP32 by construction (the quantized layers store a
latent FP32 weight).

Weight decay is DECOUPLED and applied per the documented policy (docs/03 §6.3, §14.6):

* ``weight_decay`` for 2-D weight matrices (attention projections, expert SwiGLU matrices,
  the untied LM head);
* ``router_weight_decay`` for the MLP router, so routing capacity is regularized on its own
  schedule rather than being tied to the feedforward decay;
* ``precision_weight_decay`` -- which the schema pins to ``0.0`` -- for the controller's ``alpha``;
* ``0.0`` for everything else -- RMSNorm gains, any bias, and the embedding table, since
  shrinking embedding vectors to zero has no regularization benefit and biases/gains are few.

**The ordering below is load-bearing.** ``alpha`` is a 2-D tensor, so a naive
``elif param.dim() >= 2: decay.append(param)`` would sweep it into the weight-decayed group. Weight
decay drives ``alpha`` toward zero, and zero is *uniform precision* -- the optimizer would then spend
every step pulling the model away from the decision it is being trained to make, while the loss
curve still looked normal. The precision group is therefore matched by identity BEFORE the
dimensionality test, not after it.

Each group also carries an ``lr_scale`` (docs/03 §14.6's three-rate split).
:meth:`~momqge.training.schedule.WarmupCosineSchedule.apply` multiplies the scheduled rate by it, so
the ratios survive warmup and decay instead of being flattened on the first tick.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Set

import torch
from torch import nn

from momqge.config.schema import OptimConfig
from momqge.models.precision import PrecisionController
from momqge.models.router import MLPRouter
from momqge.quantization.layers import QuantEmbedding

__all__ = ["build_adamw", "param_groups"]


def param_groups(
    model: nn.Module, optim_cfg: OptimConfig
) -> List[Dict[str, object]]:
    """Split ``model`` parameters into the four rate/decay groups.

    Args:
        model: The MoMQGE model.
        optim_cfg: Provides the per-class learning rates and weight decays.

    Returns:
        A list of AdamW group dicts, each with ``params``, ``weight_decay``, ``lr_scale`` and
        ``name``. Empty groups are omitted so AdamW never sees an empty parameter list.
    """
    embedding_ids: Set[int] = _embedding_param_ids(model)
    router_ids: Set[int] = _router_param_ids(model)
    precision_ids: Set[int] = _precision_param_ids(model)

    decay: List[torch.nn.Parameter] = []
    router: List[torch.nn.Parameter] = []
    precision: List[torch.nn.Parameter] = []
    no_decay: List[torch.nn.Parameter] = []

    base_lr = float(optim_cfg.lr)
    for param in _trainable_parameters(model):
        pid = id(param)
        if pid in precision_ids:
            precision.append(param)
        elif pid in router_ids:
            router.append(param)
        elif pid in embedding_ids:
            no_decay.append(param)
        elif param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)

    groups: List[Dict[str, object]] = []
    if decay:
        groups.append(
            {
                "params": decay,
                "weight_decay": optim_cfg.weight_decay,
                "lr_scale": float(optim_cfg.expert_lr) / base_lr,
                "name": "decay",
            }
        )
    if router:
        groups.append(
            {
                "params": router,
                "weight_decay": optim_cfg.router_weight_decay,
                "lr_scale": float(optim_cfg.router_lr) / base_lr,
                "name": "router",
            }
        )
    if precision:
        groups.append(
            {
                "params": precision,
                "weight_decay": optim_cfg.precision_weight_decay,
                "lr_scale": float(optim_cfg.precision_lr) / base_lr,
                "name": "precision",
            }
        )
    if no_decay:
        groups.append(
            {"params": no_decay, "weight_decay": 0.0, "lr_scale": 1.0, "name": "no_decay"}
        )
    return groups


def build_adamw(model: nn.Module, optim_cfg: OptimConfig) -> torch.optim.Optimizer:
    """Construct an AdamW optimizer over the decay-grouped FP32 master weights.

    Args:
        model: The MoMQGE model.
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
        :class:`~momqge.quantization.layers.QuantEmbedding` and :class:`torch.nn.Embedding`.
    """
    ids: Set[int] = set()
    for module in model.modules():
        if isinstance(module, (QuantEmbedding, nn.Embedding)):
            for param in module.parameters(recurse=False):
                ids.add(id(param))
    return ids


def _router_param_ids(model: nn.Module) -> Set[int]:
    """Collect the ids of every router parameter (own rate and weight decay).

    Args:
        model: The model to inspect.

    Returns:
        A set of ``id(param)`` for all three ``nn.Linear`` weights AND biases of each
        :class:`~momqge.models.router.MLPRouter`. The biases are included deliberately: v2 gives the
        router a bias on every layer (docs/05 §13.1 counts 394 of them), and regularizing a bias
        toward zero while the router is still the least-regularized part of the model is not what
        docs/03 §6.3 asks for. ``net`` is an ``nn.Sequential``, so the walk MUST recurse --
        ``parameters(recurse=False)`` on a Sequential yields nothing and would silently return an
        empty set, dropping the whole router into the decay group.
    """
    ids: Set[int] = set()
    for module in model.modules():
        if isinstance(module, MLPRouter):
            for param in module.net.parameters():
                ids.add(id(param))
    return ids


def _precision_param_ids(model: nn.Module) -> Set[int]:
    """Collect the ids of the precision controller's parameters.

    Matched by module identity rather than by shape or name: ``alpha`` is 2-D, and any test based on
    ``dim()`` is exactly the trap described in this module's docstring.

    Args:
        model: The model to inspect.

    Returns:
        A set of ``id(param)`` for every parameter held directly by a
        :class:`~momqge.models.precision.PrecisionController` (invariant B6: exactly ``alpha``).
    """
    ids: Set[int] = set()
    for module in model.modules():
        if isinstance(module, PrecisionController):
            for param in module.parameters(recurse=False):
                ids.add(id(param))
    return ids
