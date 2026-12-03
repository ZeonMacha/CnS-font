"""Loss function registry for pluggable SDF training objectives."""

from __future__ import annotations

from typing import Any, Callable, Dict, Type

import torch.nn as nn

_LOSS_REGISTRY: Dict[str, Type[nn.Module]] = {}


def register_loss(name: str) -> Callable[[Type[nn.Module]], Type[nn.Module]]:
    def _wrap(cls: Type[nn.Module]) -> Type[nn.Module]:
        _LOSS_REGISTRY[name] = cls
        return cls

    return _wrap


def get_loss_cls(name: str) -> Type[nn.Module]:
    if name not in _LOSS_REGISTRY:
        raise KeyError(f"Unknown loss '{name}'. Registered: {sorted(_LOSS_REGISTRY)}")
    return _LOSS_REGISTRY[name]


def build_loss(name: str, **kwargs: Any) -> nn.Module:
    return get_loss_cls(name)(**kwargs)


def list_losses() -> list[str]:
    return sorted(_LOSS_REGISTRY)
