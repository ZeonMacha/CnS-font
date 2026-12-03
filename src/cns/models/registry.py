"""Model architecture registry for pluggable SDF generators."""

from __future__ import annotations

from typing import Any, Callable, Dict, Type

import torch.nn as nn

_MODEL_REGISTRY: Dict[str, Type[nn.Module]] = {}


def register_model(name: str) -> Callable[[Type[nn.Module]], Type[nn.Module]]:
    """Class decorator registering a model architecture under `name`."""

    def _wrap(cls: Type[nn.Module]) -> Type[nn.Module]:
        _MODEL_REGISTRY[name] = cls
        return cls

    return _wrap


def get_model_cls(name: str) -> Type[nn.Module]:
    if name not in _MODEL_REGISTRY:
        raise KeyError(f"Unknown model architecture '{name}'. Registered: {sorted(_MODEL_REGISTRY)}")
    return _MODEL_REGISTRY[name]


def list_models() -> list[str]:
    return sorted(_MODEL_REGISTRY)


def build_model(name: str, **kwargs: Any) -> nn.Module:
    cls = get_model_cls(name)
    return cls(**kwargs)
