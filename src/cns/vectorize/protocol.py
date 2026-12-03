"""Pluggable SDF-to-CFF Vectorizer protocol and registry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Protocol, Type

import numpy as np

from cns.geometry.types import DrawCmd


@dataclass
class VecResult:
    cmds: List[DrawCmd]
    stats: Dict[str, float] = field(default_factory=dict)


class Vectorizer(Protocol):
    """Protocol implemented by all SDF -> 1000-UPEM CFF outline vectorizers."""

    name: str

    def vectorize(self, sdf: np.ndarray) -> VecResult: ...


_VECTORIZER_REGISTRY: Dict[str, Type[Any]] = {}


def register_vectorizer(name: str) -> Callable[[Type[Any]], Type[Any]]:
    def _wrap(cls: Type[Any]) -> Type[Any]:
        _VECTORIZER_REGISTRY[name] = cls
        return cls

    return _wrap


def build_vectorizer(name: str = "single_pass", **kwargs: Any) -> Vectorizer:
    if name not in _VECTORIZER_REGISTRY:
        raise KeyError(
            f"Unknown vectorizer '{name}'. Registered: {sorted(_VECTORIZER_REGISTRY)}"
        )
    return _VECTORIZER_REGISTRY[name](**kwargs)


def list_vectorizers() -> List[str]:
    return sorted(_VECTORIZER_REGISTRY)
