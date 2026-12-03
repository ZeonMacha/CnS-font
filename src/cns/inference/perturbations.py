"""Composable inference perturbation strategies (Identity, WidthJitter, RandomJitter, TTA, MCDropout)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple

import numpy as np

from cns.features.channels import pack_input_tensor
from cns.geometry.types import DrawCmd

DEFAULT_JITTER_PAIRS: Tuple[Tuple[float, float], ...] = (
    (0.0, 40.0),
    (-0.04, 43.0),
    (0.04, 37.0),
    (-0.02, 38.0),
    (0.02, 42.0),
)

DEFAULT_TTA_SHIFTS: Tuple[Tuple[int, int], ...] = (
    (1, 0),
    (-1, 0),
    (0, 1),
)


def shift_2d(arr: np.ndarray, dx: int, dy: int, fill: float) -> np.ndarray:
    """Translate the last two spatial dimensions `(H, W)` by `(dx, dy)` with constant fill."""
    out = np.full_like(arr, fill)
    h, w = arr.shape[-2], arr.shape[-1]
    if abs(dx) >= w or abs(dy) >= h:
        return out
    src_x0, src_x1 = max(0, -dx), min(w, w - dx)
    dst_x0, dst_x1 = max(0, dx), min(w, w + dx)
    src_y0, src_y1 = max(0, -dy), min(h, h - dy)
    dst_y0, dst_y1 = max(0, dy), min(h, h + dy)
    out[..., dst_y0:dst_y1, dst_x0:dst_x1] = arr[..., src_y0:src_y1, src_x0:src_x1]
    return out


@dataclass
class BaseFeatures:
    """Precomputed base deskinned channels for a single character."""

    char: str
    ref_cmds: List[DrawCmd]
    sdf_light: np.ndarray
    dt_skel_u: np.ndarray
    cos2t: np.ndarray
    sin2t: np.ndarray
    radical_mask: Optional[np.ndarray] = None
    canvas_size: int = 256
    padding: float = 96.0
    trunc_px: float = 16.0

    def pack(self, dw: float = 0.0, r_u: float = 40.0) -> np.ndarray:
        return pack_input_tensor(
            self.sdf_light,
            self.dt_skel_u,
            self.cos2t,
            self.sin2t,
            uniform_half_width_u=r_u,
            canvas_size=self.canvas_size,
            padding=self.padding,
            trunc_px=self.trunc_px,
            sdf_shift=dw,
            radical_mask=self.radical_mask,
        )


@dataclass
class PerturbedInput:
    """Single perturbed input tensor ready for neural forward pass."""

    tensor: np.ndarray
    label: str
    mc_dropout: bool = False
    untransform_sdf: Optional[Callable[[np.ndarray], np.ndarray]] = None
    untransform_logvar: Optional[Callable[[np.ndarray], np.ndarray]] = None
    meta: Dict[str, Any] = field(default_factory=dict)


class Perturbation(Protocol):
    name: str

    def generate(self, base: BaseFeatures) -> List[PerturbedInput]: ...


class IdentityPerturbation:
    """Deterministic single-pass input with fixed `(dw, r_u)`."""

    name: str = "identity"

    def __init__(
        self,
        dw: float = 0.0,
        r_u: float = 40.0,
        *,
        mc_dropout: bool = False,
        label: str = "base",
    ) -> None:
        self.dw = float(dw)
        self.r_u = float(r_u)
        self.mc_dropout = bool(mc_dropout)
        self.label = label

    def generate(self, base: BaseFeatures) -> List[PerturbedInput]:
        return [
            PerturbedInput(
                tensor=base.pack(dw=self.dw, r_u=self.r_u),
                label=self.label,
                mc_dropout=self.mc_dropout,
                meta={"dw": self.dw, "r_u": self.r_u, "perturbation": self.name},
            )
        ]


class WidthJitterPerturbation:
    """Deterministic grid of `(dw, r_u)` width/shift pairs."""

    name: str = "width_jitter"

    def __init__(
        self,
        pairs: Sequence[Tuple[float, float]] = DEFAULT_JITTER_PAIRS,
        *,
        tag_prefix: str = "sdf",
    ) -> None:
        self.pairs = tuple((float(dw), float(ru)) for dw, ru in pairs)
        self.tag_prefix = tag_prefix

    def generate(self, base: BaseFeatures) -> List[PerturbedInput]:
        out: List[PerturbedInput] = []
        for idx, (dw, r_u) in enumerate(self.pairs):
            out.append(
                PerturbedInput(
                    tensor=base.pack(dw=dw, r_u=r_u),
                    label=f"{self.tag_prefix}_jit{idx}(dw={dw:+.2f},r={r_u:.0f})",
                    mc_dropout=False,
                    meta={"dw": dw, "r_u": r_u, "perturbation": self.name},
                )
            )
        return out


class RandomJitterPerturbation:
    """Stochastic `(dw, r_u)` jitter draws (optionally paired with MC-Dropout)."""

    name: str = "random_jitter"

    def __init__(
        self,
        num_samples: int = 4,
        *,
        base_dw: float = 0.0,
        base_r_u: float = 40.0,
        dw_range: float = 0.03,
        r_u_range: float = 2.5,
        mc_dropout: bool = False,
        seed: Optional[int] = None,
        tag_prefix: str = "rand",
    ) -> None:
        self.num_samples = max(1, int(num_samples))
        self.base_dw = float(base_dw)
        self.base_r_u = float(base_r_u)
        self.dw_range = float(dw_range)
        self.r_u_range = float(r_u_range)
        self.mc_dropout = bool(mc_dropout)
        self.rng = np.random.default_rng(seed)
        self.tag_prefix = tag_prefix

    def generate(self, base: BaseFeatures) -> List[PerturbedInput]:
        out: List[PerturbedInput] = []
        for k in range(self.num_samples):
            dw = self.base_dw + float(self.rng.uniform(-self.dw_range, self.dw_range))
            r_u = self.base_r_u + float(self.rng.uniform(-self.r_u_range, self.r_u_range))
            out.append(
                PerturbedInput(
                    tensor=base.pack(dw=dw, r_u=r_u),
                    label=f"{self.tag_prefix}{k}(dw={dw:+.3f},r={r_u:.1f})",
                    mc_dropout=self.mc_dropout,
                    meta={"dw": dw, "r_u": r_u, "perturbation": self.name},
                )
            )
        return out


class TranslateTTAPerturbation:
    """Test-time translation shifts `(dx, dy)` with automatic inverse shift on output SDF."""

    name: str = "translate_tta"

    def __init__(
        self,
        shifts: Sequence[Tuple[int, int]] = DEFAULT_TTA_SHIFTS,
        *,
        base_dw: float = 0.0,
        base_r_u: float = 40.0,
        tag_prefix: str = "sdf",
    ) -> None:
        self.shifts = tuple((int(dx), int(dy)) for dx, dy in shifts)
        self.base_dw = float(base_dw)
        self.base_r_u = float(base_r_u)
        self.tag_prefix = tag_prefix

    def generate(self, base: BaseFeatures) -> List[PerturbedInput]:
        base_x = base.pack(dw=self.base_dw, r_u=self.base_r_u)
        out: List[PerturbedInput] = []
        for dx, dy in self.shifts:
            shifted = base_x.copy()
            shifted[0:2] = shift_2d(base_x[0:2], dx, dy, fill=-1.0)
            shifted[2:] = shift_2d(base_x[2:], dx, dy, fill=0.0)
            out.append(
                PerturbedInput(
                    tensor=shifted,
                    label=f"{self.tag_prefix}_tta({dx:+d},{dy:+d})",
                    mc_dropout=False,
                    untransform_sdf=(lambda arr, _dx=dx, _dy=dy: shift_2d(arr, -_dx, -_dy, fill=-1.0)),
                    untransform_logvar=(lambda arr, _dx=dx, _dy=dy: shift_2d(arr, -_dx, -_dy, fill=0.0)),
                    meta={"dx": dx, "dy": dy, "perturbation": self.name},
                )
            )
        return out


class MCDropoutPerturbation:
    """Stochastic MC-Dropout forward passes (`num_samples` draws)."""

    name: str = "mc_dropout"

    def __init__(
        self,
        num_samples: int = 3,
        *,
        base_dw: float = 0.0,
        base_r_u: float = 40.0,
        tag_prefix: str = "sdf",
    ) -> None:
        self.num_samples = max(0, int(num_samples))
        self.base_dw = float(base_dw)
        self.base_r_u = float(base_r_u)
        self.tag_prefix = tag_prefix

    def generate(self, base: BaseFeatures) -> List[PerturbedInput]:
        if self.num_samples <= 0:
            return []
        x0 = base.pack(dw=self.base_dw, r_u=self.base_r_u)
        return [
            PerturbedInput(
                tensor=x0,
                label=f"{self.tag_prefix}_mc{k}",
                mc_dropout=True,
                meta={"mc_index": k, "dw": self.base_dw, "r_u": self.base_r_u, "perturbation": self.name},
            )
            for k in range(self.num_samples)
        ]


class PerturbationChain:
    """Concatenates multiple `Perturbation` stages into a single batched candidate stream."""

    name: str = "perturbation_chain"

    def __init__(self, stages: Sequence[Perturbation]) -> None:
        self.stages: List[Perturbation] = list(stages)

    def generate(self, base: BaseFeatures) -> List[PerturbedInput]:
        items: List[PerturbedInput] = []
        for stage in self.stages:
            items.extend(stage.generate(base))
        return items
