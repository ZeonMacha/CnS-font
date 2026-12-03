"""Core geometric types and deterministic UPEM <-> pixel CanvasSpec."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from cns.config.schema import CanvasConfig

DrawCmd = Tuple[str, List[Tuple[float, float]]]
BBox = Tuple[float, float, float, float]


@dataclass(frozen=True)
class CanvasSpec:
    """Deterministic mapping between OpenType 1000-UPEM space and S x S pixel canvas."""

    canvas_size: int = 256
    em_ratio: float = 1000.0 / 1192.0  # 1000 UPEM + 2*96 padding
    upem: int = 1000
    cjk_ascender: int = 880  # Standard Adobe/CJK ideographic em-box top ([-120, +880])

    @classmethod
    def from_config(cls, cfg: CanvasConfig) -> "CanvasSpec":
        return cls(
            canvas_size=cfg.canvas_size,
            em_ratio=cfg.em_ratio,
            upem=cfg.upem,
            cjk_ascender=cfg.cjk_ascender,
        )

    @property
    def em_px(self) -> float:
        return self.canvas_size * self.em_ratio

    @property
    def padding_upem(self) -> float:
        return 0.5 * (self.upem / self.em_ratio - self.upem)

    @property
    def x_origin(self) -> float:
        """Canvas X pixel corresponding to OpenType X = 0."""
        return (self.canvas_size - self.em_px) * 0.5

    @property
    def y_baseline(self) -> float:
        """Canvas Y pixel corresponding to OpenType Y = 0 baseline."""
        top_margin = (self.canvas_size - self.em_px) * 0.5
        return top_margin + (self.cjk_ascender / self.upem) * self.em_px

    def canvas_to_upem(self, px: np.ndarray, py: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convert (px, py) pixel coordinates (col, row) back to OpenType (X, Y) in 1000 UPEM."""
        scale = self.upem / self.em_px
        x_upem = (px - self.x_origin) * scale
        y_upem = (self.y_baseline - py) * scale
        return x_upem, y_upem

    def upem_to_canvas(self, x_upem: np.ndarray, y_upem: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Inverse of `canvas_to_upem`: OpenType (X, Y) -> (px, py)."""
        scale = self.em_px / self.upem
        px = self.x_origin + x_upem * scale
        py = self.y_baseline - y_upem * scale
        return px, py
