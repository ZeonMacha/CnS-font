"""Typed QA context, configuration, verdicts, and result containers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from cns.geometry.types import BBox, DrawCmd

QA_CANVAS = 384
QA_PADDING = 96.0
QA_UPX = (1000.0 + 2.0 * QA_PADDING) / float(QA_CANVAS)


@dataclass
class QAConfig:
    canvas_size: int = QA_CANVAS
    padding: float = QA_PADDING
    trunc_px: float = 16.0
    phantom_max_area_u2: float = 1500.0
    phantom_max_overlap: float = 0.30
    extra_stroke_min_area_u2: float = 1500.0
    extra_stroke_max_overlap: float = 0.08
    broken_cov_thresh: float = 0.15
    broken_dist_u: float = 16.0
    missing_stroke_min_px: int = 20
    missing_stroke_dist_u: float = 25.0
    missing_stroke_min_cov: float = 0.25
    merged_gap_min_dist_u: float = 30.0
    filled_counter_min_rad_u: float = 30.0
    spurious_counter_min_rad_u: float = 12.0
    skippro_median_half_width_u: float = 38.0
    w_blob: float = 14.0
    w_width_dev: float = 12.0
    w_kink: float = 1.8
    w_curv_flip: float = 1.2
    w_node_density: float = 0.15
    w_sdf_dev: float = 2.0
    w_fog: float = 25.0
    w_uncert: float = 10.0
    w_consensus: float = 20.0
    w_missing_stroke: float = 35.0
    w_filled_counter: float = 18.0
    w_spurious_counter: float = 12.0


@dataclass
class RepairRecord:
    stage: str
    removed_count: int = 0
    extra_large_count: int = 0
    note: str = ""


@dataclass
class GateVerdict:
    stage: str
    passed: bool
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class ScoreBreakdown:
    total: float
    components: Dict[str, float] = field(default_factory=dict)


@dataclass
class GlyphContext:
    """Shared context flowing through Repair -> Gate -> Score stages."""

    char: str
    cmds: List[DrawCmd]
    ref_sc_cmds: List[DrawCmd]
    sdf_2d: Optional[np.ndarray] = None
    pred_logvar_2d: Optional[np.ndarray] = None
    consensus_iou: Optional[float] = None
    exempt_boxes: Optional[Sequence[BBox]] = None
    check_jp_diff: bool = True
    precomputed_sdf_dev: Optional[Tuple[float, float]] = None
    repairs: List[RepairRecord] = field(default_factory=list)
    verdicts: List[GateVerdict] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class QAResult:
    passed: bool
    score: float
    hard_reasons: List[str] = field(default_factory=list)
    repaired_cmds: List[DrawCmd] = field(default_factory=list)
    repaired_phantoms: int = 0
    metrics: Dict[str, float] = field(default_factory=dict)
