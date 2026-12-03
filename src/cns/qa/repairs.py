"""Composable vector-outline repair stages (`RepairPipeline`)."""

from __future__ import annotations

from typing import List, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np
from fontTools.misc.transform import Transform

from cns.geometry.contours import (
    cmds_to_bbox,
    cmds_to_islands,
    ensure_cff_winding,
    split_cmds_into_contours,
    transform_cmds,
)
from cns.geometry.raster import rasterize_cmds
from cns.geometry.types import DrawCmd
from cns.qa.context import GlyphContext, QAConfig, RepairRecord


def repair_phantom_islands(
    cand_cmds: List[DrawCmd],
    ref_sc_cmds: List[DrawCmd],
    cfg: Optional[QAConfig] = None,
) -> Tuple[List[DrawCmd], int, int]:
    """Inspect candidate islands against bbox-aligned Noto SC reference at 384 px.

    Returns `(repaired_cmds, n_repaired_phantoms, n_extra_large_strokes)`.
    """
    cfg = cfg or QAConfig()
    if not cand_cmds or not ref_sc_cmds:
        return cand_cmds, 0, 0

    isls = cmds_to_islands(cand_cmds)
    if len(isls) <= 1:
        return cand_cmds, 0, 0

    ref_mask = rasterize_cmds(ref_sc_cmds, canvas_size=cfg.canvas_size, padding=cfg.padding)
    if not ref_mask.any():
        return cand_cmds, 0, 0

    major_cand_cmds: List[DrawCmd] = []
    for isl in isls:
        if abs(float(isl.area)) >= cfg.phantom_max_area_u2:
            major_cand_cmds.extend(isl.cmds)
    ref_isls = cmds_to_islands(ref_sc_cmds)
    major_ref_cmds: List[DrawCmd] = []
    for r_isl in ref_isls:
        if abs(float(r_isl.area)) >= cfg.phantom_max_area_u2:
            major_ref_cmds.extend(r_isl.cmds)

    b_cand = cmds_to_bbox(major_cand_cmds or cand_cmds)
    b_ref = cmds_to_bbox(major_ref_cmds or ref_sc_cmds)
    align_tf: Optional[Transform] = None
    if b_cand is not None and b_ref is not None:
        w1, h1 = max(b_cand[2] - b_cand[0], 1.0), max(b_cand[3] - b_cand[1], 1.0)
        w2, h2 = max(b_ref[2] - b_ref[0], 1.0), max(b_ref[3] - b_ref[1], 1.0)
        sx = float(np.clip(w2 / w1, 0.85, 1.15))
        sy = float(np.clip(h2 / h1, 0.85, 1.15))
        cx1, cy1 = 0.5 * (b_cand[0] + b_cand[2]), 0.5 * (b_cand[1] + b_cand[3])
        cx2, cy2 = 0.5 * (b_ref[0] + b_ref[2]), 0.5 * (b_ref[1] + b_ref[3])
        dx_c = float(np.clip(cx2 - cx1, -45.0, 45.0))
        dy_c = float(np.clip(cy2 - cy1, -45.0, 45.0))
        tx = (cx1 + dx_c) - cx1 * sx
        ty = (cy1 + dy_c) - cy1 * sy
        align_tf = Transform(sx, 0.0, 0.0, sy, tx, ty)

    upx = (1000.0 + 2.0 * cfg.padding) / float(cfg.canvas_size)
    r_dil = max(1, int(round(10.0 / upx)))
    ref_dil = (
        cv2.dilate(
            ref_mask.astype(np.uint8) * 255,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_dil + 1, 2 * r_dil + 1)),
        )
        > 0
    )

    kept: List[DrawCmd] = []
    repaired = 0
    extra_large = 0

    for isl in isls:
        area = abs(float(isl.area))
        isl_for_mask = transform_cmds(isl.cmds, align_tf) if align_tf is not None else isl.cmds
        m_isl = rasterize_cmds(isl_for_mask, canvas_size=cfg.canvas_size, padding=cfg.padding)
        n_px = int(m_isl.sum())
        if n_px == 0:
            repaired += 1
            continue
        overlap_strict = float((m_isl & ref_mask).sum()) / float(n_px)
        overlap_dil = float((m_isl & ref_dil).sum()) / float(n_px)

        if area < cfg.phantom_max_area_u2 and overlap_strict < cfg.phantom_max_overlap and overlap_dil < 0.45:
            repaired += 1
            continue
        if area >= cfg.extra_stroke_min_area_u2 and overlap_dil < cfg.extra_stroke_max_overlap:
            extra_large += 1
        kept.extend(isl.cmds)

    return (kept if kept else cand_cmds), repaired, extra_large


class RepairStage(Protocol):
    name: str

    def apply(self, ctx: GlyphContext) -> GlyphContext: ...


class PhantomIslandRepair:
    """Removes small unaligned phantom specks while counting large extra strokes."""

    name: str = "phantom_island_repair"

    def __init__(self, cfg: Optional[QAConfig] = None) -> None:
        self.cfg = cfg or QAConfig()

    def apply(self, ctx: GlyphContext) -> GlyphContext:
        repaired_cmds, n_rep, n_extra = repair_phantom_islands(ctx.cmds, ctx.ref_sc_cmds, self.cfg)
        ctx.cmds = repaired_cmds
        ctx.repairs.append(
            RepairRecord(stage=self.name, removed_count=n_rep, extra_large_count=n_extra)
        )
        ctx.metrics["repaired_phantoms"] = int(n_rep)
        ctx.metrics["extra_large_strokes"] = int(n_extra)
        return ctx


class SpeckleDropRepair:
    """Drops tiny isolated islands whose area falls below `min_area_u2`."""

    name: str = "speckle_drop_repair"

    def __init__(self, min_area_u2: float = 140.0) -> None:
        self.min_area_u2 = min_area_u2

    def apply(self, ctx: GlyphContext) -> GlyphContext:
        if not ctx.cmds:
            return ctx
        isls = cmds_to_islands(ctx.cmds)
        if len(isls) <= 1:
            return ctx
        kept: List[DrawCmd] = []
        dropped = 0
        for isl in isls:
            if abs(float(isl.area)) < self.min_area_u2:
                dropped += 1
                continue
            kept.extend(isl.cmds)
        if kept and dropped > 0:
            ctx.cmds = kept
            ctx.repairs.append(RepairRecord(stage=self.name, removed_count=dropped))
        return ctx


class WindingRepair:
    """Normalizes PostScript CFF winding (outer CCW, holes CW)."""

    name: str = "winding_repair"

    def apply(self, ctx: GlyphContext) -> GlyphContext:
        if not ctx.cmds:
            return ctx
        contours = split_cmds_into_contours(ctx.cmds)
        fixed = ensure_cff_winding(contours)
        ctx.cmds = [cmd for c in fixed for cmd in c]
        return ctx


class RepairPipeline:
    """Sequential composition of `RepairStage`s."""

    def __init__(self, stages: Sequence[RepairStage] = ()) -> None:
        self.stages: List[RepairStage] = list(stages)

    def run(self, ctx: GlyphContext) -> GlyphContext:
        for stage in self.stages:
            ctx = stage.apply(ctx)
        return ctx
