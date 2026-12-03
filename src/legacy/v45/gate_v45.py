"""
v4.5 Decoupled Structural Gate (`StructuralGateV45`).

Fixes over v3/v4.3 `StructuralGateV3` (from 审计v4.md §2.3 #3 & Phase A #3):
  1. Smooth linear `p95_limit` ramp between `chamfer=26.0` (96.0u) and `chamfer=32.0` (72.3u)
     when `miss_sc <= 0.18` and `miss_cand <= 0.18` — eliminates the sharp `chamfer=28.0` cliff
     that falsely rejected `孖 (ch=28.02, p95=87.0)`.
  2. Completely decoupled from `variant_classifier.py`: classification continues to use
     an unmodified baseline `StructuralGateV3` so `KEEP_ALREADY_SC` never silently drifts.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt

from legacy.v2.hb_outlines import BBox, DrawCmd, rasterize_cmds
from legacy.v3.hb_light import SansLightExtractor, align_cmds_to_bbox, upem_box_to_mask
from legacy.v3.structural_gate import StructuralGateV3


class StructuralGateV45(StructuralGateV3):
    """Smooth-ramp synthesis acceptance gate decoupled from variant classification."""

    def __init__(
        self,
        sn_jp: SansLightExtractor,
        sn_sc: SansLightExtractor,
        canvas_size: int = 160,
        padding: float = 80.0,
        tau_diff_upem: float = 22.0,
    ) -> None:
        super().__init__(sn_jp, sn_sc, canvas_size=canvas_size, padding=padding, tau_diff_upem=tau_diff_upem)

    @staticmethod
    def smooth_p95_limit(chamfer: float, miss_sc: float, miss_cand: float) -> float:
        """Continuous p95 ceiling avoiding the v4.3 chamfer==28.0 cliff."""
        if miss_sc > 0.18 or miss_cand > 0.18:
            return 72.3
        if chamfer <= 26.0:
            return 96.0
        if chamfer >= 32.0:
            return 72.3
        t = (chamfer - 26.0) / 6.0
        return 96.0 * (1.0 - t) + 72.3 * t

    def _count_missing_ref_components(
        self,
        cand_cmds: List[DrawCmd],
        ch: str,
        exempt_boxes: Optional[Sequence[BBox]] = None,
    ) -> int:
        """Count isolated non-exempt SC reference strokes/dots completely absent in candidate (256px)."""
        bundle = self.get_ref_bundle(ch)
        if bundle is None or not cand_cmds:
            return 0
        cs_cmds, _, _ = bundle
        s = 256
        pad = 96.0
        upx = (1000.0 + 2.0 * pad) / float(s)

        cand_aligned = align_cmds_to_bbox(cand_cmds, cs_cmds)
        ref_bin = rasterize_cmds(cs_cmds, canvas_size=s, padding=pad).astype(np.uint8)
        cand_bin = rasterize_cmds(cand_aligned, canvas_size=s, padding=pad).astype(np.uint8)
        if not ref_bin.any() or not cand_bin.any():
            return 1 if ref_bin.any() else 0

        ex_mask: Optional[np.ndarray] = None
        if exempt_boxes:
            ex_mask = np.zeros((s, s), dtype=bool)
            for box in exempt_boxes:
                ex_mask |= upem_box_to_mask(box, s, pad, margin_u=22.0)

        n_ref, ref_lbl = cv2.connectedComponents(ref_bin, connectivity=8)
        cand_dt_u = edt(cand_bin == 0) * upx
        missing = 0
        for ri in range(1, n_ref):
            rm = ref_lbl == ri
            if int(rm.sum()) < 10:
                continue
            if ex_mask is not None and float((rm & ex_mask).mean()) > 0.45:
                continue
            if float((cand_dt_u[rm] <= 18.0).mean()) < 0.35:
                missing += 1
        return missing

    def check(
        self,
        cand_cmds: List[DrawCmd],
        ch: str,
        exempt_boxes: Optional[Sequence[BBox]] = None,
        replaced_boxes: Optional[Sequence[BBox]] = None,
        check_jp_diff: bool = True,
    ) -> Tuple[bool, dict]:
        ok, gm = super().check(
            cand_cmds, ch,
            exempt_boxes=exempt_boxes,
            replaced_boxes=replaced_boxes,
            check_jp_diff=check_jp_diff,
        )
        if not ok and "reasons" in gm:
            # Re-evaluate ONLY p95 failure using the continuous ramp (no cliff at 28.0u)
            reasons = list(gm.get("reasons", []))
            p95_reasons = [r for r in reasons if r.startswith("p95=")]
            if p95_reasons and len(p95_reasons) == len(reasons):
                ch_v = float(gm.get("chamfer", 99.0))
                p95_v = float(gm.get("p95", 999.0))
                ms = float(gm.get("miss_sc", 1.0))
                mc = float(gm.get("miss_cand", 1.0))
                lim = self.smooth_p95_limit(ch_v, ms, mc)
                if p95_v <= lim:
                    gm = dict(gm)
                    gm["passed"] = True
                    gm["reasons"] = []
                    gm["p95_limit_used"] = round(lim, 2)
                    ok = True

        # Per-component recall guard (decoupled from StructuralGateV3 so classifier never drifts)
        miss_comp = self._count_missing_ref_components(cand_cmds, ch, exempt_boxes=exempt_boxes)
        if miss_comp > 0:
            gm = dict(gm)
            gm["passed"] = False
            gm["missing_strokes"] = int(miss_comp)
            reasons_out = list(gm.get("reasons", []))
            reasons_out.append(f"missing_stroke={miss_comp}")
            gm["reasons"] = reasons_out
            return False, gm
        return ok, gm
