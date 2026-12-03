"""Structural gates (v3 / v4.5), 384 px topology/bulge QA, and composable `GatePipeline`."""

from __future__ import annotations

import math
import threading
from typing import Dict, List, Optional, Protocol, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from cns.fonts.extractors import SansLightExtractor
from cns.geometry.contours import align_cmds_to_bbox
from cns.geometry.raster import CleanSkeleton, extract_clean_skeleton, rasterize_cmds, upem_box_to_mask
from cns.geometry.types import BBox, DrawCmd
from cns.qa.context import GateVerdict, GlyphContext, QAConfig, QAResult
from cns.qa.repairs import repair_phantom_islands
from cns.vectorize.single_pass import VecParams, cmds_to_polylines, sdf_iso_contours_upem, signed_area


def _edt_u8(mask_bool: np.ndarray) -> np.ndarray:
    """Fast Euclidean distance transform via OpenCV (L2, DIST_MASK_PRECISE, releases GIL)."""
    return cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


class StructuralGateV3:
    """Structure-first glyph verification gate (preserved verbatim for classifier invariance)."""

    def __init__(
        self,
        sn_jp: SansLightExtractor,
        sn_sc: SansLightExtractor,
        canvas_size: int = 160,
        padding: float = 80.0,
        tau_diff_upem: float = 22.0,
    ) -> None:
        self.sn_jp = sn_jp
        self.sn_sc = sn_sc
        self.canvas_size = canvas_size
        self.padding = padding
        self.tau_diff_upem = tau_diff_upem
        self._ref_cache: Dict[str, Tuple[List[DrawCmd], CleanSkeleton, Optional[CleanSkeleton]]] = {}
        self._lock = threading.RLock()

    def get_ref_bundle(
        self, ch: str
    ) -> Optional[Tuple[List[DrawCmd], CleanSkeleton, Optional[CleanSkeleton]]]:
        with self._lock:
            if ch in self._ref_cache:
                return self._ref_cache[ch]
            cs = self.sn_sc.get_cmds(ch, unioned=False)
            if not cs:
                return None
            skel_sc = extract_clean_skeleton(cs, self.canvas_size, self.padding)
            cj = self.sn_jp.get_cmds(ch, unioned=False)
            skel_jp: Optional[CleanSkeleton] = None
            if cj:
                cj_aligned = align_cmds_to_bbox(cj, cs)
                skel_jp = extract_clean_skeleton(cj_aligned, self.canvas_size, self.padding)
            bundle = (cs, skel_sc, skel_jp)
            self._ref_cache[ch] = bundle
            return bundle

    @staticmethod
    def _quadrant_fractions(skel: np.ndarray) -> np.ndarray:
        ys, xs = np.where(skel)
        if len(ys) < 4:
            return np.zeros(4, dtype=np.float32)
        ym = 0.5 * (int(ys.min()) + int(ys.max()))
        xm = 0.5 * (int(xs.min()) + int(xs.max()))
        tot = float(len(ys))
        return np.array(
            [
                ((ys <= ym) & (xs <= xm)).sum() / tot,
                ((ys <= ym) & (xs > xm)).sum() / tot,
                ((ys > ym) & (xs <= xm)).sum() / tot,
                ((ys > ym) & (xs > xm)).sum() / tot,
            ],
            dtype=np.float32,
        )

    def analyze_jp_sc_diff(
        self,
        ch: str,
        exempt_boxes: Optional[Sequence[BBox]] = None,
    ) -> dict:
        bundle = self.get_ref_bundle(ch)
        if bundle is None:
            return {"has_ref": False, "dsc_px": 0, "djp_px": 0, "diff_ratio": 0.0}
        _, skel_sc, skel_jp = bundle
        if skel_jp is None or not skel_sc.skel.any():
            return {"has_ref": False, "dsc_px": 0, "djp_px": 0, "diff_ratio": 0.0}

        tau = self.tau_diff_upem
        d_sc = skel_sc.skel & (skel_jp.dt_upem > tau)
        d_jp = skel_jp.skel & (skel_sc.dt_upem > tau)

        if exempt_boxes:
            ex_mask = np.zeros_like(d_sc, dtype=bool)
            for box in exempt_boxes:
                ex_mask |= upem_box_to_mask(box, self.canvas_size, self.padding, margin_u=22.0)
            d_sc = d_sc & (~ex_mask)
            d_jp = d_jp & (~ex_mask)

        total_len = max(int(skel_sc.skel.sum()), 1)
        return {
            "has_ref": True,
            "skel_sc": skel_sc,
            "skel_jp": skel_jp,
            "d_sc": d_sc,
            "d_jp": d_jp,
            "dsc_px": int(d_sc.sum()),
            "djp_px": int(d_jp.sum()),
            "diff_ratio": float((d_sc.sum() + d_jp.sum()) / float(total_len)),
        }

    def check(
        self,
        cand_cmds: List[DrawCmd],
        ch: str,
        exempt_boxes: Optional[Sequence[BBox]] = None,
        replaced_boxes: Optional[Sequence[BBox]] = None,
        check_jp_diff: bool = True,
    ) -> Tuple[bool, dict]:
        if not cand_cmds:
            return False, {"passed": False, "reason": "empty_cmds"}

        bundle = self.get_ref_bundle(ch)
        if bundle is None:
            return False, {"passed": False, "reason": "no_sc_ref"}
        cs_cmds, skel_sc, _ = bundle
        if not skel_sc.skel.any():
            return False, {"passed": False, "reason": "empty_sc_ref"}

        cand_aligned = align_cmds_to_bbox(cand_cmds, cs_cmds)
        skel_c = extract_clean_skeleton(cand_aligned, self.canvas_size, self.padding)
        if not skel_c.skel.any():
            return False, {"passed": False, "reason": "empty_cand_skel"}

        d_c2sc = skel_sc.dt_upem[skel_c.skel]
        d_sc2c = skel_c.dt_upem[skel_sc.skel]
        chamfer = 0.5 * (float(d_c2sc.mean()) + float(d_sc2c.mean()))
        p95_ch = float(np.percentile(np.concatenate([d_c2sc, d_sc2c]), 95))
        miss_sc = float((d_sc2c > 50.0).mean())
        miss_cand = float((d_c2sc > 54.0).mean())

        ys_s, xs_s = np.where(skel_sc.skel)
        ys_c, xs_c = np.where(skel_c.skel)
        non_thin = (
            len(ys_s) >= 8
            and (int(ys_s.max()) - int(ys_s.min())) >= 22
            and (int(xs_s.max()) - int(xs_s.min())) >= 22
        )
        if non_thin and len(ys_c) >= 4:
            q_c = self._quadrant_fractions(skel_c.skel)
            q_s = self._quadrant_fractions(skel_sc.skel)
            quad_diff = float(np.max(np.abs(q_c - q_s)))

            y0 = min(int(ys_s.min()), int(ys_c.min()))
            y1 = max(int(ys_s.max()), int(ys_c.max())) + 1
            x0 = min(int(xs_s.min()), int(xs_c.min()))
            x1 = max(int(xs_s.max()), int(xs_c.max())) + 1
            gs = np.array(
                [
                    skel_sc.skel[
                        y0 + int(i * (y1 - y0) / 3) : y0 + int((i + 1) * (y1 - y0) / 3),
                        x0 + int(j * (x1 - x0) / 3) : x0 + int((j + 1) * (x1 - x0) / 3),
                    ].sum()
                    for i in range(3)
                    for j in range(3)
                ],
                dtype=np.float64,
            )
            gc = np.array(
                [
                    skel_c.skel[
                        y0 + int(i * (y1 - y0) / 3) : y0 + int((i + 1) * (y1 - y0) / 3),
                        x0 + int(j * (x1 - x0) / 3) : x0 + int((j + 1) * (x1 - x0) / 3),
                    ].sum()
                    for i in range(3)
                    for j in range(3)
                ],
                dtype=np.float64,
            )
            cos3x3 = float(np.dot(gs, gc) / max(float(np.linalg.norm(gs) * np.linalg.norm(gc)), 1e-6))

            sw = max(1, int(round(0.38 * (x1 - x0))))
            sh = max(1, int(round(0.38 * (y1 - y0))))
            strip_slices = (
                (slice(y0, y1), slice(x0, x0 + sw)),
                (slice(y0, y1), slice(x1 - sw, x1)),
                (slice(y0, y0 + sh), slice(x0, x1)),
                (slice(y1 - sh, y1), slice(x0, x1)),
            )
            strip_chs: List[float] = []
            for sy, sx in strip_slices:
                sc_strip = skel_sc.skel[sy, sx]
                if int(sc_strip.sum()) < 10:
                    continue
                ca_strip = skel_c.skel[sy, sx]
                if int(ca_strip.sum()) < 3:
                    strip_chs.append(999.0)
                else:
                    strip_ch = 0.5 * (
                        float(skel_sc.dt_upem[sy, sx][ca_strip].mean())
                        + float(skel_c.dt_upem[sy, sx][sc_strip].mean())
                    )
                    strip_chs.append(strip_ch)
            strip_max_ch = max(strip_chs) if strip_chs else chamfer
        else:
            quad_diff = 0.0
            cos3x3 = 1.0
            strip_max_ch = chamfer

        hole_low = max(4, int(round(0.55 * max(skel_sc.hole_count, 1))))
        hole_high = (
            max(7, int(round(1.30 * max(skel_sc.hole_count, 1)))) if chamfer <= 21.8 else hole_low
        )
        hole_ok = (skel_c.hole_count >= skel_sc.hole_count - hole_low) and (
            skel_c.hole_count <= skel_sc.hole_count + hole_high
        )
        island_ok = abs(skel_c.island_count - skel_sc.island_count) <= max(3, skel_sc.island_count)
        if chamfer > 20.5:
            ep_tol = max(10, int(round(1.00 * max(skel_sc.endpoint_count, 1))))
            jc_tol = max(10, int(round(1.30 * max(skel_sc.junction_count, 1))))
            ep_ok = abs(skel_c.endpoint_count - skel_sc.endpoint_count) <= ep_tol
            jc_ok = abs(skel_c.junction_count - skel_sc.junction_count) <= jc_tol
        else:
            ep_ok = True
            jc_ok = True

        shape_ok = (
            (chamfer <= 37.5)
            and (p95_ch <= 72.3)
            and (strip_max_ch <= 48.0)
            and (cos3x3 >= 0.80)
            and (miss_sc <= 0.245)
            and (miss_cand <= 0.235)
            and (quad_diff <= 0.20)
            and hole_ok
            and island_ok
            and ep_ok
            and jc_ok
        )

        diff_info = (
            self.analyze_jp_sc_diff(ch, exempt_boxes=exempt_boxes)
            if check_jp_diff
            else {"has_ref": False, "dsc_px": 0, "djp_px": 0}
        )
        cov_dsc = 1.0
        res_djp = 0.0
        d2sc = 0.0
        d2jp = 60.0
        diff_ok = True
        if check_jp_diff and diff_info["has_ref"] and (diff_info["dsc_px"] >= 8 or diff_info["djp_px"] >= 8):
            d_sc = diff_info["d_sc"]
            d_jp = diff_info["d_jp"]
            if diff_info["dsc_px"] >= 8:
                d2sc = float(skel_c.dt_upem[d_sc].mean())
                cov_dsc = float((skel_c.dt_upem[d_sc] <= 26.0).mean())
            if diff_info["djp_px"] >= 8:
                d2jp = float(skel_c.dt_upem[d_jp].mean())
                res_djp = float((skel_c.dt_upem[d_jp] <= 16.0).mean())
                if res_djp > 0.35:
                    diff_ok = False
            if diff_info["dsc_px"] >= 8:
                clean_sc_shift = (
                    (diff_info["djp_px"] >= 8)
                    and (res_djp <= 0.08)
                    and (d2sc <= 28.0)
                    and (d2jp >= d2sc + 14.0)
                )
                if cov_dsc < 0.62 and not clean_sc_shift:
                    diff_ok = False
            if diff_info["dsc_px"] >= 6 and diff_info["djp_px"] >= 6:
                if d2sc + 2.5 >= d2jp:
                    diff_ok = False

        comp_chamfers: List[float] = []
        comp_ok = True
        if replaced_boxes:
            for box in replaced_boxes:
                m_box = upem_box_to_mask(box, self.canvas_size, self.padding, margin_u=16.0)
                sc_crop = skel_sc.skel & m_box
                ca_crop = skel_c.skel & m_box
                if int(sc_crop.sum()) < 6:
                    continue
                if int(ca_crop.sum()) < 3:
                    comp_ok = False
                    comp_chamfers.append(999.0)
                    continue
                c_ch = 0.5 * (
                    float(skel_sc.dt_upem[ca_crop].mean()) + float(skel_c.dt_upem[sc_crop].mean())
                )
                comp_chamfers.append(round(c_ch, 2))
                if c_ch > 32.0:
                    comp_ok = False

        passed = bool(shape_ok and diff_ok and comp_ok)
        fail_reasons: List[str] = []
        if chamfer > 37.5:
            fail_reasons.append(f"chamfer={chamfer:.1f}")
        if p95_ch > 72.3:
            fail_reasons.append(f"p95={p95_ch:.1f}")
        if strip_max_ch > 48.0:
            fail_reasons.append(f"strip_max_ch={strip_max_ch:.1f}")
        if cos3x3 < 0.80:
            fail_reasons.append(f"cos3x3={cos3x3:.3f}")
        if miss_sc > 0.245:
            fail_reasons.append(f"miss_sc={miss_sc:.2f}")
        if miss_cand > 0.235:
            fail_reasons.append(f"miss_cand={miss_cand:.2f}")
        if quad_diff > 0.20:
            fail_reasons.append(f"quad_diff={quad_diff:.2f}")
        if not hole_ok:
            fail_reasons.append(f"holes={skel_c.hole_count}!={skel_sc.hole_count}")
        if not island_ok:
            fail_reasons.append(f"islands={skel_c.island_count}!={skel_sc.island_count}")
        if not ep_ok:
            fail_reasons.append(f"ep={skel_c.endpoint_count}!={skel_sc.endpoint_count}")
        if not jc_ok:
            fail_reasons.append(f"jc={skel_c.junction_count}!={skel_sc.junction_count}")
        if not diff_ok:
            fail_reasons.append(
                f"diff_zone(cov={cov_dsc:.2f},res={res_djp:.2f},d2sc={d2sc:.1f},d2jp={d2jp:.1f})"
            )
        if not comp_ok:
            fail_reasons.append(f"comp_chamfer={comp_chamfers}")

        return passed, {
            "passed": passed,
            "chamfer": round(chamfer, 2),
            "p95": round(p95_ch, 2),
            "strip_max_ch": round(strip_max_ch, 2),
            "miss_sc": round(miss_sc, 4),
            "miss_cand": round(miss_cand, 4),
            "quad_diff": round(quad_diff, 4),
            "holes_cand": skel_c.hole_count,
            "holes_sc": skel_sc.hole_count,
            "ep_cand": skel_c.endpoint_count,
            "ep_sc": skel_sc.endpoint_count,
            "jc_cand": skel_c.junction_count,
            "jc_sc": skel_sc.junction_count,
            "cov_dsc": round(cov_dsc, 4),
            "res_djp": round(res_djp, 4),
            "d2sc": round(d2sc, 2),
            "d2jp": round(d2jp, 2),
            "comp_chamfers": comp_chamfers,
            "reasons": fail_reasons,
        }


class StructuralGateV45(StructuralGateV3):
    """Smooth-ramp synthesis acceptance gate decoupled from variant classification."""

    @staticmethod
    def smooth_p95_limit(chamfer: float, miss_sc: float, miss_cand: float) -> float:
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
            cand_cmds,
            ch,
            exempt_boxes=exempt_boxes,
            replaced_boxes=replaced_boxes,
            check_jp_diff=check_jp_diff,
        )
        if not ok and "reasons" in gm:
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


def _extract_holes(
    mask_u8: np.ndarray, upx: float, min_rad_u: float
) -> List[Tuple[np.ndarray, float, Tuple[float, float]]]:
    inv = (mask_u8 == 0).astype(np.uint8)
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(inv, connectivity=4)
    border_labels = (
        set(np.unique(labels[0, :]).tolist())
        | set(np.unique(labels[-1, :]).tolist())
        | set(np.unique(labels[:, 0]).tolist())
        | set(np.unique(labels[:, -1]).tolist())
    )

    holes: List[Tuple[np.ndarray, float, Tuple[float, float]]] = []
    min_rad_px = min_rad_u / upx
    for lb in range(1, n_cc):
        if lb in border_labels:
            continue
        x0 = int(stats[lb, cv2.CC_STAT_LEFT])
        y0 = int(stats[lb, cv2.CC_STAT_TOP])
        bw = int(stats[lb, cv2.CC_STAT_WIDTH])
        bh = int(stats[lb, cv2.CC_STAT_HEIGHT])
        if 0.5 * min(bw, bh) + 0.5 < min_rad_px:
            continue
        roi = np.zeros((bh + 2, bw + 2), dtype=np.uint8)
        roi[1:-1, 1:-1] = (labels[y0 : y0 + bh, x0 : x0 + bw] == lb).astype(np.uint8)
        dt_h = cv2.distanceTransform(roi, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * upx
        rad = float(dt_h.max())
        if rad >= min_rad_u:
            hm = labels == lb
            cx, cy = float(centroids[lb][0]), float(centroids[lb][1])
            holes.append((hm, rad, (cy, cx)))
    return holes


def analyze_topology_and_bulge(
    cand_cmds: List[DrawCmd],
    ref_sc_cmds: List[DrawCmd],
    cfg: Optional[QAConfig] = None,
    exempt_boxes: Optional[Sequence[BBox]] = None,
) -> Dict[str, float]:
    """Compute 384 px topology & stroke-width metrics."""
    cfg = cfg or QAConfig()
    s = cfg.canvas_size
    pad = cfg.padding
    upx = (1000.0 + 2.0 * pad) / float(s)

    cand_aligned = align_cmds_to_bbox(cand_cmds, ref_sc_cmds)
    ref_bin = rasterize_cmds(ref_sc_cmds, canvas_size=s, padding=pad).astype(np.uint8)
    cand_bin = rasterize_cmds(cand_aligned, canvas_size=s, padding=pad).astype(np.uint8)

    if not ref_bin.any() or not cand_bin.any():
        return {
            "missing_stroke_count": 1 if ref_bin.any() else 0,
            "broken_stroke_count": 0,
            "merged_gap_count": 0,
            "filled_counter_count": 0,
            "spurious_counter_count": 0,
            "blob_ratio": 1.0,
            "median_half_width_u": 0.0,
            "width_ratio": 0.0,
        }

    ex_mask: Optional[np.ndarray] = None
    if exempt_boxes:
        ex_mask = np.zeros((s, s), dtype=bool)
        for box in exempt_boxes:
            ex_mask |= upem_box_to_mask(box, s, pad, margin_u=22.0)

    n_ref, ref_lbl, ref_stats, _ = cv2.connectedComponentsWithStats(ref_bin, connectivity=8)
    n_cand, cand_lbl, cand_stats, _ = cv2.connectedComponentsWithStats(cand_bin, connectivity=8)
    cand_all_dt = _edt_u8(cand_bin == 0) * upx

    pad_broken = int(math.ceil(cfg.broken_dist_u / upx)) + 2
    cand_isl_near: Dict[int, np.ndarray] = {}
    for ci in range(1, n_cand):
        if int(cand_stats[ci, cv2.CC_STAT_AREA]) < 12:
            continue
        x0 = max(0, int(cand_stats[ci, cv2.CC_STAT_LEFT]) - pad_broken)
        y0 = max(0, int(cand_stats[ci, cv2.CC_STAT_TOP]) - pad_broken)
        x1 = min(s, int(cand_stats[ci, cv2.CC_STAT_LEFT] + cand_stats[ci, cv2.CC_STAT_WIDTH]) + pad_broken)
        y1 = min(s, int(cand_stats[ci, cv2.CC_STAT_TOP] + cand_stats[ci, cv2.CC_STAT_HEIGHT]) + pad_broken)
        roi_inv = (cand_lbl[y0:y1, x0:x1] != ci).astype(np.uint8)
        roi_dt = cv2.distanceTransform(roi_inv, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * upx
        near_full = np.zeros((s, s), dtype=bool)
        near_full[y0:y1, x0:x1] = roi_dt <= cfg.broken_dist_u
        cand_isl_near[ci] = near_full

    missing_count = 0
    broken_count = 0
    ref_owner: Dict[int, int] = {}
    ref_masks: Dict[int, np.ndarray] = {}

    for ri in range(1, n_ref):
        n_rm = int(ref_stats[ri, cv2.CC_STAT_AREA])
        if n_rm < 16:
            continue
        rm = ref_lbl == ri
        is_exempt = bool(ex_mask is not None and float((rm & ex_mask).mean()) > 0.45)
        if n_rm >= cfg.missing_stroke_min_px and not is_exempt:
            near_cov = float((cand_all_dt[rm] <= cfg.missing_stroke_dist_u).mean())
            if near_cov < cfg.missing_stroke_min_cov:
                missing_count += 1
        if is_exempt:
            continue
        ref_masks[ri] = rm
        rx0 = max(0, int(ref_stats[ri, cv2.CC_STAT_LEFT]) - 1)
        ry0 = max(0, int(ref_stats[ri, cv2.CC_STAT_TOP]) - 1)
        rx1 = min(s, int(ref_stats[ri, cv2.CC_STAT_LEFT] + ref_stats[ri, cv2.CC_STAT_WIDTH]) + 1)
        ry1 = min(s, int(ref_stats[ri, cv2.CC_STAT_TOP] + ref_stats[ri, cv2.CC_STAT_HEIGHT]) + 1)
        r_skel_roi = skeletonize(rm[ry0:ry1, rx0:rx1])
        sk_ys, sk_xs = np.where(r_skel_roi)
        n_sk = len(sk_ys)
        if n_sk < 6:
            best_ci, best_cov = 0, 0.0
            for ci, c_near in cand_isl_near.items():
                cov = float(c_near[rm].mean())
                if cov > best_cov:
                    best_ci, best_cov = ci, cov
            if best_ci > 0 and best_cov >= cfg.broken_cov_thresh:
                ref_owner[ri] = best_ci
            continue

        sk_ys = sk_ys + ry0
        sk_xs = sk_xs + rx0
        covs: List[Tuple[int, float]] = []
        for ci, c_near in cand_isl_near.items():
            cov = float(c_near[sk_ys, sk_xs].mean())
            if cov >= cfg.broken_cov_thresh:
                covs.append((ci, cov))
        covs.sort(key=lambda t: t[1], reverse=True)
        if covs:
            ref_owner[ri] = covs[0][0]
        if len(covs) >= 2:
            ci0 = covs[0][0]
            unc_mask = ~cand_isl_near[ci0][sk_ys, sk_xs]
            n_unc = int(unc_mask.sum())
            if n_unc >= max(4, int(0.12 * n_sk)):
                unc_ys = sk_ys[unc_mask]
                unc_xs = sk_xs[unc_mask]
                for ci_other, _ in covs[1:]:
                    extra_cov = float(cand_isl_near[ci_other][unc_ys, unc_xs].sum()) / float(n_sk)
                    if extra_cov >= cfg.broken_cov_thresh:
                        broken_count += 1
                        break

    dt_in_u = _edt_u8(cand_bin > 0) * upx
    c_skel = skeletonize(cand_bin > 0)
    blob_ratio = 1.0
    med_hw = 0.0
    if c_skel.any():
        k3 = np.ones((3, 3), dtype=np.uint8)
        neigh = cv2.filter2D(c_skel.astype(np.uint8), -1, k3, borderType=cv2.BORDER_CONSTANT) - 1
        ep_jc = (c_skel & ((neigh == 1) | (neigh >= 3))).astype(np.uint8)
        r_excl = max(1, int(round(12.0 / upx)))
        excl = (
            cv2.dilate(
                ep_jc * 255,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_excl + 1, 2 * r_excl + 1)),
            )
            > 0
        )
        clean_sk = c_skel & (~excl)
        widths = dt_in_u[clean_sk] if int(clean_sk.sum()) >= 12 else dt_in_u[c_skel]
        if len(widths) >= 4:
            med_hw = float(np.median(widths))
            p98_hw = float(np.percentile(widths, 98))
            blob_ratio = p98_hw / max(med_hw, 1e-3)

    merged_count = 0
    ref_ids = sorted(ref_masks.keys())
    owner_groups: Dict[int, List[int]] = {}
    for ri in ref_ids:
        oa = ref_owner.get(ri)
        if oa is not None:
            owner_groups.setdefault(oa, []).append(ri)
    shared_groups = [g for g in owner_groups.values() if len(g) >= 2]
    if shared_groups:
        ref_dt_in_u = _edt_u8(ref_bin > 0) * upx
        ref_all_skel = skeletonize(ref_bin > 0)
        ref_med_hw = float(np.median(ref_dt_in_u[ref_all_skel])) if ref_all_skel.any() else 20.0
        cap_hw = cfg.skippro_median_half_width_u * 1.05
        target_hw = (
            min(cap_hw, max(med_hw, cfg.skippro_median_half_width_u))
            if med_hw > 0
            else cfg.skippro_median_half_width_u
        )
        bold_expand_u = 2.0 * max(0.0, target_hw - ref_med_hw)
        eff_gap_thresh_u = cfg.merged_gap_min_dist_u + 0.65 * bold_expand_u

        ref_dts: Dict[int, np.ndarray] = {}
        for grp in shared_groups:
            for idx_a in range(len(grp)):
                ra = grp[idx_a]
                dt_ra = ref_dts.get(ra)
                if dt_ra is None:
                    dt_ra = _edt_u8(~ref_masks[ra]) * upx
                    ref_dts[ra] = dt_ra
                for idx_b in range(idx_a + 1, len(grp)):
                    rb = grp[idx_b]
                    min_gap_u = float(dt_ra[ref_masks[rb]].min())
                    if min_gap_u >= eff_gap_thresh_u:
                        merged_count += 1

    ref_holes_all = _extract_holes(ref_bin, upx, 6.0)
    cand_holes_all = _extract_holes(cand_bin, upx, 6.0)
    ref_holes = [h for h in ref_holes_all if h[1] >= cfg.filled_counter_min_rad_u]
    cand_holes = [h for h in cand_holes_all if h[1] >= cfg.spurious_counter_min_rad_u]

    filled_counters = 0
    for rhm, _, _ in ref_holes:
        matched = any(
            float((rhm & chm).sum()) / max(float(rhm.sum()), 1.0) >= 0.12 for chm, _, _ in cand_holes_all
        )
        if not matched:
            filled_counters += 1

    spurious_counters = 0
    for chm, _, _ in cand_holes:
        matched = any(
            float((chm & rhm).sum()) / max(float(chm.sum()), 1.0) >= 0.12 for rhm, _, _ in ref_holes_all
        )
        if not matched:
            spurious_counters += 1

    width_ratio = med_hw / max(cfg.skippro_median_half_width_u, 1e-3) if med_hw > 0 else 0.0

    return {
        "missing_stroke_count": int(missing_count),
        "broken_stroke_count": int(broken_count),
        "merged_gap_count": int(merged_count),
        "filled_counter_count": int(filled_counters),
        "spurious_counter_count": int(spurious_counters),
        "blob_ratio": round(float(blob_ratio), 3),
        "median_half_width_u": round(float(med_hw), 2),
        "width_ratio": round(float(width_ratio), 3),
    }


def _unit_vec(v: np.ndarray) -> Optional[np.ndarray]:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-6 else None


def compute_vector_quality(
    cmds: Sequence[DrawCmd],
    sdf_2d: Optional[np.ndarray] = None,
    precomputed_sdf_dev: Optional[Tuple[float, float]] = None,
) -> Dict[str, float]:
    """Measure outline craftsmanship (G1 kinks, curvature flips, node density, SDF deviation)."""
    contours = []
    cur_segs = []
    pos = (0.0, 0.0)
    start = (0.0, 0.0)
    on_curve = 0
    total_len = 0.0
    curv_flips = 0

    for op, cp in cmds:
        if op == "moveTo":
            if cur_segs:
                contours.append(cur_segs)
            cur_segs = []
            pos = cp[0]
            start = cp[0]
        elif op == "lineTo":
            p0, p3 = pos, cp[0]
            d = math.hypot(p3[0] - p0[0], p3[1] - p0[1])
            if d > 1e-4:
                cur_segs.append(("L", p0, None, None, p3))
                total_len += d
                on_curve += 1
            pos = p3
        elif op == "curveTo":
            p0, c1, c2, p3 = pos, cp[0], cp[1], cp[2]
            d = (
                math.hypot(c1[0] - p0[0], c1[1] - p0[1])
                + math.hypot(c2[0] - c1[0], c2[1] - c1[1])
                + math.hypot(p3[0] - c2[0], p3[1] - c2[1])
            )
            if d > 1e-4:
                cur_segs.append(("C", p0, c1, c2, p3))
                total_len += 0.75 * d
                on_curve += 1
                v1 = (c1[0] - p0[0], c1[1] - p0[1])
                v2 = (c2[0] - c1[0], c2[1] - c1[1])
                v3 = (p3[0] - c2[0], p3[1] - c2[1])
                cr1 = v1[0] * v2[1] - v1[1] * v2[0]
                cr2 = v2[0] * v3[1] - v2[1] * v3[0]
                if cr1 * cr2 < -1e-2:
                    curv_flips += 1
            pos = p3
        elif op == "closePath":
            if cur_segs:
                if math.hypot(start[0] - pos[0], start[1] - pos[1]) > 1e-3:
                    cur_segs.append(("L", pos, None, None, start))
                    total_len += math.hypot(start[0] - pos[0], start[1] - pos[1])
                    on_curve += 1
                contours.append(cur_segs)
                cur_segs = []
    if cur_segs:
        contours.append(cur_segs)

    g1_kinks = 0
    for segs in contours:
        m = len(segs)
        if m < 2:
            continue
        for i in range(m):
            s_prev = segs[i]
            s_next = segs[(i + 1) % m]
            t_in = np.array(s_prev[4]) - np.array(s_prev[3] if s_prev[0] == "C" else s_prev[1])
            t_out = np.array(s_next[2] if s_next[0] == "C" else s_next[4]) - np.array(s_next[1])
            u_in = _unit_vec(t_in)
            u_out = _unit_vec(t_out)
            if u_in is None or u_out is None:
                continue
            cos_a = float(np.clip(np.dot(u_in, u_out), -1.0, 1.0))
            ang = math.degrees(math.acos(cos_a))
            if 6.0 <= ang <= 25.0:
                g1_kinks += 1

    len_k = max(total_len / 1000.0, 0.1)
    res: Dict[str, float] = {
        "on_curve_nodes": int(on_curve),
        "contour_len_u": round(float(total_len), 1),
        "node_density": round(float(on_curve / len_k), 2),
        "g1_kinks": int(g1_kinks),
        "curv_sign_flips_per_k": round(float(curv_flips / len_k), 2),
        "sdf_max_dev_u": 0.0,
        "sdf_p95_dev_u": 0.0,
    }

    if precomputed_sdf_dev is not None:
        res["sdf_max_dev_u"] = round(float(precomputed_sdf_dev[0]), 3)
        res["sdf_p95_dev_u"] = round(float(precomputed_sdf_dev[1]), 3)
    elif sdf_2d is not None:
        raw_prm = VecParams(pre_sigma_px=0.0, upsample=2)
        iso_polys_raw = sdf_iso_contours_upem(sdf_2d, raw_prm)
        cand_polys = cmds_to_polylines(cmds, step=2.0)
        if iso_polys_raw and cand_polys:
            p_cand = np.vstack(cand_polys)
            cand_tree = cKDTree(p_cand)
            kept_iso: List[np.ndarray] = []
            for poly in iso_polys_raw:
                if abs(signed_area(poly)) < raw_prm.min_hole_u2:
                    continue
                d_poly, _ = cand_tree.query(poly)
                if float(np.median(d_poly)) <= 18.0:
                    kept_iso.append(poly)
            if kept_iso:
                p_iso = np.vstack(kept_iso)
                d1, _ = cand_tree.query(p_iso)
                d2, _ = cKDTree(p_iso).query(p_cand)
                d_all = np.concatenate([d1, d2])
                res["sdf_max_dev_u"] = round(float(d_all.max()), 3)
                res["sdf_p95_dev_u"] = round(float(np.percentile(d_all, 95)), 3)

    return res


def compute_sdf_confidence(
    sdf_2d: np.ndarray,
    pred_logvar_2d: Optional[np.ndarray] = None,
    trunc_px: float = 16.0,
) -> Dict[str, float]:
    """Measure SDF fog instability directly from a 2D `[-1, 1]` SDF array (torch-free)."""
    s = sdf_2d.astype(np.float32)
    gx = cv2.Sobel(s, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(s, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    gnorm = np.sqrt(gx * gx + gy * gy + 1e-8)

    expected = 1.0 / max(trunc_px, 1.0)
    near_zero = np.abs(s) < 0.15
    low_grad = gnorm < (0.55 * expected)
    fog_px = int((near_zero & low_grad).sum())
    band_px = max(int(near_zero.sum()), 1)
    ink_or_band = max(int((s > -0.15).sum()), 1)

    out = {
        "sdf_fog_ratio": round(float(fog_px / band_px), 4),
        "sdf_fog_area_ratio": round(float(fog_px / ink_or_band), 4),
        "sdf_uncert_mean": 0.0,
    }
    if pred_logvar_2d is not None:
        lv_raw = np.asarray(pred_logvar_2d, dtype=np.float32)
        if lv_raw.ndim == 3 and lv_raw.shape[0] == 1:
            lv_raw = lv_raw[0]
        if lv_raw.shape != s.shape:
            raise ValueError(
                f"pred_logvar_2d shape {lv_raw.shape} does not match sdf_2d shape {s.shape}"
            )
        lv = np.clip(lv_raw, -6.0, 2.0)
        if near_zero.any():
            out["sdf_uncert_mean"] = round(float(np.exp(lv[near_zero]).mean()), 4)
    return out


def evaluate_qa_cpu_parts(
    cand_cmds: List[DrawCmd],
    ref_sc_cmds: List[DrawCmd],
    cfg: QAConfig,
    *,
    sdf_2d: Optional[np.ndarray] = None,
    pred_logvar_2d: Optional[np.ndarray] = None,
    exempt_boxes: Optional[Sequence[BBox]] = None,
    repair_phantoms: bool = True,
    precomputed_sdf_dev: Optional[Tuple[float, float]] = None,
) -> Tuple[List[DrawCmd], int, int, Dict[str, float], Dict[str, float], Dict[str, float]]:
    """Process-safe CPU-heavy portion of GlyphQAGateV46."""
    if repair_phantoms:
        cmds_use, n_rep, n_extra = repair_phantom_islands(cand_cmds, ref_sc_cmds, cfg)
    else:
        cmds_use, n_rep, n_extra = cand_cmds, 0, 0

    topo = analyze_topology_and_bulge(cmds_use, ref_sc_cmds, cfg, exempt_boxes=exempt_boxes)
    dev_hint = precomputed_sdf_dev if (n_rep == 0 and precomputed_sdf_dev is not None) else None
    vec_q = compute_vector_quality(cmds_use, sdf_2d=sdf_2d, precomputed_sdf_dev=dev_hint)
    sdf_q = (
        compute_sdf_confidence(sdf_2d, pred_logvar_2d=pred_logvar_2d, trunc_px=cfg.trunc_px)
        if sdf_2d is not None
        else {"sdf_fog_ratio": 0.0, "sdf_fog_area_ratio": 0.0, "sdf_uncert_mean": 0.0}
    )
    return cmds_use, n_rep, n_extra, topo, vec_q, sdf_q


class GateStage(Protocol):
    name: str

    def evaluate(self, ctx: GlyphContext) -> GateVerdict: ...


class StructuralGateStage:
    """Wraps `StructuralGateV3` / `StructuralGateV45` as a composable `GateStage`."""

    name: str = "structural_gate"

    def __init__(self, gate: StructuralGateV3) -> None:
        self.gate = gate

    def evaluate(self, ctx: GlyphContext) -> GateVerdict:
        ok, gm = self.gate.check(
            ctx.cmds, ctx.char, exempt_boxes=ctx.exempt_boxes, check_jp_diff=ctx.check_jp_diff
        )
        reasons = [] if ok else [f"sg:{r}" for r in gm.get("reasons", [gm.get("reason", "structural_gate_fail")])]
        metrics = {f"sg_{k}": float(gm[k]) for k in ("chamfer", "p95", "miss_sc", "miss_cand") if k in gm}
        return GateVerdict(stage=self.name, passed=ok, reasons=reasons, metrics=metrics)


class TopologyGateStage:
    """384 px radical-level topology hard gate as a composable `GateStage`."""

    name: str = "topology_gate"

    def __init__(self, cfg: Optional[QAConfig] = None) -> None:
        self.cfg = cfg or QAConfig()

    def evaluate(self, ctx: GlyphContext) -> GateVerdict:
        topo = analyze_topology_and_bulge(ctx.cmds, ctx.ref_sc_cmds, self.cfg, exempt_boxes=ctx.exempt_boxes)
        reasons: List[str] = []
        if int(ctx.metrics.get("extra_large_strokes", 0)) > 0:
            reasons.append(f"extra_stroke={int(ctx.metrics['extra_large_strokes'])}")
        if topo["missing_stroke_count"] > 0:
            reasons.append(f"missing_stroke={topo['missing_stroke_count']}")
        if topo["broken_stroke_count"] > 0:
            reasons.append(f"broken_stroke={topo['broken_stroke_count']}")
        if topo["merged_gap_count"] > 0:
            reasons.append(f"merged_gap={topo['merged_gap_count']}")
        if topo["filled_counter_count"] > 0:
            reasons.append(f"filled_counter={topo['filled_counter_count']}")
        return GateVerdict(stage=self.name, passed=(len(reasons) == 0), reasons=reasons, metrics=topo)


class GatePipeline:
    """Sequential composition of `GateStage`s returning aggregated pass/reasons/metrics."""

    def __init__(self, stages: Sequence[GateStage] = ()) -> None:
        self.stages: List[GateStage] = list(stages)

    def run(self, ctx: GlyphContext) -> Tuple[bool, List[str], Dict[str, float]]:
        all_reasons: List[str] = []
        all_metrics: Dict[str, float] = {}
        for stage in self.stages:
            verdict = stage.evaluate(ctx)
            ctx.verdicts.append(verdict)
            all_reasons.extend(verdict.reasons)
            all_metrics.update(verdict.metrics)
        ctx.metrics.update(all_metrics)
        return (len(all_reasons) == 0), all_reasons, all_metrics


class GlyphQAGateV46:
    """Combined v4.6 Repair + Hard Gate + Soft Scorer."""

    def __init__(
        self,
        structural_gate: Optional[StructuralGateV3] = None,
        cfg: Optional[QAConfig] = None,
    ) -> None:
        self.structural_gate = structural_gate
        self.cfg = cfg or QAConfig()

    def evaluate(
        self,
        cand_cmds: List[DrawCmd],
        ch: str,
        ref_sc_cmds: List[DrawCmd],
        *,
        sdf_2d: Optional[np.ndarray] = None,
        pred_logvar_2d: Optional[np.ndarray] = None,
        consensus_iou: Optional[float] = None,
        exempt_boxes: Optional[Sequence[BBox]] = None,
        check_jp_diff: bool = True,
        repair_phantoms: bool = True,
        precomputed_sdf_dev: Optional[Tuple[float, float]] = None,
        precomputed_parts: Optional[
            Tuple[List[DrawCmd], int, int, Dict[str, float], Dict[str, float], Dict[str, float]]
        ] = None,
    ) -> QAResult:
        if not cand_cmds:
            return QAResult(passed=False, score=-100.0, hard_reasons=["empty_cmds"], repaired_cmds=[])

        if precomputed_parts is not None:
            cmds_use, n_rep, n_extra, topo, vec_q, sdf_q = precomputed_parts
        else:
            cmds_use, n_rep, n_extra, topo, vec_q, sdf_q = evaluate_qa_cpu_parts(
                cand_cmds,
                ref_sc_cmds,
                self.cfg,
                sdf_2d=sdf_2d,
                pred_logvar_2d=pred_logvar_2d,
                exempt_boxes=exempt_boxes,
                repair_phantoms=repair_phantoms,
                precomputed_sdf_dev=precomputed_sdf_dev,
            )

        hard_reasons: List[str] = []
        if n_extra > 0:
            hard_reasons.append(f"extra_stroke={n_extra}")

        sg_metrics: Dict[str, float] = {}
        if self.structural_gate is not None:
            ok_sg, gm_sg = self.structural_gate.check(
                cmds_use, ch, exempt_boxes=exempt_boxes, check_jp_diff=check_jp_diff
            )
            if not ok_sg:
                for r in gm_sg.get("reasons", [gm_sg.get("reason", "structural_gate_fail")]):
                    hard_reasons.append(f"sg:{r}")
            for k in ("chamfer", "p95", "miss_sc", "miss_cand"):
                if k in gm_sg:
                    sg_metrics[f"sg_{k}"] = float(gm_sg[k])

        if topo["missing_stroke_count"] > 0:
            hard_reasons.append(f"missing_stroke={topo['missing_stroke_count']}")
        if topo["broken_stroke_count"] > 0:
            hard_reasons.append(f"broken_stroke={topo['broken_stroke_count']}")
        if topo["merged_gap_count"] > 0:
            hard_reasons.append(f"merged_gap={topo['merged_gap_count']}")
        if topo["filled_counter_count"] > 0:
            hard_reasons.append(f"filled_counter={topo['filled_counter_count']}")

        c = self.cfg
        pen_blob = c.w_blob * max(0.0, topo["blob_ratio"] - 1.35)
        pen_width = c.w_width_dev * abs(topo["width_ratio"] - 1.0) if topo["width_ratio"] > 0 else 15.0
        pen_kink = c.w_kink * float(vec_q["g1_kinks"])
        pen_flip = c.w_curv_flip * float(vec_q["curv_sign_flips_per_k"])
        pen_node = c.w_node_density * max(0.0, float(vec_q["node_density"]) - 28.0)
        sdf_p95_eff = float(vec_q["sdf_p95_dev_u"]) if sdf_2d is not None else 3.2
        fog_eff = float(sdf_q["sdf_fog_ratio"]) if sdf_2d is not None else 0.035
        unc_eff = float(sdf_q["sdf_uncert_mean"]) if pred_logvar_2d is not None else 0.05
        pen_sdf_dev = c.w_sdf_dev * max(0.0, sdf_p95_eff - 3.2)
        pen_fog = c.w_fog * max(0.0, fog_eff - 0.035)
        pen_unc = c.w_uncert * max(0.0, unc_eff - 0.05)
        pen_counter = (
            c.w_missing_stroke * float(topo["missing_stroke_count"])
            + c.w_filled_counter * float(topo["filled_counter_count"])
            + c.w_spurious_counter * float(topo["spurious_counter_count"])
        )
        bonus_cons = c.w_consensus * float(consensus_iou) if consensus_iou is not None else 0.0

        score = 100.0 + bonus_cons - (
            pen_blob
            + pen_width
            + pen_kink
            + pen_flip
            + pen_node
            + pen_sdf_dev
            + pen_fog
            + pen_unc
            + pen_counter
        )
        if hard_reasons:
            score -= 50.0 * len(hard_reasons)

        metrics: Dict[str, float] = {
            **sg_metrics,
            **topo,
            **vec_q,
            **sdf_q,
            "repaired_phantoms": int(n_rep),
            "extra_large_strokes": int(n_extra),
        }
        if consensus_iou is not None:
            metrics["consensus_iou"] = round(float(consensus_iou), 4)

        return QAResult(
            passed=(len(hard_reasons) == 0),
            score=round(float(score), 3),
            hard_reasons=hard_reasons,
            repaired_cmds=cmds_use,
            repaired_phantoms=n_rep,
            metrics=metrics,
        )
