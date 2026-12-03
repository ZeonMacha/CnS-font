"""Legacy marching-squares / Tikhonov cubic vectorizer (`marching_cubes`)."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import zoom
from skimage.measure import approximate_polygon, find_contours

from cns.geometry.types import CanvasSpec, DrawCmd
from cns.vectorize.protocol import VecResult, register_vectorizer


def _ensure_cff_winding_from_sdf(
    pts_upem: np.ndarray,
    contour_rc: np.ndarray,
    sdf_padded: np.ndarray,
) -> np.ndarray:
    if len(pts_upem) < 4:
        return pts_upem
    step = max(1, len(pts_upem) // 24)
    votes = 0.0
    h, w = sdf_padded.shape
    for i in range(0, len(pts_upem) - 1, step):
        j = (i + 1) % (len(pts_upem) - 1)
        dx = pts_upem[j, 0] - pts_upem[i, 0]
        dy = pts_upem[j, 1] - pts_upem[i, 1]
        norm_len = np.hypot(dx, dy)
        if norm_len < 1e-4:
            continue
        nx_upem, ny_upem = -dy / norm_len, dx / norm_len
        r = int(np.clip(round(contour_rc[i, 0]), 1, h - 2))
        c = int(np.clip(round(contour_rc[i, 1]), 1, w - 2))
        dsdf_dx = float(sdf_padded[r, c + 1] - sdf_padded[r, c - 1])
        dsdf_dy = float(-(sdf_padded[r + 1, c] - sdf_padded[r - 1, c]))
        votes += nx_upem * dsdf_dx + ny_upem * dsdf_dy
    if votes < 0.0:
        return pts_upem[::-1].copy()
    return pts_upem


def _detect_split_anchors(pts: np.ndarray, angle_thresh_deg: float = 26.0, lookahead: int = 3) -> List[int]:
    n = len(pts)
    if n <= 6:
        return sorted({0, n // 3, (2 * n) // 3})
    la = min(lookahead, max(1, n // 8))
    angles = np.zeros(n, dtype=np.float32)
    for i in range(n):
        v1 = pts[i] - pts[(i - la) % n]
        v2 = pts[(i + la) % n] - pts[i]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-3 or n2 < 1e-3:
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles[i] = float(np.degrees(np.arccos(cos_a)))
    corners: List[int] = []
    for i in range(n):
        if angles[i] >= angle_thresh_deg:
            win = [angles[(i + k) % n] for k in range(-la, la + 1)]
            if angles[i] >= max(win) - 1e-5:
                if not corners or (i - corners[-1]) >= la:
                    corners.append(i)
    if len(corners) >= 2 and (corners[0] + n - corners[-1]) < la:
        if angles[corners[-1]] > angles[corners[0]]:
            corners.pop(0)
        else:
            corners.pop(-1)
    if len(corners) == 0:
        c0 = int(np.argmax(angles))
        corners = sorted({c0, (c0 + n // 3) % n, (c0 + (2 * n) // 3) % n})
    elif len(corners) == 1:
        c0 = corners[0]
        corners = sorted({c0, (c0 + n // 3) % n, (c0 + (2 * n) // 3) % n})
    elif len(corners) == 2:
        c0, c1 = corners[0], corners[1]
        gap1 = c1 - c0
        gap2 = n - gap1
        mid = (c0 + gap1 // 2) % n if gap1 >= gap2 else (c1 + gap2 // 2) % n
        corners = sorted({c0, c1, mid})
    return corners


def _fit_bounded_cubic(segment: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    p0, p3 = segment[0], segment[-1]
    chord_vec = p3 - p0
    chord_len = float(np.linalg.norm(chord_vec))
    m = len(segment)
    if m <= 2 or chord_len < 1e-3:
        return p0 + chord_vec / 3.0, p0 + 2.0 * chord_vec / 3.0, 0.0
    diffs = np.linalg.norm(np.diff(segment, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(diffs)])
    arc_len = float(cum[-1])
    if arc_len < 1e-3:
        return p0 + chord_vec / 3.0, p0 + 2.0 * chord_vec / 3.0, 0.0
    t = cum / arc_len
    b0 = (1.0 - t) ** 3
    b1 = 3.0 * ((1.0 - t) ** 2) * t
    b2 = 3.0 * (1.0 - t) * (t ** 2)
    b3 = t ** 3
    p1_lin = p0 + chord_vec / 3.0
    p2_lin = p0 + 2.0 * chord_vec / 3.0
    if m >= 5:
        rhs = segment[1:-1] - b0[1:-1, None] * p0 - b3[1:-1, None] * p3
        a_mat = np.stack([b1[1:-1], b2[1:-1]], axis=1)
        reg = 1e-2
        ata = a_mat.T @ a_mat + reg * np.eye(2)
        target_prior = np.stack([p1_lin, p2_lin], axis=0)
        atb = a_mat.T @ rhs + reg * target_prior
        sol = np.linalg.solve(ata, atb)
        p1, p2 = sol[0], sol[1]
        max_handle = 0.60 * arc_len
        if np.linalg.norm(p1 - p0) > max_handle or np.linalg.norm(p2 - p3) > max_handle:
            t_start = segment[min(2, m - 1)] - p0
            t_end = p3 - segment[max(0, m - 3)]
            p1 = p0 + (t_start / max(float(np.linalg.norm(t_start)), 1e-4)) * (arc_len / 3.0)
            p2 = p3 - (t_end / max(float(np.linalg.norm(t_end)), 1e-4)) * (arc_len / 3.0)
    else:
        p1, p2 = p1_lin, p2_lin
    fitted = b0[:, None] * p0 + b1[:, None] * p1 + b2[:, None] * p2 + b3[:, None] * p3
    max_err = float(np.linalg.norm(fitted - segment, axis=1).max())
    return p1, p2, max_err


def _fit_segment_recursive(
    segment: np.ndarray,
    max_err_upem: float = 0.85,
    line_tol_upem: float = 0.9,
    depth: int = 0,
) -> List[DrawCmd]:
    if len(segment) < 2:
        return []
    p0, p3 = segment[0], segment[-1]
    chord_vec = p3 - p0
    chord_len = float(np.linalg.norm(chord_vec))
    if len(segment) == 2 or (chord_len < 2.5 and depth >= 2):
        if chord_len < 0.2:
            return []
        return [("lineTo", [(float(p3[0]), float(p3[1]))])]
    if chord_len > 1e-3:
        unit = chord_vec / chord_len
        rel = segment - p0
        perp = np.abs(rel[:, 0] * (-unit[1]) + rel[:, 1] * unit[0])
        if float(perp.max()) <= line_tol_upem:
            return [("lineTo", [(float(p3[0]), float(p3[1]))])]
    p1, p2, err = _fit_bounded_cubic(segment)
    if err <= max_err_upem or depth >= 5 or len(segment) <= 3:
        return [
            (
                "curveTo",
                [
                    (float(p1[0]), float(p1[1])),
                    (float(p2[0]), float(p2[1])),
                    (float(p3[0]), float(p3[1])),
                ],
            )
        ]
    mid = len(segment) // 2
    return _fit_segment_recursive(segment[: mid + 1], max_err_upem, line_tol_upem, depth + 1) + _fit_segment_recursive(
        segment[mid:], max_err_upem, line_tol_upem, depth + 1
    )


def _snap_orthogonal_segments(pts: np.ndarray, corners: List[int], ortho_tol_deg: float = 1.9) -> np.ndarray:
    out = pts.copy()
    nc = len(corners)
    n = len(pts)
    for k in range(nc):
        i0 = corners[k]
        i1 = corners[(k + 1) % nc]
        seg_idx = [i % n for i in range(i0, i1 + 1 if i1 > i0 else i1 + n + 1)]
        if len(seg_idx) < 2:
            continue
        seg = pts[seg_idx]
        v = seg[-1] - seg[0]
        length = float(np.linalg.norm(v))
        if length < 16.0:
            continue
        unit = v / length
        perp = np.abs((seg - seg[0])[:, 0] * (-unit[1]) + (seg - seg[0])[:, 1] * unit[0])
        if float(perp.max()) > 1.5:
            continue
        ang = abs(np.degrees(np.arctan2(v[1], v[0])))
        if ang <= ortho_tol_deg or abs(ang - 180.0) <= ortho_tol_deg:
            out[seg_idx, 1] = round(float(np.median(seg[:, 1])), 1)
        elif abs(ang - 90.0) <= ortho_tol_deg:
            out[seg_idx, 0] = round(float(np.median(seg[:, 0])), 1)
    return out


def sdf_to_cff_commands(
    sdf: np.ndarray,
    base_spec: CanvasSpec,
    upsample_factor: int = 4,
    min_contour_area_upem: float = 40.0,
) -> List[DrawCmd]:
    """Extract sub-pixel zero-level-set contours from SDF and convert to CFF commands."""
    arr = np.asarray(sdf, dtype=np.float32)
    if arr.ndim != 2 or min(arr.shape) < 2:
        raise ValueError(f"Expected 2D SDF array with shape >= (2, 2), got {arr.shape}")
    up = max(1, int(upsample_factor))
    sdf_hi = zoom(arr, up, order=3) if up > 1 else arr
    pad = 2
    sdf_padded = np.pad(sdf_hi, pad, mode="constant", constant_values=-1.0)
    hi_spec = CanvasSpec(
        canvas_size=int(sdf_hi.shape[0]),
        em_ratio=base_spec.em_ratio,
        upem=base_spec.upem,
        cjk_ascender=base_spec.cjk_ascender,
    )
    all_cmds: List[DrawCmd] = []
    for rc_pad in find_contours(sdf_padded, level=0.0):
        if len(rc_pad) < 8:
            continue
        px = rc_pad[:, 1] - pad
        py = rc_pad[:, 0] - pad
        x_upem, y_upem = hi_spec.canvas_to_upem(px, py)
        pts = np.stack([x_upem, y_upem], axis=1)
        area = 0.5 * abs(
            float(np.dot(pts[:, 0], np.roll(pts[:, 1], -1)) - np.dot(pts[:, 1], np.roll(pts[:, 0], -1)))
        )
        if area < min_contour_area_upem:
            continue
        pts = _ensure_cff_winding_from_sdf(pts, rc_pad, sdf_padded)
        pts_poly = approximate_polygon(pts, tolerance=0.30)
        pts_open = pts_poly[:-1] if (len(pts_poly) > 2 and np.linalg.norm(pts_poly[0] - pts_poly[-1]) < 0.5) else pts_poly
        if len(pts_open) < 4:
            continue
        corners = _detect_split_anchors(pts_open, angle_thresh_deg=26.0)
        pts_snapped = _snap_orthogonal_segments(pts_open, corners)
        n = len(pts_snapped)
        nc = len(corners)
        start_pt = pts_snapped[corners[0]]
        all_cmds.append(("moveTo", [(round(float(start_pt[0]), 1), round(float(start_pt[1]), 1))]))
        for k in range(nc):
            i0 = corners[k]
            i1 = corners[(k + 1) % nc]
            seg_idx = [i % n for i in range(i0, i1 + 1 if i1 > i0 else i1 + n + 1)]
            for op, cpts in _fit_segment_recursive(pts_snapped[seg_idx]):
                all_cmds.append((op, [(round(cx, 1), round(cy, 1)) for cx, cy in cpts]))
        all_cmds.append(("closePath", []))
    return all_cmds


@register_vectorizer("marching_cubes")
class MarchingCubesVectorizer:
    """Registered legacy marching-squares + Tikhonov cubic vectorizer."""

    name: str = "marching_cubes"

    def __init__(
        self,
        spec: Optional[CanvasSpec] = None,
        upsample_factor: int = 3,
        min_contour_area_upem: float = 40.0,
    ) -> None:
        self.spec = spec or CanvasSpec(canvas_size=256, em_ratio=1000.0 / 1192.0)
        self.upsample_factor = upsample_factor
        self.min_contour_area_upem = min_contour_area_upem

    def vectorize(self, sdf: np.ndarray) -> VecResult:
        cmds = sdf_to_cff_commands(
            sdf,
            self.spec,
            upsample_factor=self.upsample_factor,
            min_contour_area_upem=self.min_contour_area_upem,
        )
        return VecResult(cmds=cmds, stats={"contours": sum(1 for op, _ in cmds if op == "moveTo")})
