"""Contour splitting, CFF winding normalization, boolean union, island grouping, and outline stats."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pathops
from fontTools.misc.transform import Transform
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.pointPen import PointToSegmentPen, ReverseContourPointPen, SegmentToPointPen
from fontTools.pens.recordingPen import RecordingPen, RecordingPointPen
from fontTools.pens.transformPen import TransformPen
from shapely.geometry import Polygon

from cns.geometry.types import BBox, DrawCmd


def split_cmds_into_contours(cmds: List[DrawCmd]) -> List[List[DrawCmd]]:
    """Split a flat DrawCmd sequence into closed contour DrawCmd lists."""
    contours: List[List[DrawCmd]] = []
    curr: List[DrawCmd] = []
    for op, pts in cmds:
        curr.append((op, list(pts)))
        if op in ("closePath", "endPath"):
            if curr:
                contours.append(curr)
                curr = []
    if curr:
        contours.append(curr)
    return contours


def cmds_to_bbox(cmds: List[DrawCmd]) -> Optional[BBox]:
    """Compute exact (xmin, ymin, xmax, ymax) bounding box of a DrawCmd list."""
    if not cmds:
        return None
    bp = BoundsPen(None)
    for op, pts in cmds:
        getattr(bp, op)(*pts)
    return bp.bounds


def transform_cmds(cmds: List[DrawCmd], tx: Transform) -> List[DrawCmd]:
    rec = RecordingPen()
    tpen = TransformPen(rec, tx)
    for op, pts in cmds:
        getattr(tpen, op)(*pts)
    return [(op, [(round(float(x), 1), round(float(y), 1)) for x, y in pts]) for op, pts in rec.value]


def align_cmds_to_bbox(cmds: List[DrawCmd], ref_cmds: List[DrawCmd]) -> List[DrawCmd]:
    """Affinely map `cmds` bounding box onto `ref_cmds` bounding box for translation/scale invariance."""
    b1 = cmds_to_bbox(cmds)
    b2 = cmds_to_bbox(ref_cmds)
    if b1 is None or b2 is None:
        return cmds
    w1, h1 = max(b1[2] - b1[0], 1.0), max(b1[3] - b1[1], 1.0)
    w2, h2 = max(b2[2] - b2[0], 1.0), max(b2[3] - b2[1], 1.0)
    sx, sy = w2 / w1, h2 / h1
    tx = b2[0] - b1[0] * sx
    ty = b2[1] - b1[1] * sy
    return transform_cmds(cmds, Transform(sx, 0.0, 0.0, sy, tx, ty))


def draw_cmds_to_pen(cmds: List[DrawCmd], pen) -> None:
    """Replay DrawCmds onto any fontTools segment pen with integer rounding for CFF stability."""
    for op, pts in cmds:
        if op == "moveTo":
            pen.moveTo((int(round(pts[0][0])), int(round(pts[0][1]))))
        elif op == "lineTo":
            pen.lineTo((int(round(pts[0][0])), int(round(pts[0][1]))))
        elif op == "curveTo":
            pen.curveTo(
                (int(round(pts[0][0])), int(round(pts[0][1]))),
                (int(round(pts[1][0])), int(round(pts[1][1]))),
                (int(round(pts[2][0])), int(round(pts[2][1]))),
            )
        elif op == "closePath":
            pen.closePath()
        elif op == "endPath":
            pen.endPath()


def flatten_contour_poly(c_cmds: List[DrawCmd], step_upem: float = 16.0) -> Tuple[np.ndarray, float]:
    """Flatten a closed contour DrawCmd list to dense polyline + exact signed area in UPEM."""
    pts: List[Tuple[float, float]] = []
    curr = (0.0, 0.0)
    for op, cpts in c_cmds:
        if op == "moveTo":
            curr = cpts[0]
            pts.append(curr)
        elif op == "lineTo":
            curr = cpts[0]
            pts.append(curr)
        elif op == "curveTo":
            p0 = np.array(curr, dtype=np.float64)
            p1 = np.array(cpts[0], dtype=np.float64)
            p2 = np.array(cpts[1], dtype=np.float64)
            p3 = np.array(cpts[2], dtype=np.float64)
            chord = float(np.linalg.norm(p3 - p0))
            n_seg = max(3, min(16, int(chord / step_upem) + 1))
            for t in np.linspace(0.0, 1.0, n_seg + 1)[1:]:
                u = 1.0 - t
                q = (u ** 3) * p0 + 3.0 * (u ** 2) * t * p1 + 3.0 * u * (t ** 2) * p2 + (t ** 3) * p3
                pts.append((float(q[0]), float(q[1])))
            curr = cpts[2]

    if len(pts) < 3:
        return np.zeros((0, 2), dtype=np.float64), 0.0
    arr = np.array(pts, dtype=np.float64)
    if np.linalg.norm(arr[0] - arr[-1]) < 1e-3 and len(arr) > 3:
        arr = arr[:-1]
    x, y = arr[:, 0], arr[:, 1]
    area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    return arr, area


def reverse_contour_cmds(c_cmds: List[DrawCmd]) -> List[DrawCmd]:
    """Reverse the winding direction of a single closed contour DrawCmd list cleanly."""
    if not c_cmds:
        return c_cmds
    rp = RecordingPointPen()
    s2p = SegmentToPointPen(rp)
    for op, pts in c_cmds:
        getattr(s2p, op)(*pts)

    rec = RecordingPen()
    p2s = PointToSegmentPen(rec)
    rev = ReverseContourPointPen(p2s)
    rp.replay(rev)
    out = [(op, [(float(x), float(y)) for x, y in pts]) for op, pts in rec.value]
    if out and out[-1][0] != "closePath":
        out.append(("closePath", []))
    return out


def ensure_cff_winding(contours_cmds: List[List[DrawCmd]]) -> List[List[DrawCmd]]:
    """
    Guarantee OpenType CFF PostScript winding via topological polygon containment depth:
      even nesting depth -> CCW (signed area > 0)
      odd nesting depth  -> CW  (signed area < 0)
    """
    polys: List[Optional[Polygon]] = []
    areas: List[float] = []
    valid_contours: List[List[DrawCmd]] = []

    for c_cmds in contours_cmds:
        pts, area = flatten_contour_poly(c_cmds)
        if len(pts) < 3 or abs(area) < 10.0:
            continue
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        polys.append(poly)
        areas.append(area)
        valid_contours.append(c_cmds)

    n = len(valid_contours)
    if n == 0:
        return []

    fixed: List[List[DrawCmd]] = []
    for i in range(n):
        pi = polys[i]
        rep_pt = pi.representative_point() if pi is not None and not pi.is_empty else None
        depth = 0
        if rep_pt is not None:
            for j in range(n):
                if i == j or abs(areas[j]) <= abs(areas[i]):
                    continue
                pj = polys[j]
                if pj is not None and pj.contains(rep_pt):
                    depth += 1
        want_ccw = (depth % 2 == 0)
        is_ccw = areas[i] > 0.0
        fixed.append(valid_contours[i] if (want_ccw == is_ccw) else reverse_contour_cmds(valid_contours[i]))
    return fixed


def pathops_path_to_contours(path: pathops.Path) -> List[List[DrawCmd]]:
    """Extract clean closed contour DrawCmd lists from a skia-pathops Path."""
    out: List[List[DrawCmd]] = []
    for contour in path.contours:
        rec = RecordingPen()
        contour.draw(rec)
        c_cmds = [(op, [(float(x), float(y)) for x, y in pts]) for op, pts in rec.value]
        if c_cmds:
            if c_cmds[-1][0] != "closePath":
                c_cmds.append(("closePath", []))
            out.append(c_cmds)
    return out


def boolean_union_cmds(contour_lists: Sequence[List[DrawCmd]]) -> List[DrawCmd]:
    """Clean Skia boolean union across component DrawCmd lists, preserving holes & CFF winding."""
    merged_path = pathops.Path()
    pen = merged_path.getPen()
    for cmds in contour_lists:
        for op, pts in cmds:
            getattr(pen, op)(*pts)
    merged_path.simplify(fix_winding=True, keep_starting_points=True, clockwise=False)
    contours = ensure_cff_winding(pathops_path_to_contours(merged_path))
    flat: List[DrawCmd] = []
    for c in contours:
        flat.extend(c)
    return flat


@dataclass
class ContourIsland:
    """Connected ink component: 1 outer CCW contour + all enclosed CW hole contours."""

    cmds: List[DrawCmd]
    bbox: BBox
    poly: Polygon
    cx: float
    cy: float
    area: float


def cmds_to_islands(cmds: List[DrawCmd]) -> List[ContourIsland]:
    """Group CFF contours into topological islands (outer + enclosed holes)."""
    contours = ensure_cff_winding(split_cmds_into_contours(cmds))
    if not contours:
        return []

    polys: List[Polygon] = []
    areas: List[float] = []
    for c in contours:
        pts, a = flatten_contour_poly(c, step_upem=16.0)
        poly = Polygon(pts) if len(pts) >= 3 else Polygon()
        if not poly.is_valid:
            poly = poly.buffer(0)
        polys.append(poly)
        areas.append(a)

    outer_idx = [i for i, a in enumerate(areas) if a > 0]
    hole_idx = [i for i, a in enumerate(areas) if a <= 0]
    groups: Dict[int, List[int]] = {oi: [oi] for oi in outer_idx}

    for hi in hole_idx:
        rep = polys[hi].representative_point() if not polys[hi].is_empty else None
        best_oi = None
        best_area = float("inf")
        if rep is not None:
            for oi in outer_idx:
                if abs(areas[oi]) > abs(areas[hi]) and abs(areas[oi]) < best_area:
                    if polys[oi].contains(rep):
                        best_area = abs(areas[oi])
                        best_oi = oi
        if best_oi is not None:
            groups[best_oi].append(hi)
        elif outer_idx:
            groups[outer_idx[0]].append(hi)

    islands: List[ContourIsland] = []
    for oi, idxs in groups.items():
        merged_cmds: List[DrawCmd] = []
        merged_poly = polys[oi]
        for idx in idxs:
            merged_cmds.extend(contours[idx])
            if idx != oi and not polys[idx].is_empty:
                try:
                    merged_poly = merged_poly.difference(polys[idx])
                except Exception:
                    pass
        bb = cmds_to_bbox(merged_cmds) or (0.0, 0.0, 100.0, 100.0)
        cx = 0.5 * (bb[0] + bb[2])
        cy = 0.5 * (bb[1] + bb[3])
        islands.append(
            ContourIsland(
                cmds=merged_cmds,
                bbox=bb,
                poly=merged_poly,
                cx=cx,
                cy=cy,
                area=float(merged_poly.area),
            )
        )
    return islands


def count_outline_stats(cmds: List[DrawCmd]) -> dict:
    """Count on-curve nodes, curveTo ops, lineTo ops, and mid-stem nodes on long near-axis edges."""
    on_curve = 0
    n_line = 0
    n_curve = 0
    mid_stem_nodes = 0
    contours = split_cmds_into_contours(cmds)

    for c in contours:
        curr = (0.0, 0.0)
        segs = []
        for op, pts in c:
            if op == "moveTo":
                curr = pts[0]
            elif op == "lineTo":
                on_curve += 1
                n_line += 1
                segs.append((curr, pts[0], "line"))
                curr = pts[0]
            elif op == "curveTo":
                on_curve += 1
                n_curve += 1
                segs.append((curr, pts[2], "curve"))
                curr = pts[2]
        for i in range(len(segs)):
            p0, p1, _ = segs[i]
            p1b, p2, _ = segs[(i + 1) % len(segs)]
            v1 = np.array(p1) - np.array(p0)
            v2 = np.array(p2) - np.array(p1b)
            l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if l1 >= 45.0 and l2 >= 45.0:
                ang1 = abs(np.degrees(np.arctan2(v1[1], v1[0])))
                ang2 = abs(np.degrees(np.arctan2(v2[1], v2[0])))
                cos_a = float(np.dot(v1, v2) / (l1 * l2))
                same_h = (ang1 < 1.5 or abs(ang1 - 180) < 1.5) and (ang2 < 1.5 or abs(ang2 - 180) < 1.5)
                same_v = (abs(ang1 - 90) < 1.5) and (abs(ang2 - 90) < 1.5)
                if cos_a > 0.99985 and (same_h or same_v):
                    mid_stem_nodes += 1

    return {
        "on_curve_nodes": on_curve,
        "line_ops": n_line,
        "curve_ops": n_curve,
        "contours": len(contours),
        "mid_stem_nodes": mid_stem_nodes,
    }
