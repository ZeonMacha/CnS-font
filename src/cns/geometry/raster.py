"""Platform-independent glyph rasterization, UPEM box masks, and medial skeleton extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from skimage.morphology import skeletonize

from cns.geometry.contours import split_cmds_into_contours
from cns.geometry.types import BBox, DrawCmd


def rasterize_cmds(
    cmds: List[DrawCmd],
    canvas_size: int = 128,
    padding: float = 100.0,
) -> np.ndarray:
    """
    Rasterize 1000-UPEM DrawCmds into a binary mask (bool) using cv2.fillPoly
    over flattened cubic Béziers (100% platform-independent, exact zh-Hans!).
    """
    mask = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    if not cmds:
        return mask.astype(bool)

    scale = canvas_size / (1000.0 + 2.0 * padding)

    def to_px(pt: Tuple[float, float]) -> Tuple[float, float]:
        px = (pt[0] + padding) * scale
        py = (880.0 + padding - pt[1]) * scale
        return px, py

    contours = split_cmds_into_contours(cmds)
    poly_items: List[Tuple[float, bool, np.ndarray]] = []

    for c_cmds in contours:
        pts: List[Tuple[float, float]] = []
        start_upem = (0.0, 0.0)
        curr_upem = (0.0, 0.0)
        area_upem = 0.0
        for op, cpts in c_cmds:
            if op == "moveTo":
                start_upem = curr_upem = cpts[0]
                pts.append(to_px(curr_upem))
            elif op == "lineTo":
                p1 = cpts[0]
                area_upem += curr_upem[0] * p1[1] - p1[0] * curr_upem[1]
                curr_upem = p1
                pts.append(to_px(p1))
            elif op == "curveTo":
                p0 = np.array(curr_upem, dtype=np.float64)
                p1 = np.array(cpts[0], dtype=np.float64)
                p2 = np.array(cpts[1], dtype=np.float64)
                p3 = np.array(cpts[2], dtype=np.float64)
                chord = float(np.linalg.norm(p3 - p0))
                n_seg = max(4, min(16, int(chord / 18.0) + 2))
                ts = np.linspace(0.0, 1.0, n_seg + 1)[1:]
                prev = curr_upem
                for t in ts:
                    u = 1.0 - t
                    q = (u ** 3) * p0 + 3.0 * (u ** 2) * t * p1 + 3.0 * u * (t ** 2) * p2 + (t ** 3) * p3
                    qt = (float(q[0]), float(q[1]))
                    area_upem += prev[0] * qt[1] - qt[0] * prev[1]
                    prev = qt
                    pts.append(to_px(qt))
                curr_upem = (float(p3[0]), float(p3[1]))
            elif op == "closePath":
                area_upem += curr_upem[0] * start_upem[1] - start_upem[0] * curr_upem[1]

        if len(pts) < 3:
            continue
        arr = np.round(np.array(pts, dtype=np.float32)).astype(np.int32)
        poly_items.append((abs(area_upem), area_upem >= 0.0, arr))

    poly_items.sort(key=lambda item: -item[0])
    for _, is_pos, arr in poly_items:
        cv2.fillPoly(mask, [arr], 255 if is_pos else 0)
    return mask > 0


def cmds_iou(cmds_a: List[DrawCmd], cmds_b: List[DrawCmd], size: int = 96) -> float:
    """Compute exact polygon IoU between two 1000-UPEM DrawCmd glyphs."""
    ma = rasterize_cmds(cmds_a, canvas_size=size)
    mb = rasterize_cmds(cmds_b, canvas_size=size)
    inter = int((ma & mb).sum())
    union = int((ma | mb).sum())
    return inter / float(max(union, 1))


def upem_box_to_mask(box: BBox, canvas_size: int = 160, padding: float = 80.0, margin_u: float = 18.0) -> np.ndarray:
    """Convert a 1000-UPEM BBox `(x0, y0, x1, y1)` into a boolean mask on `(canvas_size, canvas_size)`."""
    scale = canvas_size / (1000.0 + 2.0 * padding)
    x0 = int(np.clip(np.floor((box[0] - margin_u + padding) * scale), 0, canvas_size - 1))
    x1 = int(np.clip(np.ceil((box[2] + margin_u + padding) * scale), 0, canvas_size))
    y_top = int(np.clip(np.floor((880.0 + padding - (box[3] + margin_u)) * scale), 0, canvas_size - 1))
    y_bot = int(np.clip(np.ceil((880.0 + padding - (box[1] - margin_u)) * scale), 0, canvas_size))
    m = np.zeros((canvas_size, canvas_size), dtype=bool)
    if x1 > x0 and y_bot > y_top:
        m[y_top:y_bot, x0:x1] = True
    return m


@dataclass
class CleanSkeleton:
    """BBox-independent medial skeleton and topological summary at `(S x S)` grid."""

    skel: np.ndarray
    dt_upem: np.ndarray
    hole_count: int
    island_count: int
    junction_count: int
    endpoint_count: int
    canvas_size: int
    padding: float


def extract_clean_skeleton(
    cmds: List[DrawCmd],
    canvas_size: int = 160,
    padding: float = 80.0,
) -> CleanSkeleton:
    """Extract stabilized medial-axis skeleton + distance transform (in UPEM) + topological invariants."""
    raw = rasterize_cmds(cmds, canvas_size=canvas_size, padding=padding).astype(np.uint8)
    if not raw.any():
        empty_b = np.zeros((canvas_size, canvas_size), dtype=bool)
        empty_f = np.full((canvas_size, canvas_size), 999.0, dtype=np.float32)
        return CleanSkeleton(empty_b, empty_f, 0, 0, 0, 0, canvas_size, padding)

    dt_in = edt(raw)
    med = float(np.median(dt_in[dt_in > 0]))
    if med > 2.2:
        core = (dt_in >= max(0.9, med * 0.38)).astype(np.uint8)
        if int(core.sum()) < 12:
            core = raw
    else:
        core = raw

    skel = skeletonize(core > 0)
    upem_per_px = (1000.0 + 2.0 * padding) / float(canvas_size)
    dt_upem = (edt(~skel) * upem_per_px).astype(np.float32) if skel.any() else np.full((canvas_size, canvas_size), 999.0, dtype=np.float32)

    num_bg, _ = cv2.connectedComponents(1 - core, connectivity=4)
    hole_count = max(0, int(num_bg) - 2)
    num_fg, _ = cv2.connectedComponents(raw, connectivity=8)
    island_count = max(0, int(num_fg) - 1)

    if skel.any():
        k3 = np.ones((3, 3), dtype=np.uint8)
        neigh = cv2.filter2D(skel.astype(np.uint8), -1, k3, borderType=cv2.BORDER_CONSTANT) - 1
        ep_mask = (skel & (neigh == 1)).astype(np.uint8)
        jc_mask = (skel & (neigh >= 3)).astype(np.uint8)
        endpoint_count = max(0, int(cv2.connectedComponents(ep_mask, connectivity=8)[0]) - 1)
        junction_count = max(0, int(cv2.connectedComponents(jc_mask, connectivity=8)[0]) - 1)
    else:
        endpoint_count, junction_count = 0, 0

    return CleanSkeleton(
        skel=skel,
        dt_upem=dt_upem,
        hole_count=hole_count,
        island_count=island_count,
        junction_count=junction_count,
        endpoint_count=endpoint_count,
        canvas_size=canvas_size,
        padding=padding,
    )
