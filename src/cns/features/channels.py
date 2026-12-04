"""Deskinned input feature channels (torch-free single source of truth)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
from skimage.morphology import skeletonize

from cns.geometry.raster import rasterize_cmds
from cns.geometry.sdf import mask_to_normalized_sdf
from cns.geometry.types import DrawCmd
from cns.linguistics.ids import SIMPLIFIED_RADICAL_FAMILIES


def build_deskinned_channels(
    cmds_light: List[DrawCmd],
    canvas_size: int = 256,
    padding: float = 96.0,
    trunc_px: float = 16.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build 4-channel deskinned spatial maps: `(sdf_light, dt_skel_u, cos2t, sin2t)`."""
    s_hi = canvas_size * 2
    mask_hi = rasterize_cmds(cmds_light, canvas_size=s_hi, padding=padding)
    sdf_light = mask_to_normalized_sdf(mask_hi, canvas_size, trunc_px=trunc_px).astype(np.float32)

    mask_lo = rasterize_cmds(cmds_light, canvas_size=canvas_size, padding=padding)
    skel = skeletonize(mask_lo)
    upem_per_px = (1000.0 + 2.0 * padding) / float(canvas_size)
    if skel.any():
        dt_skel_u = (edt(~skel) * upem_per_px).astype(np.float32)
    else:
        dt_skel_u = np.full((canvas_size, canvas_size), 255.0, dtype=np.float32)

    dt_smooth = cv2.GaussianBlur(dt_skel_u, (5, 5), sigmaX=1.2)
    gx = cv2.Sobel(dt_smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(dt_smooth, cv2.CV_32F, 0, 1, ksize=3)
    norm2 = gx * gx + gy * gy + 1e-6
    decay = np.exp(-dt_skel_u / 65.0).astype(np.float32)
    cos2t = (((gy * gy) - (gx * gx)) / norm2 * decay).astype(np.float32)
    sin2t = ((-2.0 * gx * gy) / norm2 * decay).astype(np.float32)
    return sdf_light, dt_skel_u, cos2t, sin2t


def pack_input_tensor(
    sdf_light: np.ndarray,
    dt_skel_u: np.ndarray,
    cos2t: np.ndarray,
    sin2t: np.ndarray,
    uniform_half_width_u: float = 40.0,
    canvas_size: int = 256,
    padding: float = 96.0,
    trunc_px: float = 16.0,
    sdf_shift: float = 0.0,
    radical_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Assemble `(4, S, S)` or `(5, S, S)` float32 input tensor."""
    upem_per_px = (1000.0 + 2.0 * padding) / float(canvas_size)
    trunc_u = trunc_px * upem_per_px
    ch0 = np.clip(sdf_light + sdf_shift, -1.0, 1.0)
    ch1 = np.clip((uniform_half_width_u - dt_skel_u) / max(trunc_u, 1e-3), -1.0, 1.0)
    planes = [ch0, ch1, cos2t, sin2t]
    if radical_mask is not None:
        planes.append(radical_mask.astype(np.float32))
    return np.stack(planes, axis=0).astype(np.float32)


def build_radical_mask_channel(
    ch: str,
    ids_map: Dict[str, str],
    canvas_size: int = 256,
) -> np.ndarray:
    """Build coarse 5th conditioning channel `[S, S]` in `[0, 1]` for target simplified & curved radicals."""
    mask = np.zeros((canvas_size, canvas_size), dtype=np.float32)
    target_set = set(SIMPLIFIED_RADICAL_FAMILIES) | {"糸", "糹", "言", "金", "釒", "食", "飠", "子", "了"}

    # Standalone high-curvature characters (e.g. 子, 了, 承)
    if ch in ("子", "了", "承"):
        mask[:] = 0.85
        return mask

    seq = ids_map.get(ch, "")
    if not seq or len(seq) < 2:
        return mask

    op = seq[0]
    comps = seq[1:]
    first_hit = comps[0] in target_set
    # Curved 子/了 can sit in secondary/bottom/right/inner positions (e.g. 好=⿰女子, 字=⿱宀子, 存=⿸𠂇子, 孖=⿰子子)
    curved_set = {"子", "了"}
    rest_has_curved = any(c in curved_set for c in comps[1:])

    if not first_hit and not rest_has_curved:
        return mask

    coords = np.linspace(0.0, 1.0, canvas_size, dtype=np.float32)
    if op == "⿰":
        if first_hit:
            col = 1.0 / (1.0 + np.exp((coords - 0.44) * 20.0))
            mask = np.maximum(mask, col[None, :])
        if rest_has_curved:
            col_r = 1.0 / (1.0 + np.exp((0.52 - coords) * 20.0))
            mask = np.maximum(mask, col_r[None, :])
    elif op in ("⿱", "⿳"):
        if first_hit:
            row = 1.0 / (1.0 + np.exp((coords - 0.44) * 20.0))
            mask = np.maximum(mask, row[:, None])
        if rest_has_curved:
            row_b = 1.0 / (1.0 + np.exp((0.48 - coords) * 20.0))
            mask = np.maximum(mask, row_b[:, None])
    elif op == "⿸":
        if first_hit:
            yy, xx = np.meshgrid(
                np.linspace(-1.0, 1.0, canvas_size, dtype=np.float32),
                np.linspace(-1.0, 1.0, canvas_size, dtype=np.float32),
                indexing="ij",
            )
            r = np.maximum(np.abs(xx), np.abs(yy))
            mask = np.maximum(mask, np.clip((r - 0.55) / 0.25, 0.0, 1.0))
        if rest_has_curved:
            row_b = 1.0 / (1.0 + np.exp((0.35 - coords) * 16.0))
            col_r = 1.0 / (1.0 + np.exp((0.35 - coords) * 16.0))
            mask = np.maximum(mask, row_b[:, None] * col_r[None, :])
    elif op in ("⿵", "⿴", "⿺", "⿹"):
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, canvas_size, dtype=np.float32),
            np.linspace(-1.0, 1.0, canvas_size, dtype=np.float32),
            indexing="ij",
        )
        r = np.maximum(np.abs(xx), np.abs(yy))
        mask[:] = np.clip((r - 0.55) / 0.25, 0.0, 1.0)
    return mask
