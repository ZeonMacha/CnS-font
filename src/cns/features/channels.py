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
from cns.linguistics.ids import (
    BOW_ARC_EXCLUDE,
    BOW_ARC_SEEDS,
    CN_JP_DIVERGENT_COMPONENTS,
    ENCLOSURE_FRAME_COMPONENTS,
    SIMPLIFIED_PHONETIC_FAMILIES,
    SIMPLIFIED_RADICAL_EXTENDED,
    SIMPLIFIED_RADICAL_FAMILIES,
    STRAIGHT_HOOK_SEEDS,
    subtree_has_component,
    top_split,
)

STRATEGY_CHANNEL_NAMES: Tuple[str, ...] = (
    "bow_arc",
    "straight_hook",
    "simp_radical",
    "simp_phonetic",
    "enclosure_frame",
)
NUM_STRATEGY_CHANNELS: int = len(STRATEGY_CHANNEL_NAMES)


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
    """Assemble `(4, S, S)`, `(5, S, S)`, or `(4+K, S, S)` float32 input tensor."""
    upem_per_px = (1000.0 + 2.0 * padding) / float(canvas_size)
    trunc_u = trunc_px * upem_per_px
    ch0 = np.clip(sdf_light + sdf_shift, -1.0, 1.0)
    ch1 = np.clip((uniform_half_width_u - dt_skel_u) / max(trunc_u, 1e-3), -1.0, 1.0)
    planes = [ch0, ch1, cos2t, sin2t]
    if radical_mask is not None:
        rm = radical_mask.astype(np.float32)
        if rm.ndim == 2:
            planes.append(rm)
        elif rm.ndim == 3:
            for c_idx in range(rm.shape[0]):
                planes.append(rm[c_idx])
        else:
            raise ValueError(f"radical_mask must be 2D (S, S) or 3D (K, S, S), got shape {rm.shape}")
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


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))).astype(np.float32)


def _slot_spatial_masks(idc: Optional[str], n_slots: int, canvas_size: int) -> List[np.ndarray]:
    """Build smooth `[S, S]` spatial masks in `[0, 1]` for each top-level IDS slot."""
    coords = np.linspace(0.0, 1.0, canvas_size, dtype=np.float32)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    k = 18.0

    if idc is None or n_slots <= 1:
        return [np.ones((canvas_size, canvas_size), dtype=np.float32)]

    if idc == "⿰" and n_slots == 2:
        left = _sigmoid((0.44 - xx) * k)
        right = _sigmoid((xx - 0.44) * k)
        return [left, right]
    if idc == "⿲" and n_slots == 3:
        m0 = _sigmoid((0.34 - xx) * k)
        m1 = _sigmoid((xx - 0.32) * k) * _sigmoid((0.68 - xx) * k)
        m2 = _sigmoid((xx - 0.66) * k)
        return [m0, m1, m2]
    if idc == "⿱" and n_slots == 2:
        top = _sigmoid((0.46 - yy) * k)
        bot = _sigmoid((yy - 0.44) * k)
        return [top, bot]
    if idc == "⿳" and n_slots == 3:
        m0 = _sigmoid((0.34 - yy) * k)
        m1 = _sigmoid((yy - 0.32) * k) * _sigmoid((0.68 - yy) * k)
        m2 = _sigmoid((yy - 0.66) * k)
        return [m0, m1, m2]
    if idc == "⿺" and n_slots == 2:
        # Outer L-frame (left + bottom, e.g. 辶/廴 in 辽/连/过); inner top-right (e.g. 了 in 辽)
        outer = np.maximum(_sigmoid((0.30 - xx) * k), _sigmoid((yy - 0.72) * k))
        inner = _sigmoid((xx - 0.26) * k) * _sigmoid((0.76 - yy) * k)
        return [outer, inner]
    if idc == "⿸" and n_slots == 2:
        # Outer top-left frame (e.g. 疒/广/厂/尸 in 疗/序/存); inner bottom-right (e.g. 了/予/子)
        outer = np.maximum(_sigmoid((0.28 - yy) * k), _sigmoid((0.28 - xx) * k))
        inner = _sigmoid((xx - 0.25) * k) * _sigmoid((yy - 0.25) * k)
        return [outer, inner]
    if idc == "⿹" and n_slots == 2:
        outer = np.maximum(_sigmoid((0.28 - yy) * k), _sigmoid((xx - 0.72) * k))
        inner = _sigmoid((0.75 - xx) * k) * _sigmoid((yy - 0.25) * k)
        return [outer, inner]
    if idc == "⿵" and n_slots == 2:
        outer = np.maximum.reduce(
            [_sigmoid((0.24 - yy) * k), _sigmoid((0.22 - xx) * k), _sigmoid((xx - 0.78) * k)]
        )
        inner = _sigmoid((yy - 0.22) * k) * _sigmoid((xx - 0.20) * k) * _sigmoid((0.80 - xx) * k)
        return [outer, inner]
    if idc == "⿶" and n_slots == 2:
        outer = np.maximum.reduce(
            [_sigmoid((yy - 0.76) * k), _sigmoid((0.22 - xx) * k), _sigmoid((xx - 0.78) * k)]
        )
        inner = _sigmoid((0.78 - yy) * k) * _sigmoid((xx - 0.20) * k) * _sigmoid((0.80 - xx) * k)
        return [outer, inner]
    if idc == "⿷" and n_slots == 2:
        outer = np.maximum.reduce(
            [_sigmoid((0.22 - xx) * k), _sigmoid((0.24 - yy) * k), _sigmoid((yy - 0.76) * k)]
        )
        inner = _sigmoid((xx - 0.22) * k) * _sigmoid((yy - 0.20) * k) * _sigmoid((0.80 - yy) * k)
        return [outer, inner]
    if idc == "⿴" and n_slots == 2:
        outer = np.maximum.reduce(
            [
                _sigmoid((0.20 - xx) * k),
                _sigmoid((xx - 0.80) * k),
                _sigmoid((0.20 - yy) * k),
                _sigmoid((yy - 0.80) * k),
            ]
        )
        inner = (
            _sigmoid((xx - 0.18) * k)
            * _sigmoid((0.82 - xx) * k)
            * _sigmoid((yy - 0.18) * k)
            * _sigmoid((0.82 - yy) * k)
        )
        return [outer, inner]

    return [np.ones((canvas_size, canvas_size), dtype=np.float32) for _ in range(n_slots)]


def build_strategy_mask_channels(
    ch: str,
    ids_map: Dict[str, str],
    canvas_size: int = 256,
) -> np.ndarray:
    """Build 5-channel typed structural strategy maps `[5, S, S]` in `[0, 1]`.

    Channel layout:
      0 (`bow_arc`):         Verified SkipPro bow-arc hook slots (`了/子/孑/孓/承/丞/氶`),
                             excluding straight-hook false positives (`予/矛/亟/極/函/凾/涵/焏`).
      1 (`straight_hook`):   Straight vertical-hook control slots (`予/矛/亟/函/丁/可/于/寸/才/手/乎`).
      2 (`simp_radical`):    Simplified radicals + CN/JP stroke-divergent components.
      3 (`simp_phonetic`):   High-productivity simplified phonetic/structural components.
      4 (`enclosure_frame`): Outer enclosure frames (`辶/廴/疒/广/厂/尸/户/门/风/冈/囗/匚/冂`),
                             keeping interior slots cleanly separated for channels 0..3.
    """
    out = np.zeros((NUM_STRATEGY_CHANNELS, canvas_size, canvas_size), dtype=np.float32)
    rad_set = SIMPLIFIED_RADICAL_EXTENDED | CN_JP_DIVERGENT_COMPONENTS

    seq = ids_map.get(ch, "")
    idc, comps = top_split(seq) if seq else (None, [ch])

    # Standalone seed characters (e.g. 了=⿱乛亅, 予=⿱龴𠄐, 矛, 函, 东, 马) or atomic glyphs
    is_direct_seed = (
        (ch in BOW_ARC_SEEDS and ch not in BOW_ARC_EXCLUDE)
        or (ch in STRAIGHT_HOOK_SEEDS)
        or (ch in rad_set)
        or (ch in SIMPLIFIED_PHONETIC_FAMILIES)
        or (ch in ENCLOSURE_FRAME_COMPONENTS)
    )
    if is_direct_seed or idc is None or len(comps) <= 1:
        full = np.full((canvas_size, canvas_size), 0.90, dtype=np.float32)
        if ch in BOW_ARC_SEEDS and ch not in BOW_ARC_EXCLUDE:
            out[0] = full
        if ch in STRAIGHT_HOOK_SEEDS:
            out[1] = full
        if ch in rad_set:
            out[2] = full
        if ch in SIMPLIFIED_PHONETIC_FAMILIES:
            out[3] = full
        if ch in ENCLOSURE_FRAME_COMPONENTS:
            out[4] = full
        return out

    slot_masks = _slot_spatial_masks(idc, len(comps), canvas_size)
    is_enclosure_op = idc in ("⿺", "⿸", "⿹", "⿵", "⿶", "⿷", "⿴")

    for s_idx, comp in enumerate(comps):
        sm = slot_masks[s_idx]

        # Channel 0: bow_arc (distinguish narrow left-radical 子 vs full right/bottom/inner bow-arc)
        if ch not in BOW_ARC_EXCLUDE and subtree_has_component(
            comp, BOW_ARC_SEEDS, ids_map, exclude_set=BOW_ARC_EXCLUDE
        ):
            strength = 0.65 if (idc in ("⿰", "⿲") and s_idx == 0) else 0.95
            out[0] = np.maximum(out[0], sm * strength)

        # Channel 1: straight_hook control (explicitly separates 予/矛/亟/函/丁/可 from bow_arc)
        if subtree_has_component(comp, STRAIGHT_HOOK_SEEDS, ids_map):
            out[1] = np.maximum(out[1], sm * 0.95)

        # Channel 2: simplified radicals + CN/JP divergent components
        if subtree_has_component(comp, rad_set, ids_map):
            out[2] = np.maximum(out[2], sm * 0.90)

        # Channel 3: high-productivity simplified phonetic components
        if subtree_has_component(comp, SIMPLIFIED_PHONETIC_FAMILIES, ids_map):
            out[3] = np.maximum(out[3], sm * 0.85)

        # Channel 4: outer enclosure frame (only slot 0 of enclosure ops, or explicit frame component)
        if (is_enclosure_op and s_idx == 0) or subtree_has_component(
            comp, ENCLOSURE_FRAME_COMPONENTS, ids_map
        ):
            if s_idx == 0 or not is_enclosure_op:
                out[4] = np.maximum(out[4], sm * 0.90)

    return out


def build_conditioning_channels(
    ch: str,
    ids_map: Dict[str, str],
    canvas_size: int = 256,
    *,
    in_channels: int = 5,
) -> Optional[np.ndarray]:
    """Dispatch conditioning mask builder by model `in_channels` (4=none, 5=legacy 1ch, 9=5ch strategy)."""
    if in_channels <= 4:
        return None
    if in_channels == 5:
        return build_radical_mask_channel(ch, ids_map, canvas_size)
    if in_channels == 4 + NUM_STRATEGY_CHANNELS:
        return build_strategy_mask_channels(ch, ids_map, canvas_size)
    raise ValueError(
        f"Unsupported in_channels={in_channels}; expected 4, 5, or {4 + NUM_STRATEGY_CHANNELS}."
    )
