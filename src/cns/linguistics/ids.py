"""CJK Ideographic Description Sequence (IDS) parsing, radical classification, and slot assignment."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from cns.geometry.contours import ContourIsland
from cns.geometry.types import BBox

IDC_CHARS = frozenset("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻")
IDC_ARITY: Dict[str, int] = {c: (3 if c in "⿲⿳" else 2) for c in IDC_CHARS}

# Simplified-radical families that are zero-shot / under-represented in Japanese SkipPro
SIMPLIFIED_RADICAL_FAMILIES: Tuple[str, ...] = (
    "纟", "讠", "钅", "饣", "车", "贝", "见", "马", "鸟", "鱼", "门", "页", "风", "韦",
)

# Extended simplified radicals + CN/JP divergent stroke components for multi-channel strategy maps
SIMPLIFIED_RADICAL_EXTENDED: frozenset[str] = frozenset(SIMPLIFIED_RADICAL_FAMILIES) | frozenset(
    "长齿齐龙麦卤黾糸糹言金釒食飠"
)
CN_JP_DIVERGENT_COMPONENTS: frozenset[str] = frozenset(
    "令骨直真每录艹兑者步具反及化"
)

# Verified bow-arc hook seeds in FOT-SkipPro-B.OTF (strictly excluding straight-hook 予/矛/亟/函)
BOW_ARC_SEEDS: frozenset[str] = frozenset("了子孑孓承丞氶")
BOW_ARC_EXCLUDE: frozenset[str] = frozenset("予矛亟極函凾涵焏")

# Straight vertical-hook control group (visually similar to 了 in Noto Sans, straight in SkipPro-B)
STRAIGHT_HOOK_SEEDS: frozenset[str] = frozenset("予矛亟極函凾涵丁可于寸才手乎")

# High-productivity simplified phonetic / structural components often zero-shot in SkipPro-B
SIMPLIFIED_PHONETIC_FAMILIES: frozenset[str] = frozenset(
    "东专义又圣𢀖发单乔仑仓尧夹卢罗肃农华毕师当兰区冈寿执头云尔几开关兴罢宾产"
)

# Enclosure / semi-enclosure outer frame components requiring spatial interior separation
ENCLOSURE_FRAME_COMPONENTS: frozenset[str] = frozenset(
    "辶廴疒广厂尸户门风冈囗匚冂"
)

# Traditional donor counterparts in SkipPro used for stratified validation grouping
VAL_RADICAL_GROUPS: Tuple[str, ...] = (
    "糸", "糹", "纟", "言", "讠", "金", "钅", "食", "飠", "饣", "木", "氵", "扌", "口", "子",
)


def is_valid_cjk_char(ch: str) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return (0x2E80 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF) or (cp >= 0x20000)


def parse_cjkvi_ids(ids_path: str | Path) -> Dict[str, str]:
    """Parse cjkvi-ids selecting Mainland [G] decomposition whenever multiple variants exist."""
    p = Path(ids_path)
    if not p.exists():
        return {}
    ids_map: Dict[str, str] = {}
    for line in p.read_text(encoding="utf-8-sig").splitlines():
        if not line or line.startswith("#") or "\t" not in line:
            continue
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        ch = parts[1].strip()
        if not ch:
            continue
        seqs = [s.strip() for s in parts[2:] if s.strip() and not s.strip().startswith("#")]
        if not seqs:
            continue
        chosen: Optional[str] = None
        for s in seqs:
            m = re.search(r"\[([A-Z]+)\]", s)
            if not m or "G" in m.group(1):
                chosen = re.sub(r"\[.*?\]", "", s).strip()
                break
        if chosen is None:
            chosen = re.sub(r"\[.*?\]", "", seqs[0]).strip()
        if chosen:
            ids_map[ch] = chosen
    return ids_map


def top_split(seq: str) -> Tuple[Optional[str], List[str]]:
    """Split top-level IDS operator into its sub-sequences."""
    if not seq or len(seq) == 1 or seq[0] not in IDC_CHARS:
        return None, [seq]
    idc = seq[0]
    i = 1
    comps: List[str] = []
    for _ in range(IDC_ARITY[idc]):
        if i >= len(seq):
            return None, [seq]
        st, need = i, 1
        while need and i < len(seq):
            if seq[i] in IDC_CHARS:
                need += IDC_ARITY[seq[i]]
            need -= 1
            i += 1
        if need != 0:
            return None, [seq]
        comps.append(seq[st:i])
    if i != len(seq):
        return None, [seq]
    return idc, comps


def subtree_has_component(
    expr: str,
    target_set: frozenset[str] | set[str],
    ids_map: Dict[str, str],
    *,
    exclude_set: Optional[frozenset[str] | set[str]] = None,
    max_depth: int = 5,
) -> bool:
    """Recursively test whether an IDS sub-expression contains any character in `target_set`."""
    excl = exclude_set or frozenset()
    visited: set[str] = set()

    def _walk(node: str, depth: int) -> bool:
        if not node or depth > max_depth:
            return False
        if len(node) == 1:
            if node in excl:
                return False
            if node in target_set:
                return True
            if node in visited or not is_valid_cjk_char(node):
                return False
            visited.add(node)
            sub = ids_map.get(node, "")
            if sub and sub != node:
                return _walk(sub, depth + 1)
            return False
        for c in node:
            if c in IDC_CHARS:
                continue
            if c in excl:
                continue
            if c in target_set:
                return True
            if is_valid_cjk_char(c) and c not in visited:
                visited.add(c)
                sub = ids_map.get(c, "")
                if sub and sub != c and _walk(sub, depth + 1):
                    return True
        return False

    return _walk(expr, 0)


def seq_has_invalid_entity(seq: str) -> bool:
    """Reject IDS strings containing circled placeholders ①..⑳ or unencoded ASCII markers."""
    for ch in seq:
        if ch not in IDC_CHARS and not is_valid_cjk_char(ch):
            return True
    return False


def classify_ids_radical_group(ch: str, ids_map: Dict[str, str]) -> str:
    """Map a character to a coarse IDS radical family label for stratified sampling & reporting."""
    seq = ids_map.get(ch, "")
    if not seq:
        return "other"
    if seq.startswith("⿰") and len(seq) >= 2:
        left = seq[1]
        if left in ("纟", "糹", "糸"):
            return "si_radical"
        if left in ("讠", "言"):
            return "yan_radical"
        if left in ("钅", "金", "釒"):
            return "jin_radical"
        if left in ("饣", "食", "飠"):
            return "shi_radical"
        if left in ("车", "贝", "见", "马", "鸟", "鱼", "门", "页", "风", "韦"):
            return "simp_other"
        if left in ("木", "氵", "扌", "口", "子"):
            return f"left_{left}"
    if "子" in seq:
        return "has_zi"
    for r in SIMPLIFIED_RADICAL_FAMILIES:
        if r in seq:
            return "simp_other"
    return "other"


def assign_islands_to_slots(
    islands: List[ContourIsland],
    idc: str,
    n_slots: int,
    slot_boxes_norm: Optional[List[BBox]] = None,
) -> List[List[ContourIsland]]:
    """Assign glyph ContourIslands to IDS slots using spatial geometry or reference boxes."""
    if n_slots <= 0:
        return []
    buckets: List[List[ContourIsland]] = [[] for _ in range(n_slots)]
    if not islands:
        return buckets

    if slot_boxes_norm is not None and len(slot_boxes_norm) == n_slots:
        for isl in islands:
            best_s = 0
            best_score = -1e9
            ix0, iy0, ix1, iy1 = isl.bbox
            for s, (bx0, by0, bx1, by1) in enumerate(slot_boxes_norm):
                iw = max(0.0, min(ix1, bx1) - max(ix0, bx0))
                ih = max(0.0, min(iy1, by1) - max(iy0, by0))
                ov = (iw * ih) / max((ix1 - ix0) * (iy1 - iy0), 1.0)
                dcx = abs(isl.cx - 0.5 * (bx0 + bx1)) / 1000.0
                dcy = abs(isl.cy - 0.5 * (by0 + by1)) / 1000.0
                sc = ov * 2.0 - (dcx + dcy)
                if sc > best_score:
                    best_score = sc
                    best_s = s
            buckets[best_s].append(isl)
        return buckets

    xs0 = [isl.bbox[0] for isl in islands]
    xs1 = [isl.bbox[2] for isl in islands]
    ys0 = [isl.bbox[1] for isl in islands]
    ys1 = [isl.bbox[3] for isl in islands]
    gx0, gy0, gx1, gy1 = min(xs0), min(ys0), max(xs1), max(ys1)
    gw = max(gx1 - gx0, 1.0)
    gh = max(gy1 - gy0, 1.0)

    for isl in islands:
        rx = (isl.cx - gx0) / gw
        ry = (isl.cy - gy0) / gh
        if idc == "⿰":
            slot = 0 if rx < 0.44 else 1
        elif idc == "⿲":
            slot = 0 if rx < 0.34 else (1 if rx < 0.67 else 2)
        elif idc == "⿱":
            slot = 0 if ry > 0.56 else 1
        elif idc == "⿳":
            slot = 0 if ry > 0.66 else (1 if ry > 0.33 else 2)
        elif idc == "⿺":
            if isl.bbox[0] < gx0 + 0.20 * gw and isl.bbox[1] < gy0 + 0.32 * gh:
                slot = 0
            elif isl.bbox[2] < gx0 + 0.36 * gw or isl.bbox[3] < gy0 + 0.25 * gh:
                slot = 0
            else:
                slot = 1
        elif idc == "⿸":
            slot = (
                0
                if (isl.bbox[0] < gx0 + 0.26 * gw and isl.bbox[3] > gy1 - 0.35 * gh)
                or isl.bbox[3] > gy1 - 0.16 * gh
                else 1
            )
        elif idc == "⿹":
            slot = (
                0
                if (isl.bbox[2] > gx1 - 0.26 * gw and isl.bbox[3] > gy1 - 0.35 * gh)
                or isl.bbox[3] > gy1 - 0.16 * gh
                else 1
            )
        elif idc == "⿴":
            touches_border = isl.bbox[0] < gx0 + 50 and isl.bbox[2] > gx1 - 50 and isl.bbox[3] > gy1 - 50
            slot = 0 if touches_border else 1
        elif idc == "⿵":
            touches_top = isl.bbox[3] > gy1 - 80 and (isl.bbox[2] - isl.bbox[0]) > 0.65 * gw
            slot = 0 if touches_top else 1
        else:
            slot = 0 if rx < 0.5 else 1
        buckets[min(slot, n_slots - 1)].append(isl)
    return buckets
