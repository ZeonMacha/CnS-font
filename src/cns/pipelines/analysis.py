"""Reusable analysis pipelines: release comparison, zoom inspection, and radical-family stats."""

from __future__ import annotations

import collections
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cns.fonts.discovery import find_sc_ttc_index, resolve_noto_sans
from cns.fonts.extractors import SansLightExtractor, SkipProOutlineExtractor
from cns.fonts.packager import merge_split_fonts
from cns.geometry.contours import split_cmds_into_contours
from cns.geometry.types import DrawCmd
from cns.linguistics.ids import parse_cjkvi_ids
from cns.runtime.artifacts import ArtifactStore

DEFAULT_RADICAL_CHARS = "语饮汤绸坚劳览识银学驿乌袅仪轻车变锅"
DEFAULT_REGRESS_CHARS = "举领义护飞丝绸伞龙论"
DEFAULT_VARIANT_CHARS = "言直令骨微道反食鬼"


def resolve_release_dirs(tag: str, *, root: Optional[Path] = None) -> Tuple[Path, Path, str]:
    """Resolve `(dist_dir, metrics_dir, resolved_tag)` across active `dist/` and `archive/releases/`."""
    store = ArtifactStore(root)
    for pattern in (
        f"CnS-SkipPro-B-{tag}-Full.otf",
        f"CnS-SkipPro-B-{tag}-Missing.otf",
        f"CnS-SkipPro-B-{tag}*-Full.otf",
        f"CnS-SkipPro-B-{tag}*-Missing.otf",
    ):
        matches = sorted(store.dist_dir.glob(pattern))
        if matches:
            stem = matches[0].stem
            resolved = stem.removeprefix("CnS-SkipPro-B-").rsplit("-", 1)[0]
            return store.dist_dir, store.metrics_dir, resolved

    arch_root = store.root / "archive" / "releases"
    for cand in sorted(arch_root.glob(f"{tag}*")):
        if cand.is_dir():
            return cand / "dist", cand / "artifacts" / "metrics", cand.name

    raise FileNotFoundError(f"Release '{tag}' not found in dist/ or archive/releases/")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def compare_releases(
    tag_a: str,
    tag_b: str,
    *,
    noto_sans: Optional[Path] = None,
    extra_chars: str = "",
    out_png: Optional[Path] = None,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compare two SemVer releases quantitatively and render a visual comparison PNG."""
    store = ArtifactStore(root)
    noto = resolve_noto_sans(noto_sans)
    if noto is None or not noto.exists():
        raise FileNotFoundError("Noto Sans CJK font required for visual release comparison.")
    sc_idx = find_sc_ttc_index(noto)

    def _resolve_merged(tag: str, tmpd: Path) -> Tuple[Path, Path, str]:
        dist_dir, metrics_dir, resolved = resolve_release_dirs(tag, root=store.root)
        full_p = dist_dir / f"CnS-SkipPro-B-{resolved}-Full.otf"
        if full_p.exists():
            return full_p, metrics_dir, resolved
        miss_p = dist_dir / f"CnS-SkipPro-B-{resolved}-Missing.otf"
        var_p = dist_dir / f"CnS-SkipPro-B-{resolved}-SCVariants.otf"
        if not miss_p.exists() or not var_p.exists():
            raise FileNotFoundError(f"Missing OTFs for tag '{resolved}': {miss_p} / {var_p}")
        out_p = tmpd / f"merged_{resolved}.otf"
        merge_split_fonts(store.inputs_dir / "FOT-SkipPro-B.OTF", miss_p, var_p, out_p, subroutinize=False)
        return out_p, metrics_dir, resolved

    with tempfile.TemporaryDirectory() as tmpd:
        td = Path(tmpd)
        fa_p, ma_dir, res_a = _resolve_merged(tag_a, td)
        fb_p, mb_dir, res_b = _resolve_merged(tag_b, td)

        out_path = out_png or (
            store.analysis_dir / f"compare-{res_a}-vs-{res_b}-{time.strftime('%Y%m%d%H%M')}.png"
        )
        ma = _load_json(ma_dir / f"metrics-{res_a}.json")
        mb = _load_json(mb_dir / f"metrics-{res_b}.json")
        man_a = _load_json(ma_dir / f"glyph-manifest-{res_a}.json")
        man_b = _load_json(mb_dir / f"glyph-manifest-{res_b}.json")

        check_chars = list(dict.fromkeys(DEFAULT_REGRESS_CHARS + DEFAULT_RADICAL_CHARS + extra_chars))
        ch_a, ch_b, nd_a, nd_b = [], [], [], []
        for c in check_chars:
            da, db = man_a.get(c, {}), man_b.get(c, {})
            if isinstance(da.get("chamfer"), (int, float)) and isinstance(db.get("chamfer"), (int, float)):
                ch_a.append(float(da["chamfer"]))
                ch_b.append(float(db["chamfer"]))
            if isinstance(da.get("on_curve_nodes"), (int, float)) and isinstance(db.get("on_curve_nodes"), (int, float)):
                nd_a.append(float(da["on_curve_nodes"]))
                nd_b.append(float(db["on_curve_nodes"]))

        groups: List[Tuple[str, str]] = [
            ("简体偏旁/异体 (前9)", DEFAULT_RADICAL_CHARS[:9]),
            ("简体偏旁/异体 (后9)", DEFAULT_RADICAL_CHARS[9:]),
            ("重点回归 (10字)", DEFAULT_REGRESS_CHARS),
            ("陆标异体对照 (9字)", DEFAULT_VARIANT_CHARS),
        ]
        if extra_chars.strip():
            groups.append(("自定义抽检", extra_chars.strip()[:16]))

        f_ui = ImageFont.truetype(str(noto), 26, index=sc_idx)
        f_lbl = ImageFont.truetype(str(noto), 22, index=sc_idx)
        f_ref = ImageFont.truetype(str(noto), 68, index=sc_idx)
        f_a = ImageFont.truetype(str(fa_p), 68)
        f_b = ImageFont.truetype(str(fb_p), 68)

        height = 90 + len(groups) * 290
        im = Image.new("RGB", (1660, height), (255, 255, 255))
        d = ImageDraw.Draw(im)
        d.text(
            (30, 18),
            f"CnS Font Comparison: {res_a} (red) vs {res_b} (black) | Merged with Orig SkipPro-B",
            fill=(20, 20, 30),
            font=f_ui,
        )

        y = 70
        for title, txt in groups:
            d.rectangle([28, y, 1630, y + 32], fill=(40, 46, 62))
            d.text((40, y + 3), title, fill=(248, 250, 255), font=f_lbl)
            y += 38
            for lbl, font, col in [
                ("Noto SC Ref", f_ref, (95, 100, 115)),
                (res_a, f_a, (115, 35, 35)),
                (res_b, f_b, (15, 20, 30)),
            ]:
                d.text((36, y + 20), lbl, fill=(70, 75, 90), font=f_lbl)
                d.text((230, y), txt, fill=col, font=font)
                y += 80
            y += 12

        out_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path)

        return {
            "tag_a": res_a,
            "tag_b": res_b,
            "metrics_a": {k: ma.get(k) for k in ("missing_packed", "variants_packed", "blocked_to_review", "gate_pass_rate", "merged_tg_total_covered")},
            "metrics_b": {k: mb.get(k) for k in ("missing_packed", "variants_packed", "blocked_to_review", "gate_pass_rate", "merged_tg_total_covered")},
            "sample_avg_chamfer_a": round(sum(ch_a) / len(ch_a), 2) if ch_a else None,
            "sample_avg_chamfer_b": round(sum(ch_b) / len(ch_b), 2) if ch_b else None,
            "sample_avg_nodes_a": round(sum(nd_a) / len(nd_a), 1) if nd_a else None,
            "sample_avg_nodes_b": round(sum(nd_b) / len(nd_b), 1) if nd_b else None,
            "out_png": str(out_path),
        }


def _flatten_zoom_contour(c_cmds: List[DrawCmd], step: float = 6.0) -> np.ndarray:
    pts: List[Tuple[float, float]] = []
    cur = (0.0, 0.0)
    for op, cp in c_cmds:
        if op in ("moveTo", "lineTo"):
            cur = cp[0]
            pts.append(cur)
        elif op == "curveTo":
            p0, p1, p2, p3 = (np.array(p, dtype=np.float64) for p in (cur, cp[0], cp[1], cp[2]))
            n = max(4, min(48, int(np.linalg.norm(p3 - p0) / step) + 2))
            for t in np.linspace(0, 1, n + 1)[1:]:
                u = 1 - t
                q = u ** 3 * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t ** 3 * p3
                pts.append((float(q[0]), float(q[1])))
            cur = cp[2]
    return np.array(pts, dtype=np.float64) if pts else np.zeros((0, 2))


def render_zoom_cell(
    cmds: List[DrawCmd],
    size: int,
    *,
    nodes: bool = False,
    view: Tuple[float, float, float, float] = (-96.0, -216.0, 1096.0, 976.0),
    ss: int = 4,
) -> Image.Image:
    """Anti-aliased nonzero-winding render of `DrawCmd`s with optional on-curve node overlay."""
    S = size * ss
    xmin, ymin, xmax, ymax = view
    span = max(xmax - xmin, ymax - ymin)
    scale = S / span

    def to_px(p: Tuple[float, float]) -> Tuple[float, float]:
        return ((p[0] - xmin) * scale, (ymax - p[1]) * scale)

    mask = np.zeros((S, S), dtype=np.int32)
    contours = split_cmds_into_contours(cmds) if cmds else []
    for c in contours:
        poly = _flatten_zoom_contour(c)
        if len(poly) < 3:
            continue
        x, y = poly[:, 0], poly[:, 1]
        area = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        arr = np.round(np.array([to_px((float(px), float(py))) for px, py in poly])).astype(np.int32)
        m = np.zeros((S, S), dtype=np.uint8)
        cv2.fillPoly(m, [arr], 1)
        mask += m.astype(np.int32) * (1 if area >= 0 else -1)
    ink = (mask != 0).astype(np.float32)
    ink = cv2.resize(ink, (size, size), interpolation=cv2.INTER_AREA)
    img = Image.fromarray((255 - ink * 255).clip(0, 255).astype(np.uint8)).convert("RGB")
    if nodes and contours:
        d = ImageDraw.Draw(img)
        sc2 = size / span
        for c in contours:
            for op, cp in c:
                if op in ("moveTo", "lineTo", "curveTo"):
                    p = cp[-1]
                    px, py = (p[0] - xmin) * sc2, (ymax - p[1]) * sc2
                    col = (230, 40, 40) if op == "curveTo" else (30, 120, 255)
                    d.ellipse([px - 2, py - 2, px + 2, py + 2], fill=col)
    return img


def render_zoom_compare(
    *,
    chars: str,
    src_specs: Sequence[str],
    out_path: Path,
    noto_sans: Optional[Path] = None,
    noto_weight: int = 300,
    donor: str = "",
    skip_otf: Optional[Path] = None,
    cell: int = 300,
    nodes: bool = False,
    view: Tuple[float, float, float, float] = (-96.0, -216.0, 1096.0, 976.0),
) -> Path:
    """Render side-by-side single-glyph zoomed comparison grid across multiple OTF sources."""
    noto = resolve_noto_sans(noto_sans)
    if noto is None or not noto.exists():
        raise FileNotFoundError("Noto Sans CJK font required for zoom comparison.")

    sn_sc = SansLightExtractor(noto, language="zh-Hans", weight=noto_weight)
    srcs: List[Tuple[str, SkipProOutlineExtractor]] = []
    for s in src_specs:
        name, path_s = s.split("=", 1)
        srcs.append((name, SkipProOutlineExtractor(path_s)))
    skip = SkipProOutlineExtractor(skip_otf) if (donor and skip_otf and skip_otf.exists()) else None

    try:
        char_list = list(chars)
        cols = [f"Noto SC w{noto_weight}"] + [n for n, _ in srcs] + (["SkipPro donor"] if skip else [])
        head_h, label_h = 34, 26
        W = 70 + cell * len(cols)
        H = head_h + (cell + label_h) * len(char_list)
        canvas = Image.new("RGB", (W, H), "white")
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype(str(noto), 22, index=find_sc_ttc_index(noto))
        except Exception:
            font = ImageFont.load_default()

        for j, c in enumerate(cols):
            draw.text((70 + j * cell + 8, 6), c, fill=(0, 0, 0), font=font)

        for i, ch in enumerate(char_list):
            y0 = head_h + i * (cell + label_h)
            draw.text((10, y0 + cell // 2 - 14), ch, fill=(0, 0, 0), font=font)
            cells: List[Tuple[List[DrawCmd], str]] = [(sn_sc.get_cmds(ch), "")]
            for _, ext in srcs:
                cm = ext.get_cmds(ch)
                nl = sum(1 for op, _ in cm if op == "lineTo")
                nc = sum(1 for op, _ in cm if op == "curveTo")
                cells.append((cm, f"L{nl} C{nc}" if cm else "(absent)"))
            if skip:
                dch = donor[i] if i < len(donor) else "."
                cells.append((skip.get_cmds(dch) if dch != "." else [], dch if dch != "." else ""))
            for j, (cm, lab) in enumerate(cells):
                x0 = 70 + j * cell
                img = render_zoom_cell(cm, cell, nodes=nodes and j > 0, view=view)
                canvas.paste(img, (x0, y0))
                draw.rectangle([x0, y0, x0 + cell - 1, y0 + cell - 1], outline=(200, 200, 200))
                if lab:
                    draw.text((x0 + 6, y0 + cell + 2), lab, fill=(90, 90, 90), font=font)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(out_path)
        return out_path
    finally:
        for _, ext in srcs:
            ext.close()
        if skip is not None:
            skip.close()


def compute_manifest_family_stats(
    manifest_paths: Optional[Sequence[Tuple[str, Path]]] = None,
    *,
    root: Optional[Path] = None,
) -> Dict[str, Any]:
    """Compute per-radical-family pass rates and top gate-failure reasons across manifest JSONs."""
    store = ArtifactStore(root)
    ids_map = parse_cjkvi_ids(store.inputs_dir / "data_v2" / "ids.txt")

    if manifest_paths is None:
        auto: List[Tuple[str, Path]] = []
        for p in sorted(store.metrics_dir.glob("glyph-manifest-*.json")):
            ver = p.stem.removeprefix("glyph-manifest-")
            auto.append((ver, p))
        arch_root = store.root / "archive" / "releases"
        if arch_root.exists():
            for p in sorted(arch_root.glob("*/artifacts/metrics/glyph-manifest-*.json")):
                ver = p.stem.removeprefix("glyph-manifest-")
                auto.append((ver, p))
        manifest_paths = auto

    results: Dict[str, Any] = {}
    comps = ["纟", "讠", "钅", "饣", "贝", "车", "门", "马", "鸟", "页", "见", "子"]
    for ver, mpath in manifest_paths:
        if not mpath.exists():
            continue
        m = json.loads(mpath.read_text(encoding="utf-8"))
        by_comp: Dict[str, Dict[str, Any]] = {}
        for comp in comps:
            cs = (
                [c for c in m if "子" in ids_map.get(c, "")]
                if comp == "子"
                else [c for c in m if ids_map.get(c, "").startswith("⿰" + comp)]
            )
            n = len(cs)
            p_cnt = sum(1 for c in cs if m[c].get("gate_passed"))
            att = dict(collections.Counter(str(m[c].get("attempt")) for c in cs if m[c].get("gate_passed")))
            by_comp[comp] = {"total": n, "passed": p_cnt, "attempts": att}
        reasons = collections.Counter()
        for e in m.values():
            if not e.get("gate_passed"):
                for r in e.get("reasons", []):
                    reasons[str(r).split("=")[0].split("(")[0]] += 1
        results[ver] = {
            "manifest": str(mpath),
            "total_glyphs": len(m),
            "by_radical": by_comp,
            "top_fail_reasons": reasons.most_common(15),
        }
    return results
