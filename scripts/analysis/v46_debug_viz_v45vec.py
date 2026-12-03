#!/usr/bin/env python3
"""Debug helper: visualize frozen legacy v4.5 vectorization contours over raw SDF."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.measure import find_contours

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cns.fonts.discovery import resolve_noto_sans
from cns.fonts.extractors import SansLightExtractor
from cns.geometry.contours import split_cmds_into_contours
from cns.geometry.types import CanvasSpec
from cns.vectorize.legacy_march import sdf_to_cff_commands
from legacy.v45.curve_constrain_v45 import optimize_synthesized_contours_v45


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: v46_debug_viz_v45vec.py <in.npz> <out.png>")
    out = sys.argv[2]
    noto = resolve_noto_sans()
    if noto is None:
        raise SystemExit("No Noto Sans CJK font found; set CNS_NOTO_SANS.")
    sn = SansLightExtractor(noto, language="zh-Hans", weight=300)
    spec = CanvasSpec(canvas_size=256, em_ratio=1000.0 / 1192.0, upem=1000, cjk_ascender=880)
    Z = 4
    cells = []
    with np.load(sys.argv[1]) as d:
        sdfs = d["sdfs"] if "sdfs" in d else d["sdf"]
        chars = list(d["chars"])
        for ch, s in zip(chars, sdfs):
            crop = (slice(10, 246), slice(10, 130))
            g = np.clip((s + 1.0) * 127.5, 0, 255).astype(np.uint8)
            img = cv2.cvtColor(cv2.resize(g, (256 * Z, 256 * Z), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            for c in find_contours(s, 0.0):
                pts = np.round(c[:, ::-1] * Z + Z / 2).astype(np.int32)
                cv2.polylines(img, [pts], True, (0, 0, 255), 1)
            raw = sdf_to_cff_commands(s, spec, upsample_factor=3)
            clean, st = optimize_synthesized_contours_v45(raw, sn.get_cmds(str(ch)))
            upx = 1192.0 / 256.0
            for cc in split_cmds_into_contours(clean):
                for op, cp in cc:
                    if op in ("lineTo", "curveTo", "moveTo"):
                        x, y = cp[-1]
                        px = (x + 96.0) / upx * Z
                        py = (880.0 + 96.0 - y) / upx * Z
                        cv2.circle(img, (int(px), int(py)), 3, (0, 180, 0) if op == "lineTo" else (255, 0, 0), -1)
            img = img[crop[0].start * Z : crop[0].stop * Z, crop[1].start * Z : crop[1].stop * Z]
            cv2.putText(img, f"{ord(str(ch)):X} {st}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 140, 255), 1)
            cells.append(img)
    if not cells:
        raise SystemExit("Input NPZ contains no glyphs to visualize.")
    rows = [np.hstack(cells[i : i + 4]) for i in range(0, len(cells), 4)]
    w = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    cv2.imwrite(out, np.vstack(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
