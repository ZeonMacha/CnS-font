#!/usr/bin/env python3
"""Debug helper: visualize single-pass vectorization contours & handles over raw SDF."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np
from skimage.measure import find_contours

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cns.geometry.contours import split_cmds_into_contours
from cns.vectorize.single_pass import _bez, sdf_to_cmds_single_pass


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: v46_debug_viz_v46vec.py <in.npz> <out.png> [xmin,xmax]")
    out = sys.argv[2]
    xr = (10, 130) if len(sys.argv) < 4 else tuple(map(int, sys.argv[3].split(",")))
    if len(xr) != 2 or xr[0] >= xr[1]:
        raise SystemExit(f"Invalid x range {xr}: expected xmin,xmax with xmin < xmax")
    Z = 4
    cells = []
    upx = 1192.0 / 256.0

    def to_px(x: float, y: float):
        return ((x + 96.0) / upx - 0.25) * Z, ((976.0 - y) / upx - 0.25) * Z

    with np.load(sys.argv[1]) as d:
        sdfs = d["sdfs"] if "sdfs" in d else d["sdf"]
        chars = list(d["chars"])
        for ch, s in zip(chars, sdfs):
            g = np.clip((s + 1.0) * 127.5, 0, 255).astype(np.uint8) // 2 + 60
            img = cv2.cvtColor(cv2.resize(g, (256 * Z, 256 * Z), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
            for c in find_contours(s, 0.0):
                cv2.polylines(img, [np.round(c[:, ::-1] * Z).astype(np.int32)], True, (0, 0, 255), 1)
            t0 = time.time()
            cmds, st = sdf_to_cmds_single_pass(s)
            dt = time.time() - t0
            for cc in split_cmds_into_contours(cmds):
                pos = None
                poly = []
                for op, cp in cc:
                    if op == "moveTo":
                        pos = np.array(cp[0])
                        poly.append(pos)
                    elif op == "lineTo" and pos is not None:
                        p = np.array(cp[0])
                        poly += [pos + (p - pos) * t for t in np.linspace(0, 1, 10)]
                        pos = p
                    elif op == "curveTo" and pos is not None:
                        q = _bez(pos, np.array(cp[0]), np.array(cp[1]), np.array(cp[2]), np.linspace(0, 1, 20))
                        poly += list(q)
                        pos = np.array(cp[2])
                if poly:
                    pp = np.array([to_px(*p) for p in poly]).astype(np.int32)
                    cv2.polylines(img, [pp], True, (0, 255, 255), 1)
                for op, cp in cc:
                    if op == "curveTo":
                        for h in cp[:2]:
                            cv2.circle(img, tuple(int(v) for v in to_px(*h)), 2, (255, 160, 0), -1)
                    if op in ("lineTo", "curveTo", "moveTo"):
                        x, y = cp[-1]
                        cv2.circle(
                            img, tuple(int(v) for v in to_px(x, y)), 4, (0, 200, 0) if op == "lineTo" else (255, 0, 0), -1
                        )
            img = img[10 * Z : 246 * Z, xr[0] * Z : xr[1] * Z].copy()
            cv2.putText(
                img,
                f"{ord(str(ch)):X} L{st['lines']} C{st['curves']} ax{st['axis_snapped']} dev{st['max_dev_u']:.1f}/{st['p95_dev_u']:.1f} {dt*1000:.0f}ms",
                (4, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 140, 255),
                1,
            )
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
