#!/usr/bin/env python3
"""Debug helper: dump raw predicted SDFs for a string of characters into an `.npz` file."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cns.fonts.discovery import resolve_noto_sans
from cns.inference.predictor import SDFPredictor
from cns.inference.runner import InferencePipeline, NotoInputSource
from cns.inference.sinks import NPZDumpSink
from cns.runtime.artifacts import ArtifactStore


def main() -> int:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: v46_debug_dump_sdf.py <chars> <out.npz> [ckpt.pt]")
    chars = list(sys.argv[1])
    out_npz = Path(sys.argv[2])
    store = ArtifactStore(ROOT)
    ckpt = Path(sys.argv[3]) if len(sys.argv) >= 4 else store.find_latest_checkpoint()
    if ckpt is None or not ckpt.exists():
        raise SystemExit("No checkpoint found; pass [ckpt.pt] explicitly.")
    noto = resolve_noto_sans()
    if noto is None:
        raise SystemExit("No Noto Sans CJK font found; set CNS_NOTO_SANS.")

    predictor = SDFPredictor(ckpt)
    source = NotoInputSource(noto, language="zh-Hans", weight=predictor.noto_weight or 300)
    sink = NPZDumpSink(out_npz)
    t0 = time.time()
    rep = InferencePipeline(source=source, predictor=predictor, sinks=[sink]).run(chars)
    dt = time.time() - t0
    print(f"sec/glyph: {dt / max(len(rep.processed), 1):.3f} | wrote {out_npz}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
