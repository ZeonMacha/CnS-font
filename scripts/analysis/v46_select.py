#!/usr/bin/env python3
"""Thin wrapper for `cns sample` (supports multi-sample selection and `--direct_bmp`)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cns.cli.app import main as cns_main


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    return cns_main(["sample", *args])


if __name__ == "__main__":
    raise SystemExit(main())
