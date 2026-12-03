#!/usr/bin/env python3
"""Thin wrapper for `cns merge` (keeps backward CLI and programmatic import compatibility)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "src", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cns.cli.app import main as cns_main
from cns.fonts.invariants import verify_hard_keep_point_for_point
from cns.fonts.packager import merge_split_fonts

__all__ = ["merge_split_fonts", "verify_hard_keep_point_for_point", "main"]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    return cns_main(["merge", *args])


if __name__ == "__main__":
    raise SystemExit(main())
