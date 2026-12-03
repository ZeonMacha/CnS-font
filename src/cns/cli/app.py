"""Unified `cns` CLI dispatcher."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

from cns.cli.commands import (
    register_bmp_parser,
    register_build_parser,
    register_compare_parser,
    register_merge_parser,
    register_sample_parser,
    register_stats_parser,
    register_train_human_parser,
    register_train_parser,
    register_zoom_parser,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cns",
        description="CnS Font Synthesis Toolkit — Aspect-Oriented SDF Inference, Vectorization, QA & Packaging",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    register_bmp_parser(sub)
    register_sample_parser(sub)
    register_build_parser(sub)
    register_train_parser(sub)
    register_train_human_parser(sub)
    register_merge_parser(sub)
    register_compare_parser(sub)
    register_zoom_parser(sub)
    register_stats_parser(sub)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handler = getattr(args, "handler", None)
    if handler is None:
        parser.print_help()
        return 1
    return int(handler(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
