"""Geometry primitive tests and real 4.8.0 split-font / HARD_KEEP_12 invariant verification."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from cns.fonts.invariants import HARD_KEEP_12, is_hard_keep, verify_split_font_invariants
from cns.geometry.contours import ensure_cff_winding, flatten_contour_poly, split_cmds_into_contours
from cns.geometry.types import CanvasSpec, DrawCmd


def test_canvas_spec_roundtrip() -> None:
    spec = CanvasSpec(canvas_size=256, em_ratio=1000.0 / 1192.0, upem=1000, cjk_ascender=880)
    xs = np.array([0.0, 250.0, 500.0, 950.0])
    ys = np.array([-100.0, 0.0, 440.0, 880.0])
    px, py = spec.upem_to_canvas(xs, ys)
    rx, ry = spec.canvas_to_upem(px, py)
    assert np.allclose(xs, rx, atol=1e-4)
    assert np.allclose(ys, ry, atol=1e-4)


def test_ensure_cff_winding_normalizes_outer_and_hole() -> None:
    # Outer square given CW (negative area) + inner hole given CCW (positive area) — both inverted!
    outer_cw: list[DrawCmd] = [
        ("moveTo", [(100.0, 100.0)]),
        ("lineTo", [(100.0, 700.0)]),
        ("lineTo", [(700.0, 700.0)]),
        ("lineTo", [(700.0, 100.0)]),
        ("closePath", []),
    ]
    hole_ccw: list[DrawCmd] = [
        ("moveTo", [(250.0, 250.0)]),
        ("lineTo", [(550.0, 250.0)]),
        ("lineTo", [(550.0, 550.0)]),
        ("lineTo", [(250.0, 550.0)]),
        ("closePath", []),
    ]
    fixed = ensure_cff_winding(split_cmds_into_contours(outer_cw + hole_ccw))
    assert len(fixed) == 2
    areas = sorted([flatten_contour_poly(c)[1] for c in fixed])
    # Hole must be negative (CW), outer must be positive (CCW)
    assert areas[0] < 0.0
    assert areas[1] > 0.0


def test_hard_keep_12_registry_exact() -> None:
    assert len(HARD_KEEP_12) == 12
    assert is_hard_keep("神")
    assert is_hard_keep("衣")
    assert not is_hard_keep("红")


def test_real_dist_48_split_font_invariants(skip_otf: Path, dist_48_fonts: dict[str, Path]) -> None:
    """Verify HARD_KEEP_12 point-exact match & split disjointness on active 4.8.0 deliverables."""
    summary = verify_split_font_invariants(
        base_otf=skip_otf,
        missing_otf=dist_48_fonts["missing"],
        variants_otf=dist_48_fonts["variants"],
        full_otf=dist_48_fonts["full"],
    )
    assert summary.missing_overlap_base == 0
    assert summary.variants_outside_base == 0
    assert summary.missing_overlap_variants == 0
    assert len(summary.hard_keep_leaks) == 0
    assert summary.missing_count > 4000
    assert summary.variants_count > 900
    assert summary.full_count is not None and summary.full_count > summary.base_count


def test_merge_cli_refuses_writing_dist_without_emit_merged(repo_root: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "cns", "merge"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "--emit_merged" in (proc.stderr + proc.stdout)
