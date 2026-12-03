"""Vectorizer protocol & single-pass axis-snapping contract tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cns.fonts.extractors import SkipProOutlineExtractor
from cns.geometry.contours import flatten_contour_poly, split_cmds_into_contours
from cns.geometry.raster import rasterize_cmds
from cns.geometry.sdf import mask_to_normalized_sdf
from cns.vectorize import build_vectorizer, list_vectorizers


def test_vectorizer_registry_lists_both() -> None:
    names = list_vectorizers()
    assert "single_pass" in names
    assert "marching_cubes" in names


def test_single_pass_vectorizer_snaps_axes_and_preserves_winding(skip_otf: Path) -> None:
    """Regression guard against the historical v4.5 `snapped_segs == 0` bug."""
    with SkipProOutlineExtractor(skip_otf) as ext:
        cmds_gt = ext.get_cmds("国")
    assert cmds_gt

    mask_hi = rasterize_cmds(cmds_gt, canvas_size=512, padding=96.0)
    sdf = mask_to_normalized_sdf(mask_hi, 256, trunc_px=16.0)

    vec = build_vectorizer("single_pass")
    res = vec.vectorize(sdf)

    assert len(res.cmds) > 20
    assert res.stats["contours"] >= 2  # outer frame + interior strokes/holes
    assert res.stats["axis_snapped"] > 0, f"Expected axis-snapped stems > 0, got {res.stats}"
    assert res.stats["p95_dev_u"] <= 4.0

    # Verify outer contour has positive CFF area (CCW) and coords are integer UPEM
    contours = split_cmds_into_contours(res.cmds)
    areas = [flatten_contour_poly(c)[1] for c in contours]
    assert max(areas) > 0.0
    for op, pts in res.cmds:
        for x, y in pts:
            assert float(x).is_integer() and float(y).is_integer()


def test_marching_cubes_vectorizer_smoke(skip_otf: Path) -> None:
    with SkipProOutlineExtractor(skip_otf) as ext:
        cmds_gt = ext.get_cmds("口")
    mask_hi = rasterize_cmds(cmds_gt, canvas_size=512, padding=96.0)
    sdf = mask_to_normalized_sdf(mask_hi, 256, trunc_px=16.0)

    vec = build_vectorizer("marching_cubes")
    res = vec.vectorize(sdf)
    assert len(res.cmds) > 6
    assert res.stats["contours"] >= 2
