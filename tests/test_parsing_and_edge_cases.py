"""Parsing, input-validation, TrueType conversion, and geometry edge-case tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

from cns.config.loader import load_config, parse_override_items
from cns.fonts.extractors import SkipProOutlineExtractor
from cns.geometry.contours import ContourIsland
from cns.geometry.raster import rasterize_cmds
from cns.geometry.sdf import mask_to_normalized_sdf
from cns.geometry.types import CanvasSpec
from cns.inference.perturbations import shift_2d
from cns.inference.predictor import SDFPrediction
from cns.inference.sinks import BitmapSink, ContactSheetSink, NPZDumpSink
from cns.linguistics.ids import (
    assign_islands_to_slots,
    classify_ids_radical_group,
    parse_cjkvi_ids,
    seq_has_invalid_entity,
    top_split,
)
from cns.linguistics.tg8105 import load_tg8105_table
from cns.pipelines.analysis import render_zoom_cell
from cns.qa.gates import compute_sdf_confidence
from cns.runtime.artifacts import sanitize_ps_tag
from cns.vectorize.protocol import build_vectorizer
from cns.vectorize.single_pass import SinglePassVectorizer, VecParams, polylines_to_cmds, sdf_iso_contours_upem


def _build_synthetic_ttf(ttf_path: Path) -> Path:
    """Build a minimal valid TrueType (.ttf) font containing a glyph with quadratic `qCurveTo` arcs."""
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "uni4E00"])
    fb.setupCharacterMap({0x4E00: "uni4E00"})

    pen_nd = TTGlyphPen(None)
    nd_glyph = pen_nd.glyph()

    pen = TTGlyphPen(None)
    pen.moveTo((150, 200))
    pen.qCurveTo((500, 320), (850, 200))
    pen.lineTo((850, 600))
    pen.qCurveTo((500, 720), (150, 600))
    pen.closePath()
    g_glyph = pen.glyph()

    fb.setupGlyf({".notdef": nd_glyph, "uni4E00": g_glyph})
    fb.setupHorizontalMetrics({".notdef": (1000, 0), "uni4E00": (1000, 150)})
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupNameTable({"familyName": "TestTTF", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()
    fb.save(str(ttf_path))
    return ttf_path


def test_skippro_extractor_converts_ttf_qcurveto_to_cubic_and_rasterizes(tmp_path: Path) -> None:
    """TrueType `qCurveTo` glyphs must convert to cubic `curveTo` and rasterize non-empty ink."""
    ttf = _build_synthetic_ttf(tmp_path / "quad.ttf")
    with SkipProOutlineExtractor(ttf) as ext:
        assert ext.has_char("一")
        assert not ext.has_char("ab")
        cmds = ext.get_cmds("一")
        ops = [op for op, _ in cmds]
        assert "qCurveTo" not in ops
        assert "curveTo" in ops
        mask = rasterize_cmds(cmds, canvas_size=128, padding=96.0)
        assert int(mask.sum()) > 500


def test_ids_parser_and_top_split_edge_cases(tmp_path: Path) -> None:
    """`parse_cjkvi_ids`, `top_split`, `seq_has_invalid_entity`, and `assign_islands_to_slots` edge cases."""
    ids_file = tmp_path / "ids.txt"
    ids_file.write_text(
        "\ufeff# comment\n"
        "U+4F11\t休\t\t⿰亻木[T]\t⿰亻木[G]\t# trailing comment\n"
        "U+597D\t好\t⿰女子[J]\n"
        "BAD_LINE_NO_TABS\n"
        "U+0000\t\t⿰木木\n"
        "U+4E00\t一\t一\n",
        encoding="utf-8",
    )
    imap = parse_cjkvi_ids(ids_file)
    assert imap["休"] == "⿰亻木"
    assert imap["好"] == "⿰女子"
    assert imap["一"] == "一"
    assert "" not in imap
    assert parse_cjkvi_ids(tmp_path / "missing.txt") == {}

    # Valid 2-ary & 3-ary splits
    assert top_split("⿰亻木") == ("⿰", ["亻", "木"])
    assert top_split("⿲亻言木") == ("⿲", ["亻", "言", "木"])
    # Malformed: trailing garbage or truncated operands must be rejected cleanly
    assert top_split("⿰亻木多余") == (None, ["⿰亻木多余"])
    assert top_split("⿰亻") == (None, ["⿰亻"])
    assert top_split("") == (None, [""])

    assert seq_has_invalid_entity("⿰①木") is True
    assert seq_has_invalid_entity("⿰亻木") is False

    # Radical group classifier branches
    sample_ids = {
        "红": "⿰纟工",
        "语": "⿰讠吾",
        "银": "⿰钅艮",
        "饭": "⿰饣反",
        "轻": "⿰车圣",
        "林": "⿰木木",
        "学": "⿱⺍子",
        "问": "⿵门口",
        "一": "一",
    }
    assert classify_ids_radical_group("红", sample_ids) == "si_radical"
    assert classify_ids_radical_group("语", sample_ids) == "yan_radical"
    assert classify_ids_radical_group("银", sample_ids) == "jin_radical"
    assert classify_ids_radical_group("饭", sample_ids) == "shi_radical"
    assert classify_ids_radical_group("轻", sample_ids) == "simp_other"
    assert classify_ids_radical_group("林", sample_ids) == "left_木"
    assert classify_ids_radical_group("学", sample_ids) == "has_zi"
    assert classify_ids_radical_group("问", sample_ids) == "simp_other"
    assert classify_ids_radical_group("一", sample_ids) == "other"
    assert classify_ids_radical_group("无", sample_ids) == "other"

    # Slot assignment across all IDC operators + reference boxes + n_slots=0
    from shapely.geometry import box as sbox

    isl_l = ContourIsland(cmds=[], poly=sbox(100, 100, 350, 800), bbox=(100.0, 100.0, 350.0, 800.0), area=10000.0, cx=225.0, cy=450.0)
    isl_m = ContourIsland(cmds=[], poly=sbox(400, 400, 600, 600), bbox=(400.0, 400.0, 600.0, 600.0), area=10000.0, cx=500.0, cy=500.0)
    isl_r = ContourIsland(cmds=[], poly=sbox(650, 100, 900, 800), bbox=(650.0, 100.0, 900.0, 800.0), area=10000.0, cx=775.0, cy=450.0)
    assert assign_islands_to_slots([isl_l], "⿰", 0) == []
    assert assign_islands_to_slots([], "⿰", 2) == [[], []]
    for idc, n_slots in [("⿰", 2), ("⿲", 3), ("⿱", 2), ("⿳", 3), ("⿺", 2), ("⿸", 2), ("⿹", 2), ("⿴", 2), ("⿵", 2), ("⿻", 2)]:
        res = assign_islands_to_slots([isl_l, isl_m, isl_r], idc, n_slots)
        assert len(res) == n_slots
        assert sum(len(b) for b in res) == 3
    box_res = assign_islands_to_slots(
        [isl_l, isl_r], "⿰", 2, slot_boxes_norm=[(0.0, 0.0, 450.0, 900.0), (500.0, 0.0, 1000.0, 900.0)]
    )
    assert len(box_res[0]) == 1 and len(box_res[1]) == 1


def test_tg8105_loader_strips_bom_and_fullwidth_punctuation(tmp_path: Path) -> None:
    """`load_tg8105_table` must ignore UTF-8 BOM and fullwidth punctuation."""
    (tmp_path / "level-1.txt").write_text("\ufeff一，。！０１二\n", encoding="utf-8")
    (tmp_path / "level-2.txt").write_text("三、四\n", encoding="utf-8")
    (tmp_path / "level-3.txt").write_text("五\n", encoding="utf-8")
    tbl = load_tg8105_table(tmp_path)
    assert tbl == {"一": 1, "二": 1, "三": 2, "四": 2, "五": 3}


def test_config_loader_edge_cases_and_validation(tmp_path: Path) -> None:
    """Config loader catches cycles, invalid inherits, null nested sections, and preserves date strings."""
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text("inherits: b.yaml\n", encoding="utf-8")
    b.write_text("inherits: a.yaml\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Circular config inheritance"):
        load_config(a)

    bad_section = tmp_path / "bad_section.yaml"
    bad_section.write_text("model: null\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a mapping"):
        load_config(bad_section)

    bad_inh = tmp_path / "bad_inh.yaml"
    bad_inh.write_text("inherits: [a, b]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'inherits' must be a non-empty"):
        load_config(bad_inh)

    bad_key = tmp_path / "bad_key.yaml"
    bad_key.write_text("unknown_top: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown config keys"):
        load_config(bad_key)

    # Override date-like strings stay str (not datetime.date)
    patch = parse_override_items(["build.version_prefix=2026-04-01", "inference.bmp_size=512"])
    assert patch["build"]["version_prefix"] == "2026-04-01"
    assert isinstance(patch["build"]["version_prefix"], str)
    assert patch["inference"]["bmp_size"] == 512

    with pytest.raises(ValueError, match="key=value"):
        parse_override_items(["no_equals_sign"])


def test_geometry_sdf_and_shift_2d_edge_cases() -> None:
    """`mask_to_normalized_sdf` handles non-integer ratios & errors; `shift_2d` handles large shifts."""
    mask_384 = np.zeros((384, 384), dtype=bool)
    mask_384[96:288, 96:288] = True
    sdf_256 = mask_to_normalized_sdf(mask_384, target_size=256, trunc_px=16.0)
    assert sdf_256.shape == (256, 256)
    assert sdf_256[128, 128] > 0.0 and sdf_256[0, 0] < 0.0

    with pytest.raises(ValueError, match="2D"):
        mask_to_normalized_sdf(np.zeros((1, 16, 16), dtype=bool), target_size=16)
    with pytest.raises(ValueError, match="trunc_px"):
        mask_to_normalized_sdf(np.zeros((16, 16), dtype=bool), target_size=16, trunc_px=0.0)

    arr = np.ones((2, 16, 16), dtype=np.float32)
    shifted_far = shift_2d(arr, dx=25, dy=0, fill=-1.0)
    assert np.all(shifted_far == -1.0)
    shifted_neg = shift_2d(arr, dx=-20, dy=-20, fill=0.0)
    assert np.all(shifted_neg == 0.0)


def test_vectorizer_kwargs_and_edge_cases() -> None:
    """`build_vectorizer('single_pass', ...)` accepts VecParams kwargs and validates inputs."""
    vec = build_vectorizer("single_pass", fit_tol_u=1.8, smooth_iters=6)
    assert isinstance(vec, SinglePassVectorizer)
    assert vec.params.fit_tol_u == 1.8
    assert vec.params.smooth_iters == 6

    with pytest.raises(TypeError, match="unexpected VecParams"):
        build_vectorizer("single_pass", totally_bogus=1)

    with pytest.raises(ValueError, match="Expected 2D SDF"):
        sdf_iso_contours_upem(np.zeros((1, 32, 32), dtype=np.float32), VecParams())

    # Empty polylines -> empty cmds without crashing
    cmds, st = polylines_to_cmds([])
    assert cmds == [] and st.contours == 0

    # Marching cubes works cleanly on non-256 SDF (e.g. 64x64)
    mc = build_vectorizer("marching_cubes", spec=CanvasSpec(canvas_size=64), upsample_factor=2)
    yy, xx = np.mgrid[0:64, 0:64]
    sdf64 = np.clip((18.0 - np.hypot(xx - 32.0, yy - 32.0)) / 4.0, -1.0, 1.0).astype(np.float32)
    vr = mc.vectorize(sdf64)
    assert len(vr.cmds) > 0


def test_sinks_sanitization_and_empty_npz_and_qa_shape_validation(tmp_path: Path) -> None:
    """Verify filename sanitization, empty NPZ `sdfs` key, PS tag fallback, zoom view & QA logvar check."""
    assert sanitize_ps_tag("...") == "CnSFont"
    assert sanitize_ps_tag("4.8.0-2026") == "480-2026"

    # BitmapSink & ContactSheetSink sanitize path-traversal tokens
    bmp_dir = tmp_path / "bmp"
    bs = BitmapSink(bmp_dir, ver_tag="../evil/ver", timestamp="2026", size=32)
    pred = SDFPrediction(sdf=np.full((32, 32), -1.0, dtype=np.float32), label="base")
    bs.consume("a/b", [], [pred], {"trunc_px": 2.0})
    assert all(p.parent == bmp_dir for p in bs.saved_paths)

    cs_dir = tmp_path / "sheets"
    cs = ContactSheetSink(cs_dir, cell_size=32, title_prefix="../bad")
    cs.consume("a/b", [], [pred], {"trunc_px": 2.0})
    assert all(p.parent == cs_dir for p in cs.saved_paths)

    # Empty NPZDumpSink still includes `sdfs` / `sdfs_i8` key
    empty_npz = tmp_path / "empty.npz"
    sink = NPZDumpSink(empty_npz)
    rep = sink.finalize()
    assert rep["count"] == 0
    with np.load(empty_npz) as d:
        assert "sdfs" in d and d["sdfs"].shape[0] == 0

    empty_i8 = tmp_path / "empty_i8.npz"
    NPZDumpSink(empty_i8, quantize_i8=True).finalize()
    with np.load(empty_i8) as d:
        assert "sdfs_i8" in d and d["sdfs_i8"].shape[0] == 0

    # compute_sdf_confidence handles (1, H, W) logvar & rejects wrong shape
    s32 = np.zeros((32, 32), dtype=np.float32)
    c1 = compute_sdf_confidence(s32, pred_logvar_2d=np.full((1, 32, 32), -2.0, dtype=np.float32), trunc_px=2.0)
    assert c1["sdf_uncert_mean"] > 0.0
    with pytest.raises(ValueError, match="does not match"):
        compute_sdf_confidence(s32, pred_logvar_2d=np.zeros((16, 16), dtype=np.float32))

    # render_zoom_cell rejects inverted view bounds
    with pytest.raises(ValueError, match="Invalid view bounds"):
        render_zoom_cell([], size=64, view=(100.0, 0.0, 50.0, 100.0))
