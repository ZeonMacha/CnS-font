"""QA RepairPipeline, StructuralGate M0 sanity checks, and human-sample OTF inspection tests."""

from __future__ import annotations

from pathlib import Path

from cns.fonts.extractors import SansLightExtractor, SkipProOutlineExtractor
from cns.geometry.types import DrawCmd
from cns.pipelines.human_sample import inspect_sample_otf
from cns.qa.context import GlyphContext, QAConfig
from cns.qa.gates import (
    GatePipeline,
    GlyphQAGateV46,
    StructuralGateStage,
    StructuralGateV3,
    StructuralGateV45,
    TopologyGateStage,
)
from cns.qa.repairs import PhantomIslandRepair, RepairPipeline, WindingRepair


def test_phantom_island_repair_removes_unaligned_speck(skip_otf: Path) -> None:
    with SkipProOutlineExtractor(skip_otf) as ext:
        base_cmds = ext.get_cmds("中")
    assert base_cmds

    # Inject a small unaligned phantom island (~900 u^2 < 1500 u^2) in the empty top-left corner
    speck: list[DrawCmd] = [
        ("moveTo", [(40.0, 800.0)]),
        ("lineTo", [(70.0, 800.0)]),
        ("lineTo", [(70.0, 830.0)]),
        ("lineTo", [(40.0, 830.0)]),
        ("closePath", []),
    ]
    ctx = GlyphContext(char="中", cmds=base_cmds + speck, ref_sc_cmds=base_cmds)
    pipe = RepairPipeline([PhantomIslandRepair(QAConfig()), WindingRepair()])
    out = pipe.run(ctx)

    assert out.metrics["repaired_phantoms"] == 1
    assert out.metrics["extra_large_strokes"] == 0
    assert len(out.cmds) == len(base_cmds)


def test_structural_gate_m0_positive_and_negative(skip_otf: Path, noto_sans: Path) -> None:
    """M0 gate sanity: native matching glyph passes; mismatched glyph is rejected."""
    sn_jp = SansLightExtractor(noto_sans, language="ja", weight=300)
    sn_sc = SansLightExtractor(noto_sans, language="zh-Hans", weight=300)
    gate_v3 = StructuralGateV3(sn_jp, sn_sc)
    gate_v45 = StructuralGateV45(sn_jp, sn_sc)

    with SkipProOutlineExtractor(skip_otf) as ext:
        cmds_mu = ext.get_cmds("木")
        cmds_kou = ext.get_cmds("口")

    ok_pos, m_pos = gate_v3.check(cmds_mu, "木", check_jp_diff=False)
    assert ok_pos, f"Expected native '木' to pass StructuralGateV3: {m_pos}"

    ok_neg, m_neg = gate_v3.check(cmds_kou, "木", check_jp_diff=False)
    assert not ok_neg, f"Expected wrong glyph '口' for '木' to FAIL StructuralGateV3: {m_neg}"

    # Verify GatePipeline composition works cleanly
    ctx_pos = GlyphContext(char="木", cmds=cmds_mu, ref_sc_cmds=sn_sc.get_cmds("木"), check_jp_diff=False)
    gp = GatePipeline([StructuralGateStage(gate_v45), TopologyGateStage(QAConfig())])
    passed, reasons, metrics = gp.run(ctx_pos)
    assert passed, f"GatePipeline rejected native '木': {reasons} | {metrics}"


def test_smooth_p95_ramp_is_continuous() -> None:
    assert StructuralGateV45.smooth_p95_limit(24.0, 0.10, 0.10) == 96.0
    mid = StructuralGateV45.smooth_p95_limit(29.0, 0.10, 0.10)
    assert 83.0 < mid < 85.0
    assert StructuralGateV45.smooth_p95_limit(33.0, 0.10, 0.10) == 72.3
    assert StructuralGateV45.smooth_p95_limit(24.0, 0.25, 0.10) == 72.3


def test_inspect_human_sample_otf(repo_root: Path) -> None:
    sample_p = repo_root / "inputs" / "manual_review" / "CnS-Font-Human-sample.otf"
    info = inspect_sample_otf(sample_p)
    assert info["upem"] == 1000
    assert len(info["cjk"]) == 81
    assert len(info["radical_alias"]) == 34
    assert len(info["empty_glyphs"]) == 0
