"""In-process coverage-guided tests for packager, classifier, QA pipelines, pipelines, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

from cns.cli.app import main as cns_main
from cns.fonts.extractors import SansLightExtractor, SkipProOutlineExtractor
from cns.fonts.invariants import HARD_KEEP_12, verify_split_font_invariants
from cns.fonts.packager import build_standalone_cns_otf, merge_split_fonts
from cns.geometry.types import DrawCmd
from cns.linguistics.classifier import classify_tg8105, find_component_slot_boxes, load_variant_policy
from cns.linguistics.ids import parse_cjkvi_ids
from cns.pipelines.analysis import render_zoom_compare, resolve_release_dirs
from cns.pipelines.build import BatchSynthesizer
from cns.pipelines.human_sample import (
    _discover_base_checkpoint,
    _merge_extra_arrays,
    build_human_extra_npz,
    inspect_sample_otf,
)
from cns.pipelines.sample import export_pseudo_npz, resolve_target_chars, run_direct_bmp, run_sample_selection
from cns.qa.context import GlyphContext, QAConfig
from cns.qa.gates import GatePipeline, GlyphQAGateV46, StructuralGateStage, StructuralGateV3, StructuralGateV45, TopologyGateStage
from cns.qa.repairs import PhantomIslandRepair, RepairPipeline, SpeckleDropRepair, WindingRepair
from cns.qa.scoring import CandidateItem, SelectionOutcome, select_best_candidate, summarize_instability_by_radical
from cns.runtime.artifacts import ArtifactStore


def _rect_cmds(x0: float, y0: float, x1: float, y1: float) -> List[DrawCmd]:
    return [
        ("moveTo", [(x0, y0)]),
        ("lineTo", [(x1, y0)]),
        ("lineTo", [(x1, y1)]),
        ("lineTo", [(x0, y1)]),
        ("closePath", []),
    ]


def test_packager_standalone_and_merge_roundtrip(skip_otf: Path, tmp_path: Path) -> None:
    """Exercise `build_standalone_cns_otf` + `merge_split_fonts` + `verify_split_font_invariants`."""
    # Pick one codepoint NOT in SkipPro-B (Missing) and one codepoint IN SkipPro-B not in HARD_KEEP_12 (SCVariant)
    with SkipProOutlineExtractor(skip_otf) as sk:
        missing_cp = next(cp for cp in range(0x4E00, 0x9FFF) if cp not in sk.cmap and cp not in HARD_KEEP_12)
        variant_cp = next(
            cp for cp in range(0x4E00, 0x9FFF) if cp in sk.cmap and cp not in HARD_KEEP_12 and sk.get_cmds(chr(cp))
        )
        var_cmds = sk.get_cmds(chr(variant_cp))

    miss_otf = tmp_path / "Missing.otf"
    vars_otf = tmp_path / "SCVariants.otf"
    full_otf = tmp_path / "Full.otf"

    n_m = build_standalone_cns_otf(
        skip_otf,
        miss_otf,
        {missing_cp: _rect_cmds(120, 100, 880, 760)},
        family_name="Test Missing",
        ps_name="...",  # exercises non-empty PS fallback
        subroutinize=False,
    )
    n_v = build_standalone_cns_otf(
        skip_otf,
        vars_otf,
        {variant_cp: var_cmds},
        family_name="Test Variants",
        ps_name="Test-Variants",
        subroutinize=False,
    )
    assert n_m == 1 and n_v == 1

    res = merge_split_fonts(skip_otf, miss_otf, vars_otf, full_otf, subroutinize=False)
    assert res == {"missing_injected": 1, "variants_replaced": 1, "total_injected": 2}
    summary = verify_split_font_invariants(skip_otf, miss_otf, vars_otf, full_otf)
    assert summary.missing_count == 1 and summary.variants_count == 1 and summary.hard_keep_leaks == set()


def test_classifier_policy_and_qa_pipelines_and_scoring(
    repo_root: Path, skip_otf: Path, noto_sans: Path | None
) -> None:
    """Exercise `load_variant_policy`, `find_component_slot_boxes`, `classify_tg8105`, `RepairPipeline`, `GatePipeline`, and `select_best_candidate`."""
    policy = load_variant_policy(repo_root / "inputs" / "data_v3" / "variant_policy.tsv")
    for ch in HARD_KEEP_12.values():
        assert policy[ch] == "KEEP"

    if noto_sans is None:
        pytest.skip("No Noto Sans CJK font available locally")

    ids_map = parse_cjkvi_ids(repo_root / "inputs" / "data_v2" / "ids.txt")
    sn_jp = SansLightExtractor(noto_sans, language="ja", weight=300)
    sn_sc = SansLightExtractor(noto_sans, language="zh-Hans", weight=300)
    gate_v3 = StructuralGateV3(sn_jp, sn_sc)
    gate_v45 = StructuralGateV45(sn_jp, sn_sc)

    boxes = find_component_slot_boxes("社", ids_map, sn_sc, frozenset("礻示"), want_exempt=True)
    assert isinstance(boxes, list)

    with SkipProOutlineExtractor(skip_otf) as skip_ext:
        subset_tg = {"一": 1, "社": 1, "红": 1, "语": 1, "直": 1, "令": 1}
        cls = classify_tg8105(subset_tg, skip_ext, sn_jp, sn_sc, gate_v3, ids_map, policy)
        assert cls.labels["社"] == "KEEP_POLICY"
        assert len(cls.labels) == len(subset_tg)

        # RepairPipeline + GatePipeline + select_best_candidate
        sc_cmds = sn_sc.get_cmds("永", unioned=False)
        speck = _rect_cmds(0, 0, 8, 8)
        ctx = GlyphContext(char="永", cmds=list(sc_cmds) + speck, ref_sc_cmds=sc_cmds, check_jp_diff=False)
        rp = RepairPipeline([SpeckleDropRepair(min_area_u2=140.0), PhantomIslandRepair(), WindingRepair()])
        ctx = rp.run(ctx)
        assert len(ctx.repairs) >= 1

        gp = GatePipeline([StructuralGateStage(gate_v45), TopologyGateStage(QAConfig())])
        ok, reasons, metrics = gp.run(ctx)
        assert isinstance(ok, bool) and "sg_chamfer" in metrics

        qa_gate = GlyphQAGateV46(structural_gate=gate_v45, cfg=QAConfig())
        oc = select_best_candidate(
            "永",
            sc_cmds,
            [CandidateItem(source="ref1", cmds=sc_cmds), CandidateItem(source="ref2", cmds=sc_cmds)],
            qa_gate,
            check_jp_diff=False,
            revec_otf_candidates=True,
        )
        assert oc.gate_passed is True and oc.selected_cmds
        summary = summarize_instability_by_radical([oc], ids_map)
        assert len(summary) == 1


def test_batch_synthesizer_dedup_and_sample_selection_and_pseudo_npz(
    repo_root: Path, skip_otf: Path, noto_sans: Path | None, tmp_path: Path
) -> None:
    """Exercise `BatchSynthesizer` (dedup + retries), `run_sample_selection` (OTF-only), `export_pseudo_npz`, and `run_direct_bmp`."""
    if noto_sans is None:
        pytest.skip("No Noto Sans CJK font available locally")

    sn_jp = SansLightExtractor(noto_sans, language="ja", weight=300)
    sn_sc = SansLightExtractor(noto_sans, language="zh-Hans", weight=300)
    sc_cmds = sn_sc.get_cmds("永", unioned=False)

    class _FakePred:
        canvas_size = 64
        padding = 96.0
        trunc_px = 4.0
        in_channels = 4

        def predict_tensors(self, xs, *, mc_dropout=False):
            # Return clean circle SDF
            yy, xx = np.mgrid[0:64, 0:64]
            s = np.clip((18.0 - np.hypot(xx - 32.0, yy - 32.0)) / 4.0, -1.0, 1.0).astype(np.float32)
            return [s for _ in xs], [None for _ in xs]

    synth = BatchSynthesizer(_FakePred(), retry_attempts=((0.0, 40.0),))
    acc, fail = synth.synthesize_with_gate_retries(
        ["永", "永", "不存在_missing"],
        {"永": sc_cmds},
        StructuralGateV45(sn_jp, sn_sc),
        batch_size=2,
        check_jp_diff=False,
    )
    assert "不存在_missing" in fail and fail["不存在_missing"]["reasons"] == ["no_sc_ref"]
    assert ("永" in acc) != ("永" in fail)

    # OTF-only selection + pseudo-label NPZ export + direct BMP from OTF
    out_sel = tmp_path / "sel"
    pseudo_npz = tmp_path / "pseudo.npz"
    res_sel = run_sample_selection(
        chars=["永", "中"],
        noto_sans=noto_sans,
        out_dir=out_sel,
        otf_srcs=[f"skip={skip_otf}"],
        ids_path=repo_root / "inputs" / "data_v2" / "ids.txt",
        skip_otf=skip_otf,
        export_pseudo=pseudo_npz,
        pseudo_min_score=10.0,
    )
    assert res_sel["total"] == 2
    assert (out_sel / "v46_selection_manifest.json").exists()
    assert (out_sel / "v46_instability_by_radical.json").exists()

    # export_pseudo_npz handles empty and non-empty cleanly
    oc_mock = SelectionOutcome(
        char="永",
        selected_source="skip",
        gate_passed=True,
        score=95.0,
        selected_cmds=sc_cmds,
        selected_sdf=None,
        instability_var=0.0,
        mean_pairwise_iou=1.0,
    )
    n_p = export_pseudo_npz([oc_mock], {"永": sc_cmds}, tmp_path / "p64.npz", min_score=80.0, canvas_size=64)
    assert n_p == 1

    # Direct BMP OTF-only mode + malformed OTF spec fails fast
    bmp_res = run_direct_bmp(chars=["永"], bmp_dir=tmp_path / "bmp", otf_srcs=[f"skip={skip_otf}"], size=64)
    assert bmp_res["saved"] == 1
    with pytest.raises(ValueError, match="Expected name=path.otf"):
        run_direct_bmp(chars=["永"], bmp_dir=tmp_path / "bmp", otf_srcs=["malformed_spec"])

    # resolve_target_chars with radicals filter
    rad_chars = resolve_target_chars(
        radicals="纟",
        tg_dir=repo_root / "inputs" / "data_v2" / "tg8105",
        ids_map=parse_cjkvi_ids(repo_root / "inputs" / "data_v2" / "ids.txt"),
    )
    assert "红" in rad_chars


def test_human_sample_discover_ckpt_and_merge_and_prepare(
    repo_root: Path, noto_sans: Path | None, tmp_path: Path
) -> None:
    """`_discover_base_checkpoint` ignores legacy v3 `zh-sdf-light*.pt`; `_merge_extra_arrays` & `build_human_extra_npz` work cleanly."""
    fake_root = tmp_path / "repo"
    fake_root.mkdir(parents=True, exist_ok=True)
    (fake_root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    arch_v3 = fake_root / "archive" / "releases" / "3.0.0-20260101" / "artifacts" / "checkpoints"
    arch_v3.mkdir(parents=True)
    (arch_v3 / "zh-sdf-light-3.0.0.pt").write_bytes(b"v3-unet")

    store = ArtifactStore(fake_root)
    assert _discover_base_checkpoint(store) is None  # MUST NOT pick incompatible v3 UNet!

    # Once a compatible zh-sdf-global checkpoint exists, it picks it
    arch_v4 = fake_root / "archive" / "releases" / "4.6.0-20260201" / "artifacts" / "checkpoints"
    arch_v4.mkdir(parents=True)
    g_ckpt = arch_v4 / "zh-sdf-global-4.6.0.pt"
    g_ckpt.write_bytes(b"v46")
    assert _discover_base_checkpoint(store) == g_ckpt

    # _merge_extra_arrays replaces duplicate chars & validates shape
    base_npz = tmp_path / "base.npz"
    np.savez_compressed(
        base_npz,
        chars=np.array(["红", "中"]),
        inputs_i8=np.zeros((2, 4, 32, 32), dtype=np.int8),
        targets_i8=np.zeros((2, 32, 32), dtype=np.int8),  # 3D
    )
    merged = _merge_extra_arrays(
        human_chars=["红"],
        human_inputs=np.ones((1, 4, 32, 32), dtype=np.int8),
        human_targets=np.ones((1, 1, 32, 32), dtype=np.int8),
        base_npz=base_npz,
        base_loss_scale=0.5,
        human_loss_scale=1.0,
    )
    assert merged["chars"] == ["红", "中"] and merged["n_replaced"] == 1

    # build_human_extra_npz on real sample OTF at canvas_size=32 + cache reuse
    sample_otf = repo_root / "inputs" / "manual_review" / "CnS-Font-Human-sample.otf"
    if noto_sans is not None and sample_otf.exists():
        info = inspect_sample_otf(sample_otf)
        out_npz = tmp_path / "human.npz"
        meta_p = tmp_path / "human.meta.json"
        audit_p = tmp_path / "human.audit.json"
        r1 = build_human_extra_npz(
            tag="test",
            sample_info=info,
            noto=noto_sans,
            sc_index=2,
            noto_weight=300,
            ids_map={},
            in_skip=set(),
            tg_levels={},
            canvas_size=32,
            base_npz=None,
            base_loss_scale=0.85,
            human_loss_scale=1.0,
            val_target_size=10,
            extra_val_ratio=0.1,
            exclude_chars=set(),
            out_npz=out_npz,
            meta_path=meta_p,
            audit_path=audit_p,
            signature="sig123",
        )
        assert r1["reused"] is False and out_npz.exists()
        r2 = build_human_extra_npz(
            tag="test",
            sample_info=info,
            noto=noto_sans,
            sc_index=2,
            noto_weight=300,
            ids_map={},
            in_skip=set(),
            tg_levels={},
            canvas_size=32,
            base_npz=None,
            base_loss_scale=0.85,
            human_loss_scale=1.0,
            val_target_size=10,
            extra_val_ratio=0.1,
            exclude_chars=set(),
            out_npz=out_npz,
            meta_path=meta_p,
            audit_path=audit_p,
            signature="sig123",
        )
        assert r2["reused"] is True


def test_analysis_release_ordering_and_zoom_compare(
    skip_otf: Path, noto_sans: Path | None, tmp_path: Path
) -> None:
    """`resolve_release_dirs` picks newest buildtime first; `render_zoom_compare` renders PNG cleanly."""
    fake_root = tmp_path / "rel_repo"
    fake_root.mkdir(parents=True, exist_ok=True)
    (fake_root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    dist = fake_root / "dist"
    dist.mkdir(parents=True)
    (dist / "CnS-SkipPro-B-4.8.0-202601010000-Missing.otf").write_bytes(b"old")
    (dist / "CnS-SkipPro-B-4.8.0-202612020000-Missing.otf").write_bytes(b"new")

    _, _, resolved = resolve_release_dirs("4.8.0", root=fake_root)
    assert resolved == "4.8.0-202612020000"

    if noto_sans is not None:
        out_png = tmp_path / "zoom.png"
        render_zoom_compare(
            chars="永",
            src_specs=[f"skip={skip_otf}"],
            out_path=out_png,
            noto_sans=noto_sans,
            donor="永",
            skip_otf=skip_otf,
            cell=64,
            nodes=True,
        )
        assert out_png.exists() and out_png.stat().st_size > 200
        with pytest.raises(ValueError, match="format name=path.otf"):
            render_zoom_compare(chars="永", src_specs=["no_equals"], out_path=out_png, noto_sans=noto_sans)


def test_cli_inproc_config_propagation_and_validation(
    repo_root: Path, skip_otf: Path, noto_sans: Path | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Verify in-process `cns` CLI subcommands honor `--config`/`--set` and reject bad inputs cleanly."""
    # 1. `cns stats` in-process
    rc = cns_main(["stats"])
    assert rc == 0
    assert "{" in capsys.readouterr().out

    # 2. `cns bmp` with `--config` + `--set` in-process (OTF source)
    bmp_dir = tmp_path / "cli_bmp"
    rc = cns_main([
        "bmp",
        "--config", str(repo_root / "configs" / "bmp-sampling.yaml"),
        "--set", "inference.bmp_size=64",
        "--otf_src", f"skip={skip_otf}",
        "--chars", "永",
        "--out_dir", str(bmp_dir),
    ])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["saved"] == 1

    # 3. `cns sample --direct_bmp` honors `--set inference.bmp_size=64`
    rc = cns_main([
        "sample",
        "--direct_bmp",
        "--config", str(repo_root / "configs" / "bmp-sampling.yaml"),
        "--set", "inference.bmp_size=64",
        "--otf_src", f"skip={skip_otf}",
        "--chars", "永",
        "--bmp_dir", str(tmp_path / "cli_sample_bmp"),
    ])
    assert rc == 0

    # 4. `cns train` honors `--config` / `--set` overrides (mocking `run_training`)
    captured_train: Dict[str, object] = {}

    def _fake_run_training(**kwargs):
        captured_train.update(kwargs)
        return {"ok": True, "epoch_logs": []}

    monkeypatch.setattr("cns.pipelines.train.run_training", _fake_run_training)
    if noto_sans is not None:
        rc = cns_main([
            "train",
            "--config", str(repo_root / "configs" / "release-4.8.yaml"),
            "--set", "train.batch_size=8",
            "--set", "train.stage2_epochs=3",
            "--set", "model.d_model=256",
            "--set", "canvas.canvas_size=128",
            "--noto_sans", str(noto_sans),
        ])
        assert rc == 0
        assert captured_train["batch_size"] == 8
        assert captured_train["stage2_epochs"] == 3
        assert captured_train["d_model"] == 256
        assert captured_train["canvas_size"] == 128

    # 5. `cns build` honors `--config` / `--set` overrides (mocking `run_build_tg8105`)
    captured_build: Dict[str, object] = {}

    def _fake_run_build(**kwargs):
        captured_build.update(kwargs)
        return {"ok": True}

    monkeypatch.setattr("cns.cli.commands.run_build_tg8105", _fake_run_build)
    if noto_sans is not None:
        rc = cns_main([
            "build",
            "--config", str(repo_root / "configs" / "release-4.8.yaml"),
            "--set", "build.batch_size=12",
            "--set", "qa.detail_qa=true",
            "--set", "vectorizer.smooth_iters=7",
            "--ckpt_path", str(tmp_path / "dummy.pt"),
            "--noto_sans", str(noto_sans),
        ])
        assert rc == 0
        assert captured_build["batch_size"] == 12
        assert captured_build["detail_qa"] is True
        assert captured_build["emit_full"] is True
        assert captured_build["vec_params"].smooth_iters == 7

    # 6. `cns zoom` rejects invalid --view cleanly with SystemExit
    with pytest.raises(SystemExit, match="Invalid --view"):
        cns_main(["zoom", "--chars", "永", "--out", str(tmp_path / "z.png"), "--view", "10,20,5,30"])

    # 7. `cns train-human` rejects non-integer --noto_weight cleanly & accepts legacy aliases
    with pytest.raises(SystemExit, match="Invalid --noto_weight"):
        cns_main(["train-human", "--dry_run", "--noto_weight", "not_an_int"])

    if noto_sans is not None:
        rc = cns_main([
            "train-human",
            "--dry_run",
            "--tag", "4.8.0-aliascheck",
            "--epochs", "4",
            "--lr", "1e-5",
            "--noto_sans", str(noto_sans),
        ])
        assert rc == 0
        # Clean up dry-run manifest created under artifacts/metrics
        dry_manifest = repo_root / "artifacts" / "metrics" / "train-launch-4.8.0-aliascheck.json"
        if dry_manifest.exists():
            dry_manifest.unlink()
