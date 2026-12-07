"""Full TG-8105 synthesis & packaging pipeline powered by `SDFPredictor` + `SinglePassVectorizer`."""

from __future__ import annotations

import json
import os
import tempfile
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from cns.features.channels import (
    build_conditioning_channels,
    build_deskinned_channels,
    pack_input_tensor,
)
from cns.fonts.extractors import SansLightExtractor, SkipProOutlineExtractor
from cns.fonts.invariants import HARD_KEEP_CHARS, verify_split_font_invariants
from cns.fonts.packager import build_standalone_cns_otf, merge_split_fonts
from cns.geometry.contours import count_outline_stats
from cns.geometry.types import BBox, DrawCmd
from cns.inference.predictor import SDFPredictor
from cns.linguistics.classifier import classify_tg8105, load_variant_policy
from cns.linguistics.ids import parse_cjkvi_ids
from cns.linguistics.tg8105 import load_tg8105_table
from cns.qa.context import QAConfig
from cns.qa.gates import GlyphQAGateV46, StructuralGateV3, StructuralGateV45, evaluate_qa_cpu_parts
from cns.qa.repairs import repair_phantom_islands
from cns.runtime.artifacts import ArtifactStore, sanitize_ps_tag
from cns.runtime.lineage import LineageRecord, git_head_sha, write_json_atomic
from cns.runtime.parallel import get_mp_context
from cns.vectorize.single_pass import VecParams, sdf_to_cmds_single_pass


def _init_cpu_worker() -> None:
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass


def _build_static_channels_worker(
    args: Tuple[str, List[DrawCmd], int, float, float],
) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ch, cmds, canvas_size, padding, trunc_px = args
    sl, dtu, c2, s2 = build_deskinned_channels(
        cmds, canvas_size=canvas_size, padding=padding, trunc_px=trunc_px
    )
    return ch, sl, dtu, c2, s2


def _vectorize_and_qa_worker(
    args: Tuple[str, np.ndarray, List[DrawCmd], VecParams, Optional[QAConfig], Optional[List[BBox]]],
) -> Tuple[str, List[DrawCmd], dict, Optional[tuple]]:
    ch, sdf_arr, sc_c, vec_params, qa_cfg, ex_boxes = args
    raw_cmds, stats = sdf_to_cmds_single_pass(sdf_arr, vec_params)
    if not raw_cmds:
        empty_st = {
            "snapped_segs": 0,
            "line_segs": 0,
            "curved_segs": 0,
            "reverted_contours": 0,
            "dropped_speckles": 0,
            "repaired_phantoms": 0,
            "extra_large_strokes": 0,
            "v46_contours": 0,
            "v46_max_dev_u": 0.0,
            "v46_p95_dev_u": 0.0,
        }
        return ch, [], empty_st, None

    dropped_vec = int(stats.get("dropped_specks", 0)) + int(stats.get("dropped_pinholes", 0))
    opt_st = {
        "snapped_segs": int(stats.get("axis_snapped", 0)),
        "line_segs": int(stats.get("lines", 0)),
        "curved_segs": int(stats.get("curves", 0)),
        "reverted_contours": int(stats.get("refits", 0)),
        "dropped_speckles": dropped_vec,
        "repaired_phantoms": 0,
        "extra_large_strokes": 0,
        "v46_contours": int(stats.get("contours", 0)),
        "v46_max_dev_u": float(stats.get("max_dev_u", 0.0)),
        "v46_p95_dev_u": float(stats.get("p95_dev_u", 0.0)),
    }

    if qa_cfg is not None:
        dev_hint = (opt_st["v46_max_dev_u"], opt_st["v46_p95_dev_u"])
        qa_parts = evaluate_qa_cpu_parts(
            raw_cmds,
            sc_c,
            qa_cfg,
            sdf_2d=sdf_arr,
            exempt_boxes=ex_boxes,
            repair_phantoms=True,
            precomputed_sdf_dev=dev_hint,
        )
        return ch, raw_cmds, opt_st, qa_parts

    clean_cmds, n_rep, n_extra = repair_phantom_islands(raw_cmds, sc_c)
    opt_st["dropped_speckles"] = dropped_vec + int(n_rep)
    opt_st["repaired_phantoms"] = int(n_rep)
    opt_st["extra_large_strokes"] = int(n_extra)
    return ch, clean_cmds, opt_st, None


class BatchSynthesizer:
    """High-throughput batched synthesizer using unified `SDFPredictor` + multiprocess vectorization."""

    def __init__(
        self,
        predictor: SDFPredictor,
        *,
        vec_params: Optional[VecParams] = None,
        retry_attempts: Tuple[Tuple[float, float], ...] = ((0.0, 40.0), (-0.04, 43.0), (0.05, 37.0)),
    ) -> None:
        self.predictor = predictor
        self.vec_params = vec_params or VecParams()
        self.retry_attempts = retry_attempts

    def _predict_from_cache(
        self,
        chars: List[str],
        static_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]],
        *,
        dw: float,
        r_u: float,
        batch_size: int,
    ) -> List[np.ndarray]:
        out: List[np.ndarray] = []
        p = self.predictor
        for st in range(0, len(chars), batch_size):
            sub_chars = chars[st : st + batch_size]
            xs: List[np.ndarray] = []
            for ch in sub_chars:
                sl, dtu, c2, s2, rmask = static_cache[ch]
                xs.append(
                    pack_input_tensor(
                        sl,
                        dtu,
                        c2,
                        s2,
                        uniform_half_width_u=r_u,
                        canvas_size=p.canvas_size,
                        padding=p.padding,
                        trunc_px=p.trunc_px,
                        sdf_shift=dw,
                        radical_mask=rmask if p.in_channels >= 5 else None,
                    )
                )
            sdfs, _ = p.predict_tensors(xs, mc_dropout=False)
            out.extend(sdfs)
        return out

    def synthesize_with_gate_retries(
        self,
        chars: List[str],
        sn_sc_cmds_map: Dict[str, List[DrawCmd]],
        gate: StructuralGateV3,
        *,
        ids_map: Optional[Dict[str, str]] = None,
        exempt_boxes_map: Optional[Dict[str, List[BBox]]] = None,
        batch_size: int = 16,
        check_jp_diff: bool = True,
        qa_gate: Optional[GlyphQAGateV46] = None,
    ) -> Tuple[Dict[str, Tuple[List[DrawCmd], str, dict]], Dict[str, dict]]:
        accepted: Dict[str, Tuple[List[DrawCmd], str, dict]] = {}
        last_diag: Dict[str, dict] = {}
        if not chars:
            return accepted, last_diag

        ref_cmds_map: Dict[str, List[DrawCmd]] = {}
        remaining: List[str] = []
        for ch in dict.fromkeys(chars):
            sc_c = sn_sc_cmds_map.get(ch)
            if sc_c:
                ref_cmds_map[ch] = sc_c
                remaining.append(ch)
            else:
                last_diag[ch] = {"passed": False, "reasons": ["no_sc_ref"]}

        if not remaining:
            return accepted, last_diag

        ids_map = ids_map or {}
        cpu_n = os.cpu_count() or 4
        workers = min(12, max(1, cpu_n - 2)) if cpu_n >= 4 else max(1, cpu_n)
        use_mp = workers > 1 and len(remaining) >= 4
        qa_cfg = qa_gate.cfg if qa_gate is not None else None
        p = self.predictor
        use_rmask = p.in_channels >= 5
        static_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}

        def _process(
            ch: str,
            cmds_out: List[DrawCmd],
            opt_st: dict,
            qa_parts: Optional[tuple],
            sdf_arr: np.ndarray,
            att_idx: int,
        ) -> Tuple[bool, List[DrawCmd], dict]:
            sc_c = ref_cmds_map[ch]
            ex_boxes = (exempt_boxes_map or {}).get(ch) or None
            if qa_gate is not None:
                qa_res = qa_gate.evaluate(
                    cmds_out,
                    ch,
                    sc_c,
                    sdf_2d=sdf_arr,
                    exempt_boxes=ex_boxes,
                    check_jp_diff=check_jp_diff,
                    repair_phantoms=True,
                    precomputed_parts=qa_parts,
                )
                opt_st["repaired_phantoms"] = int(qa_res.repaired_phantoms)
                opt_st["dropped_speckles"] = int(opt_st["dropped_speckles"]) + int(qa_res.repaired_phantoms)
                diag = {
                    **qa_res.metrics,
                    **opt_st,
                    "passed": qa_res.passed,
                    "qa_score": qa_res.score,
                    "reasons": qa_res.hard_reasons,
                    "attempt": att_idx,
                }
                return qa_res.passed, qa_res.repaired_cmds, diag

            if int(opt_st.get("extra_large_strokes", 0)) > 0:
                return False, cmds_out, {
                    "passed": False,
                    "reasons": [f"extra_stroke={opt_st['extra_large_strokes']}"],
                    **opt_st,
                    "attempt": att_idx,
                }
            ok, gm = gate.check(cmds_out, ch, exempt_boxes=ex_boxes, check_jp_diff=check_jp_diff)
            return ok, cmds_out, {**gm, **opt_st, "attempt": att_idx}

        def _run_all(ex: Optional[ProcessPoolExecutor]) -> None:
            nonlocal remaining
            prep_tasks = [
                (ch, ref_cmds_map[ch], p.canvas_size, p.padding, p.trunc_px)
                for ch in remaining
            ]
            if ex is not None:
                chunk_sz = max(1, min(16, len(prep_tasks) // (workers * 2) or 1))
                for ch, sl, dtu, c2, s2 in ex.map(
                    _build_static_channels_worker, prep_tasks, chunksize=chunk_sz
                ):
                    rmask = build_conditioning_channels(
                        ch, ids_map, p.canvas_size, in_channels=p.in_channels
                    )
                    static_cache[ch] = (sl, dtu, c2, s2, rmask)
            else:
                for t in prep_tasks:
                    ch, sl, dtu, c2, s2 = _build_static_channels_worker(t)
                    rmask = build_conditioning_channels(
                        ch, ids_map, p.canvas_size, in_channels=p.in_channels
                    )
                    static_cache[ch] = (sl, dtu, c2, s2, rmask)

            for att_idx, (dw, r_u) in enumerate(self.retry_attempts):
                if not remaining:
                    break
                preds = self._predict_from_cache(
                    remaining, static_cache, dw=dw, r_u=r_u, batch_size=batch_size
                )
                sdf_by_ch = dict(zip(remaining, preds))
                vec_tasks = [
                    (
                        ch,
                        sdf_arr,
                        ref_cmds_map[ch],
                        self.vec_params,
                        qa_cfg,
                        (exempt_boxes_map or {}).get(ch) or None,
                    )
                    for ch, sdf_arr in zip(remaining, preds)
                ]
                next_remaining: List[str] = []
                if ex is not None and len(vec_tasks) >= 4:
                    chunk_sz = max(1, min(8, len(vec_tasks) // (workers * 2) or 1))
                    results_iter = ex.map(_vectorize_and_qa_worker, vec_tasks, chunksize=chunk_sz)
                else:
                    results_iter = (_vectorize_and_qa_worker(t) for t in vec_tasks)

                for ch, cmds_out, opt_st, qa_parts in results_iter:
                    ok, cmds, meta = _process(ch, cmds_out, opt_st, qa_parts, sdf_by_ch[ch], att_idx)
                    if ok:
                        accepted[ch] = (cmds, f"Tier3_GlobalSDF_v46(att={att_idx})", meta)
                        last_diag.pop(ch, None)
                    else:
                        meta["fallback_cmds"] = cmds
                        prev_diag = last_diag.get(ch)
                        if prev_diag is None or float(meta.get("qa_score", -999.0)) >= float(
                            prev_diag.get("qa_score", -999.0)
                        ):
                            last_diag[ch] = meta
                        next_remaining.append(ch)
                remaining = next_remaining

        if use_mp:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=get_mp_context(),
                initializer=_init_cpu_worker,
            ) as ex:
                _run_all(ex)
        else:
            _run_all(None)

        return accepted, last_diag


def run_build_tg8105(
    *,
    skip_otf: Path,
    noto_sans: Path,
    tg_dir: Path,
    ids_path: Path,
    policy_tsv: Path,
    ckpt_path: Path,
    dist_dir: Path,
    metrics_dir: Path,
    review_dir: Path,
    version_tag: str,
    noto_weight: Optional[int] = None,
    batch_size: int = 16,
    max_shift_px: Optional[float] = None,
    detail_qa: bool = False,
    emit_full: bool = False,
    vec_params: Optional[VecParams] = None,
) -> Dict[str, Any]:
    """Execute full TG-8105 classification, batched synthesis, packaging, and invariant verification."""
    t0 = time.time()
    ids_map = parse_cjkvi_ids(ids_path)
    if len(ids_map) < 10000:
        raise RuntimeError(f"IDS table too small ({len(ids_map)} entries from {ids_path}).")

    predictor = SDFPredictor(
        ckpt_path,
        max_shift_px=max_shift_px,
        noto_weight=noto_weight,
        ids_map=ids_map,
    )
    eff_noto_weight = predictor.noto_weight

    skip_ext = SkipProOutlineExtractor(skip_otf)
    try:
        sn_jp = SansLightExtractor(noto_sans, language="ja", weight=eff_noto_weight)
        sn_sc = SansLightExtractor(noto_sans, language="zh-Hans", weight=eff_noto_weight)

        cls_gate = StructuralGateV3(sn_jp, sn_sc)
        accept_gate = StructuralGateV45(sn_jp, sn_sc)
        qa_gate = (
            GlyphQAGateV46(structural_gate=accept_gate, cfg=QAConfig(trunc_px=predictor.trunc_px))
            if detail_qa
            else None
        )

        tg_levels = load_tg8105_table(tg_dir)
        policy_map = load_variant_policy(policy_tsv)

        print(f"[cns-build] Loaded {len(ids_map)} IDS entries | Classifying TG-8105...", flush=True)
        cls_res = classify_tg8105(tg_levels, skip_ext, sn_jp, sn_sc, cls_gate, ids_map, policy_map)
        print(
            f"[cns-build] Classification: missing={len(cls_res.missing)} | sc_variant={len(cls_res.sc_variant)} | "
            f"keep_policy={len(cls_res.keep_policy)} | keep_same_gid={len(cls_res.keep_same_gid)} | "
            f"keep_v1_v2={len(cls_res.keep_v1_v2)} | keep_already_sc={len(cls_res.keep_already_sc)}",
            flush=True,
        )
        if len(cls_res.sc_variant) == 0:
            raise RuntimeError("Classifier produced 0 SC variants!")

        synth = BatchSynthesizer(predictor, vec_params=vec_params)
        store = ArtifactStore()
        lineage = LineageRecord(
            run_type="build_tg8105",
            semver=version_tag,
            git_commit=git_head_sha(store.root),
            config={"ckpt_path": str(ckpt_path), "detail_qa": detail_qa, "noto_weight": eff_noto_weight},
        )
        lineage.add_input("skip_otf", skip_otf, root=store.root)
        lineage.add_input("ckpt_path", ckpt_path, root=store.root)

        missing_targets = [c for c in cls_res.missing if c not in HARD_KEEP_CHARS]
        variant_targets = [c for c in cls_res.sc_variant if c not in HARD_KEEP_CHARS]

        sc_cmds_map: Dict[str, List[DrawCmd]] = {}
        for ch in tqdm(variant_targets + missing_targets, desc="Extracting SC refs", mininterval=10):
            cmds = sn_sc.get_gid_and_cmds(ch, "zh-Hans")[1]
            if cmds:
                sc_cmds_map[ch] = cmds
    finally:
        skip_ext.close()

    missing_cmds: Dict[int, List[DrawCmd]] = {}
    variant_cmds: Dict[int, List[DrawCmd]] = {}
    needs_review_cmds: Dict[int, List[DrawCmd]] = {}
    needs_review_info: Dict[str, dict] = {}
    manifest: Dict[str, dict] = {}
    tier_counts_m: Counter = Counter()
    tier_counts_v: Counter = Counter()
    zero_mid_cnt = 0
    total_dropped_speckles = 0
    total_repaired_phantoms = 0
    total_snapped_segs = 0
    total_line_segs = 0
    total_reverted_contours = 0

    def _record_accept(ch: str, cmds: List[DrawCmd], tag: str, gm: dict, is_variant: bool) -> None:
        nonlocal zero_mid_cnt, total_dropped_speckles, total_repaired_phantoms
        nonlocal total_snapped_segs, total_line_segs, total_reverted_contours
        st = count_outline_stats(cmds)
        if st["mid_stem_nodes"] == 0:
            zero_mid_cnt += 1
        total_dropped_speckles += int(gm.get("dropped_speckles", 0))
        total_repaired_phantoms += int(gm.get("repaired_phantoms", 0))
        total_snapped_segs += int(gm.get("snapped_segs", 0))
        total_line_segs += int(gm.get("line_segs", 0))
        total_reverted_contours += int(gm.get("reverted_contours", 0))
        if is_variant:
            variant_cmds[ord(ch)] = cmds
            tier_counts_v[tag.split("(")[0]] += 1
        else:
            missing_cmds[ord(ch)] = cmds
            tier_counts_m[tag.split("(")[0]] += 1
        manifest[ch] = {
            "codepoint": f"U+{ord(ch):04X}",
            "target_font": "SCVariants" if is_variant else "Missing",
            "tier": tag,
            "gate_passed": True,
            "on_curve_nodes": st["on_curve_nodes"],
            "mid_stem_nodes": st["mid_stem_nodes"],
            **{k: v for k, v in gm.items() if k != "fallback_cmds"},
        }

    def _record_reject(ch: str, meta: dict, is_variant: bool) -> None:
        fb = meta.pop("fallback_cmds", [])
        if fb:
            needs_review_cmds[ord(ch)] = fb
        needs_review_info[ch] = {
            "codepoint": f"U+{ord(ch):04X}",
            "target_font": "SCVariants" if is_variant else "Missing",
            **meta,
        }
        manifest[ch] = {
            "codepoint": f"U+{ord(ch):04X}",
            "target_font": "BlockedToReview",
            "intended_font": "SCVariants" if is_variant else "Missing",
            "gate_passed": False,
            **meta,
        }

    print(f"[cns-build] Synthesizing {len(variant_targets)} SCVariants...", flush=True)
    acc_v, fail_v = synth.synthesize_with_gate_retries(
        variant_targets,
        sc_cmds_map,
        accept_gate,
        ids_map=ids_map,
        exempt_boxes_map=cls_res.exempt_boxes_map,
        batch_size=batch_size,
        check_jp_diff=True,
        qa_gate=qa_gate,
    )
    for ch, (cmds, tag, meta) in acc_v.items():
        _record_accept(ch, cmds, tag, meta, True)
    for ch, meta in fail_v.items():
        _record_reject(ch, meta, True)

    print(f"[cns-build] Synthesizing {len(missing_targets)} Missing...", flush=True)
    acc_m, fail_m = synth.synthesize_with_gate_retries(
        missing_targets,
        sc_cmds_map,
        accept_gate,
        ids_map=ids_map,
        exempt_boxes_map=cls_res.exempt_boxes_map,
        batch_size=batch_size,
        check_jp_diff=False,
        qa_gate=qa_gate,
    )
    for ch, (cmds, tag, meta) in acc_m.items():
        _record_accept(ch, cmds, tag, meta, False)
    for ch, meta in fail_m.items():
        _record_reject(ch, meta, False)

    dist_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    review_dir.mkdir(parents=True, exist_ok=True)

    vtag_ps = sanitize_ps_tag(version_tag)
    missing_otf = dist_dir / f"CnS-SkipPro-B-{version_tag}-Missing.otf"
    variants_otf = dist_dir / f"CnS-SkipPro-B-{version_tag}-SCVariants.otf"

    n_miss = build_standalone_cns_otf(
        skip_otf,
        missing_otf,
        missing_cmds,
        family_name="CnS SkipPro B Missing",
        style_name="Bold",
        ps_name="CnSSkipProB-Missing",
        subroutinize=True,
    )
    n_vars = build_standalone_cns_otf(
        skip_otf,
        variants_otf,
        variant_cmds,
        family_name="CnS SkipPro B SC Variants",
        style_name="Bold",
        ps_name="CnSSkipProB-SCVariants",
        subroutinize=True,
    )
    lineage.add_output("missing_otf", missing_otf, root=store.root)
    lineage.add_output("variants_otf", variants_otf, root=store.root)

    write_json_atomic(review_dir / f"needs-review-{version_tag}.json", needs_review_info)
    if needs_review_cmds:
        build_standalone_cns_otf(
            skip_otf,
            review_dir / f"needs-review-{version_tag}.otf",
            needs_review_cmds,
            family_name=f"CnS {version_tag} Needs Review",
            style_name="Bold",
            ps_name=f"CnS{vtag_ps}NeedsReview-Bold",
            subroutinize=False,
        )

    if emit_full:
        full_otf = dist_dir / f"CnS-SkipPro-B-{version_tag}-Full.otf"
        merge_split_fonts(skip_otf, missing_otf, variants_otf, full_otf, subroutinize=True)
        verify_split_font_invariants(skip_otf, missing_otf, variants_otf, full_otf)
        lineage.add_output("full_otf", full_otf, root=store.root)
        with SkipProOutlineExtractor(full_otf) as ext_merged:
            covered_by_level = {
                lv: sum(1 for c, clv in tg_levels.items() if clv == lv and ext_merged.has_char(c))
                for lv in (1, 2, 3)
            }
    else:
        with tempfile.TemporaryDirectory() as tmpd:
            tmp_merged = Path(tmpd) / f"tmp_merged_{version_tag}.otf"
            merge_split_fonts(skip_otf, missing_otf, variants_otf, tmp_merged, subroutinize=False)
            verify_split_font_invariants(skip_otf, missing_otf, variants_otf, tmp_merged)
            with SkipProOutlineExtractor(tmp_merged) as ext_merged:
                covered_by_level = {
                    lv: sum(1 for c, clv in tg_levels.items() if clv == lv and ext_merged.has_char(c))
                    for lv in (1, 2, 3)
                }

    total_targets = len(missing_targets) + len(variant_targets)
    total_passed = n_miss + n_vars
    metrics = {
        "elapsed_sec": round(time.time() - t0, 1),
        "tonggui_total": len(tg_levels),
        "missing_targets": len(missing_targets),
        "missing_packed": n_miss,
        "variant_targets": len(variant_targets),
        "variants_packed": n_vars,
        "blocked_to_review": len(needs_review_info),
        "gate_pass_rate": round(total_passed / float(max(total_targets, 1)), 4),
        "zero_mid_share": round(zero_mid_cnt / float(max(total_passed, 1)), 4),
        "total_snapped_segs": total_snapped_segs,
        "total_line_segs": total_line_segs,
        "total_reverted_contours": total_reverted_contours,
        "total_dropped_speckles": total_dropped_speckles,
        "total_repaired_phantoms": total_repaired_phantoms,
        "tier_breakdown_missing": dict(tier_counts_m),
        "tier_breakdown_variants": dict(tier_counts_v),
        "keep_policy_12_tg": len(cls_res.keep_policy),
        "keep_same_gid": len(cls_res.keep_same_gid),
        "keep_v1_v2_exempt": len(cls_res.keep_v1_v2),
        "keep_already_sc": len(cls_res.keep_already_sc),
        "merged_tg_coverage_by_level": covered_by_level,
        "merged_tg_total_covered": sum(covered_by_level.values()),
        "model": f"{predictor.arch} in_ch={predictor.in_channels} max_shift={predictor.max_shift_px}",
        "checkpoint_warnings": predictor.warnings,
        "invariants": {
            "missing_disjoint_variants": True,
            "missing_disjoint_base": True,
            "variants_subset_base": True,
            "hard_keep_12_point_exact": True,
        },
        "lineage": {
            "run_type": lineage.run_type,
            "semver": lineage.semver,
            "git_commit": lineage.git_commit,
            "inputs": lineage.inputs,
            "outputs": lineage.outputs,
        },
    }
    write_json_atomic(metrics_dir / f"glyph-manifest-{version_tag}.json", manifest)
    write_json_atomic(metrics_dir / f"metrics-{version_tag}.json", metrics)
    return metrics
