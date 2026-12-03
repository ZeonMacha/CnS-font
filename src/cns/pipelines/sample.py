"""Sampling, direct-bitmap export, and multi-candidate selection pipelines."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from cns.features.channels import build_deskinned_channels, pack_input_tensor
from cns.fonts.extractors import SansLightExtractor, SkipProOutlineExtractor
from cns.fonts.packager import build_standalone_cns_otf
from cns.geometry.raster import rasterize_cmds
from cns.geometry.sdf import mask_to_normalized_sdf
from cns.geometry.types import DrawCmd
from cns.inference.aggregators import (
    AggregatorChain,
    ConsensusMeanAggregator,
    FogStatsAggregator,
    PassThroughAggregator,
)
from cns.inference.perturbations import (
    IdentityPerturbation,
    MCDropoutPerturbation,
    PerturbationChain,
    RandomJitterPerturbation,
    TranslateTTAPerturbation,
    WidthJitterPerturbation,
)
from cns.inference.predictor import SDFPredictor, infer_version_tag
from cns.inference.runner import InferencePipeline, NotoInputSource
from cns.inference.sinks import BitmapSink, ContactSheetSink, NPZDumpSink, VectorizeQASink
from cns.linguistics.ids import parse_cjkvi_ids
from cns.linguistics.tg8105 import load_tg8105_table
from cns.qa.context import QAConfig
from cns.qa.gates import GlyphQAGateV46, StructuralGateV45
from cns.qa.scoring import CandidateItem, SelectionOutcome, select_best_candidate, summarize_instability_by_radical
from cns.runtime.lineage import atomic_write_path, write_json_atomic
from cns.vectorize.single_pass import SinglePassVectorizer, VecParams


def parse_otf_sources(raw_specs: Sequence[str]) -> List[Tuple[str, SkipProOutlineExtractor]]:
    out: List[Tuple[str, SkipProOutlineExtractor]] = []
    try:
        for spec in raw_specs:
            if "=" not in spec:
                raise ValueError(f"Expected name=path.otf, got: {spec}")
            name, path_s = spec.split("=", 1)
            clean_name = name.strip()
            if not clean_name:
                raise ValueError(f"Empty source name in spec: {spec}")
            p = Path(path_s)
            if not p.exists():
                raise FileNotFoundError(f"OTF source not found: {p}")
            out.append((clean_name, SkipProOutlineExtractor(p)))
    except BaseException:
        for _, ext in out:
            ext.close()
        raise
    return out


def resolve_target_chars(
    *,
    chars: str = "",
    radicals: str = "",
    tg_dir: Optional[Path] = None,
    ids_map: Optional[Dict[str, str]] = None,
) -> List[str]:
    if chars:
        return list(dict.fromkeys(ch for ch in chars if ch.strip()))
    if tg_dir is None:
        return []
    all_tg = sorted(load_tg8105_table(tg_dir).keys())
    if radicals:
        rads = [r.strip() for r in radicals.split(",") if r.strip()]
        imap = ids_map or {}
        return [ch for ch in all_tg if any(r in imap.get(ch, "") for r in rads)]
    return all_tg


def export_pseudo_npz(
    outcomes: Sequence[SelectionOutcome],
    sc_cmds_map: Dict[str, List[DrawCmd]],
    out_npz: Path,
    *,
    min_score: float = 82.0,
    canvas_size: int = 256,
) -> int:
    chosen = [
        oc
        for oc in outcomes
        if oc.gate_passed and oc.score >= min_score and oc.selected_cmds and oc.char in sc_cmds_map
    ]
    if not chosen:
        return 0

    trunc_px = 16.0 * (canvas_size / 256.0)
    chars_out: List[str] = []
    inputs_i8 = np.empty((len(chosen), 4, canvas_size, canvas_size), dtype=np.int8)
    targets_i8 = np.empty((len(chosen), 1, canvas_size, canvas_size), dtype=np.int8)
    weights = np.empty((len(chosen),), dtype=np.float32)

    for i, oc in enumerate(chosen):
        chars_out.append(oc.char)
        sl, dtu, c2, s2 = build_deskinned_channels(
            sc_cmds_map[oc.char], canvas_size=canvas_size, padding=96.0, trunc_px=trunc_px
        )
        x_f = pack_input_tensor(
            sl,
            dtu,
            c2,
            s2,
            uniform_half_width_u=40.0,
            canvas_size=canvas_size,
            padding=96.0,
            trunc_px=trunc_px,
        )
        if oc.selected_sdf is not None and oc.selected_sdf.shape == (canvas_size, canvas_size):
            y_f = oc.selected_sdf[None, :, :].astype(np.float32)
        else:
            m_tg = rasterize_cmds(oc.selected_cmds, canvas_size=canvas_size * 2, padding=96.0)
            y_f = mask_to_normalized_sdf(m_tg, canvas_size, trunc_px=trunc_px)[None, :, :]
        inputs_i8[i] = np.clip(np.round(x_f * 127.0), -127, 127).astype(np.int8)
        targets_i8[i] = np.clip(np.round(y_f * 127.0), -127, 127).astype(np.int8)
        conf = 0.6 + 0.4 * float(np.clip((oc.score - min_score) / max(115.0 - min_score, 1.0), 0.0, 1.0))
        weights[i] = conf

    with atomic_write_path(out_npz, suffix=".npz") as tmp_p:
        with tmp_p.open("wb") as fh:
            np.savez_compressed(
                fh,
                chars=np.array(chars_out),
                inputs_i8=inputs_i8,
                targets_i8=targets_i8,
                weights=weights,
            )
    return len(chosen)


def run_direct_bmp(
    *,
    chars: Sequence[str],
    bmp_dir: Path,
    ckpt: Optional[Path] = None,
    otf_srcs: Sequence[str] = (),
    noto_sans: Optional[Path] = None,
    noto_weight: Optional[int] = None,
    ids_path: Optional[Path] = None,
    version: str = "",
    size: int = 256,
    ext: str = "png",
    binary: bool = False,
    dw: float = 0.0,
    r_u: float = 40.0,
    num_samples: int = 1,
    mc_dropout: bool = False,
    jitter: bool = False,
    seed: Optional[int] = None,
    dump_npz: Optional[Path] = None,
    contact_sheet_dir: Optional[Path] = None,
    consensus: bool = False,
) -> Dict[str, Any]:
    """Gate-free direct bitmap generation powered by `InferencePipeline` + multi-fanout sinks."""
    t0 = time.time()
    bmp_dir.mkdir(parents=True, exist_ok=True)
    clean_ext = ext.lstrip(".").lower() or "png"
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    n_samples = max(1, int(num_samples))

    use_mc = bool(mc_dropout)
    use_jitter = bool(jitter)
    if n_samples > 1 and not use_mc and not use_jitter:
        use_mc = True
        print(
            f"[cns-bmp] num_samples={n_samples} without --mc/--jitter: auto-enabling MC-Dropout.",
            flush=True,
        )

    if seed is not None and ckpt is not None:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    ids_map = parse_cjkvi_ids(ids_path) if (ids_path and ids_path.exists()) else {}
    saved = 0
    skipped = 0
    warnings_out: List[str] = []
    sink_summaries: Dict[str, Any] = {}

    # Validate & open OTF sources upfront so malformed specs fail fast before neural inference
    otf_extractors = parse_otf_sources(otf_srcs)
    try:
        if ckpt is not None:
            if noto_sans is None or not noto_sans.exists():
                raise FileNotFoundError(f"Valid --noto_sans font required for neural inference: {noto_sans}")
            predictor = SDFPredictor(ckpt, noto_weight=noto_weight, ids_map=ids_map)
            warnings_out.extend(predictor.warnings)
            source = NotoInputSource(noto_sans, language="zh-Hans", weight=predictor.noto_weight)

            if use_jitter:
                pert = RandomJitterPerturbation(
                    num_samples=n_samples,
                    base_dw=dw,
                    base_r_u=r_u,
                    mc_dropout=use_mc,
                    seed=seed,
                )
            elif n_samples > 1 and use_mc:
                pert = MCDropoutPerturbation(num_samples=n_samples, base_dw=dw, base_r_u=r_u)
            else:
                pert = IdentityPerturbation(dw=dw, r_u=r_u, mc_dropout=use_mc)

            agg = (
                ConsensusMeanAggregator(append=True)
                if (consensus and n_samples > 1)
                else PassThroughAggregator()
            )
            ver_tag = version.strip() or infer_version_tag(ckpt)
            bmp_sink = BitmapSink(
                bmp_dir,
                ver_tag=ver_tag,
                timestamp=timestamp,
                size=size,
                fmt=clean_ext,
                binary=binary,
                trunc_px=predictor.trunc_px,
            )
            sinks: List[Any] = [bmp_sink]
            if dump_npz is not None:
                sinks.append(NPZDumpSink(dump_npz))
            if contact_sheet_dir is not None:
                sinks.append(ContactSheetSink(contact_sheet_dir, cell_size=size, trunc_px=predictor.trunc_px))

            with InferencePipeline(
                source=source,
                predictor=predictor,
                perturbation=pert,
                aggregator=agg,
                sinks=sinks,
            ) as pipe:
                rep = pipe.run(chars)
            saved += len(bmp_sink.saved_paths)
            skipped += len(rep.skipped)
            sink_summaries = rep.sink_summaries

        from cns.inference.sinks import _safe_filename_token

        use_explicit_ver_for_otf = bool(version.strip()) and ckpt is None and len(otf_extractors) == 1
        for ch in chars:
            safe_ch = _safe_filename_token(ch, fallback=f"u{ord(ch[0]):04X}" if ch else "ch")
            for src_name, ext_otf in otf_extractors:
                c_otf = ext_otf.get_cmds(ch)
                if not c_otf:
                    continue
                mask = rasterize_cmds(c_otf, canvas_size=size, padding=96.0)
                gray = np.where(mask, 0, 255).astype(np.uint8)
                ver = _safe_filename_token(version.strip() if use_explicit_ver_for_otf else src_name, fallback="otf")
                out_path = bmp_dir / f"{safe_ch}_{ver}_{timestamp}.{clean_ext}"
                Image.fromarray(gray, mode="L").save(out_path)
                saved += 1
    finally:
        for _, ext_otf in otf_extractors:
            ext_otf.close()

    return {
        "elapsed_sec": round(time.time() - t0, 2),
        "saved": saved,
        "skipped": skipped,
        "bmp_dir": str(bmp_dir),
        "mc_dropout": use_mc,
        "jitter": use_jitter,
        "num_samples": n_samples,
        "seed": seed,
        "warnings": warnings_out,
        "sinks": sink_summaries,
    }


def run_sample_selection(
    *,
    chars: Sequence[str],
    noto_sans: Path,
    out_dir: Path,
    ckpt: Optional[Path] = None,
    otf_srcs: Sequence[str] = (),
    noto_weight: Optional[int] = None,
    ids_path: Optional[Path] = None,
    skip_otf: Optional[Path] = None,
    mc_samples: int = 3,
    revec_otf: bool = False,
    use_structural_gate: bool = False,
    export_pseudo: Optional[Path] = None,
    pseudo_min_score: float = 82.0,
    emit_otf: Optional[Path] = None,
    dump_npz: Optional[Path] = None,
    contact_sheet_dir: Optional[Path] = None,
    tag_prefix: str = "sdf",
    vec_params: Optional[VecParams] = None,
) -> Dict[str, Any]:
    """Multi-candidate neural + OTF sampling, QA gating, consensus scoring & export."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    ids_map = parse_cjkvi_ids(ids_path) if (ids_path and ids_path.exists()) else {}

    otf_extractors = parse_otf_sources(otf_srcs)
    pipe: Optional[InferencePipeline] = None
    vec_sink: Optional[VectorizeQASink] = None
    outcomes: List[SelectionOutcome] = []
    sc_cmds_map: Dict[str, List[DrawCmd]] = {}
    manifest: Dict[str, Any] = {}
    otf_glyphs: Dict[int, List[DrawCmd]] = {}

    try:
        predictor: Optional[SDFPredictor] = None
        eff_noto_weight = noto_weight
        if ckpt is not None:
            predictor = SDFPredictor(ckpt, noto_weight=noto_weight, ids_map=ids_map)
            eff_noto_weight = predictor.noto_weight

        sn_sc = SansLightExtractor(noto_sans, language="zh-Hans", weight=eff_noto_weight)
        sn_jp = SansLightExtractor(noto_sans, language="ja", weight=eff_noto_weight) if use_structural_gate else None
        sg = StructuralGateV45(sn_jp, sn_sc) if (use_structural_gate and sn_jp is not None) else None
        qa_cfg = QAConfig(trunc_px=predictor.trunc_px if predictor is not None else 16.0)
        qa_gate = GlyphQAGateV46(structural_gate=sg, cfg=qa_cfg)
        eff_vec_params = vec_params or VecParams()

        if predictor is not None:
            pert = PerturbationChain(
                [
                    WidthJitterPerturbation(tag_prefix=tag_prefix),
                    TranslateTTAPerturbation(tag_prefix=tag_prefix),
                    MCDropoutPerturbation(num_samples=mc_samples, tag_prefix=tag_prefix),
                ]
            )
            agg = AggregatorChain(
                [
                    ConsensusMeanAggregator(append=True, label=f"{tag_prefix}_consensus"),
                    FogStatsAggregator(trunc_px=predictor.trunc_px),
                ]
            )
            vec_sink = VectorizeQASink(
                vectorizer=SinglePassVectorizer(eff_vec_params),
                qa_gate=qa_gate,
                revec_otf_candidates=revec_otf,
                vec_params=eff_vec_params,
                check_jp_diff=False,
            )
            sinks: List[Any] = [vec_sink]
            if dump_npz is not None:
                sinks.append(NPZDumpSink(dump_npz))
            if contact_sheet_dir is not None:
                sinks.append(ContactSheetSink(contact_sheet_dir, trunc_px=predictor.trunc_px))
            pipe = InferencePipeline(
                source=NotoInputSource(noto_sans, language="zh-Hans", weight=eff_noto_weight),
                predictor=predictor,
                perturbation=pert,
                aggregator=agg,
                sinks=sinks,
            )

        for ch in chars:
            sc_cmds = sn_sc.get_gid_and_cmds(ch, "zh-Hans")[1]
            if not sc_cmds:
                continue
            sc_cmds_map[ch] = sc_cmds

            otf_cands: List[CandidateItem] = []
            for name, ext in otf_extractors:
                c_otf = ext.get_cmds(ch)
                if c_otf:
                    otf_cands.append(CandidateItem(source=name, cmds=c_otf))

            if pipe is not None and vec_sink is not None:
                res = pipe.run_char(ch, extra_context={"extra_candidates": otf_cands, "check_jp_diff": False})
                if res is None:
                    continue
                oc: SelectionOutcome = res["sinks"][vec_sink.name]["outcome"]
            else:
                if not otf_cands:
                    continue
                oc = select_best_candidate(
                    ch,
                    sc_cmds,
                    otf_cands,
                    qa_gate,
                    check_jp_diff=False,
                    revec_otf_candidates=revec_otf,
                    vec_params=eff_vec_params,
                )

            outcomes.append(oc)
            if oc.selected_cmds:
                otf_glyphs[ord(ch)] = oc.selected_cmds
            manifest[ch] = {
                "codepoint": f"U+{ord(ch):04X}",
                "selected_source": oc.selected_source,
                "gate_passed": oc.gate_passed,
                "score": oc.score,
                "instability_var": oc.instability_var,
                "mean_pairwise_iou": oc.mean_pairwise_iou,
                "n_candidates": len(oc.candidates),
                "candidates": oc.candidates,
            }
        if pipe is not None:
            for sink in pipe.sinks:
                sink.finalize()
    finally:
        if pipe is not None:
            pipe.close()
        for _, ext in otf_extractors:
            ext.close()

    write_json_atomic(out_dir / "v46_selection_manifest.json", manifest)
    instab_summary = summarize_instability_by_radical(outcomes, ids_map)
    write_json_atomic(out_dir / "v46_instability_by_radical.json", instab_summary)

    n_pseudo = 0
    if export_pseudo is not None:
        n_pseudo = export_pseudo_npz(outcomes, sc_cmds_map, export_pseudo, min_score=pseudo_min_score)

    if emit_otf is not None and otf_glyphs and skip_otf is not None:
        build_standalone_cns_otf(
            skip_otf,
            emit_otf,
            otf_glyphs,
            family_name="CnS SkipPro B Selected",
            style_name="Bold",
            ps_name="CnSSkipProB-Selected",
            subroutinize=False,
        )

    n_tot = len(outcomes)
    n_pass = sum(1 for x in outcomes if x.gate_passed)
    return {
        "elapsed_sec": round(time.time() - t0, 1),
        "total": n_tot,
        "passed": n_pass,
        "pass_rate": round(n_pass / max(n_tot, 1), 4),
        "mean_score": round(float(np.mean([x.score for x in outcomes])), 2) if outcomes else 0.0,
        "pseudo_exported": n_pseudo,
        "out_dir": str(out_dir),
    }
