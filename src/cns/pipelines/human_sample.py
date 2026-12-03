"""Human-sample OTF inspection, extra-dataset NPZ builder, and fine-tuning launcher (v4.7+)."""

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from fontTools.pens.recordingPen import RecordingPen
from fontTools.ttLib import TTFont

from cns.features.channels import build_deskinned_channels, pack_input_tensor
from cns.fonts.discovery import find_sc_ttc_index, resolve_noto_sans
from cns.fonts.extractors import HBOutlineExtractor, SkipProOutlineExtractor
from cns.geometry.contours import ensure_cff_winding, split_cmds_into_contours
from cns.geometry.raster import cmds_iou, rasterize_cmds
from cns.geometry.sdf import mask_to_normalized_sdf
from cns.linguistics.ids import classify_ids_radical_group, parse_cjkvi_ids
from cns.linguistics.tg8105 import load_tg8105_table
from cns.runtime.artifacts import ArtifactStore, make_semver
from cns.runtime.lineage import atomic_write_path, git_metadata, sha256_file, write_json_atomic

SIGNATURE_VERSION = 2


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def inspect_sample_otf(path: str | Path) -> Dict[str, Any]:
    """Inspect a human-curated sample OTF: cmap breakdown, radical aliases, empty glyphs, UPEM."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Human sample OTF not found: {p}")

    font = TTFont(str(p), lazy=True)
    try:
        cmap: Dict[int, str] = dict(font.getBestCmap() or {})
        glyph_set = font.getGlyphSet()
        glyph_order = list(font.getGlyphOrder())
        upem = int(font["head"].unitsPerEm)

        groups: Dict[str, List[str]] = {
            "cjk": [],
            "ext_a": [],
            "ext_b": [],
            "compat": [],
            "radical": [],
            "other": [],
        }
        for cp in sorted(cmap):
            ch = chr(cp)
            if 0x4E00 <= cp <= 0x9FFF:
                groups["cjk"].append(ch)
            elif 0x3400 <= cp <= 0x4DBF:
                groups["ext_a"].append(ch)
            elif 0x20000 <= cp <= 0x3134F:
                groups["ext_b"].append(ch)
            elif 0xF900 <= cp <= 0xFAFF:
                groups["compat"].append(ch)
            elif 0x2E80 <= cp <= 0x2FDF:
                groups["radical"].append(ch)
            else:
                groups["other"].append(ch)

        glyph_to_cjk: Dict[str, str] = {}
        for ch in groups["cjk"]:
            glyph_to_cjk.setdefault(cmap[ord(ch)], ch)

        radical_alias: Dict[str, str] = {}
        radical_unique: List[str] = []
        for ch in groups["radical"]:
            target = glyph_to_cjk.get(cmap[ord(ch)])
            if target is not None:
                radical_alias[ch] = target
            else:
                radical_unique.append(ch)

        empty_glyphs: List[str] = []
        for ch in groups["cjk"]:
            rec = RecordingPen()
            glyph_set[cmap[ord(ch)]].draw(rec)
            if not rec.value:
                empty_glyphs.append(ch)

        return {
            "path": str(p),
            "sha256": sha256_file(p),
            "size": p.stat().st_size,
            "upem": upem,
            "n_cmap": len(cmap),
            "n_glyphs": len(glyph_order),
            "cjk": groups["cjk"],
            "radicals": groups["radical"],
            "radical_alias": radical_alias,
            "radical_unique": radical_unique,
            "empty_glyphs": empty_glyphs,
        }
    finally:
        font.close()


def compute_cache_signature(
    *,
    sample_sha: str,
    noto_sha: str,
    noto_weight: Optional[int],
    sc_index: int,
    canvas_size: int,
    base_npz: Optional[Path],
    base_loss_scale: float,
    human_loss_scale: float,
    val_target_size: int,
    extra_val_ratio: float,
    exclude_chars: Sequence[str],
) -> str:
    payload = {
        "version": SIGNATURE_VERSION,
        "sample_sha256": sample_sha,
        "noto_sha256": noto_sha,
        "noto_weight": noto_weight,
        "sc_index": sc_index,
        "canvas_size": canvas_size,
        "base_npz_sha256": sha256_file(base_npz) if (base_npz and base_npz.exists()) else None,
        "base_loss_scale": float(base_loss_scale),
        "human_loss_scale": float(human_loss_scale),
        "val_target_size": int(val_target_size),
        "extra_val_ratio": float(extra_val_ratio),
        "exclude_chars": sorted(set(exclude_chars)),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _merge_extra_arrays(
    *,
    human_chars: List[str],
    human_inputs: np.ndarray,
    human_targets: np.ndarray,
    base_npz: Optional[Path],
    base_loss_scale: float,
    human_loss_scale: float,
) -> Dict[str, Any]:
    human_weights = np.full(len(human_chars), float(human_loss_scale), dtype=np.float32)
    if base_npz is None or not base_npz.exists():
        return {
            "chars": list(human_chars),
            "inputs_i8": human_inputs,
            "targets_i8": human_targets,
            "weights": human_weights,
            "n_total": len(human_chars),
            "n_human": len(human_chars),
            "n_base_input": 0,
            "n_base_kept": 0,
            "n_replaced": 0,
            "replaced": [],
        }

    with np.load(base_npz, allow_pickle=False) as data:
        if "chars" not in data:
            raise ValueError(f"base_npz missing required key 'chars': {base_npz}")
        b_chars = [str(c) for c in data["chars"].tolist()]
        if "inputs_i8" in data:
            b_in = data["inputs_i8"].astype(np.int8)
        elif "inputs" in data:
            b_in = np.clip(np.round(data["inputs"].astype(np.float32) * 127.0), -127, 127).astype(np.int8)
        else:
            raise ValueError(f"base_npz missing 'inputs_i8' / 'inputs': {base_npz}")
        if "targets_i8" in data:
            b_tg = data["targets_i8"].astype(np.int8)
        elif "targets" in data:
            b_tg = np.clip(np.round(data["targets"].astype(np.float32) * 127.0), -127, 127).astype(np.int8)
        else:
            raise ValueError(f"base_npz missing 'targets_i8' / 'targets': {base_npz}")
        if b_tg.ndim == 3:
            b_tg = b_tg[:, None, :, :]
        b_wt = (
            data["weights"].astype(np.float32) * float(base_loss_scale)
            if "weights" in data
            else np.full(len(b_chars), float(base_loss_scale), dtype=np.float32)
        )

    h_set = set(human_chars)
    keep_idx = [i for i, ch in enumerate(b_chars) if ch not in h_set]
    replaced = [ch for ch in b_chars if ch in h_set]

    if keep_idx:
        if b_in.ndim != 4 or b_in.shape[1] < 4 or b_in.shape[2:] != human_inputs.shape[2:]:
            raise ValueError(
                f"base_npz inputs shape {b_in.shape} incompatible with human_inputs {human_inputs.shape}"
            )
        if b_tg.ndim != 4 or b_tg.shape[1] != 1 or b_tg.shape[2:] != human_targets.shape[2:]:
            raise ValueError(
                f"base_npz targets shape {b_tg.shape} incompatible with human_targets {human_targets.shape}"
            )
        chars = human_chars + [b_chars[i] for i in keep_idx]
        inputs_i8 = np.concatenate([human_inputs, b_in[keep_idx, :4]], axis=0)
        targets_i8 = np.concatenate([human_targets, b_tg[keep_idx]], axis=0)
        weights = np.concatenate([human_weights, b_wt[keep_idx]], axis=0)
    else:
        chars = list(human_chars)
        inputs_i8 = human_inputs
        targets_i8 = human_targets
        weights = human_weights

    return {
        "chars": chars,
        "inputs_i8": inputs_i8,
        "targets_i8": targets_i8,
        "weights": weights,
        "n_total": len(chars),
        "n_human": len(human_chars),
        "n_base_input": len(b_chars),
        "n_base_kept": len(keep_idx),
        "n_replaced": len(replaced),
        "replaced": replaced,
    }


def build_human_extra_npz(
    *,
    tag: str,
    sample_info: Dict[str, Any],
    noto: Path,
    sc_index: int,
    noto_weight: Optional[int],
    ids_map: Dict[str, str],
    in_skip: Set[str],
    tg_levels: Dict[str, int],
    canvas_size: int,
    base_npz: Optional[Path],
    base_loss_scale: float,
    human_loss_scale: float,
    val_target_size: int,
    extra_val_ratio: float,
    exclude_chars: Set[str],
    out_npz: Path,
    meta_path: Path,
    audit_path: Path,
    signature: str,
    force: bool = False,
) -> Dict[str, Any]:
    """Rasterize human sample OTF (normalizing CFF winding) into v4.6 extra NPZ format."""
    from cns.features.datasets import UNIFIED_HOLDOUT_28, build_stratified_holdout

    if not force and meta_path.exists() and out_npz.exists():
        try:
            old_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if old_meta.get("signature") == signature and old_meta.get("npz_sha256") == sha256_file(out_npz):
                return {"reused": True, "meta": old_meta, "meta_path": meta_path, "audit_path": audit_path}
        except Exception:
            pass

    chars = [ch for ch in sample_info["cjk"] if ch not in exclude_chars]
    excluded = [ch for ch in sample_info["cjk"] if ch in exclude_chars]
    holdout = build_stratified_holdout(
        sorted(in_skip), ids_map, target_size=val_target_size, base_holdout=UNIFIED_HOLDOUT_28
    )

    ref = HBOutlineExtractor(str(noto), ttc_index=sc_index, weight=noto_weight)
    inputs_list: List[np.ndarray] = []
    targets_list: List[np.ndarray] = []
    used_chars: List[str] = []
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []

    with SkipProOutlineExtractor(sample_info["path"]) as target:
        for ch in chars:
            ref_cmds = ref.get_gid_and_cmds(ch, "zh-Hans")[1]
            if not ref_cmds:
                skipped.append({"char": ch, "reason": "noto_sc_missing"})
                continue
            target_cmds = target.get_cmds(ch)
            if not target_cmds:
                skipped.append({"char": ch, "reason": "sample_glyph_empty"})
                continue

            # Normalize mixed TrueType/CFF winding so outer contours never disappear during fillPoly
            try:
                fixed = ensure_cff_winding(split_cmds_into_contours(target_cmds))
                if fixed:
                    target_cmds = [cmd for contour in fixed for cmd in contour]
            except Exception:
                pass

            trunc_px = 16.0 * (canvas_size / 256.0)
            sl, dtu, c2, s2 = build_deskinned_channels(
                ref_cmds, canvas_size=canvas_size, padding=96.0, trunc_px=trunc_px
            )
            x_f = pack_input_tensor(
                sl, dtu, c2, s2, uniform_half_width_u=40.0, canvas_size=canvas_size, padding=96.0, trunc_px=trunc_px
            )
            mask_target = rasterize_cmds(target_cmds, canvas_size=canvas_size * 2, padding=96.0)
            if not mask_target.any():
                skipped.append({"char": ch, "reason": "empty_target_raster"})
                continue
            y_f = mask_to_normalized_sdf(mask_target, canvas_size, trunc_px=trunc_px)[None, :, :]

            inputs_list.append(np.clip(np.round(x_f * 127.0), -127, 127).astype(np.int8))
            targets_list.append(np.clip(np.round(y_f * 127.0), -127, 127).astype(np.int8))
            used_chars.append(ch)
            iou = float(cmds_iou(ref_cmds, target_cmds, size=96))
            rows.append(
                {
                    "char": ch,
                    "codepoint": f"U+{ord(ch):04X}",
                    "group": classify_ids_radical_group(ch, ids_map) if ids_map else "other",
                    "iou_vs_noto_sc": round(iou, 4),
                    "in_skip": ch in in_skip,
                    "in_primary_holdout": ch in holdout,
                    "tg_level": tg_levels.get(ch),
                    "weight": round(float(human_loss_scale), 4),
                    "source": "human_sample",
                }
            )

    if not used_chars:
        raise RuntimeError("No valid training glyphs extracted from human sample OTF.")

    merged = _merge_extra_arrays(
        human_chars=used_chars,
        human_inputs=np.stack(inputs_list, axis=0),
        human_targets=np.stack(targets_list, axis=0),
        base_npz=base_npz,
        base_loss_scale=base_loss_scale,
        human_loss_scale=human_loss_scale,
    )

    with atomic_write_path(out_npz, suffix=".npz") as tmp_p:
        with tmp_p.open("wb") as fh:
            np.savez_compressed(
                fh,
                chars=np.array(merged["chars"]),
                inputs_i8=merged["inputs_i8"],
                targets_i8=merged["targets_i8"],
                weights=merged["weights"].astype(np.float32),
            )
    npz_sha = sha256_file(out_npz)
    ious = [r["iou_vs_noto_sc"] for r in rows]
    iou_stats = {
        "mean": round(float(np.mean(ious)), 4),
        "p10": round(float(np.percentile(ious, 10)), 4),
        "min": round(float(np.min(ious)), 4),
    }

    meta = {
        "signature": signature,
        "signature_version": SIGNATURE_VERSION,
        "created_at": _now_iso(),
        "tag": tag,
        "npz": str(out_npz),
        "npz_sha256": npz_sha,
        "n_total": int(merged["n_total"]),
        "n_human": int(merged["n_human"]),
        "n_base_kept": int(merged["n_base_kept"]),
        "n_replaced": int(merged["n_replaced"]),
        "n_skipped": len(skipped),
        "n_excluded": len(excluded),
        "groups": dict(Counter(r["group"] for r in rows)),
        "iou_vs_noto_sc": iou_stats,
    }
    write_json_atomic(meta_path, meta)
    write_json_atomic(
        audit_path,
        {"meta": meta, "skipped": skipped, "excluded": excluded, "rows": rows},
    )
    return {"reused": False, "meta": meta, "meta_path": meta_path, "audit_path": audit_path}


def _discover_base_checkpoint(store: ArtifactStore) -> Optional[Path]:
    """Discover newest compatible Global-SDF (`zh-sdf-global-*.pt`) checkpoint, never legacy v1-v3 UNets."""
    return store.find_latest_checkpoint()


@dataclass
class HumanTrainOptions:
    tag: str = ""
    sample_otf: Optional[Path] = None
    skip_otf: Optional[Path] = None
    noto_sans: Optional[Path] = None
    noto_weight: Optional[int] = None
    ids_path: Optional[Path] = None
    tg_dir: Optional[Path] = None
    policy_tsv: Optional[Path] = None
    base_npz: Optional[Path] = None
    base_ckpt: Optional[Path] = None
    cache_dir: Optional[Path] = None
    ckpt_out: Optional[Path] = None
    out_json: Optional[Path] = None
    from_scratch: bool = False
    exclude_chars: str = ""
    canvas_size: int = 256
    batch_size: int = 16
    num_workers: int = 4
    stage1_epochs: int = 5
    stage2_epochs: int = 12
    stage1_lr: float = 1.5e-4
    stage2_lr: float = 2.5e-5
    val_target_size: int = 200
    radical_boost: float = 3.0
    extra_mix_ratio: float = 0.22
    extra_loss_weight: float = 1.0
    extra_val_ratio: float = 0.10
    base_loss_scale: float = 0.85
    human_loss_scale: float = 1.0
    use_radical_mask: bool = True
    force_rebuild: bool = False
    dry_run: bool = False
    prepare_only: bool = False
    build_after: bool = False
    allow_cpu: bool = False
    log_every: int = 25


def run_human_sample_pipeline(opts: HumanTrainOptions, *, root: Optional[Path] = None) -> Dict[str, Any]:
    """Plan, prepare, and optionally launch human-sample fine-tuning + TG-8105 build."""
    store = ArtifactStore(root)
    tag = opts.tag.strip() or make_semver("4.8.0")
    sample_otf = opts.sample_otf or (store.inputs_dir / "manual_review" / "CnS-Font-Human-sample.otf")
    skip_otf = opts.skip_otf or (store.inputs_dir / "FOT-SkipPro-B.OTF")
    ids_path = opts.ids_path or (store.inputs_dir / "data_v2" / "ids.txt")
    tg_dir = opts.tg_dir or (store.inputs_dir / "data_v2" / "tg8105")
    policy_tsv = opts.policy_tsv or (store.inputs_dir / "data_v3" / "variant_policy.tsv")

    noto = resolve_noto_sans(opts.noto_sans)
    if noto is None or not noto.exists():
        raise FileNotFoundError("Could not locate Noto Sans CJK font; pass --noto_sans or set CNS_NOTO_SANS.")

    sc_index = find_sc_ttc_index(noto)
    sample_info = inspect_sample_otf(sample_otf)
    tg_levels = load_tg8105_table(tg_dir) if tg_dir.exists() else {}
    in_skip: Set[str] = set()
    if skip_otf.exists():
        with SkipProOutlineExtractor(skip_otf) as sk:
            in_skip = {chr(cp) for cp in sk.cmap if 0x4E00 <= cp <= 0x9FFF}

    base_ckpt = None if opts.from_scratch else (opts.base_ckpt or _discover_base_checkpoint(store))
    exclude_set = {c for c in opts.exclude_chars if not c.isspace()}

    extra_npz = store.datasets_dir / f"human-radicals-{tag}.npz"
    extra_meta = store.datasets_dir / f"human-radicals-{tag}.meta.json"
    audit_json = store.metrics_dir / f"human-radicals-audit-{tag}.json"
    launch_json = store.metrics_dir / f"train-launch-{tag}.json"
    ckpt_out = opts.ckpt_out or store.checkpoint_path(tag)
    out_json = opts.out_json or store.train_log_path(tag)
    cache_dir = opts.cache_dir or store.cache_dir

    signature = compute_cache_signature(
        sample_sha=sample_info["sha256"],
        noto_sha=sha256_file(noto),
        noto_weight=opts.noto_weight,
        sc_index=sc_index,
        canvas_size=opts.canvas_size,
        base_npz=opts.base_npz,
        base_loss_scale=opts.base_loss_scale,
        human_loss_scale=opts.human_loss_scale,
        val_target_size=opts.val_target_size,
        extra_val_ratio=opts.extra_val_ratio,
        exclude_chars=sorted(exclude_set),
    )

    manifest: Dict[str, Any] = {
        "tag": tag,
        "created_at": _now_iso(),
        "status": "planned" if opts.dry_run else "starting",
        "git": git_metadata(store.root),
        "python": sys.version.split()[0],
        "sample": {
            "path": str(sample_otf),
            "sha256": sample_info["sha256"],
            "n_cjk": len(sample_info["cjk"]),
            "n_cmap": sample_info["n_cmap"],
            "radicals": len(sample_info["radicals"]),
            "upem": sample_info["upem"],
        },
        "noto": {"path": str(noto), "ttc_index": sc_index, "weight": opts.noto_weight},
        "base_ckpt": str(base_ckpt) if base_ckpt else None,
        "extra_npz": str(extra_npz),
        "ckpt_out": str(ckpt_out),
        "out_json": str(out_json),
        "signature": signature,
    }

    if opts.dry_run:
        write_json_atomic(launch_json, manifest)
        return manifest

    ids_map = parse_cjkvi_ids(ids_path) if ids_path.exists() else {}
    extra_res = build_human_extra_npz(
        tag=tag,
        sample_info=sample_info,
        noto=noto,
        sc_index=sc_index,
        noto_weight=opts.noto_weight,
        ids_map=ids_map,
        in_skip=in_skip,
        tg_levels=tg_levels,
        canvas_size=opts.canvas_size,
        base_npz=opts.base_npz,
        base_loss_scale=opts.base_loss_scale,
        human_loss_scale=opts.human_loss_scale,
        val_target_size=opts.val_target_size,
        extra_val_ratio=opts.extra_val_ratio,
        exclude_chars=exclude_set,
        out_npz=extra_npz,
        meta_path=extra_meta,
        audit_path=audit_json,
        signature=signature,
        force=opts.force_rebuild,
    )
    manifest["extra_meta"] = extra_res["meta"]
    manifest["status"] = "prepared" if opts.prepare_only else "running"
    write_json_atomic(launch_json, manifest)

    if opts.prepare_only:
        return manifest

    import torch

    if not torch.cuda.is_available() and not opts.allow_cpu:
        raise RuntimeError("CUDA GPU not detected. Pass --allow_cpu to force CPU training, or use --dry_run / --prepare_only.")

    from cns.models.checkpoint import extract_checkpoint_payload
    from cns.pipelines.train import run_training

    resume_arg: Optional[Path] = None
    resume_v45_arg: Optional[Path] = None
    use_local_attn = True
    if base_ckpt is not None:
        _, ckpt_meta, _ = extract_checkpoint_payload(base_ckpt, map_location="cpu")
        if ckpt_meta.arch == "transformer_v46" and ckpt_meta.in_channels == (5 if opts.use_radical_mask else 4):
            resume_arg = base_ckpt
            use_local_attn = ckpt_meta.use_local_attn_32
        else:
            resume_v45_arg = base_ckpt

    train_report = run_training(
        skip_otf=skip_otf,
        noto_sans=noto,
        ids_path=ids_path,
        cache_dir=cache_dir,
        ckpt_out=ckpt_out,
        out_json=out_json,
        noto_weight=opts.noto_weight,
        extra_npz=extra_npz,
        extra_loss_weight=opts.extra_loss_weight,
        extra_mix_ratio=opts.extra_mix_ratio,
        extra_val_ratio=opts.extra_val_ratio,
        canvas_size=opts.canvas_size,
        batch_size=opts.batch_size,
        use_radical_mask=opts.use_radical_mask,
        use_local_attn_32=use_local_attn,
        val_target_size=opts.val_target_size,
        radical_boost=opts.radical_boost,
        stage1_epochs=opts.stage1_epochs,
        stage2_epochs=opts.stage2_epochs,
        stage1_lr=opts.stage1_lr,
        stage2_lr=opts.stage2_lr,
        log_every=opts.log_every,
        num_workers=opts.num_workers,
        resume=resume_arg,
        resume_v45=resume_v45_arg,
        version_tag=tag,
    )
    manifest["train_report"] = {"checkpoint": str(ckpt_out), "total_time_sec": train_report["total_time_sec"]}
    manifest["status"] = "ok"

    if opts.build_after:
        from cns.pipelines.build import run_build_tg8105

        build_metrics = run_build_tg8105(
            skip_otf=skip_otf,
            noto_sans=noto,
            tg_dir=tg_dir,
            ids_path=ids_path,
            policy_tsv=policy_tsv,
            ckpt_path=ckpt_out,
            dist_dir=store.dist_dir,
            metrics_dir=store.metrics_dir,
            review_dir=store.review_dir,
            version_tag=tag,
            noto_weight=opts.noto_weight,
            emit_full=True,
        )
        manifest["build_metrics"] = build_metrics
        manifest["status"] = "ok_with_build"

    write_json_atomic(launch_json, manifest)
    return manifest
