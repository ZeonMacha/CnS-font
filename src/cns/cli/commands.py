"""Subcommand parser registration and execution handlers for the unified `cns` CLI."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from cns.config.loader import load_config
from cns.fonts.discovery import resolve_noto_sans
from cns.fonts.packager import merge_split_fonts
from cns.pipelines.analysis import compare_releases, compute_manifest_family_stats, render_zoom_compare
from cns.pipelines.build import run_build_tg8105
from cns.pipelines.human_sample import HumanTrainOptions, run_human_sample_pipeline
from cns.pipelines.sample import resolve_target_chars, run_direct_bmp, run_sample_selection
from cns.runtime.artifacts import ArtifactStore, make_semver
from cns.vectorize.single_pass import VecParams


def _resolve_repo_path(store: ArtifactStore, raw: Optional[str | Path]) -> Optional[Path]:
    if raw is None or not str(raw).strip():
        return None
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (store.root / p)


def _pick(cli_val: Any, cfg_val: Any) -> Any:
    return cli_val if cli_val is not None else cfg_val


def _add_common_config_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", type=Path, default=None, help="Optional YAML config file (supports `inherits:`)")
    p.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Dotted YAML override key=value (repeatable, e.g. --set inference.bmp_size=512)",
    )


def register_bmp_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("bmp", help="Gate-free direct bitmap export (plus optional NPZ & contact-sheet fan-out)")
    _add_common_config_args(p)
    p.add_argument("--ckpt", type=Path, default=None, help="Neural SDF checkpoint (.pt, v2 envelope or legacy)")
    p.add_argument("--otf_src", action="append", default=[], help="Optional name=path.otf source(s) to rasterize")
    p.add_argument("--noto_sans", type=Path, default=None, help="Noto Sans CJK font path (auto-discovered if omitted)")
    p.add_argument("--noto_weight", type=int, default=None, help="Explicit VF weight override (default: from checkpoint meta)")
    p.add_argument("--ids_path", type=Path, default=None)
    p.add_argument("--tg_dir", type=Path, default=None)
    p.add_argument("--chars", type=str, default="", help="Characters to render (e.g. '红语银饭')")
    p.add_argument("--radicals", type=str, default="", help="Comma-separated IDS radicals if --chars is omitted")
    p.add_argument("--out_dir", "--bmp_dir", dest="bmp_dir", type=Path, default=None, help="Output bitmap directory")
    p.add_argument("--version", type=str, default="", help="Version tag in filename {char}_{ver}_{ts}.{ext}")
    p.add_argument("--size", "--bmp_size", dest="size", type=int, default=None)
    p.add_argument("--ext", "--bmp_ext", dest="ext", type=str, default=None)
    p.add_argument("--binary", "--bmp_binary", dest="binary", action="store_true", default=False)
    p.add_argument("--dw", "--bmp_dw", dest="dw", type=float, default=None)
    p.add_argument("--ru", "--bmp_ru", dest="r_u", type=float, default=None)
    p.add_argument("--samples", "--bmp_samples", dest="samples", type=int, default=None)
    p.add_argument("--mc", "--bmp_mc", dest="mc", action="store_true", default=False)
    p.add_argument("--jitter", "--bmp_jitter", dest="jitter", action="store_true", default=False)
    p.add_argument("--consensus", action="store_true", default=False, help="Append pixel-wise consensus mean SDF")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--dump_npz", type=Path, default=None, help="Optional NPZ sink output path (same inference pass)")
    p.add_argument("--contact_sheet_dir", type=Path, default=None, help="Optional diagnostic contact-sheet output dir")
    p.set_defaults(handler=cmd_bmp)


def cmd_bmp(args: argparse.Namespace) -> int:
    store = ArtifactStore()
    cfg = load_config(args.config, overrides=args.overrides)
    inf = cfg.inference

    noto = resolve_noto_sans(args.noto_sans or _resolve_repo_path(store, cfg.paths.noto_sans))
    ids_path = _resolve_repo_path(store, args.ids_path or cfg.paths.ids_path)
    tg_dir = _resolve_repo_path(store, args.tg_dir or cfg.paths.tg_dir)
    bmp_dir = _resolve_repo_path(store, args.bmp_dir or inf.bmp_dir) or (store.artifacts_dir / "bmp")

    from cns.linguistics.ids import parse_cjkvi_ids

    ids_map = parse_cjkvi_ids(ids_path) if (ids_path and ids_path.exists()) else {}
    chars = resolve_target_chars(chars=args.chars, radicals=args.radicals, tg_dir=tg_dir, ids_map=ids_map)
    if not chars:
        raise SystemExit("No target characters specified; pass --chars or --radicals.")
    if args.ckpt is None and not args.otf_src:
        raise SystemExit("Provide at least one of --ckpt or --otf_src.")

    res = run_direct_bmp(
        chars=chars,
        bmp_dir=bmp_dir,
        ckpt=_resolve_repo_path(store, args.ckpt),
        otf_srcs=args.otf_src,
        noto_sans=noto,
        noto_weight=args.noto_weight,
        ids_path=ids_path,
        version=args.version,
        size=args.size if args.size is not None else inf.bmp_size,
        ext=args.ext if args.ext is not None else inf.bmp_ext,
        binary=bool(args.binary or inf.bmp_binary),
        dw=args.dw if args.dw is not None else inf.bmp_dw,
        r_u=args.r_u if args.r_u is not None else inf.bmp_ru,
        num_samples=args.samples if args.samples is not None else inf.bmp_samples,
        mc_dropout=bool(args.mc or inf.bmp_mc),
        jitter=bool(args.jitter or inf.bmp_jitter),
        seed=args.seed if args.seed is not None else inf.seed,
        dump_npz=_resolve_repo_path(store, args.dump_npz),
        contact_sheet_dir=_resolve_repo_path(store, args.contact_sheet_dir),
        consensus=bool(args.consensus),
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


def register_sample_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("sample", help="Multi-sample ('抽卡') selection, consensus QA, and pseudo-label export")
    _add_common_config_args(p)
    p.add_argument("--noto_sans", type=Path, default=None)
    p.add_argument("--noto_weight", type=int, default=None)
    p.add_argument("--skip_otf", type=Path, default=None)
    p.add_argument("--tg_dir", type=Path, default=None)
    p.add_argument("--ids_path", type=Path, default=None)
    p.add_argument("--otf_src", action="append", default=[])
    p.add_argument("--ckpt", type=Path, default=None)
    p.add_argument("--chars", type=str, default="")
    p.add_argument("--radicals", type=str, default="")
    p.add_argument("--mc_samples", type=int, default=3)
    p.add_argument("--revec_otf", action="store_true")
    p.add_argument("--use_structural_gate", action="store_true")
    p.add_argument("--out_dir", type=Path, default=None)
    p.add_argument("--export_pseudo_npz", type=Path, default=None)
    p.add_argument("--pseudo_min_score", type=float, default=82.0)
    p.add_argument("--emit_otf", type=Path, default=None)
    p.add_argument("--dump_npz", type=Path, default=None)
    p.add_argument("--contact_sheet_dir", type=Path, default=None)
    p.add_argument("--direct_bmp", action="store_true", help="Alias delegating to gate-free direct bitmap mode")
    p.add_argument("--bmp_dir", type=Path, default=None)
    p.add_argument("--version", type=str, default="")
    p.add_argument("--bmp_size", type=int, default=None)
    p.add_argument("--bmp_ext", type=str, default=None)
    p.add_argument("--bmp_binary", action="store_true", default=False)
    p.add_argument("--bmp_dw", type=float, default=None)
    p.add_argument("--bmp_ru", type=float, default=None)
    p.add_argument("--bmp_samples", type=int, default=None)
    p.add_argument("--bmp_mc", action="store_true", default=False)
    p.add_argument("--bmp_jitter", action="store_true", default=False)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(handler=cmd_sample)


def cmd_sample(args: argparse.Namespace) -> int:
    store = ArtifactStore()
    cfg = load_config(args.config, overrides=args.overrides)
    inf = cfg.inference
    noto = resolve_noto_sans(args.noto_sans or _resolve_repo_path(store, cfg.paths.noto_sans))
    ids_path = _resolve_repo_path(store, args.ids_path or cfg.paths.ids_path)
    tg_dir = _resolve_repo_path(store, args.tg_dir or cfg.paths.tg_dir)
    skip_otf = _resolve_repo_path(store, args.skip_otf or cfg.paths.skip_otf)

    from cns.linguistics.ids import parse_cjkvi_ids

    ids_map = parse_cjkvi_ids(ids_path) if (ids_path and ids_path.exists()) else {}
    chars = resolve_target_chars(chars=args.chars, radicals=args.radicals, tg_dir=tg_dir, ids_map=ids_map)
    if not chars:
        raise SystemExit("No target characters specified; pass --chars or --radicals.")

    if args.direct_bmp:
        bmp_dir = _resolve_repo_path(store, args.bmp_dir or inf.bmp_dir) or (store.artifacts_dir / "bmp")
        res = run_direct_bmp(
            chars=chars,
            bmp_dir=bmp_dir,
            ckpt=_resolve_repo_path(store, args.ckpt),
            otf_srcs=args.otf_src,
            noto_sans=noto,
            noto_weight=args.noto_weight,
            ids_path=ids_path,
            version=args.version,
            size=_pick(args.bmp_size, inf.bmp_size),
            ext=_pick(args.bmp_ext, inf.bmp_ext),
            binary=bool(args.bmp_binary or inf.bmp_binary),
            dw=_pick(args.bmp_dw, inf.bmp_dw),
            r_u=_pick(args.bmp_ru, inf.bmp_ru),
            num_samples=_pick(args.bmp_samples, inf.bmp_samples),
            mc_dropout=bool(args.bmp_mc or inf.bmp_mc),
            jitter=bool(args.bmp_jitter or inf.bmp_jitter),
            seed=_pick(args.seed, inf.seed),
            dump_npz=_resolve_repo_path(store, args.dump_npz),
            contact_sheet_dir=_resolve_repo_path(store, args.contact_sheet_dir),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        return 0

    if noto is None or not noto.exists():
        raise SystemExit("Provide valid --noto_sans path (or set CNS_NOTO_SANS).")
    out_dir = _resolve_repo_path(store, args.out_dir) or (store.analysis_dir / "selection")
    vec_params = VecParams(
        fit_tol_u=cfg.vectorizer.fit_tol_u,
        smooth_iters=cfg.vectorizer.smooth_iters,
    )
    res = run_sample_selection(
        chars=chars,
        noto_sans=noto,
        out_dir=out_dir,
        ckpt=_resolve_repo_path(store, args.ckpt),
        otf_srcs=args.otf_src,
        noto_weight=args.noto_weight,
        ids_path=ids_path,
        skip_otf=skip_otf,
        mc_samples=args.mc_samples,
        revec_otf=args.revec_otf,
        use_structural_gate=args.use_structural_gate,
        export_pseudo=_resolve_repo_path(store, args.export_pseudo_npz),
        pseudo_min_score=args.pseudo_min_score,
        emit_otf=_resolve_repo_path(store, args.emit_otf),
        dump_npz=_resolve_repo_path(store, args.dump_npz),
        contact_sheet_dir=_resolve_repo_path(store, args.contact_sheet_dir),
        vec_params=vec_params,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


def register_build_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("build", help="Full TG-8105 synthesis, split-font packaging & invariant verification")
    _add_common_config_args(p)
    p.add_argument("--skip_otf", type=Path, default=None)
    p.add_argument("--noto_sans", type=Path, default=None)
    p.add_argument("--noto_weight", type=int, default=None)
    p.add_argument("--tg_dir", type=Path, default=None)
    p.add_argument("--ids_path", type=Path, default=None)
    p.add_argument("--policy_tsv", type=Path, default=None)
    p.add_argument("--ckpt_path", type=Path, required=True)
    p.add_argument("--dist_dir", type=Path, default=None)
    p.add_argument("--metrics_dir", type=Path, default=None)
    p.add_argument("--review_dir", type=Path, default=None)
    p.add_argument("--version_tag", type=str, default="")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--max_shift_px", type=float, default=None)
    p.add_argument("--detail_qa", action="store_true", default=False)
    p.add_argument("--no_detail_qa", action="store_true", default=False)
    p.add_argument("--emit_full", action="store_true", default=False)
    p.add_argument("--no_emit_full", action="store_true", default=False)
    p.set_defaults(handler=cmd_build)


def cmd_build(args: argparse.Namespace) -> int:
    store = ArtifactStore()
    cfg = load_config(args.config, overrides=args.overrides)
    noto = resolve_noto_sans(args.noto_sans or _resolve_repo_path(store, cfg.paths.noto_sans))
    if noto is None or not noto.exists():
        raise SystemExit("Provide valid --noto_sans path (or set CNS_NOTO_SANS).")

    vtag = args.version_tag.strip() or make_semver(cfg.build.version_prefix)
    if args.detail_qa:
        detail_qa = True
    elif args.no_detail_qa:
        detail_qa = False
    else:
        detail_qa = bool(cfg.qa.detail_qa)

    if args.emit_full:
        emit_full = True
    elif args.no_emit_full:
        emit_full = False
    else:
        emit_full = bool(cfg.build.emit_full)

    vec_params = VecParams(
        fit_tol_u=cfg.vectorizer.fit_tol_u,
        smooth_iters=cfg.vectorizer.smooth_iters,
    )
    metrics = run_build_tg8105(
        skip_otf=_resolve_repo_path(store, args.skip_otf or cfg.paths.skip_otf),
        noto_sans=noto,
        tg_dir=_resolve_repo_path(store, args.tg_dir or cfg.paths.tg_dir),
        ids_path=_resolve_repo_path(store, args.ids_path or cfg.paths.ids_path),
        policy_tsv=_resolve_repo_path(store, args.policy_tsv or cfg.paths.policy_tsv),
        ckpt_path=_resolve_repo_path(store, args.ckpt_path),
        dist_dir=_resolve_repo_path(store, args.dist_dir or cfg.paths.dist_dir),
        metrics_dir=_resolve_repo_path(store, args.metrics_dir) or store.metrics_dir,
        review_dir=_resolve_repo_path(store, args.review_dir) or store.review_dir,
        version_tag=vtag,
        noto_weight=args.noto_weight,
        batch_size=_pick(args.batch_size, cfg.build.batch_size),
        max_shift_px=args.max_shift_px,
        detail_qa=detail_qa,
        emit_full=emit_full,
        vec_params=vec_params,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)
    return 0


def register_train_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("train", help="Dual-dataset SDF + Uncertainty model training")
    _add_common_config_args(p)
    p.add_argument("--skip_otf", type=Path, default=None)
    p.add_argument("--noto_sans", type=Path, default=None)
    p.add_argument("--noto_weight", type=int, default=None)
    p.add_argument("--ids_path", type=Path, default=None)
    p.add_argument("--cache_dir", type=Path, default=None)
    p.add_argument("--extra_target_otf", type=Path, default=None)
    p.add_argument("--extra_npz", type=Path, default=None)
    p.add_argument("--extra_noto_sans", type=Path, default=None)
    p.add_argument("--extra_noto_lang", type=str, default="zh-Hans")
    p.add_argument("--extra_noto_weight", type=int, default=None)
    p.add_argument("--extra_radicals", type=str, default="")
    p.add_argument("--extra_loss_weight", type=float, default=None)
    p.add_argument("--extra_sample_boost", type=float, default=3.5)
    p.add_argument("--extra_mix_ratio", type=float, default=None)
    p.add_argument("--extra_val_ratio", type=float, default=None)
    p.add_argument("--canvas_size", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--d_model", type=int, default=None)
    p.add_argument("--n_transformer_layers", type=int, default=None)
    p.add_argument("--n_heads", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    p.add_argument("--mc_dropout", type=float, default=None)
    p.add_argument("--max_shift_px", type=float, default=None)
    p.add_argument("--use_radical_mask", action="store_true", default=False)
    p.add_argument("--no_radical_mask", action="store_true", default=False)
    p.add_argument("--local_attn_32", action="store_true", default=False)
    p.add_argument("--no_local_attn_32", action="store_true", default=False)
    p.add_argument("--use_skip_warp", action="store_true", default=False)
    p.add_argument("--no_skip_warp", action="store_true", default=False)
    p.add_argument("--warp_align_weight", type=float, default=None)
    p.add_argument("--flow_tv_weight", type=float, default=None)
    p.add_argument("--flow_l2_weight", type=float, default=None)
    p.add_argument("--gap_boost", type=float, default=None)
    p.add_argument("--border_weight", type=float, default=None)
    p.add_argument("--fog_weight", type=float, default=None)
    p.add_argument("--uncert_weight", type=float, default=None)
    p.add_argument("--val_target_size", type=int, default=None)
    p.add_argument("--radical_boost", type=float, default=None)
    p.add_argument("--stage1_epochs", type=int, default=None)
    p.add_argument("--stage2_epochs", type=int, default=None)
    p.add_argument("--stage1_lr", type=float, default=None)
    p.add_argument("--stage2_lr", type=float, default=None)
    p.add_argument("--warmup_epochs", type=int, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--grad_clip", type=float, default=None)
    p.add_argument("--log_every", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--save_every", type=int, default=5)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--resume_v45", type=Path, default=None)
    p.add_argument("--ckpt_out", type=Path, default=None)
    p.add_argument("--out_json", type=Path, default=None)
    p.add_argument("--test_vram", action="store_true")
    p.set_defaults(handler=cmd_train)


def cmd_train(args: argparse.Namespace) -> int:
    from cns.pipelines.train import run_training, test_vram

    store = ArtifactStore()
    cfg = load_config(args.config, overrides=args.overrides)
    canvas_size = _pick(args.canvas_size, cfg.canvas.canvas_size)
    batch_size = _pick(args.batch_size, cfg.train.batch_size)
    if args.use_radical_mask:
        use_radical_mask = True
        in_channels = max(int(cfg.model.in_channels), 5)
    elif args.no_radical_mask:
        use_radical_mask = False
        in_channels = 4
    else:
        use_radical_mask = bool(cfg.model.use_radical_mask)
        in_channels = int(cfg.model.in_channels) if use_radical_mask else 4

    if args.no_local_attn_32:
        use_local_attn_32 = False
    elif args.local_attn_32:
        use_local_attn_32 = True
    else:
        use_local_attn_32 = bool(cfg.model.use_local_attn_32)

    if args.no_skip_warp:
        use_skip_warp = False
    elif args.use_skip_warp:
        use_skip_warp = True
    else:
        use_skip_warp = bool(cfg.model.use_skip_warp)

    if args.test_vram:
        res = test_vram(
            canvas_size=canvas_size,
            batch_size=batch_size,
            use_radical_mask=use_radical_mask,
            in_channels=in_channels,
            use_local_attn_32=use_local_attn_32,
            use_skip_warp=use_skip_warp,
            max_shift_px=_pick(args.max_shift_px, cfg.model.max_shift_px),
            warp_align_weight=_pick(args.warp_align_weight, cfg.train.warp_align_weight),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        return 0

    noto = resolve_noto_sans(args.noto_sans or _resolve_repo_path(store, cfg.paths.noto_sans))
    if noto is None or not noto.exists():
        raise SystemExit("Provide valid --noto_sans path (or set CNS_NOTO_SANS).")

    vtag = make_semver(cfg.build.version_prefix)
    extra_rads = {r.strip() for r in args.extra_radicals.split(",") if r.strip()} if args.extra_radicals else None
    report = run_training(
        skip_otf=_resolve_repo_path(store, args.skip_otf or cfg.paths.skip_otf),
        noto_sans=noto,
        ids_path=_resolve_repo_path(store, args.ids_path or cfg.paths.ids_path),
        cache_dir=_resolve_repo_path(store, args.cache_dir) or store.cache_dir,
        ckpt_out=_resolve_repo_path(store, args.ckpt_out) or store.checkpoint_path(vtag),
        out_json=_resolve_repo_path(store, args.out_json) or store.train_log_path(vtag),
        noto_weight=_pick(args.noto_weight, cfg.model.noto_weight),
        extra_target_otf=_resolve_repo_path(store, args.extra_target_otf),
        extra_npz=_resolve_repo_path(store, args.extra_npz),
        extra_noto_sans=_resolve_repo_path(store, args.extra_noto_sans),
        extra_noto_lang=args.extra_noto_lang,
        extra_noto_weight=args.extra_noto_weight,
        extra_radicals=extra_rads,
        extra_loss_weight=_pick(args.extra_loss_weight, cfg.train.extra_loss_weight),
        extra_sample_boost=args.extra_sample_boost,
        extra_mix_ratio=_pick(args.extra_mix_ratio, cfg.train.extra_mix_ratio),
        extra_val_ratio=_pick(args.extra_val_ratio, cfg.train.extra_val_ratio),
        canvas_size=canvas_size,
        batch_size=batch_size,
        d_model=_pick(args.d_model, cfg.model.d_model),
        n_transformer_layers=_pick(args.n_transformer_layers, cfg.model.n_transformer_layers),
        n_heads=_pick(args.n_heads, cfg.model.n_heads),
        dropout=_pick(args.dropout, cfg.model.dropout),
        mc_dropout=_pick(args.mc_dropout, cfg.model.mc_dropout),
        max_shift_px=_pick(args.max_shift_px, cfg.model.max_shift_px),
        use_radical_mask=use_radical_mask,
        in_channels=in_channels,
        use_local_attn_32=use_local_attn_32,
        use_skip_warp=use_skip_warp,
        gap_boost=_pick(args.gap_boost, cfg.train.gap_boost),
        border_weight=_pick(args.border_weight, cfg.train.border_weight),
        fog_weight=_pick(args.fog_weight, cfg.train.fog_weight),
        uncert_weight=_pick(args.uncert_weight, cfg.train.uncert_weight),
        flow_tv_weight=_pick(args.flow_tv_weight, cfg.train.flow_tv_weight),
        flow_l2_weight=_pick(args.flow_l2_weight, cfg.train.flow_l2_weight),
        warp_align_weight=_pick(args.warp_align_weight, cfg.train.warp_align_weight),
        val_target_size=_pick(args.val_target_size, cfg.train.val_target_size),
        radical_boost=_pick(args.radical_boost, cfg.train.radical_boost),
        stage1_epochs=_pick(args.stage1_epochs, cfg.train.stage1_epochs),
        stage2_epochs=_pick(args.stage2_epochs, cfg.train.stage2_epochs),
        stage1_lr=_pick(args.stage1_lr, cfg.train.stage1_lr),
        stage2_lr=_pick(args.stage2_lr, cfg.train.stage2_lr),
        warmup_epochs=_pick(args.warmup_epochs, cfg.train.warmup_epochs),
        weight_decay=_pick(args.weight_decay, cfg.train.weight_decay),
        grad_clip=_pick(args.grad_clip, cfg.train.grad_clip),
        log_every=args.log_every,
        num_workers=args.num_workers,
        save_every=args.save_every,
        resume=_resolve_repo_path(store, args.resume),
        resume_v45=_resolve_repo_path(store, args.resume_v45),
        version_tag=vtag,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "epoch_logs"}, ensure_ascii=False, indent=2), flush=True)
    return 0


def register_train_human_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("train-human", help="Human-sample OTF inspection, extra NPZ builder, and fine-tune launcher")
    _add_common_config_args(p)
    p.add_argument("--tag", type=str, default="")
    p.add_argument("--sample_otf", type=Path, default=None)
    p.add_argument("--skip_otf", type=Path, default=None)
    p.add_argument("--noto_sans", type=Path, default=None)
    p.add_argument("--noto_weight", type=str, default=None)
    p.add_argument("--ids_path", type=Path, default=None)
    p.add_argument("--tg_dir", type=Path, default=None)
    p.add_argument("--policy_tsv", type=Path, default=None)
    p.add_argument("--cache_dir", type=Path, default=None)
    p.add_argument("--base_npz", "--base_extra_npz", dest="base_npz", type=Path, default=None)
    p.add_argument("--base_ckpt", "--resume_ckpt", dest="base_ckpt", type=Path, default=None)
    p.add_argument("--ckpt_out", type=Path, default=None)
    p.add_argument("--out_json", type=Path, default=None)
    p.add_argument("--from_scratch", action="store_true")
    p.add_argument("--exclude_chars", type=str, default="")
    p.add_argument("--canvas_size", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--stage1_epochs", type=int, default=None)
    p.add_argument("--stage2_epochs", "--epochs", dest="stage2_epochs", type=int, default=12)
    p.add_argument("--stage1_lr", type=float, default=None)
    p.add_argument("--stage2_lr", "--lr", dest="stage2_lr", type=float, default=2.5e-5)
    p.add_argument("--val_target_size", type=int, default=None)
    p.add_argument("--radical_boost", type=float, default=None)
    p.add_argument("--extra_mix_ratio", type=float, default=None)
    p.add_argument("--extra_loss_weight", type=float, default=None)
    p.add_argument("--extra_val_ratio", type=float, default=None)
    p.add_argument("--base_loss_scale", type=float, default=0.85)
    p.add_argument("--human_loss_scale", type=float, default=1.0)
    p.add_argument("--no_radical_mask", action="store_true")
    p.add_argument("--force_rebuild", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--prepare_only", action="store_true")
    p.add_argument("--build", action="store_true")
    p.add_argument("--allow_cpu", action="store_true")
    p.add_argument("--log_every", type=int, default=25)
    p.set_defaults(handler=cmd_train_human)


def cmd_train_human(args: argparse.Namespace) -> int:
    store = ArtifactStore()
    cfg = load_config(args.config, overrides=args.overrides)
    nw: Optional[int] = cfg.model.noto_weight
    if args.noto_weight is not None:
        raw = str(args.noto_weight).strip().lower()
        if raw in ("", "none", "null", "static", "off"):
            nw = None
        else:
            try:
                nw = int(raw)
            except ValueError as exc:
                raise SystemExit(f"Invalid --noto_weight value {args.noto_weight!r}: expected integer or 'none'.") from exc

    opts = HumanTrainOptions(
        tag=args.tag,
        sample_otf=_resolve_repo_path(store, args.sample_otf or cfg.paths.human_sample_otf),
        skip_otf=_resolve_repo_path(store, args.skip_otf or cfg.paths.skip_otf),
        noto_sans=_resolve_repo_path(store, args.noto_sans or cfg.paths.noto_sans),
        noto_weight=nw,
        ids_path=_resolve_repo_path(store, args.ids_path or cfg.paths.ids_path),
        tg_dir=_resolve_repo_path(store, args.tg_dir or cfg.paths.tg_dir),
        policy_tsv=_resolve_repo_path(store, args.policy_tsv or cfg.paths.policy_tsv),
        cache_dir=_resolve_repo_path(store, args.cache_dir),
        base_npz=_resolve_repo_path(store, args.base_npz),
        base_ckpt=_resolve_repo_path(store, args.base_ckpt),
        ckpt_out=_resolve_repo_path(store, args.ckpt_out),
        out_json=_resolve_repo_path(store, args.out_json),
        from_scratch=args.from_scratch,
        exclude_chars=args.exclude_chars,
        canvas_size=_pick(args.canvas_size, cfg.canvas.canvas_size),
        batch_size=_pick(args.batch_size, cfg.train.batch_size),
        num_workers=args.num_workers,
        stage1_epochs=_pick(args.stage1_epochs, cfg.train.stage1_epochs),
        stage2_epochs=args.stage2_epochs,
        stage1_lr=_pick(args.stage1_lr, cfg.train.stage1_lr),
        stage2_lr=args.stage2_lr,
        val_target_size=_pick(args.val_target_size, cfg.train.val_target_size),
        radical_boost=_pick(args.radical_boost, cfg.train.radical_boost),
        extra_mix_ratio=_pick(args.extra_mix_ratio, cfg.train.extra_mix_ratio or 0.22),
        extra_loss_weight=_pick(args.extra_loss_weight, cfg.train.extra_loss_weight),
        extra_val_ratio=_pick(args.extra_val_ratio, cfg.train.extra_val_ratio),
        base_loss_scale=args.base_loss_scale,
        human_loss_scale=args.human_loss_scale,
        use_radical_mask=(False if args.no_radical_mask else bool(cfg.model.use_radical_mask)),
        force_rebuild=args.force_rebuild,
        dry_run=args.dry_run,
        prepare_only=args.prepare_only,
        build_after=args.build,
        allow_cpu=args.allow_cpu,
        log_every=args.log_every,
    )
    manifest = run_human_sample_pipeline(opts, root=store.root)
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return 0


def register_merge_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("merge", help="Merge split Missing & SCVariants OTFs onto SkipPro-B with HARD_KEEP_12 check")
    p.add_argument("--base_otf", type=Path, default=None)
    p.add_argument("--missing_otf", type=Path, default=None)
    p.add_argument("--variants_otf", type=Path, default=None)
    p.add_argument("--out_otf", type=Path, default=None)
    p.add_argument("--emit_merged", action="store_true", help="Required to write merged OTF inside dist/")
    p.add_argument("--no_subroutinize", action="store_true")
    p.set_defaults(handler=cmd_merge)


def cmd_merge(args: argparse.Namespace) -> int:
    store = ArtifactStore()
    base_otf = _resolve_repo_path(store, args.base_otf) or (store.inputs_dir / "FOT-SkipPro-B.OTF")
    missing_otf = _resolve_repo_path(store, args.missing_otf) or (
        store.dist_dir / "CnS-SkipPro-B-4.8.0-202612020238-Missing.otf"
    )
    variants_otf = _resolve_repo_path(store, args.variants_otf) or (
        store.dist_dir / "CnS-SkipPro-B-4.8.0-202612020238-SCVariants.otf"
    )
    out_otf = _resolve_repo_path(store, args.out_otf) or (
        store.dist_dir / "CnS-SkipPro-B-4.8.0-202612020238-Full.otf"
    )

    out_resolved = out_otf.resolve()
    dist_resolved = store.dist_dir.resolve()
    if (out_resolved == dist_resolved or dist_resolved in out_resolved.parents) and not args.emit_merged:
        raise SystemExit(
            f"Refusing to write merged font inside {dist_resolved} without --emit_merged."
        )

    res = merge_split_fonts(
        base_otf=base_otf,
        missing_otf=missing_otf,
        variants_otf=variants_otf,
        out_otf=out_otf,
        subroutinize=not args.no_subroutinize,
    )
    print(f"[cns-merge] Merged -> {out_otf} | {res} | HARD_KEEP_12 point-exact verified!", flush=True)
    return 0


def register_compare_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("compare", help="Visual & quantitative comparison of two SemVer releases")
    p.add_argument("--a", required=True, help="Baseline SemVer tag (e.g. 4.6.0-202611270944 or 4.6.0)")
    p.add_argument("--b", required=True, help="Candidate SemVer tag (e.g. 4.8.0-202612020238 or 4.8.0)")
    p.add_argument("--noto_sans", type=Path, default=None)
    p.add_argument("--chars", type=str, default="")
    p.add_argument("--out_png", type=Path, default=None)
    p.set_defaults(handler=cmd_compare)


def cmd_compare(args: argparse.Namespace) -> int:
    store = ArtifactStore()
    res = compare_releases(
        args.a,
        args.b,
        noto_sans=_resolve_repo_path(store, args.noto_sans),
        extra_chars=args.chars,
        out_png=_resolve_repo_path(store, args.out_png),
        root=store.root,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0


def register_zoom_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("zoom", help="Single-glyph zoom comparator with optional on-curve node overlay")
    p.add_argument("--noto_sans", type=Path, default=None)
    p.add_argument("--noto_weight", type=int, default=300)
    p.add_argument("--src", action="append", default=[], help="name=path.otf (repeatable)")
    p.add_argument("--chars", type=str, required=True)
    p.add_argument("--donor", type=str, default="")
    p.add_argument("--skip_otf", type=Path, default=None)
    p.add_argument("--cell", type=int, default=300)
    p.add_argument("--nodes", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--view", type=str, default="")
    p.set_defaults(handler=cmd_zoom)


def cmd_zoom(args: argparse.Namespace) -> int:
    store = ArtifactStore()
    if args.view:
        try:
            parts = tuple(float(v.strip()) for v in args.view.split(","))
        except ValueError as exc:
            raise SystemExit(f"Invalid --view {args.view!r}: expected 4 comma-separated floats.") from exc
        if len(parts) != 4 or parts[0] >= parts[2] or parts[1] >= parts[3]:
            raise SystemExit(
                f"Invalid --view {args.view!r}: expected xmin,ymin,xmax,ymax with xmin < xmax and ymin < ymax."
            )
        view = (parts[0], parts[1], parts[2], parts[3])
    else:
        view = (-96.0, -216.0, 1096.0, 976.0)
    out = render_zoom_compare(
        chars=args.chars,
        src_specs=args.src,
        out_path=_resolve_repo_path(store, args.out),
        noto_sans=_resolve_repo_path(store, args.noto_sans),
        noto_weight=args.noto_weight,
        donor=args.donor,
        skip_otf=_resolve_repo_path(store, args.skip_otf) or (store.inputs_dir / "FOT-SkipPro-B.OTF"),
        cell=args.cell,
        nodes=args.nodes,
        view=view,
    )
    print(f"[cns-zoom] wrote {out}", flush=True)
    return 0


def register_stats_parser(subparsers: argparse._SubParsersAction) -> None:
    p = subparsers.add_parser("stats", help="Manifest radical-family pass rate & top failure reason statistics")
    p.add_argument("--manifest", action="append", default=[], help="Optional label=path.json (defaults to all discovered manifests)")
    p.set_defaults(handler=cmd_stats)


def cmd_stats(args: argparse.Namespace) -> int:
    store = ArtifactStore()
    specs = None
    if args.manifest:
        specs = []
        for s in args.manifest:
            if "=" in s:
                k, v = s.split("=", 1)
                specs.append((k, _resolve_repo_path(store, v)))
            else:
                p = _resolve_repo_path(store, s)
                specs.append((p.stem, p))
    res = compute_manifest_family_stats(specs, root=store.root)
    print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
    return 0
