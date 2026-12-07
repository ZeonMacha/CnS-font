"""Dual-dataset SDF + Uncertainty training pipeline emitting self-describing v2 checkpoints."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import numpy as np
import torch

from cns.features.datasets import create_dataloaders
from cns.linguistics.ids import classify_ids_radical_group
from cns.losses.sdf_losses import GlobalGlyphLossV46, compute_sdf_fog_ratio
from cns.models.checkpoint import CheckpointMeta, extract_checkpoint_payload, save_checkpoint
from cns.models.transformer_v46 import GlobalGlyphTransformerV46, load_v45_weights_into_v46
from cns.runtime.lineage import write_json_atomic


@torch.no_grad()
def evaluate_holdout(
    model: GlobalGlyphTransformerV46,
    val_loader: torch.utils.data.DataLoader,
    ids_map: Dict[str, str],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    trunc_px: float = 16.0,
) -> Dict[str, object]:
    """Evaluate SDF L1, binary IoU, fog ratio, and mean predicted uncertainty."""
    was_training = model.training
    model.eval()
    l1_sum, iou_sum, fog_sum, unc_sum, n_tot = 0.0, 0.0, 0.0, 0.0, 0
    grp_stats: Dict[str, Dict[str, float]] = defaultdict(lambda: {"l1": 0.0, "iou": 0.0, "fog": 0.0, "n": 0.0})

    try:
        for batch in val_loader:
            x, y, chars, _, _ = batch
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                pred, _, logvar = model(x, return_uncertainty=True)
            p = pred.float()
            t = y.float()
            lv = logvar.float()

            l1_per = (p - t).abs().mean(dim=(1, 2, 3))
            pm = p > 0.0
            tm = t > 0.0
            inter = (pm & tm).float().sum(dim=(1, 2, 3))
            union = (pm | tm).float().sum(dim=(1, 2, 3)).clamp_min(1.0)
            iou_per = inter / union
            fog_per = compute_sdf_fog_ratio(p, trunc_px=trunc_px)
            near_zero = (t.abs() < 0.25).float()
            unc_per = (near_zero * torch.exp(lv)).sum(dim=(1, 2, 3)) / near_zero.sum(dim=(1, 2, 3)).clamp_min(1.0)

            for i, ch in enumerate(chars):
                l1_v = float(l1_per[i])
                iou_v = float(iou_per[i])
                fog_v = float(fog_per[i])
                unc_v = float(unc_per[i])
                l1_sum += l1_v
                iou_sum += iou_v
                fog_sum += fog_v
                unc_sum += unc_v
                n_tot += 1

                g = classify_ids_radical_group(ch, ids_map)
                grp_stats[g]["l1"] += l1_v
                grp_stats[g]["iou"] += iou_v
                grp_stats[g]["fog"] += fog_v
                grp_stats[g]["n"] += 1.0
    finally:
        model.train(was_training)
    if n_tot == 0:
        return {"val_sdf_l1": 0.0, "val_iou": 0.0, "val_fog": 0.0, "val_unc": 0.0, "val_n": 0, "val_by_group": {}}

    by_group = {
        g: {
            "n": int(s["n"]),
            "l1": round(s["l1"] / s["n"], 5),
            "iou": round(s["iou"] / s["n"], 5),
            "fog": round(s["fog"] / s["n"], 4),
        }
        for g, s in sorted(grp_stats.items())
        if s["n"] > 0
    }
    return {
        "val_sdf_l1": round(l1_sum / n_tot, 5),
        "val_iou": round(iou_sum / n_tot, 5),
        "val_fog": round(fog_sum / n_tot, 4),
        "val_unc": round(unc_sum / n_tot, 4),
        "val_n": n_tot,
        "val_by_group": by_group,
    }


def test_vram(
    canvas_size: int = 256,
    batch_size: int = 16,
    use_radical_mask: bool = False,
    in_channels: Optional[int] = None,
    use_local_attn_32: bool = True,
    use_skip_warp: bool = False,
    max_shift_px: float = 14.0,
    warp_align_weight: float = 0.0,
) -> Dict[str, float]:
    """Forward/backward smoke test checking peak memory and Stage-1 gradient flow."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    in_ch = int(in_channels) if in_channels is not None else (5 if use_radical_mask else 4)
    trunc_px = 16.0 * (canvas_size / 256.0)
    model = GlobalGlyphTransformerV46(
        in_channels=in_ch,
        use_radical_mask=use_radical_mask,
        canvas_size=canvas_size,
        max_shift_px=max_shift_px,
        use_local_attn_32=use_local_attn_32,
        use_skip_warp=use_skip_warp,
    ).to(device)
    criterion = GlobalGlyphLossV46(trunc_px=trunc_px, warp_align_weight=warp_align_weight).to(device)

    x = torch.randn(batch_size, in_ch, canvas_size, canvas_size, device=device)
    y = torch.randn(batch_size, 1, canvas_size, canvas_size, device=device).clamp(-1.0, 1.0)
    sw = torch.ones(batch_size, device=device)

    for name, param in model.named_parameters():
        param.requires_grad = not name.startswith(("stem.", "down1.", "down2.", "down3."))
    model.train()
    pred, flow, logvar = model(x, return_uncertainty=True)
    loss, m = criterion(pred, y, flow, pred_logvar=logvar, sample_weight=sw, input_sdf=x[:, 0:1])
    loss.backward()
    t_grad_norm = sum(
        float(p.grad.detach().norm())
        for n, p in model.named_parameters()
        if ("transformer" in n or "local_attn_32" in n) and p.grad is not None
    )
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    if t_grad_norm <= 0.0:
        raise AssertionError("Stage 1 zero-gradient deadlock detected!")
    return {
        "params": float(model.count_parameters()),
        "peak_mb": round(peak_mb, 1),
        "stage1_grad_norm": round(t_grad_norm, 5),
        "fog_loss": float(m["fog_loss"]),
        "uncert_nll": float(m["uncert_nll"]),
    }


def _run_epoch(
    model: GlobalGlyphTransformerV46,
    train_loader: torch.utils.data.DataLoader,
    criterion: GlobalGlyphLossV46,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    trainable_params: List[torch.nn.Parameter],
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    grad_clip: float,
    log_every: int = 0,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Dict[str, float]:
    model.train()
    acc: Dict[str, float] = {}
    steps = len(train_loader)
    n_extra_draws = 0
    n_total_draws = 0
    use_scaler = scaler is not None and scaler.is_enabled()
    for step, (x, y, _, sw, src_id) in enumerate(train_loader, start=1):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        sw_t = torch.as_tensor(sw, dtype=torch.float32, device=device)
        n_extra_draws += int((torch.as_tensor(src_id) == 1).sum())
        n_total_draws += x.size(0)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            pred, flow, logvar = model(x, return_uncertainty=True)
            loss, m = criterion(pred, y, flow, pred_logvar=logvar, sample_weight=sw_t, input_sdf=x[:, 0:1])
        if use_scaler and scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, grad_clip)
            optimizer.step()
        scheduler.step()
        for k, v in m.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        if log_every > 0 and (step % log_every == 0 or step == steps):
            print(
                f"    [step {step:04d}/{steps:04d}] loss={float(loss.detach()):.4f} "
                f"sdf={float(m.get('sdf_l1', 0.0)):.4f} soft_iou={float(m.get('soft_iou', 0.0)):.4f} "
                f"flow_px={float(m.get('flow_mean_px', 0.0)):.2f} warp={float(m.get('warp_align', 0.0)):.4f}",
                flush=True,
            )

    avg = {k: round(v / max(steps, 1), 5) for k, v in acc.items()}
    avg["extra_draw_share"] = round(n_extra_draws / max(n_total_draws, 1), 4)
    return avg


def run_training(
    *,
    skip_otf: Path,
    noto_sans: Path,
    ids_path: Path,
    cache_dir: Path,
    ckpt_out: Path,
    out_json: Path,
    noto_weight: Optional[int] = None,
    extra_target_otf: Optional[Path] = None,
    extra_npz: Optional[Path] = None,
    extra_noto_sans: Optional[Path] = None,
    extra_noto_lang: str = "zh-Hans",
    extra_noto_weight: Optional[int] = None,
    extra_radicals: Optional[Set[str]] = None,
    extra_loss_weight: float = 0.85,
    extra_sample_boost: float = 3.5,
    extra_mix_ratio: Optional[float] = None,
    extra_val_ratio: float = 0.10,
    canvas_size: int = 256,
    batch_size: int = 16,
    d_model: int = 768,
    n_transformer_layers: int = 4,
    n_heads: int = 12,
    dropout: float = 0.1,
    mc_dropout: float = 0.08,
    max_shift_px: float = 14.0,
    use_radical_mask: bool = False,
    in_channels: Optional[int] = None,
    use_local_attn_32: bool = True,
    use_skip_warp: bool = False,
    gap_boost: float = 4.5,
    border_weight: float = 1.5,
    fog_weight: float = 0.45,
    uncert_weight: float = 0.08,
    flow_tv_weight: float = 0.06,
    flow_l2_weight: float = 0.005,
    warp_align_weight: float = 0.0,
    val_target_size: int = 200,
    radical_boost: float = 3.0,
    stage1_epochs: int = 5,
    stage2_epochs: int = 15,
    stage1_lr: float = 1.5e-4,
    stage2_lr: float = 5e-5,
    warmup_epochs: int = 2,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    log_every: int = 0,
    num_workers: int = 4,
    save_every: int = 5,
    resume: Optional[Path] = None,
    resume_v45: Optional[Path] = None,
    version_tag: str = "",
) -> Dict[str, Any]:
    """Execute full Stage-1 + Stage-2 training and save self-describing v2 checkpoints."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    in_ch = int(in_channels) if in_channels is not None else (5 if use_radical_mask else 4)
    eff_use_rmask = use_radical_mask or (in_ch >= 5)
    model = GlobalGlyphTransformerV46(
        in_channels=in_ch,
        use_radical_mask=eff_use_rmask,
        canvas_size=canvas_size,
        d_model=d_model,
        n_heads=n_heads,
        n_transformer_layers=n_transformer_layers,
        dropout=dropout,
        mc_dropout=mc_dropout,
        max_shift_px=max_shift_px,
        use_local_attn_32=use_local_attn_32,
        use_skip_warp=use_skip_warp,
    ).to(device)

    resumed_from: Optional[str] = None
    if resume is not None:
        if not resume.exists():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume}")
        state, r_meta, _ = extract_checkpoint_payload(resume, map_location=device)
        if r_meta.in_channels != in_ch:
            info = load_v45_weights_into_v46(model, resume, map_location=device)
            print(
                f"[Train] Hot-expanded stem channels {r_meta.in_channels} -> {in_ch} from {resume.name}: {info}",
                flush=True,
            )
        else:
            model.load_state_dict(state)
        resumed_from = str(resume)
    elif resume_v45 is not None:
        if not resume_v45.exists():
            raise FileNotFoundError(f"v4.5 checkpoint not found: {resume_v45}")
        load_v45_weights_into_v46(model, resume_v45, map_location=device)
        resumed_from = str(resume_v45)

    n_params = model.count_parameters()
    train_ds, train_loader, val_ds, val_loader, val_extra_loader, ids_map = create_dataloaders(
        skip_otf=skip_otf,
        noto_sans=noto_sans,
        cache_dir=cache_dir,
        noto_weight=noto_weight,
        ids_path=ids_path,
        canvas_size=canvas_size,
        batch_size=batch_size,
        num_workers=num_workers,
        val_target_size=val_target_size,
        use_radical_mask=eff_use_rmask,
        in_channels=in_ch,
        radical_boost=radical_boost,
        extra_target_otf=extra_target_otf,
        extra_npz=extra_npz,
        extra_noto_sans=extra_noto_sans,
        extra_noto_lang=extra_noto_lang,
        extra_noto_weight=extra_noto_weight,
        extra_radicals=extra_radicals,
        extra_loss_weight=extra_loss_weight,
        extra_sample_boost=extra_sample_boost,
        extra_mix_ratio=extra_mix_ratio,
        extra_val_ratio=extra_val_ratio,
    )
    steps_per_epoch = len(train_loader)
    if steps_per_epoch == 0:
        raise ValueError(
            f"train_loader has 0 batches (dataset size={len(train_ds)}, batch_size={batch_size})."
        )
    trunc_px = 16.0 * (canvas_size / 256.0)
    criterion = GlobalGlyphLossV46(
        gap_boost=gap_boost,
        border_weight=border_weight,
        fog_weight=fog_weight,
        uncert_weight=uncert_weight,
        flow_tv_weight=flow_tv_weight,
        flow_l2_weight=flow_l2_weight,
        warp_align_weight=warp_align_weight,
        trunc_px=trunc_px,
    ).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    ckpt_meta = CheckpointMeta(
        arch="transformer_v46",
        in_channels=in_ch,
        use_radical_mask=eff_use_rmask,
        use_local_attn_32=use_local_attn_32,
        use_skip_warp=use_skip_warp,
        canvas_size=canvas_size,
        d_model=d_model,
        n_heads=n_heads,
        n_transformer_layers=n_transformer_layers,
        padding=96.0,
        trunc_px=trunc_px,
        max_shift_px=max_shift_px,
        noto_weight=noto_weight,
        noto_font=noto_sans.name,
        version=version_tag,
    )

    epoch_logs: List[dict] = []
    t_start = time.time()
    eff_s1_epochs = 0 if (resume is not None or resume_v45 is not None) else stage1_epochs

    if eff_s1_epochs > 0:
        trainable_s1: List[torch.nn.Parameter] = []
        for name, param in model.named_parameters():
            param.requires_grad = not name.startswith(("stem.", "down1.", "down2.", "down3."))
            if param.requires_grad:
                trainable_s1.append(param)
        opt1 = torch.optim.AdamW(trainable_s1, lr=stage1_lr, weight_decay=weight_decay)
        warmup_s1 = max(1, min(warmup_epochs, eff_s1_epochs)) * steps_per_epoch
        total_s1 = eff_s1_epochs * steps_per_epoch

        def lr_s1(step: int) -> float:
            if step < warmup_s1:
                return (step + 1) / warmup_s1
            prog = (step - warmup_s1) / max(total_s1 - warmup_s1, 1)
            return 0.5 * (1.0 + np.cos(np.pi * prog))

        sched1 = torch.optim.lr_scheduler.LambdaLR(opt1, lr_s1)
        for ep in range(1, eff_s1_epochs + 1):
            t0 = time.time()
            avg_m = _run_epoch(
                model, train_loader, criterion, opt1, sched1, trainable_s1,
                device, use_amp, amp_dtype, grad_clip, log_every=log_every, scaler=scaler,
            )
            avg_m.update(
                evaluate_holdout(model, val_loader, ids_map, device, use_amp, amp_dtype, trunc_px=trunc_px)
            )
            if val_extra_loader is not None:
                vex = evaluate_holdout(
                    model, val_extra_loader, ids_map, device, use_amp, amp_dtype, trunc_px=trunc_px
                )
                avg_m["val_extra_l1"] = vex["val_sdf_l1"]
                avg_m["val_extra_iou"] = vex["val_iou"]
                avg_m["val_extra_fog"] = vex["val_fog"]
            avg_m.update({"epoch": ep, "stage": 1, "lr": opt1.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)})
            epoch_logs.append(avg_m)
            print(
                f"[S1 ep {ep}/{eff_s1_epochs}] loss={avg_m.get('loss', 0):.4f} "
                f"val_l1={avg_m.get('val_sdf_l1', 0):.4f} val_iou={avg_m.get('val_iou', 0):.4f} "
                f"ex_iou={avg_m.get('val_extra_iou', -1):.4f} lr={avg_m['lr']:.2e} ({avg_m['sec']}s)",
                flush=True,
            )

    for param in model.parameters():
        param.requires_grad = True
    all_params = list(model.parameters())
    opt2 = torch.optim.AdamW(all_params, lr=stage2_lr, weight_decay=weight_decay)
    warmup_s2 = max(1, stage2_epochs // 7) * steps_per_epoch
    total_s2 = max(1, stage2_epochs * steps_per_epoch)

    def lr_s2(step: int) -> float:
        if step < warmup_s2:
            return (step + 1) / warmup_s2
        prog = (step - warmup_s2) / max(total_s2 - warmup_s2, 1)
        return 0.5 * (1.0 + np.cos(np.pi * prog))

    sched2 = torch.optim.lr_scheduler.LambdaLR(opt2, lr_s2)
    for ep in range(1, stage2_epochs + 1):
        t0 = time.time()
        avg_m = _run_epoch(
            model, train_loader, criterion, opt2, sched2, all_params,
            device, use_amp, amp_dtype, grad_clip, log_every=log_every, scaler=scaler,
        )
        avg_m.update(
            evaluate_holdout(model, val_loader, ids_map, device, use_amp, amp_dtype, trunc_px=trunc_px)
        )
        if val_extra_loader is not None:
            vex = evaluate_holdout(
                model, val_extra_loader, ids_map, device, use_amp, amp_dtype, trunc_px=trunc_px
            )
            avg_m["val_extra_l1"] = vex["val_sdf_l1"]
            avg_m["val_extra_iou"] = vex["val_iou"]
            avg_m["val_extra_fog"] = vex["val_fog"]
        avg_m.update({"epoch": ep, "stage": 2, "lr": opt2.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)})
        epoch_logs.append(avg_m)
        print(
            f"[S2 ep {ep}/{stage2_epochs}] loss={avg_m.get('loss', 0):.4f} "
            f"val_l1={avg_m.get('val_sdf_l1', 0):.4f} val_iou={avg_m.get('val_iou', 0):.4f} "
            f"ex_iou={avg_m.get('val_extra_iou', -1):.4f} lr={avg_m['lr']:.2e} ({avg_m['sec']}s)",
            flush=True,
        )

        if save_every > 0 and ep % save_every == 0:
            tmp_ckpt = ckpt_out.with_suffix(f".s2_ep{ep}.pt")
            save_checkpoint(tmp_ckpt, model, ckpt_meta)

    save_checkpoint(ckpt_out, model, ckpt_meta)

    report = {
        "model": "GlobalGlyphTransformerV46",
        "params": n_params,
        "in_channels": in_ch,
        "use_radical_mask": use_radical_mask,
        "use_local_attn_32": use_local_attn_32,
        "use_skip_warp": use_skip_warp,
        "max_shift_px": max_shift_px,
        "warp_align_weight": warp_align_weight,
        "mc_dropout": mc_dropout,
        "noto_sans": noto_sans.name,
        "noto_weight": noto_weight,
        "extra_target_otf": str(extra_target_otf) if extra_target_otf else None,
        "extra_npz": str(extra_npz) if extra_npz else None,
        "extra_loss_weight": extra_loss_weight,
        "extra_sample_boost": extra_sample_boost,
        "extra_mix_ratio": extra_mix_ratio,
        "n_primary_train": train_ds.n_primary,
        "n_extra_train": train_ds.n_extra,
        "n_val": len(val_ds),
        "resumed_from": resumed_from,
        "total_time_sec": round(time.time() - t_start, 1),
        "epoch_logs": epoch_logs,
        "checkpoint": str(ckpt_out),
    }
    write_json_atomic(out_json, report)
    return report
