"""
v4.6 Global-Context + Local-Window Direct-SDF Synthesizer (`ZHSDFSynthesizerV46`).

Differs from `ZHSDFSynthesizerV45` in three ways (per 审计v46_进度.md §3 & R5):
  1. Loads `GlobalGlyphTransformerV46` (5-channel: + radical_mask, 32x32 local-window
     attention, heteroscedastic uncertainty head, MC-dropout).
  2. `predict_sdf_batch` builds the 5th conditioning channel (radical_mask) per character
     via `build_radical_mask_channel` (needs the IDS map).
  3. Uses the new single-pass v4.6 vectorizer `sdf_to_cmds_v46` (sub-pixel iso-contours,
     corner detection, G1 tangent-constrained cubic fit, axis snapping, fillet absorb,
     integer coords + nesting depth) instead of the legacy `sdf_to_cff_commands` +
     `optimize_synthesized_contours_v45` double-lossy chain.

The `synthesize_with_gate_retries` contract is kept identical to v4.5 so the full
TG-8105 build script works unchanged.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from src.glyph_renderer import CanvasSpec
from src.v2.hb_outlines import BBox, DrawCmd
from src.v3.structural_gate import StructuralGateV3
from src.v45.dataset_v45 import build_deskinned_channels, pack_input_tensor
from src.v46.dataset_v46 import build_radical_mask_channel
from src.v46.glyph_qa_v46 import (
    GlyphQAGateV46,
    QAConfig,
    evaluate_qa_cpu_parts_v46,
    repair_phantom_islands_v46,
)
from src.v46.model_v46 import GlobalGlyphTransformerV46
from src.v46.vectorize_v46 import VecParams, sdf_to_cmds_v46


def _init_cpu_worker() -> None:
    """Keep per-worker OpenCV/OMP single-threaded to avoid oversubscription across processes."""
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass


def _build_static_channels_worker(
    args: Tuple[str, List[DrawCmd], int, float, bool, str],
) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    ch, cmds, canvas_size, trunc_px, use_radical_mask, ids_seq = args
    sl, dtu, c2, s2 = build_deskinned_channels(
        cmds, canvas_size=canvas_size, padding=96.0, trunc_px=trunc_px,
    )
    rmask = build_radical_mask_channel(ch, {ch: ids_seq} if ids_seq else {}, canvas_size) if use_radical_mask else None
    return ch, sl, dtu, c2, s2, rmask


def _vectorize_and_qa_worker(
    args: Tuple[str, np.ndarray, List[DrawCmd], VecParams, Optional[QAConfig], Optional[List[BBox]]],
) -> Tuple[str, List[DrawCmd], dict, Optional[tuple]]:
    ch, sdf_arr, sc_c, vec_params, qa_cfg, ex_boxes = args
    raw_cmds, stats = sdf_to_cmds_v46(sdf_arr, vec_params)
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
        qa_parts = evaluate_qa_cpu_parts_v46(
            raw_cmds,
            sc_c,
            qa_cfg,
            sdf_2d=sdf_arr,
            exempt_boxes=ex_boxes,
            repair_phantoms=True,
            precomputed_sdf_dev=dev_hint,
        )
        return ch, raw_cmds, opt_st, qa_parts

    clean_cmds, n_rep, n_extra = repair_phantom_islands_v46(raw_cmds, sc_c)
    opt_st["dropped_speckles"] = dropped_vec + int(n_rep)
    opt_st["repaired_phantoms"] = int(n_rep)
    opt_st["extra_large_strokes"] = int(n_extra)
    return ch, clean_cmds, opt_st, None


def _get_mp_context():
    methods = mp.get_all_start_methods()
    if "forkserver" in methods:
        return mp.get_context("forkserver")
    return mp.get_context("spawn")


class ZHSDFSynthesizerV46:
    """Global-Context + Local-Window Direct-SDF Generator (v4.6) with the new single-pass vectorizer."""

    def __init__(
        self,
        ckpt_path: Path,
        canvas_size: int = 256,
        d_model: int = 768,
        n_transformer_layers: int = 4,
        n_heads: int = 12,
        max_shift_px: float = 14.0,
        use_radical_mask: bool = True,
        use_local_attn_32: bool = True,
        mc_dropout: float = 0.08,
    ) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.canvas_size = canvas_size
        self.trunc_px = 16.0 * (canvas_size / 256.0)
        self.use_radical_mask = use_radical_mask

        in_ch = 5 if use_radical_mask else 4
        self.model = GlobalGlyphTransformerV46(
            in_channels=in_ch,
            use_radical_mask=use_radical_mask,
            canvas_size=canvas_size,
            d_model=d_model,
            n_heads=n_heads,
            n_transformer_layers=n_transformer_layers,
            dropout=0.1,
            mc_dropout=mc_dropout,
            max_shift_px=max_shift_px,
            use_local_attn_32=use_local_attn_32,
        ).to(self.device)
        state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"v46 checkpoint missing {len(missing)} tensors: {missing[:8]}")
        self.model.eval()

        self.upem_spec = CanvasSpec(
            canvas_size=canvas_size,
            em_ratio=1000.0 / 1192.0,
            upem=1000,
            cjk_ascender=880,
        )
        self.vec_params = VecParams()
        self.n_params = self.model.count_parameters()
        print(
            f"[v46-Synth] Loaded GlobalGlyphTransformerV46: {self.n_params:,} params "
            f"({self.n_params/1e6:.1f}M) | in_ch={in_ch} radical_mask={use_radical_mask} "
            f"local_attn_32={use_local_attn_32}",
            flush=True,
        )

    def predict_sdf_batch(
        self,
        cmds_list: List[List[DrawCmd]],
        chars: Optional[List[str]] = None,
        ids_map: Optional[Dict[str, str]] = None,
        dw: float = 0.0,
        r_u: float = 40.0,
        batch_size: int = 16,
    ) -> List[np.ndarray]:
        """Predict SDF for a batch of Noto SC reference cmds.

        `chars` + `ids_map` are required when `use_radical_mask` is on (to build the 5th
        conditioning channel). If omitted, the 5th channel is filled with zeros.
        """
        if not cmds_list:
            return []
        out: List[np.ndarray] = []
        ids_map = ids_map or {}
        amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.no_grad():
            for st in range(0, len(cmds_list), batch_size):
                sub = cmds_list[st : st + batch_size]
                sub_chars = chars[st : st + batch_size] if chars else [None] * len(sub)
                tensors = []
                for i, cmds in enumerate(sub):
                    sl, dtu, c2, s2 = build_deskinned_channels(
                        cmds, canvas_size=self.canvas_size, padding=96.0, trunc_px=self.trunc_px,
                    )
                    x4 = pack_input_tensor(
                        sl, dtu, c2, s2,
                        uniform_half_width_u=r_u,
                        canvas_size=self.canvas_size,
                        padding=96.0,
                        trunc_px=self.trunc_px,
                        sdf_shift=dw,
                    )
                    if self.use_radical_mask:
                        ch = sub_chars[i]
                        # Keep in [0.0, 1.0] to match DualGlyphDatasetV46 & NeuralSDFSamplerV46 exactly
                        rmask = build_radical_mask_channel(ch or "", ids_map, self.canvas_size)
                        x5 = np.concatenate([x4, rmask[None, :, :]], axis=0)
                    else:
                        x5 = x4
                    tensors.append(x5)
                xt = torch.from_numpy(np.stack(tensors, axis=0)).to(self.device)
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=self.device.type == "cuda"):
                    pred_t, _ = self.model(xt, return_uncertainty=False)
                pred_np = pred_t[:, 0].float().cpu().numpy()
                for i in range(len(sub)):
                    out.append(pred_np[i])
        return out

    def vectorize_and_constrain(
        self,
        sdf_2d: np.ndarray,
        ref_sc_cmds: Optional[List[DrawCmd]],
        upsample_factor: int = 3,
        repair_phantoms: bool = True,
    ) -> Tuple[List[DrawCmd], List[DrawCmd], dict]:
        """Single-pass v4.6 vectorization + optional 384px phantom-island repair.

        Returns `(clean_cmds, fallback_cmds, stats)` with accurate `axis_snapped`, `lines`,
        `refits`, `dropped_speckles`, and `repaired_phantoms` telemetry.
        """
        raw_cmds, stats = sdf_to_cmds_v46(sdf_2d, self.vec_params)
        if not raw_cmds:
            return [], [], {
                "snapped_segs": 0,
                "line_segs": 0,
                "curved_segs": 0,
                "reverted_contours": 0,
                "dropped_speckles": 0,
                "repaired_phantoms": 0,
                "extra_large_strokes": 0,
            }
        if repair_phantoms and ref_sc_cmds:
            clean_cmds, n_rep, n_extra = repair_phantom_islands_v46(raw_cmds, ref_sc_cmds)
        else:
            clean_cmds, n_rep, n_extra = raw_cmds, 0, 0

        dropped_vec = int(stats.get("dropped_specks", 0)) + int(stats.get("dropped_pinholes", 0))
        return clean_cmds, list(clean_cmds), {
            "snapped_segs": int(stats.get("axis_snapped", 0)),
            "line_segs": int(stats.get("lines", 0)),
            "curved_segs": int(stats.get("curves", 0)),
            "reverted_contours": int(stats.get("refits", 0)),
            "dropped_speckles": dropped_vec + int(n_rep),
            "repaired_phantoms": int(n_rep),
            "extra_large_strokes": int(n_extra),
            "v46_contours": int(stats.get("contours", 0)),
            "v46_max_dev_u": float(stats.get("max_dev_u", 0.0)),
            "v46_p95_dev_u": float(stats.get("p95_dev_u", 0.0)),
        }

    def _predict_sdf_from_cache(
        self,
        chars: List[str],
        static_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]],
        dw: float = 0.0,
        r_u: float = 40.0,
        batch_size: int = 16,
    ) -> List[np.ndarray]:
        """Fast GPU inference reusing precomputed deskinned channels & radical masks."""
        if not chars:
            return []
        out: List[np.ndarray] = []
        amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        with torch.no_grad():
            for st in range(0, len(chars), batch_size):
                sub_chars = chars[st : st + batch_size]
                tensors = []
                for ch in sub_chars:
                    sl, dtu, c2, s2, rmask = static_cache[ch]
                    x4 = pack_input_tensor(
                        sl, dtu, c2, s2,
                        uniform_half_width_u=r_u,
                        canvas_size=self.canvas_size,
                        padding=96.0,
                        trunc_px=self.trunc_px,
                        sdf_shift=dw,
                    )
                    if self.use_radical_mask and rmask is not None:
                        x5 = np.concatenate([x4, rmask[None, :, :]], axis=0)
                    else:
                        x5 = x4
                    tensors.append(x5)
                xt = torch.from_numpy(np.stack(tensors, axis=0)).to(self.device, non_blocking=True)
                with torch.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=self.device.type == "cuda"):
                    pred_t, _ = self.model(xt, return_uncertainty=False)
                pred_np = pred_t[:, 0].float().cpu().numpy()
                for i in range(len(sub_chars)):
                    out.append(pred_np[i])
        return out

    def synthesize_with_gate_retries(
        self,
        chars: List[str],
        sn_sc_cmds_map: Dict[str, List[DrawCmd]],
        gate: StructuralGateV3,
        ids_map: Optional[Dict[str, str]] = None,
        exempt_boxes_map: Optional[Dict[str, List[BBox]]] = None,
        batch_size: int = 16,
        upsample_factor: int = 3,
        check_jp_diff: bool = True,
        qa_gate: Optional[GlyphQAGateV46] = None,
    ) -> Tuple[Dict[str, Tuple[List[DrawCmd], str, dict]], Dict[str, dict]]:
        accepted: Dict[str, Tuple[List[DrawCmd], str, dict]] = {}
        last_diag: Dict[str, dict] = {}
        if not chars:
            return accepted, last_diag

        ref_cmds_map: Dict[str, List[DrawCmd]] = {}
        remaining: List[str] = []
        for ch in chars:
            sc_c = sn_sc_cmds_map.get(ch)
            if sc_c:
                ref_cmds_map[ch] = sc_c
                remaining.append(ch)
            else:
                last_diag[ch] = {"passed": False, "reasons": ["no_sc_ref"]}

        if not remaining:
            return accepted, last_diag

        ids_map = ids_map or {}
        attempts = [(0.0, 40.0), (-0.04, 43.0), (0.05, 37.0)]
        cpu_n = os.cpu_count() or 4
        workers = min(12, max(1, cpu_n - 2)) if cpu_n >= 4 else max(1, cpu_n)
        use_mp = workers > 1 and len(remaining) >= 4
        qa_cfg = qa_gate.cfg if qa_gate is not None else None

        static_cache: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]] = {}

        def _process_worker_result(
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
            # 1. Precompute static input channels once (reused across all retry attempts)
            prep_tasks = [
                (ch, ref_cmds_map[ch], self.canvas_size, self.trunc_px, self.use_radical_mask, ids_map.get(ch, ""))
                for ch in remaining
            ]
            if ex is not None:
                chunk_sz = max(1, min(16, len(prep_tasks) // (workers * 2) or 1))
                for ch, sl, dtu, c2, s2, rmask in ex.map(_build_static_channels_worker, prep_tasks, chunksize=chunk_sz):
                    static_cache[ch] = (sl, dtu, c2, s2, rmask)
            else:
                for t in prep_tasks:
                    ch, sl, dtu, c2, s2, rmask = _build_static_channels_worker(t)
                    static_cache[ch] = (sl, dtu, c2, s2, rmask)

            # 2. Retry attempts with cached channels + multiprocess vectorization/QA
            for att_idx, (dw, r_u) in enumerate(attempts):
                if not remaining:
                    break
                preds = self._predict_sdf_from_cache(
                    remaining, static_cache, dw=dw, r_u=r_u, batch_size=batch_size,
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
                    ok, cmds, meta = _process_worker_result(
                        ch, cmds_out, opt_st, qa_parts, sdf_by_ch[ch], att_idx,
                    )
                    if ok:
                        accepted[ch] = (cmds, f"Tier3_GlobalSDF_v46(att={att_idx})", meta)
                        last_diag.pop(ch, None)
                    else:
                        meta["fallback_cmds"] = cmds
                        prev_diag = last_diag.get(ch)
                        # Retain the highest-scoring failed candidate for manual review OTF
                        if prev_diag is None or float(meta.get("qa_score", -999.0)) >= float(prev_diag.get("qa_score", -999.0)):
                            last_diag[ch] = meta
                        next_remaining.append(ch)
                remaining = next_remaining

        if use_mp:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=_get_mp_context(),
                initializer=_init_cpu_worker,
            ) as ex:
                _run_all(ex)
        else:
            _run_all(None)

        return accepted, last_diag
