"""Multi-fanout Post-SDF Output Sinks (BitmapSink, NPZDumpSink, VectorizeQASink, ContactSheetSink)."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Protocol, Sequence

import cv2
import numpy as np
from PIL import Image

from cns.geometry.raster import rasterize_cmds
from cns.geometry.sdf import sdf_to_bitmap_u8
from cns.geometry.types import BBox, DrawCmd
from cns.inference.predictor import SDFPrediction
from cns.qa.gates import GlyphQAGateV46
from cns.qa.scoring import CandidateItem, SelectionOutcome, select_best_candidate
from cns.runtime.events import EventBus
from cns.runtime.lineage import atomic_write_path
from cns.vectorize.protocol import Vectorizer
from cns.vectorize.single_pass import SinglePassVectorizer, VecParams


def _safe_filename_token(text: str, fallback: str = "item") -> str:
    """Replace path separators and control characters so filenames stay strictly inside target dir."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text).strip().strip(".")
    return cleaned or fallback


class PostSDFSink(Protocol):
    name: str

    def consume(
        self,
        char: str,
        ref_cmds: List[DrawCmd],
        predictions: List[SDFPrediction],
        context: Dict[str, Any],
    ) -> Dict[str, Any]: ...

    def finalize(self) -> Dict[str, Any]: ...


class BitmapSink:
    """Direct gate-free, vectorization-free white-bg black-ink bitmap exporter (PNG/BMP).

    Filename format: `{char}_{ver_tag}_{timestamp}[_s{idx:02d}].{ext}`
    """

    name: str = "bitmap"

    def __init__(
        self,
        out_dir: str | Path,
        *,
        ver_tag: str = "cns",
        timestamp: Optional[str] = None,
        size: int = 256,
        fmt: str = "png",
        binary: bool = False,
        aa_width_px: float = 1.0,
        trunc_px: float = 16.0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ver_tag = _safe_filename_token(ver_tag, fallback="cns")
        self.timestamp = _safe_filename_token(timestamp or time.strftime("%Y%m%d_%H%M%S"), fallback="ts")
        self.size = int(size)
        self.ext = _safe_filename_token(fmt.lstrip(".").lower(), fallback="png")
        self.binary = bool(binary)
        self.aa_width_px = float(aa_width_px)
        self.trunc_px = float(trunc_px)
        self.saved_paths: List[Path] = []

    def consume(
        self,
        char: str,
        ref_cmds: List[DrawCmd],
        predictions: List[SDFPrediction],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        trunc = float(context.get("trunc_px", self.trunc_px))
        n = len(predictions)
        written: List[str] = []
        for idx, pred in enumerate(predictions):
            gray = sdf_to_bitmap_u8(
                pred.sdf,
                trunc_px=trunc,
                out_size=self.size,
                binary=self.binary,
                aa_width_px=self.aa_width_px,
            )
            suffix = f"_s{idx:02d}" if n > 1 else ""
            safe_ch = _safe_filename_token(char, fallback=f"u{ord(char[0]):04X}" if char else "ch")
            out_path = self.out_dir / f"{safe_ch}_{self.ver_tag}_{self.timestamp}{suffix}.{self.ext}"
            Image.fromarray(gray, mode="L").save(out_path)
            self.saved_paths.append(out_path)
            written.append(str(out_path))
        return {"written": written, "count": len(written)}

    def finalize(self) -> Dict[str, Any]:
        return {"out_dir": str(self.out_dir), "total_saved": len(self.saved_paths)}


class NPZDumpSink:
    """Accumulates raw SDFs (and optional logvars) into a compressed `.npz` archive."""

    name: str = "npz_dump"

    def __init__(
        self,
        out_path: str | Path,
        *,
        quantize_i8: bool = False,
        only_first: bool = False,
    ) -> None:
        self.out_path = Path(out_path)
        self.quantize_i8 = bool(quantize_i8)
        self.only_first = bool(only_first)
        self._chars: List[str] = []
        self._labels: List[str] = []
        self._sdfs: List[np.ndarray] = []
        self._logvars: List[np.ndarray] = []
        self._has_logvar = True

    def consume(
        self,
        char: str,
        ref_cmds: List[DrawCmd],
        predictions: List[SDFPrediction],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        subset = predictions[:1] if self.only_first else predictions
        for pred in subset:
            self._chars.append(char)
            self._labels.append(pred.label)
            self._sdfs.append(pred.sdf.astype(np.float32))
            if pred.logvar is not None:
                self._logvars.append(pred.logvar.astype(np.float32))
            else:
                self._has_logvar = False
        return {"buffered": len(subset)}

    def finalize(self) -> Dict[str, Any]:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        if not self._sdfs:
            empty_key = "sdfs_i8" if self.quantize_i8 else "sdfs"
            empty_dtype = np.int8 if self.quantize_i8 else np.float32
            with atomic_write_path(self.out_path, suffix=".npz") as tmp_p:
                with tmp_p.open("wb") as fh:
                    np.savez_compressed(
                        fh,
                        chars=np.array([], dtype="<U1"),
                        labels=np.array([], dtype="<U1"),
                        **{empty_key: np.zeros((0, 0, 0), dtype=empty_dtype)},
                    )
            return {"out_path": str(self.out_path), "count": 0}

        sdf_arr = np.stack(self._sdfs, axis=0)
        payload: Dict[str, Any] = {
            "chars": np.array(self._chars),
            "labels": np.array(self._labels),
        }
        if self.quantize_i8:
            payload["sdfs_i8"] = np.clip(np.round(sdf_arr * 127.0), -127, 127).astype(np.int8)
        else:
            payload["sdfs"] = sdf_arr
        if self._has_logvar and len(self._logvars) == len(self._sdfs):
            payload["logvars"] = np.stack(self._logvars, axis=0)
        with atomic_write_path(self.out_path, suffix=".npz") as tmp_p:
            with tmp_p.open("wb") as fh:
                np.savez_compressed(fh, **payload)
        return {"out_path": str(self.out_path), "count": len(self._sdfs)}


class VectorizeQASink:
    """Vectorizes SDF predictions with a pluggable `Vectorizer` and optionally evaluates QA/Selection."""

    name: str = "vectorize_qa"

    def __init__(
        self,
        *,
        vectorizer: Optional[Vectorizer] = None,
        qa_gate: Optional[GlyphQAGateV46] = None,
        event_bus: Optional[EventBus] = None,
        exempt_boxes_map: Optional[Dict[str, Sequence[BBox]]] = None,
        check_jp_diff: bool = True,
        revec_otf_candidates: bool = False,
        vec_params: Optional[VecParams] = None,
    ) -> None:
        self.vectorizer: Vectorizer = vectorizer or SinglePassVectorizer(vec_params)
        self.qa_gate = qa_gate
        self.event_bus = event_bus
        self.exempt_boxes_map = exempt_boxes_map or {}
        self.check_jp_diff = check_jp_diff
        self.revec_otf_candidates = revec_otf_candidates
        self.vec_params = vec_params
        self.outcomes: Dict[str, SelectionOutcome] = {}
        self.candidates_by_char: Dict[str, List[CandidateItem]] = {}

    def consume(
        self,
        char: str,
        ref_cmds: List[DrawCmd],
        predictions: List[SDFPrediction],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        cands: List[CandidateItem] = list(context.get("extra_candidates", []))
        vec_stats_list: List[Dict[str, float]] = []
        for pred in predictions:
            vr = self.vectorizer.vectorize(pred.sdf)
            if vr.cmds:
                cands.append(
                    CandidateItem(
                        source=pred.label,
                        cmds=vr.cmds,
                        sdf_2d=pred.sdf,
                        logvar_2d=pred.logvar,
                    )
                )
                vec_stats_list.append(vr.stats)

        self.candidates_by_char[char] = cands
        result: Dict[str, Any] = {
            "n_candidates": len(cands),
            "vec_stats": vec_stats_list,
        }

        if self.qa_gate is not None:
            ex_boxes = context.get("exempt_boxes", self.exempt_boxes_map.get(char))
            chk_jp = bool(context.get("check_jp_diff", self.check_jp_diff))
            oc = select_best_candidate(
                char,
                ref_cmds,
                cands,
                self.qa_gate,
                exempt_boxes=ex_boxes,
                check_jp_diff=chk_jp,
                revec_otf_candidates=self.revec_otf_candidates,
                vec_params=self.vec_params,
            )
            self.outcomes[char] = oc
            result["outcome"] = oc
            if self.event_bus is not None:
                self.event_bus.emit(
                    "glyph_evaluated",
                    {
                        "char": char,
                        "source": oc.selected_source,
                        "gate_passed": oc.gate_passed,
                        "score": oc.score,
                        "instability_var": oc.instability_var,
                        "mean_pairwise_iou": oc.mean_pairwise_iou,
                    },
                )
        return result

    def finalize(self) -> Dict[str, Any]:
        n = len(self.outcomes)
        n_pass = sum(1 for oc in self.outcomes.values() if oc.gate_passed)
        return {"evaluated": n, "passed": n_pass}


class ContactSheetSink:
    """Renders per-character diagnostic contact sheets: `[Ref | SDF Heatmap | Bitmap | Samples...]`."""

    name: str = "contact_sheet"

    def __init__(
        self,
        out_dir: str | Path,
        *,
        cell_size: int = 256,
        max_samples: int = 4,
        show_heatmap: bool = True,
        title_prefix: str = "",
        trunc_px: float = 16.0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cell_size = int(cell_size)
        self.max_samples = max(1, int(max_samples))
        self.show_heatmap = bool(show_heatmap)
        self.title_prefix = title_prefix
        self.trunc_px = float(trunc_px)
        self.saved_paths: List[Path] = []

    @staticmethod
    def _gray_to_rgb(gray: np.ndarray) -> np.ndarray:
        return np.stack([gray, gray, gray], axis=-1)

    @staticmethod
    def _sdf_to_heatmap_rgb(sdf: np.ndarray, size: int) -> np.ndarray:
        arr = sdf.astype(np.float32)
        if arr.shape[0] != size or arr.shape[1] != size:
            arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_CUBIC)
        norm = np.clip((arr + 1.0) * 127.5, 0, 255).astype(np.uint8)
        bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Draw zero-level contour highlight in white
        zero_mask = (np.abs(arr) < 0.04)
        rgb[zero_mask] = [255, 255, 255]
        return rgb

    def consume(
        self,
        char: str,
        ref_cmds: List[DrawCmd],
        predictions: List[SDFPrediction],
        context: Dict[str, Any],
    ) -> Dict[str, Any]:
        s = self.cell_size
        trunc = float(context.get("trunc_px", self.trunc_px))
        padding = float(context.get("padding", 96.0))
        panels: List[np.ndarray] = []

        # Panel 0: Reference outline
        ref_mask = rasterize_cmds(ref_cmds, canvas_size=s, padding=padding) if ref_cmds else np.zeros((s, s), dtype=bool)
        ref_gray = np.where(ref_mask, 0, 255).astype(np.uint8)
        panels.append(self._gray_to_rgb(ref_gray))

        # Panel 1: Primary SDF Heatmap
        if self.show_heatmap and predictions:
            panels.append(self._sdf_to_heatmap_rgb(predictions[0].sdf, s))

        # Subsequent panels: rendered bitmaps up to max_samples
        for pred in predictions[: self.max_samples]:
            bmp = sdf_to_bitmap_u8(pred.sdf, trunc_px=trunc, out_size=s, binary=False)
            panels.append(self._gray_to_rgb(bmp))

        # Stitch horizontally with 4px light-gray dividers
        sep = np.full((s, 4, 3), 210, dtype=np.uint8)
        row_parts: List[np.ndarray] = []
        for i, pan in enumerate(panels):
            if i > 0:
                row_parts.append(sep)
            row_parts.append(pan)
        sheet = np.concatenate(row_parts, axis=1)

        prefix = f"{_safe_filename_token(self.title_prefix)}_" if self.title_prefix else ""
        safe_ch = _safe_filename_token(char, fallback=f"u{ord(char[0]):04X}" if char else "ch")
        out_path = self.out_dir / f"{prefix}{safe_ch}_sheet.png"
        Image.fromarray(sheet, mode="RGB").save(out_path)
        self.saved_paths.append(out_path)
        return {"sheet_path": str(out_path), "n_panels": len(panels)}

    def finalize(self) -> Dict[str, Any]:
        return {"out_dir": str(self.out_dir), "total_sheets": len(self.saved_paths)}
