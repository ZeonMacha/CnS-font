"""Training and validation datasets, stratified holdouts, and dual-source loaders."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from cns.features.channels import (
    build_conditioning_channels,
    build_deskinned_channels,
    build_radical_mask_channel,
    pack_input_tensor,
)
from cns.fonts.discovery import find_sc_ttc_index
from cns.fonts.extractors import HBOutlineExtractor, SkipProOutlineExtractor
from cns.geometry.raster import rasterize_cmds
from cns.geometry.sdf import mask_to_normalized_sdf
from cns.linguistics.ids import classify_ids_radical_group, parse_cjkvi_ids
from cns.runtime.lineage import atomic_write_path, write_json_atomic


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    """Write a NumPy `.npy` array atomically via unique sibling temp file + `os.replace`."""
    with atomic_write_path(path, suffix=".npy.tmp") as tmp_p:
        with tmp_p.open("wb") as fh:
            np.save(fh, arr)


def _rand_uniform(low: float, high: float) -> float:
    """Draw a scalar uniform random number via PyTorch RNG (uniquely seeded per DataLoader worker)."""
    return float(low + (high - low) * torch.rand((), dtype=torch.float64).item())


def _rand_unit() -> float:
    """Draw U[0, 1) via PyTorch RNG (safe across multi-worker forked DataLoaders)."""
    return float(torch.rand((), dtype=torch.float64).item())

UNIFIED_HOLDOUT_28: Set[str] = set("志洳菜嘉改栅畴逡红语银饭伞丌习乡卫专书东言直令骨微道龙丝")

OVERSAMPLE_CHARS: Set[str] = set(
    "子孑孔孖孜孤孩孫孺孾仔好耔"
    "乂叉文夕勺凡丸刃寸太犬尤龙戈弋广厂飞习乡卫专书东"
    "义之乏乒乓丹主乃久么及久"
)


def short_set_hash(chars: Set[str]) -> str:
    return hashlib.sha256("".join(sorted(chars)).encode("utf-8")).hexdigest()[:8]


def _rotate_tensor(x: torch.Tensor, angle_deg: float, fill: float = -1.0) -> torch.Tensor:
    from torchvision.transforms.functional import InterpolationMode, rotate

    return (
        rotate(x.unsqueeze(0), angle_deg, interpolation=InterpolationMode.BILINEAR, fill=[fill])
        .squeeze(0)
        .clamp(-1.0, 1.0)
    )


def _scale_tensor(x: torch.Tensor, scale: float, fill: float = -1.0) -> torch.Tensor:
    from torchvision.transforms.functional import InterpolationMode, resize

    _, h, w = x.shape
    new_h = max(2, int(round(h * scale)))
    new_w = max(2, int(round(w * scale)))
    x_resized = resize(x.unsqueeze(0), [new_h, new_w], interpolation=InterpolationMode.BILINEAR).squeeze(0)
    if new_h < h or new_w < w:
        pad_h, pad_w = h - new_h, w - new_w
        pt, pl = pad_h // 2, pad_w // 2
        x_out = torch.nn.functional.pad(
            x_resized, [pl, pad_w - pl, pt, pad_h - pt], mode="constant", value=fill
        )
    else:
        ct, cl = (new_h - h) // 2, (new_w - w) // 2
        x_out = x_resized[:, ct : ct + h, cl : cl + w]
    return x_out.clamp(-1.0, 1.0)


class FullGlyphDataset(Dataset):
    """Full-glyph 256x256 dataset for SkipPro-B + Noto Sans JP training or holdout validation."""

    def __init__(
        self,
        skip_otf: str | Path,
        noto_sans: str | Path,
        cache_dir: str | Path,
        *,
        noto_weight: Optional[int] = None,
        canvas_size: int = 256,
        padding: float = 96.0,
        trunc_px: float = 16.0,
        holdout_chars: Optional[Set[str]] = None,
        split: str = "train",
        augment: bool = True,
        use_cache: bool = True,
    ) -> None:
        self.skip_otf = Path(skip_otf)
        self.noto_sans = Path(noto_sans)
        self.noto_weight = noto_weight
        self.cache_dir = Path(cache_dir)
        self.canvas_size = canvas_size
        self.padding = padding
        self.trunc_px = trunc_px
        self.holdout = set(holdout_chars) if holdout_chars is not None else set(UNIFIED_HOLDOUT_28)
        self.split = split
        self.augment = augment and (split == "train")

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        font_stem = self.noto_sans.stem.replace(" ", "_")
        w_tag = f"w{noto_weight}" if noto_weight is not None else "wstatic"
        tag = f"v45_{font_stem}_{w_tag}_{split}_h{len(self.holdout)}_s{canvas_size}"
        self.in_p = self.cache_dir / f"inputs_{tag}.npy"
        self.tg_p = self.cache_dir / f"targets_{tag}.npy"
        self.meta_p = self.cache_dir / f"meta_{tag}.json"

        if use_cache and self.in_p.exists() and self.tg_p.exists() and self.meta_p.exists():
            if not self._load_cache():
                self._build_cache()
        else:
            self._build_cache()

    def _build_cache(self) -> None:
        with SkipProOutlineExtractor(self.skip_otf) as skip_ext:
            all_cjk = sorted(chr(cp) for cp in skip_ext.cmap if 0x4E00 <= cp <= 0x9FFF)

        if self.split == "val":
            target_chars = [c for c in all_cjk if c in self.holdout]
        else:
            target_chars = [c for c in all_cjk if c not in self.holdout]

        n = len(target_chars)
        print(
            f"[Dataset] Building {self.split} cache: {n} chars "
            f"(font={self.noto_sans.name}, weight={self.noto_weight}, S={self.canvas_size})...",
            flush=True,
        )

        inputs_i8 = np.empty((n, 4, self.canvas_size, self.canvas_size), dtype=np.int8)
        targets_i8 = np.empty((n, 1, self.canvas_size, self.canvas_size), dtype=np.int8)
        tls = threading.local()
        opened_sk: List[SkipProOutlineExtractor] = []
        opened_lock = threading.Lock()

        def _worker(item: Tuple[int, str]) -> Tuple[int, np.ndarray, np.ndarray]:
            i, ch = item
            if not hasattr(tls, "snL"):
                tls.snL = HBOutlineExtractor(self.noto_sans, ttc_index=0, weight=self.noto_weight)
                sk_ext = SkipProOutlineExtractor(self.skip_otf)
                tls.sk = sk_ext
                with opened_lock:
                    opened_sk.append(sk_ext)

            c_l = tls.snL.get_gid_and_cmds(ch, "ja")[1]
            sl, dtu, c2, s2 = build_deskinned_channels(
                c_l, canvas_size=self.canvas_size, padding=self.padding, trunc_px=self.trunc_px
            )
            x_f = pack_input_tensor(
                sl,
                dtu,
                c2,
                s2,
                uniform_half_width_u=40.0,
                canvas_size=self.canvas_size,
                padding=self.padding,
                trunc_px=self.trunc_px,
            )

            c_sk = tls.sk.get_cmds(ch)
            if not c_sk:
                y_f = np.full((1, self.canvas_size, self.canvas_size), -1.0, dtype=np.float32)
            else:
                m_sk = rasterize_cmds(c_sk, canvas_size=self.canvas_size * 2, padding=self.padding)
                y_f = mask_to_normalized_sdf(m_sk, self.canvas_size, trunc_px=self.trunc_px)[None, :, :]

            return (
                i,
                np.clip(np.round(x_f * 127.0), -127, 127).astype(np.int8),
                np.clip(np.round(y_f * 127.0), -127, 127).astype(np.int8),
            )

        workers = min(10, max(4, os.cpu_count() or 8))
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for i, xi, yi in tqdm(
                    ex.map(_worker, enumerate(target_chars)),
                    total=n,
                    desc=f"Cache ({self.split})",
                    mininterval=5.0,
                ):
                    inputs_i8[i] = xi
                    targets_i8[i] = yi
        finally:
            for sk_ext in opened_sk:
                sk_ext.close()

        _save_npy_atomic(self.in_p, inputs_i8)
        _save_npy_atomic(self.tg_p, targets_i8)
        meta = {
            "split": self.split,
            "n_chars": n,
            "canvas_size": self.canvas_size,
            "padding": self.padding,
            "trunc_px": self.trunc_px,
            "noto_sans": self.noto_sans.name,
            "noto_weight": self.noto_weight,
            "chars": target_chars,
            "holdout": sorted(self.holdout),
        }
        write_json_atomic(self.meta_p, meta)
        self.chars = target_chars
        self.inputs_i8 = inputs_i8
        self.targets_i8 = targets_i8

    def _load_cache(self) -> bool:
        try:
            meta = json.loads(self.meta_p.read_text(encoding="utf-8"))
            if meta.get("canvas_size") != self.canvas_size:
                return False
            if meta.get("holdout") != sorted(self.holdout):
                return False
            inp = np.load(self.in_p)
            trg = np.load(self.tg_p)
            chars = list(meta["chars"])
            if len(chars) != len(inp) or len(chars) != len(trg):
                return False
            if len(chars) > 0 and (
                inp.shape[1:] != (4, self.canvas_size, self.canvas_size)
                or trg.shape[1:] != (1, self.canvas_size, self.canvas_size)
            ):
                return False
            self.inputs_i8 = inp
            self.targets_i8 = trg
            self.chars = chars
            return True
        except Exception:
            return False

    def __len__(self) -> int:
        return len(self.chars)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        x = torch.from_numpy(self.inputs_i8[idx]).float().mul_(1.0 / 127.0)
        y = torch.from_numpy(self.targets_i8[idx]).float().mul_(1.0 / 127.0)

        if not self.augment:
            return x, y, self.chars[idx]

        dw = _rand_uniform(-0.08, 0.10)
        x[0] = torch.clamp(x[0] + dw, -1.0, 1.0)

        upem_per_px = (1000.0 + 2.0 * self.padding) / float(self.canvas_size)
        trunc_u = self.trunc_px * upem_per_px
        r_u_new = _rand_uniform(32.0, 48.0)
        x[1] = torch.clamp(x[1] + (r_u_new - 40.0) / trunc_u, -1.0, 1.0)

        if _rand_unit() < 0.5:
            angle = _rand_uniform(-2.0, 2.0)
            x_sdf = _rotate_tensor(x[0:2], angle, fill=-1.0)
            x_ori = _rotate_tensor(x[2:4], angle, fill=0.0)
            rad2 = float(np.deg2rad(-2.0 * angle))
            c2a, s2a = float(np.cos(rad2)), float(np.sin(rad2))
            ori_c = x_ori[0] * c2a - x_ori[1] * s2a
            ori_s = x_ori[0] * s2a + x_ori[1] * c2a
            x = torch.cat([x_sdf, torch.stack([ori_c, ori_s], dim=0)], dim=0)
            y = _rotate_tensor(y, angle, fill=-1.0)

        if _rand_unit() < 0.5:
            s = _rand_uniform(0.95, 1.05)
            x_sdf = _scale_tensor(x[0:2], s, fill=-1.0)
            x_ori = _scale_tensor(x[2:4], s, fill=0.0)
            x = torch.cat([x_sdf, x_ori], dim=0)
            y = _scale_tensor(y, s, fill=-1.0)

        return x, y, self.chars[idx]


def build_stratified_holdout(
    all_cjk: Sequence[str],
    ids_map: Dict[str, str],
    target_size: int = 200,
    base_holdout: Optional[Set[str]] = None,
) -> Set[str]:
    """Deterministically construct a `>= target_size` stratified holdout set over `all_cjk`."""
    avail = set(all_cjk)
    selected: Set[str] = {c for c in (base_holdout or UNIFIED_HOLDOUT_28) if c in avail}
    if len(selected) >= target_size:
        return selected

    buckets: Dict[str, List[str]] = {}
    for ch in sorted(all_cjk):
        if ch in selected:
            continue
        grp = classify_ids_radical_group(ch, ids_map)
        buckets.setdefault(grp, []).append(ch)

    need = target_size - len(selected)
    group_names = sorted(buckets.keys())
    if not group_names:
        return selected

    min_per_group = max(4, need // max(len(group_names) * 2, 1))
    picked: List[str] = []
    for grp in group_names:
        pool = buckets[grp]
        take = min(len(pool), min_per_group)
        if take > 0:
            idxs = np.linspace(0, len(pool) - 1, take, dtype=int)
            for i in idxs:
                picked.append(pool[int(i)])

    for ch in picked:
        if len(selected) >= target_size:
            break
        selected.add(ch)

    if len(selected) < target_size:
        rem = [c for c in sorted(all_cjk) if c not in selected]
        still = min(len(rem), target_size - len(selected))
        if still > 0:
            idxs = np.linspace(0, len(rem) - 1, still, dtype=int)
            for i in idxs:
                selected.add(rem[int(i)])

    return selected


class ExtraRadicalDataset:
    """Optional extended simplified-radical dataset loader (OTF or NPZ)."""

    def __init__(
        self,
        *,
        extra_target_otf: Optional[Path] = None,
        extra_npz: Optional[Path] = None,
        noto_sans: Optional[Path] = None,
        noto_lang: str = "zh-Hans",
        noto_weight: Optional[int] = None,
        cache_dir: Path = Path("artifacts/cache"),
        ids_map: Optional[Dict[str, str]] = None,
        radical_filter: Optional[Set[str]] = None,
        canvas_size: int = 256,
        padding: float = 96.0,
        trunc_px: Optional[float] = None,
        use_cache: bool = True,
    ) -> None:
        self.canvas_size = canvas_size
        self.padding = float(padding)
        self.trunc_px = float(trunc_px) if trunc_px is not None else 16.0 * (canvas_size / 256.0)
        self.chars: List[str] = []
        self.inputs_i8: np.ndarray = np.zeros((0, 4, canvas_size, canvas_size), dtype=np.int8)
        self.targets_i8: np.ndarray = np.zeros((0, 1, canvas_size, canvas_size), dtype=np.int8)
        self.conf_weights: np.ndarray = np.zeros((0,), dtype=np.float32)

        if extra_npz is not None:
            self._load_npz(Path(extra_npz), ids_map=ids_map, radical_filter=radical_filter)
        elif extra_target_otf is not None:
            if noto_sans is None or not Path(noto_sans).exists():
                raise ValueError("extra_target_otf requires a valid noto_sans path.")
            self._load_or_build_otf(
                Path(extra_target_otf),
                Path(noto_sans),
                noto_lang=noto_lang,
                noto_weight=noto_weight,
                cache_dir=Path(cache_dir),
                ids_map=ids_map,
                radical_filter=radical_filter,
                use_cache=use_cache,
            )

    def _load_npz(
        self,
        npz_path: Path,
        ids_map: Optional[Dict[str, str]],
        radical_filter: Optional[Set[str]],
    ) -> None:
        if not npz_path.exists():
            raise FileNotFoundError(f"Extra NPZ dataset not found: {npz_path}")
        with np.load(npz_path, allow_pickle=False) as data:
            if "chars" not in data:
                raise ValueError(f"Extra NPZ missing required key 'chars': {npz_path}")
            chars_raw = [str(c) for c in data["chars"].tolist()]

            if "inputs_i8" in data:
                inp = data["inputs_i8"].astype(np.int8)
            elif "inputs" in data:
                inp = np.clip(np.round(data["inputs"].astype(np.float32) * 127.0), -127, 127).astype(np.int8)
            else:
                raise ValueError(f"Extra NPZ missing 'inputs_i8' / 'inputs': {npz_path}")

            if "targets_i8" in data:
                trg = data["targets_i8"].astype(np.int8)
            elif "targets" in data:
                t_f = data["targets"].astype(np.float32)
                trg = np.clip(np.round(t_f * 127.0), -127, 127).astype(np.int8)
            else:
                raise ValueError(f"Extra NPZ missing 'targets_i8' / 'targets': {npz_path}")

            if trg.ndim == 3:
                trg = trg[:, None, :, :]

            if len(chars_raw) > 0:
                if inp.ndim != 4 or inp.shape[1] < 4 or inp.shape[2:] != (self.canvas_size, self.canvas_size):
                    raise ValueError(
                        f"Extra NPZ inputs shape {inp.shape} incompatible with canvas_size={self.canvas_size} (need [N, >=4, S, S])"
                    )
                if trg.ndim != 4 or trg.shape[1] != 1 or trg.shape[2:] != (self.canvas_size, self.canvas_size):
                    raise ValueError(
                        f"Extra NPZ targets shape {trg.shape} incompatible with canvas_size={self.canvas_size} (need [N, 1, S, S])"
                    )
                if inp.shape[0] != len(chars_raw) or trg.shape[0] != len(chars_raw):
                    raise ValueError(
                        f"Extra NPZ length mismatch: chars={len(chars_raw)}, inputs={inp.shape[0]}, targets={trg.shape[0]}"
                    )

            wts = (
                data["weights"].astype(np.float32)
                if "weights" in data
                else np.ones(len(chars_raw), dtype=np.float32)
            )
            if len(wts) != len(chars_raw):
                raise ValueError(f"Extra NPZ weights length ({len(wts)}) != chars length ({len(chars_raw)})")

        if radical_filter and ids_map:
            keep_idx = [
                i for i, ch in enumerate(chars_raw) if any(r in ids_map.get(ch, "") for r in radical_filter)
            ]
        else:
            keep_idx = list(range(len(chars_raw)))

        self.chars = [chars_raw[i] for i in keep_idx]
        self.inputs_i8 = (
            inp[keep_idx, :4] if keep_idx else np.zeros((0, 4, self.canvas_size, self.canvas_size), dtype=np.int8)
        )
        self.targets_i8 = (
            trg[keep_idx] if keep_idx else np.zeros((0, 1, self.canvas_size, self.canvas_size), dtype=np.int8)
        )
        self.conf_weights = wts[keep_idx] if keep_idx else np.zeros((0,), dtype=np.float32)

    def _load_or_build_otf(
        self,
        target_otf: Path,
        noto_sans: Path,
        *,
        noto_lang: str,
        noto_weight: Optional[int],
        cache_dir: Path,
        ids_map: Optional[Dict[str, str]],
        radical_filter: Optional[Set[str]],
        use_cache: bool,
    ) -> None:
        if not target_otf.exists():
            raise FileNotFoundError(f"Extra target OTF not found: {target_otf}")

        cache_dir.mkdir(parents=True, exist_ok=True)
        w_tag = f"w{noto_weight}" if noto_weight is not None else "wstatic"
        f_tag = f"rf{len(radical_filter)}_{short_set_hash(radical_filter)}" if radical_filter else "rfall"
        tag = f"v46_extra_{target_otf.stem}_{noto_sans.stem}_{noto_lang}_{w_tag}_{f_tag}_s{self.canvas_size}"
        in_p = cache_dir / f"inputs_{tag}.npy"
        tg_p = cache_dir / f"targets_{tag}.npy"
        meta_p = cache_dir / f"meta_{tag}.json"
        expected_rf = sorted(radical_filter) if radical_filter else None

        if use_cache and in_p.exists() and tg_p.exists() and meta_p.exists():
            try:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                if (
                    meta.get("radical_filter") == expected_rf
                    and meta.get("noto_weight") == noto_weight
                    and meta.get("canvas_size") == self.canvas_size
                ):
                    inp = np.load(in_p)
                    trg = np.load(tg_p)
                    chars = list(meta["chars"])
                    if len(chars) == len(inp) == len(trg):
                        self.inputs_i8 = inp
                        self.targets_i8 = trg
                        self.chars = chars
                        self.conf_weights = np.ones(len(self.chars), dtype=np.float32)
                        return
            except Exception:
                pass

        with SkipProOutlineExtractor(target_otf) as ext:
            all_cjk = sorted(chr(cp) for cp in ext.cmap if 0x4E00 <= cp <= 0x9FFF)

        target_chars = (
            [c for c in all_cjk if any(r in ids_map.get(c, "") for r in radical_filter)]
            if (radical_filter and ids_map)
            else all_cjk
        )

        n = len(target_chars)
        inputs_i8 = np.empty((n, 4, self.canvas_size, self.canvas_size), dtype=np.int8)
        targets_i8 = np.empty((n, 1, self.canvas_size, self.canvas_size), dtype=np.int8)
        ttc_idx = 0 if noto_lang == "ja" else find_sc_ttc_index(noto_sans)
        trunc_px = self.trunc_px
        padding = self.padding
        tls = threading.local()
        opened_tg: List[SkipProOutlineExtractor] = []
        opened_lock = threading.Lock()

        def _worker(item: Tuple[int, str]) -> Tuple[int, np.ndarray, np.ndarray]:
            i, ch = item
            if not hasattr(tls, "sn"):
                tls.sn = HBOutlineExtractor(noto_sans, ttc_index=ttc_idx, weight=noto_weight)
                tg_ext = SkipProOutlineExtractor(target_otf)
                tls.tg = tg_ext
                with opened_lock:
                    opened_tg.append(tg_ext)

            c_ref = tls.sn.get_gid_and_cmds(ch, noto_lang)[1]
            sl, dtu, c2, s2 = build_deskinned_channels(
                c_ref, canvas_size=self.canvas_size, padding=padding, trunc_px=trunc_px
            )
            x_f = pack_input_tensor(
                sl,
                dtu,
                c2,
                s2,
                uniform_half_width_u=40.0,
                canvas_size=self.canvas_size,
                padding=padding,
                trunc_px=trunc_px,
            )
            c_tg = tls.tg.get_cmds(ch)
            if not c_tg:
                y_f = np.full((1, self.canvas_size, self.canvas_size), -1.0, dtype=np.float32)
            else:
                m_tg = rasterize_cmds(c_tg, canvas_size=self.canvas_size * 2, padding=padding)
                y_f = mask_to_normalized_sdf(m_tg, self.canvas_size, trunc_px=trunc_px)[None, :, :]
            return (
                i,
                np.clip(np.round(x_f * 127.0), -127, 127).astype(np.int8),
                np.clip(np.round(y_f * 127.0), -127, 127).astype(np.int8),
            )

        workers = min(10, max(4, os.cpu_count() or 8))
        try:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                for i, xi, yi in tqdm(
                    ex.map(_worker, enumerate(target_chars)),
                    total=n,
                    desc="Extra Cache",
                    mininterval=5.0,
                ):
                    inputs_i8[i] = xi
                    targets_i8[i] = yi
        finally:
            for tg_ext in opened_tg:
                tg_ext.close()

        _save_npy_atomic(in_p, inputs_i8)
        _save_npy_atomic(tg_p, targets_i8)
        meta = {
            "target_otf": target_otf.name,
            "noto_sans": noto_sans.name,
            "noto_lang": noto_lang,
            "noto_weight": noto_weight,
            "radical_filter": expected_rf,
            "n_chars": n,
            "canvas_size": self.canvas_size,
            "padding": padding,
            "trunc_px": trunc_px,
            "chars": target_chars,
        }
        write_json_atomic(meta_p, meta)
        self.chars = target_chars
        self.inputs_i8 = inputs_i8
        self.targets_i8 = targets_i8
        self.conf_weights = np.ones(n, dtype=np.float32)


class DualGlyphDataset(Dataset):
    """Unified dual-source dataset combining primary SkipPro + optional extended dataset."""

    def __init__(
        self,
        primary_chars: List[str],
        primary_inputs_i8: np.ndarray,
        primary_targets_i8: np.ndarray,
        *,
        extra_chars: Optional[List[str]] = None,
        extra_inputs_i8: Optional[np.ndarray] = None,
        extra_targets_i8: Optional[np.ndarray] = None,
        extra_conf_weights: Optional[np.ndarray] = None,
        extra_loss_weight: float = 0.85,
        ids_map: Optional[Dict[str, str]] = None,
        use_radical_mask: bool = False,
        in_channels: Optional[int] = None,
        canvas_size: int = 256,
        padding: float = 96.0,
        trunc_px: Optional[float] = None,
        augment: bool = True,
    ) -> None:
        self.canvas_size = canvas_size
        self.padding = float(padding)
        self.trunc_px = float(trunc_px) if trunc_px is not None else 16.0 * (canvas_size / 256.0)
        self.augment = augment
        self.in_channels = int(in_channels) if in_channels is not None else (5 if use_radical_mask else 4)
        self.use_radical_mask = use_radical_mask or (self.in_channels >= 5)
        self.ids_map = ids_map or {}

        self.primary_chars = list(primary_chars)
        self.primary_in = primary_inputs_i8
        self.primary_tg = primary_targets_i8
        self.n_primary = len(self.primary_chars)

        if extra_chars and extra_inputs_i8 is not None and extra_targets_i8 is not None and len(extra_chars) > 0:
            self.extra_chars = list(extra_chars)
            self.extra_in = extra_inputs_i8
            self.extra_tg = extra_targets_i8
            if extra_conf_weights is not None and len(extra_conf_weights) == len(self.extra_chars):
                self.extra_w = extra_conf_weights.astype(np.float32) * float(extra_loss_weight)
            else:
                self.extra_w = np.full(len(self.extra_chars), float(extra_loss_weight), dtype=np.float32)
        else:
            self.extra_chars = []
            self.extra_in = np.zeros((0, 4, canvas_size, canvas_size), dtype=np.int8)
            self.extra_tg = np.zeros((0, 1, canvas_size, canvas_size), dtype=np.int8)
            self.extra_w = np.zeros((0,), dtype=np.float32)
        self.n_extra = len(self.extra_chars)

        self.chars = self.primary_chars + self.extra_chars
        self.source_ids = [0] * self.n_primary + [1] * self.n_extra

    def __len__(self) -> int:
        return self.n_primary + self.n_extra

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, float, int]:
        if idx < self.n_primary:
            ch = self.primary_chars[idx]
            x = torch.from_numpy(self.primary_in[idx]).float().mul_(1.0 / 127.0)
            y = torch.from_numpy(self.primary_tg[idx]).float().mul_(1.0 / 127.0)
            sw = 1.0
            src_id = 0
        else:
            j = idx - self.n_primary
            ch = self.extra_chars[j]
            x = torch.from_numpy(self.extra_in[j]).float().mul_(1.0 / 127.0)
            y = torch.from_numpy(self.extra_tg[j]).float().mul_(1.0 / 127.0)
            sw = float(self.extra_w[j])
            src_id = 1

        if self.in_channels >= 5:
            cond = build_conditioning_channels(
                ch, self.ids_map, self.canvas_size, in_channels=self.in_channels
            )
            if cond is not None:
                cond_t = torch.from_numpy(cond)
                if cond_t.ndim == 2:
                    cond_t = cond_t.unsqueeze(0)
                x = torch.cat([x, cond_t], dim=0)

        if not self.augment:
            return x, y, ch, sw, src_id

        dw = _rand_uniform(-0.08, 0.10)
        x[0] = torch.clamp(x[0] + dw, -1.0, 1.0)

        upem_per_px = (1000.0 + 2.0 * self.padding) / float(self.canvas_size)
        trunc_u = self.trunc_px * upem_per_px
        r_u_new = _rand_uniform(32.0, 48.0)
        x[1] = torch.clamp(x[1] + (r_u_new - 40.0) / trunc_u, -1.0, 1.0)

        if _rand_unit() < 0.5:
            angle = _rand_uniform(-2.0, 2.0)
            x_sdf = _rotate_tensor(x[0:2], angle, fill=-1.0)
            x_ori = _rotate_tensor(x[2:4], angle, fill=0.0)
            rad2 = float(np.deg2rad(-2.0 * angle))
            c2a, s2a = float(np.cos(rad2)), float(np.sin(rad2))
            ori_c = x_ori[0] * c2a - x_ori[1] * s2a
            ori_s = x_ori[0] * s2a + x_ori[1] * c2a
            parts = [x_sdf, torch.stack([ori_c, ori_s], dim=0)]
            if x.size(0) > 4:
                parts.append(_rotate_tensor(x[4:], angle, fill=0.0))
            x = torch.cat(parts, dim=0)
            y = _rotate_tensor(y, angle, fill=-1.0)

        if _rand_unit() < 0.5:
            s = _rand_uniform(0.95, 1.05)
            x_sdf = _scale_tensor(x[0:2], s, fill=-1.0)
            x_ori = _scale_tensor(x[2:4], s, fill=0.0)
            parts = [x_sdf, x_ori]
            if x.size(0) > 4:
                parts.append(_scale_tensor(x[4:], s, fill=0.0))
            x = torch.cat(parts, dim=0)
            y = _scale_tensor(y, s, fill=-1.0)

        return x, y, ch, sw, src_id


def build_stratified_weights(
    dataset: DualGlyphDataset,
    ids_map: Dict[str, str],
    *,
    radical_boost: float = 3.0,
    extra_sample_boost: float = 3.5,
    extra_mix_ratio: Optional[float] = None,
) -> List[float]:
    """Build per-sample weights for `WeightedRandomSampler`."""
    primary_w: List[float] = []
    for ch in dataset.primary_chars:
        seq = ids_map.get(ch, "")
        grp = classify_ids_radical_group(ch, ids_map)
        is_boosted = (
            (ch in OVERSAMPLE_CHARS)
            or (grp in ("si_radical", "yan_radical", "jin_radical", "shi_radical", "simp_other", "has_zi"))
            or (seq.startswith("⿰") and "子" in seq)
        )
        primary_w.append(float(radical_boost) if is_boosted else 1.0)

    if dataset.n_extra == 0:
        return primary_w

    if extra_mix_ratio is not None and 0.0 < extra_mix_ratio < 0.9:
        sum_p = float(sum(primary_w))
        target_extra_sum = sum_p * (extra_mix_ratio / (1.0 - extra_mix_ratio))
        eff_extra_w = target_extra_sum / max(dataset.n_extra, 1)
    else:
        eff_extra_w = float(extra_sample_boost)

    return primary_w + [eff_extra_w] * dataset.n_extra


def create_dataloaders(
    skip_otf: Path,
    noto_sans: Path,
    cache_dir: Path,
    *,
    noto_weight: Optional[int] = None,
    ids_path: Optional[Path] = None,
    canvas_size: int = 256,
    batch_size: int = 16,
    num_workers: int = 4,
    val_target_size: int = 200,
    use_radical_mask: bool = False,
    in_channels: Optional[int] = None,
    radical_boost: float = 3.0,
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
) -> Tuple[
    DualGlyphDataset,
    DataLoader,
    DualGlyphDataset,
    DataLoader,
    Optional[DataLoader],
    Dict[str, str],
]:
    """Create train/val DataLoaders (plus optional `val_extra_loader`)."""
    ids_map: Dict[str, str] = parse_cjkvi_ids(ids_path) if (ids_path and ids_path.exists()) else {}

    with SkipProOutlineExtractor(skip_otf) as skip_ext:
        all_skip_cjk = sorted(chr(cp) for cp in skip_ext.cmap if 0x4E00 <= cp <= 0x9FFF)
    holdout = build_stratified_holdout(
        all_skip_cjk, ids_map, target_size=val_target_size, base_holdout=UNIFIED_HOLDOUT_28
    )

    font_stem = Path(noto_sans).stem.replace(" ", "_")
    w_tag = f"w{noto_weight}" if noto_weight is not None else "wstatic"
    sorted_holdout = sorted(holdout)
    primary_cache_dir = Path(cache_dir)
    for split_chk in ("train", "val"):
        legacy_meta = (
            primary_cache_dir / f"meta_v45_{font_stem}_{w_tag}_{split_chk}_h{len(holdout)}_s{canvas_size}.json"
        )
        if legacy_meta.exists():
            m_info = json.loads(legacy_meta.read_text(encoding="utf-8"))
            if m_info.get("holdout") != sorted_holdout:
                primary_cache_dir = Path(cache_dir) / f"holdout_{short_set_hash(holdout)}"
                break

    trunc_px = 16.0 * (canvas_size / 256.0)
    pin_mem = torch.cuda.is_available()

    primary_train = FullGlyphDataset(
        skip_otf,
        noto_sans,
        primary_cache_dir,
        noto_weight=noto_weight,
        canvas_size=canvas_size,
        trunc_px=trunc_px,
        holdout_chars=holdout,
        split="train",
        augment=False,
    )
    primary_val = FullGlyphDataset(
        skip_otf,
        noto_sans,
        primary_cache_dir,
        noto_weight=noto_weight,
        canvas_size=canvas_size,
        trunc_px=trunc_px,
        holdout_chars=holdout,
        split="val",
        augment=False,
    )

    ex_tr_chars: List[str] = []
    ex_tr_in: Optional[np.ndarray] = None
    ex_tr_tg: Optional[np.ndarray] = None
    ex_tr_w: Optional[np.ndarray] = None
    val_extra_loader: Optional[DataLoader] = None

    if extra_target_otf is not None or extra_npz is not None:
        extra_raw = ExtraRadicalDataset(
            extra_target_otf=extra_target_otf,
            extra_npz=extra_npz,
            noto_sans=extra_noto_sans or noto_sans,
            noto_lang=extra_noto_lang,
            noto_weight=extra_noto_weight if extra_noto_weight is not None else noto_weight,
            cache_dir=cache_dir,
            ids_map=ids_map,
            radical_filter=extra_radicals,
            canvas_size=canvas_size,
        )
        n_ex = len(extra_raw.chars)
        if n_ex > 0:
            val_idx: List[int] = []
            tr_idx: List[int] = []
            stride = max(2, int(round(1.0 / max(extra_val_ratio, 1e-3)))) if extra_val_ratio > 0 else 0
            for i, ch in enumerate(extra_raw.chars):
                if ch in holdout or (stride > 0 and n_ex >= 20 and (i % stride == 0)):
                    val_idx.append(i)
                else:
                    tr_idx.append(i)

            ex_tr_chars = [extra_raw.chars[i] for i in tr_idx]
            ex_tr_in = extra_raw.inputs_i8[tr_idx]
            ex_tr_tg = extra_raw.targets_i8[tr_idx]
            ex_tr_w = extra_raw.conf_weights[tr_idx]

            if val_idx:
                val_extra_ds = DualGlyphDataset(
                    primary_chars=[],
                    primary_inputs_i8=np.zeros((0, 4, canvas_size, canvas_size), dtype=np.int8),
                    primary_targets_i8=np.zeros((0, 1, canvas_size, canvas_size), dtype=np.int8),
                    extra_chars=[extra_raw.chars[i] for i in val_idx],
                    extra_inputs_i8=extra_raw.inputs_i8[val_idx],
                    extra_targets_i8=extra_raw.targets_i8[val_idx],
                    extra_conf_weights=extra_raw.conf_weights[val_idx],
                    extra_loss_weight=1.0,
                    ids_map=ids_map,
                    use_radical_mask=use_radical_mask,
                    in_channels=in_channels,
                    canvas_size=canvas_size,
                    augment=False,
                )
                val_extra_loader = DataLoader(
                    val_extra_ds,
                    batch_size=min(batch_size, max(len(val_extra_ds), 1)),
                    shuffle=False,
                    num_workers=0,
                    pin_memory=pin_mem,
                )

    train_ds = DualGlyphDataset(
        primary_train.chars,
        primary_train.inputs_i8,
        primary_train.targets_i8,
        extra_chars=ex_tr_chars,
        extra_inputs_i8=ex_tr_in,
        extra_targets_i8=ex_tr_tg,
        extra_conf_weights=ex_tr_w,
        extra_loss_weight=extra_loss_weight,
        ids_map=ids_map,
        use_radical_mask=use_radical_mask,
        in_channels=in_channels,
        canvas_size=canvas_size,
        trunc_px=trunc_px,
        augment=True,
    )
    val_ds = DualGlyphDataset(
        primary_val.chars,
        primary_val.inputs_i8,
        primary_val.targets_i8,
        ids_map=ids_map,
        use_radical_mask=use_radical_mask,
        in_channels=in_channels,
        canvas_size=canvas_size,
        trunc_px=trunc_px,
        augment=False,
    )

    if len(train_ds) == 0:
        raise ValueError("Training dataset is empty after holdout split.")

    weights = build_stratified_weights(
        train_ds,
        ids_map,
        radical_boost=radical_boost,
        extra_sample_boost=extra_sample_boost,
        extra_mix_ratio=extra_mix_ratio,
    )
    sampler = WeightedRandomSampler(weights, num_samples=len(train_ds), replacement=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=min(batch_size, len(train_ds)),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_mem,
        drop_last=(len(train_ds) >= batch_size),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=min(batch_size, max(len(val_ds), 1)),
        shuffle=False,
        num_workers=0,
        pin_memory=pin_mem,
    )
    return train_ds, train_loader, val_ds, val_loader, val_extra_loader, ids_map
