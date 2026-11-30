#!/usr/bin/env python3
"""
v4.7 一键重新训练启动脚本：把 `manual_review/CnS-Font-Human-sample.otf`
当作“简化偏旁 / 异体参考库”，扩充进 v4.6 的双数据集训练后继续训练。

背景（见 审计v46_进度.md R6 / v46_run_report.md §3）:
  - v4.6 的 primary 数据集是 `Noto Sans JP -> FOT-SkipPro-B`，目标域里
    纟/讠/钅/饣 等简化偏旁是零样本；此前的 `--extra_npz` 伪标签来自模型抽卡，
    属于“自蒸馏”，仍可能把错误形态固化下来。
  - 本脚本把人工确认过的 `CnS-Font-Human-sample.otf` 作为权威参考（target 侧），
    配 `Noto Sans CJK SC (zh-Hans)` 参考输入（input 侧），生成
    `datasets/<tag>_human_radicals.npz`，再与既有伪标签 NPZ 合并（人类样本优先，
    权重 1.0；伪标签保留，权重 x0.85），最后调用 `scripts/v46_train.py` 续训。

样本库实测（2026-11-28）:
  - cmap 116 项 = 81 个 CJK 汉字 + 34 个康熙部首码位 + 1 个扩展 B 码位；
    34 个部首码位全部是 81 个 CJK 字形的**同形别名**（共享同一 glyph），
    因此不会因为 `dataset_v46` 只筛选 U+4E00..U+9FFF 而丢失任何字形。
  - 81 个 CJK 中 61 个不在 `FOT-SkipPro-B.OTF`（真实缺字域），20 个在 SkipPro
    中但 19 个轮廓与 SkipPro 不同（人工改写 / 陆标异形），适合作为 target。

常用命令:
  # 1) 只看计划，不建库、不训练（无需 torch/CUDA）
  python scripts/v47_train_human_sample.py --dry_run

  # 2) 只构建参考库 NPZ + 审计报告（可在训练机上先跑）
  python scripts/v47_train_human_sample.py --prepare_only

  # 3) 构建参考库并续训到 v47（自动检测 v46 -> v45 权重）
  python scripts/v47_train_human_sample.py

  # 4) 没有权重时从零训练
  python scripts/v47_train_human_sample.py --from_scratch

  # 5) 训练完顺便生成 v47 全量字体
  python scripts/v47_train_human_sample.py --build

  # 6) 已有训练机（如 llm24g / 192.168.0.144）上指定 Noto 字体
  python scripts/v47_train_human_sample.py \
      --noto_sans /usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc

训练机准备（若训练机不是本机）:
  scp manual_review/CnS-Font-Human-sample.otf <host>:~/cns_font/manual_review/
  scp scripts/v47_train_human_sample.py <host>:~/cns_font/scripts/
  # 训练机上还需 data_v2/ids.txt 与（可选）datasets/v46_pseudo_radicals.npz

说明:
  - 训练入口仍是 `scripts/v46_train.py`（v4.6 架构：5 通道 radical-mask +
    32x32 local attention + uncertainty head），本脚本只负责数据、配置、血缘与流水线。
  - 建库时会先对 target 做 `ensure_cff_winding`：人类样本混合了 TrueType/CFF 绕向
    （例如「马」的外轮廓为 CW），直接按 CFF 绕向栅格化会丢掉外轮廓、只剩一根横线。
  - 可用 `--exclude_chars 户` 等排除样本中确认有问题的字；`--exclude_chars` 会进入
    缓存签名，改变排除列表会触发重建。
  - Windows 默认 `--num_workers 0 --batch_size 8`：DataLoader 的 spawn 会为每个
    worker 复制约 2.5 GB 的主缓存，`num_workers>0` 很容易内存爆掉并让训练在
    Stage 1 静默死掉；`--log_every`（默认 25）会打印 step 级进度，避免误判 GPU 卡住。
  - 所有阈值/权重都平铺成 CLI 参数，便于复现；完整配置与哈希写入
    `outputs/<tag>_train_launch.json`，逐字审计写入
    `outputs/<tag>_human_radicals_audit.json`。
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TRAIN_SCRIPT = ROOT / "scripts" / "v46_train.py"
BUILD_SCRIPT = ROOT / "scripts" / "v46_build_tg8105.py"
DEFAULT_SAMPLE_OTF = "manual_review/CnS-Font-Human-sample.otf"
DEFAULT_SKIP_OTF = "FOT-SkipPro-B.OTF"
DEFAULT_IDS_PATH = "data_v2/ids.txt"
DEFAULT_TG_DIR = "data_v2/tg8105"
DEFAULT_POLICY_TSV = "data_v3/variant_policy.tsv"
IDS_URL = "https://raw.githubusercontent.com/cjkvi/cjkvi-ids/master/ids.txt"
SIGNATURE_VERSION = 1

# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------


def _setup_stdout() -> None:
    """尽量把控制台切到 UTF-8，避免 Windows 管道下 GBK 编码报错。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass


def _log(msg: str = "") -> None:
    print(msg if not msg else f"[v47-Launch] {msg}", flush=True)


def _warn(msg: str) -> None:
    print(f"[v47-Launch][WARN] {msg}", flush=True)


def _resolve(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path.resolve()


def _rel_display(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT))
    except Exception:
        return str(path)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _fmt_count(chars: Sequence[str], limit: int = 120) -> str:
    text = "".join(chars)
    return text if len(text) <= limit else text[:limit] + f"...(+{len(text) - limit})"


def _shell_join(cmd: Sequence[Any]) -> str:
    return shlex.join([str(x) for x in cmd])


def _parse_noto_weight(raw: str | int | None) -> Optional[int]:
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in ("", "none", "null", "static", "off"):
        return None
    try:
        return int(text)
    except ValueError as exc:
        raise SystemExit(f"--noto_weight 必须是整数或 'none'，收到: {raw!r}") from exc


# ---------------------------------------------------------------------------
# 样本 OTF 检查（只依赖 fontTools）
# ---------------------------------------------------------------------------


def inspect_sample_otf(path: Path) -> Dict[str, Any]:
    """读取 cmap / 字形数 / 部首别名 / 空轮廓，供预检与审计。"""
    from fontTools.pens.recordingPen import RecordingPen
    from fontTools.ttLib import TTFont

    if not path.exists():
        raise SystemExit(f"样本参考库不存在: {path}")

    font = TTFont(str(path), lazy=True)
    try:
        cmap: Dict[int, str] = dict(font.getBestCmap() or {})
        glyph_set = font.getGlyphSet()
        glyph_order = list(font.getGlyphOrder())
        head = font["head"]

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

        # 发现“多个 CJK 码位共用同一 glyph”的情况
        glyph_dup: Dict[str, List[str]] = {}
        for ch in groups["cjk"]:
            glyph_dup.setdefault(cmap[ord(ch)], []).append(ch)
        duplicate_cjk = [ch for chars in glyph_dup.values() if len(chars) > 1 for ch in chars]

        upem = int(head.unitsPerEm)
        return {
            "path": str(path),
            "rel": _rel_display(path),
            "sha256": _sha256(path),
            "size": path.stat().st_size,
            "upem": upem,
            "n_cmap": len(cmap),
            "n_glyphs": len(glyph_order),
            "cjk": groups["cjk"],
            "cjk_set": set(groups["cjk"]),
            "radicals": groups["radical"],
            "radical_alias": radical_alias,
            "radical_unique": radical_unique,
            "compat": groups["compat"],
            "ext_a": groups["ext_a"],
            "ext_b": groups["ext_b"],
            "other": groups["other"],
            "empty_glyphs": empty_glyphs,
            "duplicate_cjk": duplicate_cjk,
            "head": {
                "unitsPerEm": upem,
                "xMin": getattr(head, "xMin", None),
                "yMin": getattr(head, "yMin", None),
                "xMax": getattr(head, "xMax", None),
                "yMax": getattr(head, "yMax", None),
            },
        }
    finally:
        font.close()


def print_sample_summary(info: Dict[str, Any]) -> None:
    _log("样本参考库检查:")
    _log(f"  文件     {info['rel']}  ({info['size'] / 1024:.1f} KB, SHA256 {info['sha256'][:16]}…)")
    _log(
        f"  cmap     {info['n_cmap']} 项 -> CJK {len(info['cjk'])} | 康熙部首 {len(info['radicals'])} | "
        f"兼容区 {len(info['compat'])} | 扩展A/B {len(info['ext_a']) + len(info['ext_b'])} | 其他 {len(info['other'])}"
    )
    _log(f"  字形     {info['n_glyphs']} 个（含 .notdef），UPEM {info['upem']}，空轮廓 {len(info['empty_glyphs'])}")
    if info["radicals"]:
        pairs = " ".join(f"{k}->{v}" for k, v in list(info["radical_alias"].items())[:12])
        _log(
            f"  部首别名 {len(info['radical_alias'])}/{len(info['radicals'])} 可解析为已有 CJK 字形"
            + (f"（{pairs} …）" if pairs else "")
        )
    if info["radical_unique"]:
        _warn(
            "以下部首码位没有对应 CJK 字形，v46 extra loader 只取 U+4E00..U+9FFF，"
            f"它们不会入库: {_fmt_count(info['radical_unique'])}"
        )
    if info["other"]:
        _log("  其他码位 " + " ".join(f"U+{ord(c):04X}" for c in info["other"]))
    if info["compat"]:
        _log("  兼容区码位 " + " ".join(f"U+{ord(c):04X}" for c in info["compat"]))
    if info["duplicate_cjk"]:
        _warn(f"多个 CJK 码位共享同一 glyph: {_fmt_count(info['duplicate_cjk'])}")
    if info["empty_glyphs"]:
        _warn(f"以下 CJK 字形为空轮廓，将跳过: {_fmt_count(info['empty_glyphs'])}")
    if info["upem"] != 1000:
        raise SystemExit(
            f"样本 UPEM={info['upem']}，而 v4.x 管线固定按 1000 UPEM 栅格化。"
            "请先在 FontCreator/FontForge 中缩放到 1000 UPEM 再训练。"
        )


# ---------------------------------------------------------------------------
# Noto / IDS / TG-8105 预检
# ---------------------------------------------------------------------------


def _font_family_name(path: Path, index: int = 0) -> str:
    try:
        from fontTools.ttLib import TTFont

        font = TTFont(str(path), fontNumber=index, lazy=True)
        try:
            return font["name"].getDebugName(4) or ""
        finally:
            font.close()
    except Exception:
        return ""


def resolve_noto_sans(raw: Optional[str]) -> Path:
    """按 CLI -> CNS_NOTO_SANS -> 常见安装路径 的顺序找 Noto CJK。"""
    if raw:
        path = _resolve(raw)
        if path.is_dir():
            for pattern in ("*CJK*.ttc", "*CJK*.otf", "*CJK*VF*.ttc"):
                hits = sorted(path.glob(pattern))
                if hits:
                    return hits[0].resolve()
            raise SystemExit(f"--noto_sans 是目录，但未找到 *CJK*.ttc/*.otf: {path}")
        if not path.exists():
            raise SystemExit(f"--noto_sans 不存在: {path}")
        return path

    candidates: List[Path] = []
    env = os.environ.get("CNS_NOTO_SANS", "").strip()
    if env:
        candidates.append(Path(env).expanduser())
    candidates += [
        ROOT / "NotoSansCJK-Regular.ttc",
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-VF.ttc"),
        Path("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/local/share/fonts/NotoSansCJK-Regular.ttc"),
        Path("C:/Windows/Fonts/NotoSansCJK-Regular.ttc"),
        Path(
            "C:/Program Files/Android/Android Studio1/plugins/design-tools/resources/"
            "layoutlib/data/fonts/NotoSansCJK-Regular.ttc"
        ),
        Path.home() / ".local/share/fonts/NotoSansCJK-Regular.ttc",
    ]
    android_root = Path("C:/Program Files/Android")
    if android_root.exists():
        for studio in sorted(android_root.glob("Android Studio*")):
            candidates.append(
                studio
                / "plugins/design-tools/resources/layoutlib/data/fonts/NotoSansCJK-Regular.ttc"
            )
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise SystemExit(
        "找不到 Noto Sans CJK 字体。请显式传 --noto_sans <NotoSansCJK-Regular.ttc>，"
        "或设置环境变量 CNS_NOTO_SANS。"
    )


def find_sc_index(noto: Path) -> Tuple[int, int, str]:
    """返回 (SC 在 TTC 中的索引, TTC 子字体数, 家族名)。单 OTF 返回 (0, 1, name)。"""
    from fontTools.ttLib import TTCollection

    try:
        collection = TTCollection(str(noto), lazy=True)
    except Exception:
        return 0, 1, _font_family_name(noto, 0)

    try:
        names: List[str] = []
        for font in collection.fonts:
            try:
                names.append(font["name"].getDebugName(4) or "")
            except Exception:
                names.append("")
        count = len(collection.fonts)
    finally:
        try:
            collection.close()
        except Exception:
            pass

    sc_index = next(
        (i for i, name in enumerate(names) if (" SC" in name) or ("Simplified" in name)),
        2 if count > 2 else 0,
    )
    sc_index = max(0, min(sc_index, count - 1))
    return sc_index, count, names[sc_index] if names else ""


def noto_coverage(noto: Path, sc_index: int, chars: Sequence[str]) -> Tuple[List[str], int]:
    from fontTools.ttLib import TTFont

    font = TTFont(str(noto), fontNumber=sc_index, lazy=True)
    try:
        cmap = font.getBestCmap() or {}
        missing = [c for c in chars if ord(c) not in cmap]
        return missing, len(cmap)
    finally:
        font.close()


def load_tg_levels(tg_dir: Path) -> Dict[str, int]:
    levels: Dict[str, int] = {}
    for level in (1, 2, 3):
        path = tg_dir / f"level-{level}.txt"
        if not path.exists():
            continue
        for ch in path.read_text(encoding="utf-8"):
            if ch.isspace() or ch == "\ufeff":
                continue
            levels[ch] = level
    return levels


def skip_cmap(skip_otf: Path) -> Set[str]:
    from fontTools.ttLib import TTFont

    font = TTFont(str(skip_otf), lazy=True)
    try:
        cmap = font.getBestCmap() or {}
        return {chr(cp) for cp in cmap if 0x4E00 <= cp <= 0x9FFF}
    finally:
        font.close()


def ensure_ids(path: Path, *, download: bool, allow_missing: bool) -> bool:
    if path.exists() and path.stat().st_size > 500_000:
        _log(f"IDS 表: {_rel_display(path)} ({path.stat().st_size:,} B)")
        return True

    if download:
        _log(f"IDS 表缺失，尝试下载 {IDS_URL} …")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(IDS_URL, timeout=30) as resp, path.open("wb") as fh:
                shutil.copyfileobj(resp, fh)
        except Exception as exc:
            _warn(f"IDS 下载失败: {exc}")
    if path.exists() and path.stat().st_size > 500_000:
        _log(f"IDS 表: {_rel_display(path)} ({path.stat().st_size:,} B)")
        return True

    if allow_missing:
        _warn(
            "缺少 data_v2/ids.txt：radical-mask 第 5 通道将全为 0，"
            "分层验证/偏旁过滤也会退化，训练质量会受影响。"
        )
        return False
    raise SystemExit(
        f"缺少 IDS 表: {path}（需要 >500KB）。请联网重跑以自动下载，"
        "或设置 --ids_path，或显式传 --allow_missing_ids 继续。"
    )


# ---------------------------------------------------------------------------
# 权重检查
# ---------------------------------------------------------------------------

_REQUIRED_MODULES: Tuple[Tuple[str, str], ...] = (
    ("numpy", "numpy"),
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("cv2", "opencv-python-headless"),
    ("scipy", "scipy"),
    ("skimage", "scikit-image"),
    ("uharfbuzz", "uharfbuzz"),
    ("pathops", "skia-pathops"),
    ("shapely", "shapely"),
    ("PIL", "Pillow"),
    ("fontTools", "fonttools"),
    ("tqdm", "tqdm"),
)


def check_deps(*, require_torchvision: bool = True) -> None:
    missing: List[str] = []
    for module, package in _REQUIRED_MODULES:
        if not require_torchvision and module == "torchvision":
            continue
        if importlib.util.find_spec(module) is None:
            missing.append(package)
    if missing:
        raise SystemExit(
            "缺少训练依赖: " + ", ".join(sorted(set(missing)))
            + "\n请先执行: pip install -r requirements.txt"
        )


def check_cuda(allow_cpu: bool) -> Dict[str, Any]:
    import torch

    info: Dict[str, Any] = {"torch": torch.__version__, "cuda": torch.cuda.is_available()}
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["vram_gb"] = round(props.total_memory / (1024**3), 1)
        _log(f"设备: CUDA {info['gpu']} ({info['vram_gb']} GB), torch {torch.__version__}")
        return info

    if not allow_cpu:
        raise SystemExit(
            "未检测到可用 CUDA。本机训练 36M 模型会非常慢；\n"
            "  - 如在 Windows 本机，请把样本与脚本同步到训练机后运行:\n"
            "      scp manual_review/CnS-Font-Human-sample.otf <host>:~/cns_font/manual_review/\n"
            "      scp scripts/v47_train_human_sample.py <host>:~/cns_font/scripts/\n"
            "  - 仅想构建参考库: 加 --prepare_only；\n"
            "  - 确认要在 CPU 上硬训: 加 --allow_cpu。"
        )
    _warn("未检测到 CUDA，将使用 CPU 训练（36M 参数，预计极慢）。")
    info["gpu"] = "CPU"
    return info


def inspect_checkpoint(path: Path) -> Dict[str, Any]:
    import torch

    state = torch.load(str(path), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    if not isinstance(state, dict):
        raise SystemExit(f"权重格式无法识别（不是 state_dict）: {path}")

    stem_key = next((k for k in state if k.endswith("stem.0.net.0.weight")), None)
    if stem_key is None:
        raise SystemExit(f"权重缺少 stem.0.net.0.weight，非 v4.5/v4.6 架构: {path}")

    d_model = None
    if "patch_conv.weight" in state:
        d_model = int(state["patch_conv.weight"].shape[0])
    n_layers = 0
    for key in state:
        match = re.match(r"transformer\.layers\.(\d+)\.", key)
        if match:
            n_layers = max(n_layers, int(match.group(1)) + 1)

    n_params = int(sum(v.numel() for v in state.values() if hasattr(v, "numel")))
    return {
        "path": str(path),
        "rel": _rel_display(path),
        "sha256": _sha256(path),
        "size": path.stat().st_size,
        "in_channels": int(state[stem_key].shape[1]),
        "has_local_attn_32": any(k.startswith("local_attn_32.") for k in state),
        "has_uncertainty_head": any(k.startswith("uncertainty_head.") for k in state),
        "d_model": d_model,
        "n_transformer_layers": n_layers or None,
        "n_params": n_params,
    }


def guess_checkpoint_info(path: Path) -> Dict[str, Any]:
    """torch 不可用时的 dry-run 兜底推断（仅按文件名）。"""
    name = path.name.lower()
    in_ch = 4 if any(tag in name for tag in ("v41", "v42", "v43", "v44", "v45")) else 5
    return {
        "path": str(path),
        "rel": _rel_display(path),
        "in_channels": in_ch,
        "has_local_attn_32": None,
        "has_uncertainty_head": None,
        "d_model": None,
        "n_transformer_layers": None,
        "n_params": None,
        "guessed": True,
    }


def resolve_checkpoint(args: argparse.Namespace) -> Optional[Path]:
    if args.from_scratch:
        return None
    if args.resume_ckpt:
        path = _resolve(args.resume_ckpt)
        if not path.exists():
            raise SystemExit(f"--resume_ckpt 不存在: {path}")
        return path
    for rel in ("checkpoints/v46_zh_sdf_global.pt", "checkpoints/v45_zh_sdf_global.pt"):
        path = ROOT / rel
        if path.exists():
            return path
    if args.dry_run or args.prepare_only:
        _warn("未找到续训权重，仅准备数据 / 展示计划；如要训练请先放回权重或加 --from_scratch。")
        return None
    raise SystemExit(
        "未找到可续训权重（checkpoints/v46_zh_sdf_global.pt 或 checkpoints/v45_zh_sdf_global.pt）。\n"
        "  - 有远程权重时: 先 scp 回来，或用 --resume_ckpt 指定；\n"
        "  - 想从零训练: 加 --from_scratch。"
    )


# ---------------------------------------------------------------------------
# 参考库 NPZ 构建 / 合并
# ---------------------------------------------------------------------------


def _as_i8(array: Any, *, is_target: bool = False) -> Any:
    import numpy as np

    arr = np.asarray(array)
    if is_target and arr.ndim == 3:
        arr = arr[:, None, :, :]
    if arr.dtype == np.int8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return np.clip(np.round(arr.astype(np.float32) * 127.0), -127, 127).astype(np.int8)
    return np.clip(arr, -127, 127).astype(np.int8)


def merge_extra_arrays(
    *,
    human_chars: Sequence[str],
    human_inputs: Any,
    human_targets: Any,
    base_npz: Optional[Path],
    base_loss_scale: float,
    human_loss_scale: float,
    canvas_size: int,
) -> Dict[str, Any]:
    """把人类样本数组与既有伪标签 NPZ 合并；人类样本覆盖同字，权重分开缩放。"""
    import numpy as np

    chars = list(human_chars)
    inputs = _as_i8(human_inputs)
    targets = _as_i8(human_targets, is_target=True)
    weights = np.full(len(chars), float(human_loss_scale), dtype=np.float32)

    if inputs.shape[1:] != (4, canvas_size, canvas_size):
        raise SystemExit(f"人类样本 inputs 形状异常: {inputs.shape}")
    if targets.shape[1:] != (1, canvas_size, canvas_size):
        raise SystemExit(f"人类样本 targets 形状异常: {targets.shape}")
    if len(chars) != inputs.shape[0] or len(chars) != targets.shape[0]:
        raise SystemExit("人类样本 chars/inputs/targets 数量不一致。")

    info: Dict[str, Any] = {
        "n_human": len(chars),
        "n_base_input": 0,
        "n_base_kept": 0,
        "n_replaced": 0,
        "replaced": [],
        "base": None,
    }

    if base_npz is not None:
        data = np.load(str(base_npz), allow_pickle=False)
        base_chars = [str(c) for c in data["chars"].tolist()]
        base_inputs = _as_i8(data["inputs_i8"] if "inputs_i8" in data else data["inputs"])
        base_targets = _as_i8(
            data["targets_i8"] if "targets_i8" in data else data["targets"], is_target=True
        )
        if "weights" in data:
            base_weights = np.asarray(data["weights"], dtype=np.float32).reshape(-1)
        else:
            base_weights = np.ones(len(base_chars), dtype=np.float32)

        if base_inputs.shape[1:] != (4, canvas_size, canvas_size):
            raise SystemExit(f"基线 NPZ inputs 形状异常: {base_inputs.shape} ({base_npz})")
        if base_targets.shape[1:] != (1, canvas_size, canvas_size):
            raise SystemExit(f"基线 NPZ targets 形状异常: {base_targets.shape} ({base_npz})")
        if not (len(base_chars) == base_inputs.shape[0] == base_targets.shape[0] == base_weights.shape[0]):
            raise SystemExit(f"基线 NPZ chars/inputs/targets/weights 数量不一致: {base_npz}")

        human_set = set(chars)
        keep = [i for i, ch in enumerate(base_chars) if ch not in human_set]
        replaced = sorted(human_set & set(base_chars))
        info.update(
            {
                "base": _rel_display(base_npz),
                "n_base_input": len(base_chars),
                "n_base_kept": len(keep),
                "n_replaced": len(replaced),
                "replaced": replaced,
            }
        )
        chars = [base_chars[i] for i in keep] + chars
        inputs = np.concatenate([base_inputs[keep], inputs], axis=0)
        targets = np.concatenate([base_targets[keep], targets], axis=0)
        weights = np.concatenate(
            [base_weights[keep].astype(np.float32) * float(base_loss_scale),
             np.full(len(human_chars), float(human_loss_scale), dtype=np.float32)],
            axis=0,
        )

    # 去重（理论上已去重；这里防御性处理）
    seen: Set[str] = set()
    unique_idx: List[int] = []
    for i, ch in enumerate(chars):
        if ch in seen:
            continue
        seen.add(ch)
        unique_idx.append(i)
    if len(unique_idx) != len(chars):
        _warn(f"合并后存在 {len(chars) - len(unique_idx)} 个重复字，已保留首个。")
        chars = [chars[i] for i in unique_idx]
        inputs = inputs[unique_idx]
        targets = targets[unique_idx]
        weights = weights[unique_idx]

    order = sorted(range(len(chars)), key=lambda i: ord(chars[i]))
    chars = [chars[i] for i in order]
    inputs = inputs[order]
    targets = targets[order]
    weights = weights[order]

    info.update(
        {
            "chars": chars,
            "inputs_i8": inputs,
            "targets_i8": targets,
            "weights": weights,
            "n_total": len(chars),
        }
    )
    return info


def _iou_stats(values: Sequence[float]) -> Dict[str, Optional[float]]:
    import numpy as np

    if not values:
        return {"min": None, "p10": None, "median": None, "mean": None, "max": None}
    arr = np.asarray(values, dtype=np.float32)
    return {
        "min": round(float(arr.min()), 4),
        "p10": round(float(np.percentile(arr, 10)), 4),
        "median": round(float(np.median(arr)), 4),
        "mean": round(float(arr.mean()), 4),
        "max": round(float(arr.max()), 4),
    }


def build_extra_npz(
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
    force: bool,
) -> Dict[str, Any]:
    """把人类样本 OTF 栅格化成 v4.6 extra 数据集格式，并与基线 NPZ 合并。"""
    import numpy as np
    from tqdm import tqdm

    from src.sdf_utils import mask_to_normalized_sdf
    from src.v2.curve_optimizer import ensure_cff_winding
    from src.v2.hb_outlines import (
        HBOutlineExtractor,
        SkipProOutlineExtractor,
        cmds_iou,
        rasterize_cmds,
        split_cmds_into_contours,
    )
    from src.v45 import UNIFIED_HOLDOUT_28
    from src.v45.dataset_v45 import build_deskinned_channels, pack_input_tensor
    from src.v46.dataset_v46 import build_stratified_holdout_v46, classify_ids_radical_group

    if not force:
        status, meta = extra_cache_status(meta_path, out_npz, signature)
        if status:
            _log(
                f"参考库缓存命中: {_rel_display(out_npz)} "
                f"({meta.get('n_total')} 字 = 人类 {meta.get('n_human')} + 基线保留 {meta.get('n_base_kept')})"
            )
            return {"reused": True, "meta": meta, "meta_path": meta_path, "audit_path": audit_path}

    chars = list(sample_info["cjk"])
    excluded = [ch for ch in chars if ch in exclude_chars]
    if excluded:
        chars = [ch for ch in chars if ch not in exclude_chars]
        _log(f"按 --exclude_chars 排除 {len(excluded)} 字: {_fmt_count(excluded)}")
    # 与 create_v46_dataloaders 完全一致地复算 primary holdout；用于提前告知哪些人类样本
    # 会因落在 holdout 而被路由到 val_extra（不进训练）。
    holdout = build_stratified_holdout_v46(
        sorted(in_skip), ids_map, target_size=val_target_size, base_holdout=UNIFIED_HOLDOUT_28
    )
    _log(
        f"构建额外参考库: 人类样本 {len(chars)} 字 x Noto SC[ttc_index={sc_index}, "
        f"wght={noto_weight if noto_weight is not None else 'static'}] -> {_rel_display(out_npz)}"
    )

    ref = HBOutlineExtractor(str(noto), ttc_index=sc_index, weight=noto_weight)
    target = SkipProOutlineExtractor(str(sample_info["path"]))
    inputs_list: List[Any] = []
    targets_list: List[Any] = []
    used_chars: List[str] = []
    rows: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []

    try:
        for ch in tqdm(chars, desc="v47 human DB", mininterval=2.0):
            ref_cmds = ref.get_gid_and_cmds(ch, "zh-Hans")[1]
            if not ref_cmds:
                skipped.append({"char": ch, "reason": "noto_sc_missing"})
                continue
            target_cmds = target.get_cmds(ch)
            if not target_cmds:
                skipped.append({"char": ch, "reason": "sample_glyph_empty"})
                continue

            # 人类样本混合了 CFF/TrueType 绕向（例如「马」外轮廓为 CW），
            # rasterize_cmds 按 CFF 绕向填充会把外轮廓丢掉。这里先按包含深度
            # 规范化为 CFF PostScript 绕向，再栅格化 target。
            try:
                fixed_contours = ensure_cff_winding(split_cmds_into_contours(target_cmds))
                if fixed_contours:
                    target_cmds = [cmd for contour in fixed_contours for cmd in contour]
            except Exception as exc:
                _warn(f"{ch}: 轮廓绕向规范化失败，使用原始 target: {exc}")

            sdf_light, dt_skel_u, cos2t, sin2t = build_deskinned_channels(
                ref_cmds, canvas_size=canvas_size, padding=96.0, trunc_px=16.0
            )
            x_f = pack_input_tensor(
                sdf_light,
                dt_skel_u,
                cos2t,
                sin2t,
                uniform_half_width_u=40.0,
                canvas_size=canvas_size,
                padding=96.0,
                trunc_px=16.0,
            )
            mask_target = rasterize_cmds(target_cmds, canvas_size=canvas_size * 2, padding=96.0)
            if not mask_target.any():
                skipped.append({"char": ch, "reason": "empty_target_raster"})
                continue
            y_f = mask_to_normalized_sdf(mask_target, canvas_size, trunc_px=16.0)[None, :, :]

            inputs_list.append(np.clip(np.round(x_f * 127.0), -127, 127).astype(np.int8))
            targets_list.append(np.clip(np.round(y_f * 127.0), -127, 127).astype(np.int8))
            used_chars.append(ch)

            iou = float(cmds_iou(ref_cmds, target_cmds, size=96))
            group = classify_ids_radical_group(ch, ids_map) if ids_map else "other"
            rows.append(
                {
                    "char": ch,
                    "codepoint": f"U+{ord(ch):04X}",
                    "group": group,
                    "iou_vs_noto_sc": round(iou, 4),
                    "in_skip": ch in in_skip,
                    "in_primary_holdout": ch in holdout,
                    "tg_level": tg_levels.get(ch),
                    "weight": round(float(human_loss_scale), 4),
                    "source": "human_sample",
                }
            )
    finally:
        target.close()

    if not used_chars:
        raise SystemExit("人类样本没有生成任何可用训练样本（检查 Noto SC 覆盖 / 字形轮廓）。")

    human_inputs = np.stack(inputs_list, axis=0)
    human_targets = np.stack(targets_list, axis=0)
    merged = merge_extra_arrays(
        human_chars=used_chars,
        human_inputs=human_inputs,
        human_targets=human_targets,
        base_npz=base_npz,
        base_loss_scale=base_loss_scale,
        human_loss_scale=human_loss_scale,
        canvas_size=canvas_size,
    )

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        chars=np.array(merged["chars"]),
        inputs_i8=merged["inputs_i8"],
        targets_i8=merged["targets_i8"],
        weights=merged["weights"].astype(np.float32),
    )
    npz_sha = _sha256(out_npz)

    iou_stats = _iou_stats([r["iou_vs_noto_sc"] for r in rows])
    group_counts = Counter(r["group"] for r in rows)
    weights = merged["weights"]

    # 复算 v46_train 的 extra val 切分：holdout 优先，其次每 stride 个取一个
    stride = max(2, int(round(1.0 / max(extra_val_ratio, 1e-3)))) if extra_val_ratio > 0 else 0
    n_ex = int(merged["n_total"])
    val_chars = [
        ch
        for i, ch in enumerate(merged["chars"])
        if ch in holdout or (stride > 0 and n_ex >= 20 and i % stride == 0)
    ]
    val_set = set(val_chars)
    human_in_holdout = [ch for ch in used_chars if ch in holdout]
    human_in_extra_val = [ch for ch in used_chars if ch in val_set]
    if human_in_holdout:
        _warn(
            f"{len(human_in_holdout)} 个人类样本落在 primary holdout，将进入 val_extra 而不参与训练: "
            f"{_fmt_count(human_in_holdout)}"
        )
    if human_in_extra_val and not human_in_holdout:
        _log(f"  按 extra_val_ratio 抽到 val_extra 的人类样本: {_fmt_count(human_in_extra_val)}")

    meta = {
        "signature": signature,
        "signature_version": SIGNATURE_VERSION,
        "created_at": _now(),
        "tag": tag,
        "npz": _rel_display(out_npz),
        "npz_sha256": npz_sha,
        "n_total": int(merged["n_total"]),
        "n_human": int(merged["n_human"]),
        "n_base_input": int(merged["n_base_input"]),
        "n_base_kept": int(merged["n_base_kept"]),
        "n_replaced": int(merged["n_replaced"]),
        "replaced": merged["replaced"],
        "n_skipped": len(skipped),
        "skipped": skipped,
        "n_excluded": len(excluded),
        "excluded": excluded,
        "chars": merged["chars"],
        "n_extra_val": len(val_chars),
        "n_human_in_primary_holdout": len(human_in_holdout),
        "human_in_primary_holdout": human_in_holdout,
        "n_human_in_extra_val": len(human_in_extra_val),
        "human_in_extra_val": human_in_extra_val,
        "groups": dict(group_counts),
        "iou_vs_noto_sc": iou_stats,
        "weights": {
            "min": round(float(weights.min()), 4),
            "mean": round(float(weights.mean()), 4),
            "max": round(float(weights.max()), 4),
        },
        "sample_otf": sample_info["rel"],
        "sample_sha256": sample_info["sha256"],
        "noto_sans": _rel_display(noto),
        "noto_sha256": _sha256(noto),
        "noto_weight": noto_weight,
        "sc_index": sc_index,
        "canvas_size": canvas_size,
        "base_npz": merged["base"],
        "base_loss_scale": float(base_loss_scale),
        "human_loss_scale": float(human_loss_scale),
    }
    _write_json(meta_path, meta)

    audit = {
        "created_at": _now(),
        "tag": tag,
        "sample_otf": sample_info["rel"],
        "sample_sha256": sample_info["sha256"],
        "noto_sans": _rel_display(noto),
        "noto_sha256": meta["noto_sha256"],
        "noto_weight": noto_weight,
        "sc_index": sc_index,
        "canvas_size": canvas_size,
        "n_human_cjk": len(chars),
        "n_built": len(used_chars),
        "n_skipped": len(skipped),
        "skipped": skipped,
        "n_excluded": len(excluded),
        "excluded": excluded,
        "n_extra_val": len(val_chars),
        "n_human_in_primary_holdout": len(human_in_holdout),
        "human_in_primary_holdout": human_in_holdout,
        "n_human_in_extra_val": len(human_in_extra_val),
        "human_in_extra_val": human_in_extra_val,
        "base_npz": merged["base"],
        "n_base_kept": int(merged["n_base_kept"]),
        "n_replaced": int(merged["n_replaced"]),
        "replaced": merged["replaced"],
        "groups": dict(group_counts),
        "iou_vs_noto_sc": iou_stats,
        "rows": rows,
        "note": (
            "iou_vs_noto_sc 仅作形态相似度参考：人类样本刻意改写了陆标异形，"
            "因此数值偏低不一定代表错误；重点看 in_skip=False（补缺字）与 in_skip=True（改写异形）。"
        ),
    }
    _write_json(audit_path, audit)

    _log(
        f"参考库完成: 人类 {len(used_chars)}/{len(chars)} 字"
        + (f" (跳过 {len(skipped)})" if skipped else "")
        + f" | 基线保留 {merged['n_base_kept']}/{merged['n_base_input']}，覆盖 {merged['n_replaced']} 字"
        + f" | 合计 {merged['n_total']} 字"
    )
    _log(
        f"  与 Noto SC 参考 IoU: mean={iou_stats['mean']} p10={iou_stats['p10']} min={iou_stats['min']} "
        f"| 权重 min/mean/max={meta['weights']['min']}/{meta['weights']['mean']}/{meta['weights']['max']}"
    )
    _log(f"  NPZ -> {_rel_display(out_npz)} (SHA256 {npz_sha[:16]}…)")
    _log(f"  审计 -> {_rel_display(audit_path)}")

    return {"reused": False, "meta": meta, "meta_path": meta_path, "audit_path": audit_path}


# ---------------------------------------------------------------------------
# 缓存 / 命令行 / 运行
# ---------------------------------------------------------------------------


def extra_cache_status(meta_path: Path, npz_path: Path, signature: str) -> Tuple[bool, Dict[str, Any]]:
    if not (meta_path.exists() and npz_path.exists()):
        return False, {}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False, {}
    if meta.get("signature") != signature:
        return False, meta
    if meta.get("npz_sha256") != _sha256(npz_path):
        return False, meta
    return True, meta


def cache_signature(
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
        "base_npz_sha256": _sha256(base_npz) if base_npz is not None else None,
        "base_loss_scale": float(base_loss_scale),
        "human_loss_scale": float(human_loss_scale),
        "val_target_size": int(val_target_size),
        "extra_val_ratio": float(extra_val_ratio),
        "exclude_chars": sorted(exclude_chars),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def build_train_cmd(
    args: argparse.Namespace,
    *,
    ids_path: Path,
    base_ckpt: Optional[Path],
    ckpt_info: Optional[Dict[str, Any]],
    extra_npz: Path,
    ckpt_out: Path,
    out_json: Path,
) -> Tuple[List[str], str]:
    """拼 v46_train.py 命令，并返回 (命令, 续训方式说明)。"""
    cmd: List[str] = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--skip_otf", str(_resolve(args.skip_otf)),
        "--noto_sans", str(args._noto_resolved),
        "--ids_path", str(ids_path),
        "--cache_dir", str(_resolve(args.cache_dir)),
        "--canvas_size", str(args.canvas_size),
        "--batch_size", str(args.batch_size),
        "--num_workers", str(args.num_workers),
        "--log_every", str(args.log_every),
        "--val_target_size", str(args.val_target_size),
        "--radical_boost", str(args.radical_boost),
        "--extra_npz", str(extra_npz),
        "--extra_mix_ratio", str(args.extra_mix_ratio),
        "--extra_loss_weight", str(args.extra_loss_weight),
        "--extra_val_ratio", str(args.extra_val_ratio),
        "--stage2_epochs", str(args.stage2_epochs),
        "--stage2_lr", str(args.stage2_lr),
        "--ckpt_out", str(ckpt_out),
        "--out_json", str(out_json),
    ]
    if args.noto_weight is not None:
        cmd += ["--noto_weight", str(args.noto_weight)]
    if not args.no_radical_mask:
        cmd += ["--use_radical_mask"]

    if base_ckpt is None:
        cmd += [
            "--stage1_epochs", str(args.stage1_epochs),
            "--stage1_lr", str(args.stage1_lr),
        ]
        return cmd, "from_scratch"

    in_ch = int((ckpt_info or {}).get("in_channels") or 0)
    if in_ch == 0:
        in_ch = guess_checkpoint_info(base_ckpt)["in_channels"]
    has_local = (ckpt_info or {}).get("has_local_attn_32")

    def _strict_resume(tag: str) -> Tuple[List[str], str]:
        nonlocal cmd
        # strict load_state_dict：权重没有 local_attn_32 时必须同步关掉该分支
        if has_local is False:
            cmd.extend(["--no_local_attn_32"])
            _warn(f"{tag}: 权重不含 local_attn_32，已自动加 --no_local_attn_32 以严格加载。")
        cmd += ["--resume", str(base_ckpt)]
        return cmd, tag

    if args.no_radical_mask:
        if in_ch == 5:
            raise SystemExit(
                f"权重 {base_ckpt} 是 5 通道（含 radical-mask），不能配 --no_radical_mask 严格加载。"
                "去掉 --no_radical_mask 即可。"
            )
        return _strict_resume("resume_4ch")

    if in_ch == 5:
        return _strict_resume("resume_5ch")
    # 4 通道 -> 5 通道：v46 的 load_v45_weights_into_v46 会零初始化新增通道
    cmd += ["--resume_v45", str(base_ckpt)]
    return cmd, "expand_4ch_to_5ch"


def build_font_cmd(args: argparse.Namespace, ckpt_out: Path) -> List[str]:
    cmd: List[str] = [
        sys.executable,
        str(BUILD_SCRIPT),
        "--skip_otf", str(_resolve(args.skip_otf)),
        "--noto_sans", str(args._noto_resolved),
        "--tg_dir", str(_resolve(args.tg_dir)),
        "--ids_path", str(_resolve(args.ids_path)),
        "--policy_tsv", str(_resolve(args.policy_tsv)),
        "--ckpt_path", str(ckpt_out),
        "--version_tag", args.tag,
        "--emit_full",
    ]
    if args.noto_weight is not None:
        cmd += ["--noto_weight", str(args.noto_weight)]
    return cmd


def run_stream(cmd: Sequence[Any], log_path: Path, *, title: str) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _log(f"{title}: {_shell_join(cmd)}")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    with log_path.open("w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(
            [str(x) for x in cmd],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return proc.wait()
        except KeyboardInterrupt:
            _warn("收到 Ctrl+C，正在终止子进程…")
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            raise


def git_info() -> Dict[str, Any]:
    info: Dict[str, Any] = {}
    for key, command in (
        ("commit", ["git", "rev-parse", "--short", "HEAD"]),
        ("branch", ["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        ("dirty_files", ["git", "status", "--porcelain"]),
    ):
        try:
            res = subprocess.run(
                command, cwd=ROOT, capture_output=True, text=True, timeout=10, errors="replace"
            )
            if res.returncode == 0:
                output = res.stdout.strip()
                info[key] = len(output.splitlines()) if key == "dirty_files" else output
        except Exception:
            continue
    return info


def summarize_train_log(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    epochs = data.get("epoch_logs") or []
    if not epochs:
        return None
    last = epochs[-1]
    keys = [
        ("sdf_l1", "train sdf_l1"),
        ("val_sdf_l1", "val sdf_l1"),
        ("val_iou", "val iou"),
        ("val_fog", "val fog"),
        ("val_extra_l1", "extra sdf_l1"),
        ("val_extra_iou", "extra iou"),
        ("extra_draw_share", "extra draw share"),
        ("sec", "epoch sec"),
    ]
    _log(f"训练最终记录 ({path.name}):")
    for key, label in keys:
        if key in last:
            value = last[key]
            if isinstance(value, float):
                _log(f"  {label:<18} {value:.5f}")
            else:
                _log(f"  {label:<18} {value}")
    summary = {key: last.get(key) for key, _ in keys if key in last}
    summary["epochs"] = len(epochs)
    summary["total_time_sec"] = data.get("total_time_sec")
    summary["n_primary_train"] = data.get("n_primary_train")
    summary["n_extra_train"] = data.get("n_extra_train")
    summary["n_val"] = data.get("n_val")
    return summary


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    # Windows 的 DataLoader 使用 spawn：每个 worker 都会 pickle 一份约 2.5 GB 的
    # 主数据集缓存，num_workers>0 很容易把内存打满并让训练在 Stage 1 静默卡死。
    default_workers = 0 if os.name == "nt" else 4
    default_batch = 8 if os.name == "nt" else 16
    parser = argparse.ArgumentParser(
        description="v4.7 重新训练启动脚本：以 CnS-Font-Human-sample.otf 为简化偏旁/异体参考库",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # 数据/字体
    parser.add_argument("--sample_otf", default=DEFAULT_SAMPLE_OTF, help="人工精修样本参考库 OTF")
    parser.add_argument("--skip_otf", default=DEFAULT_SKIP_OTF, help="基底字体 FOT-SkipPro-B.OTF")
    parser.add_argument("--noto_sans", default=None, help="Noto Sans CJK 字体/TTC（默认走 CNS_NOTO_SANS 与常见路径）")
    parser.add_argument("--noto_weight", default="300", help="Noto VF wght 轴；静态 TTC 可传 none")
    parser.add_argument("--ids_path", default=DEFAULT_IDS_PATH, help="cjkvi-ids 拆分表")
    parser.add_argument("--tg_dir", default=DEFAULT_TG_DIR, help="通规 8105 字表目录（--build 时用）")
    parser.add_argument("--policy_tsv", default=DEFAULT_POLICY_TSV, help="变体策略表（--build 时用）")
    parser.add_argument("--cache_dir", default="datasets", help="v4.5/v4.6 数据集缓存目录")
    parser.add_argument("--no_download_ids", action="store_true",
                        help="ids.txt 缺失时不自动下载（默认会自动下载）")
    parser.add_argument("--allow_missing_ids", action="store_true",
                        help="ids.txt 缺失也继续（不推荐：radical-mask 会退化为全 0）")

    # 参考库
    parser.add_argument("--base_extra_npz", default="auto",
                        help="既有伪标签 NPZ；'auto' 找 datasets/v46_pseudo_radicals.npz，'none' 不合并")
    parser.add_argument("--extra_npz_out", default=None,
                        help="输出 NPZ（默认 datasets/<tag>_human_radicals.npz）")
    parser.add_argument("--human_loss_scale", type=float, default=1.0, help="人类样本 loss 权重")
    parser.add_argument("--base_loss_scale", type=float, default=0.85, help="既有伪标签 loss 权重（合并时乘入）")
    parser.add_argument("--extra_mix_ratio", type=float, default=0.22,
                        help="每个 epoch 中 extra 样本的目标占比（0<r<0.9）")
    parser.add_argument("--extra_val_ratio", type=float, default=0.10, help="extra 数据集切出的验证比例")
    parser.add_argument("--exclude_chars", type=str, default="",
                        help="从人类参考库排除的字符（逗号分隔，如 '户,饭,渔'）")
    parser.add_argument("--extra_loss_weight", type=float, default=1.0,
                        help="v46_train 的全局 extra loss 乘数（权重已烘进 NPZ，保持 1.0）")
    parser.add_argument("--force_rebuild", action="store_true", help="忽略缓存，强制重建参考库 NPZ")

    # 训练
    parser.add_argument("--tag", default="v47", help="版本标签，决定输出文件名")
    parser.add_argument("--resume_ckpt", "--base_ckpt", dest="resume_ckpt", default=None,
                        help="续训权重；默认自动找 checkpoints/v46 -> v45")
    parser.add_argument("--from_scratch", action="store_true", help="不加载权重，从零训练")
    parser.add_argument("--epochs", "--stage2_epochs", dest="stage2_epochs", type=int, default=12,
                        help="Stage 2 轮数")
    parser.add_argument("--lr", "--stage2_lr", dest="stage2_lr", type=float, default=4e-5,
                        help="Stage 2 最大学习率（cosine 衰减）")
    parser.add_argument("--stage1_epochs", type=int, default=5, help="从零训练时的 Stage 1 轮数")
    parser.add_argument("--stage1_lr", type=float, default=1.5e-4, help="Stage 1 学习率")
    parser.add_argument("--batch_size", type=int, default=default_batch)
    parser.add_argument("--num_workers", type=int, default=default_workers,
                        help="Windows 建议 0（spawn 会复制主数据集缓存）")
    parser.add_argument("--log_every", type=int, default=25,
                        help="v46_train 每 N 个 step 打印一次进度（0=按 epoch）")
    parser.add_argument("--canvas_size", type=int, default=256)
    parser.add_argument("--val_target_size", type=int, default=200)
    parser.add_argument("--radical_boost", type=float, default=3.0)
    parser.add_argument("--no_radical_mask", action="store_true",
                        help="关闭第 5 通道 radical-mask（不推荐；权重架构必须匹配）")
    parser.add_argument("--allow_cpu", action="store_true", help="允许无 CUDA 的 CPU 训练")
    parser.add_argument("--vram_test", dest="vram_test", action="store_true", default=True,
                        help="训练前跑 v46 --test_vram")
    parser.add_argument("--no_vram_test", dest="vram_test", action="store_false",
                        help="跳过显存/前反向验证")

    # 输出/流程
    parser.add_argument("--ckpt_out", default=None, help="输出权重（默认 checkpoints/<tag>_zh_sdf_global.pt）")
    parser.add_argument("--out_json", default=None, help="训练日志（默认 outputs/<tag>_train_log.json）")
    parser.add_argument("--launch_json", default=None, help="启动清单（默认 outputs/<tag>_train_launch.json）")
    parser.add_argument("--overwrite", action="store_true", help="允许覆盖已存在的 ckpt_out")
    parser.add_argument("--prepare_only", action="store_true", help="只构建参考库 NPZ，不训练")
    parser.add_argument("--build", action="store_true", help="训练完后运行 v46_build_tg8105 生成字体")
    parser.add_argument("--dry_run", action="store_true", help="只打印计划与命令，不建库、不训练")
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.tag):
        raise SystemExit(f"--tag 含非法字符: {args.tag!r}")
    if not (0.0 < args.extra_mix_ratio < 0.9):
        raise SystemExit(f"--extra_mix_ratio 必须在 (0, 0.9)，收到 {args.extra_mix_ratio}")
    if not (0.0 <= args.extra_val_ratio < 0.9):
        raise SystemExit(f"--extra_val_ratio 必须在 [0, 0.9)，收到 {args.extra_val_ratio}")
    if args.stage2_epochs < 1:
        raise SystemExit("--epochs 至少为 1")
    if os.name == "nt" and args.num_workers > 0:
        _warn(
            "Windows 的 DataLoader 使用 spawn，每个 worker 会 pickle 一份约 2.5 GB 的"
            f"主数据集缓存；--num_workers={args.num_workers} 极易内存爆掉并静默卡在 Stage 1。"
            "已强制改为 --num_workers 0。"
        )
        args.num_workers = 0
    if args.canvas_size != 256:
        _warn("v4.6 权重与 gate 默认 256 画布；非 256 需要自备匹配的权重与标签。")
    if args.extra_loss_weight != 1.0:
        _warn(
            f"--extra_loss_weight={args.extra_loss_weight} 会再次乘到已烘进 NPZ 的权重上；"
            "通常应保持 1.0，改用 --human_loss_scale / --base_loss_scale 控制。"
        )


def print_plan(
    args: argparse.Namespace,
    *,
    sample_info: Dict[str, Any],
    noto: Path,
    sc_index: int,
    noto_names: str,
    tg_levels: Dict[str, int],
    in_skip: Set[str],
    base_npz: Optional[Path],
    base_meta: Optional[Dict[str, Any]],
    base_ckpt: Optional[Path],
    ckpt_info: Optional[Dict[str, Any]],
    loader: str,
    extra_npz: Path,
    ckpt_out: Path,
    out_json: Path,
) -> None:
    cjk = sample_info["cjk"]
    n_missing_skip = sum(1 for ch in cjk if ch not in in_skip)
    n_in_tg = sum(1 for ch in cjk if ch in tg_levels)
    level_counts = Counter(tg_levels[ch] for ch in cjk if ch in tg_levels)
    base_count = None
    if base_npz is not None:
        base_count = base_meta.get("n_total") if base_meta else "?"
    _log("")
    _log("=" * 78)
    _log("重训计划")
    _log("=" * 78)
    _log(f"  标签              {args.tag}")
    _log(f"  人类样本          {sample_info['rel']} | CJK {len(cjk)} 字")
    _log(
        f"                    其中 SkipPro 缺字 {n_missing_skip} 字 / SkipPro 已有 {len(cjk) - n_missing_skip} 字，"
        f"通规覆盖 {n_in_tg} 字 (L1={level_counts.get(1, 0)}, L2={level_counts.get(2, 0)}, L3={level_counts.get(3, 0)})"
    )
    _log(
        f"  参考输入          Noto SC 索引 {sc_index} ({noto_names or noto.name}) "
        f"| wght={args.noto_weight if args.noto_weight is not None else 'static'}"
    )
    _log(f"  额外参考库        {_rel_display(extra_npz)}")
    _log(
        "  合并基线          "
        + (f"{_rel_display(base_npz)} (~{base_count} 字, x{args.base_loss_scale})" if base_npz else "无（只用人类样本）")
        + f" + 人类样本 (x{args.human_loss_scale})"
    )
    _log(
        f"  extra 采样        mix_ratio={args.extra_mix_ratio}, loss_weight={args.extra_loss_weight}, "
        f"val_ratio={args.extra_val_ratio}"
    )
    if args.exclude_chars:
        _log(f"  排除字符          {args.exclude_chars}")
    if base_ckpt is None:
        _log(f"  训练方式          从零训练（S1 {args.stage1_epochs} ep @ {args.stage1_lr} -> S2 {args.stage2_epochs} ep @ {args.stage2_lr}）")
    else:
        arch = ""
        if ckpt_info:
            arch = (
                f"in_ch={ckpt_info.get('in_channels')} "
                f"local_attn={ckpt_info.get('has_local_attn_32')} "
                f"uncertainty={ckpt_info.get('has_uncertainty_head')}"
            )
        _log(f"  续训权重          {_rel_display(base_ckpt)} ({loader}; {arch})")
        _log(f"  训练方式          S2 {args.stage2_epochs} ep @ lr {args.stage2_lr}")
    _log(f"  输出权重          {_rel_display(ckpt_out)}")
    _log(f"  训练日志          {_rel_display(out_json)}")
    if args.build:
        _log(f"  训练后构建        v46_build_tg8105 -> outputs/CnS-SkipPro-B-{args.tag}-*.otf")
    _log("=" * 78)
    _log("")


def main(argv: Optional[Sequence[str]] = None) -> int:
    _setup_stdout()
    args = parse_args(argv)
    validate_args(args)
    args.noto_weight = _parse_noto_weight(args.noto_weight)
    t_start = time.time()

    _log("CnS v4.7 重新训练启动器：人类样本 -> 简化偏旁/异体参考库")
    _log("")
    if importlib.util.find_spec("fontTools") is None:
        raise SystemExit("缺少 fonttools：请先执行 pip install -r requirements.txt（至少需要 fonttools）。")

    # 1. 样本
    sample_path = _resolve(args.sample_otf)
    sample_info = inspect_sample_otf(sample_path)
    print_sample_summary(sample_info)
    exclude_chars = {c.strip() for c in args.exclude_chars.split(",") if c.strip()}
    if exclude_chars:
        _log(f"排除字符: {_fmt_count(sorted(exclude_chars))}")

    # 2. Noto
    noto = resolve_noto_sans(args.noto_sans)
    sc_index, n_fonts, noto_names = find_sc_index(noto)
    args._noto_resolved = noto  # 供命令拼接使用
    missing_refs, noto_cmap_size = noto_coverage(noto, sc_index, sample_info["cjk"])
    _log(
        f"Noto 参考: {_rel_display(noto)} | TTC 子字体 {n_fonts} | SC 索引 {sc_index} ({noto_names or 'N/A'}) "
        f"| cmap {noto_cmap_size}"
    )
    if missing_refs:
        _warn(f"以下样本字在 Noto SC 中缺失，将无法生成参考输入: {_fmt_count(missing_refs)}")
    if noto_names and (" SC" not in noto_names and "Simplified" not in noto_names):
        _warn(
            f"选中的 Noto 子字体看起来不是 SC: {noto_names!r}；"
            "zh-Hans 本地化字形可能缺失，参考输入会偏日/韩。建议用 NotoSansCJK-Regular.ttc（SC 索引 2）。"
        )

    # 3. 基底字体 / IDS / TG
    skip_path = _resolve(args.skip_otf)
    if not skip_path.exists():
        raise SystemExit(f"基底字体不存在: {skip_path}")
    ids_path = _resolve(args.ids_path)
    ids_ok = ensure_ids(
        ids_path,
        download=not args.no_download_ids and not args.dry_run,
        allow_missing=bool(args.allow_missing_ids) or bool(args.dry_run),
    )
    tg_levels = load_tg_levels(_resolve(args.tg_dir))
    if not tg_levels:
        _warn(f"未读到通规字表（{args.tg_dir}），审计里的 tg_level 将为空。")
    in_skip = skip_cmap(skip_path)

    # 4. 基线 NPZ
    base_npz: Optional[Path] = None
    base_meta: Optional[Dict[str, Any]] = None
    base_spec = str(args.base_extra_npz).strip()
    if base_spec.lower() == "none":
        base_npz = None
    elif base_spec.lower() == "auto":
        candidate = _resolve("datasets/v46_pseudo_radicals.npz")
        if candidate.exists():
            base_npz = candidate
        else:
            _log("未发现基线伪标签 datasets/v46_pseudo_radicals.npz，将只用人类样本构建参考库。")
    else:
        base_npz = _resolve(base_spec)
        if not base_npz.exists():
            raise SystemExit(f"--base_extra_npz 不存在: {base_npz}")
    if base_npz is not None:
        _log(f"基线伪标签: {_rel_display(base_npz)} ({base_npz.stat().st_size / 1024 / 1024:.1f} MB)")
        if args.noto_weight != 300:
            _warn(
                f"基线伪标签由 v4.6 以 Noto wght=300 构建，当前 --noto_weight="
                f"{args.noto_weight if args.noto_weight is not None else 'static'}；"
                "参考权重不一致会混合两种输入分布。"
            )
        try:
            import numpy as np

            with np.load(str(base_npz), allow_pickle=False) as data:
                base_meta = {"n_total": int(len(data["chars"]))}
            _log(f"  基线字数: {base_meta['n_total']}")
        except Exception as exc:
            _warn(f"基线 NPZ 预读失败（构建时仍会按严格格式校验）: {exc}")

    # 5. 权重
    base_ckpt = resolve_checkpoint(args)
    ckpt_info: Optional[Dict[str, Any]] = None
    torch_ready = importlib.util.find_spec("torch") is not None
    if base_ckpt is not None:
        if torch_ready:
            ckpt_info = inspect_checkpoint(base_ckpt)
            _log(
                f"续训权重: {_rel_display(base_ckpt)} | in_ch={ckpt_info['in_channels']} "
                f"local_attn={ckpt_info['has_local_attn_32']} d_model={ckpt_info['d_model']} "
                f"layers={ckpt_info['n_transformer_layers']} params={ckpt_info['n_params']:,}"
            )
        else:
            ckpt_info = guess_checkpoint_info(base_ckpt)
            _warn(
                "torch 不可用，dry-run 按文件名推断权重架构；实际训练前会重新精确检测。"
            )

    # 6. 输出路径/覆盖检查
    ckpt_out = _resolve(args.ckpt_out) if args.ckpt_out else ROOT / "checkpoints" / f"{args.tag}_zh_sdf_global.pt"
    out_json = _resolve(args.out_json) if args.out_json else ROOT / "outputs" / f"{args.tag}_train_log.json"
    launch_json = _resolve(args.launch_json) if args.launch_json else ROOT / "outputs" / f"{args.tag}_train_launch.json"
    extra_npz = (
        _resolve(args.extra_npz_out)
        if args.extra_npz_out
        else ROOT / "datasets" / f"{args.tag}_human_radicals.npz"
    )
    extra_meta = extra_npz.with_suffix(".meta.json")
    audit_json = ROOT / "outputs" / f"{args.tag}_human_radicals_audit.json"
    stdout_log = ROOT / "outputs" / f"{args.tag}_train_stdout.log"
    if ckpt_out.exists() and not args.overwrite and not args.dry_run and not args.prepare_only:
        raise SystemExit(
            f"输出权重已存在: {_rel_display(ckpt_out)}。换一个 --tag，或显式加 --overwrite。"
        )
    if args.build:
        # v46_build_tg8105 固定构造 ZHSDFSynthesizerV46(use_radical_mask=True, local_attn=True)
        if args.no_radical_mask:
            raise SystemExit("--build 的 v46 构建器固定 5 通道模型，不能与 --no_radical_mask 同时使用。")
        if ckpt_info is not None and int(ckpt_info.get("in_channels") or 0) == 4:
            raise SystemExit(
                f"--build 需要一个 5 通道（含 radical-mask）权重，但 {_rel_display(base_ckpt)} 是 4 通道。"
                "请改用 v46 权重，或先不带 --build 训练出 5 通道权重。"
            )
        if not args.dry_run:
            check_build_prereqs(args, ids_path)

    # 7. 命令与计划
    train_cmd, loader = build_train_cmd(
        args,
        ids_path=ids_path,
        base_ckpt=base_ckpt,
        ckpt_info=ckpt_info,
        extra_npz=extra_npz,
        ckpt_out=ckpt_out,
        out_json=out_json,
    )
    print_plan(
        args,
        sample_info=sample_info,
        noto=noto,
        sc_index=sc_index,
        noto_names=noto_names,
        tg_levels=tg_levels,
        in_skip=in_skip,
        base_npz=base_npz,
        base_meta=base_meta,
        base_ckpt=base_ckpt,
        ckpt_info=ckpt_info,
        loader=loader,
        extra_npz=extra_npz,
        ckpt_out=ckpt_out,
        out_json=out_json,
    )
    _log("训练命令:")
    _log("  " + _shell_join(train_cmd))
    _log("")

    signature = cache_signature(
        sample_sha=sample_info["sha256"],
        noto_sha=_sha256(noto),
        noto_weight=args.noto_weight,
        sc_index=sc_index,
        canvas_size=args.canvas_size,
        base_npz=base_npz,
        base_loss_scale=args.base_loss_scale,
        human_loss_scale=args.human_loss_scale,
        val_target_size=args.val_target_size,
        extra_val_ratio=args.extra_val_ratio,
        exclude_chars=exclude_chars,
    )
    cache_ok, cache_meta = extra_cache_status(extra_meta, extra_npz, signature)
    _log(f"参考库缓存: {'命中，可跳过重建' if cache_ok else '未命中，将构建'}")
    _log("")

    manifest: Dict[str, Any] = {
        "tag": args.tag,
        "created_at": _now(),
        "status": "planned" if args.dry_run else "starting",
        "git": git_info(),
        "python": sys.version.split()[0],
        "sample": {
            "path": sample_info["rel"],
            "sha256": sample_info["sha256"],
            "size": sample_info["size"],
            "n_cmap": sample_info["n_cmap"],
            "n_cjk": len(sample_info["cjk"]),
            "cjk": sample_info["cjk"],
            "radicals": len(sample_info["radicals"]),
            "radical_aliases": sample_info["radical_alias"],
            "empty_glyphs": sample_info["empty_glyphs"],
            "upem": sample_info["upem"],
        },
        "noto": {
            "path": _rel_display(noto),
            "sha256": _sha256(noto),
            "ttc_index": sc_index,
            "ttc_fonts": n_fonts,
            "family": noto_names,
            "noto_weight": args.noto_weight,
            "missing_for_sample": missing_refs,
        },
        "ids": {"path": _rel_display(ids_path), "available": ids_ok},
        "base_extra_npz": _rel_display(base_npz) if base_npz else None,
        "extra_npz": {
            "path": _rel_display(extra_npz),
            "cache_hit": cache_ok,
            "meta": cache_meta if cache_ok else None,
        },
        "checkpoint": {
            "base": _rel_display(base_ckpt) if base_ckpt else None,
            "base_info": ckpt_info,
            "loader": loader,
            "out": _rel_display(ckpt_out),
        },
        "config": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()
                   if not key.startswith("_")},
        "command": [str(x) for x in train_cmd],
        "command_shell": _shell_join(train_cmd),
        "stdout_log": _rel_display(stdout_log),
        "out_json": _rel_display(out_json),
    }

    if args.dry_run:
        _write_json(launch_json, manifest)
        _log(f"dry-run 完成；启动清单 -> {_rel_display(launch_json)}")
        _log("提示: 去掉 --dry_run 即会实际构建参考库并训练。")
        return 0

    # 8. 依赖 / 设备
    check_deps(require_torchvision=not args.prepare_only)
    if args.prepare_only:
        import torch

        cuda_ok = torch.cuda.is_available()
        device_info: Dict[str, Any] = {
            "torch": torch.__version__,
            "cuda": cuda_ok,
            "gpu": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
        }
        _log(f"仅准备参考库；设备: {device_info['gpu']}（不需要 CUDA）")
    else:
        device_info = check_cuda(allow_cpu=args.allow_cpu)
    manifest["device"] = device_info

    # 9. 显存/前反向验证（仅训练且 CUDA）
    if args.vram_test and not args.prepare_only and device_info.get("cuda"):
        vram_cmd = [
            sys.executable,
            str(TRAIN_SCRIPT),
            "--test_vram",
            "--batch_size", str(args.batch_size),
        ]
        if not args.no_radical_mask:
            vram_cmd.append("--use_radical_mask")
        rc = run_stream(vram_cmd, ROOT / "outputs" / f"{args.tag}_vram_test.log", title="显存验证")
        if rc != 0:
            raise SystemExit(f"v4.6 显存/前反向验证失败 (exit {rc})")

    # 10. 参考库
    extra_result = build_extra_npz(
        tag=args.tag,
        sample_info=sample_info,
        noto=noto,
        sc_index=sc_index,
        noto_weight=args.noto_weight,
        ids_map=_load_ids(ids_path) if ids_ok else {},
        in_skip=in_skip,
        tg_levels=tg_levels,
        canvas_size=args.canvas_size,
        base_npz=base_npz,
        base_loss_scale=args.base_loss_scale,
        human_loss_scale=args.human_loss_scale,
        val_target_size=args.val_target_size,
        extra_val_ratio=args.extra_val_ratio,
        exclude_chars=exclude_chars,
        out_npz=extra_npz,
        meta_path=extra_meta,
        audit_path=audit_json,
        signature=signature,
        force=args.force_rebuild,
    )
    extra_meta_info = extra_result["meta"]
    manifest["extra_npz"].update(
        {
            "cache_hit": bool(extra_result.get("reused")),
            "meta": extra_meta_info,
            "sha256": extra_meta_info.get("npz_sha256"),
            "n_total": extra_meta_info.get("n_total"),
            "n_human": extra_meta_info.get("n_human"),
            "audit_json": _rel_display(audit_json),
        }
    )
    manifest["status"] = "prepared" if args.prepare_only else "running"
    _write_json(launch_json, manifest)

    if args.prepare_only:
        _log("")
        _log("参考库已就绪（--prepare_only）。实际训练命令:")
        _log("  " + _shell_join(train_cmd))
        _log(f"启动清单 -> {_rel_display(launch_json)}")
        return 0

    # 11. 训练
    _log("开始训练…")
    rc = run_stream(train_cmd, stdout_log, title="训练")
    duration = round(time.time() - t_start, 1)
    manifest["duration_sec"] = duration
    manifest["train_exit_code"] = rc
    manifest["status"] = "ok" if rc == 0 else f"failed({rc})"

    if rc != 0:
        manifest["training_summary"] = summarize_train_log(out_json)
        _write_json(launch_json, manifest)
        raise SystemExit(f"训练失败 (exit {rc})；stdout -> {_rel_display(stdout_log)}")

    if not ckpt_out.exists():
        manifest["status"] = "failed(no_checkpoint)"
        _write_json(launch_json, manifest)
        raise SystemExit(f"训练返回 0 但未生成权重: {ckpt_out}")

    ckpt_sha = _sha256(ckpt_out)
    manifest["checkpoint"].update({"sha256": ckpt_sha, "size": ckpt_out.stat().st_size})
    manifest["training_summary"] = summarize_train_log(out_json)
    _write_json(launch_json, manifest)
    _log(f"权重 -> {_rel_display(ckpt_out)} ({ckpt_out.stat().st_size / 1024 / 1024:.1f} MB, SHA256 {ckpt_sha[:16]}…)")

    # 12. 可选全量构建
    if args.build:
        check_build_prereqs(args, ids_path)
        build_cmd = build_font_cmd(args, ckpt_out)
        build_log = ROOT / "outputs" / f"{args.tag}_build_stdout.log"
        manifest["build_command"] = [str(x) for x in build_cmd]
        manifest["build_stdout_log"] = _rel_display(build_log)
        _write_json(launch_json, manifest)
        rc_build = run_stream(build_cmd, build_log, title="全量字体构建")
        manifest["build_exit_code"] = rc_build
        if rc_build != 0:
            manifest["status"] = f"build_failed({rc_build})"
            _write_json(launch_json, manifest)
            raise SystemExit(f"字体构建失败 (exit {rc_build})；stdout -> {_rel_display(build_log)}")
        for name in (
            f"CnS-SkipPro-B-{args.tag}-Missing.otf",
            f"CnS-SkipPro-B-{args.tag}-SCVariants.otf",
            f"CnS-SkipPro-B-{args.tag}-Full.otf",
            f"{args.tag}_metrics.json",
        ):
            path = ROOT / "outputs" / name
            if path.exists():
                _log(f"  产物 {name} ({path.stat().st_size / 1024 / 1024:.2f} MB)")
        manifest["status"] = "ok_with_build"
        _write_json(launch_json, manifest)

    _log("")
    _log(f"完成，用时 {duration:.1f}s")
    _log(f"  权重   {_rel_display(ckpt_out)}")
    _log(f"  日志   {_rel_display(out_json)}")
    _log(f"  清单   {_rel_display(launch_json)}")
    if audit_json.exists():
        _log(f"  审计   {_rel_display(audit_json)}")
    else:
        _log(f"  审计   未生成（缓存命中）；参考库 meta -> {_rel_display(extra_meta)}")
    if not args.build:
        _log("如需生成字体，重跑时加 --build，或手动执行:")
        _log("  " + _shell_join(build_font_cmd(args, ckpt_out)))
    return 0


def _load_ids(ids_path: Path) -> Dict[str, str]:
    """延迟导入 cjkvi-ids 解析器（依赖 shapely/pathops 等）。"""
    from src.v2.component_bank import parse_cjkvi_ids

    ids_map = parse_cjkvi_ids(ids_path)
    _log(f"IDS 解析: {len(ids_map):,} 条")
    return ids_map


def check_build_prereqs(args: argparse.Namespace, ids_path: Path) -> None:
    required = {
        "IDS 表": ids_path,
        "通规字表目录": _resolve(args.tg_dir),
        "变体策略表": _resolve(args.policy_tsv),
        "基底字体": _resolve(args.skip_otf),
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.exists()]
    if missing:
        raise SystemExit("--build 缺少依赖:\n  " + "\n  ".join(missing))


if __name__ == "__main__":
    raise SystemExit(main())
