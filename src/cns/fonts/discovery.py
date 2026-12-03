"""Cross-platform Noto Sans CJK font discovery and TTC index inspection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

from fontTools.ttLib import TTCollection, TTFont

DEFAULT_NOTO_SANS_CANDIDATES = (
    "/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/local/share/fonts/NotoSansCJK-VF.ttc",
    "C:/Windows/Fonts/NotoSansCJK-VF.ttc",
    "C:/Windows/Fonts/NotoSansCJK-Regular.ttc",
)


def resolve_noto_sans(
    explicit: Optional[str | Path] = None,
    *,
    extra_candidates: Iterable[str | Path] = (),
) -> Optional[Path]:
    """Find a readable Noto Sans CJK font/TTC across Linux (Fedora/Arch/Debian) and Windows."""
    if explicit is not None and str(explicit).strip():
        p = Path(explicit).expanduser()
        return p if p.exists() else None

    env = os.environ.get("CNS_NOTO_SANS", "").strip()
    if env:
        p = Path(env).expanduser()
        if p.exists():
            return p

    for cand in (*extra_candidates, *DEFAULT_NOTO_SANS_CANDIDATES):
        p = Path(cand).expanduser()
        if p.exists():
            return p
    return None


def is_variable_font(font_path: str | Path, ttc_index: int = 0) -> bool:
    """Return True if the font (or TTC member) has an `fvar` axis table."""
    p = Path(font_path)
    tt = TTFont(str(p), fontNumber=ttc_index if p.suffix.lower() == ".ttc" else -1, lazy=True)
    try:
        return "fvar" in tt
    finally:
        tt.close()


def find_sc_ttc_index(font_path: str | Path) -> int:
    """Return TTC index for Simplified Chinese (`SC`) inside a Noto CJK TTC, defaulting to 2 (or 0 for non-TTC)."""
    p = Path(font_path)
    if p.suffix.lower() != ".ttc":
        return 0
    ttc: Optional[TTCollection] = None
    try:
        ttc = TTCollection(str(p), lazy=True)
        for idx, tt in enumerate(ttc.fonts):
            name_tbl = tt.get("name")
            if name_tbl is None:
                continue
            fam = " ".join(str(r) for r in name_tbl.names if r.nameID in (1, 4, 6))
            if " SC" in fam or "NotoSansCJKsc" in fam or "SC-" in fam:
                return idx
        return 2 if len(ttc.fonts) > 2 else 0
    except Exception:
        return 2
    finally:
        if ttc is not None:
            try:
                ttc.close()
            except Exception:
                pass
