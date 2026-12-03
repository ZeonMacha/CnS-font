"""《通用规范汉字表》(TG-8105) loader and Mainland structural variant markers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from cns.linguistics.ids import is_valid_cjk_char

# Known Mainland GB vs Japanese JIS structural variant triggers inside cjkvi-ids
MAINLAND_VARIANT_MARKERS = frozenset(
    "言讠亠辶骨令直真微每反刃食衣衤示礻户羽角鬼免象曾半平艹扌氵忄青者既兼差兑益并华吴吞呈吕启周尚扁"
)


def load_tg8105_table(tg_dir: str | Path) -> Dict[str, int]:
    """Load 《通用规范汉字表》 level-1/2/3 -> dict mapping char to level (1, 2, or 3)."""
    tg_path = Path(tg_dir)
    levels: Dict[str, int] = {}
    for lv in (1, 2, 3):
        txt = (tg_path / f"level-{lv}.txt").read_text(encoding="utf-8-sig")
        for c in txt:
            if not c.isspace() and ord(c) >= 0x3400 and is_valid_cjk_char(c):
                levels[c] = lv
    return levels
