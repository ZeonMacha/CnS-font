"""Font-level structural invariants: HARD_KEEP_12 and split-font disjointness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Set

from cns.fonts.extractors import SkipProOutlineExtractor

HARD_KEEP_12: Dict[int, str] = {
    0x4E10: "丐",
    0x4E30: "丰",
    0x514D: "免",
    0x51AB: "冫",
    0x534A: "半",
    0x6BCF: "每",
    0x793B: "礻",
    0x793E: "社",
    0x795E: "神",
    0x8279: "艹",
    0x8863: "衣",
    0x8864: "衤",
}

HARD_KEEP_CHARS = frozenset(HARD_KEEP_12.values())


def is_hard_keep(ch: str) -> bool:
    """Return True if `ch` is one of the 12 human-verified characters forced native."""
    return ch in HARD_KEEP_CHARS


def verify_hard_keep_point_for_point(base_otf: str | Path, target_otf: str | Path) -> None:
    """Assert every `HARD_KEEP_12` codepoint has point-exact CFF DrawCmds matching `base_otf`."""
    with SkipProOutlineExtractor(base_otf) as ext_base, SkipProOutlineExtractor(target_otf) as ext_tgt:
        for cp, ch in HARD_KEEP_12.items():
            if not ext_base.has_char(ch):
                raise AssertionError(f"Expected U+{cp:04X} ({ch}) in base font {base_otf}")
            if not ext_tgt.has_char(ch):
                raise AssertionError(f"Missing U+{cp:04X} ({ch}) in target font {target_otf}")
            c_base = ext_base.get_cmds(ch)
            c_tgt = ext_tgt.get_cmds(ch)
            if c_base != c_tgt:
                raise AssertionError(
                    f"HARD_KEEP_12 mismatch on U+{cp:04X} ({ch}): len {len(c_base)} vs {len(c_tgt)}"
                )


@dataclass(frozen=True)
class SplitFontCheckSummary:
    base_count: int
    missing_count: int
    variants_count: int
    full_count: Optional[int]
    missing_overlap_base: int
    variants_outside_base: int
    missing_overlap_variants: int
    hard_keep_leaks: Set[int]


def verify_split_font_invariants(
    base_otf: str | Path,
    missing_otf: str | Path,
    variants_otf: str | Path,
    full_otf: Optional[str | Path] = None,
) -> SplitFontCheckSummary:
    """Verify all split-font invariants:
      1. `Missing ∩ Base == ∅`
      2. `SCVariants ⊆ Base`
      3. `Missing ∩ SCVariants == ∅`
      4. `HARD_KEEP_12 ∩ (Missing ∪ SCVariants) == ∅`
      5. If `full_otf` is given, `HARD_KEEP_12` matches `base_otf` point-for-point.
    """
    with SkipProOutlineExtractor(base_otf) as b_ext:
        base_cps = {cp for cp in b_ext.cmap if cp != 0}
    with SkipProOutlineExtractor(missing_otf) as m_ext:
        miss_cps = {cp for cp in m_ext.cmap if cp != 0}
    with SkipProOutlineExtractor(variants_otf) as v_ext:
        var_cps = {cp for cp in v_ext.cmap if cp != 0}

    miss_in_base = miss_cps & base_cps
    var_not_in_base = var_cps - base_cps
    miss_var_overlap = miss_cps & var_cps
    hard_leaks = set(HARD_KEEP_12.keys()) & (miss_cps | var_cps)

    errors = []
    if miss_in_base:
        errors.append(f"Missing ∩ Base non-empty ({len(miss_in_base)})")
    if var_not_in_base:
        errors.append(f"SCVariants ⊄ Base ({len(var_not_in_base)} outside base)")
    if miss_var_overlap:
        errors.append(f"Missing ∩ SCVariants non-empty ({len(miss_var_overlap)})")
    if hard_leaks:
        bad = ", ".join(f"U+{cp:04X}" for cp in sorted(hard_leaks))
        errors.append(f"HARD_KEEP_12 leaked into split fonts: {bad}")
    if errors:
        raise AssertionError("; ".join(errors))

    full_count: Optional[int] = None
    if full_otf is not None:
        verify_hard_keep_point_for_point(base_otf, full_otf)
        with SkipProOutlineExtractor(full_otf) as f_ext:
            full_count = len([cp for cp in f_ext.cmap if cp != 0])

    return SplitFontCheckSummary(
        base_count=len(base_cps),
        missing_count=len(miss_cps),
        variants_count=len(var_cps),
        full_count=full_count,
        missing_overlap_base=len(miss_in_base),
        variants_outside_base=len(var_not_in_base),
        missing_overlap_variants=len(miss_var_overlap),
        hard_keep_leaks=hard_leaks,
    )
