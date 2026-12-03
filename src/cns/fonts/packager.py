"""Standalone split-font and merged OpenType CFF packager."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.t2CharStringPen import T2CharStringPen
from fontTools.ttLib import TTFont

from cns.fonts.extractors import SkipProOutlineExtractor
from cns.fonts.invariants import HARD_KEEP_12, verify_hard_keep_point_for_point
from cns.geometry.contours import draw_cmds_to_pen
from cns.geometry.types import DrawCmd
from cns.runtime.artifacts import sanitize_ps_tag
from cns.runtime.lineage import atomic_write_path


def rewrite_name_table(
    tt: TTFont,
    family_name: str,
    style_name: str,
    ps_name: str,
    version_prefix: str = "4.800",
) -> None:
    """Rewrite OpenType `name` identity records cleanly without conflicting JP CJK duplicates."""
    ps_clean = sanitize_ps_tag(ps_name)
    name_tbl = tt["name"]
    new_names = []
    for rec in name_tbl.names:
        if rec.nameID in (1, 2, 3, 4, 6, 16, 17, 20):
            continue
        if rec.platformID == 1 and rec.langID == 11:
            continue
        if rec.platformID == 3 and rec.langID == 1041:
            continue
        new_names.append(rec)
    name_tbl.names = new_names

    full_name = f"{family_name} {style_name}".strip()
    entries = {
        1: family_name,
        2: style_name,
        3: f"{version_prefix};CnS;{ps_clean}",
        4: full_name,
        6: ps_clean,
        16: family_name,
        17: style_name,
    }
    for nid, text in entries.items():
        name_tbl.setName(text, nid, 3, 1, 1033)
        name_tbl.setName(text, nid, 1, 0, 0)


def build_standalone_cns_otf(
    base_otf_path: str | Path,
    out_otf_path: str | Path,
    glyph_cmds_map: Dict[int, List[DrawCmd]],
    family_name: str,
    style_name: str = "Bold",
    ps_name: str = "CnSSkipProB-Subset",
    kanji_fd_index: int = 11,
    subroutinize: bool = True,
) -> int:
    """Create a standalone OpenType CFF font containing ONLY `.notdef` + `glyph_cmds_map`."""
    ps_clean = sanitize_ps_tag(ps_name)
    tt = TTFont(str(base_otf_path))
    try:
        cff = tt["CFF "].cff
        cff.fontNames = [ps_clean]
        top = cff[0]
        top.ROS = ("Adobe", "Identity", 0)
        top.FamilyName = family_name
        top.FullName = f"{family_name} {style_name}".strip()
        priv = top.FDArray[kanji_fd_index].Private

        notdef_cs = top.CharStrings[".notdef"]
        notdef_hm = tt["hmtx"].metrics[".notdef"]
        notdef_vm = tt["vmtx"].metrics[".notdef"] if "vmtx" in tt else (1000, 120)

        new_order = [".notdef"]
        new_charset = [".notdef"]
        new_fdselect = [0]
        new_cs_dict = {".notdef": notdef_cs}
        new_hmtx = {".notdef": notdef_hm}
        new_vmtx = {".notdef": notdef_vm}
        new_cmap: Dict[int, str] = {}

        cid_num = 1
        for cp in sorted(glyph_cmds_map.keys()):
            cmds = glyph_cmds_map[cp]
            if not cmds:
                continue
            pen = T2CharStringPen(width=1000, glyphSet=None)
            draw_cmds_to_pen(cmds, pen)
            cs = pen.getCharString(private=priv, globalSubrs=cff.GlobalSubrs)

            bp = BoundsPen(None)
            draw_cmds_to_pen(cmds, bp)
            bounds = bp.bounds or (50, -50, 950, 830)
            lsb = int(round(bounds[0]))
            tsb = int(round(880 - bounds[3]))

            gname = f"cid{cid_num:05d}"
            cid_num += 1
            new_order.append(gname)
            new_charset.append(gname)
            new_fdselect.append(kanji_fd_index)
            new_cs_dict[gname] = cs
            new_hmtx[gname] = (1000, lsb)
            new_vmtx[gname] = (1000, tsb)
            new_cmap[cp] = gname

        top.CharStrings.charStrings = {}
        top.CharStrings.charStringsIndex.items = []
        for idx, gname in enumerate(new_order):
            top.CharStrings.charStringsIndex.items.append(new_cs_dict[gname])
            top.CharStrings.charStrings[gname] = idx

        top.charset = new_charset
        top.FDSelect.format = 3
        top.FDSelect.gidArray = new_fdselect
        top.CIDCount = len(new_order) + 1
        tt.setGlyphOrder(new_order)
        tt["hmtx"].metrics = new_hmtx
        if "vmtx" in tt:
            tt["vmtx"].metrics = new_vmtx
        if "VORG" in tt:
            del tt["VORG"]

        for st in tt["cmap"].tables:
            if st.isUnicode():
                if st.format == 4:
                    st.cmap = {cp: gn for cp, gn in new_cmap.items() if cp <= 0xFFFF}
                else:
                    st.cmap = dict(new_cmap)

        rewrite_name_table(tt, family_name=family_name, style_name=style_name, ps_name=ps_clean)

        for tbl in ("GSUB", "GPOS", "BASE", "kern"):
            if tbl in tt:
                del tt[tbl]

        out_p = Path(out_otf_path)
        with atomic_write_path(out_p, suffix=".otf.tmp") as tmp_p:
            tt.save(str(tmp_p))
            if subroutinize and len(new_cmap) > 0:
                try:
                    import cffsubr

                    sub_tt = TTFont(str(tmp_p))
                    try:
                        cffsubr.subroutinize(sub_tt)
                        sub_tt.save(str(tmp_p))
                    finally:
                        sub_tt.close()
                except Exception as e:
                    print(f"[Warning] cffsubr subroutinize skipped for {out_p.name}: {e}", flush=True)
                    # Re-save clean unsubroutinized font in case subroutinize partially modified tmp_p
                    tt.save(str(tmp_p))

        return len(new_cmap)
    finally:
        tt.close()


def merge_split_fonts(
    base_otf: str | Path,
    missing_otf: str | Path,
    variants_otf: str | Path,
    out_otf: str | Path,
    *,
    family_name: str = "CnS SkipPro B TG8105 SC",
    style_name: str = "Bold",
    ps_name: str = "CnSSkipProB-TG8105SC",
    kanji_fd_index: int = 11,
    subroutinize: bool = True,
) -> Dict[str, int]:
    """Merge `missing_otf` and `variants_otf` onto `base_otf`, enforcing `HARD_KEEP_12`."""
    base_p = Path(base_otf)
    out_p = Path(out_otf)
    with SkipProOutlineExtractor(missing_otf) as m_ext:
        missing_cmds: Dict[int, List[DrawCmd]] = {
            cp: m_ext.get_cmds(chr(cp)) for cp in sorted(m_ext.cmap.keys()) if cp != 0
        }
    with SkipProOutlineExtractor(variants_otf) as v_ext:
        variant_cmds: Dict[int, List[DrawCmd]] = {
            cp: v_ext.get_cmds(chr(cp)) for cp in sorted(v_ext.cmap.keys()) if cp != 0
        }

    overlap = set(missing_cmds).intersection(variant_cmds)
    if overlap:
        raise AssertionError(
            f"Disjoint invariant violated between Missing & SCVariants: {len(overlap)} overlaps"
        )

    hard_leak = set(HARD_KEEP_12).intersection(set(missing_cmds) | set(variant_cmds))
    if hard_leak:
        bad = ", ".join(f"U+{cp:04X}" for cp in sorted(hard_leak))
        raise AssertionError(f"HARD_KEEP_12 invariant violated in split fonts: {bad}")

    all_inject = {**missing_cmds, **variant_cmds}
    ps_clean = sanitize_ps_tag(ps_name)

    tt = TTFont(str(base_p))
    try:
        cff = tt["CFF "].cff
        cff.fontNames = [ps_clean]
        top = cff[0]
        top.ROS = ("Adobe", "Identity", 0)
        top.FamilyName = family_name
        top.FullName = f"{family_name} {style_name}".strip()
        priv = top.FDArray[kanji_fd_index].Private

        glyph_order = list(tt.getGlyphOrder())
        next_cid = max(top.CIDCount, 23060)
        hmtx = tt["hmtx"].metrics
        vmtx = tt["vmtx"].metrics if "vmtx" in tt else None
        added_map: Dict[int, str] = {}

        for cp, cmds in sorted(all_inject.items()):
            if not cmds:
                continue
            pen = T2CharStringPen(width=1000, glyphSet=None)
            draw_cmds_to_pen(cmds, pen)
            cs = pen.getCharString(private=priv, globalSubrs=cff.GlobalSubrs)

            bp = BoundsPen(None)
            draw_cmds_to_pen(cmds, bp)
            bounds = bp.bounds or (50, -50, 950, 830)
            lsb = int(round(bounds[0]))
            tsb = int(round(880 - bounds[3]))

            gname = f"cid{next_cid:05d}"
            next_cid += 1
            new_gid = len(top.CharStrings.charStringsIndex)
            top.CharStrings.charStringsIndex.append(cs)
            top.CharStrings.charStrings[gname] = new_gid
            glyph_order.append(gname)
            top.charset.append(gname)
            top.FDSelect.append(kanji_fd_index)
            hmtx[gname] = (1000, lsb)
            if vmtx is not None:
                vmtx[gname] = (1000, tsb)
            added_map[cp] = gname

        top.CIDCount = next_cid + 1
        tt.setGlyphOrder(glyph_order)

        for st in tt["cmap"].tables:
            if st.isUnicode():
                for cp, gname in added_map.items():
                    if st.format == 4 and cp > 0xFFFF:
                        continue
                    st.cmap[cp] = gname

        rewrite_name_table(tt, family_name=family_name, style_name=style_name, ps_name=ps_clean)

        with atomic_write_path(out_p, suffix=".otf.tmp") as tmp_p:
            tt.save(str(tmp_p))
            if subroutinize and added_map:
                try:
                    import cffsubr

                    sub_tt = TTFont(str(tmp_p))
                    try:
                        cffsubr.subroutinize(sub_tt)
                        sub_tt.save(str(tmp_p))
                    finally:
                        sub_tt.close()
                except Exception as e:
                    print(f"[Warning] cffsubr subroutinize skipped for merged font: {e}", flush=True)
                    tt.save(str(tmp_p))
    finally:
        tt.close()

    verify_hard_keep_point_for_point(base_p, out_p)
    return {
        "missing_injected": len(missing_cmds),
        "variants_replaced": len(variant_cmds),
        "total_injected": len(added_map),
    }
