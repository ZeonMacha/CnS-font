"""Platform-independent outline extractors (HarfBuzz + Direct CFF RecordingPen)."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import uharfbuzz as hb
from fontTools.pens.qu2cuPen import Qu2CuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.ttLib import TTFont
from scipy.ndimage import distance_transform_edt as edt
from skimage.morphology import skeletonize

from cns.fonts.discovery import find_sc_ttc_index
from cns.geometry.contours import boolean_union_cmds
from cns.geometry.raster import rasterize_cmds
from cns.geometry.types import DrawCmd


class HBOutlineExtractor:
    """Extracts 1000-UPEM cubic Bézier outlines via HarfBuzz with explicit script/language."""

    def __init__(
        self,
        font_path: str | Path,
        ttc_index: int = 0,
        weight: Optional[int] = None,
    ) -> None:
        self.font_path = str(font_path)
        self.ttc_index = ttc_index
        self.weight = weight
        blob = hb.Blob.from_file_path(self.font_path)
        self.face = hb.Face(blob, ttc_index)
        self.font = hb.Font(self.face)
        self.font.scale = (1000, 1000)
        if weight is not None:
            self.font.set_variations({"wght": float(weight)})

        self._df = hb.DrawFuncs()
        self._df.set_move_to_func(lambda x, y, c: c.append(("moveTo", [(float(x), float(y))])))
        self._df.set_line_to_func(lambda x, y, c: c.append(("lineTo", [(float(x), float(y))])))
        self._df.set_cubic_to_func(
            lambda x1, y1, x2, y2, x3, y3, c: c.append(
                ("curveTo", [(float(x1), float(y1)), (float(x2), float(y2)), (float(x3), float(y3))])
            )
        )
        self._df.set_quadratic_to_func(self._quad_to_cubic)
        self._df.set_close_path_func(lambda c: c.append(("closePath", [])))
        self._cache: Dict[Tuple[str, str], Tuple[int, List[DrawCmd]]] = {}
        self._union_cache: Dict[Tuple[str, str], List[DrawCmd]] = {}
        self._lock = threading.RLock()

    def get_unioned_cmds(self, char: str, language: str = "zh-Hans") -> List[DrawCmd]:
        """Merge overlapping CFF2 sub-strokes into clean topological islands via pathops."""
        key = (char, language)
        with self._lock:
            if key not in self._union_cache:
                _, raw = self.get_gid_and_cmds(char, language)
                self._union_cache[key] = boolean_union_cmds([raw]) if raw else []
            return self._union_cache[key]

    @staticmethod
    def _quad_to_cubic(x1: float, y1: float, x2: float, y2: float, c: List[DrawCmd]) -> None:
        if c and c[-1][1]:
            x0, y0 = c[-1][1][-1]
        else:
            x0, y0 = x1, y1
        cx1 = x0 + (2.0 / 3.0) * (x1 - x0)
        cy1 = y0 + (2.0 / 3.0) * (y1 - y0)
        cx2 = x2 + (2.0 / 3.0) * (x1 - x2)
        cy2 = y2 + (2.0 / 3.0) * (y1 - y2)
        c.append(("curveTo", [(cx1, cy1), (cx2, cy2), (float(x2), float(y2))]))

    def shape_gid(self, char: str, language: str = "zh-Hans") -> int:
        buf = hb.Buffer()
        buf.add_str(char)
        buf.direction = "ltr"
        buf.script = "Hani"
        buf.language = language
        hb.shape(self.font, buf, {})
        infos = buf.glyph_infos
        return int(infos[0].codepoint) if infos else 0

    def get_gid_and_cmds(self, char: str, language: str = "zh-Hans") -> Tuple[int, List[DrawCmd]]:
        key = (char, language)
        with self._lock:
            if key not in self._cache:
                gid = self.shape_gid(char, language)
                cmds: List[DrawCmd] = []
                if gid > 0:
                    self.font.draw_glyph(gid, self._df, cmds)
                self._cache[key] = (gid, cmds)
            return self._cache[key]

    def get_cmds(self, char: str, unioned: bool = True, language: str = "zh-Hans") -> List[DrawCmd]:
        """Convenience wrapper: return raw or unioned DrawCmd list for a character."""
        if unioned:
            return self.get_unioned_cmds(char, language)
        return self.get_gid_and_cmds(char, language)[1]


class SansLightExtractor(HBOutlineExtractor):
    """Extracts 1000-UPEM `Noto Sans CJK` outlines via HarfBuzz (default `wght=300`, `zh-Hans`)."""

    def __init__(
        self,
        sans_font_path: str | Path,
        language: str = "zh-Hans",
        weight: Optional[int] = 300,
    ) -> None:
        if language == "ja":
            ttc_index = 0
        else:
            ttc_index = find_sc_ttc_index(sans_font_path)
        super().__init__(sans_font_path, ttc_index=ttc_index, weight=weight)
        self.default_language = language

    def get_cmds(
        self,
        char: str,
        unioned: bool = False,
        language: Optional[str] = None,
    ) -> List[DrawCmd]:
        lang = language or self.default_language
        if unioned:
            return self.get_unioned_cmds(char, lang)
        _, cmds = self.get_gid_and_cmds(char, lang)
        return cmds


class SkipProOutlineExtractor:
    """Direct 1000-UPEM cubic outline reader for `FOT-SkipPro-B.OTF` or any CFF/TTF font.

    TrueType quadratic `qCurveTo` contours are transparently converted to cubic `curveTo`
    so downstream CFF rasterizers/packagers always receive cubic `DrawCmd` invariants.
    """

    def __init__(self, otf_path: str | Path) -> None:
        self.otf_path = str(otf_path)
        self.tt = TTFont(self.otf_path)
        self.cmap: Dict[int, str] = self.tt.getBestCmap() or {}
        self.glyph_set = self.tt.getGlyphSet()
        self._cache: Dict[str, List[DrawCmd]] = {}
        self._lock = threading.RLock()
        self._closed = False

    def has_char(self, char: str) -> bool:
        return len(char) == 1 and ord(char) in self.cmap

    def get_cmds(self, char: str) -> List[DrawCmd]:
        if len(char) != 1:
            return []
        with self._lock:
            if char not in self._cache:
                cp = ord(char)
                if cp not in self.cmap:
                    self._cache[char] = []
                else:
                    rec = RecordingPen()
                    self.glyph_set[self.cmap[cp]].draw(rec)
                    raw_val = rec.value
                    if any(op == "qCurveTo" for op, _ in raw_val):
                        cubic_rec = RecordingPen()
                        rec.replay(Qu2CuPen(cubic_rec, max_err=0.5, all_cubic=True))
                        raw_val = cubic_rec.value
                    self._cache[char] = [
                        (op, [(float(x), float(y)) for x, y in pts]) for op, pts in raw_val
                    ]
            return self._cache[char]

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self.tt.close()

    def __enter__(self) -> "SkipProOutlineExtractor":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def measure_skippro_hv_halfwidths(
    skip_ext: SkipProOutlineExtractor,
    chars: List[str],
    sample_n: int = 150,
) -> Tuple[float, float]:
    """Measure calibrated SkipPro-B median horizontal & vertical half-widths (in UPEM)."""
    h_vals: List[float] = []
    v_vals: List[float] = []
    S = 192
    pad = 96.0
    upem_per_px = (1000.0 + 2.0 * pad) / S
    picked = [c for c in chars if skip_ext.has_char(c)][:sample_n]
    for ch in picked:
        m = rasterize_cmds(skip_ext.get_cmds(ch), canvas_size=S, padding=pad).astype(np.uint8)
        if not m.any():
            continue
        dt = edt(m) * upem_per_px
        skel = skeletonize(m > 0)
        ys, xs = np.where(skel)
        if len(ys) < 10:
            continue
        gx = cv2.Sobel(dt.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(dt.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        for y, x in zip(ys, xs):
            r = float(dt[y, x])
            if r < 12.0 or r > 90.0:
                continue
            ax, ay = abs(float(gx[y, x])), abs(float(gy[y, x]))
            if ay > 2.2 * ax:
                h_vals.append(r)
            elif ax > 2.2 * ay:
                v_vals.append(r)
    h_med = float(np.median(h_vals)) if h_vals else 28.0
    v_med = float(np.median(v_vals)) if v_vals else 39.0
    return h_med, v_med
