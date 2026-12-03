"""Single-Pass SDF -> CFF Vectorizer (`single_pass`, migrated from v4.6)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace as dc_replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.spatial import cKDTree
from skimage.measure import find_contours

from cns.geometry.types import DrawCmd
from cns.vectorize.protocol import VecResult, register_vectorizer

CANVAS = 256
PAD_U = 96.0
UPX = (1000.0 + 2.0 * PAD_U) / CANVAS  # 4.65625 UPEM / px
ASC = 880.0


@dataclass
class VecParams:
    pre_sigma_px: float = 0.55
    upsample: int = 2
    step_u: float = 2.0
    smooth_iters: int = 4
    corner_win_u: float = 10.0
    corner_deg: float = 30.0
    corner_sharp_ratio: float = 0.60
    corner_hard_deg: float = 80.0
    line_min_len_u: float = 30.0
    axis_run_deg: float = 8.0
    diag_line_min_len_u: float = 80.0
    fillet_absorb_u: float = 14.0
    line_tol_u: float = 0.9
    fit_tol_u: float = 2.2
    axis_snap_deg: float = 2.5
    extrema_min_gap_u: float = 14.0
    verify_tol_u: float = 3.2
    min_island_u2: float = 140.0
    min_hole_u2: float = 110.0
    border_clear_px: int = 3
    integer_coords: bool = True


@dataclass
class Seg:
    kind: str
    p0: np.ndarray
    p3: np.ndarray
    c1: Optional[np.ndarray] = None
    c2: Optional[np.ndarray] = None
    smooth_start: bool = False
    smooth_end: bool = False


@dataclass
class VecStats:
    contours: int = 0
    lines: int = 0
    curves: int = 0
    axis_snapped: int = 0
    extrema_splits: int = 0
    corners: int = 0
    refits: int = 0
    dropped_specks: int = 0
    dropped_pinholes: int = 0
    max_dev_u: float = 0.0
    p95_dev_u: float = 0.0
    contour_len_u: float = 0.0

    def as_dict(self) -> Dict[str, float]:
        return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


def signed_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _resample_closed(p: np.ndarray, step: float) -> np.ndarray:
    q = np.vstack([p, p[:1]])
    d = np.linalg.norm(np.diff(q, axis=0), axis=1)
    L = float(d.sum())
    if L < step * 4:
        return p
    s = np.concatenate([[0.0], np.cumsum(d)])
    n = max(8, int(round(L / step)))
    t = np.linspace(0.0, L, n, endpoint=False)
    x = np.interp(t, s, q[:, 0])
    y = np.interp(t, s, q[:, 1])
    return np.stack([x, y], axis=1)


def _turn_angle(p: np.ndarray, k: int) -> np.ndarray:
    n = len(p)
    a = p - np.roll(p, k, axis=0)
    b = np.roll(p, -k, axis=0) - p
    na = np.linalg.norm(a, axis=1) + 1e-9
    nb = np.linalg.norm(b, axis=1) + 1e-9
    c = np.clip((a * b).sum(1) / (na * nb), -1.0, 1.0)
    return np.degrees(np.arccos(c)) if n else np.zeros(0)


def _detect_corners(p: np.ndarray, prm: VecParams) -> List[int]:
    n = len(p)
    k = max(2, int(round(prm.corner_win_u / prm.step_u)))
    if n < 4 * k:
        return []
    a1 = _turn_angle(p, k)
    a2 = _turn_angle(p, 2 * k)
    cand = ((a1 >= prm.corner_deg) & (a1 >= prm.corner_sharp_ratio * a2)) | (a1 >= prm.corner_hard_deg)
    idx = np.where(cand)[0]
    corners: List[int] = []
    for i in idx:
        win = [(i + j) % n for j in range(-k, k + 1)]
        if a1[i] >= a1[win].max() - 1e-9:
            if not corners or min(min(abs(i - c), n - abs(i - c)) for c in corners) > 2 * k:
                corners.append(int(i))
    return sorted(corners)


def _taubin_open(seg: np.ndarray, iters: int, lam: float = 0.5, mu: float = -0.52, half_win: int = 3) -> np.ndarray:
    n = len(seg)
    if n < 5 or iters <= 0:
        return seg
    p = seg.astype(np.float64, copy=True)
    m = max(1, int(half_win))
    has_interior = n > 2 * m
    b_left = min(m, n - 1)
    b_right_start = max(b_left, n - m)
    inv_2m = 1.0 / (2.0 * m)
    for _ in range(iters):
        for w in (lam, mu):
            q = p.copy()
            if has_interior:
                acc = np.zeros((n - 2 * m, 2), dtype=np.float64)
                for k in range(1, m + 1):
                    acc += q[m - k : n - m - k] + q[m + k : n - m + k]
                p[m : n - m] = q[m : n - m] + w * (acc * inv_2m - q[m : n - m])
            for i in range(1, b_left):
                r = min(m, i, n - 1 - i)
                acc_pt = q[i - r : i].sum(axis=0) + q[i + 1 : i + r + 1].sum(axis=0)
                p[i] = q[i] + w * (acc_pt / (2.0 * r) - q[i])
            for i in range(b_right_start, n - 1):
                r = min(m, i, n - 1 - i)
                acc_pt = q[i - r : i].sum(axis=0) + q[i + 1 : i + r + 1].sum(axis=0)
                p[i] = q[i] + w * (acc_pt / (2.0 * r) - q[i])
    return p


def _taubin_closed(p: np.ndarray, iters: int, lam: float = 0.5, mu: float = -0.52, half_win: int = 3) -> np.ndarray:
    n = len(p)
    if n < 6 or iters <= 0:
        return p.astype(np.float64, copy=True)
    q = p.astype(np.float64, copy=True)
    m = max(1, min(int(half_win), n // 4))
    for _ in range(iters):
        for w in (lam, mu):
            acc = np.zeros_like(q)
            for k in range(1, m + 1):
                acc += np.roll(q, k, axis=0) + np.roll(q, -k, axis=0)
            lap = acc / (2.0 * m) - q
            q = q + w * lap
    return q


def _line_dev(seg: np.ndarray) -> float:
    x0 = float(seg[0, 0])
    y0 = float(seg[0, 1])
    vx = float(seg[-1, 0]) - x0
    vy = float(seg[-1, 1]) - y0
    L = math.hypot(vx, vy)
    if L < 1e-6:
        dx = seg[:, 0] - x0
        dy = seg[:, 1] - y0
        return float(np.sqrt(dx * dx + dy * dy).max())
    nx = -vy / L
    ny = vx / L
    d = (seg[:, 0] - x0) * nx + (seg[:, 1] - y0) * ny
    return float(np.abs(d).max())


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.array([1.0, 0.0])


def _end_tangent(
    seg: np.ndarray, at_start: bool, span_u: float = 12.0, step: float = 2.0, skip_u: float = 3.0
) -> np.ndarray:
    n = len(seg)
    m = max(1, min(n - 1, int(round(span_u / step))))
    k = min(m - 1, int(round(skip_u / step))) if m > 2 else 0
    if at_start:
        return _unit(seg[m] - seg[k]) if m > k else _unit(seg[-1] - seg[0])
    return _unit(seg[n - 1 - k] - seg[n - 1 - m]) if m > k else _unit(seg[-1] - seg[0])


def _bez(p0, c1, c2, p3, t):
    t = t[:, None]
    u = 1.0 - t
    return u ** 3 * p0 + 3 * u * u * t * c1 + 3 * u * t * t * c2 + t ** 3 * p3


def _bez_d1(p0, c1, c2, p3, t):
    t = t[:, None]
    u = 1.0 - t
    return 3 * u * u * (c1 - p0) + 6 * u * t * (c2 - c1) + 3 * t * t * (p3 - c2)


def _bez_d2(p0, c1, c2, p3, t):
    t = t[:, None]
    return 6 * (1 - t) * (c2 - 2 * c1 + p0) + 6 * t * (p3 - 2 * c2 + c1)


def _chord_param(pts: np.ndarray) -> np.ndarray:
    d = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(pts))


def _gen_bezier(pts: np.ndarray, u: np.ndarray, t0: np.ndarray, t1: np.ndarray):
    p0, p3 = pts[0], pts[-1]
    A1 = t0[None, :] * (3 * (1 - u) ** 2 * u)[:, None]
    A2 = t1[None, :] * (3 * (1 - u) * u ** 2)[:, None]
    C = np.array([[np.sum(A1 * A1), np.sum(A1 * A2)], [np.sum(A1 * A2), np.sum(A2 * A2)]])
    tmp = pts - _bez(p0, p0, p3, p3, u)
    X = np.array([np.sum(A1 * tmp), np.sum(A2 * tmp)])
    det = C[0, 0] * C[1, 1] - C[0, 1] * C[1, 0]
    seg_len = float(np.linalg.norm(p3 - p0))
    if abs(det) > 1e-12:
        a1 = (X[0] * C[1, 1] - X[1] * C[0, 1]) / det
        a2 = (C[0, 0] * X[1] - C[1, 0] * X[0]) / det
    else:
        a1 = a2 = seg_len / 3.0
    eps = 1e-6 * max(seg_len, 1.0)
    if a1 < eps or a2 < eps or a1 > 1.5 * seg_len + 4 or a2 > 1.5 * seg_len + 4:
        a1 = a2 = seg_len / 3.0
    return p0, p0 + a1 * t0, p3 + a2 * t1, p3


def _max_err(pts, bez, u):
    q = _bez(*bez, u)
    d = np.linalg.norm(q - pts, axis=1)
    i = int(np.argmax(d))
    return float(d[i]), i


def _reparam(pts, bez, u):
    q = _bez(*bez, u)
    d1 = _bez_d1(*bez, u)
    d2 = _bez_d2(*bez, u)
    num = ((q - pts) * d1).sum(1)
    den = (d1 * d1).sum(1) + ((q - pts) * d2).sum(1)
    nu = u - np.where(np.abs(den) > 1e-9, num / den, 0.0)
    nu = np.clip(nu, 0.0, 1.0)
    nu[0], nu[-1] = 0.0, 1.0
    return np.maximum.accumulate(nu)


def _fit_cubic(pts: np.ndarray, t0: np.ndarray, t1: np.ndarray, tol: float, depth: int = 0) -> List[Seg]:
    n = len(pts)
    chord_len = float(np.linalg.norm(pts[-1] - pts[0]))
    if n == 2:
        L = chord_len / 3.0
        return [Seg("C", pts[0].copy(), pts[-1].copy(), pts[0] + L * t0, pts[-1] + L * t1)]
    if chord_len < 1e-6:
        if n >= 6 and depth < 7:
            mid = n // 2
            tc = _unit(pts[mid - 1] - pts[min(n - 1, mid + 1)])
            left = _fit_cubic(pts[: mid + 1], t0, tc, tol, depth + 1)
            right = _fit_cubic(pts[mid:], -tc, t1, tol, depth + 1)
            left[-1].smooth_end = True
            right[0].smooth_start = True
            return left + right
        L = chord_len / 3.0
        return [Seg("C", pts[0].copy(), pts[-1].copy(), pts[0] + L * t0, pts[-1] + L * t1)]
    u = _chord_param(pts)
    bez = _gen_bezier(pts, u, t0, t1)
    err, split = _max_err(pts, bez, u)
    if err <= tol:
        return [Seg("C", bez[0].copy(), bez[3].copy(), bez[1], bez[2])]
    if err <= tol * 4.0:
        for _ in range(4):
            u = _reparam(pts, bez, u)
            bez = _gen_bezier(pts, u, t0, t1)
            err, split = _max_err(pts, bez, u)
            if err <= tol:
                return [Seg("C", bez[0].copy(), bez[3].copy(), bez[1], bez[2])]
    if depth >= 7 or n < 6:
        return [Seg("C", bez[0].copy(), bez[3].copy(), bez[1], bez[2])]
    edge = max(2, min(6, n // 4))
    split = int(np.clip(split, edge, n - 1 - edge))
    tc = _unit(pts[split - 1] - pts[split + 1])
    left = _fit_cubic(pts[: split + 1], t0, tc, tol, depth + 1)
    right = _fit_cubic(pts[split:], -tc, t1, tol, depth + 1)
    left[-1].smooth_end = True
    right[0].smooth_start = True
    return left + right


def _straight_runs(seg: np.ndarray, prm: VecParams) -> List[Tuple[int, int]]:
    n = len(seg)
    m = max(2, int(round(10.0 / prm.step_u)))
    if n < 2 * m + 2:
        return []
    win_len = 2 * m + 1
    W = sliding_window_view(seg, win_len, axis=0)
    wx = W[:, 0, :]
    wy = W[:, 1, :]
    x0 = wx[:, 0]
    y0 = wy[:, 0]
    vx = wx[:, -1] - x0
    vy = wy[:, -1] - y0
    L_win = np.hypot(vx, vy)
    safe_L = np.where(L_win >= 1e-6, L_win, 1.0)
    nx = -vy / safe_L
    ny = vx / safe_L
    dx = wx - x0[:, None]
    dy = wy - y0[:, None]
    perp_dev = np.abs(dx * nx[:, None] + dy * ny[:, None]).max(axis=1)
    if np.any(L_win < 1e-6):
        deg_mask = L_win < 1e-6
        perp_dev[deg_mask] = np.hypot(dx[deg_mask], dy[deg_mask]).max(axis=1)

    good = np.flatnonzero(perp_dev <= 0.45)
    if len(good) == 0:
        return []
    diff = np.zeros(n + 1, dtype=np.int32)
    np.add.at(diff, good, 1)
    np.add.at(diff, good + win_len, -1)
    flag = np.cumsum(diff[:-1]) > 0

    runs: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if not flag[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flag[j + 1]:
            j += 1
        a, b = i, j
        cur_dev = _line_dev(seg[a : b + 1])
        while b - a >= 2:
            L = math.hypot(float(seg[b, 0] - seg[a, 0]), float(seg[b, 1] - seg[a, 1]))
            if cur_dev <= prm.line_tol_u + 0.003 * L:
                break
            dev_l = _line_dev(seg[a + 1 : b + 1])
            dev_r = _line_dev(seg[a:b])
            if dev_l < dev_r:
                a += 1
                cur_dev = dev_l
            else:
                b -= 1
                cur_dev = dev_r
        vx_f = float(seg[b, 0] - seg[a, 0])
        vy_f = float(seg[b, 1] - seg[a, 1])
        L = math.hypot(vx_f, vy_f)
        if L > 1e-6:
            ang = math.degrees(math.atan2(abs(vy_f), abs(vx_f)))
            near_axis = ang <= prm.axis_run_deg or ang >= 90.0 - prm.axis_run_deg
            very_straight = L >= prm.diag_line_min_len_u and cur_dev <= 0.6 + 0.002 * L
            if (near_axis and L >= prm.line_min_len_u) or very_straight:
                runs.append((a, b))
        i = j + 1
    return runs


def _extrema_splits(seg: np.ndarray, prm: VecParams) -> List[Tuple[int, np.ndarray]]:
    n = len(seg)
    if n < 8:
        return []
    d = np.gradient(seg, axis=0)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(seg, axis=0), axis=1))])
    L = s[-1]
    out: List[Tuple[int, np.ndarray]] = []
    for axis in (0, 1):
        comp = d[:, axis]
        sg = np.sign(comp)
        for i in range(1, n - 1):
            if sg[i - 1] != 0 and sg[i] != 0 and sg[i - 1] != sg[i]:
                if s[i] < prm.extrema_min_gap_u or L - s[i] < prm.extrema_min_gap_u:
                    continue
                other = 1 - axis
                tdir = np.zeros(2)
                tdir[other] = 1.0 if d[i, other] >= 0 else -1.0
                w = max(2, int(round(8.0 / prm.step_u)))
                lo, hi = max(0, i - w), min(n - 1, i + w)
                bulge = abs(seg[i, axis] - 0.5 * (seg[lo, axis] + seg[hi, axis]))
                if bulge < 0.6:
                    continue
                out.append((i, tdir))
    out.sort(key=lambda t: t[0])
    pruned: List[Tuple[int, np.ndarray]] = []
    for i, t in out:
        if pruned and s[i] - s[pruned[-1][0]] < prm.extrema_min_gap_u:
            continue
        pruned.append((i, t))
    return pruned


def _try_single_cubic(pts: np.ndarray, t0: np.ndarray, t1: np.ndarray, tol: float) -> Optional[Seg]:
    if len(pts) < 2:
        return None
    chord = float(np.linalg.norm(pts[-1] - pts[0]))
    if len(pts) == 2:
        if chord < 1e-6:
            return None
        L = chord / 3.0
        return Seg("C", pts[0].copy(), pts[-1].copy(), pts[0] + L * t0, pts[-1] + L * t1)
    if chord < 1e-3:
        return None
    u = _chord_param(pts)
    bez = _gen_bezier(pts, u, t0, t1)
    err, _ = _max_err(pts, bez, u)
    if err <= tol:
        return Seg("C", bez[0].copy(), bez[3].copy(), bez[1], bez[2])
    if err <= tol * 3.0:
        for _ in range(4):
            u = _reparam(pts, bez, u)
            bez = _gen_bezier(pts, u, t0, t1)
            err, _ = _max_err(pts, bez, u)
            if err <= tol:
                return Seg("C", bez[0].copy(), bez[3].copy(), bez[1], bez[2])
    return None


def _fit_section(
    seg: np.ndarray,
    prm: VecParams,
    st: VecStats,
    t_start: Optional[np.ndarray] = None,
    t_end: Optional[np.ndarray] = None,
) -> List[Seg]:
    if len(seg) < 2:
        return []
    L = float(np.sum(np.linalg.norm(np.diff(seg, axis=0), axis=1)))
    chord = float(np.linalg.norm(seg[-1] - seg[0]))
    if len(seg) <= 3 or (
        chord >= 4.0 and _line_dev(seg) <= prm.line_tol_u + 0.003 * chord and L <= chord * 1.01 + 1.0
    ):
        return [Seg("L", seg[0].copy(), seg[-1].copy())]

    pieces: List[Tuple[str, int, int]] = []
    runs = _straight_runs(seg, prm)
    cur = 0
    for a, b in runs:
        if a > cur:
            pieces.append(("C", cur, a))
        pieces.append(("L", a, b))
        cur = b
    if cur < len(seg) - 1:
        pieces.append(("C", cur, len(seg) - 1))

    out: List[Seg] = []
    for pi, (kind, a, b) in enumerate(pieces):
        sub = seg[a : b + 1]
        if kind == "L":
            out.append(
                Seg(
                    "L",
                    sub[0].copy(),
                    sub[-1].copy(),
                    smooth_start=(pi > 0),
                    smooth_end=(pi < len(pieces) - 1),
                )
            )
            continue
        if pi > 0 and pieces[pi - 1][0] == "L":
            pa, pb = pieces[pi - 1][1], pieces[pi - 1][2]
            t0 = _unit(seg[pb] - seg[pa])
            sm0 = True
        else:
            t0 = t_start if (t_start is not None and a == 0) else _end_tangent(sub, True, step=prm.step_u)
            sm0 = t_start is not None and a == 0
        if pi < len(pieces) - 1 and pieces[pi + 1][0] == "L":
            pa, pb = pieces[pi + 1][1], pieces[pi + 1][2]
            t1 = -_unit(seg[pb] - seg[pa])
            sm1 = True
        else:
            t1 = (
                (-t_end)
                if (t_end is not None and b == len(seg) - 1)
                else -_end_tangent(sub, False, step=prm.step_u)
            )
            sm1 = t_end is not None and b == len(seg) - 1

        whole_seg = _try_single_cubic(sub, _unit(t0), _unit(t1), prm.fit_tol_u)
        if whole_seg is not None:
            whole_seg.smooth_start = sm0
            whole_seg.smooth_end = sm1
            out.append(whole_seg)
            continue

        ex = _extrema_splits(sub, prm)
        cuts = [0] + [i for i, _ in ex] + [len(sub) - 1]
        tans = [t0] + [t for _, t in ex] + [None]
        st.extrema_splits += len(ex)
        segs_piece: List[Seg] = []
        for ci in range(len(cuts) - 1):
            ia, ib = cuts[ci], cuts[ci + 1]
            part = sub[ia : ib + 1]
            ta = tans[ci]
            tb = t1 if ci == len(cuts) - 2 else -tans[ci + 1]
            fitted = _fit_cubic(part, _unit(ta), _unit(tb), prm.fit_tol_u)
            if ci > 0:
                fitted[0].smooth_start = True
            if ci < len(cuts) - 2:
                fitted[-1].smooth_end = True
            segs_piece.extend(fitted)
        segs_piece[0].smooth_start = segs_piece[0].smooth_start or sm0
        segs_piece[-1].smooth_end = segs_piece[-1].smooth_end or sm1
        out.extend(segs_piece)
    return _absorb_fillets(out, prm, closed=False)


def _seg_len(s: Seg) -> float:
    return float(np.linalg.norm(s.p3 - s.p0))


def _absorb_fillets(segs: List[Seg], prm: VecParams, closed: bool = False) -> List[Seg]:
    if len(segs) <= 1:
        return segs
    out = list(segs)
    changed = True
    while changed and len(out) > 1:
        changed = False
        n = len(out)
        for i, s in enumerate(out):
            if s.kind != "C" or _seg_len(s) >= prm.fillet_absorb_u:
                continue
            prev = out[(i - 1) % n] if (closed or i > 0) else None
            nxt = out[(i + 1) % n] if (closed or i + 1 < n) else None
            if prev is None and nxt is not None and nxt.kind == "L":
                nxt.p0 = s.p0.copy()
                nxt.smooth_start = False
                out.pop(i)
                changed = True
                break
            if nxt is None and prev is not None and prev.kind == "L":
                prev.p3 = s.p3.copy()
                prev.smooth_end = False
                out.pop(i)
                changed = True
                break
            if prev is not None and nxt is not None and prev.kind == "L" and nxt.kind == "L":
                d1 = _unit(prev.p3 - prev.p0)
                d2 = _unit(nxt.p3 - nxt.p0)
                den = d1[0] * d2[1] - d1[1] * d2[0]
                if abs(den) > 0.2:
                    t = ((nxt.p0 - prev.p3)[0] * d2[1] - (nxt.p0 - prev.p3)[1] * d2[0]) / den
                    x = prev.p3 + t * d1
                    if float(np.linalg.norm(x - s.p0)) <= 2.0 * prm.fillet_absorb_u:
                        prev.p3 = x.copy()
                        nxt.p0 = x.copy()
                        prev.smooth_end = False
                        nxt.smooth_start = False
                        out.pop(i)
                        changed = True
                        break
            if prev is not None and nxt is not None and (prev.kind == "C" or nxt.kind == "C"):
                stub_len = _seg_len(s)
                if (
                    stub_len < 0.75 * prm.fillet_absorb_u
                    and _seg_len(prev) > 2.0 * stub_len
                    and _seg_len(nxt) > 2.0 * stub_len
                ):
                    mid = 0.5 * (s.p0 + s.p3)
                    join: Optional[np.ndarray] = None
                    if prev.kind == "L" and nxt.kind == "C":
                        u_prev = _unit(prev.p3 - prev.p0)
                        proj = prev.p0 + float(np.dot(mid - prev.p0, u_prev)) * u_prev
                        if float(np.linalg.norm(proj - prev.p3)) <= 1.5 * prm.fillet_absorb_u:
                            join = proj
                    elif prev.kind == "C" and nxt.kind == "L":
                        u_nxt = _unit(nxt.p3 - nxt.p0)
                        proj = nxt.p0 + float(np.dot(mid - nxt.p0, u_nxt)) * u_nxt
                        if float(np.linalg.norm(proj - nxt.p0)) <= 1.5 * prm.fillet_absorb_u:
                            join = proj
                    else:
                        t_in = _unit(prev.p3 - (prev.c2 if prev.c2 is not None else prev.p0))
                        t_out = _unit((nxt.c1 if nxt.c1 is not None else nxt.p3) - nxt.p0)
                        den = t_in[0] * t_out[1] - t_in[1] * t_out[0]
                        if abs(den) > 0.25:
                            tau = ((nxt.p0 - prev.p3)[0] * t_out[1] - (nxt.p0 - prev.p3)[1] * t_out[0]) / den
                            cand_x = prev.p3 + tau * t_in
                            if float(np.linalg.norm(cand_x - mid)) <= 1.2 * prm.fillet_absorb_u:
                                join = cand_x
                        if join is None:
                            join = mid

                    if join is not None:
                        d_prev = join - prev.p3
                        d_nxt = join - nxt.p0
                        prev.p3 = join.copy()
                        if prev.kind == "C" and prev.c2 is not None:
                            prev.c2 = prev.c2 + 0.5 * d_prev
                        nxt.p0 = join.copy()
                        if nxt.kind == "C" and nxt.c1 is not None:
                            nxt.c1 = nxt.c1 + 0.5 * d_nxt
                        prev.smooth_end = False
                        nxt.smooth_start = False
                        out.pop(i)
                        changed = True
                        break
    return out


def _snap_axis(segs: List[Seg], prm: VecParams, st: VecStats) -> None:
    n = len(segs)
    tan_thr = math.tan(math.radians(prm.axis_snap_deg))
    for i, s in enumerate(segs):
        if s.kind != "L":
            continue
        v = s.p3 - s.p0
        L = float(np.linalg.norm(v))
        if L < 12.0:
            continue
        horiz = abs(v[1]) <= tan_thr * abs(v[0])
        vert = abs(v[0]) <= tan_thr * abs(v[1])
        if not (horiz or vert):
            continue
        ax = 1 if horiz else 0
        m = 0.5 * (s.p0[ax] + s.p3[ax])
        d0 = m - s.p0[ax]
        d3 = m - s.p3[ax]
        prev = segs[(i - 1) % n]
        nxt = segs[(i + 1) % n]
        s.p0 = s.p0.copy()
        s.p0[ax] = m
        s.p3 = s.p3.copy()
        s.p3[ax] = m
        prev.p3 = s.p0.copy()
        if prev.kind == "C" and prev.c2 is not None:
            prev.c2 = prev.c2.copy()
            prev.c2[ax] += d0
        nxt.p0 = s.p3.copy()
        if nxt.kind == "C" and nxt.c1 is not None:
            nxt.c1 = nxt.c1.copy()
            nxt.c1[ax] += d3
        u = _unit(s.p3 - s.p0)
        if prev.kind == "C" and prev.c2 is not None and s.smooth_start:
            prev.c2 = s.p0 - float(np.linalg.norm(s.p0 - prev.c2)) * u
        if nxt.kind == "C" and nxt.c1 is not None and s.smooth_end:
            nxt.c1 = s.p3 + float(np.linalg.norm(nxt.c1 - s.p3)) * u
        st.axis_snapped += 1


def _sample_segs(segs: List[Seg], step: float = 0.8) -> np.ndarray:
    out = []
    for s in segs:
        if s.kind == "L":
            L = float(np.linalg.norm(s.p3 - s.p0))
            k = max(2, int(L / step) + 1)
            t = np.linspace(0, 1, k)[:, None]
            out.append(s.p0 + t * (s.p3 - s.p0))
        else:
            L = float(
                np.linalg.norm(s.c1 - s.p0) + np.linalg.norm(s.c2 - s.c1) + np.linalg.norm(s.p3 - s.c2)
            )
            k = max(3, int(L / step) + 1)
            out.append(_bez(s.p0, s.c1, s.c2, s.p3, np.linspace(0, 1, k)))
    return np.vstack(out) if out else np.zeros((0, 2))


def _fit_closed(p: np.ndarray, prm: VecParams, st: VecStats, smooth_iters: int) -> List[Seg]:
    corners = _detect_corners(p, prm)
    n = len(p)
    if len(corners) == 0:
        ps = _taubin_closed(p, smooth_iters)
        xs, ys = ps[:, 0], ps[:, 1]
        cut = sorted({int(np.argmin(xs)), int(np.argmax(xs)), int(np.argmin(ys)), int(np.argmax(ys))})
        segs: List[Seg] = []
        for k in range(len(cut)):
            a, b = cut[k], cut[(k + 1) % len(cut)]
            idx = [(a + j) % n for j in range(((b - a) % n) + 1)] if len(cut) > 1 else list(range(n)) + [0]
            sub = ps[idx]
            ta = np.array([0.0, 1.0]) if a in (int(np.argmin(xs)), int(np.argmax(xs))) else np.array([1.0, 0.0])
            ta = ta if float(np.dot(ta, sub[min(2, len(sub) - 1)] - sub[0])) >= 0 else -ta
            tb = np.array([0.0, 1.0]) if b in (int(np.argmin(xs)), int(np.argmax(xs))) else np.array([1.0, 0.0])
            tb = tb if float(np.dot(tb, sub[-1] - sub[max(0, len(sub) - 3)])) >= 0 else -tb
            f = _fit_cubic(sub, ta, -tb, prm.fit_tol_u)
            f[0].smooth_start = True
            f[-1].smooth_end = True
            segs.extend(f)
        return segs
    if len(corners) == 1:
        c0 = corners[0]
        p_rot = np.roll(p, -c0, axis=0)
        ps_open = _taubin_open(np.vstack([p_rot, p_rot[:1]]), smooth_iters)
        ps_rot = ps_open[:-1]
        dists = np.linalg.norm(ps_rot - ps_rot[0], axis=1)
        c_opp = int(np.argmax(dists))
        if 2 <= c_opp <= n - 2:
            st.corners += 1
            w_tan = min(3, c_opp, n - c_opp)
            t_apex = _unit(ps_rot[c_opp + w_tan] - ps_rot[c_opp - w_tan])
            sub1 = ps_open[: c_opp + 1]
            sub2 = ps_open[c_opp:]
            segs1 = _fit_section(sub1, prm, st, t_end=t_apex)
            segs2 = _fit_section(sub2, prm, st, t_start=t_apex)
            if segs1 and segs2:
                segs1[-1].smooth_end = True
                segs2[0].smooth_start = True
                return segs1 + segs2
    st.corners += len(corners)
    segs = []
    for k in range(len(corners)):
        a, b = corners[k], corners[(k + 1) % len(corners)]
        cnt = (b - a) % n if len(corners) > 1 else n
        idx = [(a + j) % n for j in range(cnt + 1)]
        sub = _taubin_open(p[idx], smooth_iters)
        segs.extend(_fit_section(sub, prm, st))
    return segs


def _segs_to_cmds(segs: List[Seg], integer: bool) -> List[DrawCmd]:
    def r(pt):
        return (
            (float(round(pt[0])), float(round(pt[1])))
            if integer
            else (round(float(pt[0]), 1), round(float(pt[1]), 1))
        )

    cmds: List[DrawCmd] = [("moveTo", [r(segs[0].p0)])]
    last = r(segs[0].p0)
    for s in segs:
        e = r(s.p3)
        if s.kind == "L":
            if e != last:
                cmds.append(("lineTo", [e]))
        else:
            cmds.append(("curveTo", [r(s.c1), r(s.c2), e]))
        last = e
    cmds.append(("closePath", []))
    return cmds


def sdf_iso_contours_upem(
    sdf: np.ndarray,
    prm: VecParams,
    *,
    padding: float = PAD_U,
    ascender: float = ASC,
) -> List[np.ndarray]:
    """Sub-pixel zero-level contours of a `[-1, 1]` SDF (`+` inside) mapped to UPEM (y up)."""
    s = np.asarray(sdf, dtype=np.float32).copy()
    if s.ndim != 2 or min(s.shape) < 2:
        raise ValueError(f"Expected 2D SDF array with shape >= (2, 2), got {s.shape}")
    n_in = s.shape[0]
    upx = (1000.0 + 2.0 * padding) / float(n_in)
    bc = int(getattr(prm, "border_clear_px", 0))
    if bc > 0 and s.shape[0] > 2 * bc and s.shape[1] > 2 * bc:
        s[:bc, :] = -1.0
        s[-bc:, :] = -1.0
        s[:, :bc] = -1.0
        s[:, -bc:] = -1.0
    if prm.pre_sigma_px > 0:
        s = cv2.GaussianBlur(s, (0, 0), sigmaX=float(prm.pre_sigma_px), borderType=cv2.BORDER_REPLICATE)
    up = max(1, int(prm.upsample))
    if up > 1:
        s = cv2.resize(s, (s.shape[1] * up, s.shape[0] * up), interpolation=cv2.INTER_CUBIC)
    pad = 2
    sp = np.pad(s, pad, mode="constant", constant_values=-1.0)
    out = []
    for rc in find_contours(sp, 0.0):
        if len(rc) < 6:
            continue
        r = rc[:, 0] - pad
        c = rc[:, 1] - pad
        if up > 1:
            px = (c + 0.5) / float(up) - 0.25
            py = (r + 0.5) / float(up) - 0.25
        else:
            px = c + 0.25
            py = r + 0.25
        x = px * upx - padding
        y = (ascender + padding) - py * upx
        pts = np.stack([x, y], axis=1)
        if np.linalg.norm(pts[0] - pts[-1]) < 1e-6:
            pts = pts[:-1]
        out.append(pts)
    return out


def _point_in_poly(pt: np.ndarray, poly: np.ndarray) -> bool:
    x, y = float(pt[0]), float(pt[1])
    xs, ys = poly[:, 0], poly[:, 1]
    xs2, ys2 = np.roll(xs, -1), np.roll(ys, -1)
    cond = (ys > y) != (ys2 > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xint = xs + (y - ys) * (xs2 - xs) / (ys2 - ys)
    return bool(np.count_nonzero(cond & (x < xint)) % 2 == 1)


def _nesting_depths(polys: List[np.ndarray]) -> List[int]:
    areas = [abs(signed_area(p)) for p in polys]
    bbs = [(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for p in polys]
    depths = []
    for i, p in enumerate(polys):
        probe = p[len(p) // 3]
        d = 0
        for j in range(len(polys)):
            if j == i or areas[j] <= areas[i]:
                continue
            b = bbs[j]
            if not (b[0] <= probe[0] <= b[2] and b[1] <= probe[1] <= b[3]):
                continue
            if _point_in_poly(probe, polys[j]):
                d += 1
        depths.append(d)
    return depths


def polylines_to_cmds(
    polys: List[np.ndarray],
    prm: Optional[VecParams] = None,
    st: Optional[VecStats] = None,
) -> Tuple[List[DrawCmd], VecStats]:
    prm = prm or VecParams()
    st = st or VecStats()
    rs = [_resample_closed(p, prm.step_u) for p in polys if len(p) >= 4]
    rs = [p for p in rs if len(p) >= 6]
    if not rs:
        return [], st
    depths = _nesting_depths(rs)
    keep: List[Tuple[np.ndarray, int]] = []
    for p, d in zip(rs, depths):
        a = abs(signed_area(p))
        if (
            float(p[:, 0].max()) <= -80.0
            or float(p[:, 0].min()) >= 1080.0
            or float(p[:, 1].max()) <= -200.0
            or float(p[:, 1].min()) >= 960.0
        ):
            st.dropped_specks += 1
            continue
        if d % 2 == 0 and a < prm.min_island_u2:
            st.dropped_specks += 1
            continue
        if d % 2 == 1 and a < prm.min_hole_u2:
            st.dropped_pinholes += 1
            continue
        keep.append((p, d))
    all_cmds: List[DrawCmd] = []
    devs: List[np.ndarray] = []
    for p, d in keep:
        want_ccw = d % 2 == 0
        if (signed_area(p) > 0) != want_ccw:
            p = p[::-1].copy()
        st_c = VecStats()
        segs = _fit_closed(p, prm, st_c, prm.smooth_iters)
        if not segs:
            continue
        segs = _absorb_fillets(segs, prm, closed=True)
        if not segs:
            continue
        _snap_axis(segs, prm, st_c)
        samp = _sample_segs(segs)
        if len(samp) < 3:
            continue
        dv, _ = cKDTree(samp).query(p)
        if prm.smooth_iters > 0 and (
            float(np.percentile(dv, 95)) > prm.verify_tol_u * 0.85
            or float(dv.max()) > prm.verify_tol_u * 1.35
        ):
            st.refits += 1
            st_c2 = VecStats()
            segs2 = _fit_closed(p, prm, st_c2, 0)
            if segs2:
                segs2 = _absorb_fillets(segs2, prm, closed=True)
            if segs2:
                _snap_axis(segs2, prm, st_c2)
                samp2 = _sample_segs(segs2)
                if len(samp2) >= 3:
                    dv2, _ = cKDTree(samp2).query(p)
                    if float(dv2.max()) < float(dv.max()):
                        segs, samp, dv, st_c = segs2, samp2, dv2, st_c2
        c_cmds = _segs_to_cmds(segs, prm.integer_coords)
        if len(c_cmds) <= 2 or abs(signed_area(samp)) < 5.0:
            st.dropped_specks += 1
            continue
        devs.append(dv)
        st.contours += 1
        st.corners += st_c.corners
        st.extrema_splits += st_c.extrema_splits
        st.axis_snapped += st_c.axis_snapped
        st.lines += sum(1 for s in segs if s.kind == "L")
        st.curves += sum(1 for s in segs if s.kind == "C")
        st.contour_len_u += float(np.sum(np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)))
        all_cmds.extend(c_cmds)
    if devs:
        dd = np.concatenate(devs)
        st.max_dev_u = float(dd.max())
        st.p95_dev_u = float(np.percentile(dd, 95))
    return all_cmds, st


def sdf_to_cmds_single_pass(
    sdf: np.ndarray,
    prm: Optional[VecParams] = None,
    *,
    padding: float = PAD_U,
    ascender: float = ASC,
) -> Tuple[List[DrawCmd], Dict[str, float]]:
    """Main entry: `[-1, 1]` SDF (`+` inside) -> CFF DrawCmds (UPEM) + vectorization stats."""
    prm = prm or VecParams()
    polys = sdf_iso_contours_upem(sdf, prm, padding=padding, ascender=ascender)
    cmds, st = polylines_to_cmds(polys, prm)
    return cmds, st.as_dict()


def cmds_to_polylines(cmds: Sequence[DrawCmd], step: float = 1.5) -> List[np.ndarray]:
    """Flatten DrawCmds into closed polylines (UPEM), explicitly sampling implicit closePath segments."""
    polys: List[np.ndarray] = []
    chunks: List[np.ndarray] = []
    pos = (0.0, 0.0)
    start = (0.0, 0.0)

    def _flush() -> None:
        nonlocal chunks
        if chunks:
            arr = np.vstack(chunks)
            if len(arr) >= 3:
                polys.append(arr)
            chunks = []

    for op, cp in cmds:
        if op == "moveTo":
            _flush()
            p0 = cp[0]
            chunks = [np.array([[float(p0[0]), float(p0[1])]], dtype=np.float64)]
            pos = p0
            start = p0
        elif op == "lineTo":
            p1 = cp[0]
            dx, dy = float(p1[0]) - float(pos[0]), float(p1[1]) - float(pos[1])
            k = max(1, int(math.hypot(dx, dy) / step))
            t = np.linspace(0.0, 1.0, k + 1)[1:, None]
            chunks.append(
                np.array([float(pos[0]), float(pos[1])], dtype=np.float64)
                + t * np.array([dx, dy], dtype=np.float64)
            )
            pos = p1
        elif op == "curveTo":
            p0 = np.array(pos, dtype=np.float64)
            c1 = np.array(cp[0], dtype=np.float64)
            c2 = np.array(cp[1], dtype=np.float64)
            p3 = np.array(cp[2], dtype=np.float64)
            L = (
                math.hypot(c1[0] - p0[0], c1[1] - p0[1])
                + math.hypot(c2[0] - c1[0], c2[1] - c1[1])
                + math.hypot(p3[0] - c2[0], p3[1] - c2[1])
            )
            k = max(3, int(L / step))
            chunks.append(_bez(p0, c1, c2, p3, np.linspace(0.0, 1.0, k + 1)[1:]))
            pos = cp[2]
        elif op == "closePath":
            dx, dy = float(start[0]) - float(pos[0]), float(start[1]) - float(pos[1])
            dist_close = math.hypot(dx, dy)
            if dist_close > 1e-6:
                k = max(1, int(dist_close / step))
                t = np.linspace(0.0, 1.0, k + 1)[1:, None]
                chunks.append(
                    np.array([float(pos[0]), float(pos[1])], dtype=np.float64)
                    + t * np.array([dx, dy], dtype=np.float64)
                )
            pos = start
            _flush()
    _flush()
    out = []
    for p in polys:
        if math.hypot(float(p[0, 0] - p[-1, 0]), float(p[0, 1] - p[-1, 1])) < 1e-6:
            p = p[:-1]
        out.append(p)
    return out


@register_vectorizer("single_pass")
class SinglePassVectorizer:
    """Registered v4.6 single-pass SDF -> CFF vectorizer."""

    name: str = "single_pass"

    def __init__(
        self,
        params: Optional[VecParams] = None,
        *,
        padding: float = PAD_U,
        ascender: float = ASC,
        **param_overrides: Any,
    ) -> None:
        base_params = dc_replace(params) if params is not None else VecParams()
        if param_overrides:
            valid_fields = set(VecParams.__dataclass_fields__.keys())
            unknown = set(param_overrides) - valid_fields
            if unknown:
                raise TypeError(
                    f"SinglePassVectorizer got unexpected VecParams keyword(s): {sorted(unknown)}"
                )
            base_params = dc_replace(base_params, **param_overrides)
        self.params = base_params
        self.padding = padding
        self.ascender = ascender

    def vectorize(self, sdf: np.ndarray) -> VecResult:
        cmds, stats = sdf_to_cmds_single_pass(
            sdf, self.params, padding=self.padding, ascender=self.ascender
        )
        return VecResult(cmds=cmds, stats=stats)
