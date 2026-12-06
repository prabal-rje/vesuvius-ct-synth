"""Zero-blur discrete 2-ply vascular bundles, fine fibers, ply cracks, and Lchord gap fibers.

Replaces smooth Gaussian B-spline stripes and isotropic cotton-wool noise with strictly linear,
mass-conserving box integrals of discrete physical elements:
- Strip-seamed orthogonal 2-ply vascular bundles (recto along ``u``, verso along ``v`` with
  material-transported per-scroll twist) integrated via exact 3D ``plane_box_cdf`` slabs and
  the scanner marginal ``tau``.
- Fine sub-bundle fiber population resolving at L0/L1 and conserving exact mass at coarse levels.
- Localized transverse ply cracks (8-30 um) across 1.2 mm ribbon bands.
- Discrete loose and wall-to-wall bridging gap fibers inside empty air compartments using exact
  3D slab-clipped chord length ``Lchord`` mapped through ``J^-1`` from Dual3 gradients.

Mirrors ``src/vesuvius_synth/native/scroll_texture.h`` bit-for-bit.

File map:
- Constants & scalar primitives: SplitMix64 hash, exact 3D plane-box CDF, and slab integrals.
- Discrete ply fiber lattice: strip-seamed vascular bundles, fine fibers, and transverse cracks.
- Exact Lchord gap fibers: 3x3 inverse-Jacobian chord integrator for loose and bridging threads.
- Public vectorized wrappers: batch entry points matching ``pyramid.py`` and ``scroll_eval.c``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scan.scanner import KernelTables

# === Constants & scalar primitives ===

_U64_MASK: Final[int] = (1 << 64) - 1
_SM64_C1: Final[int] = 0x9E3779B97F4A7C15
_SM64_M1: Final[int] = 0xBF58476D1CE4E5B9
_SM64_M2: Final[int] = 0x94D049BB133111EB
_INV_2P20: Final[float] = 1.0 / float(1 << 20)
_MASK_20: Final[int] = 0xFFFFF
_DEGEN_W_EPS: Final[float] = 1.0e-12
_REL_DEGEN_TOL: Final[float] = 1.0e-3
_GL2_OFFSET: Final[float] = 0.5 / math.sqrt(3.0)
_TWO_PI: Final[float] = 2.0 * math.pi

_CH_BUNDLE: Final[int] = 601
_CH_CRACK: Final[int] = 602
_CH_GAP_FIBER: Final[int] = 604
_CH_V4_RENEWAL: Final[int] = 622

_L_STRIP_UM: Final[float] = 12_000.0
_J_STRIP: Final[float] = 0.35
_P_B_0814_UM: Final[float] = 185.0
_P_B_0009B_UM: Final[float] = 172.0
_J_BND_0814: Final[float] = 0.24
_J_BND_0009B: Final[float] = 0.14
_W_BND_0814_UM: Final[float] = 64.0
_W_BND_0009B_UM: Final[float] = 60.0
_L_SEG_0814_UM: Final[float] = 720.0
_L_SEG_0009B_UM: Final[float] = 820.0
_J_SEG: Final[float] = 0.30
_P_SEG_GAP_0814: Final[float] = 0.66
_P_SEG_GAP_0009B: Final[float] = 0.60
_G_SEG_LO_UM: Final[float] = 35.0
_G_SEG_HI_UM: Final[float] = 145.0
_SEG_KEEP_MEAN_0814: Final[float] = (
    1.0 - _P_SEG_GAP_0814 * (0.5 * (_G_SEG_LO_UM + _G_SEG_HI_UM)) / _L_SEG_0814_UM
)
_SEG_KEEP_MEAN_0009B: Final[float] = (
    1.0 - _P_SEG_GAP_0009B * (0.5 * (_G_SEG_LO_UM + _G_SEG_HI_UM)) / _L_SEG_0009B_UM
)
_INV_PITCH_FACTOR: Final[float] = math.log(1.14 / 0.86) / 0.28
_F_B_0814: Final[float] = (
    (_W_BND_0814_UM / _P_B_0814_UM) * _INV_PITCH_FACTOR * 0.84 * _SEG_KEEP_MEAN_0814
)
_F_B_0009B: Final[float] = (
    (_W_BND_0009B_UM / _P_B_0009B_UM) * _INV_PITCH_FACTOR * 0.84 * _SEG_KEEP_MEAN_0009B
)

_P_FINE_UM: Final[float] = 34.0
_J_FINE: Final[float] = 0.25
_W_FINE_MEAN_UM: Final[float] = 12.0
_L_FSEG_UM: Final[float] = 650.0
_J_FSEG: Final[float] = 0.30
_P_FSEG_GAP: Final[float] = 0.45
_G_FSEG_LO_UM: Final[float] = 15.0
_G_FSEG_HI_UM: Final[float] = 65.0
_F_FINE: Final[float] = (_W_FINE_MEAN_UM / _P_FINE_UM) * (1.0 - 0.45 * 40.0 / _L_FSEG_UM)

_S_CRACK_BAND_0814_UM: Final[float] = 410.0
_S_CRACK_BAND_0009B_UM: Final[float] = 440.0
_L_CRACK_T_0814_UM: Final[float] = 290.0
_L_CRACK_T_0009B_UM: Final[float] = 320.0
_J_CRACK_T: Final[float] = 0.35

_D_BND_0814: Final[float] = 0.63
_D_FIB_0814: Final[float] = 0.16
_M_PAR_0814: Final[float] = 1.0 - _D_BND_0814 * _F_B_0814 - _D_FIB_0814 * _F_FINE
_D_BND_0009B: Final[float] = 0.86
_D_FIB_0009B: Final[float] = 0.20
_M_PAR_0009B: Final[float] = 1.0 - _D_BND_0009B * _F_B_0009B - _D_FIB_0009B * _F_FINE

_L_GAP_CELL_UM: Final[float] = 450.0
_J_GAP_CELL: Final[float] = 0.22
_V5_F_PORE_MEAN: Final[float] = 0.68 * (62.0 / 148.0) * (62.0 / 148.0)
_V5_C_SPLIT_0814: Final[float] = 0.54
_V5_C_SPLIT_0009B: Final[float] = 0.44


@dataclass(frozen=True, slots=True)
class PlyTexParams:
    """Resolved family-specific parameters for the discrete 2-ply vascular bundle lattice."""

    p_b: float
    j_bnd: float
    w_bnd: float
    f_b: float
    d_bnd: float
    d_fib: float
    m_par: float
    p_crack: float
    w_crack_lo: float
    w_crack_hi: float
    s_crack_band: float
    l_crack_t: float
    l_seg: float
    p_seg_gap: float


def _v5_ply_params(is_pancake: bool, ply_tag: int) -> PlyTexParams:
    """Resolve V5t discrete bundle, pith pore, and transverse-split parameters for one ply."""
    p_b = 156.0 if is_pancake else 152.0
    w_bnd = 56.0
    l_seg = 360.0 if is_pancake else 340.0
    p_sg = 0.64 if is_pancake else 0.66
    seg_keep_v5 = 1.0 - p_sg * (32.0 + 110.0 / 2.7) / l_seg
    f_b = (w_bnd / p_b) * 0.84 * seg_keep_v5
    d_bnd = (0.64 * 0.72 if ply_tag == 1 else 0.64) if is_pancake else 0.56
    d_fib = 0.22
    c_pore = 0.92 if is_pancake else 0.78
    l_split = 210.0 if is_pancake else 195.0
    p_split = 0.84 if is_pancake else 0.85
    c_split = _V5_C_SPLIT_0009B if is_pancake else _V5_C_SPLIT_0814
    s_band = 235.0 if is_pancake else 230.0
    gap_lo_s = 22.0 if is_pancake else 25.0
    gap_sp_s = 105.0 if is_pancake else 110.0
    g_mean = p_split * (gap_lo_s + gap_sp_s / 2.7) / l_split
    m_par = 1.0 - d_bnd * f_b - d_fib * _F_FINE + c_pore * _V5_F_PORE_MEAN + c_split * g_mean
    return PlyTexParams(
        p_b=p_b,
        j_bnd=c_pore,
        w_bnd=w_bnd,
        f_b=f_b,
        d_bnd=d_bnd,
        d_fib=d_fib,
        m_par=m_par,
        p_crack=p_split,
        w_crack_lo=g_mean,
        w_crack_hi=gap_lo_s,
        s_crack_band=s_band,
        l_crack_t=l_split,
        l_seg=l_seg,
        p_seg_gap=p_sg,
    )


def _ply_params(
    is_pancake: bool, is_v4: bool = False, is_v5: bool = False, ply_tag: int = 0
) -> PlyTexParams:
    if is_v5:
        return _v5_ply_params(is_pancake, ply_tag)
    if is_v4:
        p_b = 165.0 if is_pancake else 140.0
        w_bnd = 58.0 if is_pancake else 64.0
        l_seg = 420.0 if is_pancake else 375.0
        p_sg = 0.50 if is_pancake else 0.76
        seg_keep_v4 = 1.0 - p_sg * (22.0 + 130.0 / 2.7) / l_seg
        f_b = (w_bnd / p_b) * _INV_PITCH_FACTOR * 0.84 * seg_keep_v4
        d_bnd = 0.46 if is_pancake else 0.86
        d_fib = 0.14 if is_pancake else 0.12
        l_split = 180.0 if is_pancake else 160.0
        p_split = 0.88 if is_pancake else 0.90
        c_split = 0.32 if is_pancake else 0.78
        s_band = 210.0 if is_pancake else 265.0
        gap_lo_s = 22.0 if is_pancake else 24.0
        gap_sp_s = 95.0 if is_pancake else 90.0
        g_mean = p_split * (gap_lo_s + gap_sp_s / 2.7) / l_split
        m_par = 1.0 - d_bnd * f_b + c_split * g_mean - d_fib * _F_FINE
        return PlyTexParams(
            p_b=p_b,
            j_bnd=c_split,
            w_bnd=w_bnd,
            f_b=f_b,
            d_bnd=d_bnd,
            d_fib=d_fib,
            m_par=m_par,
            p_crack=p_split,
            w_crack_lo=g_mean,
            w_crack_hi=gap_lo_s,
            s_crack_band=s_band,
            l_crack_t=l_split,
            l_seg=l_seg,
            p_seg_gap=p_sg,
        )
    if is_pancake:
        return PlyTexParams(
            p_b=_P_B_0009B_UM,
            j_bnd=_J_BND_0009B,
            w_bnd=_W_BND_0009B_UM,
            f_b=_F_B_0009B,
            d_bnd=_D_BND_0009B,
            d_fib=_D_FIB_0009B,
            m_par=_M_PAR_0009B,
            p_crack=0.66,
            w_crack_lo=16.0,
            w_crack_hi=44.0,
            s_crack_band=_S_CRACK_BAND_0009B_UM,
            l_crack_t=_L_CRACK_T_0009B_UM,
            l_seg=_L_SEG_0009B_UM,
            p_seg_gap=_P_SEG_GAP_0009B,
        )
    return PlyTexParams(
        p_b=_P_B_0814_UM,
        j_bnd=_J_BND_0814,
        w_bnd=_W_BND_0814_UM,
        f_b=_F_B_0814,
        d_bnd=_D_BND_0814,
        d_fib=_D_FIB_0814,
        m_par=_M_PAR_0814,
        p_crack=0.78,
        w_crack_lo=24.0,
        w_crack_hi=58.0,
        s_crack_band=_S_CRACK_BAND_0814_UM,
        l_crack_t=_L_CRACK_T_0814_UM,
        l_seg=_L_SEG_0814_UM,
        p_seg_gap=_P_SEG_GAP_0814,
    )


def _sm64_mix(x: int) -> int:
    z = (x + _SM64_C1) & _U64_MASK
    z = ((z ^ (z >> 30)) * _SM64_M1) & _U64_MASK
    z = ((z ^ (z >> 27)) * _SM64_M2) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def _hash_u64(seed: int, channel: int, c0: int, c1: int, c2: int, c3: int) -> int:
    st = seed & _U64_MASK
    st = _sm64_mix(st ^ (channel & 0xFFFFFFFF))
    st = _sm64_mix(st ^ (c0 & _U64_MASK))
    st = _sm64_mix(st ^ (c1 & _U64_MASK))
    st = _sm64_mix(st ^ (c2 & _U64_MASK))
    return _sm64_mix(st ^ (c3 & _U64_MASK))


def _u20(h: int, shift: int) -> float:
    return float((h >> shift) & _MASK_20) * _INV_2P20


def _sort3_desc(w0: float, w1: float, w2: float) -> tuple[float, float, float]:
    x, y, z = abs(w0), abs(w1), abs(w2)
    if x < y:
        x, y = y, x
    if y < z:
        y, z = z, y
    if x < y:
        x, y = y, x
    return x, y, z


def _cdf_2d(u: float, a: float, b: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= a + b:
        return 1.0
    if b > _REL_DEGEN_TOL * a:
        pa = (u - a) if u > a else 0.0
        pb = (u - b) if u > b else 0.0
        pab = (u - a - b) if u > a + b else 0.0
        res = (u * u - pa * pa - pb * pb + pab * pab) / (2.0 * a * b)
        return 0.0 if res < 0.0 else (1.0 if res > 1.0 else res)
    s1 = min(1.0, max(0.0, (u - b * (0.5 - _GL2_OFFSET)) / a))
    s2 = min(1.0, max(0.0, (u - b * (0.5 + _GL2_OFFSET)) / a))
    return 0.5 * (s1 + s2)


def _plane_box_cdf_sorted(t: float, pc: float, a: float, b: float, c: float) -> float:
    tot = a + b + c
    u = t - (pc - 0.5 * tot)
    if a <= _DEGEN_W_EPS:
        return 1.0 if t >= pc else 0.0
    if u <= 0.0:
        return 0.0
    if u >= tot:
        return 1.0
    if c > _REL_DEGEN_TOL * a:
        pa = (u - a) if u > a else 0.0
        pb = (u - b) if u > b else 0.0
        pc_ = (u - c) if u > c else 0.0
        pab = (u - a - b) if u > a + b else 0.0
        pac = (u - a - c) if u > a + c else 0.0
        pbc = (u - b - c) if u > b + c else 0.0
        pabc = (u - tot) if u > tot else 0.0
        p = (
            u * u * u
            - pa * pa * pa
            - pb * pb * pb
            - pc_ * pc_ * pc_
            + pab * pab * pab
            + pac * pac * pac
            + pbc * pbc * pbc
            - pabc * pabc * pabc
        )
        res = p / (6.0 * a * b * c)
        return 0.0 if res < 0.0 else (1.0 if res > 1.0 else res)
    f1 = _cdf_2d(u - c * (0.5 - _GL2_OFFSET), a, b)
    f2 = _cdf_2d(u - c * (0.5 + _GL2_OFFSET), a, b)
    return 0.5 * (f1 + f2)


def _slab_frac_1d(lo: float, hi: float, c: float, wa: float, wb: float, wc: float) -> float:
    if hi <= lo:
        return 0.0
    return _plane_box_cdf_sorted(hi, c, wa, wb, wc) - _plane_box_cdf_sorted(lo, c, wa, wb, wc)


def _eval_q_slab_scalar(
    lo: float,
    hi: float,
    center: float,
    wa: float,
    wb: float,
    wc: float,
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
) -> float:
    if not use_marginal:
        return _slab_frac_1d(lo, hi, center, wa, wb, wc)
    acc = 0.0
    for off, wt in zip(tap_offs, tap_wts, strict=True):
        if abs(wt) < 1.0e-12:
            continue
        acc += wt * _slab_frac_1d(lo, hi, center - off, wa, wb, wc)
    return acc


def _clip_poly_hp(
    poly: list[tuple[float, float]], a: float, b: float, rhs: float
) -> list[tuple[float, float]]:
    if not poly:
        return []
    out: list[tuple[float, float]] = []
    px, py = poly[-1]
    pd = a * px + b * py - rhs
    for cx, cy in poly:
        cd = a * cx + b * cy - rhs
        if cd <= 0.0:
            if pd > 0.0:
                t = pd / (pd - cd)
                out.append((px + t * (cx - px), py + t * (cy - py)))
            out.append((cx, cy))
        elif pd <= 0.0:
            t = pd / (pd - cd)
            out.append((px + t * (cx - px), py + t * (cy - py)))
        px, py, pd = cx, cy, cd
    return out


def _poly_area_2d(poly: list[tuple[float, float]]) -> float:
    if len(poly) < 3:
        return 0.0
    acc = 0.0
    px, py = poly[-1]
    for cx, cy in poly:
        acc += px * cy - cx * py
        px, py = cx, cy
    return 0.5 * abs(acc)


def _exact_2slab_box(
    u: tuple[float, float, float],
    ls: float,
    rs: float,
    v: tuple[float, float, float],
    ln: float,
    rn: float,
) -> float:
    """Exact volume of ``{ls <= u.q <= rs, ln <= v.q <= rn}`` in ``[-0.5, 0.5]^3``."""
    c0, c1, c2 = abs(u[0]) + abs(v[0]), abs(u[1]) + abs(v[1]), abs(u[2]) + abs(v[2])
    if c0 <= c1 and c0 <= c2:
        i, j, k = 1, 2, 0
    elif c1 <= c2:
        i, j, k = 0, 2, 1
    else:
        i, j, k = 0, 1, 2
    ui, uj, uk = u[i], u[j], u[k]
    vi, vj, vk = v[i], v[j], v[k]
    if abs(uk) + abs(vk) < 1.0e-9:
        pts_w: tuple[tuple[float, float], ...] = ((0.0, 1.0),)
    else:
        g = 0.3872983346207417  # 0.5 * sqrt(3 / 5)
        pts_w = ((-g, 5.0 / 18.0), (0.0, 8.0 / 18.0), (g, 5.0 / 18.0))
    area = 0.0
    for qk, wk in pts_w:
        poly = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
        poly = _clip_poly_hp(poly, ui, uj, rs - uk * qk)
        poly = _clip_poly_hp(poly, -ui, -uj, -ls + uk * qk)
        poly = _clip_poly_hp(poly, vi, vj, rn - vk * qk)
        poly = _clip_poly_hp(poly, -vi, -vj, -ln + vk * qk)
        area += wk * _poly_area_2d(poly)
    return area


def _exact_3slab_box(
    u: tuple[float, float, float],
    ls: float,
    rs: float,
    t: tuple[float, float, float],
    lt: float,
    rt: float,
    v: tuple[float, float, float],
    ln: float,
    rn: float,
) -> float:
    """Exact volume of ``{ls<=u.q<=rs, lt<=t.q<=rt, ln<=v.q<=rn}`` in ``[-0.5, 0.5]^3``."""
    c0 = abs(u[0]) + abs(t[0]) + abs(v[0])
    c1 = abs(u[1]) + abs(t[1]) + abs(v[1])
    c2 = abs(u[2]) + abs(t[2]) + abs(v[2])
    if c0 <= c1 and c0 <= c2:
        i, j, k = 1, 2, 0
    elif c1 <= c2:
        i, j, k = 0, 2, 1
    else:
        i, j, k = 0, 1, 2
    ui, uj, uk = u[i], u[j], u[k]
    ti, tj, tk = t[i], t[j], t[k]
    vi, vj, vk = v[i], v[j], v[k]
    if abs(uk) + abs(tk) + abs(vk) < 1.0e-9:
        pts_w: tuple[tuple[float, float], ...] = ((0.0, 1.0),)
    else:
        g = 0.3872983346207417  # 0.5 * sqrt(3 / 5)
        pts_w = ((-g, 5.0 / 18.0), (0.0, 8.0 / 18.0), (g, 5.0 / 18.0))
    area = 0.0
    for qk, wk in pts_w:
        poly = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
        poly = _clip_poly_hp(poly, ui, uj, rs - uk * qk)
        poly = _clip_poly_hp(poly, -ui, -uj, -ls + uk * qk)
        poly = _clip_poly_hp(poly, ti, tj, rt - tk * qk)
        poly = _clip_poly_hp(poly, -ti, -tj, -lt + tk * qk)
        poly = _clip_poly_hp(poly, vi, vj, rn - vk * qk)
        poly = _clip_poly_hp(poly, -vi, -vj, -ln + vk * qk)
        area += wk * _poly_area_2d(poly)
    return area


def _eval_3slab_taps(
    vs: tuple[float, float, float],
    ls: float,
    rs: float,
    vt: tuple[float, float, float],
    lt: float,
    rt: float,
    vn: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    r_n: float,
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
) -> float:
    """Sum exact 3-slab volume over Fresnel taps with zero-diff slab pruning."""
    acc = 0.0
    st_area = -1.0
    for off, w_tap in zip(tap_offs, tap_wts, strict=True):
        if abs(w_tap) < 1.0e-12:
            continue
        cn_t = center_n - off
        if n_hi <= cn_t - r_n or n_lo >= cn_t + r_n:
            continue
        if n_lo <= cn_t - r_n and n_hi >= cn_t + r_n:
            if st_area < 0.0:
                st_area = _exact_2slab_box(vs, ls, rs, vt, lt, rt)
            acc += w_tap * st_area
        else:
            acc += w_tap * _exact_3slab_box(vs, ls, rs, vt, lt, rt, vn, n_lo - cn_t, n_hi - cn_t)
    return acc


def _eval_3slab_q_box(
    a_s: float,
    b_s: float,
    s_c: float,
    vs: tuple[float, float, float],
    ws: tuple[float, float, float],
    a_t: float,
    b_t: float,
    t_c: float,
    vt: tuple[float, float, float],
    wt: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
) -> float:
    """Exact linear 3-slab volume fraction convolved with 1D system marginal along ``n``."""
    fs = _slab_frac_1d(a_s, b_s, s_c, ws[0], ws[1], ws[2])
    if fs <= 1.0e-9:
        return 0.0
    ft = _slab_frac_1d(a_t, b_t, t_c, wt[0], wt[1], wt[2])
    if ft <= 1.0e-9:
        return 0.0
    if ft >= 1.0 - 1.0e-12:
        return _eval_2slab_q_box(
            a_s, b_s, s_c, vs, ws, n_lo, n_hi, center_n, vn, wn, tap_offs, tap_wts, use_marginal,
        )
    if fs >= 1.0 - 1.0e-12:
        return _eval_2slab_q_box(
            a_t, b_t, t_c, vt, wt, n_lo, n_hi, center_n, vn, wn, tap_offs, tap_wts, use_marginal,
        )
    shared_t = (
        abs(vt[0] * vs[0]) + abs(vt[1] * vs[1]) + abs(vt[2] * vs[2])
        + abs(vt[0] * vn[0]) + abs(vt[1] * vn[1]) + abs(vt[2] * vn[2])
    )
    wt_tot = wt[0] + wt[1] + wt[2]
    scale_t = wt_tot * ((ws[0] + ws[1] + ws[2]) + (wn[0] + wn[1] + wn[2]))
    if shared_t <= 1.0e-9 * max(scale_t, 1.0e-12):
        return ft * _eval_2slab_q_box(
            a_s, b_s, s_c, vs, ws, n_lo, n_hi, center_n, vn, wn, tap_offs, tap_wts, use_marginal,
        )
    ls, rs = a_s - s_c, b_s - s_c
    lt, rt = a_t - t_c, b_t - t_c
    if not use_marginal:
        return _exact_3slab_box(vs, ls, rs, vt, lt, rt, vn, n_lo - center_n, n_hi - center_n)
    r_n = 0.5 * (wn[0] + wn[1] + wn[2])
    return _eval_3slab_taps(
        vs, ls, rs, vt, lt, rt, vn, n_lo, n_hi, center_n, r_n, tap_offs, tap_wts,
    )


def _eval_2slab_q_box(
    a_s: float,
    b_s: float,
    s_c: float,
    vs: tuple[float, float, float],
    ws: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
) -> float:
    """Exact 2-slab volume fraction convolved with 1D system marginal along ``n``."""
    ss = _slab_frac_1d(a_s, b_s, s_c, ws[0], ws[1], ws[2])
    if ss <= 1.0e-9:
        return 0.0
    if ss >= 1.0 - 1.0e-12:
        return _eval_q_slab_scalar(
            n_lo, n_hi, center_n, wn[0], wn[1], wn[2], tap_offs, tap_wts, use_marginal
        )
    shared = abs(vs[0] * vn[0]) + abs(vs[1] * vn[1]) + abs(vs[2] * vn[2])
    scale = (ws[0] + ws[1] + ws[2]) * (wn[0] + wn[1] + wn[2])
    if shared <= 1.0e-9 * max(scale, 1.0e-12):
        sn = _eval_q_slab_scalar(
            n_lo, n_hi, center_n, wn[0], wn[1], wn[2], tap_offs, tap_wts, use_marginal
        )
        return ss * sn
    ls, rs = a_s - s_c, b_s - s_c
    if not use_marginal:
        return _exact_2slab_box(vs, ls, rs, vn, n_lo - center_n, n_hi - center_n)
    acc = 0.0
    for off, wt in zip(tap_offs, tap_wts, strict=True):
        if abs(wt) < 1.0e-12:
            continue
        cn_t = center_n - off
        acc += wt * _exact_2slab_box(vs, ls, rs, vn, n_lo - cn_t, n_hi - cn_t)
    return acc


# === Discrete ply fiber lattice ===


def _strip_bound(seed: int, ply_tag: int, sigma: int) -> float:
    h = _hash_u64(seed, _CH_BUNDLE, sigma, ply_tag, 0, 11)
    return (float(sigma) + _J_STRIP * (2.0 * _u20(h, 0) - 1.0)) * _L_STRIP_UM


def _crack_band_bound(seed: int, ply_tag: int, bs: int, s_band: float) -> float:
    h = _hash_u64(seed, _CH_CRACK, bs, ply_tag, 0, 41)
    return (float(bs) + 0.25 * (2.0 * _u20(h, 0) - 1.0)) * s_band


def _eval_seg_gap_frac(
    seed: int,
    ch: int,
    c0: int,
    c2: int,
    c3: int,
    t_c: float,
    wt: tuple[float, float, float],
    l_seg: float,
    j_seg: float,
    p_gap: float,
    g_lo: float,
    g_hi: float,
) -> float:
    r_t = 0.5 * (wt[0] + wt[1] + wt[2])
    if 2.0 * r_t > 6.0 * l_seg:
        mean_g = p_gap * 0.5 * (g_lo + g_hi) / l_seg
        return 1.0 if mean_g > 1.0 else mean_g
    m_lo = int(math.floor((t_c - r_t) / l_seg)) - 1
    m_hi = int(math.floor((t_c + r_t) / l_seg)) + 1
    gap = 0.0
    for m in range(m_lo, m_hi + 1):
        h = _hash_u64(seed, ch, c0, m, c2, c3)
        if _u20(h, 0) >= p_gap:
            continue
        t_m = (float(m) + 0.5 + j_seg * (2.0 * _u20(h, 20) - 1.0)) * l_seg
        hw = 0.5 * (g_lo + (g_hi - g_lo) * _u20(h, 40))
        if (t_m + hw) <= (t_c - r_t) or (t_m - hw) >= (t_c + r_t):
            continue
        gap += _slab_frac_1d(t_m - hw, t_m + hw, t_c, wt[0], wt[1], wt[2])
    return 1.0 if gap > 1.0 else gap


def _eval_ply_crack_frac(
    seed: int,
    ply_tag: int,
    s_c: float,
    t_c: float,
    ws: tuple[float, float, float],
    wt: tuple[float, float, float],
    par: PlyTexParams,
) -> float:
    r_s = 0.5 * (ws[0] + ws[1] + ws[2])
    b0 = int(math.floor(s_c / par.s_crack_band))
    acc = 0.0
    for bs in range(b0 - 1, b0 + 2):
        s_lo = _crack_band_bound(seed, ply_tag, bs, par.s_crack_band)
        s_hi = _crack_band_bound(seed, ply_tag, bs + 1, par.s_crack_band)
        if s_hi <= s_c - r_s or s_lo >= s_c + r_s:
            continue
        fs = _slab_frac_1d(s_lo, s_hi, s_c, ws[0], ws[1], ws[2])
        if fs <= 1.0e-9:
            continue
        ft = _eval_seg_gap_frac(
            seed,
            _CH_CRACK,
            bs,
            ply_tag,
            43,
            t_c,
            wt,
            par.l_crack_t,
            _J_CRACK_T,
            par.p_crack,
            par.w_crack_lo,
            par.w_crack_hi,
        )
        acc += fs * ft
    return 1.0 if acc > 1.0 else acc


def _eval_seg_gap_on_ply(
    seed: int,
    bs: int,
    ply_tag: int,
    t_c: float,
    vt: tuple[float, float, float],
    wt: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    f_ply: float,
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
    par: PlyTexParams,
) -> float:
    r_t = 0.5 * (wt[0] + wt[1] + wt[2])
    l_ct = par.l_crack_t
    if 2.0 * r_t > 6.0 * l_ct:
        mean_g = par.p_crack * 0.5 * (par.w_crack_lo + par.w_crack_hi) / l_ct
        return min(1.0, mean_g) * f_ply
    m_lo = int(math.floor((t_c - r_t) / l_ct)) - 1
    m_hi = int(math.floor((t_c + r_t) / l_ct)) + 1
    gap = 0.0
    for m in range(m_lo, m_hi + 1):
        h = _hash_u64(seed, _CH_CRACK, bs, m, ply_tag, 43)
        if _u20(h, 0) >= par.p_crack:
            continue
        t_m = (float(m) + 0.5 + _J_CRACK_T * (2.0 * _u20(h, 20) - 1.0)) * l_ct
        hw = 0.5 * (par.w_crack_lo + (par.w_crack_hi - par.w_crack_lo) * _u20(h, 40))
        if (t_m + hw) <= (t_c - r_t) or (t_m - hw) >= (t_c + r_t):
            continue
        gap += _eval_2slab_q_box(
            t_m - hw, t_m + hw, t_c, vt, wt,
            n_lo, n_hi, center_n, vn, wn, tap_offs, tap_wts, use_marginal,
        )
    return f_ply if gap > f_ply else gap


def _eval_ply_crack_keep(
    seed: int,
    ply_tag: int,
    s_c: float,
    t_c: float,
    vs: tuple[float, float, float],
    ws: tuple[float, float, float],
    vt: tuple[float, float, float],
    wt: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    f_ply: float,
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
    par: PlyTexParams,
) -> float:
    if f_ply <= 1.0e-4:
        return 1.0 - _eval_ply_crack_frac(seed, ply_tag, s_c, t_c, ws, wt, par)
    r_s = 0.5 * (ws[0] + ws[1] + ws[2])
    b0 = int(math.floor(s_c / par.s_crack_band))
    acc = 0.0
    for bs in range(b0 - 1, b0 + 2):
        s_lo = _crack_band_bound(seed, ply_tag, bs, par.s_crack_band)
        s_hi = _crack_band_bound(seed, ply_tag, bs + 1, par.s_crack_band)
        if s_hi <= s_c - r_s or s_lo >= s_c + r_s:
            continue
        fs_ply = _eval_2slab_q_box(
            s_lo, s_hi, s_c, vs, ws, n_lo, n_hi, center_n, vn, wn, tap_offs, tap_wts, use_marginal
        )
        fs = min(1.0, max(0.0, fs_ply / f_ply))
        if fs <= 1.0e-9:
            continue
        acc += fs * _eval_seg_gap_on_ply(
            seed, bs, ply_tag, t_c, vt, wt, n_lo, n_hi, center_n, vn, wn,
            f_ply, tap_offs, tap_wts, use_marginal, par,
        )
    if acc > f_ply:
        acc = f_ply
    keep = (f_ply - acc) / f_ply
    return 0.0 if keep < 0.0 else (1.0 if keep > 1.0 else keep)


def _eval_strip_bundles(
    seed: int,
    ply_tag: int,
    sigma: int,
    s_lo_st: float,
    s_hi_st: float,
    s_c: float,
    t_c: float,
    vs: tuple[float, float, float],
    ws: tuple[float, float, float],
    wt: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
    par: PlyTexParams,
) -> float:
    r_s = 0.5 * (ws[0] + ws[1] + ws[2])
    h_st = _hash_u64(seed, _CH_BUNDLE, sigma, ply_tag, 0, 13)
    p_sig = par.p_b * (1.0 + 0.14 * (2.0 * _u20(h_st, 0) - 1.0))
    phase = _u20(h_st, 20) * p_sig
    s_min = max(s_lo_st, s_c - r_s) - p_sig
    s_max = min(s_hi_st, s_c + r_s) + p_sig
    i_lo = int(math.floor((s_min - phase) / p_sig)) - 1
    i_hi = int(math.floor((s_max - phase) / p_sig)) + 1
    t_ply = max(n_hi - n_lo, 1.0e-6)
    n_mid = 0.5 * (n_lo + n_hi)
    acc = 0.0
    kw = int(math.floor(t_c / 900.0))
    fw = t_c / 900.0 - float(kw)
    for i in range(i_lo, i_hi + 1):
        h0 = _hash_u64(seed, _CH_BUNDLE, sigma, i, ply_tag, 17)
        ew0 = 2.0 * _u20(_hash_u64(seed, _CH_BUNDLE, sigma, i, kw, 29 + ply_tag), 0) - 1.0
        ew1 = 2.0 * _u20(_hash_u64(seed, _CH_BUNDLE, sigma, i, kw + 1, 29 + ply_tag), 0) - 1.0
        eta = 0.16 * p_sig * (ew0 + fw * (ew1 - ew0))
        s_i = phase + (float(i) + 0.5 + par.j_bnd * (2.0 * _u20(h0, 0) - 1.0)) * p_sig + eta
        w_i = par.w_bnd * (0.65 + 0.70 * _u20(h0, 20))
        a_s = max(s_i - 0.5 * w_i, s_lo_st)
        b_s = min(s_i + 0.5 * w_i, s_hi_st)
        if b_s <= a_s or b_s <= s_c - r_s or a_s >= s_c + r_s:
            continue
        h1 = _hash_u64(seed, _CH_BUNDLE, sigma, i, ply_tag, 19)
        d_i = t_ply * (0.68 + 0.32 * _u20(h0, 40))
        n_i = n_mid + 0.5 * (t_ply - d_i) * (2.0 * _u20(h1, 0) - 1.0)
        sn_s = _eval_2slab_q_box(
            a_s,
            b_s,
            s_c,
            vs,
            ws,
            n_i - 0.5 * d_i,
            n_i + 0.5 * d_i,
            center_n,
            vn,
            wn,
            tap_offs,
            tap_wts,
            use_marginal,
        )
        if abs(sn_s) <= 1.0e-9:
            continue
        gt = _eval_seg_gap_frac(
            seed,
            _CH_BUNDLE,
            i,
            sigma,
            23 + ply_tag,
            t_c,
            wt,
            par.l_seg,
            _J_SEG,
            par.p_seg_gap,
            _G_SEG_LO_UM,
            _G_SEG_HI_UM,
        )
        acc += sn_s * (1.0 - gt)
    return acc


def _eval_fine_fibers(
    seed: int,
    ply_tag: int,
    s_c: float,
    t_c: float,
    vs: tuple[float, float, float],
    ws: tuple[float, float, float],
    wt: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    f_ply: float,
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
    is_v5: bool = False,
) -> float:
    w_s_tot = ws[0] + ws[1] + ws[2]
    if w_s_tot > (48.0 if is_v5 else 15.0) * _P_FINE_UM:
        return _F_FINE * f_ply
    r_s = 0.5 * w_s_tot
    i_lo = int(math.floor((s_c - r_s) / _P_FINE_UM)) - 1
    i_hi = int(math.floor((s_c + r_s) / _P_FINE_UM)) + 1
    acc = 0.0
    for i in range(i_lo, i_hi + 1):
        h0 = _hash_u64(seed, _CH_BUNDLE, i, ply_tag, 0, 31)
        s_i = (float(i) + 0.5 + _J_FINE * (2.0 * _u20(h0, 0) - 1.0)) * _P_FINE_UM
        hw = 0.5 * _W_FINE_MEAN_UM * (0.70 + 0.60 * _u20(h0, 20))
        if s_i + hw <= s_c - r_s or s_i - hw >= s_c + r_s:
            continue
        sn_s = _eval_2slab_q_box(
            s_i - hw,
            s_i + hw,
            s_c,
            vs,
            ws,
            n_lo,
            n_hi,
            center_n,
            vn,
            wn,
            tap_offs,
            tap_wts,
            use_marginal,
        )
        if abs(sn_s) <= 1.0e-9:
            continue
        gt = _eval_seg_gap_frac(
            seed,
            _CH_BUNDLE,
            i,
            ply_tag,
            37,
            t_c,
            wt,
            _L_FSEG_UM,
            _J_FSEG,
            _P_FSEG_GAP,
            _G_FSEG_LO_UM,
            _G_FSEG_HI_UM,
        )
        acc += sn_s * (1.0 - gt)
    return acc


def _eval_v4_renewal_seg_gap_frac(
    seed: int,
    c0: int,
    c2: int,
    ply_tag: int,
    t_c: float,
    wt: tuple[float, float, float],
    l_seg: float,
    p_gap: float,
    gap_lo: float = 22.0,
    gap_span: float = 130.0,
) -> float:
    """Non-periodic gamma-renewal along-fiber bundle gaps + splits (CV >= 0.55, zero dashes)."""
    r_t = 0.5 * (wt[0] + wt[1] + wt[2])
    if 2.0 * r_t > 6.0 * l_seg:
        mean_g = p_gap * (gap_lo + gap_span / 2.7) / l_seg
        return 1.0 if mean_g > 1.0 else mean_g
    blk_len = 4.0 * l_seg
    gb_lo = int(math.floor((t_c - r_t) / blk_len)) - 1
    gb_hi = int(math.floor((t_c + r_t) / blk_len)) + 1
    gap = 0.0
    salt_g = 201 + ply_tag
    for gb in range(gb_lo, gb_hi + 1):
        ws: list[float] = []
        hs: list[int] = []
        w_sum = 0.0
        for k in range(4):
            hk = _hash_u64(seed, _CH_V4_RENEWAL, c0, gb * 4 + k, c2, salt_g)
            hs.append(hk)
            wk = -math.log(0.04 + 0.92 * _u20(hk, 0))
            ws.append(wk)
            w_sum += wk
        inv_s = 1.0 / max(w_sum, 1.0e-12)
        acc_w = 0.0
        for k in range(4):
            ck = (acc_w + 0.5 * ws[k]) * inv_s
            acc_w += ws[k]
            hk = hs[k]
            if _u20(hk, 20) >= p_gap:
                continue
            t_m = (float(gb) + ck) * blk_len
            hw = 0.5 * (gap_lo + gap_span * (_u20(hk, 40) ** 1.7))
            if (t_m + hw) <= (t_c - r_t) or (t_m - hw) >= (t_c + r_t):
                continue
            gap += _slab_frac_1d(t_m - hw, t_m + hw, t_c, wt[0], wt[1], wt[2])
    return 1.0 if gap > 1.0 else gap


def _eval_v4_renewal_strip_bundles(
    seed: int,
    ply_tag: int,
    sigma: int,
    s_lo_st: float,
    s_hi_st: float,
    s_c: float,
    t_c: float,
    vs: tuple[float, float, float],
    ws: tuple[float, float, float],
    wt: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
    par: PlyTexParams,
    is_pancake: bool,
    is_v5: bool = False,
    f_mat_keep: float = 1.0,
) -> tuple[float, float]:
    """Non-periodic renewal vascular bundles returning ``(kept_bnd, pore_gap)``."""
    r_s = 0.5 * (ws[0] + ws[1] + ws[2])
    h_st = _hash_u64(seed, _CH_BUNDLE, sigma, ply_tag, 0, 13)
    p_sig = par.p_b if is_v5 else par.p_b * (1.0 + 0.14 * (2.0 * _u20(h_st, 0) - 1.0))
    phase = _u20(h_st, 20) * p_sig
    pad_s = (2.4 * p_sig) if is_v5 else p_sig
    s_min = max(s_lo_st, s_c - r_s) - pad_s
    s_max = min(s_hi_st, s_c + r_s) + pad_s
    blk_len = 8.0 * p_sig
    blk_lo = int(math.floor((s_min - phase) / blk_len))
    blk_hi = int(math.floor((s_max - phase) / blk_len))
    t_ply = max(n_hi - n_lo, 1.0e-6)
    n_mid = 0.5 * (n_lo + n_hi)
    acc = 0.0
    acc_gap = 0.0
    eta_base = 0.14 if is_pancake else 0.16
    eta_amp = (
        (eta_base + 0.18 * (1.0 - f_mat_keep)) if is_v5 else (0.12 if is_pancake else 0.18)
    )
    for blk in range(blk_lo, blk_hi + 1):
        w_arr: list[float] = []
        w_sum = 0.0
        for k in range(8):
            hr = _hash_u64(seed, _CH_V4_RENEWAL, sigma, blk * 8 + k, ply_tag, 101)
            g2 = -math.log(0.05 + 0.90 * _u20(hr, 0)) - math.log(0.05 + 0.90 * _u20(hr, 20))
            wk = (0.14 + g2) if is_v5 else ((0.30 + 0.35 * g2) if is_pancake else g2)
            w_arr.append(wk)
            w_sum += wk
        inv_s = 1.0 / max(w_sum, 1.0e-12)
        acc_w = 0.0
        for k in range(8):
            ck = (acc_w + 0.5 * w_arr[k]) * inv_s
            acc_w += w_arr[k]
            i_idx = blk * 8 + k
            h0 = _hash_u64(seed, _CH_BUNDLE, sigma, i_idx, ply_tag, 17)
            h1 = _hash_u64(seed, _CH_BUNDLE, sigma, i_idx, ply_tag, 19)
            w_len = (920.0 + 720.0 * _u20(h1, 20)) if is_v5 else (520.0 + 780.0 * _u20(h1, 20))
            kw = int(math.floor(t_c / w_len))
            fw = t_c / w_len - float(kw)
            ew0 = 2.0 * _u20(_hash_u64(seed, _CH_BUNDLE, sigma, i_idx, kw, 29 + ply_tag), 0) - 1.0
            ew1 = (
                2.0 * _u20(_hash_u64(seed, _CH_BUNDLE, sigma, i_idx, kw + 1, 29 + ply_tag), 0) - 1.0
            )
            eta = eta_amp * p_sig * (ew0 + fw * (ew1 - ew0))
            eta2 = 0.0
            if is_v5:
                kw2 = int(math.floor(t_c / 4200.0))
                fw2 = t_c / 4200.0 - float(kw2)
                e20 = (
                    2.0 * _u20(_hash_u64(seed, _CH_BUNDLE, 1, i_idx, kw2, 41 + ply_tag), 0) - 1.0
                )
                e21 = (
                    2.0
                    * _u20(_hash_u64(seed, _CH_BUNDLE, 1, i_idx, kw2 + 1, 41 + ply_tag), 0)
                    - 1.0
                )
                eta2 = 0.65 * p_sig * (e20 + fw2 * (e21 - e20))
            s_i = phase + (float(blk) + ck) * blk_len + eta + eta2
            w_scale = (
                ((0.45 + 1.10 * _u20(h0, 20)) if is_pancake else (0.55 + 0.90 * _u20(h0, 20)))
                if is_v5
                else (0.65 + 0.70 * _u20(h0, 20))
            )
            w_i = par.w_bnd * w_scale
            a_s = max(s_i - 0.5 * w_i, s_lo_st)
            b_s = min(s_i + 0.5 * w_i, s_hi_st)
            if b_s <= a_s or b_s <= s_c - r_s or a_s >= s_c + r_s:
                continue
            d_i = t_ply * (0.68 + 0.32 * _u20(h0, 40))
            n_i = n_mid + 0.5 * (t_ply - d_i) * (2.0 * _u20(h1, 0) - 1.0)
            sn_s = _eval_2slab_q_box(
                a_s, b_s, s_c, vs, ws, n_i - 0.5 * d_i, n_i + 0.5 * d_i, center_n,
                vn, wn, tap_offs, tap_wts, use_marginal,
            )
            if abs(sn_s) <= 1.0e-9:
                continue
            gt = _eval_v4_renewal_seg_gap_frac(
                seed, i_idx, sigma, ply_tag, t_c, wt, par.l_seg, par.p_seg_gap,
                gap_lo=32.0 if is_v5 else 22.0, gap_span=110.0 if is_v5 else 130.0,
            )
            amp_k = (0.78 + 0.44 * _u20(h1, 40)) if is_v5 else 1.0
            acc += amp_k * sn_s * (1.0 - gt)
            acc_gap += sn_s * gt
    return acc, acc_gap


def _resolve_split_gap_span(par: PlyTexParams) -> float:
    gap_lo_s = par.w_crack_hi
    if gap_lo_s > 24.5:
        return 110.0
    if gap_lo_s < 23.0 and par.l_crack_t > 195.0:
        return 105.0
    return 95.0 if gap_lo_s < 23.0 else 90.0


def _eval_v4_ply_micro_splits(
    seed: int,
    ply_tag: int,
    s_c: float,
    t_c: float,
    vs: tuple[float, float, float],
    ws: tuple[float, float, float],
    wt: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    f_ply: float,
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
    par: PlyTexParams,
) -> float:
    """Non-periodic Gamma(2) x Exponential-renewal ply shrinkage micro-splits (exact linear)."""
    w_s_tot = ws[0] + ws[1] + ws[2]
    s_mean = par.s_crack_band
    if w_s_tot > 8.0 * s_mean:
        return par.w_crack_lo * f_ply
    r_s = 0.5 * w_s_tot
    blk_len = 8.0 * s_mean
    blk_lo = int(math.floor((s_c - r_s) / blk_len))
    blk_hi = int(math.floor((s_c + r_s) / blk_len))
    acc = 0.0
    for blk in range(blk_lo, blk_hi + 1):
        w_arr: list[float] = []
        w_sum = 0.0
        for k in range(8):
            hr = _hash_u64(seed, _CH_V4_RENEWAL, 97, blk * 8 + k, ply_tag, 301)
            wk = -math.log(0.05 + 0.90 * _u20(hr, 0)) - math.log(0.05 + 0.90 * _u20(hr, 20))
            w_arr.append(wk)
            w_sum += wk
        inv_s = 1.0 / max(w_sum, 1.0e-12)
        acc_w = 0.0
        for k in range(8):
            a_b = (float(blk) + acc_w * inv_s) * blk_len
            acc_w += w_arr[k]
            b_b = (float(blk) + acc_w * inv_s) * blk_len
            if b_b <= s_c - r_s or a_b >= s_c + r_s:
                continue
            sn_b = _eval_2slab_q_box(
                a_b, b_b, s_c, vs, ws, n_lo, n_hi, center_n,
                vn, wn, tap_offs, tap_wts, use_marginal,
            )
            if abs(sn_b) <= 1.0e-9:
                continue
            gap_lo_s = par.w_crack_hi
            gap_sp_s = _resolve_split_gap_span(par)
            gt_b = _eval_v4_renewal_seg_gap_frac(
                seed, blk * 8 + k, 97, ply_tag + 4, t_c, wt, par.l_crack_t, par.p_crack,
                gap_lo=gap_lo_s, gap_span=gap_sp_s,
            )
            acc += sn_b * gt_b
    return acc


def _eval_v5_pith_pores(
    seed: int,
    ply_tag: int,
    s_c: float,
    t_c: float,
    vs: tuple[float, float, float],
    ws: tuple[float, float, float],
    vt: tuple[float, float, float],
    wt: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    f_ply: float,
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
    f_pore_mean: float,
) -> float:
    """Strictly linear exact-3-slab disjoint 2D charred papyrus aerenchyma pith pores."""
    p_cell = 148.0
    w_s_tot = ws[0] + ws[1] + ws[2]
    w_t_tot = wt[0] + wt[1] + wt[2]
    if w_s_tot > 18.0 * p_cell or w_t_tot > 18.0 * p_cell:
        return f_pore_mean * f_ply
    r_s = 0.5 * w_s_tot
    r_t = 0.5 * w_t_tot
    i_lo = int(math.floor((s_c - r_s) / p_cell))
    i_hi = int(math.floor((s_c + r_s) / p_cell))
    j_lo = int(math.floor((t_c - r_t) / p_cell))
    j_hi = int(math.floor((t_c + r_t) / p_cell))
    acc = 0.0
    for i in range(i_lo, i_hi + 1):
        for j in range(j_lo, j_hi + 1):
            h0 = _hash_u64(seed, _CH_V4_RENEWAL, i, j, ply_tag, 317)
            if _u20(h0, 0) >= 0.68:
                continue
            sc_p = (float(i) + 0.5 + 0.29 * (2.0 * _u20(h0, 20) - 1.0)) * p_cell
            tc_p = (float(j) + 0.5 + 0.29 * (2.0 * _u20(h0, 40) - 1.0)) * p_cell
            h1 = _hash_u64(seed, _CH_V4_RENEWAL, i, j, ply_tag, 319)
            hs_p = 18.0 + 26.0 * _u20(h1, 0)
            ht_p = 18.0 + 26.0 * _u20(h1, 20)
            if (tc_p + ht_p) <= (t_c - r_t) or (tc_p - ht_p) >= (t_c + r_t):
                continue
            if (sc_p + hs_p) <= (s_c - r_s) or (sc_p - hs_p) >= (s_c + r_s):
                continue
            acc += _eval_3slab_q_box(
                sc_p - hs_p, sc_p + hs_p, s_c, vs, ws,
                tc_p - ht_p, tc_p + ht_p, t_c, vt, wt,
                n_lo, n_hi, center_n, vn, wn, tap_offs, tap_wts, use_marginal,
            )
    return acc


def _accum_ply_bundles(
    seed: int,
    ply_tag: int,
    s_c: float,
    t_c: float,
    vs: tuple[float, float, float],
    ws: tuple[float, float, float],
    wt: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    f_ply: float,
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
    par: PlyTexParams,
    is_v4: bool,
    is_pancake: bool,
    is_v5: bool = False,
    f_mat_keep: float = 1.0,
) -> tuple[float, float]:
    """Sum bundle occupancy and V4 non-periodic ply micro-split occupancy across strips."""
    w_s_tot = ws[0] + ws[1] + ws[2]
    if w_s_tot > (24.0 if is_v5 else 8.0) * par.p_b:
        bnd = par.f_b * f_ply
    elif is_v5:
        # V5 eliminates periodic _L_STRIP_UM strip seams and brick-chopping micro-splits
        bnd, _ = _eval_v4_renewal_strip_bundles(
            seed, ply_tag, 0, -1.0e12, 1.0e12, s_c, t_c,
            vs, ws, wt, n_lo, n_hi, center_n, vn, wn,
            tap_offs, tap_wts, use_marginal, par, is_pancake, is_v5=True,
            f_mat_keep=f_mat_keep,
        )
    else:
        r_s = 0.5 * w_s_tot
        s0 = int(math.floor(s_c / _L_STRIP_UM))
        bnd = 0.0
        for sig in range(s0 - 1, s0 + 2):
            s_lo = _strip_bound(seed, ply_tag, sig)
            s_hi = _strip_bound(seed, ply_tag, sig + 1)
            if s_hi <= s_c - r_s or s_lo >= s_c + r_s:
                continue
            if is_v4:
                bk, _ = _eval_v4_renewal_strip_bundles(
                    seed, ply_tag, sig, s_lo, s_hi, s_c, t_c,
                    vs, ws, wt, n_lo, n_hi, center_n, vn, wn,
                    tap_offs, tap_wts, use_marginal, par, is_pancake,
                )
                bnd += bk
            else:
                bnd += _eval_strip_bundles(
                    seed, ply_tag, sig, s_lo, s_hi, s_c, t_c,
                    vs, ws, wt, n_lo, n_hi, center_n, vn, wn,
                    tap_offs, tap_wts, use_marginal, par,
                )
    split_occ = (
        _eval_v4_ply_micro_splits(
            seed, ply_tag, s_c, t_c, vs, ws, wt, n_lo, n_hi, center_n,
            vn, wn, f_ply, tap_offs, tap_wts, use_marginal, par,
        )
        if (is_v4 or is_v5)
        else 0.0
    )
    return bnd, split_occ


def eval_one_ply_discrete_mu_scalar(
    seed: int,
    *,
    is_pancake: bool,
    ply_tag: int,
    s_c: float,
    t_c: float,
    vs: tuple[float, float, float],
    ws: tuple[float, float, float],
    wt: tuple[float, float, float],
    n_lo: float,
    n_hi: float,
    center_n: float,
    vn: tuple[float, float, float],
    wn: tuple[float, float, float],
    f_ply: float,
    mu_bar: float,
    tap_offs: tuple[float, ...],
    tap_wts: tuple[float, ...],
    use_marginal: bool,
    f_mat_keep: float = 1.0,
    f_bnd_keep: float = 1.0,
    vt: tuple[float, float, float] | None = None,
    is_v4: bool = False,
    is_v5: bool = False,
    u_bend: float = 0.0,
) -> float:
    """Strictly linear, mass-conserving discrete bundle + fine-fiber + crack ply attenuation.

    Examples:
        >>> val = eval_one_ply_discrete_mu_scalar(
        ...     7, is_pancake=False, ply_tag=0, s_c=100.0, t_c=200.0,
        ...     vs=(75.0, 0.0, 0.0), ws=(75.0, 0.0, 0.0), wt=(0.0, 75.0, 0.0),
        ...     n_lo=0.0, n_hi=56.0, center_n=28.0,
        ...     vn=(0.0, 0.0, 75.0), wn=(75.0, 0.0, 0.0),
        ...     f_ply=0.75, mu_bar=1.3, tap_offs=(0.0,), tap_wts=(1.0,), use_marginal=False,
        ... )
        >>> 0.0 <= val <= 3.0
        True
    """
    if abs(f_ply) <= 1.0e-9 or mu_bar <= 0.0:
        return 0.0
    par = _ply_params(is_pancake, is_v4=is_v4, is_v5=is_v5, ply_tag=ply_tag)
    vt_use = wt if vt is None else vt
    # V4/V5 delete the periodic 410x290 um full-ply rectangular brick crack lattice!
    if is_v4 or is_v5:
        keep_c = 1.0
    else:
        keep_c = _eval_ply_crack_keep(
            seed, ply_tag, s_c, t_c, vs, ws, vt_use, wt,
            n_lo, n_hi, center_n, vn, wn, f_ply, tap_offs, tap_wts, use_marginal, par,
        )
        if keep_c <= 1.0e-9:
            return 0.0
    bnd, bnd_gap = _accum_ply_bundles(
        seed, ply_tag, s_c, t_c, vs, ws, wt, n_lo, n_hi, center_n,
        vn, wn, f_ply, tap_offs, tap_wts, use_marginal, par, is_v4, is_pancake,
        is_v5=is_v5, f_mat_keep=f_mat_keep,
    )
    fine = _eval_fine_fibers(
        seed, ply_tag, s_c, t_c, vs, ws, wt, n_lo, n_hi, center_n, vn, wn, f_ply,
        tap_offs, tap_wts, use_marginal, is_v5=is_v5,
    )
    if is_v5:
        pith_occ = _eval_v5_pith_pores(
            seed, ply_tag, s_c, t_c, vs, ws, vt_use, wt, n_lo, n_hi, center_n,
            vn, wn, f_ply, tap_offs, tap_wts, use_marginal, _V5_F_PORE_MEAN,
        )
        t_ply = max(n_hi - n_lo, 1.0e-6)
        st_s = max(0.45, 78.0 / t_ply) if (is_pancake and t_ply > 78.0) else 1.0
        if is_pancake and u_bend > 0.0:
            st_s *= 1.0 - 0.12 * u_bend
        c_split = _V5_C_SPLIT_0009B if is_pancake else _V5_C_SPLIT_0814
        pore_sub = (par.j_bnd * st_s) * pith_occ + (c_split * st_s) * bnd_gap
        fray_boost = 0.35 if is_pancake else 0.28
        d_bnd_eff = (par.d_bnd + (1.0 - f_mat_keep) * fray_boost) * st_s
        d_fib_eff = par.d_fib * st_s
        m_par_eff = 1.0 + st_s * (par.m_par - 1.0)
        return mu_bar * keep_c * (
            f_mat_keep * (m_par_eff * f_ply - pore_sub)
            + f_bnd_keep * (d_bnd_eff * bnd + d_fib_eff * fine)
        )
    pore_sub = (par.j_bnd * bnd_gap) if is_v4 else 0.0
    return mu_bar * keep_c * (
        f_mat_keep * (par.m_par * f_ply - pore_sub)
        + f_bnd_keep * (par.d_bnd * bnd + par.d_fib * fine)
    )


def ply_twist_sincos(seed: int) -> tuple[float, float, float, float]:
    """Return per-scroll ``(cos_r, sin_r, cos_v, sin_v)`` material-transported ply angles."""
    h = _hash_u64(seed, _CH_BUNDLE, 0, 0, 0, 901)
    dr = (2.0 * _u20(h, 0) - 1.0) * (5.5 * math.pi / 180.0)
    dv = dr + (2.0 * _u20(h, 20) - 1.0) * (4.5 * math.pi / 180.0)
    return math.cos(dr), math.sin(dr), math.cos(dv), math.sin(dv)


# === Exact Lchord gap fibers ===


_Mat3 = tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]


def _invert_3x3(
    r0: tuple[float, float, float],
    r1: tuple[float, float, float],
    r2: tuple[float, float, float],
) -> _Mat3 | None:
    c00 = r1[1] * r2[2] - r1[2] * r2[1]
    c01 = -(r1[0] * r2[2] - r1[2] * r2[0])
    c02 = r1[0] * r2[1] - r1[1] * r2[0]
    det = r0[0] * c00 + r0[1] * c01 + r0[2] * c02
    if abs(det) < 1.0e-12:
        return None
    inv_d = 1.0 / det
    c10 = -(r0[1] * r2[2] - r0[2] * r2[1])
    c11 = r0[0] * r2[2] - r0[2] * r2[0]
    c12 = -(r0[0] * r2[1] - r0[1] * r2[0])
    c20 = r0[1] * r1[2] - r0[2] * r1[1]
    c21 = -(r0[0] * r1[2] - r0[2] * r1[0])
    c22 = r0[0] * r1[1] - r0[1] * r1[0]
    return (
        (c00 * inv_d, c10 * inv_d, c20 * inv_d),
        (c01 * inv_d, c11 * inv_d, c21 * inv_d),
        (c02 * inv_d, c12 * inv_d, c22 * inv_d),
    )


def _segment_unit_cube_chord_len(
    dp0: tuple[float, float, float],
    dp1: tuple[float, float, float],
    hx: float,
    hy: float,
    hz: float,
) -> float:
    """Exact world Euclidean chord length of ``[dp0, dp1]`` inside ``[-hx/2, hx/2] x ...``."""
    hs = (hx, hy, hz)
    t_in, t_out = 0.0, 1.0
    for d in range(3):
        q0 = dp0[d] / hs[d]
        dq = (dp1[d] - dp0[d]) / hs[d]
        if abs(dq) < 1.0e-12:
            if abs(q0) > 0.5:
                return 0.0
        else:
            ta = (-0.5 - q0) / dq
            tb = (0.5 - q0) / dq
            if ta > tb:
                ta, tb = tb, ta
            if ta > t_in:
                t_in = ta
            if tb < t_out:
                t_out = tb
            if t_out <= t_in:
                return 0.0
    dx = dp1[0] - dp0[0]
    dy = dp1[1] - dp0[1]
    dz = dp1[2] - dp0[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz) * (t_out - t_in)


def _fiber_voxel_occ(
    dp0: tuple[float, float, float],
    dp1: tuple[float, float, float],
    r_f: float,
    hx: float,
    hy: float,
    hz: float,
) -> float:
    l_ch = _segment_unit_cube_chord_len(dp0, dp1, hx, hy, hz)
    t_thin = (math.pi * r_f * r_f * l_ch) / (hx * hy * hz)
    if t_thin > 1.0:
        t_thin = 1.0
    h_min = min(hx, hy, hz)
    blend = (2.0 * r_f / h_min) - 1.0
    if blend <= 0.0:
        return t_thin
    if blend > 1.0:
        blend = 1.0
    dx, dy, dz = dp1[0] - dp0[0], dp1[1] - dp0[1], dp1[2] - dp0[2]
    d2 = dx * dx + dy * dy + dz * dz
    u_p = -(dp0[0] * dx + dp0[1] * dy + dp0[2] * dz) / max(d2, 1.0e-12)
    u_p = 0.0 if u_p < 0.0 else (1.0 if u_p > 1.0 else u_p)
    px, py, pz = dp0[0] + u_p * dx, dp0[1] + u_p * dy, dp0[2] + u_p * dz
    dist = math.sqrt(px * px + py * py + pz * pz)
    t_thick = min(1.0, max(0.0, (r_f - dist) / h_min + 0.5))
    return (1.0 - blend) * t_thin + blend * t_thick


def eval_gap_fibers_mu_scalar(
    seed: int,
    *,
    is_pancake: bool,
    u_c: float,
    v_c: float,
    n_local: float,
    w_air: float,
    mu_bar: float,
    j_inv: _Mat3,
    hx: float,
    hy: float,
    hz: float,
    salt_gap: int,
) -> float:
    """Exact mass-conserving ``Lchord`` loose & wall-to-wall bridging gap fibers (A3).

    Examples:
        >>> eye = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        >>> v = eval_gap_fibers_mu_scalar(
        ...     7, is_pancake=False, u_c=500.0, v_c=500.0, n_local=30.0, w_air=80.0,
        ...     mu_bar=1.2, j_inv=eye, hx=37.4, hy=37.4, hz=37.4, salt_gap=0,
        ... )
        >>> 0.0 <= v <= 5.0
        True
    """
    if w_air <= 8.0 or mu_bar <= 0.0:
        return 0.0
    prob = 0.28 + 0.55 * min(1.0, max(0.0, w_air / 150.0))
    if is_pancake:
        prob *= 0.60
    iu0 = int(math.floor(u_c / _L_GAP_CELL_UM))
    iv0 = int(math.floor(v_c / _L_GAP_CELL_UM))
    occ_sum = 0.0
    for di in (-1, 0, 1):
        iu = iu0 + di
        for dj in (-1, 0, 1):
            iv = iv0 + dj
            h0 = _hash_u64(seed, _CH_GAP_FIBER, iu, iv, salt_gap, 51)
            if _u20(h0, 0) >= prob:
                continue
            h1 = _hash_u64(seed, _CH_GAP_FIBER, iu, iv, salt_gap, 52)
            h2 = _hash_u64(seed, _CH_GAP_FIBER, iu, iv, salt_gap, 53)
            h3 = _hash_u64(seed, _CH_GAP_FIBER, iu, iv, salt_gap, 54)
            uc_f = (float(iu) + 0.5 + _J_GAP_CELL * (2.0 * _u20(h0, 20) - 1.0)) * _L_GAP_CELL_UM
            vc_f = (float(iv) + 0.5 + _J_GAP_CELL * (2.0 * _u20(h0, 40) - 1.0)) * _L_GAP_CELL_UM
            hlen = 0.5 * (150.0 + 490.0 * _u20(h1, 0))
            ang = _TWO_PI * _u20(h1, 20)
            du_f = hlen * math.cos(ang)
            dv_f = hlen * math.sin(ang)
            r_f = 5.0 + 9.0 * _u20(h2, 0) if _u20(h1, 40) < 0.70 else 14.0 + 4.0 * _u20(h2, 0)
            if _u20(h2, 20) < 0.30:
                n0, n1 = 0.0, w_air
            else:
                n0 = w_air * _u20(h2, 40)
                n1 = w_air * _u20(h3, 0)
            dq0 = (uc_f - du_f - u_c, vc_f - dv_f - v_c, n0 - n_local)
            dq1 = (uc_f + du_f - u_c, vc_f + dv_f - v_c, n1 - n_local)
            dp0 = (
                j_inv[0][0] * dq0[0] + j_inv[0][1] * dq0[1] + j_inv[0][2] * dq0[2],
                j_inv[1][0] * dq0[0] + j_inv[1][1] * dq0[1] + j_inv[1][2] * dq0[2],
                j_inv[2][0] * dq0[0] + j_inv[2][1] * dq0[1] + j_inv[2][2] * dq0[2],
            )
            dp1 = (
                j_inv[0][0] * dq1[0] + j_inv[0][1] * dq1[1] + j_inv[0][2] * dq1[2],
                j_inv[1][0] * dq1[0] + j_inv[1][1] * dq1[1] + j_inv[1][2] * dq1[2],
                j_inv[2][0] * dq1[0] + j_inv[2][1] * dq1[1] + j_inv[2][2] * dq1[2],
            )
            occ_sum += _fiber_voxel_occ(dp0, dp1, r_f, hx, hy, hz)
    par = _ply_params(is_pancake)
    return min(1.0, occ_sum) * mu_bar * (par.m_par + par.d_bnd)


def eval_cavern_wall_needle_mu_scalar(
    seed: int,
    *,
    is_pancake: bool,
    u_c: float,
    v_c: float,
    n_local: float,
    w_band: float,
    mu_bar: float,
    gu: tuple[float, float, float],
    gv: tuple[float, float, float],
    nh: tuple[float, float, float],
    edge_xyz_um: tuple[float, float, float],
) -> float:
    """Evaluate exact Lchord diagonal frayed needles projecting from open cavern walls.

    Examples:
        >>> v = eval_cavern_wall_needle_mu_scalar(
        ...     7, is_pancake=False, u_c=500.0, v_c=500.0, n_local=80.0, w_band=520.0,
        ...     mu_bar=1.0, gu=(1.0, 0.0, 0.0), gv=(0.0, 1.0, 0.0), nh=(0.0, 0.0, 1.0),
        ...     edge_xyz_um=(75.0, 75.0, 75.0),
        ... )
        >>> 0.0 <= v <= 5.0
        True
    """
    j_inv = _invert_3x3(gu, gv, nh)
    if j_inv is None:
        return 0.0
    hx, hy, hz = edge_xyz_um
    return eval_gap_fibers_mu_scalar(
        seed,
        is_pancake=is_pancake,
        u_c=u_c,
        v_c=v_c,
        n_local=n_local,
        w_air=w_band,
        mu_bar=mu_bar,
        j_inv=j_inv,
        hx=hx,
        hy=hy,
        hz=hz,
        salt_gap=7,
    )


# === Public vectorized wrappers ===


def _v5_cavity_wisp_cell_occ(
    seed: int,
    ch: int,
    iu: int,
    iv: int,
    salt_gap: int,
    prob: float,
    u_c: float,
    v_c: float,
    n_local: float,
    w_air: float,
    gu: tuple[float, float, float],
    gv: tuple[float, float, float],
    nh: tuple[float, float, float],
    hx: float,
    hy: float,
    hz: float,
) -> tuple[float, float]:
    """Evaluate one steep wall-anchored peeling/curling papyrus ribbon inside an open cavity."""
    h0 = _hash_u64(seed, ch, iu, iv, salt_gap, 1)
    if _u20(h0, 0) >= prob:
        return 0.0, 1.0
    h3 = _hash_u64(seed, ch, iu, iv, salt_gap, 4)
    w_fade = max(0.0, min(1.0, (w_air - 36.0 - 55.0 * _u20(h3, 40)) / 52.0))
    if w_fade <= 1.0e-9:
        return 0.0, 1.0
    uc_r = (float(iu) + 0.5 + 0.34 * (2.0 * _u20(h0, 20) - 1.0)) * 380.0
    vc_r = (float(iv) + 0.5 + 0.34 * (2.0 * _u20(h0, 40) - 1.0)) * 380.0
    h1 = _hash_u64(seed, ch, iu, iv, salt_gap, 2)
    lu = 110.0 + 125.0 * _u20(h1, 0)
    lv = 140.0 + 145.0 * _u20(h1, 20)
    ang = (2.0 * _u20(h1, 40) - 1.0) * 1.15
    ca, sa = math.cos(ang), math.sin(ang)
    du = ca * (u_c - uc_r) + sa * (v_c - vc_r)
    dv = -sa * (u_c - uc_r) + ca * (v_c - vc_r)
    if abs(du) > lu + 220.0 or abs(dv) > lv + 220.0:
        return 0.0, 1.0
    uux = ca * gu[0] + sa * gv[0]
    uuy = ca * gu[1] + sa * gv[1]
    uuz = ca * gu[2] + sa * gv[2]
    wua, wub, wuc = _sort3_desc(hx * uux, hy * uuy, hz * uuz)
    mu_u = _slab_frac_1d(-lu, lu, du, wua, wub, wuc)
    if mu_u <= 1.0e-9:
        return 0.0, 1.0
    vvx = -sa * gu[0] + ca * gv[0]
    vvy = -sa * gu[1] + ca * gv[1]
    vvz = -sa * gu[2] + ca * gv[2]
    wva, wvb, wvc = _sort3_desc(hx * vvx, hy * vvy, hz * vvz)
    mu_v = _slab_frac_1d(-lv, lv, dv, wva, wvb, wvc)
    if mu_v <= 1.0e-9:
        return 0.0, 1.0
    h2 = _hash_u64(seed, ch, iu, iv, salt_gap, 3)
    sgn_u = -1.0 if ((h2 >> 60) & 1) != 0 else 1.0
    n_mid = (0.30 + 0.40 * _u20(h2, 0)) * w_air
    half_u = sgn_u * (0.28 + 0.20 * _u20(h2, 20)) * w_air
    half_v = (2.0 * _u20(h2, 40) - 1.0) * 0.24 * w_air
    dn_du = half_u / lu
    dn_dv = half_v / lv
    n_arc = n_mid + dn_du * du + dn_dv * dv
    ht_w = 8.5 + 8.0 * _u20(h3, 0)
    amp_w = 0.80 + 0.34 * _u20(h3, 20)
    d_w = n_local - n_arc
    ku = -dn_du * ca + dn_dv * sa
    kv = -dn_du * sa - dn_dv * ca
    wx = ku * gu[0] + kv * gv[0] + nh[0]
    wy = ku * gu[1] + kv * gv[1] + nh[1]
    wz = ku * gu[2] + kv * gv[2] + nh[2]
    wn_norm = math.sqrt(wx * wx + wy * wy + wz * wz)
    inv_n = 1.0 / max(wn_norm, 1.0e-12)
    d_perp = d_w * inv_n
    wa, wb, wc = _sort3_desc(hx * wx * inv_n, hy * wy * inv_n, hz * wz * inv_n)
    occ_n = _slab_frac_1d(-ht_w, ht_w, d_perp, wa, wb, wc)
    if occ_n <= 1.0e-9:
        return 0.0, 1.0
    return occ_n * mu_u * mu_v * w_fade, amp_w


def eval_v5_cavity_wisps_mu_scalar(
    seed: int,
    *,
    u_c: float,
    v_c: float,
    n_local: float,
    w_air: float,
    mu_bar: float,
    gu: tuple[float, float, float],
    gv: tuple[float, float, float],
    nh: tuple[float, float, float],
    hx: float,
    hy: float,
    hz: float,
    salt_gap: int,
) -> float:
    """Exact box-integrated steep curling/peeling papyrus ribbon wisps inside open cavities."""
    if w_air <= 36.0 or mu_bar <= 0.0:
        return 0.0
    prob = 0.74
    iu0 = int(math.floor(u_c / 380.0))
    iv0 = int(math.floor(v_c / 380.0))
    occ_sum = 0.0
    mu_acc = 0.0
    for ly in (0, 1):
        ch = 647 + ly
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                occ_i, amp_i = _v5_cavity_wisp_cell_occ(
                    seed, ch, iu0 + di, iv0 + dj, salt_gap, prob,
                    u_c, v_c, n_local, w_air, gu, gv, nh, hx, hy, hz,
                )
                if occ_i > 1.0e-9:
                    rem = max(0.0, 1.0 - occ_sum)
                    add = occ_i if occ_i < rem else rem
                    occ_sum += add
                    mu_acc += add * amp_i
    return mu_acc * mu_bar * 0.94


def _eval_slot_gap_fibers_scalar(
    seed: int,
    is_pancake: bool,
    ui: float,
    vi: float,
    gu: tuple[float, float, float],
    gv: tuple[float, float, float],
    nh: tuple[float, float, float],
    bn: float,
    cn: float,
    wn: tuple[float, float, float],
    al: float,
    tp: float,
    wd: float,
    ws_i: float,
    m_i: float,
    hx: float,
    hy: float,
    hz: float,
    is_v5: bool = False,
) -> float:
    j_inv = _invert_3x3(gu, gv, nh)
    if j_inv is None:
        return 0.0
    a_hi = max(0.0, ws_i - al - 2.0 * tp - wd)
    comps = (
        (bn, al, 0),
        (bn + ws_i - a_hi, a_hi, 1),
        (bn + al + tp, wd, 2),
    )
    mu_gap = 0.0
    for lo, width, salt in comps:
        if width > 8.0 and _slab_frac_1d(lo, lo + width, cn, wn[0], wn[1], wn[2]) > 1.0e-6:
            mu_gap += eval_gap_fibers_mu_scalar(
                seed,
                is_pancake=is_pancake,
                u_c=ui,
                v_c=vi,
                n_local=cn - lo,
                w_air=width,
                mu_bar=m_i,
                j_inv=j_inv,
                hx=hx,
                hy=hy,
                hz=hz,
                salt_gap=salt,
            )
            if is_v5 and (not is_pancake) and width > 36.0:
                mu_gap += eval_v5_cavity_wisps_mu_scalar(
                    seed,
                    u_c=ui,
                    v_c=vi,
                    n_local=cn - lo,
                    w_air=width,
                    mu_bar=m_i,
                    gu=gu,
                    gv=gv,
                    nh=nh,
                    hx=hx,
                    hy=hy,
                    hz=hz,
                    salt_gap=salt,
                )
    return mu_gap


def eval_discrete_slot_mu_vec(
    seed: int,
    *,
    is_pancake: bool,
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    r_eff_um: NDArray[np.float64],
    grad_phi_xyz: NDArray[np.float64],
    grad_z_ref_xyz: NDArray[np.float64],
    n_hat_xyz: NDArray[np.float64],
    base_n: NDArray[np.float64],
    center_n: NDArray[np.float64],
    wn_xyz: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    a_lo: NDArray[np.float64],
    t_p: NDArray[np.float64],
    w_dl: NDArray[np.float64],
    w_slot: NDArray[np.float64],
    f_r: NDArray[np.float64],
    f_v: NDArray[np.float64],
    f_slot: NDArray[np.float64],
    f_tear: NDArray[np.float64],
    mu_bar: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    kernels: KernelTables,
    use_system_marginal: bool,
    include_micro_texture: bool,
    f_mat_r: NDArray[np.float64] | None = None,
    f_bnd_r: NDArray[np.float64] | None = None,
    f_mat_v: NDArray[np.float64] | None = None,
    f_bnd_v: NDArray[np.float64] | None = None,
    is_v4: bool = False,
    is_v5: bool = False,
    u_bend: NDArray[np.float64] | None = None,
    disable_gap_fibers: bool = False,
) -> NDArray[np.float64]:
    """Evaluate exact discrete 2-ply bundle + gap-fiber attenuation for one wrap slot."""
    n_pts = u_um.size
    out = np.zeros(n_pts, dtype=np.float64)
    if n_pts == 0:
        return out
    hx, hy, hz = edge_xyz_um
    cr, sr, cv, sv = ply_twist_sincos(seed)
    tap_offs = tuple(float(x) for x in kernels.tap_offsets_um)
    tap_wts = tuple(float(x) for x in kernels.tap_weights)
    for i in range(n_pts):
        fsl = float(f_slot[i])
        if abs(fsl) <= 1.0e-9:
            continue
        fr_i, fv_i = float(f_r[i]), float(f_v[i])
        m_i, ft_i = float(mu_bar[i]), float(f_tear[i])
        fmr = float(f_mat_r[i]) if f_mat_r is not None else 1.0
        fbr = float(f_bnd_r[i]) if f_bnd_r is not None else 1.0
        fmv = float(f_mat_v[i]) if f_mat_v is not None else 1.0
        fbv = float(f_bnd_v[i]) if f_bnd_v is not None else 1.0
        ub_i = float(u_bend[i]) if u_bend is not None else 0.0
        if not include_micro_texture:
            out[i] = (fr_i * fmr + fv_i * fmv) * m_i
            continue
        re = float(r_eff_um[i])
        gu = (
            re * float(grad_phi_xyz[i, 0]),
            re * float(grad_phi_xyz[i, 1]),
            re * float(grad_phi_xyz[i, 2]),
        )
        gv = (
            float(grad_z_ref_xyz[i, 0]),
            float(grad_z_ref_xyz[i, 1]),
            float(grad_z_ref_xyz[i, 2]),
        )
        ui, vi = float(u_um[i]), float(v_um[i])
        nh = (float(n_hat_xyz[i, 0]), float(n_hat_xyz[i, 1]), float(n_hat_xyz[i, 2]))
        vn = (hx * nh[0], hy * nh[1], hz * nh[2])
        wn = _sort3_desc(float(wn_xyz[0][i]), float(wn_xyz[1][i]), float(wn_xyz[2][i]))
        bn, cn = float(base_n[i]), float(center_n[i])
        al, tp, wd, ws_i = float(a_lo[i]), float(t_p[i]), float(w_dl[i]), float(w_slot[i])
        inv_ft = (1.0 / ft_i) if ft_i > 1.0e-12 else 0.0

        vs_r = (
            hx * (-sr * gu[0] + cr * gv[0]),
            hy * (-sr * gu[1] + cr * gv[1]),
            hz * (-sr * gu[2] + cr * gv[2]),
        )
        ws_r = _sort3_desc(vs_r[0], vs_r[1], vs_r[2])
        vt_r = (
            hx * (cr * gu[0] + sr * gv[0]),
            hy * (cr * gu[1] + sr * gv[1]),
            hz * (cr * gu[2] + sr * gv[2]),
        )
        wt_r = _sort3_desc(vt_r[0], vt_r[1], vt_r[2])
        mu_r = eval_one_ply_discrete_mu_scalar(
            seed,
            is_pancake=is_pancake,
            ply_tag=0,
            s_c=-ui * sr + vi * cr,
            t_c=ui * cr + vi * sr,
            vs=vs_r,
            ws=ws_r,
            wt=wt_r,
            n_lo=bn + al,
            n_hi=bn + al + tp,
            center_n=cn,
            vn=vn,
            wn=wn,
            f_ply=fr_i * inv_ft,
            mu_bar=m_i,
            tap_offs=tap_offs,
            tap_wts=tap_wts,
            use_marginal=use_system_marginal,
            f_mat_keep=fmr,
            f_bnd_keep=fbr,
            vt=vt_r,
            is_v4=is_v4,
            is_v5=is_v5,
            u_bend=ub_i,
        ) * ft_i

        vs_v = (
            hx * (cv * gu[0] + sv * gv[0]),
            hy * (cv * gu[1] + sv * gv[1]),
            hz * (cv * gu[2] + sv * gv[2]),
        )
        ws_v = _sort3_desc(vs_v[0], vs_v[1], vs_v[2])
        vt_v = (
            hx * (-sv * gu[0] + cv * gv[0]),
            hy * (-sv * gu[1] + cv * gv[1]),
            hz * (-sv * gu[2] + cv * gv[2]),
        )
        wt_v = _sort3_desc(vt_v[0], vt_v[1], vt_v[2])
        mu_v = eval_one_ply_discrete_mu_scalar(
            seed,
            is_pancake=is_pancake,
            ply_tag=1,
            s_c=ui * cv + vi * sv,
            t_c=-ui * sv + vi * cv,
            vs=vs_v,
            ws=ws_v,
            wt=wt_v,
            n_lo=bn + al + tp + wd,
            n_hi=bn + al + 2.0 * tp + wd,
            center_n=cn,
            vn=vn,
            wn=wn,
            f_ply=fv_i * inv_ft,
            mu_bar=m_i,
            tap_offs=tap_offs,
            tap_wts=tap_wts,
            use_marginal=use_system_marginal,
            f_mat_keep=fmv,
            f_bnd_keep=fbv,
            vt=vt_v,
            is_v4=is_v4,
            is_v5=is_v5,
            u_bend=ub_i,
        ) * ft_i

        mu_gap = 0.0
        if not disable_gap_fibers and (fsl - fr_i - fv_i) > 1.0e-5 and ft_i > 1.0e-6:
            mu_gap = _eval_slot_gap_fibers_scalar(
                seed, is_pancake, ui, vi, gu, gv, nh, bn, cn, wn, al, tp, wd, ws_i, m_i, hx, hy, hz,
                is_v5=is_v5,
            )
        out[i] = mu_r + mu_v + mu_gap * ft_i
    return out
