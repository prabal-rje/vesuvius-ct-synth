"""Pure P5 exact-GT evaluators for tears, tongues, webs, flakes, breccia, pockets, and rind.

Every function in this module is mirrored bit-for-bit in
``src/vesuvius_synth/native/scroll_overlays.h``:
- ``eval_tear_keep_frac_vec``: comb-staggered jagged tear lines with exact box anti-aliasing
  along ``u`` and signed distance to the nearest free torn edge.
- ``eval_breccia_grains_mu``: dual-scale (160 um / 420 um) single-hash granular volcanic
  breccia & ash crusts (pumice, lithic clasts, bright mineral crystals, fine matrix paste).
- ``eval_pockets_sdf_and_kind``: exterior up-facing ledge ash crusts and enclosed
  ``MASKED_AIR`` alcoves (recessed exterior pockets), contributing ``d_pocket`` to the export mask.
- ``eval_cavern_overlays_vec``: certified curled tongues, roof-to-floor bridging webs, and
  tumbled ``SO(3)`` detached flakes evaluated exclusively inside host ``S-block`` caverns.
- ``eval_exterior_rind_occ``: sparse partial bright exterior mineral rind inside the collar.

File map:
- Types & constants: OverlayHit frozen record and grain/rind physical constants.
- Comb-staggered tears: exact box-antialiased tear keep fraction and free-end distance.
- Dual-scale granular breccia: single-hash O(1) pumice/lithic/crystal grain field.
- Exterior pockets & rind: repose-angle ledge ash, enclosed MASKED_AIR, and outer rind.
- Cavern overlays: curled tongues, bridging webs, and tumbled SO(3) flakes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import (
    OverlayBlock,
    OverlayKind,
    StrippingOp,
)
from vesuvius_ct_synth.scroll.kinematics import SpiralRefLaw, smooth_3d_field_f64
from vesuvius_ct_synth.stateless_fields import FieldChannel

# === Types & constants ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12
_INV_2P20: Final[float] = 1.0 / float(1 << 20)
_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_U64_MASK: Final[int] = (1 << 64) - 1
_SM64_C1: Final[int] = 0x9E3779B97F4A7C15
_SM64_M1: Final[int] = 0xBF58476D1CE4E5B9
_SM64_M2: Final[int] = 0x94D049BB133111EB
_SM64_H2: Final[int] = 0xD1B54A32D192ED03
_MASK_20: Final[int] = 0xFFFFF
_MASK_53: Final[int] = (1 << 53) - 1
_DEGEN_W_EPS: Final[float] = 1.0e-12
_REL_DEGEN_TOL: Final[float] = 1.0e-3
_GL2_OFFSET: Final[float] = 0.5 / math.sqrt(3.0)
_CH_CUBOID: Final[int] = 605
_TEAR_FREQ_V: Final[float] = 1.0 / 1400.0
_RIND_COV_RADIUS_UM: Final[float] = 15_000.0

_OCT_CELLS_UM: Final[tuple[float, ...]] = (40.0, 80.0, 160.0, 320.0, 480.0)
_OCT_PROBS: Final[tuple[float, ...]] = (
    0.36,
    0.36 * (2.0**0.4),
    0.36 * (2.0**0.8),
    0.36 * (2.0**1.2),
    0.90,
)
_MEAN_VOL_FRAC: Final[float] = 0.2936


class GrainHostKind(IntEnum):
    """Host-specific mineral/breccia placement regime (host-specific breccia targeting)."""

    CORE_BED = 0
    CAVERN_BRECCIA = 1
    LEDGE_ASH = 2
    FAULT_CRACK = 3
    SHEET_FLECK_0814 = 4
    SHEET_FLECK_0009B = 5
    V5_CORE_BED = 6


@dataclass(frozen=True, slots=True)
class GrainHostSpec:
    """Calibrated octave range, packing density, species cutoffs, and matrix mu per host."""

    oct_lo: int
    oct_hi: int
    f_density: float
    mu_matrix: float
    p_dark: float
    p_ash: float
    p_lithic: float
    mu_mean_species: float


_HOST_SPECS: Final[tuple[GrainHostSpec, ...]] = (
    # CORE_BED: 0814 ragged core (77x enrichment, 8x14 max clast, peak 255)
    GrainHostSpec(0, 4, 0.96, 0.56, 0.14, 0.42, 0.625, 2.180),
    # CAVERN_BRECCIA: 0814 breccia-filled caverns & connected B-voids
    GrainHostSpec(0, 4, 0.94, 0.58, 0.14, 0.42, 0.64, 2.150),
    # LEDGE_ASH: bright angular volcanic rubble beds on sheltered up-facing exterior ledges
    GrainHostSpec(0, 4, 0.90, 0.54, 0.15, 0.48, 0.72, 1.940),
    # FAULT_CRACK: open fault cracks (air between grains, size-filtered)
    GrainHostSpec(0, 2, 0.45, 0.0, 0.15, 0.60, 0.92, 1.578),
    # SHEET_FLECK_0814: scattered crisp 0814 mineral specks (octaves 0..2, lithic + crystal)
    GrainHostSpec(0, 2, 0.0012, 0.0, 0.0, 0.0, 0.44, 3.100),
    # SHEET_FLECK_0009B: scattered crisp 0009B mineral flecks (octaves 0..2)
    GrainHostSpec(0, 2, 0.0020, 0.0, 0.0, 0.0, 0.35, 3.240),
    # V5_CORE_BED: dusty fine/medium pyroclastic bed + sparse crisp volcanic pebbles (<=125 um)
    GrainHostSpec(0, 2, 0.84, 0.66, 0.16, 0.52, 0.82, 1.560),
)


@dataclass(frozen=True, slots=True)
class OverlayHit:
    """Exact cavern-interior overlay hit record (tongues, bridging webs, detached flakes)."""

    hit_kind: NDArray[np.int8]  # OverlayKind int8 (0 = NONE)
    hit_id: NDArray[np.int16]  # Overlay element index or -1
    wrap_id: NDArray[np.int16]  # Donor wrap for tongues/webs; -1 for detached flakes
    source_wrap_id: NDArray[np.int16]  # Donor wrap k for both tongues/webs and flakes
    u_um: NDArray[np.float64]
    v_um: NDArray[np.float64]
    n_um: NDArray[np.float64]
    normal_xyz: NDArray[np.float64]  # (N, 3) unit normal in world (x, y, z)
    occ: NDArray[np.float64]  # Anti-aliased volume occupancy in [0, 1]


# === Comb-staggered tears ===


def eval_tear_keep_frac_vec(
    stripping: StrippingOp,
    spiral: SpiralRefLaw,
    k_wrap: NDArray[np.int64],
    phi_rad: NDArray[np.float64],
    v_um: NDArray[np.float64],
    w_u_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    """Evaluate exact per-turn angle-anchored box-antialiased tear keep fraction and edge dist.

    Computes per-turn local arc offset ``s = U(2*pi*k + phi_e + dphi) - U(2*pi*k + phi_e)``
    with continuous seam unwrap ``dphi in [-pi, pi)`` so multi-wrap tears hit every turn in
    ``[k0, k1]`` instead of missing outer turns.

    Examples:
        >>> from vesuvius_ct_synth.scroll.destruction import empty_stripping
        >>> sp = SpiralRefLaw(60, 400.0, 15000.0, 0.0, 400.0, np.linspace(0.0, 1e6, 16))
        >>> st = empty_stripping(10000.0)
        >>> f, torn, _ = eval_tear_keep_frac_vec(
        ...     st, sp, np.array([5]), np.array([1.0]), np.array([5000.0]), np.array([36.0])
        ... )
        >>> float(f[0]) == 1.0 and not bool(torn[0])
        True
    """
    n_pts = k_wrap.size
    keep = np.ones(n_pts, dtype=np.float64)
    torn = np.zeros(n_pts, dtype=np.bool_)
    free_dist = np.full(n_pts, 1.0e6, dtype=np.float64)
    n_tears = stripping.tear_k0.size
    if (not stripping.enabled) or n_tears == 0 or n_pts == 0:
        return keep, torn, free_dist

    wu_eff = np.maximum(w_u_um, 18.0)
    kf = k_wrap.astype(np.float64)
    for j in range(n_tears):
        k0 = int(stripping.tear_k0[j])
        k1 = int(stripping.tear_k1[j])
        zlo = float(stripping.tear_z_lo_um[j])
        zhi = float(stripping.tear_z_hi_um[j])
        active = (
            (k_wrap >= k0) & (k_wrap <= k1) & (v_um >= zlo - 950.0) & (v_um <= zhi + 950.0)
        )
        if not bool(np.any(active)):
            continue
        idx = np.nonzero(active)[0]
        phi0 = float(stripping.tear_phi0_rad[j])
        # Continuous wrapped angular offset across 0 / 2*pi seam
        dphi = np.remainder(phi_rad[idx] - phi0 + math.pi, _TWO_PI) - math.pi
        th_base = np.maximum(0.0, _TWO_PI * kf[idx] + phi0)
        th_pt = np.maximum(0.0, th_base + dphi)
        s_local = spiral.arc_length_u(th_pt) - spiral.arc_length_u(th_base)
        # Per-wrap Z-end stagger and lens-tapered tear width -> sharp frayed wedge tips (zero box)
        z_st = 900.0 * np.sin(2.13 * kf[idx] + 0.7 * float(j))
        z_lo_k = zlo + z_st
        z_hi_k = zhi - 0.85 * z_st
        span_z = np.maximum(z_hi_k - z_lo_k, 400.0)
        tz = np.clip((v_um[idx] - z_lo_k) / span_z, 0.0, 1.0)
        w_gap = 2200.0 * np.power(np.maximum(0.0, 4.0 * tz * (1.0 - tz)), 0.85)
        fray = (
            float(stripping.tear_jitter_um[j]) * np.sin(v_um[idx] * _TEAR_FREQ_V + 1.37 * kf[idx])
            + 160.0 * np.sin(v_um[idx] * (1.0 / 480.0) + 2.91 * kf[idx] + float(j))
        )
        s_line = float(stripping.tear_stagger_um[j]) * (kf[idx] - float(k0)) + fray
        s_mid = (s_line + 1100.0) if int(stripping.tear_keep_below[j]) != 0 else (s_line - 1100.0)
        half_g = 0.5 * w_gap
        half_w = 0.5 * wu_eff[idx]
        ov_lo = np.maximum(s_local - half_w, s_mid - half_g)
        ov_hi = np.minimum(s_local + half_w, s_mid + half_g)
        tear_occ = np.maximum(0.0, ov_hi - ov_lo) / wu_eff[idx]
        sd = np.abs(s_local - s_mid) - half_g
        keep[idx] *= 1.0 - tear_occ
        torn[idx] |= (w_gap > 1.0) & (sd < 0.0)
        free_dist[idx] = np.where(
            w_gap > 1.0, np.minimum(free_dist[idx], np.abs(sd)), free_dist[idx]
        )
    return keep, torn, free_dist


# === 5-octave angular cuboid + L/T-twin breccia & minerals ===


def _ov_sm64_mix(x: int) -> int:
    z = (x + _SM64_C1) & _U64_MASK
    z = ((z ^ (z >> 30)) * _SM64_M1) & _U64_MASK
    z = ((z ^ (z >> 27)) * _SM64_M2) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def _ov_hash(seed: int, c0: int, c1: int, c2: int, c3: int) -> int:
    st = seed & _U64_MASK
    st = _ov_sm64_mix(st ^ _CH_CUBOID)
    st = _ov_sm64_mix(st ^ (c0 & _U64_MASK))
    st = _ov_sm64_mix(st ^ (c1 & _U64_MASK))
    st = _ov_sm64_mix(st ^ (c2 & _U64_MASK))
    return _ov_sm64_mix(st ^ (c3 & _U64_MASK))


def _ov_u20(h: int, shift: int) -> float:
    return float((h >> shift) & _MASK_20) * _INV_2P20


def _ov_sort3_desc(w0: float, w1: float, w2: float) -> tuple[float, float, float]:
    x, y, z = abs(w0), abs(w1), abs(w2)
    if x < y:
        x, y = y, x
    if y < z:
        y, z = z, y
    if x < y:
        x, y = y, x
    return x, y, z


def _ov_cdf_2d(u: float, a: float, b: float) -> float:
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


def _ov_plane_box_cdf(t: float, pc: float, a: float, b: float, c: float) -> float:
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
            u * u * u - pa * pa * pa - pb * pb * pb - pc_ * pc_ * pc_
            + pab * pab * pab + pac * pac * pac + pbc * pbc * pbc - pabc * pabc * pabc
        )
        res = p / (6.0 * a * b * c)
        return 0.0 if res < 0.0 else (1.0 if res > 1.0 else res)
    f1 = _ov_cdf_2d(u - c * (0.5 - _GL2_OFFSET), a, b)
    f2 = _ov_cdf_2d(u - c * (0.5 + _GL2_OFFSET), a, b)
    return 0.5 * (f1 + f2)


def _ov_slab(lo: float, hi: float, c: float, w: tuple[float, float, float]) -> float:
    if hi <= lo:
        return 0.0
    return _ov_plane_box_cdf(hi, c, w[0], w[1], w[2]) - _ov_plane_box_cdf(lo, c, w[0], w[1], w[2])


def _ov_clump_600(seed: int, cx: float, cy: float, cz: float) -> float:
    sx, sy, sz = cx / 600.0, cy / 600.0, cz / 600.0
    ix, iy, iz = int(math.floor(sx)), int(math.floor(sy)), int(math.floor(sz))
    fx, fy, fz = sx - float(ix), sy - float(iy), sz - float(iz)
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)
    c000 = 2.0 * _ov_u20(_ov_hash(seed, ix, iy, iz, 9), 0) - 1.0
    c100 = 2.0 * _ov_u20(_ov_hash(seed, ix + 1, iy, iz, 9), 0) - 1.0
    c010 = 2.0 * _ov_u20(_ov_hash(seed, ix, iy + 1, iz, 9), 0) - 1.0
    c110 = 2.0 * _ov_u20(_ov_hash(seed, ix + 1, iy + 1, iz, 9), 0) - 1.0
    c001 = 2.0 * _ov_u20(_ov_hash(seed, ix, iy, iz + 1, 9), 0) - 1.0
    c101 = 2.0 * _ov_u20(_ov_hash(seed, ix + 1, iy, iz + 1, 9), 0) - 1.0
    c011 = 2.0 * _ov_u20(_ov_hash(seed, ix, iy + 1, iz + 1, 9), 0) - 1.0
    c111 = 2.0 * _ov_u20(_ov_hash(seed, ix + 1, iy + 1, iz + 1, 9), 0) - 1.0
    x00 = c000 + ux * (c100 - c000)
    x10 = c010 + ux * (c110 - c010)
    x01 = c001 + ux * (c101 - c001)
    x11 = c011 + ux * (c111 - c011)
    val = (x00 + uy * (x10 - x00)) * (1.0 - uz) + (x01 + uy * (x11 - x01)) * uz
    return 1.0 + 0.75 * val


def _shoemake_rot(
    u1: float, u2: float, u3: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    s1 = math.sqrt(max(0.0, 1.0 - u1))
    s2 = math.sqrt(max(0.0, u1))
    t1 = _TWO_PI * u2
    t2 = _TWO_PI * u3
    qx, qy = s1 * math.sin(t1), s1 * math.cos(t1)
    qz, qw = s2 * math.sin(t2), s2 * math.cos(t2)
    return (
        (1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)),
        (2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)),
        (2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)),
    )


def _species_mu_scalar(
    seed: int,
    ix: int,
    iy: int,
    iz: int,
    salt_base: int,
    u_sp: float,
    u_mu: float,
    sp: GrainHostSpec,
) -> float:
    if u_sp < sp.p_dark:
        return 0.14 + 0.22 * u_mu
    if u_sp < sp.p_ash:
        return 0.95 + 0.75 * u_mu
    if u_sp < sp.p_lithic:
        return 1.75 + 1.10 * u_mu
    h5 = _ov_hash(seed, ix, iy, iz, salt_base + 5)
    h5b = _ov_sm64_mix(h5 ^ _SM64_H2)
    u1 = (float(h5 & _MASK_53) + 0.5) * _INV_2P53
    u2 = (float(h5b & _MASK_53) + 0.5) * _INV_2P53
    zn = math.sqrt(-2.0 * math.log(u1)) * math.cos(_TWO_PI * u2)
    mc = math.exp(math.log(3.6) + 0.30 * zn)
    return 2.75 if mc < 2.75 else (5.80 if mc > 5.80 else mc)


def _chamfer_slab_occ(
    p0: float,
    p1: float,
    p2: float,
    a: tuple[float, float, float],
    rot: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    hx: float,
    hy: float,
    hz: float,
    s0: float,
    s1: float,
    s2: float,
) -> float:
    """Two-sided octahedral bevel cut ``|s0*p0/a0 + s1*p1/a1 + s2*p2/a2| <= 2.08``."""
    ia0, ia1, ia2 = s0 / a[0], s1 / a[1], s2 / a[2]
    nx = ia0 * rot[0][0] + ia1 * rot[1][0] + ia2 * rot[2][0]
    ny = ia0 * rot[0][1] + ia1 * rot[1][1] + ia2 * rot[2][1]
    nz = ia0 * rot[0][2] + ia1 * rot[1][2] + ia2 * rot[2][2]
    nrm = math.sqrt(nx * nx + ny * ny + nz * nz)
    inv_n = 1.0 / max(nrm, 1.0e-12)
    pc = (ia0 * p0 + ia1 * p1 + ia2 * p2) * inv_n
    lim = 2.08 * inv_n
    wc = _ov_sort3_desc(hx * nx * inv_n, hy * ny * inv_n, hz * nz * inv_n)
    return _ov_slab(-lim, lim, pc, wc)


def _eval_cuboid_twin_occ(
    dx: float,
    dy: float,
    dz: float,
    a: tuple[float, float, float],
    rot: tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
    is_twin: bool,
    h4: int,
    hx: float,
    hy: float,
    hz: float,
    h_eff: float,
) -> float:
    a0, a1, a2 = a
    b0, b1, b2 = 0.55 * a1, 0.88 * a0, 0.82 * a2
    sgn0 = 1.0 if ((h4 >> 60) & 1) else -1.0
    sgn1 = 1.0 if ((h4 >> 61) & 1) else -1.0
    d0 = sgn0 * a0 * (0.55 + 0.35 * _ov_u20(h4, 20))
    d1 = (sgn1 * a1 * (0.35 + 0.30 * _ov_u20(h4, 40))) if ((h4 >> 62) & 1) else 0.0
    # 4 disjoint corner bevels at |x+y+z|<=2.08 and |x-y+z|<=2.08 => exact volume factor 0.9351
    v1 = 8.0 * a0 * a1 * a2 * 0.9351
    v_ov = 0.0
    lo0 = hi0 = lo1 = hi1 = lo2 = hi2 = 0.0
    if is_twin:
        lo0, hi0 = max(-a0, d0 - b0), min(a0, d0 + b0)
        lo1, hi1 = max(-a1, d1 - b1), min(a1, d1 + b1)
        lo2, hi2 = max(-a2, -b2), min(a2, b2)
        if hi0 > lo0 and hi1 > lo1 and hi2 > lo2:
            v_ov = (hi0 - lo0) * (hi1 - lo1) * (hi2 - lo2)
        vol = v1 + 8.0 * b0 * b1 * b2 - v_ov
    else:
        vol = v1

    a_eq = 0.5 * (vol ** (1.0 / 3.0))
    a_min = min(a0, a1, a2)
    a_max = max(a0, a1, a2)
    occ_q = 0.0
    if a_min < 0.60 * h_eff:
        qx = max(0.0, min(dx + a_eq, 0.5 * hx) - max(dx - a_eq, -0.5 * hx)) / hx
        qy = max(0.0, min(dy + a_eq, 0.5 * hy) - max(dy - a_eq, -0.5 * hy)) / hy
        qz = max(0.0, min(dz + a_eq, 0.5 * hz) - max(dz - a_eq, -0.5 * hz)) / hz
        occ_q = qx * qy * qz
        if a_max <= 0.35 * h_eff:
            return occ_q

    px, py, pz = -dx, -dy, -dz
    p0 = rot[0][0] * px + rot[0][1] * py + rot[0][2] * pz
    p1 = rot[1][0] * px + rot[1][1] * py + rot[1][2] * pz
    p2 = rot[2][0] * px + rot[2][1] * py + rot[2][2] * pz
    w0 = _ov_sort3_desc(hx * rot[0][0], hy * rot[0][1], hz * rot[0][2])
    w1 = _ov_sort3_desc(hx * rot[1][0], hy * rot[1][1], hz * rot[1][2])
    w2 = _ov_sort3_desc(hx * rot[2][0], hy * rot[2][1], hz * rot[2][2])
    occ_s = (
        _ov_slab(-a0, a0, p0, w0)
        * _ov_slab(-a1, a1, p1, w1)
        * _ov_slab(-a2, a2, p2, w2)
        * _chamfer_slab_occ(p0, p1, p2, a, rot, hx, hy, hz, 1.0, 1.0, 1.0)
        * _chamfer_slab_occ(p0, p1, p2, a, rot, hx, hy, hz, 1.0, -1.0, 1.0)
    )
    if is_twin:
        o2 = (
            _ov_slab(d0 - b0, d0 + b0, p0, w0)
            * _ov_slab(d1 - b1, d1 + b1, p1, w1)
            * _ov_slab(-b2, b2, p2, w2)
        )
        ov = (
            _ov_slab(lo0, hi0, p0, w0) * _ov_slab(lo1, hi1, p1, w1) * _ov_slab(lo2, hi2, p2, w2)
            if v_ov > 0.0
            else 0.0
        )
        occ_s = min(1.0, max(0.0, occ_s + o2 - ov))
    if a_min >= 0.60 * h_eff:
        return occ_s
    t = min(1.0, max(0.0, (a_eq / h_eff - 0.35) / 0.25))
    return (1.0 - t) * occ_q + t * occ_s


def _eval_grain_cell_pt(
    seed: int,
    ix: int,
    iy: int,
    iz: int,
    salt: int,
    c_o: float,
    off: tuple[float, float, float],
    p_base: float,
    p_lo: float,
    p_hi: float,
    sp: GrainHostSpec,
    xyz: tuple[float, float, float],
    h_xyz: tuple[float, float, float],
    h_eff: float,
    h_diag: float,
    max_half_um: float,
) -> tuple[float, float]:
    h0 = _ov_hash(seed, ix, iy, iz, salt)
    u_ex = _ov_u20(h0, 0)
    if u_ex >= p_hi:
        return 0.0, 0.0
    h1 = _ov_hash(seed, ix, iy, iz, salt + 1)
    cx = (float(ix) + 0.5 + 0.20 * (2.0 * _ov_u20(h0, 20) - 1.0)) * c_o - off[0]
    cy = (float(iy) + 0.5 + 0.20 * (2.0 * _ov_u20(h0, 40) - 1.0)) * c_o - off[1]
    cz = (float(iz) + 0.5 + 0.20 * (2.0 * _ov_u20(h1, 0) - 1.0)) * c_o - off[2]
    if u_ex >= p_lo and u_ex >= min(1.0, p_base * _ov_clump_600(seed, cx, cy, cz)):
        return 0.0, 0.0
    h2 = _ov_hash(seed, ix, iy, iz, salt + 2)
    a0 = c_o * (0.20 + 0.24 * _ov_u20(h1, 20))
    a1 = c_o * (0.20 + 0.24 * _ov_u20(h1, 40))
    a2 = c_o * (0.20 + 0.24 * _ov_u20(h2, 0))
    if max_half_um > 0.0 and max(a0, a1, a2) >= max_half_um:
        return 0.0, 0.0
    h3 = _ov_hash(seed, ix, iy, iz, salt + 3)
    is_tw = _ov_u20(h3, 20) < 0.20
    r_bnd = math.sqrt(a0 * a0 + a1 * a1 + a2 * a2) * (1.85 if is_tw else 1.0) + h_diag
    dx_w, dy_w, dz_w = cx - xyz[0], cy - xyz[1], cz - xyz[2]
    if abs(dx_w) > r_bnd or abs(dy_w) > r_bnd or abs(dz_w) > r_bnd:
        return 0.0, 0.0
    h4 = _ov_hash(seed, ix, iy, iz, salt + 4)
    rot = _shoemake_rot(_ov_u20(h2, 20), _ov_u20(h2, 40), _ov_u20(h3, 0))
    occ = _eval_cuboid_twin_occ(
        dx_w, dy_w, dz_w, (a0, a1, a2), rot, is_tw, h4, h_xyz[0], h_xyz[1], h_xyz[2], h_eff
    )
    if occ <= 1.0e-9:
        return 0.0, 0.0
    mu_g = _species_mu_scalar(seed, ix, iy, iz, salt, _ov_u20(h3, 40), _ov_u20(h4, 0), sp)
    return occ, occ * mu_g


def _eval_grain_octave_pt(
    seed: int,
    oct_idx: int,
    sp: GrainHostSpec,
    xw: float,
    yw: float,
    zw: float,
    hx: float,
    hy: float,
    hz: float,
    h_eff: float,
    max_half_um: float,
) -> tuple[float, float]:
    c_o = _OCT_CELLS_UM[oct_idx]
    p_base = _OCT_PROBS[oct_idx] * sp.f_density
    if p_base <= 1.0e-12:
        return 0.0, 0.0
    if c_o < h_eff / 3.0:
        if max_half_um > 0.0 and 0.32 * c_o >= max_half_um:
            return 0.0, 0.0
        om = min(1.0, p_base * _MEAN_VOL_FRAC)
        return om, om * sp.mu_mean_species

    h_off = _ov_hash(seed, oct_idx, 0, 0, 7)
    off = (_ov_u20(h_off, 0) * c_o, _ov_u20(h_off, 20) * c_o, _ov_u20(h_off, 40) * c_o)
    ix0 = int(math.floor((xw + off[0]) / c_o))
    iy0 = int(math.floor((yw + off[1]) / c_o))
    iz0 = int(math.floor((zw + off[2]) / c_o))
    r_c = max(1, min(2, int(math.ceil(0.62 + 0.5 * max(hx, hy, hz) / c_o))))
    h_diag = 0.5 * math.sqrt(hx * hx + hy * hy + hz * hz)
    salt = 100 + oct_idx * 10
    p_hi = min(1.0, p_base * 1.75)
    p_lo = min(1.0, p_base * 0.25)
    occ_acc = 0.0
    mu_acc = 0.0
    for dx_i in range(-r_c, r_c + 1):
        for dy_i in range(-r_c, r_c + 1):
            for dz_i in range(-r_c, r_c + 1):
                oc, mo = _eval_grain_cell_pt(
                    seed, ix0 + dx_i, iy0 + dy_i, iz0 + dz_i, salt, c_o, off,
                    p_base, p_lo, p_hi, sp, (xw, yw, zw), (hx, hy, hz), h_eff, h_diag, max_half_um,
                )
                occ_acc += oc
                mu_acc += mo
    return occ_acc, mu_acc


def eval_v3_grain_host_pt(
    seed: int,
    host: GrainHostKind,
    xw: float,
    yw: float,
    zw: float,
    hx: float,
    hy: float,
    hz: float,
    max_half_um: float = 0.0,
) -> tuple[float, float, float]:
    """Coarse-to-fine 5-octave cuboid/twin host returning ``(mu_filled, occ_eff, mu_occ_eff)``."""
    sp = _HOST_SPECS[int(host)]
    h_eff = (hx * hy * hz) ** (1.0 / 3.0)
    occ_tot = 0.0
    mu_occ = 0.0
    for o in range(sp.oct_hi, sp.oct_lo - 1, -1):
        rem = 1.0 - occ_tot
        if rem <= 1.0e-9:
            break
        oc, mo = _eval_grain_octave_pt(seed, o, sp, xw, yw, zw, hx, hy, hz, h_eff, max_half_um)
        if oc <= 1.0e-9:
            continue
        if oc > rem:
            occ_tot = 1.0
            mu_occ += mo * (rem / oc)
            break
        occ_tot += oc
        mu_occ += mo
    mu_filled = mu_occ + (1.0 - occ_tot) * sp.mu_matrix
    return mu_filled, occ_tot, mu_occ


def eval_v3_grain_host_vec(
    seed: int,
    host: GrainHostKind,
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    max_half_um: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized 5-octave angular cuboid/twin host returning ``(mu_filled, occ, mu_occ)``."""
    n = xw.size
    mu_f = np.empty(n, dtype=np.float64)
    occ = np.empty(n, dtype=np.float64)
    mu_o = np.empty(n, dtype=np.float64)
    hx, hy, hz = edge_xyz_um
    for i in range(n):
        mf, oc, mo = eval_v3_grain_host_pt(
            seed, host, float(xw[i]), float(yw[i]), float(zw[i]), hx, hy, hz, max_half_um
        )
        mu_f[i], occ[i], mu_o[i] = mf, oc, mo
    return mu_f, occ, mu_o


def eval_breccia_grains_mu(
    seed: int,
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
    vox_eff: float,
    *,
    ash_boost: bool = False,
) -> NDArray[np.float64]:
    """Evaluate 5-octave angular cuboid/twin volcanic breccia / ledge-ash attenuation ``mu``.

    Examples:
        >>> pts = np.array([1000.0, 1200.0])
        >>> mu = eval_breccia_grains_mu(7, pts, pts, pts, 36.4)
        >>> bool(np.all((mu > 0.05) & (mu < 6.0)))
        True
    """
    host = GrainHostKind.LEDGE_ASH if ash_boost else GrainHostKind.CORE_BED
    mu_f, _, _ = eval_v3_grain_host_vec(
        seed, host, xw, yw, zw, (vox_eff, vox_eff, vox_eff), 0.0
    )
    return mu_f


# === Exterior rind ===


def eval_exterior_rind_occ(
    overlays: OverlayBlock,
    seed: int,
    phi_ref: NDArray[np.float64],
    z_ref: NDArray[np.float64],
    d_outside: NDArray[np.float64],
    d_removed: NDArray[np.float64],
    vox_eff: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Evaluate sparse partial bright exterior mineral rind inside the export collar."""
    n_pts = phi_ref.size
    if (not overlays.rind_enabled) or n_pts == 0:
        return np.zeros(n_pts, dtype=np.float64), np.zeros(n_pts, dtype=np.bool_)
    g_lo = overlays.rind_gap_um
    g_hi = g_lo + overlays.rind_thick_um
    near = (d_outside > g_lo - 1.5 * vox_eff) & (d_outside < g_hi + 1.5 * vox_eff) & (
        d_removed < -800.0
    )
    if not bool(np.any(near)):
        return np.zeros(n_pts, dtype=np.float64), np.zeros(n_pts, dtype=np.bool_)

    occ = np.zeros(n_pts, dtype=np.float64)
    is_r = np.zeros(n_pts, dtype=np.bool_)
    idx = np.nonzero(near)[0]
    xc = _RIND_COV_RADIUS_UM * np.cos(phi_ref[idx])
    yc = _RIND_COV_RADIUS_UM * np.sin(phi_ref[idx])
    cov = smooth_3d_field_f64(
        seed, FieldChannel.MINERAL_GRAINS, xc, yc, z_ref[idx],
        cell_xy_um=5500.0, cell_z_um=11_000.0, sub_salt=181,
    )
    w_cov = np.clip((cov - 0.52) / 0.22, 0.0, 1.0)
    w_aa = max(vox_eff, 12.0)
    f_lo = np.clip((d_outside[idx] - g_lo) / w_aa + 0.5, 0.0, 1.0)
    f_hi = np.clip((g_hi - d_outside[idx]) / w_aa + 0.5, 0.0, 1.0)
    f_shell = np.minimum(f_lo, f_hi) * w_cov
    occ[idx] = f_shell
    is_r[idx] = (d_outside[idx] >= g_lo) & (d_outside[idx] <= g_hi) & (cov > 0.58)
    return occ, is_r


# === Cavern overlays (tongues, webs, tumbled SO(3) flakes) ===


def _eval_tongues_subset(
    ov: OverlayBlock,
    s_cav: NDArray[np.int32],
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
    vox_eff: float,
    hit: OverlayHit,
) -> None:
    """Populate curled tongue and roof-to-floor bridging web hits inside host caverns."""
    n_t = ov.tongue_cav_id.size
    if n_t == 0:
        return
    w_aa = max(vox_eff, 10.0)
    for g in range(n_t):
        cid = int(ov.tongue_cav_id[g])
        zlo = float(ov.tongue_z_lo[g])
        zhi = float(ov.tongue_z_hi[g])
        cand = (s_cav == cid) & (zw >= zlo - w_aa) & (zw <= zhi + w_aa)
        if not bool(np.any(cand)):
            continue
        idx = np.nonzero(cand)[0]
        n_arcs = int(ov.tongue_n_arcs[g])
        half_t = 0.5 * float(ov.tongue_thick_um[g])
        best_abs = np.full(idx.size, 1.0e9, dtype=np.float64)
        best_n = np.zeros(idx.size, dtype=np.float64)
        best_u = np.zeros(idx.size, dtype=np.float64)
        best_nx = np.ones(idx.size, dtype=np.float64)
        best_ny = np.zeros(idx.size, dtype=np.float64)
        for a in range(n_arcs):
            cx = float(ov.arc_cx[g, a])
            cy = float(ov.arc_cy[g, a])
            rad = max(float(ov.arc_r[g, a]), 20.0)
            th0 = float(ov.arc_th0[g, a])
            dth = float(ov.arc_dth[g, a])
            s0 = float(ov.arc_s0[g, a])
            dx = xw[idx] - cx
            dy = yw[idx] - cy
            th = np.arctan2(dy, dx)
            # Signed angular offset from th0 wrapped near dth / 2
            d_ang = np.arctan2(np.sin(th - (th0 + 0.5 * dth)), np.cos(th - (th0 + 0.5 * dth)))
            t_arc = d_ang + 0.5 * dth
            t_cl = np.clip(t_arc, min(0.0, dth), max(0.0, dth))
            th_c = th0 + t_cl
            px = cx + rad * np.cos(th_c)
            py = cy + rad * np.sin(th_c)
            ex = xw[idx] - px
            ey = yw[idx] - py
            dist = np.hypot(ex, ey)
            nx_a = np.cos(th_c)
            ny_a = np.sin(th_c)
            sgn_n = np.where(ex * nx_a + ey * ny_a >= 0.0, 1.0, -1.0)
            better = dist < best_abs
            if bool(np.any(better)):
                best_abs = np.where(better, dist, best_abs)
                best_n = np.where(better, sgn_n * dist, best_n)
                best_u = np.where(
                    better, float(ov.tongue_u_root[g]) + s0 + rad * np.abs(t_cl), best_u
                )
                best_nx = np.where(better, nx_a, best_nx)
                best_ny = np.where(better, ny_a, best_ny)
        fz = np.minimum(
            np.clip((zw[idx] - zlo) / w_aa + 0.5, 0.0, 1.0),
            np.clip((zhi - zw[idx]) / w_aa + 0.5, 0.0, 1.0),
        )
        occ_g = np.clip((half_t - best_abs) / w_aa + 0.5, 0.0, 1.0) * fz
        upd = occ_g > hit.occ[idx]
        if bool(np.any(upd)):
            u_idx = idx[upd]
            ok_kind = (
                int(OverlayKind.WEB) if int(ov.tongue_is_web[g]) != 0 else int(OverlayKind.TONGUE)
            )
            hit.occ[u_idx] = occ_g[upd]
            solid = (best_abs[upd] <= half_t) & (zw[u_idx] >= zlo) & (zw[u_idx] <= zhi)
            s_idx = u_idx[solid]
            if s_idx.size > 0:
                w_id = np.int16(int(ov.tongue_wrap_id[g]))
                hit.hit_kind[s_idx] = np.int8(ok_kind)
                hit.hit_id[s_idx] = np.int16(g)
                hit.wrap_id[s_idx] = w_id
                hit.source_wrap_id[s_idx] = w_id
                hit.u_um[s_idx] = best_u[upd][solid]
                hit.v_um[s_idx] = zw[s_idx]
                hit.n_um[s_idx] = best_n[upd][solid]
                hit.normal_xyz[s_idx, 0] = best_nx[upd][solid]
                hit.normal_xyz[s_idx, 1] = best_ny[upd][solid]
                hit.normal_xyz[s_idx, 2] = 0.0


def _eval_flakes_subset(
    ov: OverlayBlock,
    s_cav: NDArray[np.int32],
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
    vox_eff: float,
    hit: OverlayHit,
) -> None:
    """Populate detached tumbled ``SO(3)`` curved flake hits inside host caverns."""
    n_f = ov.flake_cav_id.size
    if n_f == 0:
        return
    w_aa = max(vox_eff, 10.0)
    for d in range(n_f):
        cid = int(ov.flake_cav_id[d])
        cand = s_cav == cid
        if not bool(np.any(cand)):
            continue
        idx = np.nonzero(cand)[0]
        dx = xw[idx] - float(ov.flake_center_xyz[d, 0])
        dy = yw[idx] - float(ov.flake_center_xyz[d, 1])
        dz = zw[idx] - float(ov.flake_center_xyz[d, 2])
        rt = ov.flake_rot_t[d]  # (3, 3) R_f^T
        a = float(rt[0, 0]) * dx + float(rt[0, 1]) * dy + float(rt[0, 2]) * dz
        b = float(rt[1, 0]) * dx + float(rt[1, 1]) * dy + float(rt[1, 2]) * dz
        c = float(rt[2, 0]) * dx + float(rt[2, 1]) * dy + float(rt[2, 2]) * dz
        ha = max(float(ov.flake_half_ab_um[d, 0]), 50.0)
        hb = max(float(ov.flake_half_ab_um[d, 1]), 50.0)
        ang = np.arctan2(b, a)
        r_jag = (
            1.0
            + 0.16 * np.sin(3.0 * ang + float(d))
            + 0.11 * np.cos(5.0 * ang - 1.3 * float(d))
            + 0.06 * np.sin(7.0 * ang + 2.1 * float(d))
        )
        r_el = np.hypot(a / ha, b / hb)
        d_edge = (r_jag - r_el) * min(ha, hb)
        ka = float(ov.flake_curv_ab[d, 0])
        kb = float(ov.flake_curv_ab[d, 1])
        nd = c - 0.5 * (ka * a * a + kb * b * b)
        edge_taper = np.clip((r_jag - r_el) / 0.35, 0.0, 1.0)
        half_t = 0.5 * float(ov.flake_thick_um[d]) * (0.42 + 0.58 * edge_taper)
        f_lat = np.clip(d_edge / w_aa + 0.5, 0.0, 1.0)
        f_thk = np.clip((half_t - np.abs(nd)) / w_aa + 0.5, 0.0, 1.0)
        occ_d = f_lat * f_thk
        upd = occ_d > hit.occ[idx]
        if bool(np.any(upd)):
            u_idx = idx[upd]
            hit.occ[u_idx] = occ_d[upd]
            solid = (np.abs(nd[upd]) <= half_t[upd]) & (r_el[upd] <= r_jag[upd])
            s_idx = u_idx[solid]
            if s_idx.size > 0:
                aa = a[upd][solid]
                bb = b[upd][solid]
                nlx = -ka * aa
                nly = -kb * bb
                nlz = np.ones_like(aa)
                nn = np.maximum(np.sqrt(nlx * nlx + nly * nly + 1.0), _EPS)
                nlx /= nn
                nly /= nn
                nlz /= nn
                # R_f @ n_local (columns of R_f^T are rows of R_f)
                hit.hit_kind[s_idx] = np.int8(int(OverlayKind.FLAKE))
                hit.hit_id[s_idx] = np.int16(d)
                hit.wrap_id[s_idx] = np.int16(-1)
                hit.source_wrap_id[s_idx] = np.int16(int(ov.flake_src_wrap[d]))
                hit.u_um[s_idx] = float(ov.flake_u0_v0[d, 0]) + aa
                hit.v_um[s_idx] = float(ov.flake_u0_v0[d, 1]) + bb
                hit.n_um[s_idx] = nd[upd][solid]
                hit.normal_xyz[s_idx, 0] = (
                    float(rt[0, 0]) * nlx + float(rt[1, 0]) * nly + float(rt[2, 0]) * nlz
                )
                hit.normal_xyz[s_idx, 1] = (
                    float(rt[0, 1]) * nlx + float(rt[1, 1]) * nly + float(rt[2, 1]) * nlz
                )
                hit.normal_xyz[s_idx, 2] = (
                    float(rt[0, 2]) * nlx + float(rt[1, 2]) * nly + float(rt[2, 2]) * nlz
                )


def eval_cavern_overlays_vec(
    overlays: OverlayBlock,
    s_cavern_id: NDArray[np.int32],
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
    vox_eff: float,
) -> OverlayHit:
    """Evaluate all cavern-certified tongues, bridging webs, and detached ``SO(3)`` flakes.

    Examples:
        >>> from vesuvius_ct_synth.scroll.destruction import empty_overlays
        >>> h = eval_cavern_overlays_vec(
        ...     empty_overlays(), np.array([-1], dtype=np.int32),
        ...     np.array([0.0]), np.array([0.0]), np.array([0.0]), 36.4,
        ... )
        >>> int(h.hit_kind[0]) == 0 and float(h.occ[0]) == 0.0
        True
    """
    n_pts = xw.size
    hit = OverlayHit(
        hit_kind=np.zeros(n_pts, dtype=np.int8),
        hit_id=np.full(n_pts, -1, dtype=np.int16),
        wrap_id=np.full(n_pts, -1, dtype=np.int16),
        source_wrap_id=np.full(n_pts, -1, dtype=np.int16),
        u_um=np.zeros(n_pts, dtype=np.float64),
        v_um=np.zeros(n_pts, dtype=np.float64),
        n_um=np.zeros(n_pts, dtype=np.float64),
        normal_xyz=np.zeros((n_pts, 3), dtype=np.float64),
        occ=np.zeros(n_pts, dtype=np.float64),
    )
    if n_pts == 0 or not bool(np.any(s_cavern_id >= 0)):
        return hit
    _eval_tongues_subset(overlays, s_cavern_id, xw, yw, zw, vox_eff, hit)
    _eval_flakes_subset(overlays, s_cavern_id, xw, yw, zw, vox_eff, hit)
    return hit
