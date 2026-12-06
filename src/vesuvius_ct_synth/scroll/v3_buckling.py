"""V3 multi-scale aperiodic buckling (K -> S -> B), hinge shattering, and natural fractures.

Implements Upgrade B of the V3 whole-scroll simulator in strictly monotone 1D wrap maps with
closed-form ``O(1)`` piecewise-linear inverses and exact ``Dual3`` gradients:
- ``B1``: Aperiodic C1 quadratic-filleted hinge profile ``Z(tau)`` with exact ``(Z, Z', Z'')``.
- ``B2/B4``: Disjoint multi-scale fold systems ``B_macro`` (10-40 wraps, thickness-scaled
  wavelength) and crossing internal packets ``B_pkt`` (4-12 wraps) with tapering non-negative
  jump-voids anchored on exact post-``S_cav`` shared slot boundaries.
- ``B3``: Global 2-4 wrap aperiodic crumple ``K`` in continuous spiral coordinate
  ``q = lam + phi/(2*pi)`` (zero ``phi=0/2*pi`` seam) modulated by calm/crumpled domains.
- ``B5``: Weibull bending-strain hinge shattering with stub cracks, comb fray, bridging bundles,
  deterministic ``int32`` ``piece_id`` encoding, and exact ``fracture_mate`` bank pairing.
- ``B6``: 6-octave C1 fBm roughness (Hurst 0.75) for macro faults and no-slip en-echelon crack
  zones, plus per-wrap fiber-aligned staircase cracks.

Mirrors ``src/vesuvius_synth/native/scroll_v3_buckling.h`` bit-for-bit.

File map:
- Hash & profile primitives: B1 aperiodic C1 hinge profile Z(tau) and 6-octave 2D fBm.
- Global crumple K (B3): continuous q-space packet map forward/inverse + calm modulation.
- Fold systems B (B2/B4): B_pkt crossing packets/wedges and B_macro fold systems.
- Hinge shattering & fractures (B5/B6): Weibull hinge cracks, staircase cracks, crack zones.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import (
    CRUMPLE_CALM_MODES,
    S_BUCKET_NPHI,
    S_BUCKET_NZ,
    BBlockOp,
    CrackZoneOp,
    CrumpleOp,
    Dual3,
    SBlockOp,
    V2DestructionStack,
)
from vesuvius_ct_synth.scroll.stack_ops import (
    bump_c2 as _bump_c2,
)
from vesuvius_ct_synth.scroll.stack_ops import (
    counter_hash_scalar as _counter_hash_scalar,
)
from vesuvius_ct_synth.scroll.stack_ops import (
    eval_s_block_forward_scalar_grad,
    eval_shared_beta_scalar_grad,
)
from vesuvius_ct_synth.scroll.stack_ops import (
    pl_trap as _pl_trap,
)
from vesuvius_ct_synth.scroll.stack_ops import (
    pl_trap_inv as _pl_trap_inv,
)
from vesuvius_ct_synth.scroll.stack_ops import (
    wrap_angle_diff as _wrap_angle_diff,
)
from vesuvius_ct_synth.stateless_fields import FieldChannel

# === Constants & result records ===

_TWO_PI: Final[float] = 2.0 * math.pi
_INV_TWO_PI: Final[float] = 1.0 / _TWO_PI
_EPS: Final[float] = 1.0e-12
_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_CALM_RING_R_UM: Final[float] = 12_000.0
_CRUMPLE_JITTER: Final[float] = 0.22
_T_SHEET_NOM_UM: Final[float] = 112.0
_FBM_OCTAVES: Final[int] = 6
_FBM_CELL0_UM: Final[float] = 6000.0
# Hurst 0.75 weights: 2^(-0.75 * o) for o = 0..5, normalized so max RMS ~= 1.0
_FBM_W: Final[tuple[float, ...]] = (
    0.7200000000000000,
    0.4281148421006640,
    0.2545584412271571,
    0.1513614536851486,
    0.0900000000000000,
    0.0535143552625830,
)
_STAIR_CELL_UM: Final[float] = 3000.0
_STAIR_PROB_0814: Final[float] = 0.25
_STAIR_PROB_0009B: Final[float] = 0.16


@dataclass(frozen=True, slots=True)
class HingeState:
    """Strongest analytical hinge state carried per voxel for B5 Weibull shattering."""

    strain: NDArray[np.float64]  # bending strain eps = kappa * t_sheet / 2
    s_tau_um: NDArray[np.float64]  # signed distance along fold wave from nearest hinge (um)
    grad_s_xyz: NDArray[np.float64]  # (N, 3) world gradient of s_tau_um
    hinge_key: NDArray[np.int64]  # deterministic integer ID of nearest hinge (-1 = none)


@dataclass(frozen=True, slots=True)
class CrumpleInverseResult:
    """Exact inverted wrap coordinate and crumple hinge metadata from global K."""

    lam_out: Dual3
    hinge: HingeState


@dataclass(frozen=True, slots=True)
class BMacroInverseResult:
    """Exact inverted wrap coordinate, active-fold mask, and macro hinge state from B_macro."""

    lam_out: Dual3
    in_b_fold: NDArray[np.bool_]
    hinge: HingeState


@dataclass(frozen=True, slots=True)
class BPktInverseResult:
    """Exact inverted wrap coordinate, wedge-void metadata, and packet hinge state from B_pkt."""

    lam_out: Dual3
    b_void_id: NDArray[np.int32]  # -1 if intact, else global interface index >= 0
    void_floor_wrap: NDArray[np.int32]
    void_roof_wrap: NDArray[np.int32]
    void_xi: NDArray[np.float64]
    void_conn: NDArray[np.int32]  # 1 if connected for mineral jamming, 0 if air
    void_width_lam: NDArray[np.float64]
    hinge: HingeState


def _h_u01(seed: int, ch: FieldChannel, c0: int, c1: int, c2: int, c3: int) -> float:
    return float(_counter_hash_scalar(seed, int(ch), c0, c1, c2, c3) >> 11) * _INV_2P53


def _cdf_2d_v3(u: float, a: float, b: float) -> float:
    if u <= 0.0:
        return 0.0
    if u >= a + b:
        return 1.0
    if b > 1.0e-3 * a:
        pa = (u - a) if u > a else 0.0
        pb = (u - b) if u > b else 0.0
        pab = (u - a - b) if u > a + b else 0.0
        r = (u * u - pa * pa - pb * pb + pab * pab) / (2.0 * a * b)
        return 0.0 if r < 0.0 else (1.0 if r > 1.0 else r)
    g = 0.5 / math.sqrt(3.0)
    s1 = min(1.0, max(0.0, (u - b * (0.5 - g)) / a))
    s2 = min(1.0, max(0.0, (u - b * (0.5 + g)) / a))
    return 0.5 * (s1 + s2)


def _plane_box_cdf_v3(t: float, pc: float, a: float, b: float, c: float) -> float:
    tot = a + b + c
    u = t - (pc - 0.5 * tot)
    if a <= 1.0e-12:
        return 1.0 if t >= pc else 0.0
    if u <= 0.0:
        return 0.0
    if u >= tot:
        return 1.0
    if c > 1.0e-3 * a:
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
        r = p / (6.0 * a * b * c)
        return 0.0 if r < 0.0 else (1.0 if r > 1.0 else r)
    g = 0.5 / math.sqrt(3.0)
    return 0.5 * (
        _cdf_2d_v3(u - c * (0.5 - g), a, b) + _cdf_2d_v3(u - c * (0.5 + g), a, b)
    )


def _slab_occ_3d_sorted(
    center_val: float, a: float, b: float, ws_desc: tuple[float, float, float]
) -> float:
    if b <= a:
        return 0.0
    wa, wb, wc = ws_desc
    v = _plane_box_cdf_v3(b, center_val, wa, wb, wc) - _plane_box_cdf_v3(a, center_val, wa, wb, wc)
    return v if v > 0.0 else 0.0


def _slab_cdf_1d(delta: float, half_w: float) -> float:
    """Fast exact 1D box-interval CDF ``Phi(0; delta, half_w)`` (exact linear anti-aliasing)."""
    if half_w <= 1.0e-9:
        return 1.0 if delta <= 0.0 else 0.0
    t = 0.5 - delta / (2.0 * half_w)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t


def _slab_occ_1d(center_val: float, a: float, b: float, half_w: float) -> float:
    """Exact 1D box overlap fraction of ``[a, b]`` with ``[center_val - half_w, +half_w]``."""
    return max(0.0, _slab_cdf_1d(center_val - b, half_w) - _slab_cdf_1d(center_val - a, half_w))


# === Hash & profile primitives (B1 + 6-octave fBm) ===


def _z_knot(seed: int, salt_id: int, idx: int, b_ref: float) -> tuple[float, float, float]:
    """Return hashed knot ``(tau_i, y_i, b_raw_i)`` for B1 aperiodic profile."""
    h1 = _h_u01(seed, FieldChannel.V3_FOLD_B, salt_id, idx, 1, 0)
    h2 = _h_u01(seed, FieldChannel.V3_FOLD_B, salt_id, idx, 2, 0)
    h3 = _h_u01(seed, FieldChannel.V3_FOLD_B, salt_id, idx, 3, 0)
    tau_i = float(idx) + 0.30 * (2.0 * h1 - 1.0)
    sgn = 1.0 if (idx & 1) == 0 else -1.0
    y_i = sgn * (0.45 + 0.55 * h2)
    b_raw = b_ref * (0.5 + h3)
    return tau_i, y_i, b_raw


def eval_z_hinge_profile(
    seed: int,
    salt_id: int,
    tau: float,
    b_ref: float,
) -> tuple[float, float, float, int, float, float]:
    """Evaluate B1 aperiodic C1 quadratic-filleted profile ``Z(tau)``.

    Returns ``(Z, Z', nearest_Z'', nearest_hinge_i, dtau_nearest, nearest_m_bar)`` where
    ``dtau_nearest = tau - tau_nearest`` and ``nearest_Z'' = (S_i - S_{i-1}) / (2 b_i)``
    gives the exact analytical hinge curvature even outside the narrow fillet core.

    Examples:
        >>> z1, dz1, zpp, hi, dt, mb = eval_z_hinge_profile(42, 7, 1.25, 0.10)
        >>> -1.01 <= z1 <= 1.01 and abs(zpp) > 0.0
        True
    """
    i0 = int(math.floor(tau))
    t0, _, _ = _z_knot(seed, salt_id, i0, b_ref)
    if tau < t0:
        i = i0 - 1
    else:
        t1_chk, _, _ = _z_knot(seed, salt_id, i0 + 1, b_ref)
        i = i0 + 1 if tau >= t1_chk else i0

    tm1, ym1, _ = _z_knot(seed, salt_id, i - 1, b_ref)
    ti, yi, bi_raw = _z_knot(seed, salt_id, i, b_ref)
    tp1, yp1, bp1_raw = _z_knot(seed, salt_id, i + 1, b_ref)
    tp2, yp2, _ = _z_knot(seed, salt_id, i + 2, b_ref)

    d_prev = ti - tm1
    d_cur = tp1 - ti
    d_next = tp2 - tp1
    s_prev = (yi - ym1) / d_prev
    s_cur = (yp1 - yi) / d_cur
    s_next = (yp2 - yp1) / d_next

    bi = min(bi_raw, 0.42 * min(d_prev, d_cur))
    bp1 = min(bp1_raw, 0.42 * min(d_cur, d_next))

    d_lo = tau - ti
    d_hi = tp1 - tau
    if d_lo <= d_hi:
        near_i = i
        near_dt = d_lo
        near_zpp = (s_cur - s_prev) / (2.0 * max(bi, 1.0e-6))
        near_m = 0.5 * (s_cur + s_prev)
    else:
        near_i = i + 1
        near_dt = -d_hi
        near_zpp = (s_next - s_cur) / (2.0 * max(bp1, 1.0e-6))
        near_m = 0.5 * (s_next + s_cur)

    if d_lo < bi:
        u = d_lo + bi
        coef = (s_cur - s_prev) / (4.0 * bi)
        zv = yi + s_prev * d_lo + coef * u * u
        dz = s_prev + 2.0 * coef * u
        return zv, dz, near_zpp, near_i, near_dt, near_m
    if d_hi < bp1:
        d = tau - tp1
        u = d + bp1
        coef = (s_next - s_cur) / (4.0 * bp1)
        zv = yp1 + s_cur * d + coef * u * u
        dz = s_cur + 2.0 * coef * u
        return zv, dz, near_zpp, near_i, near_dt, near_m
    return yi + s_cur * d_lo, s_cur, near_zpp, near_i, near_dt, near_m


def _value_noise_2d_c1(
    seed: int,
    ch: FieldChannel,
    salt: int,
    x: float,
    y: float,
) -> tuple[float, float, float]:
    """C1 Hermite value noise on 2D unit grid returning ``(val, d/dx, d/dy)`` in ``[-1, 1]``."""
    ix = int(math.floor(x))
    iy = int(math.floor(y))
    fx = x - float(ix)
    fy = y - float(iy)
    wx = fx * fx * (3.0 - 2.0 * fx)
    dwx = 6.0 * fx * (1.0 - fx)
    wy = fy * fy * (3.0 - 2.0 * fy)
    dwy = 6.0 * fy * (1.0 - fy)
    v00 = 2.0 * _h_u01(seed, ch, salt, ix, iy, 0) - 1.0
    v10 = 2.0 * _h_u01(seed, ch, salt, ix + 1, iy, 0) - 1.0
    v01 = 2.0 * _h_u01(seed, ch, salt, ix, iy + 1, 0) - 1.0
    v11 = 2.0 * _h_u01(seed, ch, salt, ix + 1, iy + 1, 0) - 1.0
    a = v00 + wx * (v10 - v00)
    b = v01 + wx * (v11 - v01)
    val = a + wy * (b - a)
    dx = ((v10 - v00) + wy * ((v11 - v01) - (v10 - v00))) * dwx
    dy = (b - a) * dwy
    return val, dx, dy


def eval_fbm_2d_6oct_scalar(
    seed: int,
    ch: FieldChannel,
    salt: int,
    xi_s: float,
    xi_e: float,
    a1_um: float,
) -> tuple[float, float, float]:
    """Evaluate 6-octave C1 fBm (6.0 mm to 0.1875 mm, Hurst 0.75) and exact ``(d/ds, d/de)``.

    Examples:
        >>> v, ds, de = eval_fbm_2d_6oct_scalar(
        ...     11, FieldChannel.V3_FAULT_FBM, 1, 400.0, -250.0, 250.0
        ... )
        >>> abs(v) < 600.0 and math.isfinite(ds) and math.isfinite(de)
        True
    """
    val = 0.0
    d_s = 0.0
    d_e = 0.0
    cell = _FBM_CELL0_UM
    for oct_i in range(_FBM_OCTAVES):
        inv_c = 1.0 / cell
        nv, ns, ne = _value_noise_2d_c1(seed, ch, salt * 17 + oct_i, xi_s * inv_c, xi_e * inv_c)
        w = a1_um * _FBM_W[oct_i]
        val += w * nv
        d_s += w * ns * inv_c
        d_e += w * ne * inv_c
        cell *= 0.5
    return val, d_s, d_e


# === Global crumple K (B3) ===


def _eval_calm_ic(op: CrumpleOp, phi_rad: float, z_um: float) -> tuple[float, float, float]:
    """C-infinity 2pi-periodic calm/crumpled envelope ``I_c(phi, z)`` in ``(0, 1)`` + partials."""
    cp = math.cos(phi_rad)
    sp = math.sin(phi_rad)
    xc = _CALM_RING_R_UM * cp
    yc = _CALM_RING_R_UM * sp
    dxc_dp = -_CALM_RING_R_UM * sp
    dyc_dp = _CALM_RING_R_UM * cp
    f_val = 0.0
    df_dp = 0.0
    df_dz = 0.0
    for m in range(CRUMPLE_CALM_MODES):
        amp = float(op.calm_modes[m, 0])
        if amp == 0.0:
            continue
        kx = float(op.calm_modes[m, 1])
        ky = float(op.calm_modes[m, 2])
        kz = float(op.calm_modes[m, 3])
        ph = float(op.calm_modes[m, 4])
        arg = kx * xc + ky * yc + kz * z_um + ph
        sa = math.sin(arg)
        f_val += amp * math.cos(arg)
        df_dp += -amp * sa * (kx * dxc_dp + ky * dyc_dp)
        df_dz += -amp * sa * kz
    u = (f_val - op.calm_theta) / 0.35
    u_c = max(-24.0, min(24.0, u))
    ic = 1.0 / (1.0 + math.exp(-u_c))
    dic = ic * (1.0 - ic) / 0.35
    return ic, dic * df_dp, dic * df_dz


def _crumple_q_knot(seed: int, h_bar: float, j: int, salt_off: int) -> float:
    hj = _h_u01(seed, FieldChannel.V3_CRUMPLE, 1 + salt_off, j, 0, 0)
    return (float(j) + 0.5 + _CRUMPLE_JITTER * (2.0 * hj - 1.0)) * h_bar


def _crumple_mid_q(seed: int, h_bar: float, j: int, salt_off: int) -> float:
    return 0.5 * (
        _crumple_q_knot(seed, h_bar, j, salt_off)
        + _crumple_q_knot(seed, h_bar, j + 1, salt_off)
    )


def _crumple_pkt_disp(
    op: CrumpleOp,
    seed: int,
    j: int,
    phi_rad: float,
    z_um: float,
    ic: float,
    dic_dp: float,
    dic_dz: float,
    *,
    is_coarse: bool,
) -> tuple[float, float, float, float, float, float, float, int]:
    """Evaluate crumple packet ``j`` displacement, partials, and strongest hinge metadata."""
    h_bar = op.h_bar_c if is_coarse else op.h_bar
    amp_b = op.amp_b_c if is_coarse else op.amp_b
    lam_lo = op.lam_lo_c_um if is_coarse else op.lam_lo_um
    lam_hi = op.lam_hi_c_um if is_coarse else op.lam_hi_um
    salt_off = 100 if is_coarse else 0
    z_salt = 120_000 if is_coarse else 20_000
    hk_base = 3_000_000 if is_coarse else 1_000_000

    mj = _crumple_mid_q(seed, h_bar, j, salt_off)
    rj = op.p_nom_um * max(abs(mj), 2.5)
    lam1 = lam_lo + (lam_hi - lam_lo) * _h_u01(
        seed, FieldChannel.V3_CRUMPLE, 2 + salt_off, j, 0, 0
    )
    lam2 = lam_lo + (lam_hi - lam_lo) * _h_u01(
        seed, FieldChannel.V3_CRUMPLE, 3 + salt_off, j, 0, 0
    )
    psi = math.pi * _h_u01(seed, FieldChannel.V3_CRUMPLE, 4 + salt_off, j, 0, 0)
    alpha = _TWO_PI * _h_u01(seed, FieldChannel.V3_CRUMPLE, 5 + salt_off, j, 0, 0)
    tau0_1 = 8.0 * _h_u01(seed, FieldChannel.V3_CRUMPLE, 6 + salt_off, j, 0, 0)
    tau0_2 = 8.0 * _h_u01(seed, FieldChannel.V3_CRUMPLE, 7 + salt_off, j, 0, 0)

    cpsi, spsi = math.cos(psi), math.sin(psi)
    ca, sa = math.cos(alpha), math.sin(alpha)
    ux, uy, uz = cpsi * ca, cpsi * sa, spsi
    vx, vy, vz = -sa, ca, 0.0
    cp, sp = math.cos(phi_rad), math.sin(phi_rad)
    inv_l1 = 1.0 / max(lam1, 1.0)
    inv_l2 = 1.0 / max(lam2, 1.0)

    t1 = (rj * (cp * ux + sp * uy) + z_um * uz) * inv_l1 + tau0_1
    dt1_dp = rj * (-sp * ux + cp * uy) * inv_l1
    dt1_dz = uz * inv_l1
    t2 = (rj * (cp * vx + sp * vy) + z_um * vz) * inv_l2 + tau0_2
    dt2_dp = rj * (-sp * vx + cp * vy) * inv_l2
    dt2_dz = 0.0

    z1, dz1, zpp1, hi1, dth1, mb1 = eval_z_hinge_profile(seed, z_salt + j * 2, t1, op.b_ref)
    z2, dz2, zpp2, hi2, dth2, mb2 = eval_z_hinge_profile(seed, z_salt + 1 + j * 2, t2, op.b_ref)

    norm = 1.0 / 1.65
    wave = (z1 + 0.65 * z2) * norm
    dw_dp = (dz1 * dt1_dp + 0.65 * dz2 * dt2_dp) * norm
    dw_dz = (dz1 * dt1_dz + 0.65 * dz2 * dt2_dz) * norm
    p_val = amp_b * ic * wave
    dp_dp = amp_b * (dic_dp * wave + ic * dw_dp)
    dp_dz = amp_b * (dic_dz * wave + ic * dw_dz)

    # Analytical hinge bending strain eps = kappa * t_sheet / 2
    a1 = op.p_nom_um * amp_b * ic * norm
    m1 = a1 * mb1 * inv_l1
    kap1 = a1 * abs(zpp1) * inv_l1 * inv_l1 / ((1.0 + m1 * m1) ** 1.5)
    a2 = a1 * 0.65
    m2 = a2 * mb2 * inv_l2
    kap2 = a2 * abs(zpp2) * inv_l2 * inv_l2 / ((1.0 + m2 * m2) ** 1.5)
    e1 = 0.5 * _T_SHEET_NOM_UM * kap1
    e2 = 0.5 * _T_SHEET_NOM_UM * kap2
    if e1 >= e2:
        return p_val, dp_dp, dp_dz, e1, dth1 * lam1, dt1_dp * lam1, dt1_dz * lam1, (
            hk_base + (j & 1023) * 1024 + (hi1 & 1023)
        )
    return p_val, dp_dp, dp_dz, e2, dth2 * lam2, dt2_dp * lam2, dt2_dz * lam2, (
        hk_base + 1_000_000 + (j & 1023) * 1024 + (hi2 & 1023)
    )


def _crumple_forward_one_scale(
    op: CrumpleOp,
    seed: int,
    q_in: float,
    dq_dp: float,
    dq_dz: float,
    phi_rad: float,
    z_um: float,
    ic: float,
    dic_dp: float,
    dic_dz: float,
    *,
    is_coarse: bool,
) -> tuple[float, float, float]:
    h_bar = op.h_bar_c if is_coarse else op.h_bar
    salt_off = 100 if is_coarse else 0
    j0 = int(math.floor(q_in / h_bar))
    j_br = j0
    for j in range(j0 - 2, j0 + 2):
        ma = _crumple_mid_q(seed, h_bar, j, salt_off)
        mb = _crumple_mid_q(seed, h_bar, j + 1, salt_off)
        if ma <= q_in <= mb:
            j_br = j
            break
    ma = _crumple_mid_q(seed, h_bar, j_br, salt_off)
    mb = _crumple_mid_q(seed, h_bar, j_br + 1, salt_off)
    pa, dpa_dp, dpa_dz, _, _, _, _, _ = _crumple_pkt_disp(
        op, seed, j_br, phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse=is_coarse
    )
    pb, dpb_dp, dpb_dz, _, _, _, _, _ = _crumple_pkt_disp(
        op, seed, j_br + 1, phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse=is_coarse
    )
    dx = max(mb - ma, _EPS)
    t = (q_in - ma) / dx
    slope = 1.0 + (pb - pa) / dx
    q_out = q_in + (1.0 - t) * pa + t * pb
    dq_out_dp = (1.0 - t) * dpa_dp + t * dpb_dp + slope * dq_dp
    dq_out_dz = (1.0 - t) * dpa_dz + t * dpb_dz + slope * dq_dz
    return q_out, dq_out_dp, dq_out_dz


def eval_crumple_forward_scalar_grad(
    op: CrumpleOp,
    seed: int,
    lam_in: float,
    dlam_dp: float,
    dlam_dz: float,
    phi_rad: float,
    z_um: float,
) -> tuple[float, float, float]:
    """Forward-map ``(lam, dlam/dphi, dlam/dz)`` through 2-scale global crumple ``K`` in ``q``."""
    if (not op.enabled) or (op.amp_b <= 0.0 and op.amp_b_c <= 0.0):
        return lam_in, dlam_dp, dlam_dz
    ic, dic_dp, dic_dz = _eval_calm_ic(op, phi_rad, z_um)
    q_v = lam_in + phi_rad * _INV_TWO_PI
    dq_dp = dlam_dp + _INV_TWO_PI
    dq_dz = dlam_dz
    if op.amp_b > 0.0:
        q_v, dq_dp, dq_dz = _crumple_forward_one_scale(
            op, seed, q_v, dq_dp, dq_dz, phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse=False
        )
    if op.amp_b_c > 0.0:
        q_v, dq_dp, dq_dz = _crumple_forward_one_scale(
            op, seed, q_v, dq_dp, dq_dz, phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse=True
        )
    return q_v - phi_rad * _INV_TWO_PI, dq_dp - _INV_TWO_PI, dq_dz


def eval_crumple_forward_val(
    op: CrumpleOp,
    seed: int,
    lam_in: NDArray[np.float64],
    phi_rad: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized forward global crumple ``K(lam_in; phi, z)``."""
    if (not op.enabled) or (op.amp_b <= 0.0 and op.amp_b_c <= 0.0) or lam_in.size == 0:
        return lam_in.copy()
    out = np.empty_like(lam_in)
    for i in range(lam_in.size):
        out[i], _, _ = eval_crumple_forward_scalar_grad(
            op, seed, float(lam_in[i]), 0.0, 0.0, float(phi_rad[i]), float(z_um[i])
        )
    return out


def _crumple_eval_knot_y(
    op: CrumpleOp,
    seed: int,
    j: int,
    pv: float,
    zv: float,
    ic: float,
    dic_dp: float,
    dic_dz: float,
    *,
    is_coarse: bool,
) -> tuple[float, float, float, float, float, float, float, float, float, int]:
    h_bar = op.h_bar_c if is_coarse else op.h_bar
    salt_off = 100 if is_coarse else 0
    mj = _crumple_mid_q(seed, h_bar, j, salt_off)
    pj, dp_dp, dp_dz, ej, sj, ds_dp, ds_dz, kj = _crumple_pkt_disp(
        op, seed, j, pv, zv, ic, dic_dp, dic_dz, is_coarse=is_coarse
    )
    return mj, mj + pj, dp_dp, dp_dz, ej, sj, ds_dp, ds_dz, pj, kj


def _crumple_invert_one_scale(
    op: CrumpleOp,
    seed: int,
    qy: float,
    g_qy: NDArray[np.float64],
    pv: float,
    pg: NDArray[np.float64],
    zv: float,
    zg: NDArray[np.float64],
    ic: float,
    dic_dp: float,
    dic_dz: float,
    *,
    is_coarse: bool,
) -> tuple[float, NDArray[np.float64], float, float, NDArray[np.float64], int]:
    h_bar = op.h_bar_c if is_coarse else op.h_bar
    j0 = int(math.floor(qy / h_bar))
    ka = _crumple_eval_knot_y(
        op, seed, j0 - 1, pv, zv, ic, dic_dp, dic_dz, is_coarse=is_coarse
    )
    kb = _crumple_eval_knot_y(
        op, seed, j0, pv, zv, ic, dic_dp, dic_dz, is_coarse=is_coarse
    )
    if qy < ka[1]:
        kb = ka
        ka = _crumple_eval_knot_y(
            op, seed, j0 - 2, pv, zv, ic, dic_dp, dic_dz, is_coarse=is_coarse
        )
    elif qy > kb[1]:
        ka = kb
        kb = _crumple_eval_knot_y(
            op, seed, j0 + 1, pv, zv, ic, dic_dp, dic_dz, is_coarse=is_coarse
        )
        if qy > kb[1]:
            ka = kb
            kb = _crumple_eval_knot_y(
                op, seed, j0 + 2, pv, zv, ic, dic_dp, dic_dz, is_coarse=is_coarse
            )
    ma, ya, dpa_dp, dpa_dz, ea, sa, dsa_dp, dsa_dz, _, hka = ka
    mb, yb, dpb_dp, dpb_dz, eb, sb, dsb_dp, dsb_dz, _, hkb = kb
    dy = max(yb - ya, _EPS)
    t = max(0.0, min(1.0, (qy - ya) / dy))
    dx = max(mb - ma, _EPS)
    slope = dy / dx
    qx = ma + t * dx
    dp_dp = (1.0 - t) * dpa_dp + t * dpb_dp
    dp_dz = (1.0 - t) * dpa_dz + t * dpb_dz
    g_qx = (g_qy - dp_dp * pg - dp_dz * zg) / slope
    if t <= 0.5:
        return qx, g_qx, ea, sa, dsa_dp * pg + dsa_dz * zg, hka
    return qx, g_qx, eb, sb, dsb_dp * pg + dsb_dz * zg, hkb


def _best_crumple_knot_hinge(
    op: CrumpleOp,
    seed: int,
    q_wrap: float,
    phi_rad: float,
    z_um: float,
    ic: float,
    dic_dp: float,
    dic_dz: float,
    *,
    is_coarse: bool,
) -> tuple[float, float, float, float, int]:
    """Return ``(strain, s_tau_um, ds_dp, ds_dz, hinge_key)`` at the knot closest to ``q_wrap``."""
    h_bar = op.h_bar_c if is_coarse else op.h_bar
    salt_off = 100 if is_coarse else 0
    j0 = int(math.floor(q_wrap / h_bar))
    best_j = j0
    best_d = abs(q_wrap - _crumple_mid_q(seed, h_bar, j0, salt_off))
    for jc in (j0 - 1, j0 + 1):
        d = abs(q_wrap - _crumple_mid_q(seed, h_bar, jc, salt_off))
        if d < best_d:
            best_d = d
            best_j = jc
    _, _, _, eps, stau, ds_dp, ds_dz, hkey = _crumple_pkt_disp(
        op, seed, best_j, phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse=is_coarse
    )
    return eps, stau, ds_dp, ds_dz, hkey


def eval_wrap_crumple_hinge_scalar(
    op: CrumpleOp,
    seed: int,
    k_wrap: int,
    phi_rad: float,
    z_um: float,
) -> tuple[float, float, float, float, int]:
    """Evaluate wrap-consistent 2-scale crumple hinge at ``q_k = k_wrap + 0.5 + phi/(2*pi)``.

    Independent of sub-voxel ``lam_carrier`` so parent and child voxels agree on the same knot.

    Examples:
        >>> from vesuvius_ct_synth.scroll.destruction import empty_crumple
        >>> eval_wrap_crumple_hinge_scalar(empty_crumple(), 7, 10, 0.5, 5000.0)[4]
        -1
    """
    if not op.enabled or (op.amp_b <= 0.0 and op.amp_b_c <= 0.0):
        return 0.0, 1.0e6, 0.0, 0.0, -1
    ic, dic_dp, dic_dz = _eval_calm_ic(op, phi_rad, z_um)
    q_wrap = float(k_wrap) + 0.5 + phi_rad * _INV_TWO_PI
    best = (0.0, 1.0e6, 0.0, 0.0, -1)
    if op.amp_b > 0.0:
        cand = _best_crumple_knot_hinge(
            op, seed, q_wrap, phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse=False
        )
        if cand[0] > best[0]:
            best = cand
    if op.amp_b_c > 0.0:
        cand = _best_crumple_knot_hinge(
            op, seed, q_wrap, phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse=True
        )
        if cand[0] > best[0]:
            best = cand
    return best


def _crumple_invert_pt(
    op: CrumpleOp,
    seed: int,
    lv: float,
    lg: NDArray[np.float64],
    pv: float,
    pg: NDArray[np.float64],
    zv: float,
    zg: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], float, float, NDArray[np.float64], int]:
    ic, dic_dp, dic_dz = _eval_calm_ic(op, pv, zv)
    qv = lv + pv * _INV_TWO_PI
    gq = lg + _INV_TWO_PI * pg
    best_e = 0.0
    best_s = 1.0e6
    best_gs = np.zeros(3, dtype=np.float64)
    best_hk = -1
    if op.amp_b_c > 0.0:
        qv, gq, ec, sc, gsc, hkc = _crumple_invert_one_scale(
            op, seed, qv, gq, pv, pg, zv, zg, ic, dic_dp, dic_dz, is_coarse=True
        )
        if ec > best_e:
            best_e, best_s, best_gs, best_hk = ec, sc, gsc, hkc
    if op.amp_b > 0.0:
        qv, gq, ef, sf, gsf, hkf = _crumple_invert_one_scale(
            op, seed, qv, gq, pv, pg, zv, zg, ic, dic_dp, dic_dz, is_coarse=False
        )
        if ef > best_e:
            best_e, best_s, best_gs, best_hk = ef, sf, gsf, hkf
    return qv - pv * _INV_TWO_PI, gq - _INV_TWO_PI * pg, best_e, best_s, best_gs, best_hk


def eval_crumple_inverse_dual(
    op: CrumpleOp,
    seed: int,
    lam_in: Dual3,
    phi_ref: Dual3,
    z_ref: Dual3,
) -> CrumpleInverseResult:
    """Exact O(1) inverse of 2-scale global crumple ``K`` with ``Dual3`` & hinge strain."""
    n = lam_in.val.size
    strain = np.zeros(n, dtype=np.float64)
    s_tau = np.full(n, 1.0e6, dtype=np.float64)
    g_s = np.zeros((n, 3), dtype=np.float64)
    h_key = np.full(n, -1, dtype=np.int64)
    if (not op.enabled) or (op.amp_b <= 0.0 and op.amp_b_c <= 0.0) or n == 0:
        return CrumpleInverseResult(lam_in, HingeState(strain, s_tau, g_s, h_key))
    lv_o = np.empty(n, dtype=np.float64)
    lg_o = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        lv, lg, ev, sv, gsv, kv = _crumple_invert_pt(
            op,
            seed,
            float(lam_in.val[i]),
            lam_in.grad[i],
            float(phi_ref.val[i]),
            phi_ref.grad[i],
            float(z_ref.val[i]),
            z_ref.grad[i],
        )
        lv_o[i], lg_o[i] = lv, lg
        strain[i], s_tau[i], g_s[i], h_key[i] = ev, sv, gsv, kv
    return CrumpleInverseResult(Dual3(lv_o, lg_o), HingeState(strain, s_tau, g_s, h_key))


# === Fold systems B: B_macro & B_pkt (B2/B4) ===


def _b_bucket_slice(op: BBlockOp, phi_rad: float, z_um: float) -> tuple[int, int]:
    if op.k_e.size == 0:
        return 0, 0
    phi_m = math.fmod(phi_rad, _TWO_PI)
    if phi_m < 0.0:
        phi_m += _TWO_PI
    ip = min(S_BUCKET_NPHI - 1, int(phi_m * _INV_TWO_PI * float(S_BUCKET_NPHI)))
    iz = max(0, min(S_BUCKET_NZ - 1, int((z_um / max(op.height_um, 1.0)) * float(S_BUCKET_NZ))))
    cell = ip * S_BUCKET_NZ + iz
    return int(op.bucket_offsets[cell]), int(op.bucket_offsets[cell + 1])


def _b_env_and_shift(
    op: BBlockOp,
    e: int,
    phi_rad: float,
    z_um: float,
) -> tuple[float, float, float, float, float, int]:
    """Return ``(env, denv_dphi, denv_dz, dphi, dz, n_shift)`` for fold system ``e``."""
    dphi = _wrap_angle_diff(phi_rad - float(op.phi_e[e]))
    dz = z_um - float(op.z_e[e])
    inv_dp = 1.0 / max(float(op.dphi_e[e]), _EPS)
    inv_dz = 1.0 / max(float(op.dz_e[e]), _EPS)
    bp, dbp = _bump_c2(dphi * inv_dp)
    bz, dbz = _bump_c2(dz * inv_dz)
    env = bp * bz
    if env <= 0.0:
        return 0.0, 0.0, 0.0, dphi, dz, 0
    n_shift = int(round((float(op.phi_e[e]) + dphi - phi_rad) * _INV_TWO_PI))
    return env, dbp * inv_dp * bz, bp * dbz * inv_dz, dphi, dz, n_shift


def eval_b_macro_forward_scalar_grad(
    op: BBlockOp,
    seed: int,
    lam_in: float,
    dlam_dp: float,
    dlam_dz: float,
    phi_rad: float,
    z_um: float,
) -> tuple[float, float, float]:
    """Forward-map ``(lam, dlam/dphi, dlam/dz)`` through ``B_macro`` fold systems."""
    lo, hi = _b_bucket_slice(op, phi_rad, z_um)
    lam, lp, lz = lam_in, dlam_dp, dlam_dz
    for idx in range(lo, hi):
        e = int(op.bucket_ids[idx])
        env, de_dp, de_dz, dphi, dz, n_sh = _b_env_and_shift(op, e, phi_rad, z_um)
        if env <= 0.0:
            continue
        lam_e = float(int(op.k_e[e]) + n_sh) + 0.5
        hw, rw = float(op.half_h[e]), float(op.ramp_r[e])
        x = lam - lam_e
        if abs(x) >= hw + rw:
            continue
        r_e = float(op.r_e_um[e])
        psi = float(op.psi_e_rad[e])
        inv_l = 1.0 / max(float(op.lam_e_um[e]), 1.0)
        cp, sp = math.cos(psi), math.sin(psi)
        tau = (r_e * dphi * cp + dz * sp) * inv_l + float(op.tau0_e[e])
        zw, dzw, _, _, _, _ = eval_z_hinge_profile(seed, 5000 + e, tau, op.b_ref)
        amp = float(op.amp_a[e])
        k_amp = env * amp * zw
        dk_dp = amp * (de_dp * zw + env * dzw * (r_e * cp * inv_l))
        dk_dz = amp * (de_dz * zw + env * dzw * (sp * inv_l))
        w_val, w_sl = _pl_trap(x, hw, rw)
        lam += k_amp * w_val
        lp += dk_dp * w_val + k_amp * w_sl * lp
        lz += dk_dz * w_val + k_amp * w_sl * lz
    return lam, lp, lz


def eval_b_macro_forward_val(
    op: BBlockOp,
    seed: int,
    lam_in: NDArray[np.float64],
    phi_rad: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized forward ``B_macro`` fold-system map."""
    if op.k_e.size == 0 or lam_in.size == 0:
        return lam_in.copy()
    out = np.empty_like(lam_in)
    for i in range(lam_in.size):
        out[i], _, _ = eval_b_macro_forward_scalar_grad(
            op, seed, float(lam_in[i]), 0.0, 0.0, float(phi_rad[i]), float(z_um[i])
        )
    return out


def _b_macro_invert_one(
    op: BBlockOp,
    seed: int,
    e: int,
    lv: float,
    lg: NDArray[np.float64],
    pv: float,
    pg: NDArray[np.float64],
    zv: float,
    zg: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64], bool, float, float, NDArray[np.float64], int]:
    env, de_dp, de_dz, dphi, dz, n_sh = _b_env_and_shift(op, e, pv, zv)
    if env <= 0.0:
        return lv, lg, False, 0.0, 1.0e6, np.zeros(3, dtype=np.float64), -1
    lam_e = float(int(op.k_e[e]) + n_sh) + 0.5
    hw, rw = float(op.half_h[e]), float(op.ramp_r[e])
    if abs(lv - lam_e) >= hw + rw:
        return lv, lg, False, 0.0, 1.0e6, np.zeros(3, dtype=np.float64), -1
    r_e = float(op.r_e_um[e])
    psi = float(op.psi_e_rad[e])
    lam_eu = max(float(op.lam_e_um[e]), 1.0)
    inv_l = 1.0 / lam_eu
    cp, sp = math.cos(psi), math.sin(psi)
    tau = (r_e * dphi * cp + dz * sp) * inv_l + float(op.tau0_e[e])
    zw, dzw, zpp, hi, dth, m_bar = eval_z_hinge_profile(seed, 5000 + e, tau, op.b_ref)
    amp = float(op.amp_a[e])
    k_amp = env * amp * zw
    x, dy_dx = _pl_trap_inv(lv - lam_e, k_amp, hw, rw)
    w_val, _ = _pl_trap(x, hw, rw)
    dt_dp = r_e * cp * inv_l
    dt_dz = sp * inv_l
    dk_dp = amp * (de_dp * zw + env * dzw * dt_dp)
    dk_dz = amp * (de_dz * zw + env * dzw * dt_dz)
    new_g = (lg - w_val * (dk_dp * pg + dk_dz * zg)) / dy_dx
    in_fold = (w_val >= 0.4) and (env >= 0.25)
    a_eff = float(op.p_e_um[e]) * abs(amp) * env * w_val
    m_geom = a_eff * m_bar * inv_l
    kap = a_eff * abs(zpp) * inv_l * inv_l / ((1.0 + m_geom * m_geom) ** 1.5)
    eps = 0.5 * _T_SHEET_NOM_UM * kap
    gs = (r_e * cp) * pg + sp * zg
    return lam_e + x, new_g, in_fold, eps, dth * lam_eu, gs, (
        3_000_000 + (e & 255) * 1024 + (hi & 1023)
    )


def eval_b_macro_inverse_dual(
    op: BBlockOp,
    seed: int,
    lam_in: Dual3,
    phi_ref: Dual3,
    z_ref: Dual3,
) -> BMacroInverseResult:
    """Exact O(1) reverse ``B_macro`` inversion with ``Dual3`` gradients and hinge strain."""
    n = lam_in.val.size
    in_f = np.zeros(n, dtype=np.bool_)
    strain = np.zeros(n, dtype=np.float64)
    s_tau = np.full(n, 1.0e6, dtype=np.float64)
    g_s = np.zeros((n, 3), dtype=np.float64)
    h_key = np.full(n, -1, dtype=np.int64)
    if op.k_e.size == 0 or n == 0:
        return BMacroInverseResult(lam_in, in_f, HingeState(strain, s_tau, g_s, h_key))
    lv_a, lg_a = lam_in.val.copy(), lam_in.grad.copy()
    for i in range(n):
        lv, lg = float(lv_a[i]), lg_a[i].copy()
        pv, pg = float(phi_ref.val[i]), phi_ref.grad[i]
        zv, zg = float(z_ref.val[i]), z_ref.grad[i]
        lo, hi = _b_bucket_slice(op, pv, zv)
        for idx in range(hi - 1, lo - 1, -1):
            e = int(op.bucket_ids[idx])
            lv, lg, hit, ev, sv, gsv, kv = _b_macro_invert_one(
                op, seed, e, lv, lg, pv, pg, zv, zg
            )
            if hit:
                in_f[i] = True
            if ev > float(strain[i]):
                strain[i], s_tau[i], g_s[i], h_key[i] = ev, sv, gsv, kv
        lv_a[i], lg_a[i] = lv, lg
    return BMacroInverseResult(Dual3(lv_a, lg_a), in_f, HingeState(strain, s_tau, g_s, h_key))


def _b_pkt_eval_one_iface(
    s_op: SBlockOp,
    seed: int,
    km: int,
    phi_rad: float,
    z_um: float,
) -> tuple[float, float, float, int]:
    th = _TWO_PI * (float(km) + 0.5) + phi_rad
    beta, db_dp, db_dz = eval_shared_beta_scalar_grad(seed, km + 1, th, z_um)
    lm, dl_dp, dl_dz = eval_s_block_forward_scalar_grad(
        s_op,
        seed,
        float(km) + 0.5 + beta,
        db_dp,
        db_dz,
        phi_rad,
        z_um,
        right_limit=True,
        kind_filter=1,
    )
    return lm, dl_dp, dl_dz, km


def _b_pkt_eval_system_knots(
    op: BBlockOp,
    s_op: SBlockOp,
    seed: int,
    e: int,
    phi_rad: float,
    z_um: float,
    env: float,
    de_dp: float,
    de_dz: float,
    dphi: float,
    dz: float,
    n_sh: int,
    lam_query: float,
    tol: float,
) -> tuple[
    list[tuple[float, float, float, int]],
    list[tuple[float, float, float, float, float, float, float, int]],
] | None:
    """Build post-``S_cav`` anchors & packet profiles if ``lam_query`` is in system ``e``."""
    p0, p1 = int(op.pkt_off[e]), int(op.pkt_off[e + 1])
    i0, i1 = int(op.iface_off[e]), int(op.iface_off[e + 1])
    k_base = int(op.k_e[e]) + n_sh
    k_first = k_base + int(op.iface_k_rel[i0])
    k_last = k_base + int(op.iface_k_rel[i1 - 1])
    if lam_query < float(k_first) - 24.0 or lam_query > float(k_last) + 24.0:
        return None
    if_first = _b_pkt_eval_one_iface(s_op, seed, k_first, phi_rad, z_um)
    if lam_query < if_first[0] - tol:
        return None
    if_last = _b_pkt_eval_one_iface(s_op, seed, k_last, phi_rad, z_um)
    if lam_query > if_last[0] + tol:
        return None
    ifaces: list[tuple[float, float, float, int]] = [if_first]
    for im in range(i0 + 1, i1 - 1):
        ifaces.append(
            _b_pkt_eval_one_iface(s_op, seed, k_base + int(op.iface_k_rel[im]), phi_rad, z_um)
        )
    ifaces.append(if_last)

    r_e = float(op.r_e_um[e])
    p_e = float(op.p_e_um[e])
    pkts: list[tuple[float, float, float, float, float, float, float, int]] = []
    for jp in range(p0, p1):
        psi = float(op.pkt_psi[jp])
        cp, sp = math.cos(psi), math.sin(psi)
        l1 = max(float(op.pkt_lam_um[jp]), 1.0)
        l2 = max(float(op.pkt_lam2_um[jp]), 1.0)
        inv_l1, inv_l2 = 1.0 / l1, 1.0 / l2
        t1 = (r_e * dphi * cp + dz * sp) * inv_l1 + float(op.pkt_tau0[jp])
        t2 = (-r_e * dphi * sp + dz * cp) * inv_l2 + float(op.pkt_tau02[jp])
        z1, dz1, zpp1, hi1, dth1, mb1 = eval_z_hinge_profile(
            seed, 10_000 + jp * 2, t1, op.pkt_b_ref
        )
        z2, dz2, zpp2, hi2, dth2, mb2 = eval_z_hinge_profile(
            seed, 10_001 + jp * 2, t2, op.pkt_b_ref
        )
        norm = 1.0 / 1.35
        wave = (z1 + 0.35 * z2) * norm
        dt1_dp, dt1_dz = r_e * cp * inv_l1, sp * inv_l1
        dt2_dp, dt2_dz = -r_e * sp * inv_l2, cp * inv_l2
        dw_dp = (dz1 * dt1_dp + 0.35 * dz2 * dt2_dp) * norm
        dw_dz = (dz1 * dt1_dz + 0.35 * dz2 * dt2_dz) * norm
        bj = float(op.pkt_amp_b[jp])
        pv = bj * env * wave
        dp_dp = bj * (de_dp * wave + env * dw_dp)
        dp_dz = bj * (de_dz * wave + env * dw_dz)

        a1 = p_e * bj * env * norm
        m1 = a1 * mb1 * inv_l1
        e1 = 0.5 * _T_SHEET_NOM_UM * a1 * abs(zpp1) * inv_l1 * inv_l1 / ((1.0 + m1 * m1) ** 1.5)
        a2 = a1 * 0.35
        m2 = a2 * mb2 * inv_l2
        e2 = 0.5 * _T_SHEET_NOM_UM * a2 * abs(zpp2) * inv_l2 * inv_l2 / ((1.0 + m2 * m2) ** 1.5)
        if e1 >= e2:
            pkts.append((pv, dp_dp, dp_dz, e1, dth1 * l1, r_e * cp, sp, (
                4_000_000 + (jp & 511) * 1024 + (hi1 & 1023)
            )))
        else:
            pkts.append((pv, dp_dp, dp_dz, e2, dth2 * l2, -r_e * sp, cp, (
                5_000_000 + (jp & 511) * 1024 + (hi2 & 1023)
            )))
    return ifaces, pkts


def _iface_disp_lr(
    m: int,
    n_pkt: int,
    q_m: float,
    pkts: list[tuple[float, float, float, float, float, float, float, int]],
) -> tuple[float, float, float, float, float, float]:
    """Return ``(dl, ddl_dp, ddl_dz, dr, ddr_dp, ddr_dz)`` at packet interface ``m``."""
    if m == 0:
        pr, dpr_p, dpr_z = pkts[0][0], pkts[0][1], pkts[0][2]
        if pr > 0.0:
            return 0.0, 0.0, 0.0, q_m * pr, q_m * dpr_p, q_m * dpr_z
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if m == n_pkt:
        pl, dpl_p, dpl_z = pkts[n_pkt - 1][0], pkts[n_pkt - 1][1], pkts[n_pkt - 1][2]
        if pl < 0.0:
            return q_m * pl, q_m * dpl_p, q_m * dpl_z, 0.0, 0.0, 0.0
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    pl, dpl_p, dpl_z = pkts[m - 1][0], pkts[m - 1][1], pkts[m - 1][2]
    pr, dpr_p, dpr_z = pkts[m][0], pkts[m][1], pkts[m][2]
    delta = pr - pl
    if delta >= 0.0:
        c = 0.5 * (1.0 - q_m)
        dl = pl + c * delta
        dr = pr - c * delta
        ddl_p = (1.0 - c) * dpl_p + c * dpr_p
        ddl_z = (1.0 - c) * dpl_z + c * dpr_z
        ddr_p = c * dpl_p + (1.0 - c) * dpr_p
        ddr_z = c * dpl_z + (1.0 - c) * dpr_z
        return dl, ddl_p, ddl_z, dr, ddr_p, ddr_z
    avg = 0.5 * (pl + pr)
    ap = 0.5 * (dpl_p + dpr_p)
    az = 0.5 * (dpl_z + dpr_z)
    return avg, ap, az, avg, ap, az


def _seg_forward_grad(
    x: float,
    dx_p: float,
    dx_z: float,
    xa: float,
    dxa_p: float,
    dxa_z: float,
    ya: float,
    dya_p: float,
    dya_z: float,
    xb: float,
    dxb_p: float,
    dxb_z: float,
    yb: float,
    dyb_p: float,
    dyb_z: float,
) -> tuple[float, float, float]:
    span = max(xb - xa, _EPS)
    t = (x - xa) / span
    s = (yb - ya) / span
    yv = (1.0 - t) * ya + t * yb
    dyp = (1.0 - t) * dya_p + t * dyb_p + s * (dx_p - (1.0 - t) * dxa_p - t * dxb_p)
    dyz = (1.0 - t) * dya_z + t * dyb_z + s * (dx_z - (1.0 - t) * dxa_z - t * dxb_z)
    return yv, dyp, dyz


def _seg_inverse_dual(
    y: float,
    gy: NDArray[np.float64],
    pg: NDArray[np.float64],
    zg: NDArray[np.float64],
    xa: float,
    dxa_p: float,
    dxa_z: float,
    ya: float,
    dya_p: float,
    dya_z: float,
    xb: float,
    dxb_p: float,
    dxb_z: float,
    yb: float,
    dyb_p: float,
    dyb_z: float,
) -> tuple[float, NDArray[np.float64]]:
    dy = max(yb - ya, _EPS)
    dx = max(xb - xa, _EPS)
    t = max(0.0, min(1.0, (y - ya) / dy))
    s = dy / dx
    xv = (1.0 - t) * xa + t * xb
    g_xa = dxa_p * pg + dxa_z * zg
    g_xb = dxb_p * pg + dxb_z * zg
    g_ya = dya_p * pg + dya_z * zg
    g_yb = dyb_p * pg + dyb_z * zg
    gx = (1.0 - t) * g_xa + t * g_xb + (gy - (1.0 - t) * g_ya - t * g_yb) / s
    return xv, gx


def _b_pkt_forward_in_knots(
    op: BBlockOp,
    i0: int,
    n_pkt: int,
    ifaces: list[tuple[float, float, float, int]],
    pkts: list[tuple[float, float, float, float, float, float, float, int]],
    lam: float,
    lp: float,
    lz: float,
    right_limit: bool,
) -> tuple[float, float, float]:
    for m in range(n_pkt + 1):
        xm, dxm_p, dxm_z, _ = ifaces[m]
        if abs(lam - xm) <= 1.0e-12:
            dl, ddl_p, ddl_z, dr, ddr_p, ddr_z = _iface_disp_lr(
                m, n_pkt, float(op.iface_q_jump[i0 + m]), pkts
            )
            if right_limit:
                return xm + dr, dxm_p + ddr_p, dxm_z + ddr_z
            return xm + dl, dxm_p + ddl_p, dxm_z + ddl_z
    for j in range(n_pkt):
        xa, dxa_p, dxa_z, _ = ifaces[j]
        xb, dxb_p, dxb_z, _ = ifaces[j + 1]
        if lam < xa or lam > xb:
            continue
        _, _, _, dr_a, ddr_ap, ddr_az = _iface_disp_lr(
            j, n_pkt, float(op.iface_q_jump[i0 + j]), pkts
        )
        dl_b, ddl_bp, ddl_bz, _, _, _ = _iface_disp_lr(
            j + 1, n_pkt, float(op.iface_q_jump[i0 + j + 1]), pkts
        )
        xm = 0.5 * (xa + xb)
        dxm_p = 0.5 * (dxa_p + dxb_p)
        dxm_z = 0.5 * (dxa_z + dxb_z)
        pj, dpj_p, dpj_z = pkts[j][0], pkts[j][1], pkts[j][2]
        if lam <= xm:
            return _seg_forward_grad(
                lam, lp, lz,
                xa, dxa_p, dxa_z, xa + dr_a, dxa_p + ddr_ap, dxa_z + ddr_az,
                xm, dxm_p, dxm_z, xm + pj, dxm_p + dpj_p, dxm_z + dpj_z,
            )
        return _seg_forward_grad(
            lam, lp, lz,
            xm, dxm_p, dxm_z, xm + pj, dxm_p + dpj_p, dxm_z + dpj_z,
            xb, dxb_p, dxb_z, xb + dl_b, dxb_p + ddl_bp, dxb_z + ddl_bz,
        )
    return lam, lp, lz


def _b_pkt_forward_system(
    op: BBlockOp,
    s_op: SBlockOp,
    seed: int,
    e: int,
    lam: float,
    lp: float,
    lz: float,
    phi_rad: float,
    z_um: float,
    *,
    right_limit: bool,
) -> tuple[float, float, float]:
    n_pkt = int(op.pkt_off[e + 1]) - int(op.pkt_off[e])
    if n_pkt <= 0:
        return lam, lp, lz
    env, de_dp, de_dz, dphi, dz, n_sh = _b_env_and_shift(op, e, phi_rad, z_um)
    if env <= 0.0:
        return lam, lp, lz
    res = _b_pkt_eval_system_knots(
        op, s_op, seed, e, phi_rad, z_um, env, de_dp, de_dz, dphi, dz, n_sh, lam, 1.0e-12
    )
    if res is None:
        return lam, lp, lz
    ifaces, pkts = res
    return _b_pkt_forward_in_knots(
        op, int(op.iface_off[e]), n_pkt, ifaces, pkts, lam, lp, lz, right_limit
    )


def eval_b_pkt_forward_scalar_grad(
    op: BBlockOp,
    s_op: SBlockOp,
    seed: int,
    lam_in: float,
    dlam_dp: float,
    dlam_dz: float,
    phi_rad: float,
    z_um: float,
    *,
    right_limit: bool = True,
) -> tuple[float, float, float]:
    """Forward-map ``(lam_1, dlam/dphi, dlam/dz)`` through disjoint ``B_pkt`` packet systems."""
    lo, hi = _b_bucket_slice(op, phi_rad, z_um)
    lam, lp, lz = lam_in, dlam_dp, dlam_dz
    for idx in range(lo, hi):
        e = int(op.bucket_ids[idx])
        lam, lp, lz = _b_pkt_forward_system(
            op, s_op, seed, e, lam, lp, lz, phi_rad, z_um, right_limit=right_limit
        )
    return lam, lp, lz


def eval_b_pkt_forward_val(
    op: BBlockOp,
    s_op: SBlockOp,
    seed: int,
    lam_in: NDArray[np.float64],
    phi_rad: NDArray[np.float64],
    z_um: NDArray[np.float64],
    *,
    right_limit: bool = True,
) -> NDArray[np.float64]:
    """Vectorized forward ``B_pkt`` map."""
    if op.k_e.size == 0 or lam_in.size == 0:
        return lam_in.copy()
    out = np.empty_like(lam_in)
    for i in range(lam_in.size):
        out[i], _, _ = eval_b_pkt_forward_scalar_grad(
            op,
            s_op,
            seed,
            float(lam_in[i]),
            0.0,
            0.0,
            float(phi_rad[i]),
            float(z_um[i]),
            right_limit=right_limit,
        )
    return out


def _b_pkt_invert_in_knots(
    op: BBlockOp,
    i0: int,
    n_pkt: int,
    ifaces: list[tuple[float, float, float, int]],
    pkts: list[tuple[float, float, float, float, float, float, float, int]],
    lv: float,
    lg: NDArray[np.float64],
    pg: NDArray[np.float64],
    zg: NDArray[np.float64],
) -> tuple[
    float, NDArray[np.float64], int, int, int, float, int, float,
    float, float, NDArray[np.float64], int,
]:
    z3 = np.zeros(3, dtype=np.float64)
    for m in range(n_pkt + 1):
        xm, _, _, km = ifaces[m]
        dl, _, _, dr, _, _ = _iface_disp_lr(m, n_pkt, float(op.iface_q_jump[i0 + m]), pkts)
        yl, yr = xm + dl, xm + dr
        if yr > yl + 1.0e-12 and yl <= lv <= yr:
            xi_f = (lv - yl) / (yr - yl)
            return xm, lg, i0 + m, km, km + 1, xi_f, int(op.iface_conn[i0 + m]), yr - yl, (
                0.0
            ), 1.0e6, z3, -1
    for j in range(n_pkt):
        xa, dxa_p, dxa_z, _ = ifaces[j]
        xb, dxb_p, dxb_z, _ = ifaces[j + 1]
        _, _, _, dr_a, ddr_ap, ddr_az = _iface_disp_lr(
            j, n_pkt, float(op.iface_q_jump[i0 + j]), pkts
        )
        dl_b, ddl_bp, ddl_bz, _, _, _ = _iface_disp_lr(
            j + 1, n_pkt, float(op.iface_q_jump[i0 + j + 1]), pkts
        )
        ya, yb = xa + dr_a, xb + dl_b
        if lv < ya or lv > yb:
            continue
        xm, dxm_p, dxm_z = 0.5 * (xa + xb), 0.5 * (dxa_p + dxb_p), 0.5 * (dxa_z + dxb_z)
        pj, dpj_p, dpj_z, ej, sj, dsj_p, dsj_z, kj = pkts[j]
        ym = xm + pj
        gs = dsj_p * pg + dsj_z * zg
        if lv <= ym:
            xv, gx = _seg_inverse_dual(
                lv, lg, pg, zg,
                xa, dxa_p, dxa_z, ya, dxa_p + ddr_ap, dxa_z + ddr_az,
                xm, dxm_p, dxm_z, ym, dxm_p + dpj_p, dxm_z + dpj_z,
            )
            return xv, gx, -1, -1, -1, 0.0, 0, 0.0, ej, sj, gs, kj
        xv, gx = _seg_inverse_dual(
            lv, lg, pg, zg,
            xm, dxm_p, dxm_z, ym, dxm_p + dpj_p, dxm_z + dpj_z,
            xb, dxb_p, dxb_z, yb, dxb_p + ddl_bp, dxb_z + ddl_bz,
        )
        return xv, gx, -1, -1, -1, 0.0, 0, 0.0, ej, sj, gs, kj
    return lv, lg, -1, -1, -1, 0.0, 0, 0.0, 0.0, 1.0e6, z3, -1


def _b_pkt_invert_system(
    op: BBlockOp,
    s_op: SBlockOp,
    seed: int,
    e: int,
    lv: float,
    lg: NDArray[np.float64],
    pv: float,
    pg: NDArray[np.float64],
    zv: float,
    zg: NDArray[np.float64],
) -> tuple[
    float, NDArray[np.float64], int, int, int, float, int, float,
    float, float, NDArray[np.float64], int,
]:
    z3 = np.zeros(3, dtype=np.float64)
    n_pkt = int(op.pkt_off[e + 1]) - int(op.pkt_off[e])
    if n_pkt <= 0:
        return lv, lg, -1, -1, -1, 0.0, 0, 0.0, 0.0, 1.0e6, z3, -1
    env, de_dp, de_dz, dphi, dz, n_sh = _b_env_and_shift(op, e, pv, zv)
    if env <= 0.0:
        return lv, lg, -1, -1, -1, 0.0, 0, 0.0, 0.0, 1.0e6, z3, -1
    res = _b_pkt_eval_system_knots(
        op, s_op, seed, e, pv, zv, env, de_dp, de_dz, dphi, dz, n_sh, lv, 0.0
    )
    if res is None:
        return lv, lg, -1, -1, -1, 0.0, 0, 0.0, 0.0, 1.0e6, z3, -1
    ifaces, pkts = res
    return _b_pkt_invert_in_knots(
        op, int(op.iface_off[e]), n_pkt, ifaces, pkts, lv, lg, pg, zg
    )


def eval_b_pkt_inverse_dual(
    op: BBlockOp,
    s_op: SBlockOp,
    seed: int,
    lam_in: Dual3,
    phi_ref: Dual3,
    z_ref: Dual3,
) -> BPktInverseResult:
    """Exact O(1) reverse ``B_pkt`` inversion returning wedge-void and hinge metadata."""
    n = lam_in.val.size
    v_id = np.full(n, -1, dtype=np.int32)
    v_fl = np.full(n, -1, dtype=np.int32)
    v_rf = np.full(n, -1, dtype=np.int32)
    v_xi = np.zeros(n, dtype=np.float64)
    v_cn = np.zeros(n, dtype=np.int32)
    v_wl = np.zeros(n, dtype=np.float64)
    strain = np.zeros(n, dtype=np.float64)
    s_tau = np.full(n, 1.0e6, dtype=np.float64)
    g_s = np.zeros((n, 3), dtype=np.float64)
    h_key = np.full(n, -1, dtype=np.int64)
    if op.k_e.size == 0 or n == 0:
        return BPktInverseResult(
            lam_in, v_id, v_fl, v_rf, v_xi, v_cn, v_wl, HingeState(strain, s_tau, g_s, h_key)
        )
    lv_a, lg_a = lam_in.val.copy(), lam_in.grad.copy()
    for i in range(n):
        lv, lg = float(lv_a[i]), lg_a[i].copy()
        pv, pg = float(phi_ref.val[i]), phi_ref.grad[i]
        zv, zg = float(z_ref.val[i]), z_ref.grad[i]
        lo, hi = _b_bucket_slice(op, pv, zv)
        for idx in range(hi - 1, lo - 1, -1):
            e = int(op.bucket_ids[idx])
            lv, lg, bid, bfl, brf, bxi, bcn, bwl, ev, sv, gsv, kv = _b_pkt_invert_system(
                op, s_op, seed, e, lv, lg, pv, pg, zv, zg
            )
            if ev > float(strain[i]):
                strain[i], s_tau[i], g_s[i], h_key[i] = ev, sv, gsv, kv
            if bid >= 0:
                v_id[i], v_fl[i], v_rf[i] = np.int32(bid), np.int32(bfl), np.int32(brf)
                v_xi[i], v_cn[i], v_wl[i] = bxi, np.int32(bcn), bwl
                break
        lv_a[i], lg_a[i] = lv, lg
    return BPktInverseResult(
        Dual3(lv_a, lg_a), v_id, v_fl, v_rf, v_xi, v_cn, v_wl, HingeState(strain, s_tau, g_s, h_key)
    )


# === Hinge shattering & natural fractures (B5/B6) ===


def _scan_hinge_stub_cracks(
    seed: int,
    k_wrap: int,
    hinge_key: int,
    s_eff: float,
    half_wz: float,
    half_w_s_um: float,
    ws_desc: tuple[float, float, float] | None = None,
) -> tuple[float, bool, int, float]:
    h_sp = _h_u01(seed, FieldChannel.V3_HINGE_BREAK, k_wrap, hinge_key, 4, 0)
    cell_stub = 170.0 + 360.0 * h_sp
    ic0 = int(math.floor(s_eff / cell_stub))
    crack_occ = 0.0
    in_crack = False
    near_ic = ic0
    near_dist = 1.0e9
    near_signed = 0.0
    for ic in range(ic0 - 1, ic0 + 2):
        hj = _h_u01(seed, FieldChannel.V3_HINGE_BREAK, k_wrap, hinge_key, ic, 11)
        c_pos = (float(ic) + 0.5 + 0.30 * (2.0 * hj - 1.0)) * cell_stub
        if abs(c_pos) > half_wz:
            continue
        hg = _h_u01(seed, FieldChannel.V3_HINGE_BREAK, k_wrap, hinge_key, ic, 12)
        g_half = 0.5 * (28.0 + 92.0 * hg)
        occ_i = (
            _slab_occ_3d_sorted(s_eff, c_pos - g_half, c_pos + g_half, ws_desc)
            if ws_desc is not None
            else _slab_occ_1d(s_eff, c_pos - g_half, c_pos + g_half, half_w_s_um)
        )
        crack_occ = min(1.0, crack_occ + occ_i)
        sd = s_eff - c_pos
        if abs(sd) < g_half:
            in_crack = True
        if abs(sd) < near_dist:
            near_dist, near_signed, near_ic = abs(sd), sd, ic
    return max(0.0, 1.0 - crack_occ), in_crack, near_ic, near_signed


def eval_hinge_shatter_scalar(
    seed: int,
    k_wrap: int,
    hinge_key: int,
    strain: float,
    eps0: float,
    s_tau_um: float,
    half_w_s_um: float,
    *,
    is_verso: bool,
    bundle_shift_um: float = 0.0,
    ws_desc: tuple[float, float, float] | None = None,
) -> tuple[float, bool, bool, int, int, int]:
    """Evaluate B5 Weibull bending-strain hinge shattering at one wrap point.

    Returns ``(keep_frac, is_broken_zone, in_stub_crack, stub_idx, mate_bank, mate_event_id)``.
    """
    if hinge_key < 0 or strain <= 0.0 or eps0 <= 0.0:
        return 1.0, False, False, 0, -1, -1
    h_w = max(1.0e-9, min(1.0 - 1.0e-9, _h_u01(
        seed, FieldChannel.V3_HINGE_BREAK, k_wrap, hinge_key, 1, 0
    )))
    eps_c = eps0 * ((-math.log(1.0 - h_w)) ** 0.25)
    if strain <= eps_c:
        return 1.0, False, False, 0, -1, -1

    ratio = min(strain / max(eps_c, 1.0e-6), 6.0)
    h_wz = _h_u01(seed, FieldChannel.V3_HINGE_BREAK, k_wrap, hinge_key, 2, 0)
    half_wz = 0.5 * (180.0 + 440.0 * h_wz) * math.sqrt(ratio)
    s_eff = s_tau_um + bundle_shift_um
    if is_verso:
        h_off = _h_u01(seed, FieldChannel.V3_HINGE_BREAK, k_wrap, hinge_key, 3, 0)
        s_eff += (2.0 * h_off - 1.0) * 110.0
    if abs(s_eff) > half_wz + half_w_s_um + 120.0:
        return 1.0, False, False, 0, -1, -1

    keep_raw, in_crack, near_ic, near_signed = _scan_hinge_stub_cracks(
        seed, k_wrap, hinge_key, s_eff, half_wz, half_w_s_um, ws_desc
    )
    s_blend = min(1.0, (strain - eps_c) / max(0.15 * eps_c, 1.0e-6))
    keep = max(0.0, 1.0 - (1.0 - keep_raw) * s_blend)
    mate_bank = 0 if near_signed < 0.0 else 1
    ev_id = ((hinge_key & 0xFFFFF) << 6) | (near_ic & 0x3F)
    return keep, True, in_crack, (near_ic + mate_bank), mate_bank, ev_id


def _stair_seg_eval(
    u: float,
    v: float,
    w_u: float,
    w_v: float,
    u0: float,
    v0: float,
    seg_len: float,
    along_u: bool,
    half_open: float,
) -> tuple[float, bool]:
    """Exact box overlap of one fiber-aligned crack segment along ``u`` or ``v``."""
    if along_u:
        if u < min(u0, u0 + seg_len) - w_u or u > max(u0, u0 + seg_len) + w_u:
            return 0.0, False
        lo, hi = (u0, u0 + seg_len) if seg_len >= 0.0 else (u0 + seg_len, u0)
        t_pos = max(0.0, min(1.0, (u - lo) / max(hi - lo, 1.0)))
        taper = math.sqrt(max(0.0, 4.0 * t_pos * (1.0 - t_pos)))
        gh = half_open * max(0.25, taper)
        occ = _slab_occ_1d(u, lo, hi, w_u) * _slab_occ_1d(v, v0 - gh, v0 + gh, w_v)
        return occ, (lo <= u <= hi and abs(v - v0) < gh)
    if v < min(v0, v0 + seg_len) - w_v or v > max(v0, v0 + seg_len) + w_v:
        return 0.0, False
    lo, hi = (v0, v0 + seg_len) if seg_len >= 0.0 else (v0 + seg_len, v0)
    t_pos = max(0.0, min(1.0, (v - lo) / max(hi - lo, 1.0)))
    taper = math.sqrt(max(0.0, 4.0 * t_pos * (1.0 - t_pos)))
    gh = half_open * max(0.25, taper)
    occ = _slab_occ_1d(v, lo, hi, w_v) * _slab_occ_1d(u, u0 - gh, u0 + gh, w_u)
    return occ, (lo <= v <= hi and abs(u - u0) < gh)


def eval_sheet_staircase_crack_scalar(
    seed: int,
    k_wrap: int,
    u_um: float,
    v_um: float,
    half_w_u: float,
    half_w_v: float,
    *,
    is_pancake: bool,
) -> tuple[float, bool, float]:
    """Evaluate B6 per-wrap fiber-aligned staircase in-sheet cracks (3x3 jittered cells)."""
    prob = _STAIR_PROB_0009B if is_pancake else _STAIR_PROB_0814
    iu0 = int(math.floor(u_um / _STAIR_CELL_UM))
    iv0 = int(math.floor(v_um / _STAIR_CELL_UM))
    occ_tot = 0.0
    hit_any = False
    open_max = 0.0
    for du in (-1, 0, 1):
        iu = iu0 + du
        for dv in (-1, 0, 1):
            iv = iv0 + dv
            if _h_u01(seed, FieldChannel.V3_SHEET_CRACK, k_wrap, iu, iv, 0) >= prob:
                continue
            cu = (float(iu) + 0.25 + 0.5 * _h_u01(
                seed, FieldChannel.V3_SHEET_CRACK, k_wrap, iu, iv, 1
            )) * _STAIR_CELL_UM
            cv = (float(iv) + 0.25 + 0.5 * _h_u01(
                seed, FieldChannel.V3_SHEET_CRACK, k_wrap, iu, iv, 2
            )) * _STAIR_CELL_UM
            g_peak = 22.0 + 95.0 * _h_u01(seed, FieldChannel.V3_SHEET_CRACK, k_wrap, iu, iv, 3)
            along_u = (_counter_hash_scalar(
                seed, int(FieldChannel.V3_SHEET_CRACK), k_wrap, iu, iv, 4
            ) & 1) == 0
            cur_u, cur_v = cu, cv
            for seg in range(4):
                hl = _h_u01(seed, FieldChannel.V3_SHEET_CRACK, k_wrap, iu, iv, 10 + seg)
                hs = _h_u01(seed, FieldChannel.V3_SHEET_CRACK, k_wrap, iu, iv, 20 + seg)
                slen = (260.0 + 880.0 * hl) * (1.0 if hs >= 0.5 else -1.0)
                t_seg = 1.0 - 0.18 * abs(float(seg) - 1.5)
                occ, hit = _stair_seg_eval(
                    u_um, v_um, half_w_u, half_w_v, cur_u, cur_v, slen, along_u,
                    0.5 * g_peak * t_seg,
                )
                occ_tot = min(1.0, occ_tot + occ)
                if hit:
                    hit_any = True
                    open_max = max(open_max, g_peak * t_seg)
                if along_u:
                    cur_u += slen
                else:
                    cur_v += slen
                along_u = not along_u
    return max(0.0, 1.0 - occ_tot), hit_any, open_max


def eval_crack_zones_scalar(
    op: CrackZoneOp,
    seed: int,
    xw: float,
    yw: float,
    zw: float,
    k_wrap: int,
    half_w_n: float,
) -> tuple[float, bool, int, float, float, int]:
    """Evaluate B6 no-slip en-echelon brittle crack zones on 6-octave rough fBm surfaces.

    Returns ``(keep_frac, in_zone_crack, zone_id, aperture_um, fill_prob, mate_bank)``.
    """
    nc = op.aperture_um.size
    if nc == 0:
        return 1.0, False, -1, 0.0, 0.0, -1
    occ_tot = 0.0
    in_any = False
    best_id = -1
    best_ap = 0.0
    best_fp = 0.0
    best_bank = -1
    for c in range(nc):
        dx = xw - float(op.origin_xyz[c, 0])
        dy = yw - float(op.origin_xyz[c, 1])
        dz = zw - float(op.origin_xyz[c, 2])
        xi_s = dx * float(op.s_hat[c, 0]) + dy * float(op.s_hat[c, 1]) + dz * float(op.s_hat[c, 2])
        xi_e = dx * float(op.e_hat[c, 0]) + dy * float(op.e_hat[c, 1]) + dz * float(op.e_hat[c, 2])
        as_c = float(op.half_as_um[c])
        ae_c = float(op.half_ae_um[c])
        if abs(xi_s) >= as_c or abs(xi_e) >= ae_c:
            continue
        t_n = dx * float(op.n_hat[c, 0]) + dy * float(op.n_hat[c, 1]) + dz * float(op.n_hat[c, 2])
        bw = float(op.band_w_um[c])
        if abs(t_n) > bw + float(op.fbm_amp_um[c]) * 2.2 + half_w_n:
            continue
        amp_c = float(op.fbm_amp_um[c])
        r_fbm, _, _ = eval_fbm_2d_6oct_scalar(
            seed, FieldChannel.V3_CRACK_ZONE, 300 + c, xi_s, xi_e, amp_c
        )
        e2 = (1.0 - (xi_s / as_c) ** 2) * (1.0 - (xi_e / ae_c) ** 2)
        env_raw = math.sqrt(max(0.0, e2))
        if k_wrap < 0:
            # Continuous V5 stepped delamination fissure with natural pinch/reopen modulation
            step_s = 0.55 * amp_c * (
                math.tanh((xi_s - 0.18 * xi_e) / 420.0)
                - 0.65 * math.tanh((xi_s + 0.22 * xi_e - 1800.0) / 380.0)
            )
            env = min(1.0, env_raw * 2.2)
            w_mod = max(
                0.0, 0.18 + 1.15 * (0.5 + 0.5 * math.tanh(1.8 * r_fbm / max(amp_c, 1.0)))
            )
            ap = float(op.aperture_um[c]) * env * w_mod
            sd = t_n - (r_fbm + step_s)
        else:
            # Per-wrap en-echelon micro-step (+/- 85 um) gives scalloped walls without a break
            h_off = _h_u01(seed, FieldChannel.V3_CRACK_ZONE, c, k_wrap, 7, 0)
            off_k = (2.0 * h_off - 1.0) * 85.0
            ap = float(op.aperture_um[c]) * env_raw
            sd = t_n - (r_fbm + off_k)
        occ = _slab_occ_1d(sd, -0.5 * ap, 0.5 * ap, half_w_n)
        occ_tot = min(1.0, occ_tot + occ)
        if abs(sd) < 0.5 * ap:
            in_any = True
            best_id = c
            best_ap = ap
            best_fp = float(op.fill_prob[c])
            best_bank = 0 if sd < 0.0 else 1
    return max(0.0, 1.0 - occ_tot), in_any, best_id, best_ap, best_fp, best_bank


def forward_lambda_chain_scalar_grad(
    v2: V2DestructionStack,
    seed: int,
    lam_m: float,
    dlam_dp: float,
    dlam_dz: float,
    phi_rad: float,
    z_um: float,
    *,
    right_limit: bool = True,
) -> tuple[float, float, float]:
    """Forward-map ``(lam_m, d/dphi, d/dz)`` via ``S_cav -> B_pkt -> S_pair -> B_macro -> K``."""
    lv, lp, lz = lam_m, dlam_dp, dlam_dz
    if v2.s_block.kind.size > 0:
        lv, lp, lz = eval_s_block_forward_scalar_grad(
            v2.s_block, seed, lv, lp, lz, phi_rad, z_um, right_limit=right_limit, kind_filter=1
        )
    if v2.b_block.k_e.size > 0:
        lv, lp, lz = eval_b_pkt_forward_scalar_grad(
            v2.b_block, v2.s_block, seed, lv, lp, lz, phi_rad, z_um, right_limit=right_limit
        )
    if v2.s_block.kind.size > 0:
        lv, lp, lz = eval_s_block_forward_scalar_grad(
            v2.s_block, seed, lv, lp, lz, phi_rad, z_um, right_limit=right_limit, kind_filter=2
        )
    if v2.b_block.k_e.size > 0:
        lv, lp, lz = eval_b_macro_forward_scalar_grad(
            v2.b_block, seed, lv, lp, lz, phi_rad, z_um
        )
    if v2.crumple.enabled and v2.crumple.amp_b > 0.0:
        lv, lp, lz = eval_crumple_forward_scalar_grad(
            v2.crumple, seed, lv, lp, lz, phi_rad, z_um
        )
    return lv, lp, lz


def forward_lambda_chain_val_grad(
    v2: V2DestructionStack,
    seed: int,
    lam_m: NDArray[np.float64],
    dlam_dp: NDArray[np.float64],
    dlam_dz: NDArray[np.float64],
    phi_rad: NDArray[np.float64],
    z_um: NDArray[np.float64],
    *,
    right_limit: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized forward ``S_cav -> B_pkt -> S_pair -> B_macro -> K`` with exact A4 partials."""
    n = lam_m.size
    ov = np.empty(n, dtype=np.float64)
    op = np.empty(n, dtype=np.float64)
    oz = np.empty(n, dtype=np.float64)
    for i in range(n):
        v, gp, gz = forward_lambda_chain_scalar_grad(
            v2,
            seed,
            float(lam_m[i]),
            float(dlam_dp[i]),
            float(dlam_dz[i]),
            float(phi_rad[i]),
            float(z_um[i]),
            right_limit=right_limit,
        )
        ov[i], op[i], oz[i] = v, gp, gz
    return ov, op, oz


def merge_hinge_states(states: tuple[HingeState, ...]) -> HingeState:
    """Keep the highest-strain hinge state at each point across K, B_macro, and B_pkt."""
    first = states[0]
    strain = first.strain.copy()
    s_tau = first.s_tau_um.copy()
    g_s = first.grad_s_xyz.copy()
    h_key = first.hinge_key.copy()
    for st in states[1:]:
        better = st.strain > strain
        if bool(np.any(better)):
            strain = np.where(better, st.strain, strain)
            s_tau = np.where(better, st.s_tau_um, s_tau)
            g_s = np.where(better[:, None], st.grad_s_xyz, g_s)
            h_key = np.where(better, st.hinge_key, h_key)
    return HingeState(strain, s_tau, g_s, h_key)


__all__ = [
    "BMacroInverseResult",
    "BPktInverseResult",
    "CrumpleInverseResult",
    "HingeState",
    "eval_b_macro_forward_scalar_grad",
    "eval_b_macro_forward_val",
    "eval_b_macro_inverse_dual",
    "eval_b_pkt_forward_scalar_grad",
    "eval_b_pkt_forward_val",
    "eval_b_pkt_inverse_dual",
    "eval_crack_zones_scalar",
    "eval_crumple_forward_scalar_grad",
    "eval_crumple_forward_val",
    "eval_crumple_inverse_dual",
    "eval_fbm_2d_6oct_scalar",
    "eval_hinge_shatter_scalar",
    "eval_sheet_staircase_crack_scalar",
    "eval_wrap_crumple_hinge_scalar",
    "eval_z_hinge_profile",
    "forward_lambda_chain_scalar_grad",
    "forward_lambda_chain_val_grad",
    "merge_hinge_states",
]
