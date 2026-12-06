"""Material-space and carrier V2 operators: O1', S-block, H-block, and stripping/tears.

All operators follow one unified exact-invertibility principle:
- ``O1PrimeOp``: closed-form ``r, z``-dependent angular decode (removes 10-step Newton in decode).
- ``SBlockOp``: 1D piecewise-linear monotone map in ``lambda`` with non-negative jumps on shared
  slot boundaries ``k_e + n + 0.5 + beta``, bucket-indexed on a ``64 x 128 (phi, z)`` grid.
  Covers fused/loose packet pairs, sheet-following arched caverns, and XY/Z chevrons.
- ``HBlockOp``: exact ``det J = 1`` piecewise-linear shear-sandwich folds along ``phi`` (nested
  180 deg XY hairpins) and along ``z`` (local meso Z pockets <= 3 mm).
- ``TStageOp``: closed-form axial material length ledger ``v(z_c)`` conserving papyrus length
  across corrugated packets and producing ragged telescoped scroll ends.
- ``StrippingOp``: asymmetric outer-wrap stripping ``Q_strip(phi, z)``, collapsed core boundary
  ``r_core(phi, z)``, and comb-staggered jagged tears.

Mirrors ``src/vesuvius_synth/native/scroll_ops.h`` bit-for-bit.

File map:
- Basis & bump helpers: C1 bump b(t), PL trapezoid w(x), softened triangle Z(t), beta + grad.
- O1' closed-form angular reparam: forward (Newton) and closed-form Dual3 inverse.
- S-block packets, caverns & chevrons: bucket lookup, forward left/right limits, Dual3 inverse.
- H-block shear-sandwich folds: branch-cut-free forward and Dual3 inverse along phi and z.
- T-stage length ledger: closed-form v(z_c) Dual3 decode, Newton forward, and ragged ends.
- Stripping & tears: Q_strip/r_core bilinear queries and jagged tear SDF.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import (
    O1P_NR_CTRL,
    O1P_NZ_CTRL,
    S_BUCKET_NPHI,
    S_BUCKET_NZ,
    BBlockOp,
    Dual3,
    HBlockOp,
    HOpAxis,
    O1PrimeOp,
    SBlockOp,
    SOpKind,
    StrippingOp,
    TStageOp,
)
from vesuvius_ct_synth.stateless_fields import FieldChannel

# === Basis & bump helpers ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12
_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_U64_MASK: Final[int] = (1 << 64) - 1
_MASK_53: Final[int] = (1 << 53) - 1
_SM64_C1: Final[int] = 0x9E3779B97F4A7C15
_SM64_M1: Final[int] = 0xBF58476D1CE4E5B9
_SM64_M2: Final[int] = 0x94D049BB133111EB
_SM64_H2: Final[int] = 0xD1B54A32D192ED03
_PHASE_SALT: Final[int] = 7919
_CHEVRON_EPS: Final[float] = 0.08
_INV_ASIN_CHEV: Final[float] = 1.0 / math.asin(1.0 - _CHEVRON_EPS)


def _sm64_scalar(x: int) -> int:
    """Pure-int SplitMix64 finalizer matching ``stateless_fields._splitmix64_mix`` bit-for-bit."""
    z = (x + _SM64_C1) & _U64_MASK
    z = ((z ^ (z >> 30)) * _SM64_M1) & _U64_MASK
    z = ((z ^ (z >> 27)) * _SM64_M2) & _U64_MASK
    return z ^ (z >> 31)


def _counter_hash_scalar(seed: int, ch: int, c0: int, c1: int, c2: int, c3: int) -> int:
    """Pure-int scalar hash matching ``counter_hash_u64`` bit-for-bit (zero NumPy allocs)."""
    st = _sm64_scalar((seed & _U64_MASK) ^ (ch & _U64_MASK))
    st = _sm64_scalar(st ^ (c0 & _U64_MASK))
    st = _sm64_scalar(st ^ (c1 & _U64_MASK))
    st = _sm64_scalar(st ^ (c2 & _U64_MASK))
    return _sm64_scalar(st ^ (c3 & _U64_MASK))


counter_hash_scalar = _counter_hash_scalar


def _counter_normal_scalar(seed: int, ch: int, c0: int, c1: int, c2: int, c3: int) -> float:
    """Pure-int scalar Box-Muller normal matching ``counter_normal_f64`` bit-for-bit."""
    h1 = _counter_hash_scalar(seed, ch, c0, c1, c2, c3)
    h2 = _sm64_scalar(h1 ^ _SM64_H2)
    u1 = (float(h1 & _MASK_53) + 0.5) * _INV_2P53
    u2 = (float(h2 & _MASK_53) + 0.5) * _INV_2P53
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(_TWO_PI * u2)


@dataclass(frozen=True, slots=True)
class SBlockInverseResult:
    """Exact inverted material wrap coordinate and cavern/kink metadata from the S-block."""

    lam_m: Dual3
    cavern_id: NDArray[np.int32]  # -1 if intact, else S-op index
    cavern_floor_wrap: NDArray[np.int32]  # k_e + n (-1 if none)
    cavern_roof_wrap: NDArray[np.int32]  # k_e + n + 1 (-1 if none)
    cavern_xi: NDArray[np.float64]  # height fraction in [0, 1] inside cavern
    kink_mask: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class HBlockInverseResult:
    """Exact inverted coordinates and hinge metadata from the H-block shear-sandwich."""

    lam_out: Dual3
    phi_out: Dual3
    z_out: Dual3
    hairpin_mask: NDArray[np.bool_]


def _wrap_angle_diff(dphi: float) -> float:
    """Wrap angular difference into ``[-pi, pi)``."""
    return math.remainder(dphi, _TWO_PI)


def _wrap_2pi_strict(phi: float) -> float:
    """Wrap angle strictly into ``[0, 2*pi)`` (avoiding IEEE-754 ``-1e-17 + 2*pi == 2*pi``)."""
    v = math.fmod(phi, _TWO_PI)
    if v < 0.0:
        v += _TWO_PI
    if v >= _TWO_PI:
        v = 0.0
    return v


def _canon_spiral_lam_phi(lam_cont: float, phi_cont: float) -> tuple[float, float]:
    """Canonicalize unwrapped ``(lam_cont, phi_cont)`` to ``phi in [0, 2*pi)`` conserving ``q``."""
    n_out = int(math.floor(phi_cont / _TWO_PI))
    pv = phi_cont - _TWO_PI * float(n_out)
    if pv < 0.0:
        pv += _TWO_PI
        n_out -= 1
    elif pv >= _TWO_PI:
        pv -= _TWO_PI
        n_out += 1
    return lam_cont + float(n_out), pv


def _bump_c2(t: float) -> tuple[float, float]:
    """Compact C2 bump ``b(t) = (1 - t^2)^3`` for ``|t| < 1``, returning ``(val, db/dt)``."""
    if abs(t) >= 1.0:
        return 0.0, 0.0
    om = 1.0 - t * t
    return om * om * om, -6.0 * t * om * om


def _pl_trap(x: float, half_w: float, ramp_w: float) -> tuple[float, float]:
    """Piecewise-linear symmetric trapezoid ``w(x)`` in ``[0, 1]`` and slope ``dw/dx``."""
    ax = abs(x)
    if ax <= half_w:
        return 1.0, 0.0
    if ax >= half_w + ramp_w:
        return 0.0, 0.0
    inv_r = 1.0 / max(ramp_w, _EPS)
    val = (half_w + ramp_w - ax) * inv_r
    slope = -inv_r if x >= 0.0 else inv_r
    return val, slope


def _pl_trap_inv(y: float, k_amp: float, half_w: float, ramp_w: float) -> tuple[float, float]:
    """Closed-form inverse of ``y = x + k_amp * trap(x; half_w, ramp_w)`` (``|k_amp| < ramp_w``)."""
    h_tot = half_w + ramp_w
    if y <= -h_tot or y >= h_tot:
        return y, 1.0
    # Breakpoints at x = (-h_tot, -half_w, +half_w, +h_tot)
    y1 = -half_w + k_amp
    y2 = half_w + k_amp
    if y <= y1:
        slope = 1.0 + k_amp / ramp_w
        return -h_tot + (y + h_tot) / slope, slope
    if y <= y2:
        return y - k_amp, 1.0
    slope = 1.0 - k_amp / ramp_w
    return half_w + (y - y2) / slope, slope


wrap_angle_diff = _wrap_angle_diff
bump_c2 = _bump_c2
pl_trap = _pl_trap
pl_trap_inv = _pl_trap_inv


def _chevron_wave(t: float) -> tuple[float, float]:
    """Softened triangle wave ``Z(t)`` in ``[-1, 1]`` and derivative ``dZ/dt``."""
    s = math.sin(_TWO_PI * t)
    c = math.cos(_TWO_PI * t)
    om = 1.0 - _CHEVRON_EPS
    arg = om * s
    val = math.asin(arg) * _INV_ASIN_CHEV
    denom = math.sqrt(max(1.0 - arg * arg, 1.0e-12))
    deriv = (_TWO_PI * om * c / denom) * _INV_ASIN_CHEV
    return val, deriv


def _bspline3_basis_scalar(
    t: float,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    omt = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    w = (
        (omt * omt * omt) / 6.0,
        (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
        t3 / 6.0,
    )
    dw = (
        -0.5 * omt * omt,
        1.5 * t2 - 2.0 * t,
        -1.5 * t2 + t + 0.5,
        0.5 * t2,
    )
    return w, dw


def _eval_v_col_val_dv(
    seed: int,
    ch: FieldChannel,
    iu: int,
    wrap_idx: int,
    sv_base: float,
    cell_v: float,
    sub_salt: int,
) -> tuple[float, float]:
    """Exact scalar value and ``d/dv`` of staggered-phase 4-tap cubic B-spline column."""
    chi = int(ch)
    h_ph = _counter_hash_scalar(seed, chi, iu, 0, wrap_idx, sub_salt + _PHASE_SALT)
    phase = float(h_ph >> 11) * _INV_2P53
    sv = sv_base + phase
    iv = int(math.floor(sv))
    f = sv - float(iv)
    b, db = _bspline3_basis_scalar(f)
    c0 = _counter_normal_scalar(seed, chi, iu, iv - 1, wrap_idx, sub_salt)
    c1 = _counter_normal_scalar(seed, chi, iu, iv, wrap_idx, sub_salt)
    c2 = _counter_normal_scalar(seed, chi, iu, iv + 1, wrap_idx, sub_salt)
    c3 = _counter_normal_scalar(seed, chi, iu, iv + 2, wrap_idx, sub_salt)
    num = b[0] * c0 + b[1] * c1 + b[2] * c2 + b[3] * c3
    dnum = db[0] * c0 + db[1] * c1 + db[2] * c2 + db[3] * c3
    n2 = b[0] * b[0] + b[1] * b[1] + b[2] * b[2] + b[3] * b[3]
    dn2 = 2.0 * (b[0] * db[0] + b[1] * db[1] + b[2] * db[2] + b[3] * db[3])
    inv_n = 1.0 / math.sqrt(n2)
    val = num * inv_n
    d_dsv = (dnum - 0.5 * num * dn2 / n2) * inv_n
    return val, d_dsv / cell_v


def _eval_sheet_field_scalar_grad(
    seed: int,
    ch: FieldChannel,
    k_half: int,
    u_um: float,
    z_um: float,
    cell_u: float,
    cell_v: float,
    sub_salt: int,
) -> tuple[float, float, float]:
    """Evaluate one smooth sheet field and exact ``(val, d/du, d/dz)``."""
    su = u_um / cell_u
    sv_base = z_um / cell_v
    iu = int(math.floor(su))
    fu = su - float(iu)
    wu = fu * fu * (3.0 - 2.0 * fu)
    dwu = 6.0 * fu * (1.0 - fu)
    c0, dv0 = _eval_v_col_val_dv(seed, ch, iu, k_half, sv_base, cell_v, sub_salt)
    c1, dv1 = _eval_v_col_val_dv(seed, ch, iu + 1, k_half, sv_base, cell_v, sub_salt)
    nu = (1.0 - wu) * (1.0 - wu) + wu * wu
    dnu_dwu = 4.0 * wu - 2.0
    inv_n = 1.0 / math.sqrt(nu)
    num = c0 + wu * (c1 - c0)
    raw = num * inv_n
    draw_dwu = ((c1 - c0) - 0.5 * num * dnu_dwu / nu) * inv_n
    draw_du = draw_dwu * dwu / cell_u
    draw_dz = (dv0 + wu * (dv1 - dv0)) * inv_n
    return raw, draw_du, draw_dz


def eval_shared_beta_scalar_grad(
    seed: int,
    k_half: int,
    theta_ref: float,
    z_um: float,
) -> tuple[float, float, float]:
    """Exact ``(beta, dbeta/dtheta, dbeta/dz)`` matching ``eval_shared_beta`` bit-for-bit."""
    _ = k_half
    u_um = theta_ref * 1200.0
    raw_c, drc_du, drc_dz = _eval_sheet_field_scalar_grad(
        seed, FieldChannel.SLOT_BOUNDARY, 0, u_um, z_um, 2400.0, 2800.0, 1
    )
    raw_f, drf_du, drf_dz = _eval_sheet_field_scalar_grad(
        seed, FieldChannel.SLOT_BOUNDARY, 0, u_um, z_um, 950.0, 1150.0, 2
    )
    arg = 0.68 * raw_c + 0.38 * raw_f
    t_val = math.tanh(arg)
    d_scale = 0.42 * (1.0 - t_val * t_val)
    darg_dth = 1200.0 * (0.68 * drc_du + 0.38 * drf_du)
    darg_dz = 0.68 * drc_dz + 0.38 * drf_dz
    return 0.42 * t_val, d_scale * darg_dth, d_scale * darg_dz


def eval_shared_beta_v5_scalar_grad(
    seed: int,
    u_um: float,
    du_dth: float,
    z_um: float,
) -> tuple[float, float, float]:
    """V5t short-Z per-wrap independent multi-scale crinkle decoupling ``(beta, db/dth, db/dz)``."""
    raw_c, drc_du, drc_dz = _eval_sheet_field_scalar_grad(
        seed, FieldChannel.SLOT_BOUNDARY, 0, u_um, z_um, 1250.0, 760.0, 11
    )
    raw_f, drf_du, drf_dz = _eval_sheet_field_scalar_grad(
        seed, FieldChannel.SLOT_BOUNDARY, 0, u_um, z_um, 640.0, 460.0, 12
    )
    raw_u, dru_du, dru_dz = _eval_sheet_field_scalar_grad(
        seed, FieldChannel.SLOT_BOUNDARY, 0, u_um, z_um, 380.0, 360.0, 13
    )
    arg = 0.52 * raw_c + 0.44 * raw_f + 0.22 * raw_u
    t_val = math.tanh(arg)
    d_scale = 0.42 * (1.0 - t_val * t_val)
    darg_dth = du_dth * (0.52 * drc_du + 0.44 * drf_du + 0.22 * dru_du)
    darg_dz = 0.52 * drc_dz + 0.44 * drf_dz + 0.22 * dru_dz
    return 0.42 * t_val, d_scale * darg_dth, d_scale * darg_dz


def eval_shared_beta_v5_grad_vec(
    seed: int,
    u_um: NDArray[np.float64],
    du_dth: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized V5 true-arc-length ``(beta, db/dtheta, db/dz)``."""
    n = u_um.size
    out_b = np.empty(n, dtype=np.float64)
    out_dp = np.empty(n, dtype=np.float64)
    out_dz = np.empty(n, dtype=np.float64)
    for i in range(n):
        b, dp, dz = eval_shared_beta_v5_scalar_grad(
            seed, float(u_um[i]), float(du_dth[i]), float(z_um[i])
        )
        out_b[i], out_dp[i], out_dz[i] = b, dp, dz
    return out_b, out_dp, out_dz


def eval_shared_beta_grad_vec(
    seed: int,
    k_half: NDArray[np.int64],
    theta_ref: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized exact ``(beta, dbeta/dtheta, dbeta/dz)`` matching ``eval_shared_beta``."""
    n = k_half.size
    out_b = np.empty(n, dtype=np.float64)
    out_dp = np.empty(n, dtype=np.float64)
    out_dz = np.empty(n, dtype=np.float64)
    for i in range(n):
        b, dp, dz = eval_shared_beta_scalar_grad(
            seed, int(k_half[i]), float(theta_ref[i]), float(z_um[i])
        )
        out_b[i], out_dp[i], out_dz[i] = b, dp, dz
    return out_b, out_dp, out_dz


# === O1' closed-form angular reparam ===


def _eval_o1p_modes_pt(
    op: O1PrimeOp,
    r_um: float,
    z_um: float,
) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float]]:
    """Evaluate 8 tensor B-spline modes ``(a, da_dr, da_dz, b, db_dr, db_dz)`` at ``(r, z)``."""
    nr_int = O1P_NR_CTRL - 3
    nz_int = O1P_NZ_CTRL - 3
    sr = max(0.0, min(float(nr_int) - 1.0e-12, (r_um / max(op.r_max_um, 1.0)) * float(nr_int)))
    sz = max(0.0, min(float(nz_int) - 1.0e-12, (z_um / max(op.height_um, 1.0)) * float(nz_int)))
    ir = int(math.floor(sr))
    iz = int(math.floor(sz))
    wr, dwr = _bspline3_basis_scalar(sr - float(ir))
    wz, dwz = _bspline3_basis_scalar(sz - float(iz))
    dr_scale = float(nr_int) / max(op.r_max_um, 1.0)
    dz_scale = float(nz_int) / max(op.height_um, 1.0)
    vals = [0.0] * 8
    d_r = [0.0] * 8
    d_z = [0.0] * 8
    for ar in range(4):
        for az in range(4):
            w_rz = wr[ar] * wz[az]
            dr_w = dwr[ar] * wz[az] * dr_scale
            dz_w = wr[ar] * dwz[az] * dz_scale
            col = op.coeffs[:, ir + ar, iz + az]
            for m in range(8):
                cv = float(col[m])
                vals[m] += w_rz * cv
                d_r[m] += dr_w * cv
                d_z[m] += dz_w * cv
    return vals[:4], d_r[:4], d_z[:4], vals[4:], d_r[4:], d_z[4:]


def eval_o1_prime_inverse_dual(
    op: O1PrimeOp,
    psi: Dual3,
    r_ref: Dual3,
    z_ref: Dual3,
) -> Dual3:
    """Closed-form O1' decode ``phi = psi + sum_{m=1..4} [a_m sin(m*psi) + b_m cos(m*psi)]``."""
    n_pts = psi.val.size
    out_v = np.empty(n_pts, dtype=np.float64)
    out_g = np.empty((n_pts, 3), dtype=np.float64)
    for idx in range(n_pts):
        pv = float(psi.val[idx])
        rv = float(r_ref.val[idx])
        zv = float(z_ref.val[idx])
        a, da_dr, da_dz, b, db_dr, db_dz = _eval_o1p_modes_pt(op, rv, zv)
        phi_v = pv
        d_dpsi = 1.0
        d_dr = 0.0
        d_dz = 0.0
        for mi in range(4):
            mf = float(mi + 1)
            sm = math.sin(mf * pv)
            cm = math.cos(mf * pv)
            phi_v += a[mi] * sm + b[mi] * cm
            d_dpsi += mf * (a[mi] * cm - b[mi] * sm)
            d_dr += da_dr[mi] * sm + db_dr[mi] * cm
            d_dz += da_dz[mi] * sm + db_dz[mi] * cm
        out_v[idx] = _wrap_2pi_strict(phi_v)
        out_g[idx] = d_dpsi * psi.grad[idx] + d_dr * r_ref.grad[idx] + d_dz * z_ref.grad[idx]
    return Dual3(val=out_v, grad=out_g)


def eval_o1_prime_forward_val(
    op: O1PrimeOp,
    phi: NDArray[np.float64],
    r_ref: NDArray[np.float64],
    z_ref: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Forward O1' map (inverts closed-form decode via 8-step Newton for builder/tests)."""
    n_pts = phi.size
    out = np.empty(n_pts, dtype=np.float64)
    for idx in range(n_pts):
        ph = float(phi[idx])
        a, _, _, b, _, _ = _eval_o1p_modes_pt(op, float(r_ref[idx]), float(z_ref[idx]))
        psi = ph
        for _ in range(14):
            f = psi - ph
            df = 1.0
            for mi in range(4):
                mf = float(mi + 1)
                sm = math.sin(mf * psi)
                cm = math.cos(mf * psi)
                f += a[mi] * sm + b[mi] * cm
                df += mf * (a[mi] * cm - b[mi] * sm)
            psi -= f / max(df, 0.05)
        out[idx] = psi
    return out


# === S-block packets, caverns & chevrons ===


def _s_bucket_slice(op: SBlockOp, phi_rad: float, z_um: float) -> tuple[int, int]:
    if op.kind.size == 0:
        return 0, 0
    phi_m = math.fmod(phi_rad, _TWO_PI)
    if phi_m < 0.0:
        phi_m += _TWO_PI
    ip = min(S_BUCKET_NPHI - 1, int(phi_m / _TWO_PI * float(S_BUCKET_NPHI)))
    iz = max(0, min(S_BUCKET_NZ - 1, int((z_um / max(op.height_um, 1.0)) * float(S_BUCKET_NZ))))
    cell = ip * S_BUCKET_NZ + iz
    return int(op.bucket_offsets[cell]), int(op.bucket_offsets[cell + 1])


def _s_elem_lam_in_support(
    op: SBlockOp,
    e: int,
    kh: int,
    kind_e: int,
    lam_probe: float,
) -> bool:
    """Return True iff ``lam_probe`` may lie inside S-op ``e`` radial support."""
    if kind_e == int(SOpKind.CHEVRON):
        return abs(lam_probe - (float(kh) + 0.5)) < float(op.kx[e, 0]) + float(op.kx[e, 1])
    nk = int(op.n_knots[e])
    lo_off = 0.04 if kind_e == int(SOpKind.CAVERN) else 0.5
    hi_off = 0.96 if kind_e == int(SOpKind.CAVERN) else 0.5
    return (float(kh) + lo_off + float(op.kx[e, 0])) < lam_probe < (
        float(kh) + hi_off + float(op.kx[e, nk - 1])
    )


def _s_elem_anchor_and_amp(
    op: SBlockOp,
    seed: int,
    e: int,
    phi_rad: float,
    z_um: float,
    lam_probe: float | None = None,
) -> tuple[float, float, float, float, float, float, int]:
    """Return ``(a_env, da_dphi, da_dz, lam_e, dlam_dphi, dlam_dz, n_shift)`` for S-op ``e``."""
    dphi = _wrap_angle_diff(phi_rad - float(op.phi_e[e]))
    dz = z_um - float(op.z_e[e])
    tp = dphi / max(float(op.dphi_e[e]), _EPS)
    tz = dz / max(float(op.dz_e[e]), _EPS)
    bp, dbp = _bump_c2(tp)
    bz, dbz = _bump_c2(tz)
    a_env = bp * bz
    if a_env <= 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    n_shift = int(round((float(op.phi_e[e]) + dphi - phi_rad) / _TWO_PI))
    kh = int(op.k_e[e]) + n_shift
    kind_e = int(op.kind[e])
    if lam_probe is not None and not _s_elem_lam_in_support(op, e, kh, kind_e, lam_probe):
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0
    da_dphi = (dbp / float(op.dphi_e[e])) * bz
    da_dz = bp * (dbz / float(op.dz_e[e]))
    if kind_e == int(SOpKind.CAVERN):
        th_b = _TWO_PI * (float(kh) + 0.5) + phi_rad
        beta, db_dth, db_dz = eval_shared_beta_scalar_grad(seed, kh + 1, th_b, z_um)
        return a_env, da_dphi, da_dz, float(kh) + 0.5 + beta, db_dth, db_dz, n_shift
    return a_env, da_dphi, da_dz, float(kh) + 0.5, 0.0, 0.0, n_shift


def _s_pl_forward_1d(
    op: SBlockOp,
    e: int,
    x: float,
    a_val: float,
    *,
    right_limit: bool,
) -> float:
    """Evaluate PL template ``D_e(x)`` (left or right limit at jump knots) for S-op ``e``."""
    nk = int(op.n_knots[e])
    kx = op.kx[e]
    dl = op.dl[e]
    dr = op.dr[e]
    if x < float(kx[0]) - 1.0e-12 or x > float(kx[nk - 1]) + 1.0e-12:
        return 0.0
    for i in range(nk):
        if abs(x - float(kx[i])) <= 1.0e-12:
            return a_val * (float(dr[i]) if right_limit else float(dl[i]))
    for i in range(nk - 1):
        x0 = float(kx[i])
        x1 = float(kx[i + 1])
        if x1 - x0 <= 1.0e-12:
            continue
        if x > x0 and x < x1:
            t = (x - x0) / (x1 - x0)
            return a_val * (float(dr[i]) + t * (float(dl[i + 1]) - float(dr[i])))
    return 0.0


def _s_kind_matches(kind_e: int, kind_filter: int) -> bool:
    if kind_filter == 0:
        return True
    if kind_filter == 1:
        return kind_e == int(SOpKind.CAVERN)
    return kind_e != int(SOpKind.CAVERN)


def eval_s_block_forward_scalar(
    op: SBlockOp,
    seed: int,
    lam_m: float,
    phi_rad: float,
    z_um: float,
    *,
    right_limit: bool = True,
    kind_filter: int = 0,
) -> float:
    """Forward map one material ``lambda_m`` through active S-block elements into ``Lambda``."""
    lo, hi = _s_bucket_slice(op, phi_rad, z_um)
    lam = lam_m
    for idx in range(lo, hi):
        e = int(op.bucket_ids[idx])
        if not _s_kind_matches(int(op.kind[e]), kind_filter):
            continue
        a_env, _, _, lam_e, _, _, _ = _s_elem_anchor_and_amp(op, seed, e, phi_rad, z_um, lam)
        if a_env <= 0.0:
            continue
        x = lam - lam_e
        if int(op.kind[e]) == int(SOpKind.CHEVRON):
            dphi = _wrap_angle_diff(phi_rad - float(op.phi_e[e]))
            r_elem = float(op.p_e_um[e]) * max(float(op.k_e[e]) + 0.5, 1.0)
            du = r_elem * dphi
            dv = z_um - float(op.z_e[e])
            ang = float(op.kink_angle_rad[e])
            t_w = (du * math.cos(ang) + dv * math.sin(ang)) / float(op.kink_lambda_um[e]) + float(
                op.kink_phase_rad[e]
            )
            zw, _ = _chevron_wave(t_w)
            w_val, _ = _pl_trap(x, float(op.kx[e, 0]), float(op.kx[e, 1]))
            lam += a_env * float(op.amp[e]) * zw * w_val
        else:
            lam += _s_pl_forward_1d(op, e, x, a_env, right_limit=right_limit)
    return lam


def _s_pl_knot_slope(
    kx: NDArray[np.float64],
    dl: NDArray[np.float64],
    dr: NDArray[np.float64],
    nk: int,
    i: int,
    right_limit: bool,
) -> float:
    if right_limit and i + 1 < nk:
        dx = float(kx[i + 1]) - float(kx[i])
        return (float(dl[i + 1]) - float(dr[i])) / dx if dx > 1.0e-12 else 0.0
    if (not right_limit) and i > 0:
        dx = float(kx[i]) - float(kx[i - 1])
        return (float(dl[i]) - float(dr[i - 1])) / dx if dx > 1.0e-12 else 0.0
    return 0.0


def _s_pl_forward_1d_grad(
    op: SBlockOp,
    e: int,
    x: float,
    *,
    right_limit: bool,
) -> tuple[float, float]:
    """Return ``(D_e(x), dD_e/dx)`` one-sided value and slope for PL S-op ``e``."""
    nk = int(op.n_knots[e])
    kx = op.kx[e]
    dl = op.dl[e]
    dr = op.dr[e]
    if x < float(kx[0]) - 1.0e-12 or x > float(kx[nk - 1]) + 1.0e-12:
        return 0.0, 0.0
    for i in range(nk):
        if abs(x - float(kx[i])) <= 1.0e-12:
            val = float(dr[i]) if right_limit else float(dl[i])
            return val, _s_pl_knot_slope(kx, dl, dr, nk, i, right_limit)
    for i in range(nk - 1):
        x0 = float(kx[i])
        x1 = float(kx[i + 1])
        if x1 - x0 > 1.0e-12 and x0 < x < x1:
            sl = (float(dl[i + 1]) - float(dr[i])) / (x1 - x0)
            return float(dr[i]) + sl * (x - x0), sl
    return 0.0, 0.0


def eval_s_block_forward_scalar_grad(
    op: SBlockOp,
    seed: int,
    lam_m: float,
    dlam_dphi: float,
    dlam_dz: float,
    phi_rad: float,
    z_um: float,
    *,
    right_limit: bool = True,
    kind_filter: int = 0,
) -> tuple[float, float, float]:
    """Forward-map ``(lam_m, dlam/dphi, dlam/dz)`` through S-block for A4 per-slot normals."""
    lo, hi = _s_bucket_slice(op, phi_rad, z_um)
    lam, lp, lz = lam_m, dlam_dphi, dlam_dz
    for idx in range(lo, hi):
        e = int(op.bucket_ids[idx])
        if not _s_kind_matches(int(op.kind[e]), kind_filter):
            continue
        a_env, da_dp, da_dz, lam_e, dle_dp, dle_dz, _ = _s_elem_anchor_and_amp(
            op, seed, e, phi_rad, z_um, lam
        )
        if a_env <= 0.0:
            continue
        x = lam - lam_e
        if int(op.kind[e]) == int(SOpKind.CHEVRON):
            dphi = _wrap_angle_diff(phi_rad - float(op.phi_e[e]))
            r_elem = float(op.p_e_um[e]) * max(float(op.k_e[e]) + 0.5, 1.0)
            ang = float(op.kink_angle_rad[e])
            inv_l = 1.0 / float(op.kink_lambda_um[e])
            ca, sa = math.cos(ang), math.sin(ang)
            t_w = (r_elem * dphi * ca + (z_um - float(op.z_e[e])) * sa) * inv_l + float(
                op.kink_phase_rad[e]
            )
            zw, dzw = _chevron_wave(t_w)
            amp_e = float(op.amp[e])
            k_amp = a_env * amp_e * zw
            dk_dp = amp_e * (da_dp * zw + a_env * dzw * (r_elem * ca * inv_l))
            dk_dz = amp_e * (da_dz * zw + a_env * dzw * (sa * inv_l))
            w_val, w_sl = _pl_trap(x, float(op.kx[e, 0]), float(op.kx[e, 1]))
            lam += k_amp * w_val
            lp += dk_dp * w_val + k_amp * w_sl * (lp - dle_dp)
            lz += dk_dz * w_val + k_amp * w_sl * (lz - dle_dz)
        else:
            d_val, sl = _s_pl_forward_1d_grad(op, e, x, right_limit=right_limit)
            lam += a_env * d_val
            lp += da_dp * d_val + a_env * sl * (lp - dle_dp)
            lz += da_dz * d_val + a_env * sl * (lz - dle_dz)
    return lam, lp, lz


def eval_s_block_forward_val_grad(
    op: SBlockOp,
    seed: int,
    lam_m: NDArray[np.float64],
    dlam_dphi: NDArray[np.float64],
    dlam_dz: NDArray[np.float64],
    phi_rad: NDArray[np.float64],
    z_um: NDArray[np.float64],
    *,
    right_limit: bool = True,
    kind_filter: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized forward S-block map returning ``(Lambda, dLambda/dphi, dLambda/dz)``."""
    if op.kind.size == 0:
        return lam_m.copy(), dlam_dphi.copy(), dlam_dz.copy()
    n = lam_m.size
    out_v = np.empty(n, dtype=np.float64)
    out_p = np.empty(n, dtype=np.float64)
    out_z = np.empty(n, dtype=np.float64)
    for i in range(n):
        v, gp, gz = eval_s_block_forward_scalar_grad(
            op,
            seed,
            float(lam_m[i]),
            float(dlam_dphi[i]),
            float(dlam_dz[i]),
            float(phi_rad[i]),
            float(z_um[i]),
            right_limit=right_limit,
            kind_filter=kind_filter,
        )
        out_v[i], out_p[i], out_z[i] = v, gp, gz
    return out_v, out_p, out_z


def eval_s_block_forward_val(
    op: SBlockOp,
    seed: int,
    lam_m: NDArray[np.float64],
    phi_rad: NDArray[np.float64],
    z_um: NDArray[np.float64],
    *,
    right_limit: bool = True,
    kind_filter: int = 0,
) -> NDArray[np.float64]:
    """Vectorized forward S-block map ``Lambda = S(lambda_m; phi, z)``."""
    if op.kind.size == 0:
        return lam_m.copy()
    out = np.empty_like(lam_m)
    for i in range(lam_m.size):
        out[i] = eval_s_block_forward_scalar(
            op,
            seed,
            float(lam_m[i]),
            float(phi_rad[i]),
            float(z_um[i]),
            right_limit=right_limit,
            kind_filter=kind_filter,
        )
    return out


def _s_invert_pl_elem(
    op: SBlockOp,
    e: int,
    y: float,
    a_env: float,
) -> tuple[float, float, float, bool, float]:
    """Invert PL element ``y = x + a*D_e(x)``, returning ``(x, D_val, slope, in_cav, xi)``."""
    nk = int(op.n_knots[e])
    kx = op.kx[e]
    dl = op.dl[e]
    dr = op.dr[e]
    if y <= float(kx[0]) or y >= float(kx[nk - 1]):
        return y, 0.0, 0.0, False, 0.0
    for i in range(nk):
        xi_k = float(kx[i])
        y_l = xi_k + a_env * float(dl[i])
        y_r = xi_k + a_env * float(dr[i])
        if y_r > y_l + 1.0e-12 and y_l <= y <= y_r:
            xi_frac = (y - y_l) / (y_r - y_l)
            return xi_k, float(dl[i]) + xi_frac * (float(dr[i]) - float(dl[i])), 0.0, True, xi_frac
        if i + 1 < nk:
            xn = float(kx[i + 1])
            if xn - xi_k <= 1.0e-12:
                continue
            yn_l = xn + a_env * float(dl[i + 1])
            if y_r <= y <= yn_l:
                slope = (float(dl[i + 1]) - float(dr[i])) / (xn - xi_k)
                denom = 1.0 + a_env * slope
                x = xi_k + (y - y_r) / denom
                d_val = float(dr[i]) + slope * (x - xi_k)
                return x, d_val, slope, False, 0.0
    return y, 0.0, 0.0, False, 0.0


def _s_invert_chevron_pt(
    op: SBlockOp,
    e: int,
    lam: float,
    g_lam: NDArray[np.float64],
    phi_v: float,
    g_phi: NDArray[np.float64],
    z_v: float,
    g_z: NDArray[np.float64],
    a_env: float,
    da_dphi: float,
    da_dz: float,
    lam_e: float,
) -> tuple[float, NDArray[np.float64], bool]:
    """Invert one chevron S-element with exact Dual3 gradient."""
    dphi = _wrap_angle_diff(phi_v - float(op.phi_e[e]))
    r_elem = float(op.p_e_um[e]) * max(float(op.k_e[e]) + 0.5, 1.0)
    du = r_elem * dphi
    dv = z_v - float(op.z_e[e])
    ang = float(op.kink_angle_rad[e])
    ca, sa = math.cos(ang), math.sin(ang)
    inv_lk = 1.0 / float(op.kink_lambda_um[e])
    t_w = (du * ca + dv * sa) * inv_lk + float(op.kink_phase_rad[e])
    zw, dzw_dt = _chevron_wave(t_w)
    amp_e = float(op.amp[e])
    k_amp = a_env * amp_e * zw
    hw = float(op.kx[e, 0])
    rw = float(op.kx[e, 1])
    x, d_y_dx = _pl_trap_inv(lam - lam_e, k_amp, hw, rw)
    w_val, _ = _pl_trap(x, hw, rw)
    dt_dphi = r_elem * ca * inv_lk
    dt_dz = sa * inv_lk
    dk_dphi = amp_e * (da_dphi * zw + a_env * dzw_dt * dt_dphi)
    dk_dz = amp_e * (da_dz * zw + a_env * dzw_dt * dt_dz)
    inv_s = 1.0 / d_y_dx
    new_g = (g_lam - w_val * (dk_dphi * g_phi + dk_dz * g_z)) * inv_s
    is_kink = (w_val >= 0.5) and (a_env >= 0.25)
    return lam_e + x, new_g, is_kink


def _s_invert_point(
    op: SBlockOp,
    seed: int,
    lv: float,
    lg: NDArray[np.float64],
    pv: float,
    gp: NDArray[np.float64],
    zv: float,
    gz: NDArray[np.float64],
    kind_filter: int = 0,
) -> tuple[float, NDArray[np.float64], int, int, int, float, bool]:
    """Invert all bucketed S-block elements at a single point in reverse order."""
    lo, hi = _s_bucket_slice(op, pv, zv)
    cav_id, cav_fl, cav_rf = -1, -1, -1
    cav_xi = 0.0
    is_kink = False
    for idx in range(hi - 1, lo - 1, -1):
        e = int(op.bucket_ids[idx])
        if not _s_kind_matches(int(op.kind[e]), kind_filter):
            continue
        a_env, da_dp, da_dz, lam_e, dl_dp, dl_dz, n_sh = _s_elem_anchor_and_amp(
            op, seed, e, pv, zv, lv
        )
        if a_env <= 0.0:
            continue
        if int(op.kind[e]) == int(SOpKind.CHEVRON):
            lv, lg, hit_k = _s_invert_chevron_pt(
                op, e, lv, lg, pv, gp, zv, gz, a_env, da_dp, da_dz, lam_e
            )
            is_kink = is_kink or hit_k
            continue
        x, d_val, slope, in_c, xi_f = _s_invert_pl_elem(op, e, lv - lam_e, a_env)
        if in_c:
            cav_id = e
            cav_fl = int(op.k_e[e]) + n_sh
            cav_rf = cav_fl + 1
            cav_xi = xi_f
            lv = lam_e + x
            break
        inv_d = 1.0 / (1.0 + a_env * slope)
        g_a = da_dp * gp + da_dz * gz
        g_le = dl_dp * gp + dl_dz * gz
        lg = (lg - d_val * g_a + (a_env * slope) * g_le) * inv_d
        lv = lam_e + x
    return lv, lg, cav_id, cav_fl, cav_rf, cav_xi, is_kink


def eval_s_block_inverse_dual(
    op: SBlockOp,
    seed: int,
    lam_in: Dual3,
    phi_ref: Dual3,
    z_ref: Dual3,
    *,
    kind_filter: int = 0,
) -> SBlockInverseResult:
    """Exact closed-form reverse S-block inversion with Dual3 gradients and cavern metadata."""
    n_pts = lam_in.val.size
    cav_id = np.full(n_pts, -1, dtype=np.int32)
    cav_fl = np.full(n_pts, -1, dtype=np.int32)
    cav_rf = np.full(n_pts, -1, dtype=np.int32)
    cav_xi = np.zeros(n_pts, dtype=np.float64)
    kink_m = np.zeros(n_pts, dtype=np.bool_)
    if op.kind.size == 0 or n_pts == 0:
        return SBlockInverseResult(lam_in, cav_id, cav_fl, cav_rf, cav_xi, kink_m)

    lam_v = lam_in.val.copy()
    lam_g = lam_in.grad.copy()
    for i in range(n_pts):
        lv, lg, cid, cfl, crf, cxi, is_k = _s_invert_point(
            op,
            seed,
            float(lam_v[i]),
            lam_g[i].copy(),
            float(phi_ref.val[i]),
            phi_ref.grad[i],
            float(z_ref.val[i]),
            z_ref.grad[i],
            kind_filter=kind_filter,
        )
        lam_v[i] = lv
        lam_g[i] = lg
        cav_id[i] = np.int32(cid)
        cav_fl[i] = np.int32(cfl)
        cav_rf[i] = np.int32(crf)
        cav_xi[i] = cxi
        kink_m[i] = is_k
    return SBlockInverseResult(Dual3(lam_v, lam_g), cav_id, cav_fl, cav_rf, cav_xi, kink_m)


# === H-block shear-sandwich folds ===


def _h_step1_amp(y: float, half_y: float, ramp_y: float, amp_a: float) -> tuple[float, float]:
    """Smooth antisymmetric S-fold profile ``A(y)`` and derivative ``dA/dy``."""
    span = half_y + ramp_y
    if abs(y) >= span:
        return 0.0, 0.0
    u = y / span
    b_v, db_du = _bump_c2(u)
    s_arg = math.pi * (y / max(half_y, 1.0))
    # Smooth odd fold wave inside compact C2 envelope
    sv = math.sin(s_arg)
    cv = math.cos(s_arg)
    val = amp_a * sv * b_v
    deriv = amp_a * ((math.pi / max(half_y, 1.0)) * cv * b_v + sv * (db_du / span))
    return val, deriv


def _h_step2_c(x1: float, half_lam: float) -> tuple[float, float]:
    """Smooth bounded shear drive ``c(x1) = half_lam * tanh(x1 / half_lam)`` and ``dc/dx1``."""
    hl = max(half_lam, 0.25)
    th = math.tanh(x1 / hl)
    return hl * th, 1.0 - th * th


def eval_h_block_forward_val(
    op: HBlockOp,
    lam: NDArray[np.float64],
    phi: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Forward H-block shear-sandwich composition (exact ``det J = 1``, zero branch-cut seam)."""
    n_h = op.axis.size
    if n_h == 0 or lam.size == 0:
        return lam.copy(), phi.copy(), z_um.copy()
    lo = lam.copy()
    po = phi.copy()
    zo = z_um.copy()
    for i in range(lam.size):
        lv, pv, zv = float(lo[i]), _wrap_2pi_strict(float(po[i])), float(zo[i])
        for h in range(n_h):
            is_z = int(op.axis[h]) == int(HOpAxis.Z_AXIAL)
            ph0 = float(op.phi_h[h])
            dphi = _wrap_angle_diff(pv - ph0)
            other_t = (
                dphi / float(op.half_other[h])
                if is_z
                else (zv - float(op.z_h[h])) / float(op.half_other[h])
            )
            env_o, _ = _bump_c2(other_t)
            if env_o <= 0.0:
                continue
            phi_cont = ph0 + dphi
            n_in = round((phi_cont - pv) / _TWO_PI)
            lv_cont = lv - float(n_in)
            rh = float(op.r_h_um[h])
            y = (zv - float(op.z_h[h])) if is_z else rh * dphi
            x = lv_cont - float(op.lam_h[h])
            hl, rl = float(op.half_lam[h]), float(op.ramp_lam[h])
            hy, ry = float(op.half_y_um[h]), float(op.ramp_y_um[h])
            a_v, _ = _h_step1_amp(y, hy, ry, float(op.amp_a_lam[h]))
            w_x, _ = _pl_trap(x, hl, rl)
            x1 = x + (a_v * env_o) * w_x
            c_v, _ = _h_step2_c(x1, hl)
            e_y, _ = _pl_trap(y, hy, ry)
            y2 = y + (float(op.gamma_b[h]) * float(op.p_h_um[h]) * c_v * env_o) * e_y
            lv_new = float(op.lam_h[h]) + x1
            if is_z:
                lv = lv_new + float(n_in)
                zv = float(op.z_h[h]) + y2
            else:
                lv, pv = _canon_spiral_lam_phi(lv_new, ph0 + y2 / rh)
        lo[i], po[i], zo[i] = lv, pv, zv
    return lo, po, zo


def _h_invert_one_pt(
    op: HBlockOp,
    h: int,
    lv: float,
    lg: NDArray[np.float64],
    pv: float,
    pg: NDArray[np.float64],
    zv: float,
    zg: NDArray[np.float64],
) -> tuple[
    float, NDArray[np.float64], float, NDArray[np.float64], float, NDArray[np.float64], bool
]:
    """Closed-form inverse of one H-op shear sandwich with exact Dual3 gradients."""
    is_z = int(op.axis[h]) == int(HOpAxis.Z_AXIAL)
    ho = float(op.half_other[h])
    ph0 = float(op.phi_h[h])
    dphi = _wrap_angle_diff(pv - ph0)
    other_d = dphi if is_z else (zv - float(op.z_h[h]))
    env_o, denv_dt = _bump_c2(other_d / ho)
    if env_o <= 0.0:
        return lv, lg, pv, pg, zv, zg, False
    g_other = pg if is_z else zg
    g_env = (denv_dt / ho) * g_other

    phi_cont = ph0 + dphi
    n_in = round((phi_cont - pv) / _TWO_PI)
    lv_cont = lv - float(n_in)
    rh = float(op.r_h_um[h])
    x1 = lv_cont - float(op.lam_h[h])
    y2 = (zv - float(op.z_h[h])) if is_z else rh * dphi
    g_y2 = zg if is_z else (rh * pg)
    hl, rl = float(op.half_lam[h]), float(op.ramp_lam[h])
    hy, ry = float(op.half_y_um[h]), float(op.ramp_y_um[h])

    # Inverse Step 2: y2 = y + K2(x1, other) * e(y)
    gp_sc = float(op.gamma_b[h]) * float(op.p_h_um[h])
    c_v, dc_dx1 = _h_step2_c(x1, hl)
    k2 = gp_sc * c_v * env_o
    y, dy2_dy = _pl_trap_inv(y2, k2, hy, ry)
    e_y, _ = _pl_trap(y, hy, ry)
    g_k2 = gp_sc * (dc_dx1 * env_o * lg + c_v * g_env)
    g_y = (g_y2 - e_y * g_k2) / dy2_dy

    # Inverse Step 1: x1 = x + K1(y, other) * w(x)
    a_v, da_dy = _h_step1_amp(y, hy, ry, float(op.amp_a_lam[h]))
    k1 = a_v * env_o
    x, dx1_dx = _pl_trap_inv(x1, k1, hl, rl)
    w_x, _ = _pl_trap(x, hl, rl)
    g_k1 = da_dy * env_o * g_y + a_v * g_env
    g_x = (lg - w_x * g_k1) / dx1_dx

    # Hairpin / hinge indicator: turning condition |1 + gamma * p_h * dA/dy * env^2| < 0.35
    turn = 1.0 + gp_sc * da_dy * env_o * env_o
    is_hinge = (w_x >= 0.5) and (e_y >= 0.5) and (abs(turn) < 0.35)

    nlv_cont = float(op.lam_h[h]) + x
    if is_z:
        return nlv_cont + float(n_in), g_x, pv, pg, float(op.z_h[h]) + y, g_y, is_hinge
    nlv, npv = _canon_spiral_lam_phi(nlv_cont, ph0 + y / rh)
    return nlv, g_x, npv, g_y / rh, zv, zg, is_hinge


def eval_h_block_inverse_dual(
    op: HBlockOp,
    lam: Dual3,
    phi: Dual3,
    z_um: Dual3,
) -> HBlockInverseResult:
    """Closed-form reverse H-block inversion with exact Dual3 Jacobians."""
    n_pts = lam.val.size
    h_mask = np.zeros(n_pts, dtype=np.bool_)
    if op.axis.size == 0 or n_pts == 0:
        return HBlockInverseResult(lam, phi, z_um, h_mask)
    lv_a, lg_a = lam.val.copy(), lam.grad.copy()
    pv_a, pg_a = phi.val.copy(), phi.grad.copy()
    zv_a, zg_a = z_um.val.copy(), z_um.grad.copy()
    for i in range(n_pts):
        lv, lg = float(lv_a[i]), lg_a[i]
        pv, pg = float(pv_a[i]), pg_a[i]
        zv, zg = float(zv_a[i]), zg_a[i]
        for h in range(op.axis.size - 1, -1, -1):
            lv, lg, pv, pg, zv, zg, is_hg = _h_invert_one_pt(op, h, lv, lg, pv, pg, zv, zg)
            if is_hg:
                h_mask[i] = True
        lv_a[i], lg_a[i] = lv, lg
        pv_a[i], pg_a[i] = pv, pg
        zv_a[i], zg_a[i] = zv, zg
    return HBlockInverseResult(Dual3(lv_a, lg_a), Dual3(pv_a, pg_a), Dual3(zv_a, zg_a), h_mask)


# === Stripping & tears ===


def eval_stripping_grids(
    op: StrippingOp,
    phi_rad: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bilinearly interpolate ``(q_strip, r_core)`` on periodic ``phi`` and clamped ``z``."""
    nz, nphi = op.q_strip_grid.shape
    phi_m = np.mod(phi_rad, _TWO_PI)
    sp = (phi_m / _TWO_PI) * float(nphi)
    ip0 = np.floor(sp).astype(np.int64) % nphi
    ip1 = (ip0 + 1) % nphi
    fp = sp - np.floor(sp)

    sz = np.clip((z_um / max(op.height_um, 1.0)) * float(nz - 1), 0.0, float(nz - 1) - 1.0e-12)
    iz0 = np.floor(sz).astype(np.int64)
    iz1 = np.minimum(nz - 1, iz0 + 1)
    fz = sz - iz0.astype(np.float64)

    def _interp(grid: NDArray[np.float64]) -> NDArray[np.float64]:
        v00 = grid[iz0, ip0]
        v01 = grid[iz0, ip1]
        v10 = grid[iz1, ip0]
        v11 = grid[iz1, ip1]
        return (1.0 - fz) * (v00 + fp * (v01 - v00)) + fz * (v10 + fp * (v11 - v10))

    return _interp(op.q_strip_grid), _interp(op.r_core_grid)


# === T-stage axial material length ledger ===


def _t_g_and_dg(beta: float, k: float) -> tuple[float, float]:
    """Evaluate ``g(beta; k) = 0.5*(beta*sqrt(1+(k*beta)^2) + asinh(k*beta)/k) - beta`` & dg/dk."""
    kb = k * beta
    if kb < 1.0e-4:
        b3 = beta * beta * beta
        k2 = k * k
        b5 = b3 * beta * beta
        return (k2 * b3) / 6.0 - (k2 * k2 * b5) / 40.0, (k * b3) / 3.0 - (k * k2 * b5) / 10.0
    rt = math.sqrt(1.0 + kb * kb)
    ash = math.asinh(kb) / k
    g_val = 0.5 * (beta * rt + ash) - beta
    dg_dk = (0.5 / k) * (beta * rt - ash)
    return g_val, dg_dk


def t_trap_integral(
    z: float,
    z_e: float,
    h_e: float,
    r_e: float,
    k: float,
) -> tuple[float, float, float]:
    """Exact integral ``D_e(z) = int_{-inf}^z (sqrt(1 + k^2 a(s)^2) - 1) ds`` & (dD/dz, dD/dk)."""
    if k <= 0.0:
        return 0.0, 0.0, 0.0
    z1 = z_e - h_e - r_e
    if z <= z1:
        return 0.0, 0.0, 0.0
    z2 = z_e - h_e
    z3 = z_e + h_e
    z4 = z_e + h_e + r_e
    if z < z2:
        beta = (z - z1) / r_e
        g_v, dg_k = _t_g_and_dg(beta, k)
        kb = k * beta
        return r_e * g_v, math.sqrt(1.0 + kb * kb) - 1.0, r_e * dg_k
    g1, dg1 = _t_g_and_dg(1.0, k)
    rt1 = math.sqrt(1.0 + k * k)
    s1 = rt1 - 1.0
    ds1 = k / rt1
    if z <= z3:
        dz_p = z - z2
        return r_e * g1 + dz_p * s1, s1, r_e * dg1 + dz_p * ds1
    d_tot = 2.0 * r_e * g1 + 2.0 * h_e * s1
    dd_tot = 2.0 * r_e * dg1 + 2.0 * h_e * ds1
    if z < z4:
        bp = (z4 - z) / r_e
        gp, dgp = _t_g_and_dg(bp, k)
        kb = k * bp
        return d_tot - r_e * gp, math.sqrt(1.0 + kb * kb) - 1.0, dd_tot - r_e * dgp
    return d_tot, 0.0, dd_tot


def _t_stage_eval_b_block_pt(
    t_op: TStageOp,
    b_op: BBlockOp,
    lam_m: float,
    phi_m: float,
    z_c: float,
) -> tuple[float, float, float, float]:
    v_val, dv_dz, dv_dl, dv_dp = z_c, 1.0, 0.0, 0.0
    z0 = t_op.z_anchor_um
    slope_fac = 1.85 * (1.0 - b_op.b_ref / 3.0)
    for e in range(b_op.k_e.size):
        sa = abs(math.sin(float(b_op.psi_e_rad[e])))
        if sa <= 0.35:
            continue
        dphi = _wrap_angle_diff(phi_m - float(b_op.phi_e[e]))
        inv_dp = 1.0 / max(float(b_op.dphi_e[e]), _EPS)
        b_p, db_t = _bump_c2(dphi * inv_dp)
        if b_p <= 0.0:
            continue
        n_sh = round((float(b_op.phi_e[e]) + dphi - phi_m) / _TWO_PI)
        lam_e = float(int(b_op.k_e[e]) + n_sh) + 0.5
        w_l, dw_l = _pl_trap(lam_m - lam_e, float(b_op.half_h[e]), float(b_op.ramp_r[e]))
        if w_l <= 0.0:
            continue
        c_e = (
            slope_fac
            * float(b_op.p_e_um[e])
            * abs(float(b_op.amp_a[e]))
            * sa
            / max(float(b_op.lam_e_um[e]), 1.0)
        )
        k_e = c_e * w_l * b_p
        dz_e = float(b_op.dz_e[e])
        h_e, r_e = 0.60 * dz_e, 0.40 * dz_e
        z_e = float(b_op.z_e[e])
        d_z, dd_dz, dd_dk_z = t_trap_integral(z_c, z_e, h_e, r_e, k_e)
        d_0, _, dd_dk_0 = t_trap_integral(z0, z_e, h_e, r_e, k_e)
        v_val += d_z - d_0
        dv_dz += dd_dz
        ddk = dd_dk_z - dd_dk_0
        dv_dl += ddk * (c_e * dw_l * b_p)
        dv_dp += ddk * (c_e * w_l * db_t * inv_dp)
    return v_val, dv_dz, dv_dl, dv_dp


def _t_stage_eval_pt(
    t_op: TStageOp,
    s_op: SBlockOp,
    lam_m: float,
    phi_m: float,
    z_c: float,
    b_op: BBlockOp | None = None,
) -> tuple[float, float, float, float]:
    """Evaluate ``(v, dv/dz_c, dv/dlam_m, dv/dphi_m)`` across B-block (or legacy S-chevron)."""
    if b_op is not None and b_op.k_e.size > 0:
        return _t_stage_eval_b_block_pt(t_op, b_op, lam_m, phi_m, z_c)
    v_val, dv_dz, dv_dl, dv_dp = z_c, 1.0, 0.0, 0.0
    z0 = t_op.z_anchor_um
    n_s = s_op.kind.size
    for e in range(n_s):
        if int(s_op.kind[e]) != int(SOpKind.CHEVRON):
            continue
        sa = abs(math.sin(float(s_op.kink_angle_rad[e])))
        if sa <= 0.5:
            continue
        dphi = _wrap_angle_diff(phi_m - float(s_op.phi_e[e]))
        inv_dp = 1.0 / max(float(s_op.dphi_e[e]), _EPS)
        b_p, db_t = _bump_c2(dphi * inv_dp)
        if b_p <= 0.0:
            continue
        n_sh = round((float(s_op.phi_e[e]) + dphi - phi_m) / _TWO_PI)
        lam_e = float(int(s_op.k_e[e]) + n_sh) + 0.5
        w_l, dw_l = _pl_trap(lam_m - lam_e, float(s_op.kx[e, 0]), float(s_op.kx[e, 1]))
        if w_l <= 0.0:
            continue
        c_e = (
            4.0
            * float(s_op.p_e_um[e])
            * abs(float(s_op.amp[e]))
            * sa
            / max(float(s_op.kink_lambda_um[e]), 1.0)
        )
        k_e = c_e * w_l * b_p
        dz_e = float(s_op.dz_e[e])
        h_e = 0.60 * dz_e
        r_e = 0.40 * dz_e
        z_e = float(s_op.z_e[e])
        d_z, dd_dz, dd_dk_z = t_trap_integral(z_c, z_e, h_e, r_e, k_e)
        d_0, _, dd_dk_0 = t_trap_integral(z0, z_e, h_e, r_e, k_e)
        v_val += d_z - d_0
        dv_dz += dd_dz
        ddk = dd_dk_z - dd_dk_0
        dv_dl += ddk * (c_e * dw_l * b_p)
        dv_dp += ddk * (c_e * w_l * db_t * inv_dp)
    return v_val, dv_dz, dv_dl, dv_dp


def eval_t_stage_decode_dual(
    t_op: TStageOp,
    s_op: SBlockOp,
    lam_m: Dual3,
    phi_m: Dual3,
    z_c: Dual3,
    *,
    b_op: BBlockOp | None = None,
) -> Dual3:
    """Closed-form T-stage decode ``v = z_c + sum [D_e(z_c) - D_e(z_0)]`` with exact ``Dual3``."""
    has_src = (b_op is not None and b_op.k_e.size > 0) or (s_op.kind.size > 0)
    if (not t_op.enabled) or (not has_src) or (z_c.val.size == 0):
        return z_c
    n_pts = z_c.val.size
    vv = np.empty(n_pts, dtype=np.float64)
    vg = np.empty((n_pts, 3), dtype=np.float64)
    for i in range(n_pts):
        v_i, dz_i, dl_i, dp_i = _t_stage_eval_pt(
            t_op, s_op, float(lam_m.val[i]), float(phi_m.val[i]), float(z_c.val[i]), b_op
        )
        vv[i] = v_i
        vg[i] = dz_i * z_c.grad[i] + dl_i * lam_m.grad[i] + dp_i * phi_m.grad[i]
    return Dual3(val=vv, grad=vg)


def eval_t_stage_forward_val(
    t_op: TStageOp,
    s_op: SBlockOp,
    lam_m: NDArray[np.float64],
    phi_m: NDArray[np.float64],
    v_um: NDArray[np.float64],
    *,
    b_op: BBlockOp | None = None,
) -> NDArray[np.float64]:
    """Invert ``v(z_c) = v_um`` to obtain crinkled height ``z_c`` via bracketed Newton."""
    has_src = (b_op is not None and b_op.k_e.size > 0) or (s_op.kind.size > 0)
    if (not t_op.enabled) or (not has_src) or (v_um.size == 0):
        return v_um.copy()
    out = np.empty_like(v_um)
    for i in range(v_um.size):
        lm = float(lam_m[i])
        pm = _wrap_2pi_strict(float(phi_m[i]))
        vt = float(v_um[i])
        zc = vt
        for _ in range(14):
            v_cur, dv_dz, _, _ = _t_stage_eval_pt(t_op, s_op, lm, pm, zc, b_op)
            res = v_cur - vt
            if abs(res) <= 1.0e-14:
                break
            zc -= res / max(dv_dz, 1.0)
        out[i] = zc
    return out


def eval_t_stage_ends(
    t_op: TStageOp,
    lam_m: NDArray[np.float64],
    phi_m: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bilinearly interpolate ragged material ends ``(v_lo, v_hi)`` on ``(lam_m, phi_m)``."""
    nl, nphi = t_op.v_lo_grid.shape
    phi_w = np.mod(phi_m, _TWO_PI)
    sp = (phi_w / _TWO_PI) * float(nphi)
    ip0 = np.floor(sp).astype(np.int64) % nphi
    ip1 = (ip0 + 1) % nphi
    fp = sp - np.floor(sp)

    sl = np.clip((lam_m / max(t_op.n_turns, 1.0)) * float(nl - 1), 0.0, float(nl - 1) - 1.0e-12)
    il0 = np.floor(sl).astype(np.int64)
    il1 = np.minimum(nl - 1, il0 + 1)
    fl = sl - il0.astype(np.float64)

    def _interp(grid: NDArray[np.float64]) -> NDArray[np.float64]:
        v00 = grid[il0, ip0]
        v01 = grid[il0, ip1]
        v10 = grid[il1, ip0]
        v11 = grid[il1, ip1]
        return (1.0 - fl) * (v00 + fp * (v01 - v00)) + fl * (v10 + fp * (v11 - v10))

    return _interp(t_op.v_lo_grid), _interp(t_op.v_hi_grid)
