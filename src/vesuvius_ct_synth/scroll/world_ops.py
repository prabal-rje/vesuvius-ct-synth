"""World-space V2 destruction operators: rigid anvils (A-block) and stepped faults (F-block).

Implements:
- ``ABlockOp``: directional rigid-anvil pushes ``s' = s + P(u1, u2) * phi_L(s)`` with rounded
  rectangular footprints (tip radius 0.3..1.0 mm), strictly positive Jacobian
  ``det J = 1 + P * phi'_L >= 0.175 > 0``, and 4-step exact Newton inverse. Generates 4-anvil
  X-pinch cloverleafs, re-entrant omega fjords, and macro Z-wedge side-cut notches.
- ``FBlockOp``: ordered curvilinear ramp-and-flat stepped faults using the exact closed-form
  quadratic ``unopen()`` opening inverse plus finite-support tangential slip on the upper bank.
  Zero double-mapping, O(K) reverse pass transporting earlier cracks through later faults, and
  exact ``fault_side_mask`` / ``fault_cover_mask`` ground truth.

Mirrors ``src/vesuvius_synth/native/scroll_ops.h`` bit-for-bit.

File map:
- Smoothstep & rounded-box SDF helpers: C1 sstep, T(u), anvil decay phi_L, fault surface R.
- A-block rigid anvils: forward map and exact Dual3 Newton inverse.
- F-block stepped faults: closed-form unopen(), forward map, and O(K) Dual3 inverse.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import (
    F_RIPPLE_OCTAVES,
    R_Z_BINS,
    ABlockOp,
    Dual3,
    FBlockOp,
    KBlockOp,
    PocketBlockOp,
    RBlockOp,
)
from vesuvius_ct_synth.scroll.v3_buckling import eval_fbm_2d_6oct_scalar
from vesuvius_ct_synth.stateless_fields import FieldChannel

# === Smoothstep & rounded-box SDF helpers ===

_EPS: Final[float] = 1.0e-12
_NEWTON_ITERS: Final[int] = 12
_RIPPLE_COS: Final[tuple[float, float, float]] = (1.0, 0.5, -0.5)
_RIPPLE_SIN: Final[tuple[float, float, float]] = (0.0, 0.8660254037844386, 0.8660254037844386)


@dataclass(frozen=True, slots=True)
class KBlockInverseResult:
    """Exact reverse-pass K-block coordinates and fold band/side bitmasks."""

    qx: Dual3
    qy: Dual3
    qz: Dual3
    band_mask: NDArray[np.uint16]
    side_mask: NDArray[np.uint16]


@dataclass(frozen=True, slots=True)
class FBlockInverseResult:
    """Exact reverse-pass F-block coordinates, crack mask, and per-fault bitmasks."""

    qx: Dual3
    qy: Dual3
    qz: Dual3
    in_fault_gap: NDArray[np.bool_]
    fault_side_mask: NDArray[np.uint16]
    fault_cover_mask: NDArray[np.uint16]
    fault_dist_um: NDArray[np.float64]
    fault_slip_um: NDArray[np.float64]


def _sstep(sig: float) -> tuple[float, float]:
    if sig <= 0.0:
        return 0.0, 0.0
    if sig >= 1.0:
        return 1.0, 0.0
    return sig * sig * (3.0 - 2.0 * sig), 6.0 * sig * (1.0 - sig)


def _t_bump(u: float) -> tuple[float, float]:
    """Compact C1 bump ``T(u) = (1 - u^2)^2`` for ``|u| < 1``, returning ``(val, dT/du)``."""
    if abs(u) >= 1.0:
        return 0.0, 0.0
    om = 1.0 - u * u
    return om * om, -4.0 * u * om


def _phi_l(s: float, reach_l: float) -> tuple[float, float]:
    """Anvil depth decay ``phi_L(s)`` in ``[0, 1]`` and ``dphi/ds <= 0``."""
    if s <= 0.0:
        return 1.0, 0.0
    if s >= reach_l:
        return 0.0, 0.0
    sig = s / reach_l
    ss, dss = _sstep(sig)
    return 1.0 - ss, -dss / reach_l


def _rounded_box_sdf(
    u1: float, u2: float, hw1: float, hw2: float, cr: float
) -> tuple[float, float, float]:
    """Exact C1 signed distance to a rounded rectangle and ``(drho/du1, drho/du2)``."""
    # Shrink inner core box by corner radius cr
    bx = max(1.0, hw1 - cr)
    by = max(1.0, hw2 - cr)
    ax, ay = abs(u1), abs(u2)
    qx, qy = ax - bx, ay - by
    sx = 1.0 if u1 >= 0.0 else -1.0
    sy = 1.0 if u2 >= 0.0 else -1.0
    if qx > 0.0 and qy > 0.0:
        d = math.hypot(qx, qy)
        return d - cr, sx * (qx / d), sy * (qy / d)
    if qx >= qy:
        return qx - cr, sx, 0.0
    return qy - cr, 0.0, sy


def _anvil_profile_p(
    op: ABlockOp,
    a: int,
    u1: float,
    u2: float,
) -> tuple[float, float, float]:
    """Indent depth ``P(u1, u2)`` in ``[0, D]`` and ``(dP/du1, dP/du2)``."""
    cr = float(op.corner_r_um[a])
    rho, dr_du1, dr_du2 = _rounded_box_sdf(
        u1, u2, float(op.half_w1_um[a]), float(op.half_w2_um[a]), cr
    )
    sig = (rho + cr) / (2.0 * cr)
    if sig >= 1.0:
        return 0.0, 0.0, 0.0
    d_max = float(op.depth_d_um[a])
    if sig <= 0.0:
        return d_max, 0.0, 0.0
    ss, dss = _sstep(sig)
    dp_drho = -d_max * dss / (2.0 * cr)
    return d_max * (1.0 - ss), dp_drho * dr_du1, dp_drho * dr_du2


# === A-block rigid anvils ===


def eval_a_block_forward_val(
    op: ABlockOp,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Forward composition of directional rigid-anvil pushes ``s' = s + P(u1, u2) * phi_L(s)``."""
    n_a = op.depth_d_um.size
    if n_a == 0 or x.size == 0:
        return x.copy(), y.copy(), z.copy()
    qx, qy, qz = x.copy(), y.copy(), z.copy()
    for i in range(x.size):
        xv, yv, zv = float(qx[i]), float(qy[i]), float(qz[i])
        for a in range(n_a):
            dx = xv - float(op.origin_xyz[a, 0])
            dy = yv - float(op.origin_xyz[a, 1])
            dz = zv - float(op.origin_xyz[a, 2])
            u1 = (
                dx * float(op.t1_xyz[a, 0])
                + dy * float(op.t1_xyz[a, 1])
                + dz * float(op.t1_xyz[a, 2])
            )
            u2 = (
                dx * float(op.t2_xyz[a, 0])
                + dy * float(op.t2_xyz[a, 1])
                + dz * float(op.t2_xyz[a, 2])
            )
            p_val, _, _ = _anvil_profile_p(op, a, u1, u2)
            if p_val <= 0.0:
                continue
            d0, d1, d2 = float(op.dir_xyz[a, 0]), float(op.dir_xyz[a, 1]), float(op.dir_xyz[a, 2])
            s = dx * d0 + dy * d1 + dz * d2
            ph, _ = _phi_l(s, float(op.reach_l_um[a]))
            shift = p_val * ph
            xv += shift * d0
            yv += shift * d1
            zv += shift * d2
        qx[i], qy[i], qz[i] = xv, yv, zv
    return qx, qy, qz


def eval_a_block_inverse_dual(
    op: ABlockOp,
    qx: Dual3,
    qy: Dual3,
    qz: Dual3,
) -> tuple[Dual3, Dual3, Dual3, NDArray[np.bool_]]:
    """Exact reverse A-block inverse with Dual3 Jacobians and ``in_anvil_zone`` flag."""
    n_pts = qx.val.size
    in_anvil = np.zeros(n_pts, dtype=np.bool_)
    n_a = op.depth_d_um.size
    if n_a == 0 or n_pts == 0:
        return qx, qy, qz, in_anvil
    xv_a, xg_a = qx.val.copy(), qx.grad.copy()
    yv_a, yg_a = qy.val.copy(), qy.grad.copy()
    zv_a, zg_a = qz.val.copy(), qz.grad.copy()
    for i in range(n_pts):
        xv, yv, zv = float(xv_a[i]), float(yv_a[i]), float(zv_a[i])
        xg, yg, zg = xg_a[i].copy(), yg_a[i].copy(), zg_a[i].copy()
        for a in range(n_a - 1, -1, -1):
            dx = xv - float(op.origin_xyz[a, 0])
            dy = yv - float(op.origin_xyz[a, 1])
            dz = zv - float(op.origin_xyz[a, 2])
            t1x, t1y, t1z = float(op.t1_xyz[a, 0]), float(op.t1_xyz[a, 1]), float(op.t1_xyz[a, 2])
            t2x, t2y, t2z = float(op.t2_xyz[a, 0]), float(op.t2_xyz[a, 1]), float(op.t2_xyz[a, 2])
            u1 = dx * t1x + dy * t1y + dz * t1z
            u2 = dx * t2x + dy * t2y + dz * t2z
            p_val, dp1, dp2 = _anvil_profile_p(op, a, u1, u2)
            if p_val <= 0.0:
                continue
            d0, d1, d2 = float(op.dir_xyz[a, 0]), float(op.dir_xyz[a, 1]), float(op.dir_xyz[a, 2])
            sp = dx * d0 + dy * d1 + dz * d2
            reach = float(op.reach_l_um[a])
            if sp >= reach:
                continue
            in_anvil[i] = True
            if sp <= p_val:
                s = sp - p_val
                ph, dph = 1.0, 0.0
            else:
                s = reach * (sp - p_val) / max(reach - p_val, _EPS)
                for _ in range(_NEWTON_ITERS):
                    ph, dph = _phi_l(s, reach)
                    f = s + p_val * ph - sp
                    df = 1.0 + p_val * dph
                    s -= f / max(df, 0.05)
                    s = max(0.0, min(reach, s))
                ph, dph = _phi_l(s, reach)
            ds = s - sp
            xv += ds * d0
            yv += ds * d1
            zv += ds * d2
            g_sp = d0 * xg + d1 * yg + d2 * zg
            g_u1 = t1x * xg + t1y * yg + t1z * zg
            g_u2 = t2x * xg + t2y * yg + t2z * zg
            g_p = dp1 * g_u1 + dp2 * g_u2
            inv_h = 1.0 / (1.0 + p_val * dph)
            g_ds = (g_sp - ph * g_p) * inv_h - g_sp
            xg = xg + g_ds * d0
            yg = yg + g_ds * d1
            zg = zg + g_ds * d2
        xv_a[i], yv_a[i], zv_a[i] = xv, yv, zv
        xg_a[i], yg_a[i], zg_a[i] = xg, yg, zg
    return Dual3(xv_a, xg_a), Dual3(yv_a, yg_a), Dual3(zv_a, zg_a), in_anvil


# === R-block reversible stereographic rotational eddies ===


def build_r_z_bin_mask(
    axis: NDArray[np.int32],
    center_xyz: NDArray[np.float64],
    inv_r2: NDArray[np.float64],
    inv_l2: NDArray[np.float64],
    height_um: float,
) -> NDArray[np.uint64]:
    """Compute the 256-bin ``uint64`` Z-culling bitmask for up to 64 rotational eddies."""
    masks = np.zeros(R_Z_BINS, dtype=np.uint64)
    n_e = axis.size
    h_den = max(height_um, 1.0)
    for e in range(n_e):
        ax = int(axis[e])
        zc = float(center_xyz[e, 2])
        # World Z extent is L if axis == 2 (Z-axis), else R if axis in {0, 1}
        half_z = (1.0 / math.sqrt(max(float(inv_l2[e]), 1.0e-18))) if ax == 2 else (
            1.0 / math.sqrt(max(float(inv_r2[e]), 1.0e-18))
        )
        b_lo = max(0, int(math.floor(((zc - half_z) / h_den) * float(R_Z_BINS))) - 1)
        b_hi = min(R_Z_BINS - 1, int(math.floor(((zc + half_z) / h_den) * float(R_Z_BINS))) + 1)
        bit = np.uint64(1) << np.uint64(e)
        masks[b_lo : b_hi + 1] |= bit
    return masks


def _r_z_bin(z_um: float, height_um: float) -> int:
    iz = int(math.floor((z_um / max(height_um, 1.0)) * float(R_Z_BINS)))
    return max(0, min(R_Z_BINS - 1, iz))


def _r_apply_one_val(
    op: RBlockOp,
    e: int,
    x0: float,
    y0: float,
    z0: float,
    delta: list[float],
    direction: float,
) -> bool:
    """Apply one reversible stereographic eddy step to ``delta``; return True if active."""
    ax = int(op.axis[e])
    ia = (ax + 1) % 3
    ja = (ax + 2) % 3
    pt = (x0 + delta[0], y0 + delta[1], z0 + delta[2])
    rx = pt[ia] - float(op.center_xyz[e, ia])
    ry = pt[ja] - float(op.center_xyz[e, ja])
    rz = pt[ax] - float(op.center_xyz[e, ax])
    q = (rx * rx + ry * ry) * float(op.inv_r2[e]) + (rz * rz) * float(op.inv_l2[e])
    if q >= 1.0:
        return False
    t = min(1.0, (1.0 - q) * float(op.inv_shell[e]))
    u = min(t, 1.0 - t)
    m = u * u * (3.0 - 2.0 * u)
    b = (direction * float(op.b0[e])) * (m if t <= 0.5 else (1.0 - m))
    sn = (2.0 * b) * (1.0 / (1.0 + b * b))
    delta[ia] -= sn * (ry + b * rx)
    delta[ja] += sn * (rx - b * ry)
    return True


def eval_r_block_forward_val(
    op: RBlockOp,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Forward reversible stereographic rotational-eddy cascade (exact ``det D == 1``)."""
    n_e = op.axis.size
    if n_e == 0 or x.size == 0:
        return x.copy(), y.copy(), z.copy()
    qx, qy, qz = x.copy(), y.copy(), z.copy()
    for i in range(x.size):
        x0, y0, z0 = float(x[i]), float(y[i]), float(z[i])
        delta = [0.0, 0.0, 0.0]
        mask = int(op.z_bin_mask[_r_z_bin(z0, op.height_um)])
        for e in range(n_e):
            if not ((mask >> e) & 1):
                continue
            if _r_apply_one_val(op, e, x0, y0, z0, delta, 1.0) and int(op.axis[e]) != 2:
                mask = int(op.z_bin_mask[_r_z_bin(z0 + delta[2], op.height_um)])
        qx[i] = x0 + delta[0]
        qy[i] = y0 + delta[1]
        qz[i] = z0 + delta[2]
    return qx, qy, qz


def _r_invert_one_dual(
    op: RBlockOp,
    e: int,
    x0: float,
    y0: float,
    z0: float,
    delta: list[float],
    grads: list[NDArray[np.float64]],
) -> bool:
    """Inverse stereographic eddy step (``direction = -1``) with exact analytical Dual3 Jacobian."""
    ax = int(op.axis[e])
    ia = (ax + 1) % 3
    ja = (ax + 2) % 3
    pt = (x0 + delta[0], y0 + delta[1], z0 + delta[2])
    rx = pt[ia] - float(op.center_xyz[e, ia])
    ry = pt[ja] - float(op.center_xyz[e, ja])
    rz = pt[ax] - float(op.center_xyz[e, ax])
    ir2 = float(op.inv_r2[e])
    il2 = float(op.inv_l2[e])
    q = (rx * rx + ry * ry) * ir2 + (rz * rz) * il2
    if q >= 1.0:
        return False
    ish = float(op.inv_shell[e])
    t = min(1.0, (1.0 - q) * ish)
    u = min(t, 1.0 - t)
    m = u * u * (3.0 - 2.0 * u)
    sb = -float(op.b0[e])
    b = sb * (m if t <= 0.5 else (1.0 - m))
    inv_d = 1.0 / (1.0 + b * b)
    sn = (2.0 * b) * inv_d
    cs = (1.0 - b * b) * inv_d
    di = -sn * (ry + b * rx)
    dj = sn * (rx - b * ry)
    delta[ia] += di
    delta[ja] += dj
    rn_i = rx + di
    rn_j = ry + dj
    gi, gj, gk = grads[ia], grads[ja], grads[ax]
    if t < 1.0:
        dth_dq = (2.0 * inv_d) * (-sb * 6.0 * t * (1.0 - t) * ish)
        g_th = dth_dq * (2.0 * (rx * gi + ry * gj) * ir2 + 2.0 * rz * gk * il2)
        ng_i = cs * gi - sn * gj - rn_j * g_th
        ng_j = sn * gi + cs * gj + rn_i * g_th
    else:
        ng_i = cs * gi - sn * gj
        ng_j = sn * gi + cs * gj
    grads[ia] = ng_i
    grads[ja] = ng_j
    return True


def eval_r_block_inverse_dual(
    op: RBlockOp,
    qx: Dual3,
    qy: Dual3,
    qz: Dual3,
) -> tuple[Dual3, Dual3, Dual3]:
    """Exact reverse-order stereographic eddy inverse with analytical Dual3 Jacobians."""
    n_e = op.axis.size
    n_pts = qx.val.size
    if n_e == 0 or n_pts == 0:
        return qx, qy, qz
    xv_a, xg_a = qx.val.copy(), qx.grad.copy()
    yv_a, yg_a = qy.val.copy(), qy.grad.copy()
    zv_a, zg_a = qz.val.copy(), qz.grad.copy()
    for i in range(n_pts):
        x0, y0, z0 = float(xv_a[i]), float(yv_a[i]), float(zv_a[i])
        delta = [0.0, 0.0, 0.0]
        grads = [xg_a[i].copy(), yg_a[i].copy(), zg_a[i].copy()]
        mask = int(op.z_bin_mask[_r_z_bin(z0, op.height_um)])
        for e in range(n_e - 1, -1, -1):
            if not ((mask >> e) & 1):
                continue
            if _r_invert_one_dual(op, e, x0, y0, z0, delta, grads) and int(op.axis[e]) != 2:
                mask = int(op.z_bin_mask[_r_z_bin(z0 + delta[2], op.height_um)])
        xv_a[i] = x0 + delta[0]
        yv_a[i] = y0 + delta[1]
        zv_a[i] = z0 + delta[2]
        xg_a[i], yg_a[i], zg_a[i] = grads[0], grads[1], grads[2]
    return Dual3(xv_a, xg_a), Dual3(yv_a, yg_a), Dual3(zv_a, zg_a)


# === K-block inclined simple shear (macro folds, beaks, telescoping) ===


def _k_rho_and_deriv(xi: float, corner_c: float) -> tuple[float, float]:
    """C1 quadratic-rounded ramp ``rho(xi)`` from 0 to 1 with slope ``1/(1-c)`` on ``[c, 1-c]``."""
    if xi <= 0.0:
        return 0.0, 0.0
    if xi >= 1.0:
        return 1.0, 0.0
    c = max(0.02, min(0.45, corner_c))
    m = 1.0 / (1.0 - c)
    if xi < c:
        return 0.5 * m * xi * xi / c, m * xi / c
    if xi <= 1.0 - c:
        return m * (xi - 0.5 * c), m
    om = 1.0 - xi
    return 1.0 - 0.5 * m * om * om / c, m * om / c


def _k_pi_and_deriv(t_off: float, half_t: float, taper_t: float) -> tuple[float, float]:
    """Lateral extent ``Pi(t)``: whole-section (half_t<=0), hard edge (taper<=0), or C1 ramp."""
    if half_t <= 0.0:
        return 1.0, 0.0
    at = abs(t_off)
    if at <= half_t:
        return 1.0, 0.0
    if taper_t <= 0.0:
        return 0.0, 0.0
    if at >= half_t + taper_t:
        return 0.0, 0.0
    sig = (half_t + taper_t - at) / taper_t
    sv, dsv = _sstep(sig)
    sgn = -1.0 if t_off >= 0.0 else 1.0
    return sv, sgn * dsv / taper_t


def eval_k_block_forward_val(
    op: KBlockOp,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Forward inclined simple shear ``x' = x + S*Pi(t)*rho(u/W)*d_hat`` (exact ``det J == 1``)."""
    n_k = op.slip_s_um.size
    if n_k == 0 or x.size == 0:
        return x.copy(), y.copy(), z.copy()
    qx, qy, qz = x.copy(), y.copy(), z.copy()
    for i in range(x.size):
        xv, yv, zv = float(qx[i]), float(qy[i]), float(qz[i])
        for k in range(n_k):
            dx = xv - float(op.origin_xyz[k, 0])
            dy = yv - float(op.origin_xyz[k, 1])
            dz = zv - float(op.origin_xyz[k, 2])
            u = float(op.n_hat[k, 0]) * dx + float(op.n_hat[k, 1]) * dy + float(op.n_hat[k, 2]) * dz
            w = max(float(op.band_w_um[k]), 1.0)
            rho, _ = _k_rho_and_deriv(u / w, float(op.corner_c[k]))
            if rho <= 0.0:
                continue
            t_v = (
                float(op.t_hat[k, 0]) * dx
                + float(op.t_hat[k, 1]) * dy
                + float(op.t_hat[k, 2]) * dz
                - float(op.t_center_um[k])
            )
            pi_v, _ = _k_pi_and_deriv(t_v, float(op.half_t_um[k]), float(op.taper_t_um[k]))
            if pi_v <= 0.0:
                continue
            f_v = float(op.slip_s_um[k]) * pi_v * rho
            xv += f_v * float(op.d_hat[k, 0])
            yv += f_v * float(op.d_hat[k, 1])
            zv += f_v * float(op.d_hat[k, 2])
        qx[i], qy[i], qz[i] = xv, yv, zv
    return qx, qy, qz


def eval_k_block_inverse_dual(
    op: KBlockOp,
    qx: Dual3,
    qy: Dual3,
    qz: Dual3,
) -> KBlockInverseResult:
    """Exact 0-Newton reverse-order K-unit inverse with exact ``Dual3`` Jacobians."""
    n_pts = qx.val.size
    band_m = np.zeros(n_pts, dtype=np.uint16)
    side_m = np.zeros(n_pts, dtype=np.uint16)
    n_k = op.slip_s_um.size
    if n_k == 0 or n_pts == 0:
        return KBlockInverseResult(qx, qy, qz, band_m, side_m)
    xv_a, xg_a = qx.val.copy(), qx.grad.copy()
    yv_a, yg_a = qy.val.copy(), qy.grad.copy()
    zv_a, zg_a = qz.val.copy(), qz.grad.copy()
    for i in range(n_pts):
        xv, yv, zv = float(xv_a[i]), float(yv_a[i]), float(zv_a[i])
        xg, yg, zg = xg_a[i], yg_a[i], zg_a[i]
        bm, sm = 0, 0
        for k in range(n_k - 1, -1, -1):
            dx = xv - float(op.origin_xyz[k, 0])
            dy = yv - float(op.origin_xyz[k, 1])
            dz = zv - float(op.origin_xyz[k, 2])
            nx, ny, nz = float(op.n_hat[k, 0]), float(op.n_hat[k, 1]), float(op.n_hat[k, 2])
            u = nx * dx + ny * dy + nz * dz
            w = max(float(op.band_w_um[k]), 1.0)
            xi = u / w
            rho, drho = _k_rho_and_deriv(xi, float(op.corner_c[k]))
            if rho <= 0.0:
                continue
            tx, ty, tz = float(op.t_hat[k, 0]), float(op.t_hat[k, 1]), float(op.t_hat[k, 2])
            t_v = tx * dx + ty * dy + tz * dz - float(op.t_center_um[k])
            pi_v, dpi_dt = _k_pi_and_deriv(t_v, float(op.half_t_um[k]), float(op.taper_t_um[k]))
            if pi_v <= 0.0:
                continue
            bit = 1 << (k & 15)
            if xi < 1.0:
                bm |= bit
            if xi >= 0.5:
                sm |= bit
            s_val = float(op.slip_s_um[k])
            f_v = s_val * pi_v * rho
            df_du = s_val * pi_v * (drho / w)
            df_dt = s_val * dpi_dt * rho
            g_u = nx * xg + ny * yg + nz * zg
            g_t = tx * xg + ty * yg + tz * zg
            g_f = df_du * g_u + df_dt * g_t
            dx_h, dy_h, dz_h = float(op.d_hat[k, 0]), float(op.d_hat[k, 1]), float(op.d_hat[k, 2])
            xv -= f_v * dx_h
            yv -= f_v * dy_h
            zv -= f_v * dz_h
            xg = xg - dx_h * g_f
            yg = yg - dy_h * g_f
            zg = zg - dz_h * g_f
        xv_a[i], yv_a[i], zv_a[i] = xv, yv, zv
        xg_a[i], yg_a[i], zg_a[i] = xg, yg, zg
        band_m[i] = np.uint16(bm)
        side_m[i] = np.uint16(sm)
    return KBlockInverseResult(
        Dual3(xv_a, xg_a), Dual3(yv_a, yg_a), Dual3(zv_a, zg_a), band_m, side_m
    )


# === F-block stepped faults ===


def unopen_fault_scalar(hp: float, g: float, open_h: float) -> tuple[int, float, float]:
    """Exact closed-form opening inverse ``h' = h + g*(1 - h/H)^2``.

    Returns ``(bank, h, dh/dh')`` where ``bank`` is ``0=LOWER, 1=CRACK, 2=UPPER``.

    Examples:
        >>> bank, h, dh = unopen_fault_scalar(250.0, 100.0, 1000.0)
        >>> bank == 2 and abs((h + 100.0 * (1.0 - h / 1000.0) ** 2) - 250.0) < 1e-11
        True
    """
    if hp < 0.0:
        return 0, hp, 1.0
    if hp < g:
        return 1, 0.0, 0.0
    if hp >= open_h or g <= 0.0:
        return 2, hp, 1.0
    b = 1.0 - 2.0 * g / open_h
    d = hp - g
    sq = math.sqrt(b * b + 4.0 * (g / open_h) * (d / open_h))
    h = 2.0 * d / (b + sq)
    return 2, h, 1.0 / sq


def _fault_surface_r(
    op: FBlockOp,
    f: int,
    xi_s: float,
    xi_e: float,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Curvilinear ramp-and-flat staircase + 6-octave V3 fBm (or legacy 3-octave ripple)."""
    val = float(op.curve_k2[f]) * xi_e * xi_e
    d_s = 0.0
    d_e = 2.0 * float(op.curve_k2[f]) * xi_e
    for j in range(2):
        hj = float(op.step_h_um[f, j])
        if abs(hj) <= 1.0e-12:
            continue
        wj = max(float(op.step_w_um[f, j]), 1.0)
        sig = (xi_s - float(op.step_c_um[f, j])) / wj + 0.5
        ss, dss = _sstep(sig)
        val += hj * ss
        d_s += hj * dss / wj
    if float(op.ripple_k_um_inv[f, 0]) <= 0.0:
        a1 = float(op.ripple_amp_um[f, 0])
        if abs(a1) > 1.0e-12:
            rv, rds, rde = eval_fbm_2d_6oct_scalar(
                seed, FieldChannel.V3_FAULT_FBM, 700 + f, xi_s, xi_e, a1
            )
            val += rv
            d_s += rds
            d_e += rde
        return val, d_s, d_e
    for m in range(F_RIPPLE_OCTAVES):
        amp = float(op.ripple_amp_um[f, m])
        if abs(amp) <= 1.0e-12:
            continue
        km = float(op.ripple_k_um_inv[f, m])
        cs_m = _RIPPLE_COS[m]
        sn_m = _RIPPLE_SIN[m]
        arg = km * (xi_s * cs_m + xi_e * sn_m) + float(op.ripple_phase[f, m])
        val += amp * math.sin(arg)
        dc = amp * km * math.cos(arg)
        d_s += dc * cs_m
        d_e += dc * sn_m
    return val, d_s, d_e


def _fault_slip_s(op: FBlockOp, f: int, xi_s: float, xi_e: float) -> tuple[float, float, float]:
    as_f = float(op.half_as_um[f])
    ae_f = float(op.half_ae_um[f])
    ts, dts = _t_bump(xi_s / as_f)
    te, dte = _t_bump(xi_e / ae_f)
    s0 = float(op.slip_s0_um[f])
    return s0 * ts * te, s0 * (dts / as_f) * te, s0 * ts * (dte / ae_f)


def _fault_gap_g(
    op: FBlockOp,
    f: int,
    xi_s: float,
    xi_e: float,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Evaluate variable-aperture fault opening with V3 wall-roughness slip mismatch."""
    as_f = float(op.half_as_um[f])
    ae_f = float(op.half_ae_um[f])
    ts, dts = _t_bump(xi_s / as_f)
    te, dte = _t_bump(xi_e / ae_f)
    env = ts * te
    denv_ds = (dts / as_f) * te
    denv_de = ts * (dte / ae_f)
    g0 = float(op.gap_g0_um[f])
    a1 = xi_s * 0.0029 + xi_e * 0.0017 + 1.3 * float(f)
    a2 = xi_s * 0.0063 - xi_e * 0.0041 + 2.1 * float(f)
    p_mod = 0.58 + 0.32 * math.sin(a1) + 0.22 * math.cos(a2)
    dp_ds = 0.32 * 0.0029 * math.cos(a1) - 0.22 * 0.0063 * math.sin(a2)
    dp_de = 0.32 * 0.0017 * math.cos(a1) + 0.22 * 0.0041 * math.sin(a2)
    core = g0 * p_mod
    dcore_ds = g0 * dp_ds
    dcore_de = g0 * dp_de
    if float(op.ripple_k_um_inv[f, 0]) <= 0.0 and float(op.ripple_amp_um[f, 0]) > 1.0e-12:
        a_fbm = float(op.ripple_amp_um[f, 0])
        s_sh = 0.6 * float(op.slip_s0_um[f])
        r0, dr0_s, dr0_e = eval_fbm_2d_6oct_scalar(
            seed, FieldChannel.V3_FAULT_FBM, 700 + f, xi_s, xi_e, a_fbm
        )
        r1, dr1_s, dr1_e = eval_fbm_2d_6oct_scalar(
            seed, FieldChannel.V3_FAULT_FBM, 700 + f, xi_s - s_sh, xi_e, a_fbm
        )
        diff = r1 - r0
        sq = math.sqrt(diff * diff + 625.0)
        sp_v = 0.5 * (diff + sq)
        dsp = 0.5 * (1.0 + diff / sq)
        core += 0.45 * sp_v
        dcore_ds += 0.45 * dsp * (dr1_s - dr0_s)
        dcore_de += 0.45 * dsp * (dr1_e - dr0_e)
        g_cap = float(op.open_h_um[f]) / 2.6
        if core > g_cap:
            core, dcore_ds, dcore_de = g_cap, 0.0, 0.0
    return (
        env * core,
        denv_ds * core + env * dcore_ds,
        denv_de * core + env * dcore_de,
    )


def eval_f_block_forward_val(
    op: FBlockOp,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    *,
    seed: int = 0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Forward ordered curvilinear stepped faults (F1 slip then F2 opening on upper bank)."""
    n_f = op.slip_s0_um.size
    if n_f == 0 or x.size == 0:
        return x.copy(), y.copy(), z.copy()
    qx, qy, qz = x.copy(), y.copy(), z.copy()
    for i in range(x.size):
        xv, yv, zv = float(qx[i]), float(qy[i]), float(qz[i])
        for f in range(n_f):
            dx = xv - float(op.origin_xyz[f, 0])
            dy = yv - float(op.origin_xyz[f, 1])
            dz = zv - float(op.origin_xyz[f, 2])
            s0, s1, s2 = float(op.s_hat[f, 0]), float(op.s_hat[f, 1]), float(op.s_hat[f, 2])
            e0, e1, e2 = float(op.e_hat[f, 0]), float(op.e_hat[f, 1]), float(op.e_hat[f, 2])
            n0, n1, n2 = float(op.n_hat[f, 0]), float(op.n_hat[f, 1]), float(op.n_hat[f, 2])
            xi_s = dx * s0 + dy * s1 + dz * s2
            xi_e = dx * e0 + dy * e1 + dz * e2
            if abs(xi_s) >= float(op.half_as_um[f]) or abs(xi_e) >= float(op.half_ae_um[f]):
                continue
            t_v = dx * n0 + dy * n1 + dz * n2
            r_v, _, _ = _fault_surface_r(op, f, xi_s, xi_e, seed)
            h = t_v - r_v
            if h < 0.0:
                continue
            slip_v, _, _ = _fault_slip_s(op, f, xi_s, xi_e)
            psi_d, _ = _phi_l(h, float(op.drag_ld_um[f]))
            xi_sp = xi_s + slip_v * psi_d
            g_v, _, _ = _fault_gap_g(op, f, xi_sp, xi_e, seed)
            oh = float(op.open_h_um[f])
            hp = h + g_v * ((1.0 - h / oh) ** 2) if h < oh else h
            rp, _, _ = _fault_surface_r(op, f, xi_sp, xi_e, seed)
            tp = rp + hp
            xv = float(op.origin_xyz[f, 0]) + xi_sp * s0 + xi_e * e0 + tp * n0
            yv = float(op.origin_xyz[f, 1]) + xi_sp * s1 + xi_e * e1 + tp * n1
            zv = float(op.origin_xyz[f, 2]) + xi_sp * s2 + xi_e * e2 + tp * n2
        qx[i], qy[i], qz[i] = xv, yv, zv
    return qx, qy, qz


def _invert_one_fault_pt(
    op: FBlockOp,
    f: int,
    xv: float,
    yv: float,
    zv: float,
    xg: NDArray[np.float64],
    yg: NDArray[np.float64],
    zg: NDArray[np.float64],
    seed: int = 0,
) -> tuple[
    float,
    float,
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    int,
    bool,
    float,
    float,
]:
    """Invert one stepped fault at one point. Returns ``(..., bank, in_cover, dist, slip)``."""
    ox, oy, oz = float(op.origin_xyz[f, 0]), float(op.origin_xyz[f, 1]), float(op.origin_xyz[f, 2])
    dx, dy, dz = xv - ox, yv - oy, zv - oz
    s0, s1, s2 = float(op.s_hat[f, 0]), float(op.s_hat[f, 1]), float(op.s_hat[f, 2])
    e0, e1, e2 = float(op.e_hat[f, 0]), float(op.e_hat[f, 1]), float(op.e_hat[f, 2])
    n0, n1, n2 = float(op.n_hat[f, 0]), float(op.n_hat[f, 1]), float(op.n_hat[f, 2])
    xi_sp = dx * s0 + dy * s1 + dz * s2
    xi_e = dx * e0 + dy * e1 + dz * e2
    if abs(xi_sp) >= float(op.half_as_um[f]) or abs(xi_e) >= float(op.half_ae_um[f]):
        return xv, yv, zv, xg, yg, zg, 0, False, 1.0e9, 0.0
    tp = dx * n0 + dy * n1 + dz * n2
    rp, drp_ds, drp_de = _fault_surface_r(op, f, xi_sp, xi_e, seed)
    hp = tp - rp
    ld = float(op.drag_ld_um[f])
    oh = float(op.open_h_um[f])
    in_cov = abs(hp) < max(ld, oh)
    g_v, dg_ds, dg_de = _fault_gap_g(op, f, xi_sp, xi_e, seed)
    bank, h, dh_dhp = unopen_fault_scalar(hp, g_v, oh)
    if bank == 0:
        return xv, yv, zv, xg, yg, zg, 0, in_cov, hp, 0.0
    if bank == 1:
        return xv, yv, zv, xg, yg, zg, 1, True, hp - 0.5 * g_v, float(op.slip_s0_um[f])

    g_xisp = s0 * xg + s1 * yg + s2 * zg
    g_xie = e0 * xg + e1 * yg + e2 * zg
    g_tp = n0 * xg + n1 * yg + n2 * zg
    g_hp = g_tp - (drp_ds * g_xisp + drp_de * g_xie)
    if hp < oh and g_v > 0.0:
        g_gv = dg_ds * g_xisp + dg_de * g_xie
        om_h = 1.0 - h / oh
        g_h = dh_dhp * (g_hp - (om_h * om_h) * g_gv)
    else:
        g_h = g_hp

    psi_d, dpsi_dh = _phi_l(h, ld)
    xi_s = xi_sp
    if psi_d > 0.0:
        s_init, _, _ = _fault_slip_s(op, f, xi_sp, xi_e)
        xi_s = xi_sp - s_init * psi_d
        for _ in range(_NEWTON_ITERS):
            sv, dsv_ds, _ = _fault_slip_s(op, f, xi_s, xi_e)
            fv = xi_s + sv * psi_d - xi_sp
            dfv = 1.0 + dsv_ds * psi_d
            xi_s -= fv / max(dfv, 0.1)
    sv, dsv_ds, dsv_de = _fault_slip_s(op, f, xi_s, xi_e)
    inv_df = 1.0 / (1.0 + dsv_ds * psi_d)
    g_xis = (g_xisp - (dsv_de * psi_d) * g_xie - (sv * dpsi_dh) * g_h) * inv_df

    r_o, dro_ds, dro_de = _fault_surface_r(op, f, xi_s, xi_e, seed)
    t_o = r_o + h
    g_to = dro_ds * g_xis + dro_de * g_xie + g_h

    nxv = ox + xi_s * s0 + xi_e * e0 + t_o * n0
    nyv = oy + xi_s * s1 + xi_e * e1 + t_o * n1
    nzv = oz + xi_s * s2 + xi_e * e2 + t_o * n2
    nxg = s0 * g_xis + e0 * g_xie + n0 * g_to
    nyg = s1 * g_xis + e1 * g_xie + n1 * g_to
    nzg = s2 * g_xis + e2 * g_xie + n2 * g_to
    return nxv, nyv, nzv, nxg, nyg, nzg, 2, in_cov, h, sv


def eval_f_block_inverse_dual(
    op: FBlockOp,
    qx: Dual3,
    qy: Dual3,
    qz: Dual3,
    *,
    seed: int = 0,
) -> FBlockInverseResult:
    """Exact O(K) reverse-order stepped fault inverse with per-fault side/cover bitmasks."""
    n_pts = qx.val.size
    in_gap = np.zeros(n_pts, dtype=np.bool_)
    side_m = np.zeros(n_pts, dtype=np.uint16)
    cov_m = np.zeros(n_pts, dtype=np.uint16)
    f_dist = np.full(n_pts, 1.0e9, dtype=np.float64)
    f_slip = np.zeros(n_pts, dtype=np.float64)
    n_f = op.slip_s0_um.size
    if n_f == 0 or n_pts == 0:
        return FBlockInverseResult(qx, qy, qz, in_gap, side_m, cov_m, f_dist, f_slip)

    xv_a, xg_a = qx.val.copy(), qx.grad.copy()
    yv_a, yg_a = qy.val.copy(), qy.grad.copy()
    zv_a, zg_a = qz.val.copy(), qz.grad.copy()
    for i in range(n_pts):
        xv, yv, zv = float(xv_a[i]), float(yv_a[i]), float(zv_a[i])
        xg, yg, zg = xg_a[i], yg_a[i], zg_a[i]
        sm, cm = 0, 0
        best_d = 1.0e9
        best_sl = 0.0
        for f in range(n_f - 1, -1, -1):
            xv, yv, zv, xg, yg, zg, bank, in_c, dist_v, sl_v = _invert_one_fault_pt(
                op, f, xv, yv, zv, xg, yg, zg, seed
            )
            if in_c:
                cm |= 1 << (f & 15)
                if abs(dist_v) < abs(best_d):
                    best_d = dist_v
                    best_sl = sl_v
            if bank == 2:
                sm |= 1 << (f & 15)
            elif bank == 1:
                in_gap[i] = True
                best_d = dist_v
                best_sl = sl_v
                break
        xv_a[i], yv_a[i], zv_a[i] = xv, yv, zv
        xg_a[i], yg_a[i], zg_a[i] = xg, yg, zg
        side_m[i] = np.uint16(sm)
        cov_m[i] = np.uint16(cm)
        f_dist[i] = best_d
        f_slip[i] = best_sl
    return FBlockInverseResult(
        Dual3(xv_a, xg_a), Dual3(yv_a, yg_a), Dual3(zv_a, zg_a),
        in_gap, side_m, cov_m, f_dist, f_slip,
    )


# === Exterior pockets (ASH ledge crusts & enclosed MASKED_AIR alcoves) ===


def eval_pockets_sdf_and_kind(
    pockets: PocketBlockOp,
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.int16], NDArray[np.int8], NDArray[np.float64]]:
    """Evaluate exterior ash/masked-air pockets returning ``(min_d, idx, kind, ash_scale)``.

    Examples:
        >>> from vesuvius_ct_synth.scroll.destruction import empty_pockets
        >>> d, idx, kd, sc = eval_pockets_sdf_and_kind(
        ...     empty_pockets(), np.array([0.0]), np.array([0.0]), np.array([0.0])
        ... )
        >>> float(d[0]) > 1e5 and int(idx[0]) == -1
        True
    """
    n_pts = xw.size
    min_d = np.full(n_pts, 1.0e9, dtype=np.float64)
    best_idx = np.full(n_pts, -1, dtype=np.int16)
    best_kind = np.full(n_pts, -1, dtype=np.int8)
    best_scale = np.ones(n_pts, dtype=np.float64)
    n_pk = pockets.kind.size
    if n_pk == 0 or n_pts == 0:
        return min_d, best_idx, best_kind, best_scale

    for j in range(n_pk):
        dx = xw - float(pockets.origin_xyz[j, 0])
        dy = yw - float(pockets.origin_xyz[j, 1])
        dz = zw - float(pockets.origin_xyz[j, 2])
        s = (
            float(pockets.e_hat[j, 0]) * dx
            + float(pockets.e_hat[j, 1]) * dy
            + float(pockets.e_hat[j, 2]) * dz
        )
        t = (
            float(pockets.t_hat[j, 0]) * dx
            + float(pockets.t_hat[j, 1]) * dy
            + float(pockets.t_hat[j, 2]) * dz
        )
        eta = 160.0 * np.sin(s * 0.0019 + t * 0.0014 + float(j)) + 75.0 * np.cos(
            t * 0.0031 - s * 0.0011
        )
        half_t = float(pockets.half_t_um[j])
        tan_r = float(pockets.tan_repose[j])
        dt_edge = np.maximum(0.0, np.abs(t) - 0.55 * half_t)
        z_top = (
            float(pockets.z_floor_um[j])
            - tan_r * np.maximum(0.0, s - float(pockets.s_wall_um[j]))
            - 0.55 * tan_r * dt_edge
            + eta
        )
        d_s = np.maximum(float(pockets.s_in_um[j]) - s, s - float(pockets.s_out_um[j]))
        d_t = np.abs(t) - half_t
        d_z = np.maximum(float(pockets.z_lo_um[j]) - zw, zw - float(pockets.z_hi_um[j]))
        d_top = zw - z_top
        d_j = np.maximum(np.maximum(d_s, d_t), np.maximum(d_z, d_top))
        better = d_j < min_d
        if bool(np.any(better)):
            min_d = np.where(better, d_j, min_d)
            best_idx = np.where(better, np.int16(j), best_idx)
            best_kind = np.where(better, np.int8(int(pockets.kind[j])), best_kind)
            best_scale = np.where(better, float(pockets.ash_mu_scale[j]), best_scale)
    return min_d, best_idx, best_kind, best_scale
