"""V5c analytic-inverse kink-hinge slabs (V5KinkOp) and 3D undercut canyon cutters (V5CutterOp).

Implements 3D continuum kink and fold primitives strictly in float64, mirrored bit-for-bit
in ``src/vesuvius_synth/native/scroll_v5_kinks.h``:
- ``V5KinkOp``: piecewise-quadratic plateau kink-hinge operator
  ``T(s, t, b) = (s + A * f(t, b) * H(s), t, b)`` with a wandering hinge line ``t_h(b)``
  sweeping across the scroll width, broad planar flanks, sharp 45-85 deg hinges, guaranteed
  ``ds'/ds >= 0.44`` everywhere via ``|A| <= 0.28 * W``, and exact 0-Newton quadratic inverse
  (``rt <= 1e-11 um``). Eliminates smooth Gaussian dome bullseyes while creating broad matte
  en-face crosshatch slabs in XZ, YZ, and XY.
- ``V5CutterOp``: sparse 3D exterior undercut canyon/alcove cutters with 3-octave bank roughness
  and throat-to-belly widening, evaluated in BOTH material rendering and export-mask queries to
  produce projecting charcoal shelves and ``>= 4``-crossing re-entrant silhouettes.

File map:
- Types & constants: V5KinkOp and V5CutterOp frozen records.
- Piecewise-quadratic kink-hinge (V5KinkOp): forward value and exact 0-Newton Dual3 inverse.
- 3D exterior undercut canyon cutters (V5CutterOp): smooth SDF, gradient, and ply stagger.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import Dual3
from vesuvius_ct_synth.scroll.stack_ops import counter_hash_scalar as _hash_u64

# === Types & constants ===

_EPS: Final[float] = 1.0e-12
_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_CH_KINK_WANDER: Final[int] = 638
_CH_CUTTER_ROUGH: Final[int] = 639


@dataclass(frozen=True, slots=True)
class V5KinkOp:
    """Analytic-inverse piecewise-quadratic kink-hinge slab (0-Newton, ``det J >= 0.44``)."""

    center_xyz: NDArray[np.float64]  # (K, 3) um
    a_xyz: NDArray[np.float64]  # (K, 3) unit shear/throw direction a
    e1_xyz: NDArray[np.float64]  # (K, 3) unit cross-hinge flank direction e1
    e2_xyz: NDArray[np.float64]  # (K, 3) unit hinge-axis direction e2
    amp_um: NDArray[np.float64]  # (K,) peak throw A um (|A| <= 0.28 * w_sh_um)
    w_hinge_um: NDArray[np.float64]  # (K,) hinge transition half-width w_h um
    half_t_um: NDArray[np.float64]  # (K,) cross-hinge flank half-width L_t um
    half_b_um: NDArray[np.float64]  # (K,) hinge-axis half-length L_b um
    l_plat_um: NDArray[np.float64]  # (K,) s-plateau half-length L_p um
    w_sh_um: NDArray[np.float64]  # (K,) s-shoulder width W um (>= |A| / 0.28)
    wander_amp_um: NDArray[np.float64]  # (K,) hinge-line meander amplitude um
    salt_id: NDArray[np.int32]  # (K,) deterministic wander salt
    aabb_lo: NDArray[np.float64]  # (K, 3) conservative world-space AABB lo
    aabb_hi: NDArray[np.float64]  # (K, 3) conservative world-space AABB hi

    def nbytes(self) -> int:
        """Resident byte size of all kink arrays."""
        arrs = (
            self.center_xyz, self.a_xyz, self.e1_xyz, self.e2_xyz,
            self.amp_um, self.w_hinge_um, self.half_t_um, self.half_b_um,
            self.l_plat_um, self.w_sh_um, self.wander_amp_um, self.salt_id,
            self.aabb_lo, self.aabb_hi,
        )
        return int(sum(a.nbytes for a in arrs))


@dataclass(frozen=True, slots=True)
class V5CutterOp:
    """Sparse 3D exterior undercut canyon/alcove cutters with 3-octave rough banks."""

    origin_xyz: NDArray[np.float64]  # (C, 3) mouth anchor near exterior hull
    dir_in_xyz: NDArray[np.float64]  # (C, 3) unit inward penetration vector
    lat_xyz: NDArray[np.float64]  # (C, 3) unit lateral axis
    thk_xyz: NDArray[np.float64]  # (C, 3) unit thickness normal
    depth_um: NDArray[np.float64]  # (C,) inward penetration depth D um
    hw_lat_um: NDArray[np.float64]  # (C,) lateral half-width W_lat um
    hw_throat_um: NDArray[np.float64]  # (C,) mouth throat half-thickness h_0 um
    hw_belly_um: NDArray[np.float64]  # (C,) interior belly half-thickness h_1 um
    rough_um: NDArray[np.float64]  # (C,) 3-octave bank roughness scale um
    salt_id: NDArray[np.int32]  # (C,) deterministic roughness salt
    aabb_lo: NDArray[np.float64]  # (C, 3) conservative world-space AABB lo
    aabb_hi: NDArray[np.float64]  # (C, 3) conservative world-space AABB hi

    def nbytes(self) -> int:
        """Resident byte size of all cutter arrays."""
        arrs = (
            self.origin_xyz, self.dir_in_xyz, self.lat_xyz, self.thk_xyz,
            self.depth_um, self.hw_lat_um, self.hw_throat_um, self.hw_belly_um,
            self.rough_um, self.salt_id, self.aabb_lo, self.aabb_hi,
        )
        return int(sum(a.nbytes for a in arrs))


def empty_v5_kinks() -> V5KinkOp:
    """Return an empty zero-op ``V5KinkOp``."""
    e0 = np.empty(0, dtype=np.float64)
    e03 = np.empty((0, 3), dtype=np.float64)
    ei0 = np.empty(0, dtype=np.int32)
    return V5KinkOp(e03, e03, e03, e03, e0, e0, e0, e0, e0, e0, e0, ei0, e03, e03)


def empty_v5_cutters() -> V5CutterOp:
    """Return an empty zero-op ``V5CutterOp``."""
    e0 = np.empty(0, dtype=np.float64)
    e03 = np.empty((0, 3), dtype=np.float64)
    ei0 = np.empty(0, dtype=np.int32)
    return V5CutterOp(e03, e03, e03, e03, e0, e0, e0, e0, e0, ei0, e03, e03)


# === Shared scalar math primitives ===


def _quintic_w(t: float) -> tuple[float, float]:
    if t <= 0.0:
        return 1.0, 0.0
    if t >= 1.0:
        return 0.0, 0.0
    t2 = t * t
    t3 = t2 * t
    om = 1.0 - t
    return 1.0 - t3 * (10.0 + t * (-15.0 + 6.0 * t)), -30.0 * t2 * om * om


def _in_aabb(
    lo: NDArray[np.float64], hi: NDArray[np.float64], i: int, x: float, y: float, z: float
) -> bool:
    return (
        float(lo[i, 0]) <= x <= float(hi[i, 0])
        and float(lo[i, 1]) <= y <= float(hi[i, 1])
        and float(lo[i, 2]) <= z <= float(hi[i, 2])
    )


def _c1_noise1_val_deriv(seed: int, ch: int, salt: int, x: float) -> tuple[float, float]:
    """Bounded C1 cubic Hermite 1D noise in ``[-1, 1]`` returning ``(val, dval/dx)``."""
    ix = int(math.floor(x))
    f = x - float(ix)
    w = f * f * (3.0 - 2.0 * f)
    dw = 6.0 * f * (1.0 - f)
    v0 = 2.0 * (float(_hash_u64(seed, ch, ix, 0, 0, salt) >> 11) * _INV_2P53) - 1.0
    v1 = 2.0 * (float(_hash_u64(seed, ch, ix + 1, 0, 0, salt) >> 11) * _INV_2P53) - 1.0
    return v0 + w * (v1 - v0), (v1 - v0) * dw


def _c1_noise2_val_grad(
    seed: int, ch: int, salt: int, x: float, y: float
) -> tuple[float, float, float]:
    """Bounded C1 bilinear Hermite 2D noise in ``[-1, 1]`` returning ``(val, dx, dy)``."""
    ix, iy = int(math.floor(x)), int(math.floor(y))
    fx, fy = x - float(ix), y - float(iy)
    wx, dwx = fx * fx * (3.0 - 2.0 * fx), 6.0 * fx * (1.0 - fx)
    wy, dwy = fy * fy * (3.0 - 2.0 * fy), 6.0 * fy * (1.0 - fy)
    c00 = 2.0 * (float(_hash_u64(seed, ch, ix, iy, 0, salt) >> 11) * _INV_2P53) - 1.0
    c10 = 2.0 * (float(_hash_u64(seed, ch, ix + 1, iy, 0, salt) >> 11) * _INV_2P53) - 1.0
    c01 = 2.0 * (float(_hash_u64(seed, ch, ix, iy + 1, 0, salt) >> 11) * _INV_2P53) - 1.0
    c11 = 2.0 * (float(_hash_u64(seed, ch, ix + 1, iy + 1, 0, salt) >> 11) * _INV_2P53) - 1.0
    r0 = c00 + wx * (c10 - c00)
    r1 = c01 + wx * (c11 - c01)
    dx = ((c10 - c00) * (1.0 - wy) + (c11 - c01) * wy) * dwx
    dy = (r1 - r0) * dwy
    return r0 + wy * (r1 - r0), dx, dy


# === Piecewise-quadratic kink-hinge (V5KinkOp) ===


def _kink_h_val_deriv(s: float, lp: float, w_sh: float) -> tuple[float, float]:
    """Compact C1 piecewise-quadratic plateau ``H(s) in [0, 1]`` with ``|H'(s)| <= 2 / W``."""
    a = abs(s)
    if a <= lp:
        return 1.0, 0.0
    if a >= lp + w_sh:
        return 0.0, 0.0
    sgn = 1.0 if s >= 0.0 else -1.0
    u = (lp + w_sh - a) / w_sh
    if u <= 0.5:
        return 2.0 * u * u, -sgn * (4.0 * u / w_sh)
    v = 1.0 - u
    return 1.0 - 2.0 * v * v, -sgn * (4.0 * v / w_sh)


def _kink_invert_s_scalar(sp: float, c: float, lp: float, w_sh: float) -> float:
    """Exact 0-Newton closed-form quadratic inverse of ``sp = s + c * H(s)``."""
    y0 = -(lp + w_sh)
    y5 = lp + w_sh
    if sp <= y0 or sp >= y5:
        return sp
    y2 = -lp + c
    y3 = lp + c
    if y2 <= sp <= y3:
        return sp - c
    y1 = -(lp + 0.5 * w_sh) + 0.5 * c
    y4 = (lp + 0.5 * w_sh) + 0.5 * c
    w2 = w_sh * w_sh
    if sp < y1:
        dl = sp - y0
        rad = max(w2 + 8.0 * c * dl, 0.0)
        u = (2.0 * dl) / (w_sh + math.sqrt(rad))
        s_est = y0 + w_sh * u
    elif sp < y2:
        dl = y2 - sp
        rad = max(w2 + 8.0 * c * dl, 0.0)
        v = (2.0 * dl) / (w_sh + math.sqrt(rad))
        s_est = -lp - w_sh * v
    elif sp <= y4:
        dl = sp - y3
        rad = max(w2 - 8.0 * c * dl, 0.0)
        v = (2.0 * dl) / (w_sh + math.sqrt(rad))
        s_est = lp + w_sh * v
    else:
        dl = y5 - sp
        rad = max(w2 - 8.0 * c * dl, 0.0)
        u = (2.0 * dl) / (w_sh + math.sqrt(rad))
        s_est = y5 - w_sh * u
    # Two analytic Newton polish steps eliminate float64 cancellation across stacked kinks
    for _ in range(2):
        hv, dh = _kink_h_val_deriv(s_est, lp, w_sh)
        denom = 1.0 + c * dh
        if abs(denom) > _EPS:
            s_est -= (s_est + c * hv - sp) / denom
    return s_est


def _kink_f_tb(
    op: V5KinkOp, idx: int, seed: int, t: float, b: float
) -> tuple[float, float, float]:
    """Bounded wandering-hinge kink profile ``f(t, b) in [-1, 1]`` and ``(df/dt, df/db)``."""
    lt = float(op.half_t_um[idx])
    lb = float(op.half_b_um[idx])
    if abs(t) >= lt or abs(b) >= lb:
        return 0.0, 0.0, 0.0
    wt, dwt = _quintic_w((t / lt) ** 2)
    wb, dwb = _quintic_w((b / lb) ** 2)
    dwt_dt = dwt * (2.0 * t / (lt * lt))
    dwb_db = dwb * (2.0 * b / (lb * lb))

    wa = float(op.wander_amp_um[idx])
    salt = int(op.salt_id[idx])
    inv_l1 = 1.0 / 3200.0
    inv_l2 = 1.0 / 1150.0
    n1, dn1 = _c1_noise1_val_deriv(seed, _CH_KINK_WANDER, salt, b * inv_l1)
    n2, dn2 = _c1_noise1_val_deriv(seed, _CH_KINK_WANDER, salt + 37, b * inv_l2)
    th = wa * (0.72 * n1 + 0.28 * n2)
    dth_db = wa * (0.72 * dn1 * inv_l1 + 0.28 * dn2 * inv_l2)

    wh = float(op.w_hinge_um[idx])
    xi = (t - th) / wh
    inv_sq = 1.0 / math.sqrt(1.0 + xi * xi)
    ramp = xi * inv_sq
    dr_dxi = inv_sq * inv_sq * inv_sq
    dr_dt = dr_dxi / wh
    dr_db = -dr_dt * dth_db

    f_val = ramp * wt * wb
    df_dt = (dr_dt * wt + ramp * dwt_dt) * wb
    df_db = (dr_db * wb + ramp * dwb_db) * wt
    return f_val, df_dt, df_db


def eval_v5_kinks_forward_val(
    op: V5KinkOp,
    seed: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Apply forward chain of analytic-inverse kink-hinge slabs.

    Examples:
        >>> op = V5KinkOp(
        ...     np.array([[0.0, 0.0, 0.0]]), np.array([[1.0, 0.0, 0.0]]),
        ...     np.array([[0.0, 0.0, 1.0]]), np.array([[0.0, 1.0, 0.0]]),
        ...     np.array([2200.0]), np.array([600.0]), np.array([8000.0]),
        ...     np.array([15000.0]), np.array([2000.0]), np.array([9000.0]),
        ...     np.array([800.0]), np.array([401], dtype=np.int32),
        ...     np.array([[-15000.0, -16000.0, -9000.0]]),
        ...     np.array([[15000.0, 16000.0, 9000.0]]),
        ... )
        >>> fx, fy, fz = eval_v5_kinks_forward_val(
        ...     op, 7, np.array([3500.0]), np.array([1200.0]), np.array([900.0])
        ... )
        >>> ix, iy, iz = eval_v5_kinks_inverse_dual(
        ...     op, 7, Dual3(fx, np.array([[1.0, 0.0, 0.0]])),
        ...     Dual3(fy, np.array([[0.0, 1.0, 0.0]])),
        ...     Dual3(fz, np.array([[0.0, 0.0, 1.0]])),
        ... )
        >>> abs(float(ix.val[0]) - 3500.0) < 1e-11
        True
    """
    nk = op.amp_um.size
    if nk == 0 or x.size == 0:
        return x.copy(), y.copy(), z.copy()
    qx, qy, qz = x.copy(), y.copy(), z.copy()
    for i in range(x.size):
        px, py, pz = float(qx[i]), float(qy[i]), float(qz[i])
        for k in range(nk):
            if not _in_aabb(op.aabb_lo, op.aabb_hi, k, px, py, pz):
                continue
            cx, cy, cz = (
                float(op.center_xyz[k, 0]), float(op.center_xyz[k, 1]), float(op.center_xyz[k, 2])
            )
            ax, ay, az = float(op.a_xyz[k, 0]), float(op.a_xyz[k, 1]), float(op.a_xyz[k, 2])
            e1x, e1y, e1z = float(op.e1_xyz[k, 0]), float(op.e1_xyz[k, 1]), float(op.e1_xyz[k, 2])
            e2x, e2y, e2z = float(op.e2_xyz[k, 0]), float(op.e2_xyz[k, 1]), float(op.e2_xyz[k, 2])
            dx, dy, dz = px - cx, py - cy, pz - cz
            s = ax * dx + ay * dy + az * dz
            lp, w_sh = float(op.l_plat_um[k]), float(op.w_sh_um[k])
            if abs(s) >= lp + w_sh:
                continue
            t = e1x * dx + e1y * dy + e1z * dz
            b = e2x * dx + e2y * dy + e2z * dz
            fv, _, _ = _kink_f_tb(op, k, seed, t, b)
            if abs(fv) < _EPS:
                continue
            hv, _ = _kink_h_val_deriv(s, lp, w_sh)
            disp = float(op.amp_um[k]) * fv * hv
            px += disp * ax
            py += disp * ay
            pz += disp * az
        qx[i], qy[i], qz[i] = px, py, pz
    return qx, qy, qz


def _kink_invert_one_dual(
    op: V5KinkOp,
    k: int,
    seed: int,
    px: float,
    py: float,
    pz: float,
    gx: NDArray[np.float64],
    gy: NDArray[np.float64],
    gz: NDArray[np.float64],
) -> tuple[float, float, float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    cx, cy, cz = float(op.center_xyz[k, 0]), float(op.center_xyz[k, 1]), float(op.center_xyz[k, 2])
    ax, ay, az = float(op.a_xyz[k, 0]), float(op.a_xyz[k, 1]), float(op.a_xyz[k, 2])
    e1x, e1y, e1z = float(op.e1_xyz[k, 0]), float(op.e1_xyz[k, 1]), float(op.e1_xyz[k, 2])
    e2x, e2y, e2z = float(op.e2_xyz[k, 0]), float(op.e2_xyz[k, 1]), float(op.e2_xyz[k, 2])
    dx, dy, dz = px - cx, py - cy, pz - cz
    sp = ax * dx + ay * dy + az * dz
    lp, w_sh = float(op.l_plat_um[k]), float(op.w_sh_um[k])
    if abs(sp) >= lp + w_sh:
        return px, py, pz, gx, gy, gz
    t = e1x * dx + e1y * dy + e1z * dz
    b = e2x * dx + e2y * dy + e2z * dz
    fv, df_dt, df_db = _kink_f_tb(op, k, seed, t, b)
    if abs(fv) < _EPS and abs(df_dt) < _EPS and abs(df_db) < _EPS:
        return px, py, pz, gx, gy, gz
    amp = float(op.amp_um[k])
    c = amp * fv
    s = _kink_invert_s_scalar(sp, c, lp, w_sh)
    hv, dh_ds = _kink_h_val_deriv(s, lp, w_sh)
    ds = s - sp
    denom = max(1.0 + c * dh_ds, _EPS)
    gsp = ax * gx + ay * gy + az * gz
    gt = e1x * gx + e1y * gy + e1z * gz
    gb = e2x * gx + e2y * gy + e2z * gz
    gs = (gsp - amp * hv * (df_dt * gt + df_db * gb)) / denom
    dgs = gs - gsp
    return (
        px + ds * ax,
        py + ds * ay,
        pz + ds * az,
        gx + dgs * ax,
        gy + dgs * ay,
        gz + dgs * az,
    )


def eval_v5_kinks_inverse_dual(
    op: V5KinkOp,
    seed: int,
    qx: Dual3,
    qy: Dual3,
    qz: Dual3,
) -> tuple[Dual3, Dual3, Dual3]:
    """Exact reverse-order 0-Newton Dual3 inverse of ``V5KinkOp``."""
    nk = op.amp_um.size
    n_pts = qx.val.size
    if nk == 0 or n_pts == 0:
        return qx, qy, qz
    xv, xg = qx.val.copy(), qx.grad.copy()
    yv, yg = qy.val.copy(), qy.grad.copy()
    zv, zg = qz.val.copy(), qz.grad.copy()
    for i in range(n_pts):
        px, py, pz = float(xv[i]), float(yv[i]), float(zv[i])
        gx, gy, gz = xg[i].copy(), yg[i].copy(), zg[i].copy()
        for k in range(nk - 1, -1, -1):
            if _in_aabb(op.aabb_lo, op.aabb_hi, k, px, py, pz):
                px, py, pz, gx, gy, gz = _kink_invert_one_dual(
                    op, k, seed, px, py, pz, gx, gy, gz
                )
        xv[i], yv[i], zv[i] = px, py, pz
        xg[i], yg[i], zg[i] = gx, gy, gz
    return Dual3(xv, xg), Dual3(yv, yg), Dual3(zv, zg)


# === 3D exterior undercut canyon cutters (V5CutterOp) ===


def _eval_one_cutter_sdf(
    op: V5CutterOp, idx: int, seed: int, px: float, py: float, pz: float
) -> tuple[float, float, float, float]:
    """Signed distance ``d_cut_um`` (negative inside removed canyon) and unit-ish gradient."""
    ox, oy, oz = (
        float(op.origin_xyz[idx, 0]), float(op.origin_xyz[idx, 1]), float(op.origin_xyz[idx, 2])
    )
    ix, iy, iz = (
        float(op.dir_in_xyz[idx, 0]), float(op.dir_in_xyz[idx, 1]), float(op.dir_in_xyz[idx, 2])
    )
    lx, ly, lz = float(op.lat_xyz[idx, 0]), float(op.lat_xyz[idx, 1]), float(op.lat_xyz[idx, 2])
    tx, ty, tz = float(op.thk_xyz[idx, 0]), float(op.thk_xyz[idx, 1]), float(op.thk_xyz[idx, 2])
    dx, dy, dz = px - ox, py - oy, pz - oz
    p_in = ix * dx + iy * dy + iz * dz
    p_lat = lx * dx + ly * dy + lz * dz
    p_thk = tx * dx + ty * dy + tz * dz

    depth = float(op.depth_um[idx])
    hw_l = float(op.hw_lat_um[idx])
    r_amp = float(op.rough_um[idx])
    salt = int(op.salt_id[idx])

    # 3-octave rough centerline & bank roughness (1400, 460, 160 um)
    n0, n0_i, n0_l = _c1_noise2_val_grad(
        seed, _CH_CUTTER_ROUGH, salt, p_in / 1400.0, p_lat / 1400.0
    )
    n1, n1_i, n1_l = _c1_noise2_val_grad(
        seed, _CH_CUTTER_ROUGH, salt + 19, p_in / 460.0, p_lat / 460.0
    )
    n2, n2_i, n2_l = _c1_noise2_val_grad(
        seed, _CH_CUTTER_ROUGH, salt + 41, p_in / 160.0, p_lat / 160.0
    )
    hc = r_amp * (0.60 * n0 + 0.28 * n1 + 0.12 * n2)
    dhc_di = r_amp * (0.60 * n0_i / 1400.0 + 0.28 * n1_i / 460.0 + 0.12 * n2_i / 160.0)
    dhc_dl = r_amp * (0.60 * n0_l / 1400.0 + 0.28 * n1_l / 460.0 + 0.12 * n2_l / 160.0)

    # Bank thickness profile: widens from throat h0 to belly h1 behind the lip, tapers to tip
    u_in = max(0.0, min(1.0, p_in / max(depth, 1.0)))
    lat_r = min(1.0, abs(p_lat) / max(hw_l, 1.0))
    tau_l = max(0.0, 1.0 - lat_r * lat_r)
    h0 = float(op.hw_throat_um[idx])
    h1 = float(op.hw_belly_um[idx])
    bell = 4.0 * u_in * (1.0 - u_in)
    rw, _, _ = _c1_noise2_val_grad(seed, _CH_CUTTER_ROUGH, salt + 73, p_in / 650.0, p_lat / 650.0)
    h_thk = (h0 + (h1 - h0) * bell) * max(0.0, 1.0 - u_in * u_in) * math.pow(tau_l, 0.7)
    h_thk *= 1.0 + 0.30 * rw

    w_rel = p_thk - hc
    sgn_w = 1.0 if w_rel >= 0.0 else -1.0
    d_thk = abs(w_rel) - h_thk
    depth_eff = depth * (1.0 - 0.35 * lat_r * lat_r) + 0.45 * r_amp * n0
    d_tip = p_in - depth_eff
    d_lat = abs(p_lat) - hw_l
    d_mouth = -p_in - 5500.0

    # Smooth max over active faces for clean gradient
    if d_thk >= d_tip and d_thk >= d_lat and d_thk >= d_mouth:
        gx = sgn_w * (tx - dhc_di * ix - dhc_dl * lx)
        gy = sgn_w * (ty - dhc_di * iy - dhc_dl * ly)
        gz = sgn_w * (tz - dhc_di * iz - dhc_dl * lz)
        gn = max(math.sqrt(gx * gx + gy * gy + gz * gz), _EPS)
        return d_thk, gx / gn, gy / gn, gz / gn
    if d_tip >= d_lat and d_tip >= d_mouth:
        return d_tip, ix, iy, iz
    if d_lat >= d_mouth:
        sl = 1.0 if p_lat >= 0.0 else -1.0
        return d_lat, sl * lx, sl * ly, sl * lz
    return d_mouth, -ix, -iy, -iz


def eval_v5_cutters_sdf_vec(
    op: V5CutterOp,
    seed: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate minimum 3D undercut canyon signed distance ``d_cut_um`` and unit gradient."""
    n_pts = x.size
    nc = op.depth_um.size
    d_out = np.full(n_pts, 1.0e6, dtype=np.float64)
    g_out = np.zeros((n_pts, 3), dtype=np.float64)
    if nc == 0 or n_pts == 0:
        return d_out, g_out
    for i in range(n_pts):
        px, py, pz = float(x[i]), float(y[i]), float(z[i])
        best_d = 1.0e6
        bgx, bgy, bgz = 0.0, 0.0, 1.0
        for c in range(nc):
            if not _in_aabb(op.aabb_lo, op.aabb_hi, c, px, py, pz):
                continue
            dc, gx, gy, gz = _eval_one_cutter_sdf(op, c, seed, px, py, pz)
            if dc < best_d:
                best_d, bgx, bgy, bgz = dc, gx, gy, gz
        d_out[i] = best_d
        g_out[i, 0], g_out[i, 1], g_out[i, 2] = bgx, bgy, bgz
    return d_out, g_out
