"""V5 coupled 3D continuum folds, oblique GHSS trains, drag-folded tears, and anastomosing warp.

Implements the four exact, bijective/bank-disjoint physical operators of V5 strictly in float64,
mirrored bit-for-bit in ``src/vesuvius_synth/native/scroll_v5_folds.h``:
- ``V5BendOp``: compact arbitrary-axis 3D Rodrigues packet bends (exact ``det J == 1``, closed-form
  0-Newton inverse via ``-A``) generating 45-110 deg recumbent folds and organic en-face patches
  in XY, XZ, and YZ with gradual fibrous transition rims.
- ``V5GhssOp``: oblique generalized heterogeneous simple shear trains (aperiodic C1 S/Z accordion
  folds and sheath swirls, guaranteed ``det J = 1 + h_s >= 0.25`` via safeguarded 1D Newton).
- ``V5TearOp``: localized drag-folded widening tapered fractures (exact rational-quadratic inverse,
  0 Newton iterations) displacing crossing fibre rows across widening 0..700 um fissures.
- ``V5PacketWarpOp``: 2-octave seam-free monotone slot-space warp ``W_p(kappa; phi, z)`` creating
  wispy anastomosing multi-wrap air webs with guaranteed ``dWp/dkappa >= 0.35``.

File map:
- Constants & records: V5BendOp, V5GhssOp, V5TearOp, V5PacketWarpOp, V5StackOp.
- Quintic bump & rational quadratic: exact C2 weights, derivatives, and quadratic inverses.
- Compact 3D bends (T_i): forward and exact Dual3 closed-form inverse.
- Oblique GHSS folds (S_i): forward and exact Dual3 safeguarded 1D Newton inverse.
- Drag-folded widening tears (F_i): forward and exact Dual3 rational-quadratic inverse.
- Monotone slot packet warp (W_p): forward value/grad and exact safeguarded 1D Newton inverse.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import Dual3
from vesuvius_ct_synth.scroll.stack_ops import (
    counter_hash_scalar as _hash_u64,
)
from vesuvius_ct_synth.scroll.v3_buckling import (
    eval_fbm_2d_6oct_scalar,
    eval_z_hinge_profile,
)
from vesuvius_ct_synth.scroll.v5_kinks import (
    V5CutterOp,
    V5KinkOp,
    empty_v5_cutters,
    empty_v5_kinks,
)
from vesuvius_ct_synth.scroll.v5_ribbons import (
    V5RibbonBlockOp,
    empty_v5_ribbons,
)
from vesuvius_ct_synth.stateless_fields import FieldChannel

# === Constants & records ===

_TWO_PI: Final[float] = 2.0 * math.pi
_INV_TWO_PI: Final[float] = 1.0 / _TWO_PI
_EPS: Final[float] = 1.0e-12
_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_NEWTON_TOL_UM: Final[float] = 1.0e-13
_NEWTON_TOL_KAPPA: Final[float] = 1.0e-13
_GHSS_KIND_S_FOLD: Final[int] = 0
_GHSS_KIND_SWIRL: Final[int] = 1


@dataclass(frozen=True, slots=True)
class V5BendOp:
    """Compact arbitrary-axis 3D Rodrigues packet bends (exact ``det J == 1``, 0-Newton inverse)."""

    center_xyz: NDArray[np.float64]  # (B, 3) um
    axis_xyz: NDArray[np.float64]  # (B, 3) unit hinge axis a
    angle_rad: NDArray[np.float64]  # (B,) peak rotation A rad
    r_in_um: NDArray[np.float64]  # (B,) inner core radius R_i
    r_out_um: NDArray[np.float64]  # (B,) outer support radius R_o
    l_in_um: NDArray[np.float64]  # (B,) inner axial half-length L_i
    l_out_um: NDArray[np.float64]  # (B,) outer axial half-length L_o
    aabb_lo: NDArray[np.float64]  # (B, 3) conservative world-space AABB lo
    aabb_hi: NDArray[np.float64]  # (B, 3) conservative world-space AABB hi


@dataclass(frozen=True, slots=True)
class V5GhssOp:
    """Oblique generalized heterogeneous simple shear train (``1 + h_s >= 0.25`` everywhere)."""

    kind: NDArray[np.int32]  # (G,) 0=S_FOLD (Z hinge), 1=SWIRL (radial bump)
    salt_id: NDArray[np.int32]  # (G,) deterministic knot salt for Z(tau)
    center_xyz: NDArray[np.float64]  # (G, 3) um
    a_xyz: NDArray[np.float64]  # (G, 3) unit shear direction a
    e1_xyz: NDArray[np.float64]  # (G, 3) unit profile direction e1
    e2_xyz: NDArray[np.float64]  # (G, 3) unit transverse direction e2
    amp_um: NDArray[np.float64]  # (G,) peak shear displacement A um
    wl_um: NDArray[np.float64]  # (G,) fold wavelength lambda_f or swirl w1 um
    w2_um: NDArray[np.float64]  # (G,) transverse half-width L_p2 or swirl w2 um
    ls_um: NDArray[np.float64]  # (G,) axial decay half-length L_s >= 2.55 * |A|
    b_ref: NDArray[np.float64]  # (G,) Z(tau) hinge fillet parameter
    aabb_lo: NDArray[np.float64]  # (G, 3) output-space AABB lo
    aabb_hi: NDArray[np.float64]  # (G, 3) output-space AABB hi


@dataclass(frozen=True, slots=True)
class V5TearOp:
    """Localized drag-folded widening tapered fractures (exact rational-quadratic inverse)."""

    center_xyz: NDArray[np.float64]  # (F, 3) um
    a_xyz: NDArray[np.float64]  # (F, 3) unit slip direction in plane
    b_xyz: NDArray[np.float64]  # (F, 3) unit second tangent in plane
    n_xyz: NDArray[np.float64]  # (F, 3) unit fault plane normal
    half_len_a: NDArray[np.float64]  # (F,) half-length L along slip a
    half_len_b: NDArray[np.float64]  # (F,) half-width B along tangent b
    drag_w: NDArray[np.float64]  # (F,) drag decay scale H_d along normal
    slip_s0: NDArray[np.float64]  # (F,) total relative slip s_0 (|s_0/2| <= 0.35 * L)
    open_peak: NDArray[np.float64]  # (F,) peak opening A_0 um
    open_asym: NDArray[np.float64]  # (F,) asymmetry share alpha in [0.25, 0.75]
    rough_amp: NDArray[np.float64]  # (F,) bank opening roughness fraction (0..0.35)
    salt_id: NDArray[np.int32]  # (F,) fBm roughness salt
    aabb_lo: NDArray[np.float64]  # (F, 3) world-space AABB lo
    aabb_hi: NDArray[np.float64]  # (F, 3) world-space AABB hi


@dataclass(frozen=True, slots=True)
class V5PacketWarpOp:
    """Two-octave seam-free monotone slot-space packet warp ``W_p(kappa; phi, z)``."""

    enabled: bool
    delta0: float  # fine pair-coupled knot spacing in wraps (e.g. 2.0)
    amp0: float  # fine amplitude in wraps
    cell_xy0: float  # fine in-sheet correlation length um
    cell_z0: float  # fine axial correlation length um
    delta1: float  # packet-scale knot spacing in wraps (e.g. 5.0)
    amp1: float  # packet-scale amplitude in wraps
    cell_xy1: float  # packet in-sheet correlation length um
    cell_z1: float  # packet axial correlation length um
    calm_cell_xy: float  # macro calm/crumpled modulation cell um
    calm_cell_z: float  # macro calm/crumpled axial cell um
    r_inner_um: float  # spiral inner radius um (for seam-free 3D ring coords)
    r_outer_um: float  # spiral outer radius um
    n_turns: int


@dataclass(frozen=True, slots=True)
class V5StackOp:
    """Complete immutable V5 continuum operator bundle attached to ``V2DestructionStack``."""

    enabled: bool
    bends: V5BendOp
    ghss: V5GhssOp
    tears: V5TearOp
    packet_warp: V5PacketWarpOp
    kinks: V5KinkOp = field(default_factory=empty_v5_kinks)
    cutters: V5CutterOp = field(default_factory=empty_v5_cutters)
    ribbons: V5RibbonBlockOp = field(default_factory=empty_v5_ribbons)

    def nbytes(self) -> int:
        """Exact resident byte size of V5 operator arrays."""
        if not self.enabled:
            return 0
        b = self.bends
        g = self.ghss
        t = self.tears
        arrs = (
            b.center_xyz, b.axis_xyz, b.angle_rad, b.r_in_um, b.r_out_um,
            b.l_in_um, b.l_out_um, b.aabb_lo, b.aabb_hi,
            g.kind, g.salt_id, g.center_xyz, g.a_xyz, g.e1_xyz, g.e2_xyz,
            g.amp_um, g.wl_um, g.w2_um, g.ls_um, g.b_ref, g.aabb_lo, g.aabb_hi,
            t.center_xyz, t.a_xyz, t.b_xyz, t.n_xyz, t.half_len_a, t.half_len_b,
            t.drag_w, t.slip_s0, t.open_peak, t.open_asym, t.rough_amp,
            t.salt_id, t.aabb_lo, t.aabb_hi,
        )
        return (
            int(sum(a.nbytes for a in arrs))
            + self.kinks.nbytes()
            + self.cutters.nbytes()
            + self.ribbons.nbytes_serialized()
        )


def empty_v5_stack() -> V5StackOp:
    """Return a disabled zero-op ``V5StackOp`` for V3/V4 scrolls."""
    e0 = np.empty(0, dtype=np.float64)
    e03 = np.empty((0, 3), dtype=np.float64)
    ei0 = np.empty(0, dtype=np.int32)
    return V5StackOp(
        enabled=False,
        bends=V5BendOp(e03, e03, e0, e0, e0, e0, e0, e03, e03),
        ghss=V5GhssOp(ei0, ei0, e03, e03, e03, e03, e0, e0, e0, e0, e0, e03, e03),
        tears=V5TearOp(e03, e03, e03, e03, e0, e0, e0, e0, e0, e0, e0, ei0, e03, e03),
        packet_warp=V5PacketWarpOp(
            enabled=False, delta0=2.0, amp0=0.0, cell_xy0=500.0, cell_z0=600.0,
            delta1=5.0, amp1=0.0, cell_xy1=1200.0, cell_z1=1500.0,
            calm_cell_xy=4000.0, calm_cell_z=5000.0, r_inner_um=400.0,
            r_outer_um=20000.0, n_turns=120,
        ),
    )


# === Quintic bump & rational quadratic ===


def _quintic_w(t: float) -> tuple[float, float]:
    """C2 decreasing quintic bump ``W(t) = 1 - (6t^5 - 15t^4 + 10t^3)`` and ``dW/dt``."""
    if t <= 0.0:
        return 1.0, 0.0
    if t >= 1.0:
        return 0.0, 0.0
    t2 = t * t
    t3 = t2 * t
    w = 1.0 - t3 * (10.0 + t * (-15.0 + 6.0 * t))
    om = 1.0 - t
    dw = -30.0 * t2 * om * om
    return w, dw


def _rq_fwd(x: float, x0: float, x1: float, y0: float, y1: float) -> tuple[float, float, float]:
    """Rational quadratic with unit endpoint slopes ``m0=m1=1``: ``(y, dy/dx, dy/dy1_or_y0)``."""
    h = x1 - x0
    dy = y1 - y0
    delta = dy / h
    t = (x - x0) / h
    om = 1.0 - t
    p = t * om
    dq = delta + (2.0 - 2.0 * delta) * p
    nq = delta * t * t + p
    y = y0 + dy * (nq / dq)
    dy_dx = (delta * delta * (t * t + 2.0 * delta * p + om * om)) / (dq * dq)
    # Derivative wrt moving knot (d_shift when y0=x0, y1=d or y0=d, y1=x1)
    # Exact: for y1 moving (y0 fixed): dy/dy1 = (nq/dq) + dy * d(nq/dq)/ddelta / h
    dnq_dd = t * t
    ddq_dd = 1.0 - 2.0 * p
    d_rat_dd = (dnq_dd * dq - nq * ddq_dd) / (dq * dq)
    dy_dy1 = (nq / dq) + delta * d_rat_dd
    return y, dy_dx, dy_dy1


def _rq_inv(y: float, x0: float, x1: float, y0: float, y1: float) -> tuple[float, float, float]:
    """Exact cancellation-free inverse of ``_rq_fwd`` returning ``(x, dy/dx, dy/dy1)``."""
    h = x1 - x0
    dy = y1 - y0
    delta = dy / h
    u = (y - y0) / dy
    if u <= 0.0:
        return x0, 1.0, 0.0
    if u >= 1.0:
        return x1, 1.0, 1.0
    # Solve (delta - 1 - u*(2 - 2*delta))*t^2 + (1 - u*(2 - 2*delta))*t - u*delta = 0
    k = 2.0 * (1.0 - delta)
    qa = (delta - 1.0) + u * k
    qb = 1.0 - u * k
    qc = -u * delta
    disc = max(0.0, qb * qb - 4.0 * qa * qc)
    sq = math.sqrt(disc)
    if qb >= 0.0:
        t = (2.0 * (-qc)) / max(qb + sq, _EPS)
    elif abs(qa) > 1.0e-30:
        t = (-qb + sq) / (2.0 * qa)
    else:
        t = u
    t = 0.0 if t < 0.0 else (1.0 if t > 1.0 else t)
    x = x0 + h * t
    _, dy_dx, dy_dy1 = _rq_fwd(x, x0, x1, y0, y1)
    return x, dy_dx, dy_dy1


def _in_aabb(
    aabb_lo: NDArray[np.float64],
    aabb_hi: NDArray[np.float64],
    i: int,
    x: float,
    y: float,
    z: float,
) -> bool:
    return (
        float(aabb_lo[i, 0]) <= x <= float(aabb_hi[i, 0])
        and float(aabb_lo[i, 1]) <= y <= float(aabb_hi[i, 1])
        and float(aabb_lo[i, 2]) <= z <= float(aabb_hi[i, 2])
    )


def _row3(arr: NDArray[np.float64], idx: int) -> tuple[float, float, float]:
    return float(arr[idx, 0]), float(arr[idx, 1]), float(arr[idx, 2])


# === Compact 3D bends (T_i, exact det J == 1) ===


def _bend_apply_pt(
    op: V5BendOp,
    idx: int,
    px: float,
    py: float,
    pz: float,
    sign: float,
) -> tuple[float, float, float, bool]:
    """Apply one compact 3D Rodrigues bend forward (``sign=+1``) or inverse (``sign=-1``)."""
    cx, cy, cz = _row3(op.center_xyz, idx)
    ax, ay, az = _row3(op.axis_xyz, idx)
    dx, dy, dz = px - cx, py - cy, pz - cz
    za = ax * dx + ay * dy + az * dz
    lo = float(op.l_out_um[idx])
    if abs(za) >= lo:
        return px, py, pz, False
    rx, ry, rz = dx - ax * za, dy - ay * za, dz - az * za
    r2 = rx * rx + ry * ry + rz * rz
    ro = float(op.r_out_um[idx])
    if r2 >= ro * ro:
        return px, py, pz, False
    ri = float(op.r_in_um[idx])
    li = float(op.l_in_um[idx])
    tr = (r2 - ri * ri) / max(ro * ro - ri * ri, _EPS)
    tz = (za * za - li * li) / max(lo * lo - li * li, _EPS)
    wr, _ = _quintic_w(tr)
    wz, _ = _quintic_w(tz)
    th = sign * float(op.angle_rad[idx]) * wr * wz
    if abs(th) < _EPS:
        return px, py, pz, False
    cs, sn = math.cos(th), math.sin(th)
    kx, ky, kz = ay * rz - az * ry, az * rx - ax * rz, ax * ry - ay * rx
    qrx = cs * rx + sn * kx
    qry = cs * ry + sn * ky
    qrz = cs * rz + sn * kz
    return cx + ax * za + qrx, cy + ay * za + qry, cz + az * za + qrz, True


def eval_v5_bends_forward_val(
    op: V5BendOp,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Apply forward chain of compact 3D bends (exact ``det J == 1``).

    Examples:
        >>> op = V5BendOp(
        ...     np.array([[0.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 1.0]]), np.array([1.2]),
        ...     np.array([1000.0]), np.array([5000.0]), np.array([1000.0]), np.array([5000.0]),
        ...     np.array([[-5000.0, -5000.0, -5000.0]]), np.array([[5000.0, 5000.0, 5000.0]]),
        ... )
        >>> fx, fy, fz = eval_v5_bends_forward_val(
        ...     op, np.array([500.0]), np.array([200.0]), np.array([100.0])
        ... )
        >>> ix, iy, iz = eval_v5_bends_inverse_dual(
        ...     op, Dual3(fx, np.array([[1.0, 0.0, 0.0]])),
        ...     Dual3(fy, np.array([[0.0, 1.0, 0.0]])),
        ...     Dual3(fz, np.array([[0.0, 0.0, 1.0]])),
        ... )
        >>> abs(float(ix.val[0]) - 500.0) < 1e-11 and abs(float(iy.val[0]) - 200.0) < 1e-11
        True
    """
    nb = op.angle_rad.size
    if nb == 0 or x.size == 0:
        return x.copy(), y.copy(), z.copy()
    qx, qy, qz = x.copy(), y.copy(), z.copy()
    for i in range(x.size):
        px, py, pz = float(qx[i]), float(qy[i]), float(qz[i])
        for b in range(nb):
            if _in_aabb(op.aabb_lo, op.aabb_hi, b, px, py, pz):
                px, py, pz, _ = _bend_apply_pt(op, b, px, py, pz, 1.0)
        qx[i], qy[i], qz[i] = px, py, pz
    return qx, qy, qz


def _bend_invert_one_dual(
    op: V5BendOp,
    idx: int,
    px: float,
    py: float,
    pz: float,
    gx: NDArray[np.float64],
    gy: NDArray[np.float64],
    gz: NDArray[np.float64],
) -> tuple[float, float, float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Invert one compact 3D bend and propacheck exact analytical ``Dual3`` world gradients."""
    cx, cy, cz = _row3(op.center_xyz, idx)
    ax, ay, az = _row3(op.axis_xyz, idx)
    dx, dy, dz = px - cx, py - cy, pz - cz
    za = ax * dx + ay * dy + az * dz
    lo = float(op.l_out_um[idx])
    if abs(za) >= lo:
        return px, py, pz, gx, gy, gz
    rx, ry, rz = dx - ax * za, dy - ay * za, dz - az * za
    r2 = rx * rx + ry * ry + rz * rz
    ro = float(op.r_out_um[idx])
    if r2 >= ro * ro:
        return px, py, pz, gx, gy, gz
    ri, li = float(op.r_in_um[idx]), float(op.l_in_um[idx])
    inv_dr = 1.0 / max(ro * ro - ri * ri, _EPS)
    inv_dz = 1.0 / max(lo * lo - li * li, _EPS)
    wr, dwr = _quintic_w((r2 - ri * ri) * inv_dr)
    wz, dwz = _quintic_w((za * za - li * li) * inv_dz)
    ang = -float(op.angle_rad[idx])
    th = ang * wr * wz
    if abs(th) < _EPS:
        return px, py, pz, gx, gy, gz
    cs, sn = math.cos(th), math.sin(th)
    kx, ky, kz = ay * rz - az * ry, az * rx - ax * rz, ax * ry - ay * rx
    qrx, qry, qrz = cs * rx + sn * kx, cs * ry + sn * ky, cs * rz + sn * kz
    nx, ny, nz = cx + ax * za + qrx, cy + ay * za + qry, cz + az * za + qrz

    # Exact Jacobian J = Q_a(th) + (a x Q_a r) * (grad_x th)^T applied to incoming (gx, gy, gz)
    wx, wy, wz_v = ay * qrz - az * qry, az * qrx - ax * qrz, ax * qry - ay * qrx
    c_r = ang * wz * dwr * inv_dr * 2.0
    c_z = ang * wr * dwz * inv_dz * 2.0 * za
    gth_x = c_r * rx + c_z * ax
    gth_y = c_r * ry + c_z * ay
    gth_z = c_r * rz + c_z * az
    # Rodrigues Q_a acting on incoming gradient columns G = [gx; gy; gz] (3x3)
    dot_a = ax * gx + ay * gy + az * gz
    cr_x = ay * gz - az * gy
    cr_y = az * gx - ax * gz
    cr_z = ax * gy - ay * gx
    gth_dot = gth_x * gx + gth_y * gy + gth_z * gz
    om_c = 1.0 - cs
    ngx = cs * gx + sn * cr_x + om_c * ax * dot_a + wx * gth_dot
    ngy = cs * gy + sn * cr_y + om_c * ay * dot_a + wy * gth_dot
    ngz = cs * gz + sn * cr_z + om_c * az * dot_a + wz_v * gth_dot
    return nx, ny, nz, ngx, ngy, ngz


def eval_v5_bends_inverse_dual(
    op: V5BendOp,
    qx: Dual3,
    qy: Dual3,
    qz: Dual3,
) -> tuple[Dual3, Dual3, Dual3]:
    """Exact reverse-order closed-form inverse of ``V5BendOp`` with ``Dual3`` Jacobians."""
    nb = op.angle_rad.size
    n_pts = qx.val.size
    if nb == 0 or n_pts == 0:
        return qx, qy, qz
    xv, xg = qx.val.copy(), qx.grad.copy()
    yv, yg = qy.val.copy(), qy.grad.copy()
    zv, zg = qz.val.copy(), qz.grad.copy()
    for i in range(n_pts):
        px, py, pz = float(xv[i]), float(yv[i]), float(zv[i])
        gx, gy, gz = xg[i].copy(), yg[i].copy(), zg[i].copy()
        for b in range(nb - 1, -1, -1):
            if _in_aabb(op.aabb_lo, op.aabb_hi, b, px, py, pz):
                px, py, pz, gx, gy, gz = _bend_invert_one_dual(op, b, px, py, pz, gx, gy, gz)
        xv[i], yv[i], zv[i] = px, py, pz
        xg[i], yg[i], zg[i] = gx, gy, gz
    return Dual3(xv, xg), Dual3(yv, yg), Dual3(zv, zg)


# === Oblique GHSS folds (S_i, det J >= 0.25) ===


def _ghss_profile_p(
    op: V5GhssOp,
    idx: int,
    seed: int,
    p1: float,
    p2: float,
) -> tuple[float, float, float]:
    """Evaluate transverse profile ``P(p1, p2)`` and ``(dP/dp1, dP/dp2)``."""
    wl = float(op.wl_um[idx])
    w2 = float(op.w2_um[idx])
    if int(op.kind[idx]) == _GHSS_KIND_SWIRL:
        u1 = p1 / wl
        u2 = p2 / w2
        r2 = u1 * u1 + u2 * u2
        if r2 >= 1.0:
            return 0.0, 0.0, 0.0
        w, dw = _quintic_w(r2)
        return w, dw * (2.0 * u1 / wl), dw * (2.0 * u2 / w2)
    # Aperiodic C1 S/Z fold train along p1 modulated smoothly in p2
    u2 = p2 / w2
    if abs(u2) >= 1.0:
        return 0.0, 0.0, 0.0
    env2, denv2 = _quintic_w(u2 * u2)
    de2_dp2 = denv2 * (2.0 * u2 / w2)
    # Gentle curved hinge line shift along p2
    tau = p1 / wl + 0.14 * math.sin(1.8 * u2)
    dtau_dp2 = 0.14 * 1.8 * math.cos(1.8 * u2) / w2
    zv, dz, _, _, _, _ = eval_z_hinge_profile(seed, int(op.salt_id[idx]), tau, float(op.b_ref[idx]))
    # Smoothly bound p1 support to +/- 2.6 wavelengths so AABB is tight
    u1 = p1 / (2.6 * wl)
    if abs(u1) >= 1.0:
        return 0.0, 0.0, 0.0
    env1, denv1 = _quintic_w(u1 * u1)
    de1_dp1 = denv1 * (2.0 * u1 / (2.6 * wl))
    val = zv * env1 * env2
    dp1 = ((dz / wl) * env1 + zv * de1_dp1) * env2
    dp2 = (dz * dtau_dp2 * env2 + zv * de2_dp2) * env1
    return val, dp1, dp2


def eval_v5_ghss_forward_val(
    op: V5GhssOp,
    seed: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Apply forward oblique GHSS fold train (``1 + h_s >= 0.25`` everywhere)."""
    ng = op.amp_um.size
    if ng == 0 or x.size == 0:
        return x.copy(), y.copy(), z.copy()
    qx, qy, qz = x.copy(), y.copy(), z.copy()
    for i in range(x.size):
        px, py, pz = float(qx[i]), float(qy[i]), float(qz[i])
        for g in range(ng):
            if not _in_aabb(op.aabb_lo, op.aabb_hi, g, px, py, pz):
                continue
            dx = px - float(op.center_xyz[g, 0])
            dy = py - float(op.center_xyz[g, 1])
            dz = pz - float(op.center_xyz[g, 2])
            ax, ay, az = float(op.a_xyz[g, 0]), float(op.a_xyz[g, 1]), float(op.a_xyz[g, 2])
            s = ax * dx + ay * dy + az * dz
            ls = float(op.ls_um[g])
            if abs(s) >= ls:
                continue
            e1x, e1y, e1z = _row3(op.e1_xyz, g)
            e2x, e2y, e2z = _row3(op.e2_xyz, g)
            p1 = e1x * dx + e1y * dy + e1z * dz
            p2 = e2x * dx + e2y * dy + e2z * dz
            prof, _, _ = _ghss_profile_p(op, g, seed, p1, p2)
            if abs(prof) < _EPS:
                continue
            es, _ = _quintic_w((s / ls) ** 2)
            h = float(op.amp_um[g]) * prof * es
            px += ax * h
            py += ay * h
            pz += az * h
        qx[i], qy[i], qz[i] = px, py, pz
    return qx, qy, qz


def _ghss_invert_one_dual(
    op: V5GhssOp,
    g: int,
    seed: int,
    px: float,
    py: float,
    pz: float,
    gx: NDArray[np.float64],
    gy: NDArray[np.float64],
    gz: NDArray[np.float64],
) -> tuple[float, float, float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Safeguarded 1D Newton inverse for one GHSS fold op + exact ``Dual3`` Jacobian."""
    dx = px - float(op.center_xyz[g, 0])
    dy = py - float(op.center_xyz[g, 1])
    dz = pz - float(op.center_xyz[g, 2])
    ax, ay, az = float(op.a_xyz[g, 0]), float(op.a_xyz[g, 1]), float(op.a_xyz[g, 2])
    s_p = ax * dx + ay * dy + az * dz
    ls = float(op.ls_um[g])
    if abs(s_p) >= ls:
        return px, py, pz, gx, gy, gz
    e1x, e1y, e1z = float(op.e1_xyz[g, 0]), float(op.e1_xyz[g, 1]), float(op.e1_xyz[g, 2])
    e2x, e2y, e2z = float(op.e2_xyz[g, 0]), float(op.e2_xyz[g, 1]), float(op.e2_xyz[g, 2])
    p1 = e1x * dx + e1y * dy + e1z * dz
    p2 = e2x * dx + e2y * dy + e2z * dz
    prof, dp1, dp2 = _ghss_profile_p(op, g, seed, p1, p2)
    amp = float(op.amp_um[g])
    ap = amp * prof
    if abs(ap) < _EPS:
        return px, py, pz, gx, gy, gz
    # Solve g(s) = s + ap * W((s/ls)^2) - s_p = 0 in [-ls, ls]
    lo, hi = max(-ls, s_p - abs(ap)), min(ls, s_p + abs(ap))
    s = max(lo, min(hi, s_p - ap * _quintic_w((s_p / ls) ** 2)[0]))
    inv_ls2 = 1.0 / (ls * ls)
    es, des_ds = 0.0, 0.0
    for _ in range(12):
        es, dw = _quintic_w(s * s * inv_ls2)
        des_ds = dw * (2.0 * s * inv_ls2)
        gv = s + ap * es - s_p
        if abs(gv) < _NEWTON_TOL_UM:
            break
        if gv < 0.0:
            lo = s
        else:
            hi = s
        dg = 1.0 + ap * des_ds
        step = gv / max(dg, 0.1)
        if abs(step) < _NEWTON_TOL_UM:
            s -= step
            break
        s_new = s - step
        s = 0.5 * (lo + hi) if (s_new < lo or s_new > hi) else s_new
    es, dw = _quintic_w(s * s * inv_ls2)
    des_ds = dw * (2.0 * s * inv_ls2)
    h = ap * es
    h_s = ap * des_ds
    h_p1 = amp * dp1 * es
    h_p2 = amp * dp2 * es
    gp1 = e1x * gx + e1y * gy + e1z * gz
    gp2 = e2x * gx + e2y * gy + e2z * gz
    gsp = ax * gx + ay * gy + az * gz
    gs = (gsp - h_p1 * gp1 - h_p2 * gp2) / (1.0 + h_s)
    # x = x' - a * h => grad x = grad x' + a * (gs - gsp)
    dgs = gs - gsp
    return px - ax * h, py - ay * h, pz - az * h, gx + ax * dgs, gy + ay * dgs, gz + az * dgs


def eval_v5_ghss_inverse_dual(
    op: V5GhssOp,
    seed: int,
    qx: Dual3,
    qy: Dual3,
    qz: Dual3,
) -> tuple[Dual3, Dual3, Dual3]:
    """Exact reverse-order safeguarded Newton inverse of ``V5GhssOp`` with ``Dual3`` Jacobians."""
    ng = op.amp_um.size
    n_pts = qx.val.size
    if ng == 0 or n_pts == 0:
        return qx, qy, qz
    xv, xg = qx.val.copy(), qx.grad.copy()
    yv, yg = qy.val.copy(), qy.grad.copy()
    zv, zg = qz.val.copy(), qz.grad.copy()
    for i in range(n_pts):
        px, py, pz = float(xv[i]), float(yv[i]), float(zv[i])
        gx, gy, gz = xg[i].copy(), yg[i].copy(), zg[i].copy()
        for g in range(ng - 1, -1, -1):
            if _in_aabb(op.aabb_lo, op.aabb_hi, g, px, py, pz):
                px, py, pz, gx, gy, gz = _ghss_invert_one_dual(op, g, seed, px, py, pz, gx, gy, gz)
        xv[i], yv[i], zv[i] = px, py, pz
        xg[i], yg[i], zg[i] = gx, gy, gz
    return Dual3(xv, xg), Dual3(yv, yg), Dual3(zv, zg)


# === Drag-folded widening tears (F_i, 0-Newton rational-quadratic inverse) ===


def _tear_open_ab(
    op: V5TearOp,
    f: int,
    seed: int,
    a_val: float,
    b_val: float,
) -> tuple[float, float, float, float, float, float]:
    """Evaluate asymmetric rough tapered opening ``(o_pos, o_neg)`` and ``(a, b)`` derivatives."""
    hl_a = float(op.half_len_a[f])
    hl_b = float(op.half_len_b[f])
    ua = a_val / hl_a
    ub = b_val / hl_b
    if abs(ua) >= 1.0 or abs(ub) >= 1.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    wa, dwa = _quintic_w(ua * ua)
    wb, dwb = _quintic_w(ub * ub)
    dwa_da = dwa * (2.0 * ua / hl_a)
    dwb_db = dwb * (2.0 * ub / hl_b)
    a0 = float(op.open_peak[f])
    alpha = float(op.open_asym[f])
    ra = float(op.rough_amp[f])
    base = a0 * wa * wb
    db_da = a0 * dwa_da * wb
    db_db = a0 * wa * dwb_db
    if ra <= 0.0:
        return (
            alpha * base,
            (1.0 - alpha) * base,
            alpha * db_da,
            alpha * db_db,
            (1.0 - alpha) * db_da,
            (1.0 - alpha) * db_db,
        )
    s_id = int(op.salt_id[f])
    np_v, np_a, np_b = eval_fbm_2d_6oct_scalar(
        seed, FieldChannel.V5_CAVERN_OPEN, s_id * 2, a_val, b_val, 1.0
    )
    nn_v, nn_a, nn_b = eval_fbm_2d_6oct_scalar(
        seed, FieldChannel.V5_CAVERN_OPEN, s_id * 2 + 1, a_val, b_val, 1.0
    )
    tp = math.tanh(np_v)
    tn = math.tanh(nn_v)
    mp_raw = 0.88 + 1.15 * ra * tp
    mn_raw = 0.88 + 1.15 * ra * tn
    mp = max(0.0, mp_raw)
    mn = max(0.0, mn_raw)
    dmp_s = (1.15 * ra * (1.0 - tp * tp)) if mp_raw > 0.0 else 0.0
    dmn_s = (1.15 * ra * (1.0 - tn * tn)) if mn_raw > 0.0 else 0.0
    op_v = alpha * base * mp
    on_v = (1.0 - alpha) * base * mn
    op_da = alpha * (db_da * mp + base * dmp_s * np_a)
    op_db = alpha * (db_db * mp + base * dmp_s * np_b)
    on_da = (1.0 - alpha) * (db_da * mn + base * dmn_s * nn_a)
    on_db = (1.0 - alpha) * (db_db * mn + base * dmn_s * nn_b)
    return op_v, on_v, op_da, op_db, on_da, on_db


def _tear_center_w(
    op: V5TearOp,
    f: int,
    seed: int,
    a_val: float,
    b_val: float,
) -> tuple[float, float, float]:
    """Multi-scale meandering C1 tear centerline ``(c_w, dc_w/da, dc_w/db)`` vanishing on rim."""
    ra = float(op.rough_amp[f])
    if ra <= 0.0:
        return 0.0, 0.0, 0.0
    hl_a = float(op.half_len_a[f])
    hl_b = float(op.half_len_b[f])
    ua = a_val / hl_a
    ub = b_val / hl_b
    if abs(ua) >= 1.0 or abs(ub) >= 1.0:
        return 0.0, 0.0, 0.0
    wa, dwa = _quintic_w(ua * ua)
    wb, dwb = _quintic_w(ub * ub)
    dwa_da = dwa * (2.0 * ua / hl_a)
    dwb_db = dwb * (2.0 * ub / hl_b)
    c_amp = min(0.28 * hl_a, max(2.6 * float(op.open_peak[f]) * ra, 2_200.0 * ra))
    s_id = int(op.salt_id[f])
    n0, n0a, n0b = eval_fbm_2d_6oct_scalar(
        seed, FieldChannel.V5_CAVERN_OPEN, s_id * 2 + 100, 0.36 * a_val, 0.36 * b_val, 1.0
    )
    n1, n1a, n1b = eval_fbm_2d_6oct_scalar(
        seed, FieldChannel.V5_CAVERN_OPEN, s_id * 2 + 101, 1.35 * a_val, 1.35 * b_val, 1.0
    )
    nv = 0.72 * n0 + 0.28 * n1
    na = 0.72 * 0.36 * n0a + 0.28 * 1.35 * n1a
    nb = 0.72 * 0.36 * n0b + 0.28 * 1.35 * n1b
    tv = math.tanh(0.90 * nv)
    dtv = 0.90 * (1.0 - tv * tv)
    cw = c_amp * wa * wb * tv
    dc_da = c_amp * wb * (dwa_da * tv + wa * dtv * na)
    dc_db = c_amp * wa * (dwb_db * tv + wb * dtv * nb)
    return cw, dc_da, dc_db


def _tear_apply_one_pt(
    op: V5TearOp,
    f: int,
    seed: int,
    px: float,
    py: float,
    pz: float,
) -> tuple[float, float, float]:
    """Apply one forward V5 meandering drag-folded widening tear to a single point."""
    cx, cy, cz = _row3(op.center_xyz, f)
    dx, dy, dz = px - cx, py - cy, pz - cz
    ax, ay, az = _row3(op.a_xyz, f)
    bx, by, bz = _row3(op.b_xyz, f)
    nx, ny, nz = _row3(op.n_xyz, f)
    a_v = ax * dx + ay * dy + az * dz
    b_v = bx * dx + by * dy + bz * dz
    w_raw = nx * dx + ny * dy + nz * dz
    hl_a, hl_b, hd = float(op.half_len_a[f]), float(op.half_len_b[f]), float(op.drag_w[f])
    if abs(a_v) >= hl_a or abs(b_v) >= hl_b:
        return px, py, pz
    cw0, _, _ = _tear_center_w(op, f, seed, a_v, b_v)
    w_v = w_raw - cw0
    sgn = 1.0 if w_v >= 0.0 else -1.0
    a_p = a_v
    if abs(w_v) < hd and abs(float(op.slip_s0[f])) > _EPS:
        wb, _ = _quintic_w((b_v / hl_b) ** 2)
        ww, _ = _quintic_w((w_v / hd) ** 2)
        d_sig = sgn * 0.5 * float(op.slip_s0[f]) * wb * ww
        if a_v <= 0.0:
            a_p, _, _ = _rq_fwd(a_v, -hl_a, 0.0, -hl_a, d_sig)
        else:
            a_p, _, _ = _rq_fwd(a_v, 0.0, hl_a, d_sig, hl_a)
    op_v, on_v, _, _, _, _ = _tear_open_ab(op, f, seed, a_p, b_v)
    l_rec = max(2.6 * float(op.open_peak[f]), hd)
    w_rel_p = w_v
    if sgn > 0.0 and w_v < l_rec and op_v > _EPS:
        w_rel_p, _, _ = _rq_fwd(w_v, 0.0, l_rec, op_v, l_rec)
    elif sgn < 0.0 and w_v > -l_rec and on_v > _EPS:
        w_rel_p, _, _ = _rq_fwd(w_v, -l_rec, 0.0, -l_rec, -on_v)
    cw1, _, _ = _tear_center_w(op, f, seed, a_p, b_v)
    w_p = w_rel_p + cw1
    return (
        cx + a_p * ax + b_v * bx + w_p * nx,
        cy + a_p * ay + b_v * by + w_p * ny,
        cz + a_p * az + b_v * bz + w_p * nz,
    )


def eval_v5_tears_forward_val(
    op: V5TearOp,
    seed: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Apply forward localized drag-folded widening tears (disjoint bank images)."""
    nf = op.open_peak.size
    if nf == 0 or x.size == 0:
        return x.copy(), y.copy(), z.copy()
    qx, qy, qz = x.copy(), y.copy(), z.copy()
    for i in range(x.size):
        px, py, pz = float(qx[i]), float(qy[i]), float(qz[i])
        for f in range(nf):
            if _in_aabb(op.aabb_lo, op.aabb_hi, f, px, py, pz):
                px, py, pz = _tear_apply_one_pt(op, f, seed, px, py, pz)
        qx[i], qy[i], qz[i] = px, py, pz
    return qx, qy, qz


@dataclass(frozen=True, slots=True)
class V5TearsInverseResult:
    """Exact reverse-pass V5 tear coordinates, open-void mask, and bank side mask."""

    qx: Dual3
    qy: Dual3
    qz: Dual3
    in_tear_void: NDArray[np.bool_]
    tear_side_mask: NDArray[np.uint32]
    tear_dist_um: NDArray[np.float64]


def _tear_invert_one_dual(
    op: V5TearOp,
    f: int,
    seed: int,
    px: float,
    py: float,
    pz: float,
    gx: NDArray[np.float64],
    gy: NDArray[np.float64],
    gz: NDArray[np.float64],
) -> tuple[
    float,
    float,
    float,
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    bool,
    int,
    float,
]:
    """Invert one V5 drag-folded widening tear (0 Newton, exact Dual3, bank classification)."""
    cx, cy, cz = _row3(op.center_xyz, f)
    dx, dy, dz = px - cx, py - cy, pz - cz
    ax, ay, az = float(op.a_xyz[f, 0]), float(op.a_xyz[f, 1]), float(op.a_xyz[f, 2])
    bx, by, bz = float(op.b_xyz[f, 0]), float(op.b_xyz[f, 1]), float(op.b_xyz[f, 2])
    nx, ny, nz = float(op.n_xyz[f, 0]), float(op.n_xyz[f, 1]), float(op.n_xyz[f, 2])
    a_p = ax * dx + ay * dy + az * dz
    b_v = bx * dx + by * dy + bz * dz
    w_raw = nx * dx + ny * dy + nz * dz
    hl_a, hl_b, hd = float(op.half_len_a[f]), float(op.half_len_b[f]), float(op.drag_w[f])
    if abs(a_p) >= hl_a or abs(b_v) >= hl_b:
        return px, py, pz, gx, gy, gz, False, 0, 1.0e6
    cw1, dc1_da, dc1_db = _tear_center_w(op, f, seed, a_p, b_v)
    w_p = w_raw - cw1
    op_v, on_v, op_da, op_db, on_da, on_db = _tear_open_ab(op, f, seed, a_p, b_v)
    if -on_v < w_p < op_v:
        dist_wall = min(op_v - w_p, w_p + on_v)
        return px, py, pz, gx, gy, gz, True, 0, dist_wall

    ga_p = ax * gx + ay * gy + az * gz
    gb = bx * gx + by * gy + bz * gz
    gw_p = (nx * gx + ny * gy + nz * gz) - dc1_da * ga_p - dc1_db * gb
    l_rec = max(2.6 * float(op.open_peak[f]), hd)
    side = 1 if w_p >= op_v else 0
    w_v = w_p
    gw = gw_p
    if side == 1 and w_p < l_rec and op_v > _EPS:
        w_v, dwp_dw, dwp_dy1 = _rq_inv(w_p, 0.0, l_rec, op_v, l_rec)
        # w_p = y0 + (y1 - y0)*rat => dw_p/dy0 = 1 - dw_p/dy1!
        dwp_dop = 1.0 - dwp_dy1
        gw = (gw_p - dwp_dop * (op_da * ga_p + op_db * gb)) / max(dwp_dw, _EPS)
    elif side == 0 and w_p > -l_rec and on_v > _EPS:
        w_v, dwp_dw, dwp_dy1 = _rq_inv(w_p, -l_rec, 0.0, -l_rec, -on_v)
        gw = (gw_p + dwp_dy1 * (on_da * ga_p + on_db * gb)) / max(dwp_dw, _EPS)

    a_v = a_p
    ga = ga_p
    s0 = float(op.slip_s0[f])
    if abs(w_v) < hd and abs(s0) > _EPS:
        sgn = 1.0 if side == 1 else -1.0
        wb, dwb = _quintic_w((b_v / hl_b) ** 2)
        ww, dww = _quintic_w((w_v / hd) ** 2)
        d_sig = sgn * 0.5 * s0 * wb * ww
        dd_db = sgn * 0.5 * s0 * (dwb * 2.0 * b_v / (hl_b * hl_b)) * ww
        dd_dw = sgn * 0.5 * s0 * wb * (dww * 2.0 * w_v / (hd * hd))
        if a_p <= d_sig:
            a_v, dap_da, dap_dd = _rq_inv(a_p, -hl_a, 0.0, -hl_a, d_sig)
        else:
            a_v, dap_da, dap_dy1 = _rq_inv(a_p, 0.0, hl_a, d_sig, hl_a)
            dap_dd = 1.0 - dap_dy1
        ga = (ga_p - dap_dd * (dd_db * gb + dd_dw * gw)) / max(dap_da, _EPS)

    cw0, dc0_da, dc0_db = _tear_center_w(op, f, seed, a_v, b_v)
    w_orig = w_v + cw0
    gw_orig = gw + dc0_da * ga + dc0_db * gb
    ox = cx + a_v * ax + b_v * bx + w_orig * nx
    oy = cy + a_v * ay + b_v * by + w_orig * ny
    oz = cz + a_v * az + b_v * bz + w_orig * nz
    ngx = ax * ga + bx * gb + nx * gw_orig
    ngy = ay * ga + by * gb + ny * gw_orig
    ngz = az * ga + bz * gb + nz * gw_orig
    dist_w = (w_p - op_v) if side == 1 else (-on_v - w_p)
    return ox, oy, oz, ngx, ngy, ngz, False, side, dist_w


def eval_v5_tears_inverse_dual(
    op: V5TearOp,
    seed: int,
    qx: Dual3,
    qy: Dual3,
    qz: Dual3,
) -> V5TearsInverseResult:
    """Exact reverse-order inverse of ``V5TearOp`` with void & bank-side masks."""
    nf = op.open_peak.size
    n_pts = qx.val.size
    in_void = np.zeros(n_pts, dtype=np.bool_)
    side_mask = np.zeros(n_pts, dtype=np.uint32)
    dist_arr = np.full(n_pts, 1.0e6, dtype=np.float64)
    if nf == 0 or n_pts == 0:
        return V5TearsInverseResult(qx, qy, qz, in_void, side_mask, dist_arr)
    xv, xg = qx.val.copy(), qx.grad.copy()
    yv, yg = qy.val.copy(), qy.grad.copy()
    zv, zg = qz.val.copy(), qz.grad.copy()
    for i in range(n_pts):
        px, py, pz = float(xv[i]), float(yv[i]), float(zv[i])
        gx, gy, gz = xg[i].copy(), yg[i].copy(), zg[i].copy()
        sm = 0
        min_d = 1.0e6
        void_hit = False
        for f in range(nf - 1, -1, -1):
            if not _in_aabb(op.aabb_lo, op.aabb_hi, f, px, py, pz):
                continue
            px, py, pz, gx, gy, gz, vh, sd, dw = _tear_invert_one_dual(
                op, f, seed, px, py, pz, gx, gy, gz
            )
            if dw < min_d:
                min_d = dw
            if vh:
                void_hit = True
                break
            if sd:
                sm |= 1 << (f & 31)
        xv[i], yv[i], zv[i] = px, py, pz
        xg[i], yg[i], zg[i] = gx, gy, gz
        in_void[i] = void_hit
        side_mask[i] = np.uint32(sm)
        dist_arr[i] = min_d
    return V5TearsInverseResult(
        Dual3(xv, xg), Dual3(yv, yg), Dual3(zv, zg), in_void, side_mask, dist_arr
    )


# === Monotone slot packet warp (W_p, seam-free anastomosing webs) ===


def _bspline3_val_deriv(t: float) -> tuple[float, float]:
    """Centered cardinal cubic B-spline ``B3(t)`` and ``dB3/dt`` (support ``[-2, 2]``)."""
    at = abs(t)
    if at >= 2.0:
        return 0.0, 0.0
    sgn = 1.0 if t >= 0.0 else -1.0
    if at < 1.0:
        return (4.0 - 6.0 * at * at + 3.0 * at * at * at) / 6.0, sgn * (-2.0 * at + 1.5 * at * at)
    om = 2.0 - at
    return (om * om * om) / 6.0, sgn * (-0.5 * om * om)


def _c1_noise3_val_grad(
    seed: int,
    ch: int,
    salt: int,
    x: float,
    y: float,
    z: float,
) -> tuple[float, float, float, float]:
    """Bounded C1 trilinear Hermite noise in ``[-1, 1]`` returning ``(val, dx, dy, dz)``."""
    ix, iy, iz = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
    fx, fy, fz = x - float(ix), y - float(iy), z - float(iz)
    wx, dwx = fx * fx * (3.0 - 2.0 * fx), 6.0 * fx * (1.0 - fx)
    wy, dwy = fy * fy * (3.0 - 2.0 * fy), 6.0 * fy * (1.0 - fy)
    wz, dwz = fz * fz * (3.0 - 2.0 * fz), 6.0 * fz * (1.0 - fz)
    c = [
        2.0 * (float(_hash_u64(seed, ch, ix + ox, iy + oy, iz + oz, salt) >> 11) * _INV_2P53) - 1.0
        for oz in (0, 1)
        for oy in (0, 1)
        for ox in (0, 1)
    ]
    x00 = c[0] + wx * (c[1] - c[0])
    x10 = c[2] + wx * (c[3] - c[2])
    x01 = c[4] + wx * (c[5] - c[4])
    x11 = c[6] + wx * (c[7] - c[6])
    y0 = x00 + wy * (x10 - x00)
    y1 = x01 + wy * (x11 - x01)
    val = y0 + wz * (y1 - y0)
    dx00, dx10 = (c[1] - c[0]) * dwx, (c[3] - c[2]) * dwx
    dx01, dx11 = (c[5] - c[4]) * dwx, (c[7] - c[6]) * dwx
    dx = (dx00 + wy * (dx10 - dx00)) * (1.0 - wz) + (dx01 + wy * (dx11 - dx01)) * wz
    dy = ((x10 - x00) * (1.0 - wz) + (x11 - x01) * wz) * dwy
    dz = (y1 - y0) * dwz
    return val, dx, dy, dz


def _eval_warp_octave(
    op: V5PacketWarpOp,
    seed: int,
    q: float,
    phi: float,
    z_um: float,
    *,
    delta: float,
    amp: float,
    cell_xy: float,
    cell_z: float,
    oct_salt: int,
) -> tuple[float, float, float, float]:
    """Evaluate one octave of ``W_p`` returning ``(disp, d/dkappa, d/dphi, d/dz)``."""
    if amp <= _EPS:
        return 0.0, 0.0, 0.0, 0.0
    cp, sp = math.cos(phi), math.sin(phi)
    u_q = q / delta
    j0 = int(math.floor(u_q))
    r_span = max(op.r_outer_um - op.r_inner_um, 1.0)
    inv_nt = 1.0 / float(max(op.n_turns, 1))
    inv_xy = 1.0 / cell_xy
    inv_z = 1.0 / cell_z
    ch = int(FieldChannel.V5_PACKET_WARP)
    disp = 0.0
    dk = 0.0
    dp = 0.0
    dz = 0.0
    for dj in (-1, 0, 1, 2):
        j = j0 + dj
        bv, dbv = _bspline3_val_deriv(u_q - float(j))
        if bv <= 0.0 and abs(dbv) <= 0.0:
            continue
        q_knot = max(0.0, min(float(op.n_turns), float(j) * delta))
        r_j = op.r_inner_um + r_span * (q_knot * inv_nt)
        nv, nx, ny, nz = _c1_noise3_val_grad(
            seed, ch, oct_salt * 997 + j, r_j * cp * inv_xy, r_j * sp * inv_xy, z_um * inv_z
        )
        c_val = math.tanh(1.15 * nv)
        dc_dn = 1.15 * (1.0 - c_val * c_val)
        dc_dp = dc_dn * r_j * inv_xy * (-sp * nx + cp * ny)
        dc_dz = dc_dn * inv_z * nz
        disp += amp * c_val * bv
        db_dk = dbv / delta
        dk += amp * c_val * db_dk
        dp += amp * (dc_dp * bv + c_val * db_dk * _INV_TWO_PI)
        dz += amp * dc_dz * bv
    return disp, dk, dp, dz


def eval_v5_packet_warp_fwd_scalar(
    op: V5PacketWarpOp,
    seed: int,
    kappa: float,
    phi: float,
    z_um: float,
) -> tuple[float, float, float, float]:
    """Evaluate monotone ``lam = W_p(kappa; phi, z)`` and ``(dlam/dkappa, dlam/dphi, dlam/dz)``.

    Examples:
        >>> pw = V5PacketWarpOp(
        ...     True, 2.0, 0.34, 480.0, 560.0, 5.0, 1.05, 1200.0, 1500.0,
        ...     4000.0, 5000.0, 400.0, 20000.0, 120,
        ... )
        >>> lv, dk, _, _ = eval_v5_packet_warp_fwd_scalar(pw, 7, 25.3, 1.2, 10000.0)
        >>> k_rec, _, _ = eval_v5_packet_warp_inv_scalar(pw, 7, lv, 1.2, 10000.0)
        >>> dk > 0.30 and abs(k_rec - 25.3) < 1e-10
        True
    """
    if not op.enabled:
        return kappa, 1.0, 0.0, 0.0
    q = kappa + phi * _INV_TWO_PI
    d0, dk0, dp0, dz0 = _eval_warp_octave(
        op, seed, q, phi, z_um,
        delta=op.delta0, amp=op.amp0, cell_xy=op.cell_xy0, cell_z=op.cell_z0, oct_salt=1,
    )
    d1, dk1, dp1, dz1 = _eval_warp_octave(
        op, seed, q, phi, z_um,
        delta=op.delta1, amp=op.amp1, cell_xy=op.cell_xy1, cell_z=op.cell_z1, oct_salt=2,
    )
    return kappa + d0 + d1, 1.0 + dk0 + dk1, dp0 + dp1, dz0 + dz1


def eval_v5_packet_warp_inv_scalar(
    op: V5PacketWarpOp,
    seed: int,
    lam: float,
    phi: float,
    z_um: float,
) -> tuple[float, float, float]:
    """Safeguarded 1D Newton inverse returning ``(kappa, dlam/dkappa, dlam/dphi_and_z_handled)``."""
    if not op.enabled:
        return lam, 1.0, 0.0
    bound = op.amp0 + op.amp1 + 0.05
    lo, hi = lam - bound, lam + bound
    k = lam
    dk = 1.0
    dp = 0.0
    for _ in range(12):
        lv, dk, dp, _ = eval_v5_packet_warp_fwd_scalar(op, seed, k, phi, z_um)
        err = lv - lam
        if abs(err) < _NEWTON_TOL_KAPPA:
            break
        if err < 0.0:
            lo = k
        else:
            hi = k
        step = err / max(dk, 0.15)
        if abs(step) < _NEWTON_TOL_KAPPA:
            k -= step
            break
        k_new = k - step
        k = 0.5 * (lo + hi) if (k_new < lo or k_new > hi) else k_new
    return k, dk, dp


def eval_v5_packet_warp_fwd_val(
    op: V5PacketWarpOp,
    seed: int,
    kappa: NDArray[np.float64],
    phi: NDArray[np.float64],
    z_c: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized forward ``W_p(kappa; phi, z)``."""
    if not op.enabled or kappa.size == 0:
        return kappa.copy()
    out = np.empty_like(kappa)
    for i in range(kappa.size):
        out[i], _, _, _ = eval_v5_packet_warp_fwd_scalar(
            op, seed, float(kappa[i]), float(phi[i]), float(z_c[i])
        )
    return out


def eval_v5_packet_warp_fwd_grad_vec(
    op: V5PacketWarpOp,
    seed: int,
    kappa: NDArray[np.float64],
    dk_dp: NDArray[np.float64],
    dk_dz: NDArray[np.float64],
    phi: NDArray[np.float64],
    z_c: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized ``W_p(kappa(phi, z); phi, z)`` with chain-rule ``(d/dphi, d/dz)``."""
    if not op.enabled or kappa.size == 0:
        return kappa, dk_dp, dk_dz
    n = kappa.size
    ov = np.empty(n, dtype=np.float64)
    op_a = np.empty(n, dtype=np.float64)
    oz_a = np.empty(n, dtype=np.float64)
    for i in range(n):
        lv, dk, dp, dz = eval_v5_packet_warp_fwd_scalar(
            op, seed, float(kappa[i]), float(phi[i]), float(z_c[i])
        )
        ov[i] = lv
        op_a[i] = dk * float(dk_dp[i]) + dp
        oz_a[i] = dk * float(dk_dz[i]) + dz
    return ov, op_a, oz_a


def eval_v5_packet_warp_inverse_dual(
    op: V5PacketWarpOp,
    seed: int,
    lam: Dual3,
    phi: Dual3,
    z_c: Dual3,
) -> Dual3:
    """Invert ``W_p(kappa; phi, z)`` on vectorized ``Dual3`` coordinates."""
    if not op.enabled or lam.val.size == 0:
        return lam
    n = lam.val.size
    kv = np.empty(n, dtype=np.float64)
    kg = np.empty((n, 3), dtype=np.float64)
    for i in range(n):
        lv, pv, zv = float(lam.val[i]), float(phi.val[i]), float(z_c.val[i])
        k, _, _ = eval_v5_packet_warp_inv_scalar(op, seed, lv, pv, zv)
        _, dk, dp, dz = eval_v5_packet_warp_fwd_scalar(op, seed, k, pv, zv)
        kv[i] = k
        kg[i] = (lam.grad[i] - dp * phi.grad[i] - dz * z_c.grad[i]) / max(dk, _EPS)
    return Dual3(kv, kg)
