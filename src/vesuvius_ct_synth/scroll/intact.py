"""V4 clean intact scroll space ``P`` (O1, O2, O3 perimeter crush, O5 freq_y=0, O7 centerline).

Provides the exact forward map ``(r_ref, phi_ref, z_ref) -> P`` and exact inverse ``D: P -> (lam,
phi_ref, r_ref, z_ref)`` with full ``Dual3`` gradient propagation for V4 shattered-slab blocks.
Bypasses every V3 continuum-warp operator (``S, B, crumple, H, T, A, K, R, F, O6, O8, O10 spalls,
stripping, tears, crack zones``) so intact sheets have zero synthetic ripples, zero seed-wrapping,
and exact ``<= 1e-11 um`` round-trip inversion.

File map:
- Types: IntactDecodeDual immutable output container.
- Forward & inverse maps: intact_forward_xyz, intact_decode_dual, and intact_decode_xyz.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import Dual3
from vesuvius_ct_synth.scroll.kinematics import (
    ScrollKinematics,
    d_atan2,
    d_hypot,
    eval_bspline_1d,
    eval_crush_u_grid,
    o1_forward_val,
    o1_inverse_dual,
    o2_omega,
    o3_forward_val,
    o3_inverse_dual,
    o5_forward_val,
    o5_inverse_dual,
)

# === Types ===

_TWO_PI: Final[float] = 2.0 * math.pi


@dataclass(frozen=True, slots=True)
class IntactDecodeDual:
    """Exact inverted intact coordinates and world-space gradients from ``D(X)``."""

    r_ref: Dual3
    phi_ref: Dual3
    z_ref: Dual3
    lam: Dual3
    det_j_inv: NDArray[np.float64]


# === Forward & inverse maps ===


def intact_forward_xyz(
    kin: ScrollKinematics,
    r_ref_um: NDArray[np.float64],
    phi_ref_rad: NDArray[np.float64],
    z_ref_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Map intact spiral coordinates ``(r_ref, phi_ref, z_ref)`` into intact space ``P``.

    Uses ONLY ``O1 -> O2 -> O3 -> O5 -> O7`` (exact inverse of ``intact_decode_xyz``).

    Examples:
        >>> from vesuvius_ct_synth.scroll.builder import build_scroll_kinematics
        >>> from vesuvius_ct_synth.scroll.spec import (
        ...     MorphologyFamily, sample_scroll_recipe
        ... )
        >>> rec = sample_scroll_recipe(MorphologyFamily.CYLINDER, 2)
        >>> kin = build_scroll_kinematics(rec)
        >>> r0 = np.array([8000.0])
        >>> p0 = np.array([1.2])
        >>> z0 = np.array([80000.0])
        >>> x, y, z = intact_forward_xyz(kin, r0, p0, z0)
        >>> dec = intact_decode_xyz(kin, x, y, z)
        >>> abs(float(dec.r_ref.val[0]) - 8000.0) < 1e-9
        True
    """
    r_c = np.asarray(r_ref_um, dtype=np.float64).ravel()
    phi = np.asarray(phi_ref_rad, dtype=np.float64).ravel()
    zv = np.asarray(z_ref_um, dtype=np.float64).ravel()
    psi = o1_forward_val(kin.o1_arc, phi)
    om, _, _ = o2_omega(kin.o2_twist, r_c, zv)
    chi = psi + om
    rw = o3_forward_val(kin.o3_crush, r_c, chi, zv)
    x3 = rw * np.cos(chi)
    y3 = rw * np.sin(chi)
    x5, y5 = o5_forward_val(kin.o5_shear, x3, y3, zv)
    cx, _ = eval_bspline_1d(kin.o7_axis.ctrl_x_um, zv, kin.o7_axis.dz_um, kin.o7_axis.height_um)
    cy, _ = eval_bspline_1d(kin.o7_axis.ctrl_y_um, zv, kin.o7_axis.dz_um, kin.o7_axis.height_um)
    return x5 + cx, y5 + cy, zv


def intact_decode_dual(
    kin: ScrollKinematics,
    xd: Dual3,
    yd: Dual3,
    zd: Dual3,
) -> IntactDecodeDual:
    """Invert ``Dual3`` intact coordinates ``(Xd, Yd, Zd)`` through ``O7..O1`` with exact gradients.

    Because ``(Xd, Yd, Zd)`` carry arbitrary Jacobians ``dX/dx_world`` from block rigid motion and
    ring-free in-block folds, all returned gradients are exact world-space gradients.
    """
    cx_v, dcx_dz = eval_bspline_1d(
        kin.o7_axis.ctrl_x_um, zd.val, kin.o7_axis.dz_um, kin.o7_axis.height_um
    )
    cy_v, dcy_dz = eval_bspline_1d(
        kin.o7_axis.ctrl_y_um, zd.val, kin.o7_axis.dz_um, kin.o7_axis.height_um
    )
    x5 = Dual3(val=xd.val - cx_v, grad=xd.grad - dcx_dz[:, None] * zd.grad)
    y5 = Dual3(val=yd.val - cy_v, grad=yd.grad - dcy_dz[:, None] * zd.grad)
    x3, y3 = o5_inverse_dual(kin.o5_shear, x5, y5, zd)

    r3 = d_hypot(x3, y3)
    chi = d_atan2(y3, x3)
    r_ref = o3_inverse_dual(kin.o3_crush, r3, chi, zd)

    om, dom_dr, dom_dz = o2_omega(kin.o2_twist, r_ref.val, zd.val)
    psi = Dual3(
        val=chi.val - om,
        grad=chi.grad - dom_dr[:, None] * r_ref.grad - dom_dz[:, None] * zd.grad,
    )
    phi_ref = o1_inverse_dual(kin.o1_arc, psi)

    q_v, dq_dr = kin.spiral.q_of_r(r_ref.val)
    lam = Dual3(
        val=q_v - phi_ref.val / _TWO_PI,
        grad=dq_dr[:, None] * r_ref.grad - phi_ref.grad / _TWO_PI,
    )

    c_phi = np.cos(phi_ref.val)
    s_phi = np.sin(phi_ref.val)
    dxr = c_phi[:, None] * r_ref.grad - (r_ref.val * s_phi)[:, None] * phi_ref.grad
    dyr = s_phi[:, None] * r_ref.grad + (r_ref.val * c_phi)[:, None] * phi_ref.grad
    dzr = zd.grad
    det_j_inv = (
        dxr[:, 0] * (dyr[:, 1] * dzr[:, 2] - dyr[:, 2] * dzr[:, 1])
        - dxr[:, 1] * (dyr[:, 0] * dzr[:, 2] - dyr[:, 2] * dzr[:, 0])
        + dxr[:, 2] * (dyr[:, 0] * dzr[:, 1] - dyr[:, 1] * dzr[:, 0])
    )
    return IntactDecodeDual(
        r_ref=r_ref,
        phi_ref=phi_ref,
        z_ref=zd,
        lam=lam,
        det_j_inv=det_j_inv,
    )


def intact_decode_xyz(
    kin: ScrollKinematics,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> IntactDecodeDual:
    """Invert intact Cartesian points ``(x, y, z)`` into ``(r_ref, phi_ref, z_ref, lam)``."""
    xv = np.asarray(x_um, dtype=np.float64).ravel()
    yv = np.asarray(y_um, dtype=np.float64).ravel()
    zv = np.asarray(z_um, dtype=np.float64).ravel()
    n_pts = xv.size
    gx = np.zeros((n_pts, 3), dtype=np.float64)
    gy = np.zeros((n_pts, 3), dtype=np.float64)
    gz = np.zeros((n_pts, 3), dtype=np.float64)
    gx[:, 0] = 1.0
    gy[:, 1] = 1.0
    gz[:, 2] = 1.0
    return intact_decode_dual(kin, Dual3(xv, gx), Dual3(yv, gy), Dual3(zv, gz))


def _o5_inverse_val(
    kin: ScrollKinematics,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    op = kin.o5_shear
    qx, qy = x.copy(), y.copy()
    for b in range(op.ex.size - 1, -1, -1):
        ex, ey = float(op.ex[b]), float(op.ey[b])
        px, py = -ey, ex
        tp = qx * ex + qy * ey
        yp = qx * px + qy * py
        dy = (yp - float(op.y_center[b])) / float(op.y_width[b])
        dz = (z - float(op.z_center[b])) / float(op.z_width[b])
        ey_z = np.exp(-0.5 * (dy * dy + dz * dz))
        arg = float(op.freq_y[b]) * (yp - float(op.y_center[b])) + float(op.phase_y[b])
        a_v = float(op.amp_a[b]) * ey_z * np.cos(arg)
        b_v = float(op.amp_b[b]) * ey_z
        t = (tp - a_v) * np.exp(-b_v)
        qx = yp * px + t * ex
        qy = yp * py + t * ey
    return qx, qy


def _o3_inverse_val(
    kin: ScrollKinematics,
    r_w: NDArray[np.float64],
    chi: NDArray[np.float64],
    z: NDArray[np.float64],
) -> NDArray[np.float64]:
    crush = kin.o3_crush
    u, _, _ = eval_crush_u_grid(crush, chi, z)
    rk = crush.r_knots_um
    hr = np.empty_like(rk)
    hr[0] = rk[0]
    hr[1:] = np.diff(rk)
    exp_u = np.exp(u)
    g = np.cumsum(exp_u * hr[None, :], axis=1)
    m = exp_u[:, 1:]
    k_last = rk.size - 1
    d = np.empty_like(g)
    d[:, 0] = m[:, 0]
    d[:, k_last] = m[:, -1]
    d[:, 1:-1] = (2.0 * m[:, :-1] * m[:, 1:]) / (m[:, :-1] + m[:, 1:])

    out = np.empty_like(r_w)
    in_c = r_w <= g[:, 0]
    out_r = r_w >= g[:, k_last]
    mid = (~in_c) & (~out_r)
    if bool(np.any(in_c)):
        out[in_c] = r_w[in_c] * (rk[0] / g[in_c, 0])
    if bool(np.any(out_r)):
        out[out_r] = rk[k_last] + (r_w[out_r] - g[out_r, k_last]) / d[out_r, k_last]
    if bool(np.any(mid)):
        idx = np.nonzero(mid)[0]
        rw_m = r_w[idx]
        lo = np.zeros(idx.size, dtype=np.int64)
        hi = np.full(idx.size, k_last - 1, dtype=np.int64)
        row = np.arange(idx.size, dtype=np.int64)
        for _ in range(4):
            md = (lo + hi + 1) >> 1
            go_r = rw_m >= g[idx, md]
            lo = np.where(go_r, md, lo)
            hi = np.where(go_r, hi, np.maximum(lo, md - 1))
        g0, g1 = g[idx, lo], g[idx, lo + 1]
        d0, d1 = d[idx, lo], d[idx, lo + 1]
        h = rk[lo + 1] - rk[lo]
        s = np.clip((rw_m - g0) / np.maximum(g1 - g0, 1.0e-12), 0.0, 1.0)
        for _ in range(8):
            s2 = s * s
            s3 = s2 * s
            val = (
                (2.0 * s3 - 3.0 * s2 + 1.0) * g0
                + (s3 - 2.0 * s2 + s) * h * d0
                + (-2.0 * s3 + 3.0 * s2) * g1
                + (s3 - s2) * h * d1
            )
            dv = (
                (6.0 * s2 - 6.0 * s) * g0
                + (3.0 * s2 - 4.0 * s + 1.0) * h * d0
                + (-6.0 * s2 + 6.0 * s) * g1
                + (3.0 * s2 - 2.0 * s) * h * d1
            )
            s = np.clip(s - (val - rw_m) / np.maximum(dv, 1.0e-12), 0.0, 1.0)
        out[idx] = rk[lo] + s * h
        del row
    return out


def intact_decode_val(
    kin: ScrollKinematics,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Fast value-only ``(lam, phi_ref, r_ref, z_ref)`` for Tier-B tree classification."""
    xv = np.asarray(x_um, dtype=np.float64).ravel()
    yv = np.asarray(y_um, dtype=np.float64).ravel()
    zv = np.asarray(z_um, dtype=np.float64).ravel()
    cx_v, _ = eval_bspline_1d(kin.o7_axis.ctrl_x_um, zv, kin.o7_axis.dz_um, kin.o7_axis.height_um)
    cy_v, _ = eval_bspline_1d(kin.o7_axis.ctrl_y_um, zv, kin.o7_axis.dz_um, kin.o7_axis.height_um)
    x3, y3 = _o5_inverse_val(kin, xv - cx_v, yv - cy_v, zv)
    r3 = np.hypot(x3, y3)
    chi = np.mod(np.arctan2(y3, x3), _TWO_PI)
    r_ref = _o3_inverse_val(kin, r3, chi, zv)
    om, _, _ = o2_omega(kin.o2_twist, r_ref, zv)
    psi = chi - om
    phi = psi.copy()
    op1 = kin.o1_arc
    for _ in range(8):
        f = phi - psi
        df = np.ones_like(phi)
        for m_idx in range(4):
            mf = float(m_idx + 1)
            a, b = op1.sin_coeffs[m_idx], op1.cos_coeffs[m_idx]
            f += a * np.sin(mf * phi) + b * np.cos(mf * phi)
            df += mf * (a * np.cos(mf * phi) - b * np.sin(mf * phi))
        phi -= f / df
    phi = np.mod(phi, _TWO_PI)
    q_v, _ = kin.spiral.q_of_r(r_ref)
    lam = q_v - phi / _TWO_PI
    return lam, phi, r_ref, zv
