"""V3 Upgrade D exterior mask, ragged fBm edges, exterior crusts, and hinged flaps.

Implements the exact Python reference mirroring ``src/vesuvius_synth/native/scroll_v3_exterior.h``
bit-for-bit:
- D1: Bicubic Catmull-Rom lookup on the 3D Euclidean ball-dilated export mask ``R_dil`` and
  coarse material boundary ``R_mat`` (cylindrical radial graph for ``0814``; dual height fields
  ``Y_top, Y_bot`` for ``0009B``), returning exact ``(export_sdf, grad_sdf, d_mat, conc, up_nz)``.
- D2: 6-octave fBm ragged outer-wrap stripping, rough spall cleavage perturbation, organic
  concave/up-facing exterior granular crust depth, and rigidly hinged torn exterior flaps.

File map:
- Bicubic interpolation helpers: Catmull-Rom weights and 2D periodic/clamped grid lookup.
- D1 export mask evaluator: cylindrical (0814) and dual height-field (0009B) exact SDF + grad.
- D2 ragged edges, crusts, and flaps: fBm stripping/spalls, crust thickness, rigid flap hit.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import ExportMaskGridOp, FlapBlockOp
from vesuvius_ct_synth.scroll.v3_buckling import eval_fbm_2d_6oct_scalar
from vesuvius_ct_synth.stateless_fields import FieldChannel

# === Constants ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12
_INV_U16: Final[float] = 1.0 / 65535.0
_EDGE_FBM_AMP_TURNS: Final[float] = 0.72
_SPALL_FBM_A1_UM: Final[float] = 220.0
_CRUST_MAX_THICK_UM: Final[float] = 950.0


# === Bicubic Catmull-Rom grid interpolation helpers ===


def _catmull_w(
    t: float,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t + t2 - 0.5 * t3
    w1 = 1.0 - 2.5 * t2 + 1.5 * t3
    w2 = 0.5 * t + 2.0 * t2 - 1.5 * t3
    w3 = -0.5 * t2 + 0.5 * t3
    dw0 = -0.5 + 2.0 * t - 1.5 * t2
    dw1 = -5.0 * t + 4.5 * t2
    dw2 = 0.5 + 4.0 * t - 4.5 * t2
    dw3 = -t + 1.5 * t2
    return (w0, w1, w2, w3), (dw0, dw1, dw2, dw3)


def _decode_u16_cyl(raw: int, r_max: float) -> float:
    return (float(raw) * _INV_U16) * r_max


def _decode_u16_pan(raw: int, r_max: float) -> float:
    return (float(raw) * _INV_U16) * (2.0 * r_max) - r_max


def _eval_bicubic_u16_2d(
    grid: NDArray[np.uint16],
    u_pos: float,
    z_pos: float,
    *,
    periodic_u: bool,
    r_max: float,
    signed_pan: bool,
) -> tuple[float, float, float, bool]:
    """Evaluate Catmull-Rom bicubic ``(val, dval/du_idx, dval/dz_idx, has_zero)`` on u16 grid."""
    n_u, n_z = int(grid.shape[0]), int(grid.shape[1])
    iu0 = int(math.floor(u_pos))
    iz0 = int(math.floor(z_pos))
    tu = u_pos - float(iu0)
    tz = z_pos - float(iz0)
    wu, dwu = _catmull_w(tu)
    wz, dwz = _catmull_w(tz)

    val = 0.0
    du = 0.0
    dz = 0.0
    has_zero = False
    g_min = 1.0e30
    g_max = -1.0e30
    for a in range(4):
        iu = (iu0 - 1 + a) % n_u if periodic_u else max(0, min(n_u - 1, iu0 - 1 + a))
        row_v = 0.0
        row_dz = 0.0
        for b in range(4):
            iz = max(0, min(n_z - 1, iz0 - 1 + b))
            raw = int(grid[iu, iz])
            if raw == 0:
                has_zero = True
            v = _decode_u16_pan(raw, r_max) if signed_pan else _decode_u16_cyl(raw, r_max)
            if v < g_min:
                g_min = v
            if v > g_max:
                g_max = v
            row_v += wz[b] * v
            row_dz += dwz[b] * v
        val += wu[a] * row_v
        du += dwu[a] * row_v
        dz += wu[a] * row_dz
    if val < g_min:
        val = g_min
    elif val > g_max:
        val = g_max
    return val, du, dz, has_zero


def _interp_centroid_z(
    op: ExportMaskGridOp,
    z_um: float,
) -> tuple[float, float, float, float]:
    """Linearly interpolate smooth post-K centroid ``(cx, cy, dcx/dz, dcy/dz)``."""
    n_z = op.n_z
    z_span = max(op.z_hi_um - op.z_lo_um, 1.0)
    dz_step = z_span / float(max(n_z - 1, 1))
    s = (z_um - op.z_lo_um) / dz_step
    if s <= 0.0:
        return float(op.cx_z_um[0]), float(op.cy_z_um[0]), 0.0, 0.0
    if s >= float(n_z - 1):
        return float(op.cx_z_um[n_z - 1]), float(op.cy_z_um[n_z - 1]), 0.0, 0.0
    iz = int(math.floor(s))
    iz1 = min(n_z - 1, iz + 1)
    f = s - float(iz)
    cx0, cx1 = float(op.cx_z_um[iz]), float(op.cx_z_um[iz1])
    cy0, cy1 = float(op.cy_z_um[iz]), float(op.cy_z_um[iz1])
    return (
        cx0 + f * (cx1 - cx0),
        cy0 + f * (cy1 - cy0),
        (cx1 - cx0) / dz_step,
        (cy1 - cy0) / dz_step,
    )


# === D1 exact 3D ball-dilated export mask lookup ===


def _eval_mask_cyl_pt(
    op: ExportMaskGridOp,
    xw: float,
    yw: float,
    zw: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Evaluate cylindrical 0814 ``(export_sdf, gx, gy, gz, d_mat, conc, up_nz)``."""
    if zw < op.z_lo_um or zw > op.z_hi_um:
        dz_o = (op.z_lo_um - zw) if zw < op.z_lo_um else (zw - op.z_hi_um)
        sgn_z = -1.0 if zw < op.z_lo_um else 1.0
        return dz_o + 100.0, 0.0, 0.0, sgn_z, dz_o + 100.0, 0.0, 0.0
    cx, cy, dcx, dcy = _interp_centroid_z(op, zw)
    dx = xw - cx
    dy = yw - cy
    rc = math.hypot(dx, dy)
    phi = math.atan2(dy, dx) % _TWO_PI
    z_span = max(op.z_hi_um - op.z_lo_um, 1.0)
    u_pos = (phi / _TWO_PI) * float(op.n_u)
    z_pos = ((zw - op.z_lo_um) / z_span) * float(op.n_z - 1)
    inv_dp = float(op.n_u) / _TWO_PI
    inv_dz = float(op.n_z - 1) / z_span

    r_dil, dd_du, dd_dz, _ = _eval_bicubic_u16_2d(
        op.dil_grid_u16, u_pos, z_pos, periodic_u=True, r_max=op.r_max_um, signed_pan=False
    )
    if r_dil <= 1.0:
        return 1000.0, 1.0, 0.0, 0.0, 1000.0, 0.0, 0.0
    r_mat, _, dm_dz, _ = _eval_bicubic_u16_2d(
        op.mat_grid_u16, u_pos, z_pos, periodic_u=True, r_max=op.r_max_um, signed_pan=False
    )
    dr_dp = dd_du * inv_dp
    dr_dz = dd_dz * inv_dz
    dm_dz_um = dm_dz * inv_dz

    er_x, er_y = (dx / rc, dy / rc) if rc > 1.0e-6 else (1.0, 0.0)
    ep_x, ep_y = -er_y, er_x
    r_safe = max(rc, 200.0)
    gx = er_x - (dr_dp / r_safe) * ep_x
    gy = er_y - (dr_dp / r_safe) * ep_y
    g_rc_z = -(er_x * dcx + er_y * dcy)
    g_ph_z = -(ep_x * dcx + ep_y * dcy) / r_safe
    gz = g_rc_z - dr_dp * g_ph_z - dr_dz

    rho = max(op.rho_bar_um, 1.0)
    conc = max(0.0, min(2.0, (r_dil - r_mat - rho) / rho)) if r_mat > 1.0 else 0.0
    up_nz = max(0.0, -dm_dz_um / math.hypot(1.0, dm_dz_um)) if r_mat > 1.0 else 0.0
    return rc - r_dil, gx, gy, gz, rc - r_mat, conc, up_nz


def _eval_mask_pan_pt(
    op: ExportMaskGridOp,
    xw: float,
    yw: float,
    zw: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Evaluate dual height-field 0009B ``(export_sdf, gx, gy, gz, d_mat, conc, up_nz)``."""
    if zw < op.z_lo_um or zw > op.z_hi_um:
        dz_o = (op.z_lo_um - zw) if zw < op.z_lo_um else (zw - op.z_hi_um)
        sgn_z = -1.0 if zw < op.z_lo_um else 1.0
        return dz_o + 100.0, 0.0, 0.0, sgn_z, dz_o + 100.0, 0.0, 0.0
    cx, cy, dcx, dcy = _interp_centroid_z(op, zw)
    xr = xw - cx
    yr = yw - cy
    xh = max(op.x_half_um, 1.0)
    if abs(xr) >= xh:
        sgn_x = 1.0 if xr >= 0.0 else -1.0
        return abs(xr) - xh + 10.0, sgn_x, 0.0, 0.0, abs(xr) - xh + 10.0, 0.0, 0.0

    z_span = max(op.z_hi_um - op.z_lo_um, 1.0)
    u_pos = ((xr + xh) / (2.0 * xh)) * float(op.n_u - 1)
    z_pos = ((zw - op.z_lo_um) / z_span) * float(op.n_z - 1)
    inv_dx = float(op.n_u - 1) / (2.0 * xh)
    inv_dz = float(op.n_z - 1) / z_span

    yt_d, dyt_u, dyt_z, zt = _eval_bicubic_u16_2d(
        op.dil_grid_u16[0], u_pos, z_pos, periodic_u=False, r_max=op.r_max_um, signed_pan=True
    )
    yb_d, dyb_u, dyb_z, zb = _eval_bicubic_u16_2d(
        op.dil_grid_u16[1], u_pos, z_pos, periodic_u=False, r_max=op.r_max_um, signed_pan=True
    )
    if zt or zb or yt_d <= yb_d + 1.0:
        return 1000.0, 0.0, 1.0, 0.0, 1000.0, 0.0, 0.0
    yt_m, _, _, ztm = _eval_bicubic_u16_2d(
        op.mat_grid_u16[0], u_pos, z_pos, periodic_u=False, r_max=op.r_max_um, signed_pan=True
    )
    yb_m, _, _, zbm = _eval_bicubic_u16_2d(
        op.mat_grid_u16[1], u_pos, z_pos, periodic_u=False, r_max=op.r_max_um, signed_pan=True
    )
    d_mat = 1000.0 if (ztm or zbm or yt_m <= yb_m + 1.0) else max(yr - yt_m, yb_m - yr)
    d_top = yr - yt_d
    d_bot = yb_d - yr
    if d_top >= d_bot:
        dtx = dyt_u * inv_dx
        dtz = dyt_z * inv_dz
        return d_top, -dtx, 1.0, -dcy + dtx * dcx - dtz, d_mat, 0.0, 0.0
    dbx = dyb_u * inv_dx
    dbz = dyb_z * inv_dz
    return d_bot, dbx, -1.0, dcy - dbx * dcx + dbz, d_mat, 0.0, 0.0


def eval_export_mask_grid_scalar(
    op: ExportMaskGridOp,
    xw: float,
    yw: float,
    zw: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Evaluate exact 3D ball-dilated export mask SDF, gradient, and crust fields at one point.

    Examples:
        >>> from vesuvius_ct_synth.scroll.destruction import empty_export_mask
        >>> eval_export_mask_grid_scalar(empty_export_mask(), 0.0, 0.0, 0.0)[0]
        -1000.0
    """
    if (not op.enabled) or op.n_u <= 0 or op.n_z <= 0:
        return -1000.0, 1.0, 0.0, 0.0, -1000.0, 0.0, 0.0
    if op.is_pancake:
        return _eval_mask_pan_pt(op, xw, yw, zw)
    return _eval_mask_cyl_pt(op, xw, yw, zw)


def eval_export_mask_grid_vec(
    op: ExportMaskGridOp,
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Vectorized D1 export-mask lookup returning ``(sdf, grad_xyz, d_mat, conc, up_nz)``."""
    n = xw.size
    sdf = np.full(n, -1000.0, dtype=np.float64)
    grad = np.zeros((n, 3), dtype=np.float64)
    grad[:, 0] = 1.0
    d_mat = np.full(n, -1000.0, dtype=np.float64)
    conc = np.zeros(n, dtype=np.float64)
    up_nz = np.zeros(n, dtype=np.float64)
    if (not op.enabled) or n == 0:
        return sdf, grad, d_mat, conc, up_nz
    for i in range(n):
        sv, gx, gy, gz, dm, cc, unz = eval_export_mask_grid_scalar(
            op, float(xw[i]), float(yw[i]), float(zw[i])
        )
        sdf[i], grad[i, 0], grad[i, 1], grad[i, 2] = sv, gx, gy, gz
        d_mat[i], conc[i], up_nz[i] = dm, cc, unz
    return sdf, grad, d_mat, conc, up_nz


# === D2 ragged fBm edges, exterior crusts, and rigid torn flaps ===


def eval_v3_strip_edge_eps_scalar(
    seed: int,
    k_nb: int,
    u_um: float,
    z_um: float,
) -> float:
    """Evaluate D2 6-octave Hurst-0.75 fBm ragged outer-wrap strip perturbation (in turns)."""
    _ = k_nb
    val, _, _ = eval_fbm_2d_6oct_scalar(
        seed, FieldChannel.V3_EDGE_FBM, 71, u_um, z_um, _EDGE_FBM_AMP_TURNS
    )
    return val


def eval_v3_spall_fbm_scalar(
    seed: int,
    spall_idx: int,
    p_tan_um: float,
    dz_um: float,
) -> float:
    """Evaluate D2 6-octave rough spall cleavage perturbation (``A1 = 220 um``)."""
    val, _, _ = eval_fbm_2d_6oct_scalar(
        seed, FieldChannel.V3_SPALL_FBM, 81 + spall_idx, p_tan_um, dz_um, _SPALL_FBM_A1_UM
    )
    return val


def eval_exterior_crust_occ_scalar(
    d_mat_um: float,
    export_sdf_um: float,
    conc: float,
    up_nz: float,
    vox_eff: float,
    *,
    is_pancake: bool,
) -> float:
    """Compute organic D1/C3 exterior granular crust occupancy on concave/up-facing ledges."""
    if is_pancake or export_sdf_um >= vox_eff or d_mat_um <= -vox_eff:
        return 0.0
    c_deep = max(0.0, conc - 0.62)
    cover = max(0.0, min(1.0, 1.35 * (up_nz - 0.48) + 0.28 * c_deep))
    t_crust = _CRUST_MAX_THICK_UM * cover
    if t_crust <= 18.0:
        return 0.0
    w_t = max(vox_eff, 16.0)
    f_in = max(0.0, min(1.0, (d_mat_um + 0.5 * w_t) / w_t))
    f_out = max(0.0, min(1.0, (t_crust - d_mat_um + 0.5 * w_t) / w_t))
    f_mask = max(0.0, min(1.0, (-export_sdf_um + 0.5 * w_t) / w_t))
    return f_in * f_out * f_mask


def eval_flaps_scalar(
    flaps: FlapBlockOp,
    xw: float,
    yw: float,
    zw: float,
    vox_eff: float,
) -> tuple[float, int, int]:
    """Return ``(occ, flap_id, src_wrap_id)`` for rigidly hinged torn exterior flaps."""
    n_f = int(flaps.thick_um.size)
    if n_f <= 0:
        return 0.0, -1, -1
    best_occ = 0.0
    best_id = -1
    best_wrap = -1
    w_sm = max(vox_eff, 12.0)
    for f in range(n_f):
        dx = xw - float(flaps.origin_xyz[f, 0])
        dy = yw - float(flaps.origin_xyz[f, 1])
        dz = zw - float(flaps.origin_xyz[f, 2])
        ha = float(flaps.half_ab_um[f, 0])
        hb = float(flaps.half_ab_um[f, 1])
        ht = 0.5 * float(flaps.thick_um[f])
        lim = max(2.0 * ha, hb) + ht + w_sm
        if abs(dx) > lim or abs(dy) > lim or abs(dz) > lim:
            continue
        rt = flaps.rot_t[f]
        lu = float(rt[0, 0]) * dx + float(rt[0, 1]) * dy + float(rt[0, 2]) * dz
        lv = float(rt[1, 0]) * dx + float(rt[1, 1]) * dy + float(rt[1, 2]) * dz
        ln = float(rt[2, 0]) * dx + float(rt[2, 1]) * dy + float(rt[2, 2]) * dz
        # Hinged along lu == 0 extending into [0, 2*ha]
        d_u = max(-lu, lu - 2.0 * ha)
        d_v = abs(lv) - hb
        d_n = abs(ln) - ht
        sd = max(d_u, d_v, d_n)
        if sd >= 0.5 * w_sm:
            continue
        occ = max(0.0, min(1.0, 0.5 - sd / w_sm))
        if occ > best_occ:
            best_occ = occ
            best_id = f
            best_wrap = int(flaps.src_wrap[f])
    return best_occ, best_id, best_wrap


__all__ = [
    "eval_export_mask_grid_scalar",
    "eval_export_mask_grid_vec",
    "eval_exterior_crust_occ_scalar",
    "eval_flaps_scalar",
    "eval_v3_spall_fbm_scalar",
    "eval_v3_strip_edge_eps_scalar",
]
