"""Geometry: Continuous 3D Object Geometry in micrometres (Z-march XPBD, 3D orient, crinkle, C vox).

Implements Steps 1-4 of the consolidated geometry pipeline strictly in physical micrometres:
1. Continuous Z-marching XPBD every 75 um (~8 vox), starting from the previous equilibrium
   state with 2D (u, v) thickness/yield/strength fields and 3D grain obstacles, joined by a
   C^2 cubic spline along v, with finite fiber-aligned cracks in (u, v).
2. Short-scale crinkle field ``h_k = F^-1[sqrt(P(k)) * (sqrt(C(k))*S_hat + sqrt(1-C(k))*I_k)]``
   plus smooth-min contact clamp against neighboring sheet gaps (natural contact & lens pockets).
3. Full 3D object rotation drawn from the empirical Train layer-normal elevation distribution
   (rotating the object, never the image, closing the 5.6-7.7 vs 0.12-3.97 anisotropy gap).
4. Fast C99 continuous analytical triangle-projection voxelizer producing exact 3D GT labels
   (``wrap_id``, ``ply``, ``u``, ``v``, ``n``, ``sdf``, ``normal``) strictly from Steps 1-4.

File map:
- Types & constants: GeometryParams, SheetSurfaceSet, AnalyticalVoxelGeometry, Train normals.
- C99 voxelizer boundary: clang build/load and typed ctypes wrapper for analytical voxelization.
- Z-marching XPBD & finite cracks: 75 um Z-march in canonical 10 um units + C^2 spline.
- Short-scale crinkle, contact clamp, & 3D orientation: C(k) crinkle, softmin, SO(3) rotation.
- Analytical 3D voxelizer & single-sheet test: exact GT labels + isolated-sheet builder.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import CubicSpline

from vesuvius_ct_synth.grains import (
    MineralGrain3D,
    slice_grains_to_xpbd_obstacles,
)
from vesuvius_ct_synth.native_build import load_native_kernel
from vesuvius_ct_synth.nd_ops import distance_transform_edt_f64
from vesuvius_ct_synth.xpbd_mechanics import (
    ConvexGritPoly2D,
    MechanicsRegime,
    XpbdConfig,
    _build_initial_bilayer_arrays,  # pyright: ignore[reportPrivateUsage]
    _invoke_xpbd_c_kernel,  # pyright: ignore[reportPrivateUsage]
    _pack_c_grits,  # pyright: ignore[reportPrivateUsage]
)

# === Types & constants ===

_VOX_CACHE: list[ctypes.CDLL | None] = [None]
_MAX_C_THREADS: Final[int] = 2
_XPBD_UNIT_UM: Final[float] = 10.0  # scroll-independent canonical 10 um internal XPBD unit
_Z_MARCH_STEP_UM: Final[float] = 60.0
_EPS: Final[float] = 1e-12

# Measured empirical layer-normal elevation angles (deg from XY plane) across the 18 Train blocks
TRAIN_LAYER_NORMAL_ELEV_DEG: Final[tuple[float, ...]] = (
    2.0,
    3.4,
    7.1,
    9.4,
    70.2,
    18.0,
    21.6,
    6.7,
    24.8,
    16.7,
    13.2,
    12.6,
    9.8,
    6.1,
    6.6,
    12.1,
    7.1,
    8.3,
)


@dataclass(frozen=True, slots=True)
class GeometryParams:
    """Parameters 7..15 & 19 for continuous 3D sheet mechanics, crinkle, and orientation (um)."""

    sheet_period_um: float = 135.0  # (7a) median sheet center-to-center period (um)
    sheet_period_cv: float = 0.28  # (7b) sheet spacing CV
    ply_half_thick_um: float = 24.0  # (8a) total sheet half-thickness (um; full ~48 um)
    thick_log_sigma: float = 0.34  # (8b) lognormal spatial thickness spread
    compact_strain: float = 0.26  # (9) normal compaction strain
    shorten_strain: float = 0.24  # (10) layer-parallel shortening strain
    hinge_yield_rad: float = 0.22  # (11) plastic hinge yield angle (rad)
    fracture_strength_inv_um: float = 0.125  # (12) Weibull curvature failure scale (1/um)
    crinkle_rms_slope: float = 0.36  # (13) short-scale crinkle RMS slope (rad)
    crinkle_hurst_h: float = 0.65  # (14) surface Hurst exponent H
    coherence_length_um: float = 240.0  # (15) inter-sheet coherence length L_coh (um)
    delam_area_fraction: float = 0.12  # (19) fraction of sheet area with ply delamination
    delam_max_gap_um: float = 22.0  # maximum recto-verso delamination opening (um)
    scroll_radius_um: float = 12000.0  # macro whorl curvature radius (um)
    shear_amp: float = 0.15  # macro shear across stack
    enable_crinkle: bool = True  # minimality ablation toggle (ablation toggle)
    enable_contact_clamp: bool = True  # minimality ablation toggle (ablation toggle)
    enable_delamination: bool = True  # minimality ablation toggle (ablation toggle)


@dataclass(frozen=True, slots=True)
class SheetSurfaceSet:
    """Continuous 3D rotated sheet meshes in world micrometre coordinates ``(n_sheets, nv, nu)``."""

    vz_um: NDArray[np.float64]
    vy_um: NDArray[np.float64]
    vx_um: NDArray[np.float64]
    nz_dir: NDArray[np.float64]
    ny_dir: NDArray[np.float64]
    nx_dir: NDArray[np.float64]
    u_um: NDArray[np.float64]
    v_um: NDArray[np.float64]
    ht_um: NDArray[np.float64]
    delam_um: NDArray[np.float64]
    alive: NDArray[np.float64]
    hinge: NDArray[np.int8]
    rotation_3x3: NDArray[np.float64]  # SO(3) rotation applied to object + grains
    elev_deg: float


@dataclass(frozen=True, slots=True)
class AnalyticalVoxelGeometry:
    """Exact Steps 1-4 analytical 3D geometry & GT labels on the padded voxel grid."""

    voxel_um: float
    s1_id: NDArray[np.int16]  # nearest sheet 0..K-1 or -1
    s1_n_um: NDArray[np.float64]  # signed normal distance (um)
    s1_u_um: NDArray[np.float64]
    s1_v_um: NDArray[np.float64]
    s1_ht_um: NDArray[np.float64]
    s1_delam_um: NDArray[np.float64]
    s2_id: NDArray[np.int16]  # second-nearest distinct sheet or -1
    s2_n_um: NDArray[np.float64]
    s2_u_um: NDArray[np.float64]
    s2_v_um: NDArray[np.float64]
    s2_ht_um: NDArray[np.float64]
    s2_delam_um: NDArray[np.float64]
    # Exact analytical GT labels (NEVER resampled from CT!)
    wrap_id: NDArray[np.int32]  # 1..K inside sheet, 0 in void
    ply: NDArray[np.int8]  # 0=recto (n<0), 1=verso (n>=0), -1 in void
    sdf_vox: NDArray[np.float64]  # >0 inside sheet, <0 in air gap (voxels)
    normal_zyx: NDArray[np.float64]  # (3, Z, Y, X) exact unit sheet normal
    hinge: NDArray[np.bool_]
    delam: NDArray[np.bool_]
    invisible_seam: NDArray[np.bool_]
    surfaces: SheetSurfaceSet


# === C99 voxelizer boundary ===


def _load_vox_kernel() -> ctypes.CDLL:
    if _VOX_CACHE[0] is not None:
        return _VOX_CACHE[0]
    lib = load_native_kernel(
        "voxelize_kernel",
        "voxelize_kernel.c",
        use_pthreads=True,
    )
    dp = ctypes.POINTER(ctypes.c_double)
    i16p = ctypes.POINTER(ctypes.c_int16)
    i8p = ctypes.POINTER(ctypes.c_int8)
    lib.voxelize_sheets_analytical_f64.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        i8p,
        i16p,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        i8p,
        i16p,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        ctypes.c_int32,
    ]
    lib.voxelize_sheets_analytical_f64.restype = None
    _VOX_CACHE[0] = lib
    return lib


# === Z-marching XPBD & finite cracks ===


def _smooth_2d_field(
    nv: int,
    nu: int,
    corr_v: float,
    corr_u: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    raw = rng.standard_normal((nv, nu)).astype(np.float64)
    fv = np.fft.fftfreq(nv).astype(np.float64)[:, None]
    fu = np.fft.rfftfreq(nu).astype(np.float64)[None, :]
    filt = np.exp(-2.0 * (np.pi**2) * ((corr_v * fv) ** 2 + (corr_u * fu) ** 2))
    sm = np.fft.irfft2(np.fft.rfft2(raw) * filt, s=(nv, nu), axes=(0, 1)).astype(np.float64)
    sd = float(np.std(sm))
    return (sm - float(np.mean(sm))) / max(sd, _EPS)


def _scale_grits_to_xpbd_units(
    grits_um: Sequence[ConvexGritPoly2D],
    offset_xy_um: tuple[float, float],
) -> tuple[ConvexGritPoly2D, ...]:
    inv_u = 1.0 / _XPBD_UNIT_UM
    ox, oy = offset_xy_um
    out: list[ConvexGritPoly2D] = []
    for g in grits_um:
        out.append(
            ConvexGritPoly2D(
                grit_id=g.grit_id,
                cx=(g.cx - ox) * inv_u,
                cy=(g.cy - oy) * inv_u,
                bound_r=g.bound_r * inv_u,
                normals_xy=g.normals_xy,
                plane_dists=g.plane_dists * inv_u,
                z_center=g.z_center * inv_u,
                z_half_height=g.z_half_height * inv_u,
                equiv_diameter_vox=g.equiv_diameter_vox * inv_u,
            )
        )
    return tuple(out)


def _carve_wandering_crack(
    alive_sheet: NDArray[np.float64],
    vc: int,
    uc: int,
    half_len: int,
    along_v: bool,
    rng: np.random.Generator,
) -> None:
    """Carve one gently wandering oblique crack instead of a razor-straight grid column."""
    nv, nu = alive_sheet.shape
    slope = float(rng.uniform(-0.35, 0.35))
    cur = 0.0
    for step in range(-half_len, half_len + 1):
        cur += float(rng.normal(0.0, 0.25))
        lat = int(round(slope * float(step) + cur))
        vi = (vc + step) if along_v else (vc + lat)
        ui = (uc + lat) if along_v else (uc + step)
        if 0 <= vi < nv and 0 <= ui < nu:
            alive_sheet[max(0, vi - 1) : min(nv, vi + 2), max(0, ui - 1) : min(nu, ui + 2)] = 0.0


def _generate_finite_uv_cracks(
    edge_alive_march: NDArray[np.bool_],  # (n_march, n_sheets, n_u)
    nv: int,
    nu: int,
    dv_um: float,
    du_um: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Convert march-step XPBD crack seeds into finite-length ragged cracks in (u, v)."""
    n_march, n_sheets, n_u_xpbd = edge_alive_march.shape
    alive_uv = np.ones((n_sheets, nv, nu), dtype=np.float64)
    for s in range(n_sheets):
        broken = np.argwhere(~edge_alive_march[:, s, :])
        if broken.size == 0:
            continue
        n_pick = min(6, int(broken.shape[0]))
        picks = broken[rng.choice(broken.shape[0], size=n_pick, replace=False)]
        for m_idx, u_idx in picks:
            vc = int(round(float(m_idx) / max(float(n_march - 1), 1.0) * float(nv - 1)))
            uc = int(round(float(u_idx) / max(float(n_u_xpbd - 1), 1.0) * float(nu - 1)))
            len_um = float(rng.exponential(180.0)) + 45.0
            along_v = bool(rng.random() < 0.65)
            half_len = max(1, int(round(0.5 * len_um / (dv_um if along_v else du_um))))
            _carve_wandering_crack(alive_uv[s], vc, uc, half_len, along_v, rng)
    return alive_uv


def _march_xpbd_along_z(
    params: GeometryParams,
    domain_edge_um: float,
    grains_local: Sequence[MineralGrain3D],
    rng: np.random.Generator,
) -> tuple[
    NDArray[np.float64],  # mid_x_um (n_sheets, nv, nu)
    NDArray[np.float64],  # mid_y_um (n_sheets, nv, nu)
    NDArray[np.float64],  # v_grid_um (nv,)
    NDArray[np.float64],  # u_grid_um (nu,)
    NDArray[np.float64],  # ht_um (n_sheets, nv, nu)
    NDArray[np.float64],  # delam_um (n_sheets, nv, nu)
    NDArray[np.float64],  # alive_uv (n_sheets, nv, nu)
    NDArray[np.int8],  # hinge_uv (n_sheets, nv, nu)
]:
    """Run continuous 75 um Z-marching XPBD in canonical 10 um units and C^2-spline along v."""
    # Oversize physical span by 1.45x so any SO(3) rotation covers the full padded cube
    span_um = domain_edge_um * 1.45
    n_sheets = max(16, int(math.ceil(span_um / max(params.sheet_period_um, 60.0))) + 4)
    node_spacing_um = 28.0
    n_u_xpbd = max(72, int(math.ceil((span_um * 1.25) / node_spacing_um)))
    n_march = max(8, int(math.ceil(span_um / _Z_MARCH_STEP_UM)) + 1)
    v_march_um = np.linspace(0.0, span_um, n_march, dtype=np.float64)

    cfg = XpbdConfig(
        regime=MechanicsRegime.CURVED_WHORL_MIXED,
        n_sheets=n_sheets,
        n_nodes_per_ply=n_u_xpbd,
        node_spacing_vox=node_spacing_um / _XPBD_UNIT_UM,
        mean_sheet_gap_vox=params.sheet_period_um / _XPBD_UNIT_UM,
        scroll_radius_vox=params.scroll_radius_um / _XPBD_UNIT_UM,
        shorten_frac=params.shorten_strain,
        compact_frac=params.compact_strain,
        shear_amp=params.shear_amp,
        theta_yield_rad=params.hinge_yield_rad,
        kappa_fail_inv_vox=params.fracture_strength_inv_um * _XPBD_UNIT_UM,
        delam_open_vox=2.4,
        n_grit=0,
        n_steps=480,
        substeps=2,
    )
    grits0 = _scale_grits_to_xpbd_units(
        slice_grains_to_xpbd_obstacles(grains_local, z_um=0.0), (0.0, 0.5 * span_um)
    )
    (
        x, y, u_mat, half_thick, inv_mass, sheet_id, ply_id, node_u_idx,
        edge_prev, edge_next, rest_len, ply_partner, ply_rest_sep,
        theta_yield, kappa_fail, tensile_fail, delam_thresh, load_ax, load_ay,
        dom_bounds,
    ) = _build_initial_bilayer_arrays(cfg, rng, grits0)

    n_nodes = int(x.size)
    vx = np.zeros(n_nodes, dtype=np.float64)
    vy = np.zeros(n_nodes, dtype=np.float64)
    edge_alive = (edge_next >= 0).astype(np.int8)
    cohesion_alive = np.ones(n_nodes, dtype=np.int8)
    theta_rest = np.zeros(n_nodes, dtype=np.float64)
    plastic_accum = np.zeros(n_nodes, dtype=np.float64)

    # Initial crush equilibrium at v = 0
    _invoke_xpbd_c_kernel(
        x, y, vx, vy, inv_mass, half_thick, sheet_id, ply_id, node_u_idx,
        edge_prev, edge_next, edge_alive, rest_len, theta_rest, plastic_accum,
        theta_yield, kappa_fail, tensile_fail, ply_partner, ply_rest_sep,
        delam_thresh, cohesion_alive, load_ax, load_ay, grits0, _pack_c_grits(grits0),
        cfg, cfg.n_steps, dom_bounds, (cfg.shorten_frac, cfg.compact_frac, cfg.shear_amp),
    )

    # Smooth 2D (v_march, u) independent lateral buckling drift per sheet (avoids parallel S-bends)
    shared_z_wave = _smooth_2d_field(n_march, n_u_xpbd, 1.4, 14.0, rng)
    drift_fields = np.stack(
        [
            0.96 * _smooth_2d_field(n_march, n_u_xpbd, 0.85, 7.0, rng) + 0.15 * shared_z_wave
            for _ in range(n_sheets)
        ],
        axis=0,
    )
    march_x = np.empty((n_march, n_sheets, n_u_xpbd), dtype=np.float64)
    march_y = np.empty((n_march, n_sheets, n_u_xpbd), dtype=np.float64)
    march_alive = np.empty((n_march, n_sheets, n_u_xpbd), dtype=np.bool_)
    march_hinge = np.empty((n_march, n_sheets, n_u_xpbd), dtype=np.float64)
    base_ay = load_ay.copy()

    def _record_mid(m_i: int) -> None:
        xs = x.reshape(n_sheets, 2, n_u_xpbd)
        ys = y.reshape(n_sheets, 2, n_u_xpbd)
        march_x[m_i] = 0.5 * (xs[:, 0, :] + xs[:, 1, :]) * _XPBD_UNIT_UM
        march_y[m_i] = 0.5 * (ys[:, 0, :] + ys[:, 1, :]) * _XPBD_UNIT_UM
        ea = edge_alive.reshape(n_sheets, 2, n_u_xpbd)
        march_alive[m_i] = (ea[:, 0, :] > 0) & (ea[:, 1, :] > 0)
        pa = plastic_accum.reshape(n_sheets, 2, n_u_xpbd)
        march_hinge[m_i] = 0.5 * (pa[:, 0, :] + pa[:, 1, :])

    _record_mid(0)
    cur_bounds = (float(np.min(x)), float(np.max(x)), float(np.min(y)), float(np.max(y)))
    for m_i in range(1, n_march):
        # Update 2D (u, v) body load & local grain slice at v = v_march_um[m_i]
        d_m = np.repeat(drift_fields[:, m_i : m_i + 1, :], 2, axis=1).reshape(n_nodes)
        load_ay[:] = base_ay + 1.05 * d_m
        gr_m = _scale_grits_to_xpbd_units(
            slice_grains_to_xpbd_obstacles(grains_local, z_um=float(v_march_um[m_i])),
            (0.0, 0.5 * span_um),
        )
        _invoke_xpbd_c_kernel(
            x, y, vx, vy, inv_mass, half_thick, sheet_id, ply_id, node_u_idx,
            edge_prev, edge_next, edge_alive, rest_len, theta_rest, plastic_accum,
            theta_yield, kappa_fail, tensile_fail, ply_partner, ply_rest_sep,
            delam_thresh, cohesion_alive, load_ax, load_ay, gr_m, _pack_c_grits(gr_m),
            cfg, 48, cur_bounds, (0.0, 0.0, 0.0),
        )
        _record_mid(m_i)

    # C^2 cubic spline along v onto the continuous surface mesh (~34 um vertex spacing)
    nv = max(56, int(round(span_um / 34.0)))
    nu = n_u_xpbd
    v_grid = np.linspace(0.0, span_um, nv, dtype=np.float64)
    u_grid = u_mat[:n_u_xpbd].copy() * _XPBD_UNIT_UM

    cs_x = CubicSpline(v_march_um, march_x, axis=0, bc_type="natural")
    cs_y = CubicSpline(v_march_um, march_y, axis=0, bc_type="natural")
    mid_x = np.asarray(cs_x(v_grid), dtype=np.float64).transpose(1, 0, 2)  # (S, nv, nu)
    mid_y = np.asarray(cs_y(v_grid), dtype=np.float64).transpose(1, 0, 2)

    # Center mid_x, mid_y around 0
    mid_x -= float(np.median(mid_x))
    mid_y -= float(np.median(mid_y))

    # Lognormal 2D thickness & delamination fields in (u, v) per sheet
    ht_uv = np.empty((n_sheets, nv, nu), dtype=np.float64)
    delam_uv = np.zeros((n_sheets, nv, nu), dtype=np.float64)
    hinge_uv = np.zeros((n_sheets, nv, nu), dtype=np.int8)
    hinge_interp = np.asarray(
        CubicSpline(v_march_um, march_hinge, axis=0)(v_grid), dtype=np.float64
    ).transpose(1, 0, 2)
    hinge_uv[hinge_interp > 0.28] = 1
    # Shared axial Z-band thickness/compression field (captures coherent scroll crushing zones)
    z_band = _smooth_2d_field(nv, nu, 4.5, 22.0, rng)
    for s in range(n_sheets):
        f_th = 0.80 * _smooth_2d_field(nv, nu, 6.0, 6.0, rng) + 0.60 * z_band
        ht_uv[s] = np.clip(
            params.ply_half_thick_um * np.exp(params.thick_log_sigma * f_th),
            10.0,
            params.ply_half_thick_um * 2.3,
        )
        if params.enable_delamination and params.delam_area_fraction > 1e-4:
            f_dl = _smooth_2d_field(nv, nu, 5.0, 5.0, rng)
            thr = float(np.percentile(f_dl, 100.0 * (1.0 - params.delam_area_fraction)))
            delam_uv[s] = np.clip((f_dl - thr) / max(2.2 - thr, 0.4), 0.0, 1.0) * (
                params.delam_max_gap_um
            )

    dv_um = float(v_grid[1] - v_grid[0])
    du_um = float(u_grid[1] - u_grid[0])
    alive_uv = _generate_finite_uv_cracks(march_alive, nv, nu, dv_um, du_um, rng)
    return mid_x, mid_y, v_grid, u_grid, ht_uv, delam_uv, alive_uv, hinge_uv


# === Short-scale crinkle, contact clamp, & 3D orientation ===


def _apply_smooth_contact_clamp(
    mid_x: NDArray[np.float64],
    mid_y: NDArray[np.float64],
    nx_2d: NDArray[np.float64],
    ny_2d: NDArray[np.float64],
    ht_uv: NDArray[np.float64],
    h_all: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Smooth-min non-interpenetration clamp against immediate neighboring sheet gaps."""
    out = h_all.copy()
    n_s = int(mid_x.shape[0])
    tau = 6.0
    for s in range(n_s):
        if s + 1 < n_s:
            gap_up = (mid_x[s + 1] - mid_x[s]) * nx_2d[s] + (mid_y[s + 1] - mid_y[s]) * ny_2d[s]
            lim_up = np.maximum(0.45 * (gap_up - (ht_uv[s] + ht_uv[s + 1])), 1.0)
            out[s] = lim_up - tau * np.logaddexp(0.0, -(out[s] - lim_up) / tau)
        if s > 0:
            gap_dn = (mid_x[s] - mid_x[s - 1]) * nx_2d[s] + (mid_y[s] - mid_y[s - 1]) * ny_2d[s]
            lim_dn = np.maximum(0.45 * (gap_dn - (ht_uv[s] + ht_uv[s - 1])), 1.0)
            out[s] = -(lim_dn - tau * np.logaddexp(0.0, -(-out[s] - lim_dn) / tau))
    return out


def _apply_crinkle_and_contact_clamp(
    mid_x: NDArray[np.float64],  # (S, nv, nu)
    mid_y: NDArray[np.float64],  # (S, nv, nu)
    v_grid: NDArray[np.float64],
    u_grid: NDArray[np.float64],
    ht_uv: NDArray[np.float64],
    params: GeometryParams,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply short-scale crinkle ``h_k`` with coherence ``C(k)`` + smooth-min contact clamp."""
    if not params.enable_crinkle or params.crinkle_rms_slope <= 1e-4:
        return mid_x, mid_y
    n_s, nv, nu = mid_x.shape
    dv = float(v_grid[1] - v_grid[0])
    du = float(u_grid[1] - u_grid[0])
    fv = np.fft.fftfreq(nv, d=dv).astype(np.float64)[:, None]  # cycles / um
    fu = np.fft.rfftfreq(nu, d=du).astype(np.float64)[None, :]
    # Shorter axial crinkle correlation along v reproduces real 4- and 8-slice Z decorrelation
    k2 = (1.65 * fv) ** 2 + fu * fu
    # Power spectrum P(k) ~ (k^2 + k0^2)^(-(1 + H)) with gentle UV cutoff at lambda ~ 13 um
    k0 = 1.0 / 900.0
    p_k = ((k2 + k0 * k0) ** (-(1.0 + params.crinkle_hurst_h))) * np.exp(
        -2.0 * (np.pi * 13.0) ** 2 * k2
    )
    p_k[0, 0] = 0.0
    # Coherence spectrum C(k) = 1 / (1 + (2*pi*k*L_coh)^2)
    c_k = 1.0 / (1.0 + ((2.0 * np.pi * params.coherence_length_um) ** 2) * k2)
    sqrt_p = np.sqrt(p_k)
    sqrt_c = np.sqrt(c_k)
    sqrt_1mc = np.sqrt(np.maximum(1.0 - c_k, 0.0))

    shared_hat = np.fft.rfft2(rng.standard_normal((nv, nu)).astype(np.float64))
    h_all = np.empty((n_s, nv, nu), dtype=np.float64)
    for s in range(n_s):
        ind_hat = np.fft.rfft2(rng.standard_normal((nv, nu)).astype(np.float64))
        spec = sqrt_p * (sqrt_c * shared_hat + sqrt_1mc * ind_hat)
        h_s = np.fft.irfft2(spec, s=(nv, nu), axes=(0, 1)).astype(np.float64)
        # Normalize to exact target RMS gradient slope (rad)
        gv = np.gradient(h_s, dv, axis=0)
        gu = np.gradient(h_s, du, axis=1)
        cur_slope = float(np.sqrt(np.mean(gv * gv + gu * gu)))
        h_all[s] = h_s * (params.crinkle_rms_slope / max(cur_slope, _EPS))

    # Local 2D unit normals along cross-section (x, y)
    dx_du = np.gradient(mid_x, du, axis=2)
    dy_du = np.gradient(mid_y, du, axis=2)
    t_len = np.hypot(dx_du, dy_du) + _EPS
    nx_2d = -dy_du / t_len
    ny_2d = dx_du / t_len

    # Ensure local 2D normal points consistently in the +s sheet-stacking direction
    if n_s >= 2:
        proj = (mid_x[1:] - mid_x[:-1]) * nx_2d[:-1] + (mid_y[1:] - mid_y[:-1]) * ny_2d[:-1]
        if float(np.median(proj)) < 0.0:
            nx_2d = -nx_2d
            ny_2d = -ny_2d

    if params.enable_contact_clamp:
        h_all = _apply_smooth_contact_clamp(mid_x, mid_y, nx_2d, ny_2d, ht_uv, h_all)
    return mid_x + h_all * nx_2d, mid_y + h_all * ny_2d


def sample_train_object_rotation(
    rng: np.random.Generator,
    fixed_elev_deg: float | None = None,
) -> tuple[NDArray[np.float64], float]:
    """Draw a 3D SO(3) object rotation matching the empirical Train layer-normal distribution.

    Returns ``(R_3x3, elev_deg)`` acting on ``(z, y, x)`` vectors so local sheet normal
    ``(0, 1, 0)`` maps to an elevation angle drawn from the 18 Train blocks ``[2..70 deg]``.

    Examples:
        >>> r, el = sample_train_object_rotation(np.random.default_rng(0))
        >>> r.shape == (3, 3) and abs(float(np.linalg.det(r)) - 1.0) < 1e-12
        True
    """
    if fixed_elev_deg is None:
        base_el = TRAIN_LAYER_NORMAL_ELEV_DEG[
            int(rng.integers(0, len(TRAIN_LAYER_NORMAL_ELEV_DEG)))
        ]
        elev_deg = float(np.clip(base_el + rng.normal(0.0, 2.5), 1.0, 74.0))
    else:
        elev_deg = float(fixed_elev_deg)
    el = math.radians(elev_deg)
    az = float(rng.uniform(0.0, 2.0 * math.pi))
    roll = float(rng.uniform(-0.35, 0.35))
    # Rotate around X (tilts sheet normal (0,1,0) toward Z by elev angle), then spin in XY by az
    ce, se = math.cos(el), math.sin(el)
    ca, sa = math.cos(az), math.sin(az)
    cr, sr = math.cos(roll), math.sin(roll)
    rx = np.array([[ce, se, 0.0], [-se, ce, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]], dtype=np.float64)
    rz = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]], dtype=np.float64)
    return np.asarray(rz @ rx @ ry, dtype=np.float64), elev_deg


def _compute_surface_normals_3d(
    vz: NDArray[np.float64],
    vy: NDArray[np.float64],
    vx: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute smooth unit surface normals ``t_v x t_u`` on ``(S, nv, nu)`` meshes."""
    dz_dv, dz_du = np.gradient(vz, axis=1), np.gradient(vz, axis=2)
    dy_dv, dy_du = np.gradient(vy, axis=1), np.gradient(vy, axis=2)
    dx_dv, dx_du = np.gradient(vx, axis=1), np.gradient(vx, axis=2)
    # Cross product in (z, y, x): (dz_dv, dy_dv, dx_dv) x (dz_du, dy_du, dx_du)
    nz = dy_dv * dx_du - dx_dv * dy_du
    ny = dx_dv * dz_du - dz_dv * dx_du
    nx = dz_dv * dy_du - dy_dv * dz_du
    mag = np.sqrt(nz * nz + ny * ny + nx * nx) + _EPS
    return nz / mag, ny / mag, nx / mag


def rotate_mineral_grains(
    grains: Sequence[MineralGrain3D],
    rot_3x3: NDArray[np.float64],
    src_center_um: tuple[float, float, float],
    dst_center_um: tuple[float, float, float],
) -> tuple[MineralGrain3D, ...]:
    """Apply exact 3D SO(3) rotation to mineral grain centers and facet normals."""
    sc = np.array(src_center_um, dtype=np.float64)
    dc = np.array(dst_center_um, dtype=np.float64)
    out: list[MineralGrain3D] = []
    for g in grains:
        c_new = rot_3x3 @ (np.array(g.center_zyx_um, dtype=np.float64) - sc) + dc
        n_new = (rot_3x3 @ g.normals_zyx.T).T
        out.append(
            MineralGrain3D(
                grain_id=g.grain_id,
                center_zyx_um=(float(c_new[0]), float(c_new[1]), float(c_new[2])),
                volume_um3=g.volume_um3,
                equiv_radius_um=g.equiv_radius_um,
                contrast_papyrus=g.contrast_papyrus,
                bound_radius_um=g.bound_radius_um,
                normals_zyx=np.ascontiguousarray(n_new, dtype=np.float64),
                plane_dists_um=g.plane_dists_um,
                lobe_offsets_zyx_um=np.ascontiguousarray(
                    (rot_3x3 @ g.lobe_offsets_zyx_um.T).T, dtype=np.float64
                ),
                lobe_scales=g.lobe_scales,
                phase_contrast_papyrus=g.phase_contrast_papyrus,
            )
        )
    return tuple(out)


# === Analytical 3D voxelizer & single-sheet test ===


def build_sheet_surfaces(
    params: GeometryParams,
    padded_edge_vox: int,
    voxel_um: float,
    grains_local: Sequence[MineralGrain3D],
    rng: np.random.Generator,
    fixed_elev_deg: float | None = None,
) -> SheetSurfaceSet:
    """Execute Steps 1-3: Z-marching XPBD, crinkle+contact clamp, and 3D object rotation.

    Examples:
        >>> callable(build_sheet_surfaces)
        True
    """
    domain_um = float(padded_edge_vox) * voxel_um
    mid_x, mid_y, v_grid, u_grid, ht_uv, delam_uv, alive_uv, hinge_uv = _march_xpbd_along_z(
        params, domain_um, grains_local, rng
    )
    mid_x, mid_y = _apply_crinkle_and_contact_clamp(
        mid_x, mid_y, v_grid, u_grid, ht_uv, params, rng
    )
    n_s, nv, nu = mid_x.shape
    v_centered = v_grid - 0.5 * (float(v_grid[0]) + float(v_grid[-1]))
    loc_z = np.broadcast_to(v_centered[None, :, None], (n_s, nv, nu))

    rot, elev_deg = sample_train_object_rotation(rng, fixed_elev_deg=fixed_elev_deg)
    ctr = 0.5 * domain_um
    wz = rot[0, 0] * loc_z + rot[0, 1] * mid_y + rot[0, 2] * mid_x + ctr
    wy = rot[1, 0] * loc_z + rot[1, 1] * mid_y + rot[1, 2] * mid_x + ctr
    wx = rot[2, 0] * loc_z + rot[2, 1] * mid_y + rot[2, 2] * mid_x + ctr
    nz_d, ny_d, nx_d = _compute_surface_normals_3d(wz, wy, wx)
    u_3d = np.broadcast_to(u_grid[None, None, :], (n_s, nv, nu)).copy()
    v_3d = np.broadcast_to(v_grid[None, :, None], (n_s, nv, nu)).copy()
    return SheetSurfaceSet(
        vz_um=np.ascontiguousarray(wz, dtype=np.float64),
        vy_um=np.ascontiguousarray(wy, dtype=np.float64),
        vx_um=np.ascontiguousarray(wx, dtype=np.float64),
        nz_dir=np.ascontiguousarray(nz_d, dtype=np.float64),
        ny_dir=np.ascontiguousarray(ny_d, dtype=np.float64),
        nx_dir=np.ascontiguousarray(nx_d, dtype=np.float64),
        u_um=np.ascontiguousarray(u_3d, dtype=np.float64),
        v_um=np.ascontiguousarray(v_3d, dtype=np.float64),
        ht_um=np.ascontiguousarray(ht_uv, dtype=np.float64),
        delam_um=np.ascontiguousarray(delam_uv, dtype=np.float64),
        alive=np.ascontiguousarray(alive_uv, dtype=np.float64),
        hinge=np.ascontiguousarray(hinge_uv, dtype=np.int8),
        rotation_3x3=rot,
        elev_deg=elev_deg,
    )


def voxelize_surfaces_analytical(
    surfaces: SheetSurfaceSet,
    shape_zyx: tuple[int, int, int],
    voxel_um: float,
    margin_vox: float = 1.75,
) -> AnalyticalVoxelGeometry:
    """Step 4: Run fast C99 exact analytical triangle projection for exact 3D GT labels.

    Examples:
        >>> callable(voxelize_surfaces_analytical)
        True
    """
    nz, ny, nx = shape_zyx
    n_s, nv, nu = surfaces.vz_um.shape
    s1_id = np.full(shape_zyx, -1, dtype=np.int16)
    s1_abs_n = np.full(shape_zyx, 1e9, dtype=np.float64)
    s1_n_um = np.zeros(shape_zyx, dtype=np.float64)
    s1_u_um = np.zeros(shape_zyx, dtype=np.float64)
    s1_v_um = np.zeros(shape_zyx, dtype=np.float64)
    s1_ht_um = np.zeros(shape_zyx, dtype=np.float64)
    s1_delam_um = np.zeros(shape_zyx, dtype=np.float64)
    s1_nz = np.zeros(shape_zyx, dtype=np.float64)
    s1_ny = np.zeros(shape_zyx, dtype=np.float64)
    s1_nx = np.zeros(shape_zyx, dtype=np.float64)
    s1_hinge = np.zeros(shape_zyx, dtype=np.int8)

    s2_id = np.full(shape_zyx, -1, dtype=np.int16)
    s2_abs_n = np.full(shape_zyx, 1e9, dtype=np.float64)
    s2_n_um = np.zeros(shape_zyx, dtype=np.float64)
    s2_u_um = np.zeros(shape_zyx, dtype=np.float64)
    s2_v_um = np.zeros(shape_zyx, dtype=np.float64)
    s2_ht_um = np.zeros(shape_zyx, dtype=np.float64)
    s2_delam_um = np.zeros(shape_zyx, dtype=np.float64)

    lib = _load_vox_kernel()
    dp = ctypes.POINTER(ctypes.c_double)
    i16p = ctypes.POINTER(ctypes.c_int16)
    i8p = ctypes.POINTER(ctypes.c_int8)
    lib.voxelize_sheets_analytical_f64(
        nz,
        ny,
        nx,
        float(voxel_um),
        float(margin_vox * voxel_um),
        n_s,
        nv,
        nu,
        surfaces.vz_um.ctypes.data_as(dp),
        surfaces.vy_um.ctypes.data_as(dp),
        surfaces.vx_um.ctypes.data_as(dp),
        surfaces.nz_dir.ctypes.data_as(dp),
        surfaces.ny_dir.ctypes.data_as(dp),
        surfaces.nx_dir.ctypes.data_as(dp),
        surfaces.u_um.ctypes.data_as(dp),
        surfaces.v_um.ctypes.data_as(dp),
        surfaces.ht_um.ctypes.data_as(dp),
        surfaces.delam_um.ctypes.data_as(dp),
        surfaces.alive.ctypes.data_as(dp),
        surfaces.hinge.ctypes.data_as(i8p),
        s1_id.ctypes.data_as(i16p),
        s1_abs_n.ctypes.data_as(dp),
        s1_n_um.ctypes.data_as(dp),
        s1_u_um.ctypes.data_as(dp),
        s1_v_um.ctypes.data_as(dp),
        s1_ht_um.ctypes.data_as(dp),
        s1_delam_um.ctypes.data_as(dp),
        s1_nz.ctypes.data_as(dp),
        s1_ny.ctypes.data_as(dp),
        s1_nx.ctypes.data_as(dp),
        s1_hinge.ctypes.data_as(i8p),
        s2_id.ctypes.data_as(i16p),
        s2_abs_n.ctypes.data_as(dp),
        s2_n_um.ctypes.data_as(dp),
        s2_u_um.ctypes.data_as(dp),
        s2_v_um.ctypes.data_as(dp),
        s2_ht_um.ctypes.data_as(dp),
        s2_delam_um.ctypes.data_as(dp),
        _MAX_C_THREADS,
    )

    # Exact analytical GT labels strictly from geometry!
    eff_ht = s1_ht_um + 0.5 * s1_delam_um
    inside_1 = (s1_id >= 0) & (s1_abs_n <= eff_ht)
    # Delamination pocket sits inside the central split |n| < 0.5 * delam_um
    in_delam_void = inside_1 & (s1_delam_um > 1.0) & (s1_abs_n < 0.5 * s1_delam_um)
    solid_gt = inside_1 & (~in_delam_void)

    wrap_id = np.where(solid_gt, s1_id.astype(np.int32) + 1, 0).astype(np.int32)
    ply = np.full(shape_zyx, -1, dtype=np.int8)
    ply[solid_gt & (s1_n_um < 0.0)] = 0
    ply[solid_gt & (s1_n_um >= 0.0)] = 1

    # Continuous exact SDF in voxels: analytical inside sheets & near border, EDT in deep gaps
    sdf_ana_vox = (eff_ht - s1_abs_n) / voxel_um
    dist_air_vox = distance_transform_edt_f64(~solid_gt)
    sdf_vox = np.where(solid_gt, np.maximum(sdf_ana_vox, 0.0), -dist_air_vox)

    normal_zyx = np.stack((s1_nz, s1_ny, s1_nx), axis=0)
    # Invisible seam: where a distinct second sheet is fused within <= 1.25 vox of sheet 1
    eff_ht2 = s2_ht_um + 0.5 * s2_delam_um
    gap_to_s2_vox = (s2_abs_n - eff_ht2) / voxel_um
    invisible_seam = solid_gt & (s2_id >= 0) & (gap_to_s2_vox <= 1.25)

    return AnalyticalVoxelGeometry(
        voxel_um=voxel_um,
        s1_id=s1_id,
        s1_n_um=s1_n_um,
        s1_u_um=s1_u_um,
        s1_v_um=s1_v_um,
        s1_ht_um=s1_ht_um,
        s1_delam_um=s1_delam_um,
        s2_id=s2_id,
        s2_n_um=s2_n_um,
        s2_u_um=s2_u_um,
        s2_v_um=s2_v_um,
        s2_ht_um=s2_ht_um,
        s2_delam_um=s2_delam_um,
        wrap_id=wrap_id,
        ply=ply,
        sdf_vox=sdf_vox,
        normal_zyx=normal_zyx,
        hinge=s1_hinge.astype(np.bool_) & solid_gt,
        delam=in_delam_void,
        invisible_seam=invisible_seam,
        surfaces=surfaces,
    )
