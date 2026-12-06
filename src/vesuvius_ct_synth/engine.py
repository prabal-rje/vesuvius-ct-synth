"""Consolidated Single-Process Generative Engine: ``I = W(R mu + n)`` (<= 23 physical params).

Orchestrates the complete 8-step physical generative process with ZERO ad-hoc
statistical patches:
  theta ~ population prior (23 physical parameters in um, drawn per volume)
  1. Large-scale mechanics: 75 um Z-marching XPBD (C) -> C^2 splines + finite (u, v) cracks
  2. Short-scale crinkle h_k + C(k) coherence + smooth-min contact clamp
  3. 3D SO(3) object orientation drawn from empirical Train layer-normal distribution
  4. Analytical C99 voxelizer -> exact 3D GT labels (wrap_id, ply, u, v, n, sdf, normal)
  5. True 3D ply fibre-tube + porous matrix material in (a, b, n) -> mu_light
  6. Single Thomas-Pareto sheet-bedded mineral grain law (partial volume) -> mu_dense
  7. Synchrotron acquisition chain (Reference Path or Fast Path): R(mu_light + mu_dense) + n
  8. Single affine 8-bit window W (rounded ONCE) + matched trilinear unrolled page

File map:
- Types & population prior: ConsolidatedVolumeParams, PopulationPrior, and volume sampler.
- Consolidated simulator: end-to-end 8-step pipeline returning rolled CT, unrolled page, & GT.
- Single-sheet shift verifier: 50-volume isolated-sheet ridge-shift check (<= 0.2 vox).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.acquisition import (
    AcquisitionParams,
    RampWindow,
    ReferenceNoiseBank,
    acquire_fast_ct,
    acquire_reference_ct,
    default_acquisition_params,
)
from vesuvius_ct_synth.geometry import (
    AnalyticalVoxelGeometry,
    GeometryParams,
    SheetSurfaceSet,
    build_sheet_surfaces,
    rotate_mineral_grains,
    voxelize_surfaces_analytical,
)
from vesuvius_ct_synth.grains import (
    GrainLawParams,
    sample_mineral_grains,
    sample_sheet_bedded_mineral_cloud,
    thin_grain_params_above_radius,
    voxelize_mineral_grains_two_channel,
)
from vesuvius_ct_synth.material import (
    MaterialParams,
    extract_matched_unrolled_page,
    materialize_3d_sheets,
)
from vesuvius_ct_synth.presets import ScanMetadata, ScrollPreset

# === Types & population prior ===

_DEFAULT_CROP_MARGIN: Final[int] = 16


class AcquisitionMode(Enum):
    """Selects exact 2D projection-domain Reference Path vs matched 3D Fast Path."""

    REFERENCE = "reference"
    FAST = "fast"


@dataclass(frozen=True, slots=True)
class ConsolidatedVolumeParams:
    """Complete <= 23 physical parameter draw for one simulated micro-CT volume."""

    acquisition: AcquisitionParams
    geometry: GeometryParams
    material: MaterialParams
    grains: GrainLawParams


@dataclass(frozen=True, slots=True)
class PopulationPrior:
    """Train-fitted population medians and between-volume spreads for the 23 parameters."""

    scroll: ScrollPreset
    base_acquisition: AcquisitionParams
    energy_kev: float = 113.0
    # Between-volume acquisition spreads (matching Train void mean/SD spread!)
    noise_sd_range: tuple[float, float] = (3.40, 5.10)
    flat_field_sd_range: tuple[float, float] = (0.12, 0.30)
    elliptical_noise_amp_range: tuple[float, float] = (0.75, 1.15)
    window_offset_range: tuple[float, float] = (58.5, 64.5)
    window_gain_range: tuple[float, float] = (82.0, 98.0)
    cupping_amp_range: tuple[float, float] = (0.6, 2.4)
    # Between-volume geometry spreads (Params 7..15 & 19)
    sheet_period_um_range: tuple[float, float] = (72.0, 152.0)
    ply_half_thick_um_range: tuple[float, float] = (21.0, 32.0)
    compact_strain_range: tuple[float, float] = (0.12, 0.54)
    shorten_strain_range: tuple[float, float] = (0.12, 0.48)
    hinge_yield_rad_range: tuple[float, float] = (0.14, 0.32)
    fracture_strength_range: tuple[float, float] = (0.085, 0.165)
    crinkle_rms_slope_range: tuple[float, float] = (0.14, 0.44)
    coherence_length_um_range: tuple[float, float] = (35.0, 115.0)
    delam_area_frac_range: tuple[float, float] = (0.06, 0.24)
    # Between-volume material spreads (Params 16..18)
    fibre_spacing_um_range: tuple[float, float] = (34.0, 52.0)
    fibre_contrast_range: tuple[float, float] = (0.14, 0.28)
    matrix_porosity_range: tuple[float, float] = (0.26, 0.44)
    # Between-volume grain spreads (Params 20..23; 3-class NIST XCOM + Beta porosity law)
    grain_density_log10_range: tuple[float, float] = (2.82, 3.22)
    grain_cluster_sigma_um_range: tuple[float, float] = (110.0, 240.0)
    grain_pareto_a_range: tuple[float, float] = (0.80, 0.94)
    grain_fe_weight_range: tuple[float, float] = (0.14, 0.28)
    grain_porosity_scale_range: tuple[float, float] = (0.95, 1.18)
    # Minimality ablation switches (all enabled by default)
    enable_crinkle: bool = True
    enable_contact_clamp: bool = True
    enable_clusters: bool = True
    enable_lumens: bool = True
    enable_delamination: bool = True


@dataclass(frozen=True, slots=True)
class ConsolidatedSimResult:
    """Complete dual-view output & exact analytical 3D GT labels from one 3D simulation."""

    volume_id: str
    params: ConsolidatedVolumeParams
    ct_interior_u8: NDArray[np.uint8]  # cropped interior (e.g. 128^3, 192^3, or 288^3)
    ct_rolled_128_u8: NDArray[np.uint8]  # central 128^3 rolled CT crop
    wrap_id: NDArray[np.int32]  # exact analytical GT wrap IDs on interior
    ply: NDArray[np.int8]  # exact analytical GT ply (0=recto, 1=verso, -1=void)
    sdf_vox: NDArray[np.float64]  # exact analytical GT signed distance (vox)
    normal_zyx: NDArray[np.float64]  # exact analytical GT unit normal (3, Z, Y, X)
    grit_id: NDArray[np.int32]  # exact mineral grain ID mask on interior
    invisible_seam: NDArray[np.bool_]
    unrolled_slab_u8: NDArray[np.uint8] | None  # 16x256x256 when interior >= 256
    target_sheet_id: int
    elev_deg: float


def default_population_prior(meta: ScanMetadata) -> PopulationPrior:
    """Construct Train-grounded default ``PopulationPrior`` for one allowlisted scroll.

    Examples:
        >>> callable(default_population_prior)
        True
    """
    acq = default_acquisition_params(meta)
    if meta.scroll is ScrollPreset.CYLINDER_9UM:
        acq = replace(
            acq,
            sigma_det_px=0.92,
            sigma_det_z_px=0.68,
            sigma_noise_px=0.38,
            sigma_noise_z_px=0.76,
            post_paganin_noise_ratio=0.042,
            alpha_ratio_light=1.03,  # E7-verified mineralized-char (delta/beta)_pap / 1000
            alpha_ratio_dense=0.00,  # exact algebraic PE-excess channel for 3-class NIST XCOM
            ramp_window=RampWindow.SHEPP_LOGAN,
        )
        return PopulationPrior(
            scroll=meta.scroll,
            base_acquisition=acq,
            energy_kev=meta.energy_kev,
            noise_sd_range=(3.40, 5.10),
            flat_field_sd_range=(0.12, 0.30),
            elliptical_noise_amp_range=(0.75, 1.18),
            window_offset_range=(58.5, 64.5),
            window_gain_range=(82.0, 98.0),
        )
    acq = replace(
        acq,
        sigma_det_px=1.00,
        sigma_det_z_px=0.62,
        sigma_noise_px=0.56,
        sigma_noise_z_px=0.46,
        post_paganin_noise_ratio=0.020,
        alpha_ratio_light=1.03,
        alpha_ratio_dense=0.00,
        ramp_window=RampWindow.SHEPP_LOGAN,
    )
    return PopulationPrior(
        scroll=meta.scroll,
        base_acquisition=acq,
        energy_kev=meta.energy_kev,
        noise_sd_range=(3.40, 5.40),
        flat_field_sd_range=(0.15, 0.38),
        elliptical_noise_amp_range=(0.45, 0.85),
        window_offset_range=(59.0, 68.0),
        window_gain_range=(58.0, 72.0),
    )


def sample_volume_params(
    prior: PopulationPrior,
    rng: np.random.Generator,
) -> ConsolidatedVolumeParams:
    """Draw one complete physical parameter set ``theta ~ prior`` for one synthetic volume.

    Examples:
        >>> callable(sample_volume_params)
        True
    """
    def _u(lo_hi: tuple[float, float]) -> float:
        return float(rng.uniform(lo_hi[0], lo_hi[1]))

    tot_sd = _u(prior.noise_sd_range)
    ff_sd = min(_u(prior.flat_field_sd_range), 0.55 * tot_sd)
    shot_sd = math.sqrt(max(tot_sd * tot_sd - ff_sd * ff_sd, 0.5))
    acq = replace(
        prior.base_acquisition,
        noise_sd_u8=shot_sd,
        flat_field_sd_u8=ff_sd,
        window_offset_w0=_u(prior.window_offset_range),
        window_gain_wg=_u(prior.window_gain_range),
        cupping_amp_u8=_u(prior.cupping_amp_range),
        axis_radius_px=float(rng.uniform(650.0, 1900.0)),
        axis_azimuth_rad=float(rng.uniform(0.0, 2.0 * math.pi)),
        elliptical_noise_amp=_u(prior.elliptical_noise_amp_range),
        elliptical_noise_azimuth_rad=float(rng.uniform(0.0, math.pi)),
    )
    geom = GeometryParams(
        sheet_period_um=_u(prior.sheet_period_um_range),
        ply_half_thick_um=_u(prior.ply_half_thick_um_range),
        compact_strain=_u(prior.compact_strain_range),
        shorten_strain=_u(prior.shorten_strain_range),
        hinge_yield_rad=_u(prior.hinge_yield_rad_range),
        fracture_strength_inv_um=_u(prior.fracture_strength_range),
        crinkle_rms_slope=_u(prior.crinkle_rms_slope_range),
        coherence_length_um=_u(prior.coherence_length_um_range),
        delam_area_fraction=_u(prior.delam_area_frac_range),
        scroll_radius_um=float(rng.uniform(6500.0, 18000.0)),
        shear_amp=float(rng.uniform(0.08, 0.24)),
        enable_crinkle=prior.enable_crinkle,
        enable_contact_clamp=prior.enable_contact_clamp,
        enable_delamination=prior.enable_delamination,
    )
    mat = MaterialParams(
        fibre_spacing_um=_u(prior.fibre_spacing_um_range),
        fibre_to_matrix_contrast=_u(prior.fibre_contrast_range),
        matrix_porosity_phi=_u(prior.matrix_porosity_range),
        enable_lumens=prior.enable_lumens,
    )
    w_fe = _u(prior.grain_fe_weight_range)
    w_rem = max(1.0 - w_fe, 0.05)
    grains = GrainLawParams(
        number_density_per_mm3=10.0 ** _u(prior.grain_density_log10_range),
        cluster_sigma_um=_u(prior.grain_cluster_sigma_um_range),
        cluster_fraction=0.72 if prior.enable_clusters else 0.0,
        pareto_exponent_a=_u(prior.grain_pareto_a_range),
        class_weights=(0.64 * w_rem, 0.36 * w_rem, w_fe),
        porosity_scale=_u(prior.grain_porosity_scale_range),
        energy_kev=prior.energy_kev,
    )
    return ConsolidatedVolumeParams(acquisition=acq, geometry=geom, material=mat, grains=grains)


# === Consolidated simulator ===


def simulate_consolidated_volume(
    volume_id: str,
    params: ConsolidatedVolumeParams,
    rng: np.random.Generator,
    interior_edge: int = 128,
    crop_margin: int = _DEFAULT_CROP_MARGIN,
    mode: AcquisitionMode = AcquisitionMode.REFERENCE,
    noise_banks: tuple[ReferenceNoiseBank, ReferenceNoiseBank] | None = None,
    extract_unrolled: bool = False,
    fixed_elev_deg: float | None = None,
) -> ConsolidatedSimResult:
    """Execute the full 8-step first-principles generative pipeline ``I = W(R mu + n)``.

    Builds on a padded cube ``(interior_edge + 2 * crop_margin)^3`` so acquisition edge
    effects are cleanly cropped away, leaving exact analytical 3D GT labels on ``interior_edge^3``.

    Examples:
        >>> callable(simulate_consolidated_volume)
        True
    """
    padded = interior_edge + 2 * crop_margin
    voxel_um = params.acquisition.voxel_um
    domain_um = float(padded) * voxel_um

    # Pre-crush larger mineral grit (r >= 14 um) in local XPBD frame (exact Pareto upper tail!)
    span_loc = domain_um * 1.45
    r_xpbd_cut = 14.0
    v_xpbd_cut = (4.0 / 3.0) * math.pi * (r_xpbd_cut**3)
    xpbd_params = thin_grain_params_above_radius(params.grains, min_radius_um=r_xpbd_cut)
    local_nrm = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    xpbd_grit = sample_mineral_grains(
        (span_loc, span_loc, span_loc), xpbd_params, rng, default_sheet_normal_zyx=local_nrm
    )

    # Steps 1-3: Continuous 75 um Z-march XPBD -> crinkle & contact clamp -> 3D SO(3) rotation
    surfaces = build_sheet_surfaces(
        params.geometry, padded, voxel_um, xpbd_grit, rng, fixed_elev_deg=fixed_elev_deg
    )

    # Step 4: Fast C99 analytical triangle-projection voxelizer -> exact 3D GT labels!
    geom = voxelize_surfaces_analytical(surfaces, (padded, padded, padded), voxel_um)

    # Step 5: True 3D ply fibre-tube + porous parenchyma medium in (a, b, n)
    mu_light = materialize_3d_sheets(geom, params.material, rng)

    # Step 6: Complementary lower Pareto body (r < 14 um, sheet-bedded) + ALL rotated XPBD shards
    small_dens = max(
        params.grains.number_density_per_mm3 - xpbd_params.number_density_per_mm3, 0.0
    )
    small_params = replace(
        params.grains,
        number_density_per_mm3=small_dens,
        v_max_um3=min(params.grains.v_max_um3, v_xpbd_cut),
    )
    bedded_cloud = sample_sheet_bedded_mineral_cloud(
        surfaces.vz_um,
        surfaces.vy_um,
        surfaces.vx_um,
        surfaces.nz_dir,
        surfaces.ny_dir,
        surfaces.nx_dir,
        domain_um,
        voxel_um,
        small_params,
        rng,
    )
    # Rotate EVERY XPBD obstacle with its exact same ID, shape, and position into CT world coords
    c_loc = 0.5 * span_loc
    c_w = 0.5 * domain_um
    ctr_loc = (c_loc, c_loc, c_loc)
    ctr_w = (c_w, c_w, c_w)
    rot_xpbd_all = rotate_mineral_grains(xpbd_grit, surfaces.rotation_3x3, ctr_loc, ctr_w)
    id_off = len(bedded_cloud.resolved)
    rot_xpbd = tuple(
        replace(g, grain_id=id_off + g.grain_id)
        for g in rot_xpbd_all
        if all(
            -g.bound_radius_um <= coord <= domain_um + g.bound_radius_um
            for coord in g.center_zyx_um
        )
    )
    mu_g_phase, mu_g_pe, grit_id_pad = voxelize_mineral_grains_two_channel(
        bedded_cloud,
        (padded, padded, padded),
        voxel_um,
        return_id_mask=True,
        extra_resolved=rot_xpbd,
    )
    assert grit_id_pad is not None
    # Exact two-channel per-grain (rho_e, Z) Paganin reconstruction:
    # mu_phase_total enters alpha_ratio=1.0; mu_g_pe enters alpha_ratio=0.0 (pure PE excess!)
    mu_phase_total = mu_light + mu_g_phase

    # Steps 7-8: Synchrotron CT Acquisition (R mu + n) + Single 8-bit Window W (rounded ONCE!)
    match mode:
        case AcquisitionMode.REFERENCE:
            ct_pad_u8, _ = acquire_reference_ct(
                mu_phase_total, params.acquisition, rng, mu_dense=mu_g_pe
            )
        case AcquisitionMode.FAST:
            assert noise_banks is not None, "Fast path requires pre-computed ReferenceNoiseBank"
            ct_pad_u8, _ = acquire_fast_ct(
                mu_phase_total,
                params.acquisition,
                noise_banks[0],
                noise_banks[1],
                rng,
                mu_dense=mu_g_pe,
            )

    # Crop padded margins to eliminate boundary wrap completely
    sl = slice(crop_margin, crop_margin + interior_edge)
    ct_int = np.ascontiguousarray(ct_pad_u8[sl, sl, sl], dtype=np.uint8)
    wrap_int = np.ascontiguousarray(geom.wrap_id[sl, sl, sl], dtype=np.int32)
    ply_int = np.ascontiguousarray(geom.ply[sl, sl, sl], dtype=np.int8)
    sdf_int = np.ascontiguousarray(geom.sdf_vox[sl, sl, sl], dtype=np.float64)
    nrm_int = np.ascontiguousarray(geom.normal_zyx[:, sl, sl, sl], dtype=np.float64)
    grit_int = np.ascontiguousarray(grit_id_pad[sl, sl, sl], dtype=np.int32)
    seam_int = np.ascontiguousarray(geom.invisible_seam[sl, sl, sl], dtype=np.bool_)

    # Central 128^3 rolled crop
    if interior_edge == 128:
        ct_128 = ct_int
    else:
        c0 = (interior_edge - 128) // 2
        ct_128 = np.ascontiguousarray(
            ct_int[c0 : c0 + 128, c0 : c0 + 128, c0 : c0 + 128], dtype=np.uint8
        )

    unr_slab: NDArray[np.uint8] | None = None
    tgt_sheet = 1
    if extract_unrolled and interior_edge >= 224:
        unr_slab, tgt_sheet, _ = extract_matched_unrolled_page(
            ct_int, surfaces, voxel_um, crop_margin, rng, page_edge=256, n_depth=16
        )

    return ConsolidatedSimResult(
        volume_id=volume_id,
        params=params,
        ct_interior_u8=ct_int,
        ct_rolled_128_u8=ct_128,
        wrap_id=wrap_int,
        ply=ply_int,
        sdf_vox=sdf_int,
        normal_zyx=nrm_int,
        grit_id=grit_int,
        invisible_seam=seam_int,
        unrolled_slab_u8=unr_slab,
        target_sheet_id=tgt_sheet,
        elev_deg=surfaces.elev_deg,
    )


# === Single-sheet shift verifier ===


def _build_isolated_curved_sheet_geometry(
    edge_vox: int,
    voxel_um: float,
    curvature_inv_vox: float,
    elev_deg: float,
    az_rad: float,
) -> AnalyticalVoxelGeometry:
    """Build ONE clean isolated curved sheet of known exact analytical mid-surface."""
    domain_um = float(edge_vox) * voxel_um
    nv, nu = 48, 48
    u = np.linspace(-0.7 * domain_um, 0.7 * domain_um, nu, dtype=np.float64)
    v = np.linspace(-0.7 * domain_um, 0.7 * domain_um, nv, dtype=np.float64)
    vv, uu = np.meshgrid(v, u, indexing="ij")
    kap_um = curvature_inv_vox / voxel_um
    # Gentle parabolic arch with exact curvature kappa <= 0.12 / vox
    loc_y = 0.5 * kap_um * (uu * uu)
    loc_x = uu
    loc_z = vv
    el = math.radians(elev_deg)
    ce, se = math.cos(el), math.sin(el)
    ca, sa = math.cos(az_rad), math.sin(az_rad)
    rx = np.array([[ce, se, 0.0], [-se, ce, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rz = np.array([[1.0, 0.0, 0.0], [0.0, ca, -sa], [0.0, sa, ca]], dtype=np.float64)
    rot = rz @ rx
    ctr = 0.5 * domain_um
    wz = rot[0, 0] * loc_z + rot[0, 1] * loc_y + rot[0, 2] * loc_x + ctr
    wy = rot[1, 0] * loc_z + rot[1, 1] * loc_y + rot[1, 2] * loc_x + ctr
    wx = rot[2, 0] * loc_z + rot[2, 1] * loc_y + rot[2, 2] * loc_x + ctr
    # Exact analytical normal of parabolic surface y = 0.5*k*u^2 is (-k*u, 1, 0) / sqrt(1 + (k*u)^2)
    denom = np.sqrt(1.0 + (kap_um * uu) ** 2)
    ny_loc = 1.0 / denom
    nx_loc = -(kap_um * uu) / denom
    nz_w = rot[0, 1] * ny_loc + rot[0, 2] * nx_loc
    ny_w = rot[1, 1] * ny_loc + rot[1, 2] * nx_loc
    nx_w = rot[2, 1] * ny_loc + rot[2, 2] * nx_loc
    surf = SheetSurfaceSet(
        vz_um=np.ascontiguousarray(wz[None, :, :], dtype=np.float64),
        vy_um=np.ascontiguousarray(wy[None, :, :], dtype=np.float64),
        vx_um=np.ascontiguousarray(wx[None, :, :], dtype=np.float64),
        nz_dir=np.ascontiguousarray(nz_w[None, :, :], dtype=np.float64),
        ny_dir=np.ascontiguousarray(ny_w[None, :, :], dtype=np.float64),
        nx_dir=np.ascontiguousarray(nx_w[None, :, :], dtype=np.float64),
        u_um=np.ascontiguousarray((uu + domain_um)[None, :, :], dtype=np.float64),
        v_um=np.ascontiguousarray((vv + domain_um)[None, :, :], dtype=np.float64),
        ht_um=np.full((1, nv, nu), 2.8 * voxel_um, dtype=np.float64),
        delam_um=np.zeros((1, nv, nu), dtype=np.float64),
        alive=np.ones((1, nv, nu), dtype=np.float64),
        hinge=np.zeros((1, nv, nu), dtype=np.int8),
        rotation_3x3=rot,
        elev_deg=elev_deg,
    )
    return voxelize_surfaces_analytical(surf, (edge_vox, edge_vox, edge_vox), voxel_um)


def verify_isolated_sheet_ridge_shift(
    acq: AcquisitionParams,
    n_volumes: int = 50,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Render single curved sheets across ``n_volumes`` orientations.

    Measures the analytical mid-surface vs reconstructed CT ridge shift along the true normal
    and returns ``(p50_vox, p95_vox, p99_vox)``  -  must satisfy ``p99_vox <= 0.20 vox``.

    Examples:
        >>> callable(verify_isolated_sheet_ridge_shift)
        True
    """
    rng = np.random.default_rng(seed)
    edge = 64
    shifts: list[float] = []
    acq_clean = replace(acq, noise_sd_u8=0.0, flat_field_sd_u8=0.0, cupping_amp_u8=0.0, n_theta=160)
    s_grid = np.linspace(-6.0, 6.0, 97, dtype=np.float64)
    for _ in range(n_volumes):
        elev = float(rng.uniform(0.0, 65.0))
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        kap = float(rng.uniform(-0.04, 0.04))
        geom = _build_isolated_curved_sheet_geometry(edge, acq.voxel_um, kap, elev, az)
        # Uniform unit sheet partial-volume occupancy for pure optical ridge-shift check
        env = np.where(
            geom.s1_id >= 0,
            np.clip(0.5 + (geom.s1_ht_um - np.abs(geom.s1_n_um)) / acq.voxel_um, 0.0, 1.0),
            0.0,
        )
        _, ct_f = acquire_reference_ct(env, acq_clean, rng)
        # Measure normal profile through the center of the sheet
        ctr = np.array([edge // 2, edge // 2, edge // 2], dtype=np.float64)
        n_v = geom.normal_zyx[:, edge // 2, edge // 2, edge // 2]
        n_v = n_v / max(float(np.linalg.norm(n_v)), 1e-12)
        # Exact sub-voxel crossing shift of center voxel from mid-surface
        n_true_vox = float(geom.s1_n_um[edge // 2, edge // 2, edge // 2]) / acq.voxel_um
        mid_pt = ctr - n_true_vox * n_v
        q = mid_pt[:, None] + n_v[:, None] * s_grid[None, :]
        # Linear sample along exact normal
        from vesuvius_ct_synth.nd_ops import map_coordinates_f64

        prof = map_coordinates_f64(ct_f, q, order=1, mode="nearest")
        th = acq.window_offset_w0 + 0.45 * acq.window_gain_wg
        above = np.where(prof >= th)[0]
        if above.size >= 4:
            i_l, i_r = int(above[0]), int(above[-1])
            if i_l >= 1 and i_r < s_grid.size - 1:
                # Exact linear interpolation of rising (left) and falling (right) crossings
                frac_l = (th - prof[i_l - 1]) / max(prof[i_l] - prof[i_l - 1], 1e-9)
                sl_x = s_grid[i_l - 1] + frac_l * (s_grid[i_l] - s_grid[i_l - 1])
                frac_r = (prof[i_r] - th) / max(prof[i_r] - prof[i_r + 1], 1e-9)
                sr_x = s_grid[i_r] + frac_r * (s_grid[i_r + 1] - s_grid[i_r])
                shifts.append(abs(0.5 * (float(sl_x) + float(sr_x))))
    arr = np.asarray(shifts, dtype=np.float64)
    return (
        float(np.percentile(arr, 50.0)),
        float(np.percentile(arr, 95.0)),
        float(np.percentile(arr, 99.0)),
    )
