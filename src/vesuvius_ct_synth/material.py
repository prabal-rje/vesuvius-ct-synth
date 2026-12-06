"""Mechanics: True 3D Ply Fibre-Tube + Anisotropic Porous Matrix Material & Matched Unroller.

Implements Step 5 of the consolidated material pipeline strictly in physical micrometres
in each ply's own orthogonal ``(a, b, n)`` coordinate frame (ZERO slits, kollesis, 1D cord
profiles, z-foam sines, mineral sprites, or quantile tail tables!):
- Hard-core Poisson vascular fibre tubes in ``(b, n)`` with lognormal radii, exponential
  finite lengths, and frayed/tapered tips terminating at staggered positions along ``(a, n)``.
- Anisotropic Gaussian thresholded porous parenchyma matrix ``Z(a, b, n) > z_phi`` with
  ``ell_a >> ell_b ~ ell_n`` (concentrating 77-94% of in-plane energy along recto/verso axes).
- Linear additive partial-volume evaluation into ``mu_light`` across primary & touching sheets.
- Matched trilinear (``order=1``) unrolled page extractor avoiding cubic-spline ringing.

File map:
- Types & constants: MaterialParams and PlyTexture3D frozen records.
- 3D ply medium synthesis: hard-core Poisson fibre tubes + anisotropic porous matrix in (a,b,n).
- Volumetric materializer: trilinear (a, b, n) lookup with linear additive partial volume.
- Matched unrolled page extractor: trilinear normal reslicing along Step-3 analytical meshes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.geometry import AnalyticalVoxelGeometry, SheetSurfaceSet
from vesuvius_ct_synth.nd_ops import gaussian_blur_f64, map_coordinates_f64

# === Types & constants ===

_TILE_NA: Final[int] = 256  # along-fibre grid points (~5 um pitch -> 1280 um tile)
_TILE_NB: Final[int] = 128  # cross-fibre grid points (~5 um pitch -> 640 um tile)
_TILE_NN: Final[int] = 16  # through-ply grid points (~3 um pitch -> 48 um ply depth)
_TILE_PITCH_AB_UM: Final[float] = 5.0
_TILE_DEPTH_UM: Final[float] = 48.0
_EPS: Final[float] = 1e-12


@dataclass(frozen=True, slots=True)
class MaterialParams:
    """Parameters 16..18 for true 3D ply fibre-tube + porous parenchyma media (physical um)."""

    fibre_spacing_um: float = 44.0  # (16) hard-core vascular bundle spacing in (b, n) (um)
    fibre_to_matrix_contrast: float = 0.68  # (17) bundle-wall excess over porous parenchyma
    matrix_porosity_phi: float = 0.30  # (18) parenchyma air-pore volume fraction
    fibre_mean_length_um: float = 420.0  # exponential finite bundle length along a (um)
    matrix_base_mu: float = 0.74  # canonical parenchyma solid attenuation (papyrus units)
    enable_lumens: bool = True  # minimality ablation toggle (hollow vascular bundle cores)

    def __post_init__(self) -> None:
        if self.fibre_spacing_um <= 8.0:
            raise ValueError("fibre_spacing_um must exceed 8 um")
        if not (0.0 <= self.matrix_porosity_phi < 0.85):
            raise ValueError("matrix_porosity_phi must lie in [0, 0.85)")


@dataclass(frozen=True, slots=True)
class PlyTexture3D:
    """Tileable 3D float64 ply attenuation volume in ``(a, b, n)`` micrometre coordinates."""

    tex_abn: NDArray[np.float64]  # shape (_TILE_NA, _TILE_NB, _TILE_NN)
    la_um: float
    lb_um: float
    ln_um: float


# === 3D ply medium synthesis ===


def _hardcore_poisson_bn_centres(
    lb_um: float,
    ln_um: float,
    spacing_um: float,
    rng: np.random.Generator,
) -> list[tuple[float, float]]:
    """Matérn-II hard-core Poisson fibre bundle centres in cross-section ``(b, n)``."""
    min_dist = 0.70 * spacing_um
    # Target areal density ~ 1 / spacing_um^2 across cross-section (b, n)
    area = lb_um * ln_um
    n_prop = max(8, int(round(3.2 * area / (spacing_um * spacing_um))))
    cand_b = rng.uniform(0.0, lb_um, size=n_prop)
    cand_n = rng.uniform(0.15 * ln_um, 0.85 * ln_um, size=n_prop)
    kept: list[tuple[float, float]] = []
    for i in range(n_prop):
        bi, ni = float(cand_b[i]), float(cand_n[i])
        ok = True
        for kb, kn in kept:
            db = abs(bi - kb)
            db = min(db, lb_um - db)  # periodic in b
            dn = ni - kn
            if db * db + dn * dn < min_dist * min_dist:
                ok = False
                break
        if ok:
            kept.append((bi, ni))
    return kept


def _paint_finite_fibre_tubes(
    a_um: NDArray[np.float64],
    b_um: NDArray[np.float64],
    n_um: NDArray[np.float64],
    centres_bn: list[tuple[float, float]],
    params: MaterialParams,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Paint finite-length fraying/tapered fibre tubes with optional hollow lumens in (a,b,n)."""
    na, nb, nn = int(a_um.size), int(b_um.size), int(n_um.size)
    la_um = float(na) * _TILE_PITCH_AB_UM
    lb_um = float(nb) * _TILE_PITCH_AB_UM
    tube_field = np.zeros((na, nb, nn), dtype=np.float64)
    lumen_cut = np.ones((na, nb, nn), dtype=np.float64)
    r_med = 0.25 * params.fibre_spacing_um
    taper_um = 40.0

    for bc, nc in centres_bn:
        # Place 1..3 staggered finite segments along a so bundles start/terminate at varied (a, n)
        a_cursor = float(rng.uniform(0.0, 0.35 * la_um))
        while a_cursor < la_um:
            seg_len = float(rng.exponential(params.fibre_mean_length_um)) + 95.0
            a0 = a_cursor
            a1 = a_cursor + seg_len
            a_cursor = a1 + float(rng.uniform(25.0, 140.0))

            rad = float(np.clip(r_med * math.exp(float(rng.normal(0.0, 0.22))), 5.0, 22.0))
            b_drift = float(rng.normal(0.0, 6.0))
            n_drift = float(rng.normal(0.0, 3.0))
            # Periodic distance along a inside [a0, a1]
            da = np.mod(a_um - a0, la_um)
            in_seg = da <= min(seg_len, la_um - 10.0)
            if not np.any(in_seg):
                continue
            a_idx = np.where(in_seg)[0]
            s_loc = da[a_idx]
            # Smooth frayed/tapered bundle tips over taper_um at both ends
            tip = np.minimum(
                np.clip(s_loc / taper_um, 0.0, 1.0),
                np.clip((seg_len - s_loc) / taper_um, 0.0, 1.0),
            )
            r_a = rad * (0.35 + 0.65 * np.sqrt(tip))
            phase = s_loc / max(seg_len, 1.0)
            b_pos = np.mod(bc + b_drift * np.sin(math.pi * phase), lb_um)
            n_pos = nc + n_drift * (phase - 0.5)

            db = np.abs(b_um[None, :] - b_pos[:, None])
            db = np.minimum(db, lb_um - db)
            dn = n_um[None, :] - n_pos[:, None]
            dist = np.sqrt(db[:, :, None] ** 2 + dn[:, None, :] ** 2)
            r3 = r_a[:, None, None]
            # Smooth tube occupancy (wall width ~ 4 um partial volume)
            occ = np.clip(0.5 + (r3 - dist) / 4.5, 0.0, 1.0) * tip[:, None, None]
            tube_field[a_idx] = np.maximum(tube_field[a_idx], occ)
            if params.enable_lumens and rad >= 7.5:
                r_lum = 0.44 * r3
                lum = np.clip(0.5 + (r_lum - dist) / 2.8, 0.0, 1.0) * tip[:, None, None]
                lumen_cut[a_idx] = np.minimum(lumen_cut[a_idx], 1.0 - 0.80 * lum)
    return tube_field * lumen_cut


def synthesize_ply_texture_3d(
    params: MaterialParams,
    rng: np.random.Generator,
) -> PlyTexture3D:
    """Synthesize one true 3D tileable ply medium (fibre tubes + porous matrix) in ``(a, b, n)``.

    Examples:
        >>> t = synthesize_ply_texture_3d(MaterialParams(), np.random.default_rng(0))
        >>> t.tex_abn.dtype == np.float64 and float(t.tex_abn.max()) > 0.8
        True
    """
    la_um = float(_TILE_NA) * _TILE_PITCH_AB_UM
    lb_um = float(_TILE_NB) * _TILE_PITCH_AB_UM
    ln_um = _TILE_DEPTH_UM
    a_um = np.arange(_TILE_NA, dtype=np.float64) * _TILE_PITCH_AB_UM
    b_um = np.arange(_TILE_NB, dtype=np.float64) * _TILE_PITCH_AB_UM
    n_um = np.linspace(0.0, ln_um, _TILE_NN, dtype=np.float64)

    # 1. Multi-scale botanical parenchyma: macro-bands + 20-um cellular walls in (a, b, n)
    white_m = rng.standard_normal((_TILE_NA, _TILE_NB, _TILE_NN)).astype(np.float64)
    white_c = rng.standard_normal((_TILE_NA, _TILE_NB, _TILE_NN)).astype(np.float64)
    fa = np.fft.fftfreq(_TILE_NA, d=_TILE_PITCH_AB_UM).astype(np.float64)[:, None, None]
    fb = np.fft.fftfreq(_TILE_NB, d=_TILE_PITCH_AB_UM).astype(np.float64)[None, :, None]
    fn = np.fft.rfftfreq(_TILE_NN, d=ln_um / float(_TILE_NN)).astype(np.float64)[None, None, :]
    f_macro = np.exp(-2.0 * (np.pi**2) * ((95.0 * fa) ** 2 + (18.0 * fb) ** 2 + (12.0 * fn) ** 2))
    f_cell = np.exp(-2.0 * (np.pi**2) * ((65.0 * fa) ** 2 + (9.5 * fb) ** 2 + (8.0 * fn) ** 2))
    zm = np.fft.irfftn(
        np.fft.rfftn(white_m) * f_macro, s=(_TILE_NA, _TILE_NB, _TILE_NN), axes=(0, 1, 2)
    ).astype(np.float64)
    zc = np.fft.irfftn(
        np.fft.rfftn(white_c) * f_cell, s=(_TILE_NA, _TILE_NB, _TILE_NN), axes=(0, 1, 2)
    ).astype(np.float64)
    zm = (zm - float(np.mean(zm))) / max(float(np.std(zm)), _EPS)
    zc = (zc - float(np.mean(zc))) / max(float(np.std(zc)), _EPS)
    z_field = 0.55 * zm + 0.85 * zc
    z_field = (z_field - float(np.mean(z_field))) / max(float(np.std(z_field)), _EPS)
    z_phi = float(np.percentile(z_field, 100.0 * params.matrix_porosity_phi))
    # Smooth partial-volume porous cellular-foam parenchyma in [0.45, 1.0] with modest
    # dense-char/vascular modulation (hits btail ~ 0.24 without erasing sheet centerlines)
    solid_mat = 0.45 + 0.55 / (1.0 + np.exp(-(z_field - z_phi) / 0.38))
    char_var = 1.0 + 0.14 * np.clip(zc, -1.15, 1.40)

    # 2. Hard-core Poisson finite fraying vascular fibre tubes in (b, n)
    centres = _hardcore_poisson_bn_centres(lb_um, ln_um, params.fibre_spacing_um, rng)
    tubes = _paint_finite_fibre_tubes(a_um, b_um, n_um, centres, params, rng)

    # 3. Combine linearly: porous parenchyma base + vascular cellulose bundles
    mu_ply = params.matrix_base_mu * solid_mat * char_var + (
        params.fibre_to_matrix_contrast * tubes
    )
    # Subtle longitudinal modulation along a (vascular nodes/parenchyma cross-walls)
    mu_ply = np.maximum(mu_ply, 0.0)
    return PlyTexture3D(tex_abn=mu_ply, la_um=la_um, lb_um=lb_um, ln_um=ln_um)


# === Volumetric materializer ===


def _evaluate_one_sheet_slot(
    sheet_id: NDArray[np.int16],
    n_um: NDArray[np.float64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    ht_um: NDArray[np.float64],
    delam_um: NDArray[np.float64],
    voxel_um: float,
    ply_bank: tuple[PlyTexture3D, ...],
    sheet_offsets_ab: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate 3D ply attenuation with exact sub-voxel partial-volume envelope on one slot."""
    out = np.zeros(n_um.shape, dtype=np.float64)
    eff_ht = ht_um + 0.5 * delam_um
    abs_n = np.abs(n_um)
    # Sub-voxel partial-volume envelope across outer sheet walls & internal delamination pocket
    env = np.clip(0.5 + (eff_ht - abs_n) / voxel_um, 0.0, 1.0)
    has_delam = delam_um > 1.0
    if np.any(has_delam):
        dl_env = np.clip(0.5 + (abs_n - 0.5 * delam_um) / voxel_um, 0.0, 1.0)
        env = np.where(has_delam, env * dl_env, env)
    active = (sheet_id >= 0) & (env > 1e-4)
    if not np.any(active):
        return out

    idx = np.where(active)
    sid = sheet_id[idx].astype(np.int64)
    n_act = n_um[idx]
    u_act = u_um[idx]
    v_act = v_um[idx]
    ht_act = np.maximum(ht_um[idx], 8.0)
    dl_act = delam_um[idx]
    env_act = env[idx]

    # Orthogonal 2-ply orientation: ply 0 (recto, n < 0) runs along u; ply 1 (verso, n >= 0) along v
    is_verso = n_act >= 0.0
    n_local_um = np.where(
        dl_act > 1.0, np.maximum(np.abs(n_act) - 0.5 * dl_act, 0.0), np.abs(n_act)
    )
    n_frac = np.clip(n_local_um / ht_act, 0.0, 1.0)

    n_bank = len(ply_bank)
    vals = np.empty(sid.size, dtype=np.float64)
    for b_i in range(n_bank):
        m_b = (sid % n_bank) == b_i
        if not np.any(m_b):
            continue
        tex = ply_bank[b_i]
        s_b = sid[m_b]
        off_a = sheet_offsets_ab[s_b, 0]
        off_b = sheet_offsets_ab[s_b, 1]
        vers_b = is_verso[m_b]
        a_coord = np.where(vers_b, v_act[m_b], u_act[m_b]) + off_a
        b_coord = np.where(vers_b, u_act[m_b], v_act[m_b]) + off_b
        # Map physical um coordinates into periodic 3D ply texture indices
        ia = np.mod(a_coord, tex.la_um) / tex.la_um * float(_TILE_NA)
        ib = np.mod(b_coord, tex.lb_um) / tex.lb_um * float(_TILE_NB)
        in_d = n_frac[m_b] * float(_TILE_NN - 1)
        sampled = map_coordinates_f64(
            tex.tex_abn,
            np.stack((ia, ib, in_d), axis=0),
            order=1,
            mode="wrap",
        )
        vals[m_b] = sampled
    out[idx] = vals * env_act
    return out


def materialize_3d_sheets(
    geom: AnalyticalVoxelGeometry,
    params: MaterialParams,
    rng: np.random.Generator,
    n_ply_variants: int = 3,
) -> NDArray[np.float64]:
    """Step 5: Evaluate true 3D ply media into ``mu_light`` with additive partial volume.

    Examples:
        >>> callable(materialize_3d_sheets)
        True
    """
    ply_bank = tuple(synthesize_ply_texture_3d(params, rng) for _ in range(n_ply_variants))
    n_s = int(geom.surfaces.vz_um.shape[0])
    sheet_offsets = rng.uniform(0.0, 1200.0, size=(n_s, 2)).astype(np.float64)
    mu1 = _evaluate_one_sheet_slot(
        geom.s1_id,
        geom.s1_n_um,
        geom.s1_u_um,
        geom.s1_v_um,
        geom.s1_ht_um,
        geom.s1_delam_um,
        geom.voxel_um,
        ply_bank,
        sheet_offsets,
    )
    mu2 = _evaluate_one_sheet_slot(
        geom.s2_id,
        geom.s2_n_um,
        geom.s2_u_um,
        geom.s2_v_um,
        geom.s2_ht_um,
        geom.s2_delam_um,
        geom.voxel_um,
        ply_bank,
        sheet_offsets,
    )
    # Linear partial-volume addition bounded by compressed-contact cellulose cap (<= 1.22:
    # hits real grain-masked [205..214]/[185..194] bright tail ~0.24 without contact seams)
    return np.minimum(mu1 + mu2, 1.22)


# === Matched unrolled page extractor ===


def _select_best_interior_sheet(
    surfaces: SheetSurfaceSet,
    vol_shape_zyx: tuple[int, int, int],
    voxel_um: float,
    margin_vox: float = 18.0,
) -> tuple[int, NDArray[np.float64], NDArray[np.float64]]:
    """Select the central sheet with largest valid interior 2D patch inside the cropped volume."""
    nz, ny, nx = vol_shape_zyx
    # Voxel index i sits at world coordinate (i + 0.5) * voxel_um
    vz = surfaces.vz_um / voxel_um - 0.5
    vy = surfaces.vy_um / voxel_um - 0.5
    vx = surfaces.vx_um / voxel_um - 0.5
    lo = margin_vox
    best_s = int(vz.shape[0] // 2)
    best_cnt = -1
    for s in range(vz.shape[0]):
        ok = (
            (vz[s] >= lo)
            & (vz[s] <= float(nz) - lo)
            & (vy[s] >= lo)
            & (vy[s] <= float(ny) - lo)
            & (vx[s] >= lo)
            & (vx[s] <= float(nx) - lo)
            & (surfaces.alive[s] > 0.5)
        )
        cnt = int(np.count_nonzero(ok))
        if cnt > best_cnt:
            best_cnt = cnt
            best_s = s
    pts = np.stack((vz[best_s], vy[best_s], vx[best_s]), axis=0)
    nrm = np.stack(
        (surfaces.nz_dir[best_s], surfaces.ny_dir[best_s], surfaces.nx_dir[best_s]), axis=0
    )
    return best_s, pts, nrm


def _build_rotated_uv_coords(
    pts: NDArray[np.float64],
    vc: float,
    uc: float,
    pe_full: int,
    uv_pitch: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Build randomly rotated conformal ``(v, u)`` coordinates inside the valid mesh interior."""
    _, nv, nu = pts.shape
    dv_vox = max(float(np.median(np.linalg.norm(np.diff(pts, axis=1), axis=0))), 0.5)
    du_vox = max(float(np.median(np.linalg.norm(np.diff(pts, axis=2), axis=0))), 0.5)
    # Draw uniform in-plane unroller tangent orientation (eliminates 0/90-deg pixel-axis tell)
    psi_uv = float(rng.uniform(0.0, 2.0 * math.pi))
    cos_p, sin_p = math.cos(psi_uv), math.sin(psi_uv)
    lin = (np.arange(pe_full, dtype=np.float64) - 0.5 * float(pe_full - 1)) * uv_pitch
    gy, gx = np.meshgrid(lin, lin, indexing="ij")
    dv_off = (cos_p * gy - sin_p * gx) / dv_vox
    du_off = (sin_p * gy + cos_p * gx) / du_vox
    # Keep entire rotated square strictly inside [1, nv-2] x [1, nu-2] (zero border clamping!)
    max_dv = float(np.max(np.abs(dv_off)))
    max_du = float(np.max(np.abs(du_off)))
    avail_v = max(0.5 * float(nv - 3), 1.0)
    avail_u = max(0.5 * float(nu - 3), 1.0)
    scale = min(1.0, avail_v / max(max_dv, 1e-6), avail_u / max(max_du, 1e-6))
    dv_off *= scale
    du_off *= scale
    m_v = float(np.max(np.abs(dv_off))) + 1.0
    m_u = float(np.max(np.abs(du_off))) + 1.0
    vc_safe = float(np.clip(vc, m_v, max(m_v, float(nv - 1) - m_v)))
    uc_safe = float(np.clip(uc, m_u, max(m_u, float(nu - 1) - m_u)))
    vv = np.clip(vc_safe + dv_off, 0.5, float(nv) - 1.5)
    uu = np.clip(uc_safe + du_off, 0.5, float(nu) - 1.5)
    return np.stack((vv, uu), axis=0)


def _smooth_fracture_teleports(surf_pad: NDArray[np.float64]) -> NDArray[np.float64]:
    """Bridge sharp XPBD fracture coordinate jumps on the continuous community surface mesh."""
    out = surf_pad.copy()
    dy = np.linalg.norm(np.diff(out, axis=1, prepend=out[:, :1, :]), axis=0)
    dx = np.linalg.norm(np.diff(out, axis=2, prepend=out[:, :, :1]), axis=0)
    step_med = max(float(np.median(np.hypot(dy, dx))), 0.25)
    jump_mask = np.maximum(dy, dx) > 2.6 * step_med
    if np.any(jump_mask):
        # Smooth across fracture discontinuities so the surface unroller bridges tears smoothly
        sm_wide = np.stack([gaussian_blur_f64(out[c], sigma=4.0) for c in range(3)], axis=0)
        blend = np.clip(gaussian_blur_f64(jump_mask.astype(np.float64), sigma=2.5) * 3.0, 0.0, 1.0)
        out = out * (1.0 - blend[None, :, :]) + sm_wide * blend[None, :, :]
    return np.stack([gaussian_blur_f64(out[c], sigma=1.5) for c in range(3)], axis=0)


def _resample_tifxyz_coarse_mesh(
    surf_pad: NDArray[np.float64],
    nrm_pad: NDArray[np.float64],
    p_pad: int,
    page_edge: int,
    tracking_drift_vox: float,
    slab_phase_range_vox: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Resample surface & per-quad normals via literal 1/20-scale ``vc_render`` ``tifxyz`` mesh.

    Matches real ``vc_render`` geometry: smooth continuous reference surface ``P(y, x)`` at
    mid-depth ``d = 0`` (low 20-px 3rd-diff excess ~0.04) paired with piecewise-constant
    per-quad normals ``N_quad`` from the ``~20.0-20.6`` px coarse ``tifxyz`` grid (giving the
    exact +0.40..+0.60 outer-face 3rd-diff excess at ``d = +-7.5`` with zero added noise).
    """
    pe_full = int(surf_pad.shape[1])
    n_len0 = np.sqrt(nrm_pad[0] ** 2 + nrm_pad[1] ** 2 + nrm_pad[2] ** 2) + _EPS
    n_u0 = nrm_pad / n_len0[None, :, :]
    surf_tracked = surf_pad
    if tracking_drift_vox > 1e-4 or slab_phase_range_vox > 1e-4:
        # Locally wandering tracking drift (corr ~ 22-38 px) decorrelates distant 32-px tiles
        sig_drift = float(rng.uniform(22.0, 38.0))
        d_raw = gaussian_blur_f64(
            rng.standard_normal((pe_full, pe_full)).astype(np.float64), sigma=sig_drift
        )
        d_raw = (d_raw - float(np.mean(d_raw))) / max(float(np.std(d_raw)), _EPS)
        slab_phase = float(rng.uniform(-slab_phase_range_vox, slab_phase_range_vox))
        surf_tracked = surf_pad + (d_raw * tracking_drift_vox + slab_phase)[None, :, :] * n_u0

    sl_c = slice(p_pad, p_pad + page_edge)
    surf_fine = np.ascontiguousarray(surf_tracked[:, sl_c, sl_c], dtype=np.float64)

    # Exact 1/20-scale tifxyz mesh spacing (20.0 px, with occasional 20.5 px conformal stretch)
    st = 20.0 if rng.random() < 0.70 else 20.5
    ph_y = float(rng.integers(0, 20))
    ph_x = float(rng.integers(0, 20))
    y0 = float(p_pad) - st - ph_y
    x0 = float(p_pad) - st - ph_x
    n_cy = int(math.ceil((float(page_edge) + 3.0 * st) / st)) + 1
    n_cx = int(math.ceil((float(page_edge) + 3.0 * st) / st)) + 1
    gy_c, gx_c = np.meshgrid(
        y0 + np.arange(n_cy, dtype=np.float64) * st,
        x0 + np.arange(n_cx, dtype=np.float64) * st,
        indexing="ij",
    )
    c_coords = np.stack(
        (
            np.clip(gy_c, 0.0, float(pe_full - 1)),
            np.clip(gx_c, 0.0, float(pe_full - 1)),
        ),
        axis=0,
    )
    p_coarse = np.stack(
        [map_coordinates_f64(surf_tracked[c], c_coords, order=1, mode="nearest") for c in range(3)],
        axis=0,
    )
    # Exact symmetric vc_render normal field: upsample coarse 1/20 tifxyz P_coarse bilinearly
    # and take centered finite differences (gives exact symmetry cov_next/prev ~ 1.00 at grid
    # lines, mid_x ~ +0.04 at d=0, and out_x ~ +0.40..+0.65 at outer faces d=+-7.5!)
    py_f = (float(p_pad) + np.arange(page_edge, dtype=np.float64) - y0) / st
    px_f = (float(p_pad) + np.arange(page_edge, dtype=np.float64) - x0) / st
    qy_l, qx_l = np.meshgrid(
        np.clip(py_f, 0.0, float(n_cy - 1)),
        np.clip(px_f, 0.0, float(n_cx - 1)),
        indexing="ij",
    )
    q_lin = np.stack((qy_l, qx_l), axis=0)
    p_bilin = np.stack(
        [map_coordinates_f64(p_coarse[c], q_lin, order=1, mode="nearest") for c in range(3)],
        axis=0,
    )
    dp_dy = np.gradient(p_bilin, axis=1)
    dp_dx = np.gradient(p_bilin, axis=2)
    n_vc = np.cross(dp_dy, dp_dx, axis=0)
    n_ref = np.ascontiguousarray(n_u0[:, sl_c, sl_c], dtype=np.float64)
    if float(np.median(np.sum(n_vc * n_ref, axis=0))) < 0.0:
        n_vc = -n_vc
    nvc_len = np.sqrt(n_vc[0] ** 2 + n_vc[1] ** 2 + n_vc[2] ** 2) + _EPS
    n_vc = n_vc / nvc_len[None, :, :]
    # Gentle 0.8-px symmetric blend matches real vc_render outer-face 3rd-diff excess (+0.45..+0.60)
    w_vc = float(rng.uniform(0.28, 0.45))
    n_vc_sm = np.stack([gaussian_blur_f64(n_vc[c], sigma=0.8) for c in range(3)], axis=0)
    n_fine = (1.0 - w_vc) * n_ref + w_vc * n_vc_sm
    nf_len = np.sqrt(n_fine[0] ** 2 + n_fine[1] ** 2 + n_fine[2] ** 2) + _EPS
    return surf_fine, n_fine / nf_len[None, :, :]


def extract_matched_unrolled_page(
    ct_u8: NDArray[np.uint8],
    surfaces: SheetSurfaceSet,
    voxel_um: float,
    crop_offset_vox: int,
    rng: np.random.Generator,
    page_edge: int = 256,
    n_depth: int = 16,
    tracking_drift_vox: float = 4.4,
    slab_phase_range_vox: float = 2.4,
    uv_vox_per_px: float | None = None,
) -> tuple[NDArray[np.uint8], int, NDArray[np.float64]]:
    """Extract a ``(16, 256, 256)`` unrolled page slab via trilinear (order=1) resampling.

    Uses random tangent-plane orientation ``psi_uv ~ U(0, 2*pi)``, smooth bridging across
    XPBD fractures, conformal UV pitch (~0.72-0.80 vox/px), locally wandering surface
    tracking drift, and literal 1/20-scale ``tifxyz`` bilinear mesh resampling without
    altering exact 3D analytical GT labels.

    Returns:
        Tuple ``(slab_u8, target_sheet_id, surface_zyx_256)``.

    Examples:
        >>> callable(extract_matched_unrolled_page)
        True
    """
    vol_f = ct_u8.astype(np.float64)
    nz, ny, nx = ct_u8.shape
    shifted = SheetSurfaceSet(
        vz_um=surfaces.vz_um - float(crop_offset_vox) * voxel_um,
        vy_um=surfaces.vy_um - float(crop_offset_vox) * voxel_um,
        vx_um=surfaces.vx_um - float(crop_offset_vox) * voxel_um,
        nz_dir=surfaces.nz_dir,
        ny_dir=surfaces.ny_dir,
        nx_dir=surfaces.nx_dir,
        u_um=surfaces.u_um,
        v_um=surfaces.v_um,
        ht_um=surfaces.ht_um,
        delam_um=surfaces.delam_um,
        alive=surfaces.alive,
        hinge=surfaces.hinge,
        rotation_3x3=surfaces.rotation_3x3,
        elev_deg=surfaces.elev_deg,
    )
    s_idx, pts, nrm = _select_best_interior_sheet(shifted, (nz, ny, nx), voxel_um, margin_vox=14.0)
    _, nv, nu = pts.shape
    valid = (
        (pts[0] >= 12.0)
        & (pts[0] <= float(nz - 12))
        & (pts[1] >= 12.0)
        & (pts[1] <= float(ny - 12))
        & (pts[2] >= 12.0)
        & (pts[2] <= float(nx - 12))
    )
    if np.any(valid):
        v_ids, u_ids = np.where(valid)
        vc = float(np.median(np.asarray(v_ids, dtype=np.float64)))
        uc = float(np.median(np.asarray(u_ids, dtype=np.float64)))
    else:
        vc, uc = 0.5 * float(nv - 1), 0.5 * float(nu - 1)

    uv_pitch = (
        float(rng.uniform(0.72, 0.80)) if uv_vox_per_px is None else float(uv_vox_per_px)
    )
    p_pad = 24
    pe_full = page_edge + 2 * p_pad
    coords2 = _build_rotated_uv_coords(pts, vc, uc, pe_full, uv_pitch, rng)
    surf_raw = np.stack(
        [map_coordinates_f64(pts[c], coords2, order=1, mode="nearest") for c in range(3)],
        axis=0,
    )
    surf_pad = _smooth_fracture_teleports(surf_raw)
    nrm_pad = np.stack(
        [
            gaussian_blur_f64(
                map_coordinates_f64(nrm[c], coords2, order=1, mode="nearest"), sigma=6.0
            )
            for c in range(3)
        ],
        axis=0,
    )
    surf_sm, n_unit = _resample_tifxyz_coarse_mesh(
        surf_pad, nrm_pad, p_pad, page_edge, tracking_drift_vox, slab_phase_range_vox, rng
    )

    d_offsets = np.arange(n_depth, dtype=np.float64) - 0.5 * float(n_depth - 1)
    slab_f = np.empty((n_depth, page_edge, page_edge), dtype=np.float64)
    for di in range(n_depth):
        q = surf_sm + float(d_offsets[di]) * n_unit
        slab_f[di] = map_coordinates_f64(vol_f, q, order=1, mode="nearest")
    slab_u8 = np.clip(np.rint(slab_f), 0.0, 255.0).astype(np.uint8)
    return slab_u8, s_idx + 1, surf_sm
