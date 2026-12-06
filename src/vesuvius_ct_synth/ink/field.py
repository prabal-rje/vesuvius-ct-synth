"""Unified parametric 3D ink evaluator, local/whole-scroll bridges, and 5-way twins.

Plugs cleanly BEFORE ``(R_s, n_s, W)`` into our ONE unified consolidated whole-scroll engine:
``I_s(x) = W([R_s(mu_papyrus + delta_mu_ink_phase, mu_mineral_pe + delta_mu_ink_pe)](x) + n_s(x))``
with modular read-only coupling!

Guarantees:
- Exact O(1)-per-voxel stateless evaluation (zero baked bitmaps, zero shared-RNG use).
- Exact ``T0 == T3`` bit-identity when ``recipe.amplitude == 0.0``.
- Exact ``0.000 um`` shift to underlying sheet midsurface ``n_um`` and ``focal_offset_gt_vox``.
- Continuous ``REALISTIC / NEAR / FAR / VERY_FAR`` sampler across all 9 ancient ink families.

File map:
- Core 3D evaluator: exact sub-voxel box-integrated ``eval_ink_at_uvn`` (4 layers + grit + ghost).
- Continuous recipe sampler: ``sample_ink_recipe`` across R/N/F/V tiers and historical zoo.
- Whole-scroll stratigraphy adapter: ``eval_ink_for_stratigraphy`` (read-only hook).
- Local dual-view twin renderer: ``render_inked_volume_and_twins`` (exact 5-way T0..T4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.acquisition import (
    AcquisitionParams,
    ReferenceNoiseBank,
    acquire_fast_ct,
    acquire_reference_ct,
)
from vesuvius_ct_synth.engine import (
    AcquisitionMode,
    ConsolidatedVolumeParams,
)
from vesuvius_ct_synth.geometry import (
    AnalyticalVoxelGeometry,
    SheetSurfaceSet,
    build_sheet_surfaces,
    rotate_mineral_grains,
    voxelize_surfaces_analytical,
)
from vesuvius_ct_synth.grains import (
    sample_mineral_grains,
    sample_sheet_bedded_mineral_cloud,
    thin_grain_params_above_radius,
    voxelize_mineral_grains_two_channel,
)
from vesuvius_ct_synth.ink.contaminants import eval_contaminants_at_uv
from vesuvius_ct_synth.ink.interactions import (
    eval_contact_ghost_thickness,
    eval_ink_column,
)
from vesuvius_ct_synth.ink.spec import (
    ContaminantSpec,
    InkDelta,
    InkFamily,
    InkRecipe,
    InkSubstanceSpec,
    InkTwinKind,
    InteractionSpec,
    PerturbationTier,
    SheetInkContext,
    StrokeLayoutSpec,
    StrokeScript,
)
from vesuvius_ct_synth.ink.strokes import StrokeEval, eval_strokes_at_uv
from vesuvius_ct_synth.ink.substances import substance_optical_coeffs
from vesuvius_ct_synth.material import (
    MaterialParams,
    PlyTexture3D,
    extract_matched_unrolled_page,
    synthesize_ply_texture_3d,
)
from vesuvius_ct_synth.nd_ops import gaussian_blur_f64, map_coordinates_f64
from vesuvius_ct_synth.scroll.stratigraphy import StratigraphyEval

# === Core 3D evaluator ===

_EPS: Final[float] = 1.0e-12
_HISTORICAL_FAMILIES: Final[tuple[InkFamily, ...]] = (
    InkFamily.PURE_CARBON,
    InkFamily.TRACE_METALLIC_CARBON,
    InkFamily.IRON_GALL,
    InkFamily.COPPER_VITRIOL,
    InkFamily.CINNABAR,
    InkFamily.RED_LEAD,
    InkFamily.OCHRE_CLAY,
    InkFamily.BONE_BLACK,
    InkFamily.WHITE_LEAD_GYPSUM,
)
_ALL_OOD_FAMILIES: Final[tuple[InkFamily, ...]] = (
    *_HISTORICAL_FAMILIES,
    InkFamily.NEGATIVE_ETCHED,
    InkFamily.PHASE_ONLY_NEUTRAL,
)


def _interval_box_occ(
    zeta: NDArray[np.float64],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    half_vox: float,
) -> NDArray[np.float64]:
    """Exact 1D sub-voxel partial-volume overlap of ``[zeta - h, zeta + h]`` with ``[lo, hi]``."""
    ov = np.maximum(0.0, np.minimum(zeta + half_vox, hi) - np.maximum(zeta - half_vox, lo))
    return ov / max(2.0 * half_vox, _EPS)


def _zero_ink_delta(shape: tuple[int, ...]) -> InkDelta:
    z = np.zeros(shape, dtype=np.float64)
    return InkDelta(
        delta_mu_phase=z,
        delta_mu_pe=z.copy(),
        stroke_coverage=z.copy(),
        deposited_mass_um=z.copy(),
        ghost_mass_um=z.copy(),
        relief_shift_um=z.copy(),
    )


_CHUNK_PTS: Final[int] = 262_144


def _slice_ctx_flat(ctx: SheetInkContext, idx: NDArray[np.intp]) -> SheetInkContext:
    """Extract a 1D flat ``SheetInkContext`` at ``idx`` for sparse, L3-cache-friendly eval."""
    return SheetInkContext(
        sheet_id=ctx.sheet_id.ravel()[idx],
        ply_half_thick_um=ctx.ply_half_thick_um.ravel()[idx],
        delam_gap_um=ctx.delam_gap_um.ravel()[idx],
        papyrus_solid_frac=ctx.papyrus_solid_frac.ravel()[idx],
        recto_surface_mu=ctx.recto_surface_mu.ravel()[idx],
        recto_local_mean_mu=ctx.recto_local_mean_mu.ravel()[idx],
        gap_above_um=ctx.gap_above_um.ravel()[idx],
        energy_kev=ctx.energy_kev,
        voxel_um=ctx.voxel_um,
        neighbor_sheet_id=(
            None if ctx.neighbor_sheet_id is None else ctx.neighbor_sheet_id.ravel()[idx]
        ),
        neighbor_u_um=None if ctx.neighbor_u_um is None else ctx.neighbor_u_um.ravel()[idx],
        neighbor_v_um=None if ctx.neighbor_v_um is None else ctx.neighbor_v_um.ravel()[idx],
        neighbor_n_um=None if ctx.neighbor_n_um is None else ctx.neighbor_n_um.ravel()[idx],
        neighbor_gap_um=(
            None if ctx.neighbor_gap_um is None else ctx.neighbor_gap_um.ravel()[idx]
        ),
    )


def _eval_recto_active(
    u_c: NDArray[np.float64],
    v_c: NDArray[np.float64],
    zeta_c: NDArray[np.float64],
    ctx_c: SheetInkContext,
    st: StrokeEval,
    ink_recipe: InkRecipe,
    opt_ph: float,
    opt_pe: float,
    alpha_ratio_light: float,
    alpha_ratio_dense: float,
    include_burial_crust: bool,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compute recto layer integrals on already-filtered active voxels."""
    half_v = 0.5 * ctx_c.voxel_um
    cf = eval_contaminants_at_uv(
        ink_recipe.seed,
        ink_recipe.contaminants,
        st,
        ctx_c.sheet_id,
        u_c,
        v_c,
        energy_kev=ctx_c.energy_kev,
        alpha_ratio_light=alpha_ratio_light,
        alpha_ratio_dense=alpha_ratio_dense,
        include_burial_crust=include_burial_crust,
    )
    col = eval_ink_column(ink_recipe, st, cf, ctx_c, u_c, v_c)

    film_ph = opt_ph + cf.dissolved_phase_add
    film_pe = opt_pe + cf.dissolved_pe_add
    zeros_c = np.zeros_like(zeta_c)

    # Layer 0: Recto cap film & lifted craquelure islands (exact sub-voxel box integral!)
    occ_cap = _interval_box_occ(zeta_c, col.cap_lo_um, col.cap_hi_um, half_v) * col.cap_survival
    d_ph = occ_cap * film_ph
    d_pe = occ_cap * film_pe

    # Layer 1: Pore infill & anisotropic Washburn capillary wicking (zeta in [-d_infill, 0])
    occ_inf = _interval_box_occ(zeta_c, -col.infill_depth_um, zeros_c, half_v)
    d_ph += occ_inf * col.infill_density * film_ph
    d_pe += occ_inf * col.infill_density * film_pe

    # Layer 2: Acidic fiber etching / substrate loss (zeta in [-d_etch, 0], negative phase!)
    occ_etch = _interval_box_occ(zeta_c, -col.etch_depth_um, zeros_c, half_v)
    d_ph -= occ_etch * col.etch_fraction * ctx_c.recto_surface_mu

    # Layer 3: Mass-conserving one-sided superficial relief dipole (0 net mass, 0.000 um GT)
    l_rel = np.minimum(
        ink_recipe.interactions.superficial_layer_um, 0.5 * ctx_c.ply_half_thick_um
    )
    eta = np.clip(col.relief_eta_um, -0.45 * l_rel, 0.45 * l_rel)
    pos_eta = np.maximum(eta, 0.0)
    neg_eta = np.maximum(-eta, 0.0)
    occ_sub = _interval_box_occ(zeta_c, -l_rel, zeros_c, half_v)
    occ_lip = _interval_box_occ(zeta_c, zeros_c, pos_eta, half_v)
    occ_dep = _interval_box_occ(zeta_c, -neg_eta, zeros_c, half_v)
    frac_pos = pos_eta / np.maximum(l_rel, 1.0)
    frac_neg = neg_eta / np.maximum(l_rel, 1.0)
    d_ph += ctx_c.recto_surface_mu * (
        (occ_lip - frac_pos * occ_sub) + (frac_neg * occ_sub - occ_dep)
    )

    # Discrete stroke-borne unground grit & optional exogenous burial crust
    occ_grit = _interval_box_occ(zeta_c, zeros_c, cf.grit_thick_um, half_v)
    d_ph += occ_grit * cf.grit_phase_mu
    d_pe += occ_grit * cf.grit_pe_mu
    if include_burial_crust:
        occ_bur = _interval_box_occ(zeta_c, zeros_c, cf.burial_thick_um, half_v)
        d_ph += occ_bur * cf.burial_phase_mu
        d_pe += occ_bur * cf.burial_pe_mu
    return d_ph, d_pe, col.surviving_mass_um, col.relief_eta_um


def _slice_stroke_eval(st: StrokeEval, idx: NDArray[np.intp]) -> StrokeEval:
    return StrokeEval(
        sdf_um=st.sdf_um[idx],
        coverage=st.coverage[idx],
        raw_load=st.raw_load[idx],
        arc_s=st.arc_s[idx],
        dip_progress=st.dip_progress[idx],
        tangent_u=st.tangent_u[idx],
        tangent_v=st.tangent_v[idx],
        lower_edge_xi=st.lower_edge_xi[idx],
        glyph_id=st.glyph_id[idx],
    )


def _eval_recto_chunk(
    u_c: NDArray[np.float64],
    v_c: NDArray[np.float64],
    zeta_c: NDArray[np.float64],
    ctx_c: SheetInkContext,
    ink_recipe: InkRecipe,
    opt_ph: float,
    opt_pe: float,
    alpha_ratio_light: float,
    alpha_ratio_dense: float,
    include_burial_crust: bool,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Evaluate all recto ink layers on one compact 1D chunk of near-recto voxels."""
    st = eval_strokes_at_uv(
        ink_recipe.seed,
        ink_recipe.layout,
        ctx_c.sheet_id,
        u_c,
        v_c,
        footprint_um=ctx_c.voxel_um,
    )
    if include_burial_crust or abs(ink_recipe.emboss_stress_um) > 0.0:
        d_ph, d_pe, mass, rel = _eval_recto_active(
            u_c, v_c, zeta_c, ctx_c, st, ink_recipe, opt_ph, opt_pe,
            alpha_ratio_light, alpha_ratio_dense, include_burial_crust,
        )
        return d_ph, d_pe, st.coverage, mass, rel

    wick_cut = 7.0 * max(ink_recipe.interactions.wick_length_u_um, 4.0)
    act = np.flatnonzero((st.coverage > 0.0) | (st.sdf_um <= wick_cut))
    d_ph = np.zeros_like(u_c)
    d_pe = np.zeros_like(u_c)
    mass = np.zeros_like(u_c)
    rel = np.zeros_like(u_c)
    if act.size > 0:
        ph_a, pe_a, ms_a, rl_a = _eval_recto_active(
            u_c[act], v_c[act], zeta_c[act], _slice_ctx_flat(ctx_c, act),
            _slice_stroke_eval(st, act), ink_recipe, opt_ph, opt_pe,
            alpha_ratio_light, alpha_ratio_dense, False,
        )
        d_ph[act] = ph_a
        d_pe[act] = pe_a
        mass[act] = ms_a
        rel[act] = rl_a
    return d_ph, d_pe, st.coverage, mass, rel


def eval_ink_at_uvn(
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    n_um: NDArray[np.float64],
    sheet_ctx: SheetInkContext,
    ink_recipe: InkRecipe,
    *,
    alpha_ratio_light: float = 1.03,
    alpha_ratio_dense: float = 0.0,
    include_burial_crust: bool = False,
) -> InkDelta:
    """Evaluate exact stateless 3D ancient ink increments ``(delta_mu_phase, delta_mu_pe)``.

    Uses exact 1D sub-voxel slab integration in the recto face coordinate
    ``zeta_um = -n_um - (ply_half_thick_um + 0.5 * delam_gap_um)`` (positive into the
    recto air gap, negative into the recto ply) and leaves underlying sheet midsurface
    ``n_um`` untouched (``0.000 um`` GT shift).

    When ``ink_recipe.amplitude == 0.0`` (T3 zero-amp sham), bypasses all material changes
    and returns exact zeros so ``T0 == T3`` bit-for-bit.

    Examples:
        >>> u = np.linspace(0.0, 200.0, 8)
        >>> v = np.full(8, 170.0)
        >>> n = np.full(8, -26.0)
        >>> ctx = SheetInkContext(
        ...     np.zeros(8, dtype=np.int64), np.full(8, 25.0), np.zeros(8),
        ...     np.full(8, 0.7), np.full(8, 0.9), np.full(8, 0.9), np.full(8, 40.0)
        ... )
        >>> sham = eval_ink_at_uvn(u, v, n, ctx, InkRecipe(seed=1, amplitude=0.0))
        >>> float(np.max(np.abs(sham.delta_mu_phase))) == 0.0
        True
    """
    shape = u_um.shape
    if ink_recipe.amplitude == 0.0:
        return _zero_ink_delta(shape)

    recto_face_n = -(sheet_ctx.ply_half_thick_um + 0.5 * sheet_ctx.delam_gap_um)
    zeta = recto_face_n - n_um
    half_v = 0.5 * sheet_ctx.voxel_um
    inter = ink_recipe.interactions
    zeta_neg = (
        max(inter.infill_depth_um, inter.acid_etch_depth_um, inter.superficial_layer_um)
        + half_v
        + 1.0
    )
    grit_hi = (
        2.6 * ink_recipe.contaminants.grit_max_radius_um
        if ink_recipe.contaminants.grit_density_per_mm2 > 0.0
        else 0.0
    )
    zeta_pos = (
        max(
            ink_recipe.substance.dry_film_thick_um * 3.5 + inter.blister_max_lift_um,
            grit_hi,
            24.0 if include_burial_crust else 0.0,
            0.5 * inter.superficial_layer_um + 1.5 * abs(ink_recipe.emboss_stress_um),
        )
        + half_v
        + 1.0
    )
    near_recto = (sheet_ctx.sheet_id >= 0) & (zeta >= -zeta_neg) & (zeta <= zeta_pos)

    n_tot = u_um.size
    d_ph_f = np.zeros(n_tot, dtype=np.float64)
    d_pe_f = np.zeros(n_tot, dtype=np.float64)
    cov_f = np.zeros(n_tot, dtype=np.float64)
    mass_f = np.zeros(n_tot, dtype=np.float64)
    ghost_f = np.zeros(n_tot, dtype=np.float64)
    relief_f = np.zeros(n_tot, dtype=np.float64)

    opt = substance_optical_coeffs(
        ink_recipe.substance,
        sheet_ctx.energy_kev,
        alpha_ratio_light=alpha_ratio_light,
        alpha_ratio_dense=alpha_ratio_dense,
    )

    idx_r = np.flatnonzero(near_recto)
    if idx_r.size > 0:
        u_flat = u_um.ravel()
        v_flat = v_um.ravel()
        z_flat = zeta.ravel()
        for start in range(0, idx_r.size, _CHUNK_PTS):
            c_idx = idx_r[start : start + _CHUNK_PTS]
            ph_c, pe_c, cv_c, ms_c, rl_c = _eval_recto_chunk(
                u_flat[c_idx],
                v_flat[c_idx],
                z_flat[c_idx],
                _slice_ctx_flat(sheet_ctx, c_idx),
                ink_recipe,
                opt.mu_phase_channel,
                opt.mu_pe_channel,
                alpha_ratio_light,
                alpha_ratio_dense,
                include_burial_crust,
            )
            d_ph_f[c_idx] = ph_c
            d_pe_f[c_idx] = pe_c
            cov_f[c_idx] = cv_c
            mass_f[c_idx] = ms_c
            relief_f[c_idx] = rl_c

    # Inter-wrap contact ghosting onto facing verso face (sparse!)
    if sheet_ctx.neighbor_sheet_id is not None and inter.ghost_transfer_fraction > 0.0:
        verso_face_n = sheet_ctx.ply_half_thick_um + 0.5 * sheet_ctx.delam_gap_um
        zeta_v = n_um - verso_face_n
        near_v = (
            (sheet_ctx.sheet_id >= 0)
            & (sheet_ctx.neighbor_sheet_id >= 0)
            & (np.abs(zeta_v) <= sheet_ctx.voxel_um * 2.5)
        )
        if sheet_ctx.neighbor_gap_um is not None:
            near_v = near_v & (sheet_ctx.neighbor_gap_um < inter.ghost_gap_thresh_um)
        idx_v = np.flatnonzero(near_v)
        if idx_v.size > 0:
            zv_s = zeta_v.ravel()[idx_v]
            gh_h = eval_contact_ghost_thickness(ink_recipe, _slice_ctx_flat(sheet_ctx, idx_v))
            occ_gh = _interval_box_occ(zv_s, np.zeros_like(zv_s), gh_h, half_v)
            d_ph_f[idx_v] += occ_gh * opt.mu_phase_channel
            d_pe_f[idx_v] += occ_gh * opt.mu_pe_channel
            ghost_f[idx_v] = gh_h

    amp = ink_recipe.amplitude
    return InkDelta(
        delta_mu_phase=(amp * d_ph_f).reshape(shape),
        delta_mu_pe=(amp * d_pe_f).reshape(shape),
        stroke_coverage=cov_f.reshape(shape),
        deposited_mass_um=(amp * mass_f).reshape(shape),
        ghost_mass_um=(amp * ghost_f).reshape(shape),
        relief_shift_um=(amp * relief_f).reshape(shape),
    )


# === Continuous recipe sampler ===


def _draw_tier_family(
    tier: PerturbationTier,
    rng: np.random.Generator,
    family_override: InkFamily | None,
) -> tuple[InkFamily, InkFamily | None, float]:
    if family_override is not None:
        return family_override, None, 0.0
    match tier:
        case PerturbationTier.REALISTIC:
            fam = (
                InkFamily.TRACE_METALLIC_CARBON
                if float(rng.random()) < 0.72
                else InkFamily.PURE_CARBON
            )
            return fam, None, 0.0
        case PerturbationTier.NEAR:
            fam = _HISTORICAL_FAMILIES[int(rng.integers(0, 4))]
            sec = _HISTORICAL_FAMILIES[int(rng.integers(0, len(_HISTORICAL_FAMILIES)))]
            return fam, sec, float(rng.uniform(0.0, 0.25))
        case PerturbationTier.FAR:
            fam = _HISTORICAL_FAMILIES[int(rng.integers(0, len(_HISTORICAL_FAMILIES)))]
            sec = _ALL_OOD_FAMILIES[int(rng.integers(0, len(_ALL_OOD_FAMILIES)))]
            return fam, sec, float(rng.uniform(0.10, 0.55))
        case PerturbationTier.VERY_FAR:
            fam = _ALL_OOD_FAMILIES[int(rng.integers(0, len(_ALL_OOD_FAMILIES)))]
            sec = _ALL_OOD_FAMILIES[int(rng.integers(0, len(_ALL_OOD_FAMILIES)))]
            return fam, sec, float(rng.uniform(0.0, 0.80))


def sample_ink_recipe(
    tier: PerturbationTier,
    rng: np.random.Generator,
    *,
    family: InkFamily | None = None,
    script: StrokeScript | None = None,
    seed: int | None = None,
) -> InkRecipe:
    """Draw one complete randomized ``InkRecipe`` calibrated to ``tier`` (R / N / F / V).

    Examples:
        >>> r = sample_ink_recipe(PerturbationTier.REALISTIC, np.random.default_rng(7))
        >>> r.substance.tier is PerturbationTier.REALISTIC and r.amplitude == 1.0
        True
    """
    ink_seed = int(rng.integers(1, 2**31 - 1)) if seed is None else int(seed)
    prim, sec, mix_w = _draw_tier_family(tier, rng, family)
    match tier:
        case PerturbationTier.REALISTIC:
            thick = float(rng.uniform(2.4, 4.8))
            pack = float(rng.uniform(0.48, 0.68))
            trace_m = float(10.0 ** rng.uniform(-3.2, -1.85))  # 0.06%..1.4%
            vess_m = 0.0 if float(rng.random()) < 0.25 else float(10.0 ** rng.uniform(-3.3, -2.0))
            grit_d = float(rng.uniform(40.0, 180.0))
            wick_l = float(rng.uniform(14.0, 42.0))
            etch = 0.0
            rel_um = float(rng.uniform(1.5, 3.2))
            scr = StrokeScript.GREEK_BOOKHAND if script is None else script
        case PerturbationTier.NEAR:
            thick = float(rng.uniform(1.5, 11.0))
            pack = float(rng.uniform(0.32, 0.78))
            trace_m = float(10.0 ** rng.uniform(-3.0, -1.3))
            vess_m = 0.0 if float(rng.random()) < 0.15 else float(10.0 ** rng.uniform(-3.0, -1.3))
            grit_d = float(rng.uniform(20.0, 320.0))
            wick_l = float(rng.uniform(8.0, 90.0))
            is_acid = prim in (InkFamily.IRON_GALL, InkFamily.COPPER_VITRIOL)
            etch = float(rng.uniform(0.05, 0.22) if is_acid else rng.uniform(0.0, 0.06))
            rel_um = float(rng.uniform(-1.5, 5.5))
            scr = (
                (StrokeScript.GREEK_BOOKHAND, StrokeScript.LATIN_CURSIVE)[int(rng.integers(0, 2))]
                if script is None
                else script
            )
        case PerturbationTier.FAR:
            thick = float(rng.uniform(0.8, 22.0))
            pack = float(rng.uniform(0.20, 0.90))
            trace_m = float(10.0 ** rng.uniform(-2.5, -0.8))
            vess_m = float(10.0 ** rng.uniform(-2.5, -0.82))  # up to 15%
            grit_d = float(rng.uniform(0.0, 550.0))
            wick_l = float(rng.uniform(5.0, 220.0))
            etch = float(rng.uniform(0.0, 0.45))
            rel_um = float(rng.uniform(-4.5, 9.5))
            scr = (
                tuple(StrokeScript)[int(rng.integers(0, len(StrokeScript)))]
                if script is None
                else script
            )
        case PerturbationTier.VERY_FAR:
            thick = float(rng.uniform(0.4, 36.0))
            pack = float(rng.uniform(0.12, 0.98))
            trace_m = float(10.0 ** rng.uniform(-2.0, -0.4))
            vess_m = float(rng.uniform(0.0, 0.30))
            grit_d = float(rng.uniform(0.0, 800.0))
            wick_l = float(rng.uniform(0.0, 380.0))
            etch = float(rng.uniform(0.0, 0.80))
            rel_um = float(rng.uniform(-10.0, 14.0))
            scr = (
                tuple(StrokeScript)[int(rng.integers(0, len(StrokeScript)))]
                if script is None
                else script
            )

    sub = InkSubstanceSpec(
        family=prim,
        tier=tier,
        secondary_family=sec,
        secondary_mix_weight=mix_w,
        trace_metal_total_frac=trace_m,
        film_packing_q=pack,
        dry_film_thick_um=thick,
    )
    cont = ContaminantSpec(
        vessel_metal_frac=vess_m,
        grit_density_per_mm2=grit_d,
        coffee_ring_strength=float(rng.uniform(0.10, 0.55)),
        coffee_ring_width_um=float(rng.uniform(38.0, 82.0)),
        bubble_pit_density_per_mm2=float(rng.uniform(10.0, 90.0)),
    )
    inter = InteractionSpec(
        trough_pooling_gain=float(rng.uniform(0.50, 1.25)),
        infill_fraction=float(rng.uniform(0.20, 0.35)),
        infill_depth_um=float(rng.uniform(4.0, 9.0)),
        wick_length_u_um=wick_l,
        crackle_fine_cell_um=float(rng.uniform(26.0, 38.0)),
        crackle_coarse_cell_um=float(rng.uniform(54.0, 80.0)),
        crackle_fissure_half_um=float(rng.uniform(5.2, 8.0)),
        crackle_depth_strength=float(rng.uniform(0.84, 0.96)),
        flake_base_survival=float(rng.uniform(0.62, 0.92)),
        superficial_relief_um=rel_um,
        acid_etch_fraction=etch,
        ghost_transfer_fraction=float(rng.uniform(0.0, 0.14)),
    )
    lp = float(rng.uniform(3100.0, 4100.0))
    ca = float(rng.uniform(2100.0, 2800.0))
    gh = min(ca * float(rng.uniform(0.95, 1.15)), 0.78 * lp)
    nw = float(rng.uniform(480.0, 720.0))
    lay = StrokeLayoutSpec(
        script=scr,
        line_pitch_um=lp,
        char_advance_um=ca,
        glyph_height_um=gh,
        nib_width_um=nw,
        nib_thickness_um=nw * float(rng.uniform(0.50, 0.68)),
        nib_angle_rad=float(rng.uniform(0.35, 0.85)),
        baseline_wobble_um=float(rng.uniform(80.0, 150.0)),
        dip_decay_length_um=float(rng.uniform(20000.0, 34000.0)),
    )
    return InkRecipe(
        seed=ink_seed, substance=sub, contaminants=cont, interactions=inter, layout=lay
    )


# === Whole-scroll stratigraphy adapter ===


_DEFAULT_MATERIAL_MU_BAR: Final[float] = 0.85


def eval_ink_for_stratigraphy(
    strat: StratigraphyEval,
    ink_recipe: InkRecipe,
    *,
    energy_kev: float = 113.0,
    voxel_um: float = 9.362,
    recto_surface_mu: NDArray[np.float64] | None = None,
    recto_local_mean_mu: NDArray[np.float64] | None = None,
    material_mu_bar: float = _DEFAULT_MATERIAL_MU_BAR,
) -> InkDelta:
    """Evaluate parametric 3D ink directly on Lane W's ``StratigraphyEval`` arrays (read-only).

    Uses ``source_wrap_id`` for detached fragments (where ``wrap_id == -1`` yet
    ``source_wrap_id >= 0``) and a deterministic material-local baseline ``material_mu_bar``
    (never a batch mean) so cross-scale parent/child integration stays strictly batch-invariant.

    Examples:
        >>> callable(eval_ink_for_stratigraphy)
        True
    """
    surf_mu = strat.mu_ply if recto_surface_mu is None else recto_surface_mu
    mean_mu = (
        np.full_like(surf_mu, float(material_mu_bar))
        if recto_local_mean_mu is None
        else recto_local_mean_mu
    )
    solid_frac = np.clip(surf_mu / 1.15, 0.0, 1.0)
    sheet_id = strat.source_wrap_id.astype(np.int64)
    ctx = SheetInkContext(
        sheet_id=sheet_id,
        ply_half_thick_um=strat.t_ply_um,
        delam_gap_um=strat.w_delam_um,
        papyrus_solid_frac=solid_frac,
        recto_surface_mu=surf_mu,
        recto_local_mean_mu=mean_mu,
        gap_above_um=strat.w_air_lo_um,
        energy_kev=energy_kev,
        voxel_um=voxel_um,
    )
    return eval_ink_at_uvn(strat.u_um, strat.v_um, strat.n_um, ctx, ink_recipe)


# === Local dual-view twin renderer ===


@dataclass(frozen=True, slots=True)
class InkTwinVolume:
    """One twin rendered from shared geometry, papyrus, minerals, and scanner noise."""

    twin_kind: InkTwinKind
    recipe: InkRecipe | None
    ct_interior_u8: NDArray[np.uint8]
    ct_interior_f64: NDArray[np.float64]
    unrolled_slab_u8: NDArray[np.uint8] | None
    # Exact analytical GT labels (guaranteed bit-identical across T0..T3!)
    wrap_id: NDArray[np.int32]
    ply: NDArray[np.int8]
    sdf_vox: NDArray[np.float64]
    normal_zyx: NDArray[np.float64]
    # Exact ink GT masks mapped onto the unrolled page (H, W) when extracted
    unrolled_written_cov: NDArray[np.float64] | None
    unrolled_surviving_mass_um: NDArray[np.float64] | None
    unrolled_ghost_mass_um: NDArray[np.float64] | None
    target_sheet_id: int


def _sample_ply_recto_context(
    sheet_id: NDArray[np.int16],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    ply_bank: tuple[PlyTexture3D, ...],
    sheet_offsets_ab: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample exact local recto-surface attenuation and ~60 um mean from Lane L's ply bank."""
    surf_mu = np.full(u_um.shape, 0.85, dtype=np.float64)
    mean_mu = np.full(u_um.shape, 0.85, dtype=np.float64)
    active = sheet_id >= 0
    if not bool(np.any(active)):
        return surf_mu, mean_mu

    # Pre-smooth top 2 recto slices of each ply tile (~60 um Gaussian = 12 texels at 5 um pitch)
    n_bank = len(ply_bank)
    top_2d = tuple(0.5 * (t.tex_abn[:, :, -1] + t.tex_abn[:, :, -2]) for t in ply_bank)
    sm_2d = tuple(gaussian_blur_f64(m, sigma=6.0) for m in top_2d)

    idx = np.where(active)
    sid = sheet_id[idx].astype(np.int64)
    u_a = u_um[idx]
    v_a = v_um[idx]
    s_vals = np.empty(sid.size, dtype=np.float64)
    m_vals = np.empty(sid.size, dtype=np.float64)
    for bi in range(n_bank):
        mb = (sid % n_bank) == bi
        if not bool(np.any(mb)):
            continue
        tex = ply_bank[bi]
        sb = sid[mb]
        na, nb = top_2d[bi].shape
        ia = np.mod(u_a[mb] + sheet_offsets_ab[sb, 0], tex.la_um) / tex.la_um * float(na)
        ib = np.mod(v_a[mb] + sheet_offsets_ab[sb, 1], tex.lb_um) / tex.lb_um * float(nb)
        coords = np.stack((ia, ib), axis=0)
        s_vals[mb] = map_coordinates_f64(top_2d[bi], coords, order=1, mode="wrap")
        m_vals[mb] = map_coordinates_f64(sm_2d[bi], coords, order=1, mode="wrap")
    surf_mu[idx] = s_vals
    mean_mu[idx] = m_vals
    return surf_mu, mean_mu


def _materialize_lane_l_with_ply(
    geom: AnalyticalVoxelGeometry,
    params: MaterialParams,
    rng: np.random.Generator,
    n_ply_variants: int = 3,
) -> tuple[NDArray[np.float64], tuple[PlyTexture3D, ...], NDArray[np.float64]]:
    """Run Lane L's exact Step 5 materializer while returning ``(ply_bank, sheet_offsets)``."""
    ply_bank = tuple(synthesize_ply_texture_3d(params, rng) for _ in range(n_ply_variants))
    n_s = int(geom.surfaces.vz_um.shape[0])
    sheet_offsets = rng.uniform(0.0, 1200.0, size=(n_s, 2)).astype(np.float64)

    def _eval_slot(
        sid: NDArray[np.int16],
        n_u: NDArray[np.float64],
        u_u: NDArray[np.float64],
        v_u: NDArray[np.float64],
        ht_u: NDArray[np.float64],
        dl_u: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        out = np.zeros(n_u.shape, dtype=np.float64)
        eff_ht = ht_u + 0.5 * dl_u
        abs_n = np.abs(n_u)
        env = np.clip(0.5 + (eff_ht - abs_n) / geom.voxel_um, 0.0, 1.0)
        has_dl = dl_u > 1.0
        if bool(np.any(has_dl)):
            dl_env = np.clip(0.5 + (abs_n - 0.5 * dl_u) / geom.voxel_um, 0.0, 1.0)
            env = np.where(has_dl, env * dl_env, env)
        act = (sid >= 0) & (env > 1e-4)
        if not bool(np.any(act)):
            return out
        idx = np.where(act)
        s_a = sid[idx].astype(np.int64)
        n_a = n_u[idx]
        u_a = u_u[idx]
        v_a = v_u[idx]
        ht_a = np.maximum(ht_u[idx], 8.0)
        dl_a = dl_u[idx]
        is_v = n_a >= 0.0
        n_loc = np.where(dl_a > 1.0, np.maximum(np.abs(n_a) - 0.5 * dl_a, 0.0), np.abs(n_a))
        n_frac = np.clip(n_loc / ht_a, 0.0, 1.0)
        vals = np.empty(s_a.size, dtype=np.float64)
        for bi in range(len(ply_bank)):
            mb = (s_a % len(ply_bank)) == bi
            if not bool(np.any(mb)):
                continue
            tex = ply_bank[bi]
            sb = s_a[mb]
            a_c = np.where(is_v[mb], v_a[mb], u_a[mb]) + sheet_offsets[sb, 0]
            b_c = np.where(is_v[mb], u_a[mb], v_a[mb]) + sheet_offsets[sb, 1]
            na, nb, nn = tex.tex_abn.shape
            ia = np.mod(a_c, tex.la_um) / tex.la_um * float(na)
            ib = np.mod(b_c, tex.lb_um) / tex.lb_um * float(nb)
            in_d = n_frac[mb] * float(nn - 1)
            vals[mb] = map_coordinates_f64(
                tex.tex_abn, np.stack((ia, ib, in_d), axis=0), order=1, mode="wrap"
            )
        out[idx] = vals * env[idx]
        return out

    mu1 = _eval_slot(
        geom.s1_id, geom.s1_n_um, geom.s1_u_um, geom.s1_v_um, geom.s1_ht_um, geom.s1_delam_um
    )
    mu2 = _eval_slot(
        geom.s2_id, geom.s2_n_um, geom.s2_u_um, geom.s2_v_um, geom.s2_ht_um, geom.s2_delam_um
    )
    return np.minimum(mu1 + mu2, 1.22), ply_bank, sheet_offsets


def _eval_lane_l_ink_slots(
    bundle: _BlankSceneBundle,
    recipe: InkRecipe,
    acq: AcquisitionParams,
    energy_kev: float,
) -> InkDelta:
    """Evaluate ``eval_ink_at_uvn`` across both Lane L sheet slots ``s1`` and ``s2``."""
    geom = bundle.geom
    if recipe.amplitude == 0.0:
        return _zero_ink_delta(bundle.mu_light.shape)
    solid_f = np.clip(bundle.mu_light / 1.15, 0.0, 1.0)
    has_s2 = geom.s2_id >= 0
    gap_est = np.where(
        has_s2,
        np.maximum(
            np.abs(geom.s1_n_um) + np.abs(geom.s2_n_um) - geom.s1_ht_um - geom.s2_ht_um,
            2.0,
        ),
        60.0,
    )
    ctx1 = SheetInkContext(
        sheet_id=geom.s1_id.astype(np.int64),
        ply_half_thick_um=geom.s1_ht_um,
        delam_gap_um=geom.s1_delam_um,
        papyrus_solid_frac=solid_f,
        recto_surface_mu=bundle.s1_surf,
        recto_local_mean_mu=bundle.s1_mean,
        gap_above_um=gap_est,
        energy_kev=energy_kev,
        voxel_um=acq.voxel_um,
        neighbor_sheet_id=geom.s2_id.astype(np.int64),
        neighbor_u_um=geom.s2_u_um,
        neighbor_v_um=geom.s2_v_um,
        neighbor_n_um=geom.s2_n_um,
        neighbor_gap_um=gap_est,
    )
    d1 = eval_ink_at_uvn(
        geom.s1_u_um,
        geom.s1_v_um,
        geom.s1_n_um,
        ctx1,
        recipe,
        alpha_ratio_light=acq.alpha_ratio_light,
        alpha_ratio_dense=acq.alpha_ratio_dense,
    )
    if not bool(np.any(has_s2)):
        return d1
    ctx2 = SheetInkContext(
        sheet_id=geom.s2_id.astype(np.int64),
        ply_half_thick_um=geom.s2_ht_um,
        delam_gap_um=geom.s2_delam_um,
        papyrus_solid_frac=solid_f,
        recto_surface_mu=bundle.s2_surf,
        recto_local_mean_mu=bundle.s2_mean,
        gap_above_um=gap_est,
        energy_kev=energy_kev,
        voxel_um=acq.voxel_um,
    )
    d2 = eval_ink_at_uvn(
        geom.s2_u_um,
        geom.s2_v_um,
        geom.s2_n_um,
        ctx2,
        recipe,
        alpha_ratio_light=acq.alpha_ratio_light,
        alpha_ratio_dense=acq.alpha_ratio_dense,
    )
    return InkDelta(
        delta_mu_phase=d1.delta_mu_phase + d2.delta_mu_phase,
        delta_mu_pe=d1.delta_mu_pe + d2.delta_mu_pe,
        stroke_coverage=np.maximum(d1.stroke_coverage, d2.stroke_coverage),
        deposited_mass_um=d1.deposited_mass_um + d2.deposited_mass_um,
        ghost_mass_um=d1.ghost_mass_um + d2.ghost_mass_um,
        relief_shift_um=d1.relief_shift_um + d2.relief_shift_um,
    )


def _extract_unrolled_ink_gt(
    vol_cov: NDArray[np.float64],
    vol_mass: NDArray[np.float64],
    vol_ghost: NDArray[np.float64],
    surf_sm: NDArray[np.float64],
    surfaces: SheetSurfaceSet,
    target_sheet_id: int,
    voxel_um: float,
    crop_margin: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Project 3D voxel ink labels cleanly onto the unrolled page's recto surface."""
    # Sample along recto side (-4..+1 vox along sheet normal) and take max coverage / mass
    s_idx = target_sheet_id - 1
    n_med = np.array(
        [
            float(np.median(surfaces.nz_dir[s_idx])),
            float(np.median(surfaces.ny_dir[s_idx])),
            float(np.median(surfaces.nx_dir[s_idx])),
        ],
        dtype=np.float64,
    )
    n_med /= max(float(np.linalg.norm(n_med)), _EPS)
    h, w = int(surf_sm.shape[1]), int(surf_sm.shape[2])
    cov_2d = np.zeros((h, w), dtype=np.float64)
    mass_2d = np.zeros((h, w), dtype=np.float64)
    gh_2d = np.zeros((h, w), dtype=np.float64)
    for off_vox in (-3.5, -2.5, -1.5, 0.0, 1.5, 2.5, 3.5):
        q = surf_sm + off_vox * n_med[:, None, None]
        cov_2d = np.maximum(cov_2d, map_coordinates_f64(vol_cov, q, order=1, mode="nearest"))
        mass_2d = np.maximum(mass_2d, map_coordinates_f64(vol_mass, q, order=1, mode="nearest"))
        gh_2d = np.maximum(gh_2d, map_coordinates_f64(vol_ghost, q, order=1, mode="nearest"))
    _ = (voxel_um, crop_margin)
    return cov_2d, mass_2d, gh_2d


def _acquire_one(
    mu_ph: NDArray[np.float64],
    mu_pe: NDArray[np.float64],
    acq: AcquisitionParams,
    mode: AcquisitionMode,
    noise_banks: tuple[ReferenceNoiseBank, ReferenceNoiseBank] | None,
    acq_seed: int,
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Run exact Reference or Fast CT acquisition with identical per-twin RNG seed."""
    rng_a = np.random.default_rng(acq_seed)
    match mode:
        case AcquisitionMode.REFERENCE:
            return acquire_reference_ct(mu_ph, acq, rng_a, mu_dense=mu_pe)
        case AcquisitionMode.FAST:
            assert noise_banks is not None, "Fast mode requires noise_banks"
            return acquire_fast_ct(
                mu_ph, acq, noise_banks[0], noise_banks[1], rng_a, mu_dense=mu_pe
            )


@dataclass(frozen=True, slots=True)
class _BlankSceneBundle:
    """Shared blank geometry, ply bank, mineral channels, and frozen twin seeds."""

    surfaces: SheetSurfaceSet
    geom: AnalyticalVoxelGeometry
    mu_light: NDArray[np.float64]
    s1_surf: NDArray[np.float64]
    s1_mean: NDArray[np.float64]
    s2_surf: NDArray[np.float64]
    s2_mean: NDArray[np.float64]
    base_phase: NDArray[np.float64]
    mu_g_pe: NDArray[np.float64]
    acq_seed: int
    unr_seed: int
    wrap_int: NDArray[np.int32]
    ply_int: NDArray[np.int8]
    sdf_int: NDArray[np.float64]
    nrm_int: NDArray[np.float64]


def _build_shared_blank_scene(
    params: ConsolidatedVolumeParams,
    base_seed: int,
    interior_edge: int,
    crop_margin: int,
    fixed_elev_deg: float | None,
) -> _BlankSceneBundle:
    """Execute Lane L Steps 1-6 once so every twin shares exact geometry, fibers, & minerals."""
    rng = np.random.default_rng(base_seed)
    padded = interior_edge + 2 * crop_margin
    voxel_um = params.acquisition.voxel_um
    domain_um = float(padded) * voxel_um

    span_loc = domain_um * 1.45
    r_xpbd_cut = 14.0
    v_xpbd_cut = (4.0 / 3.0) * math.pi * (r_xpbd_cut**3)
    xpbd_params = thin_grain_params_above_radius(params.grains, min_radius_um=r_xpbd_cut)
    xpbd_grit = sample_mineral_grains(
        (span_loc, span_loc, span_loc),
        xpbd_params,
        rng,
        default_sheet_normal_zyx=np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    surfaces = build_sheet_surfaces(
        params.geometry, padded, voxel_um, xpbd_grit, rng, fixed_elev_deg=fixed_elev_deg
    )
    geom = voxelize_surfaces_analytical(surfaces, (padded, padded, padded), voxel_um)
    mu_light, ply_bank, sheet_offsets = _materialize_lane_l_with_ply(geom, params.material, rng)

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
    c_loc, c_w = 0.5 * span_loc, 0.5 * domain_um
    rot_xpbd_all = rotate_mineral_grains(
        xpbd_grit, surfaces.rotation_3x3, (c_loc, c_loc, c_loc), (c_w, c_w, c_w)
    )
    id_off = len(bedded_cloud.resolved)
    rot_xpbd = tuple(
        replace(g, grain_id=id_off + g.grain_id)
        for g in rot_xpbd_all
        if all(-g.bound_radius_um <= c <= domain_um + g.bound_radius_um for c in g.center_zyx_um)
    )
    mu_g_phase, mu_g_pe, _ = voxelize_mineral_grains_two_channel(
        bedded_cloud,
        (padded, padded, padded),
        voxel_um,
        return_id_mask=True,
        extra_resolved=rot_xpbd,
    )
    s1_surf, s1_mean = _sample_ply_recto_context(
        geom.s1_id, geom.s1_u_um, geom.s1_v_um, ply_bank, sheet_offsets
    )
    s2_surf, s2_mean = _sample_ply_recto_context(
        geom.s2_id, geom.s2_u_um, geom.s2_v_um, ply_bank, sheet_offsets
    )
    sl = slice(crop_margin, crop_margin + interior_edge)
    return _BlankSceneBundle(
        surfaces=surfaces,
        geom=geom,
        mu_light=mu_light,
        s1_surf=s1_surf,
        s1_mean=s1_mean,
        s2_surf=s2_surf,
        s2_mean=s2_mean,
        base_phase=mu_light + mu_g_phase,
        mu_g_pe=mu_g_pe,
        acq_seed=int(rng.integers(1, 2**31 - 1)),
        unr_seed=int(rng.integers(1, 2**31 - 1)),
        wrap_int=np.ascontiguousarray(geom.wrap_id[sl, sl, sl], dtype=np.int32),
        ply_int=np.ascontiguousarray(geom.ply[sl, sl, sl], dtype=np.int8),
        sdf_int=np.ascontiguousarray(geom.sdf_vox[sl, sl, sl], dtype=np.float64),
        nrm_int=np.ascontiguousarray(geom.normal_zyx[:, sl, sl, sl], dtype=np.float64),
    )


def _acquire_twin_recipe(
    bundle: _BlankSceneBundle,
    params: ConsolidatedVolumeParams,
    recipe: InkRecipe | None,
    mode: AcquisitionMode,
    noise_banks: tuple[ReferenceNoiseBank, ReferenceNoiseBank] | None,
) -> tuple[NDArray[np.uint8], NDArray[np.float64], InkDelta]:
    """Evaluate one ink recipe (or None for T0) and run acquisition with frozen ``acq_seed``."""
    if recipe is None:
        delta = _zero_ink_delta(bundle.base_phase.shape)
        ct_u8, ct_f64 = _acquire_one(
            bundle.base_phase,
            bundle.mu_g_pe,
            params.acquisition,
            mode,
            noise_banks,
            bundle.acq_seed,
        )
        return ct_u8, ct_f64, delta
    delta = _eval_lane_l_ink_slots(bundle, recipe, params.acquisition, params.grains.energy_kev)
    ct_u8, ct_f64 = _acquire_one(
        bundle.base_phase + delta.delta_mu_phase,
        bundle.mu_g_pe + delta.delta_mu_pe,
        params.acquisition,
        mode,
        noise_banks,
        bundle.acq_seed,
    )
    return ct_u8, ct_f64, delta


def _unroll_twin_slab(
    kind: InkTwinKind,
    ct_int_u8: NDArray[np.uint8],
    delta: InkDelta,
    bundle: _BlankSceneBundle,
    voxel_um: float,
    interior_edge: int,
    crop_margin: int,
) -> tuple[
    NDArray[np.uint8],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    int,
]:
    """Extract matched ``16 x pe x pe`` unrolled slab in canonical recto-outward depth order.

    Matches real ``paranke_full_v2`` & ``ink_9um`` convention: ``d_sheet ~ 6`` and recto
    ink-bearing face at ``d ~ 8..9`` (increasing ``d`` marches outward from recto into air),
    using Lane L's single-pass ``extract_matched_unrolled_page`` (zero double-resampling).
    For ``T4_OFF_SHEET_DEPTH``, shifts ``6.0`` vox outward toward the recto air gap.
    """
    pe = 256 if interior_edge >= 224 else interior_edge
    # Base -1.5 vox shift along recto outward (-n_dir) places sheet near d ~ 6.0, recto at d ~ 8..9
    shift_vox = -1.5 if kind is not InkTwinKind.T4_OFF_SHEET_DEPTH else -7.5
    surf_use = replace(
        bundle.surfaces,
        vz_um=bundle.surfaces.vz_um + shift_vox * voxel_um * bundle.surfaces.nz_dir,
        vy_um=bundle.surfaces.vy_um + shift_vox * voxel_um * bundle.surfaces.ny_dir,
        vx_um=bundle.surfaces.vx_um + shift_vox * voxel_um * bundle.surfaces.nx_dir,
    )
    unr_raw, tgt_s, surf_sm = extract_matched_unrolled_page(
        ct_int_u8,
        surf_use,
        voxel_um,
        crop_margin,
        np.random.default_rng(bundle.unr_seed),
        page_edge=pe,
        n_depth=16,
        tracking_drift_vox=3.2,
        slab_phase_range_vox=1.8,
    )
    s_idx = tgt_s - 1
    n_med = np.array(
        [
            float(np.median(bundle.surfaces.nz_dir[s_idx])),
            float(np.median(bundle.surfaces.ny_dir[s_idx])),
            float(np.median(bundle.surfaces.nx_dir[s_idx])),
        ],
        dtype=np.float64,
    )
    n_med /= max(float(np.linalg.norm(n_med)), _EPS)
    # Flip depth axis so increasing d marches from verso (n>0) -> sheet (d~6) -> recto cap (d~9)
    unr_slab = np.ascontiguousarray(unr_raw[::-1], dtype=np.uint8)
    sl = slice(crop_margin, crop_margin + interior_edge)
    # Mask ink labels strictly to target_sheet_id so adjacent wraps never leak into 2D GT mask!
    tgt_mask = (bundle.geom.s1_id[sl, sl, sl] == s_idx).astype(np.float64)
    # For T4 (+6 vox off-sheet), sample ink GT back on the original T1 sheet position!
    surf_gt = (
        surf_sm + 6.0 * n_med[:, None, None]
        if kind is InkTwinKind.T4_OFF_SHEET_DEPTH
        else surf_sm
    )
    cov_2d, mass_2d, gh_2d = _extract_unrolled_ink_gt(
        np.ascontiguousarray(delta.stroke_coverage[sl, sl, sl] * tgt_mask, dtype=np.float64),
        np.ascontiguousarray(delta.deposited_mass_um[sl, sl, sl] * tgt_mask, dtype=np.float64),
        np.ascontiguousarray(delta.ghost_mass_um[sl, sl, sl] * tgt_mask, dtype=np.float64),
        surf_gt,
        bundle.surfaces,
        tgt_s,
        voxel_um,
        crop_margin,
    )
    return unr_slab, cov_2d, mass_2d, gh_2d, tgt_s


def _recipe_for_twin(
    kind: InkTwinKind,
    t1_recipe: InkRecipe,
    t2_recipe: InkRecipe | None,
) -> InkRecipe | None:
    match kind:
        case InkTwinKind.T0_BLANK:
            return None
        case InkTwinKind.T3_ZERO_AMP_SHAM:
            return replace(t1_recipe, amplitude=0.0)
        case InkTwinKind.T1_REALISTIC_CARBON | InkTwinKind.T4_OFF_SHEET_DEPTH:
            return t1_recipe
        case InkTwinKind.T2_EXOTIC_PERTURBED:
            assert t2_recipe is not None, "T2_EXOTIC_PERTURBED requires t2_recipe"
            return t2_recipe


def render_inked_volume_and_twins(
    params: ConsolidatedVolumeParams,
    base_seed: int,
    *,
    t1_recipe: InkRecipe,
    t2_recipe: InkRecipe | None = None,
    interior_edge: int = 128,
    crop_margin: int = 16,
    mode: AcquisitionMode = AcquisitionMode.FAST,
    noise_banks: tuple[ReferenceNoiseBank, ReferenceNoiseBank] | None = None,
    extract_unrolled: bool = True,
    fixed_elev_deg: float | None = None,
    twins: tuple[InkTwinKind, ...] = (
        InkTwinKind.T0_BLANK,
        InkTwinKind.T1_REALISTIC_CARBON,
        InkTwinKind.T3_ZERO_AMP_SHAM,
        InkTwinKind.T4_OFF_SHEET_DEPTH,
    ),
) -> dict[InkTwinKind, InkTwinVolume]:
    """Render exact common-random-number 5-way twins (T0..T4) on one shared 3D blank scene.

    Guarantees bit-identical ``T0 == T3`` and exact ``0.000 um`` GT invariance across all twins.

    Examples:
        >>> callable(render_inked_volume_and_twins)
        True
    """
    bundle = _build_shared_blank_scene(
        params, base_seed, interior_edge, crop_margin, fixed_elev_deg
    )
    sl = slice(crop_margin, crop_margin + interior_edge)
    out: dict[InkTwinKind, InkTwinVolume] = {}
    t1_cache: tuple[NDArray[np.uint8], NDArray[np.float64], InkDelta] | None = None

    for kind in twins:
        rec_used = _recipe_for_twin(kind, t1_recipe, t2_recipe)
        if kind is InkTwinKind.T4_OFF_SHEET_DEPTH and t1_cache is not None:
            ct_u8, ct_f64, delta = t1_cache
        else:
            ct_u8, ct_f64, delta = _acquire_twin_recipe(
                bundle, params, rec_used, mode, noise_banks
            )
            if kind in (InkTwinKind.T1_REALISTIC_CARBON, InkTwinKind.T4_OFF_SHEET_DEPTH):
                t1_cache = (ct_u8, ct_f64, delta)

        ct_int_u8 = np.ascontiguousarray(ct_u8[sl, sl, sl], dtype=np.uint8)
        ct_int_f64 = np.ascontiguousarray(ct_f64[sl, sl, sl], dtype=np.float64)
        unr_slab: NDArray[np.uint8] | None = None
        unr_cov: NDArray[np.float64] | None = None
        unr_mass: NDArray[np.float64] | None = None
        unr_gh: NDArray[np.float64] | None = None
        tgt_s = 1
        if extract_unrolled and interior_edge >= 128:
            unr_slab, unr_cov, unr_mass, unr_gh, tgt_s = _unroll_twin_slab(
                kind,
                ct_int_u8,
                delta,
                bundle,
                params.acquisition.voxel_um,
                interior_edge,
                crop_margin,
            )
        out[kind] = InkTwinVolume(
            twin_kind=kind,
            recipe=rec_used,
            ct_interior_u8=ct_int_u8,
            ct_interior_f64=ct_int_f64,
            unrolled_slab_u8=unr_slab,
            wrap_id=bundle.wrap_int,
            ply=bundle.ply_int,
            sdf_vox=bundle.sdf_int,
            normal_zyx=bundle.nrm_int,
            unrolled_written_cov=unr_cov,
            unrolled_surviving_mass_um=unr_mass,
            unrolled_ghost_mass_um=unr_gh,
            target_sheet_id=tgt_s,
        )
    return out
