"""Physical papyrus-ink interaction & micro-morphology evaluator (troughs, wicking, crackle).

Implements the 3-model consensus papyrus-ink micro-physics strictly in physical micrometres
using SplitMix64 counter hashing (O(1) per voxel, zero RNG consumption):
- Trough-coupled deposition & pore infill reading the actual simulated papyrus relief.
- Anisotropic Washburn capillary wicking along horizontal recto vascular tubes (u axis).
- Hierarchical T-junction rectangular craquelure (Bohn, Pauchard & Couder 2005) triggered
  above critical film thickness, with island-level crest-preferential flaking and blisters.
- One-sided mass-conserving superficial relief displacement (0.000 um sheet GT shift).
- Acidic iron-gall / vitriol fiber etching beneath metallic caps.
- Mass-conserving inter-wrap contact ghosting onto tightly pressed facing verso wraps.

File map:
- Types & constants: InkLayerColumn frozen record and physical bounds.
- Trough pooling & Washburn wicking: fiber-coupled mass partitioning and directional skirt.
- Hierarchical T-junction craquelure: domain-warped recursive splits, curl, blisters, flaking.
- Column assembly & contact ghosting: unified 4-layer physical column and verso transfer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.ink.contaminants import ContaminantField
from vesuvius_ct_synth.ink.spec import (
    InkFamily,
    InkFieldChannel,
    InkRecipe,
    InteractionSpec,
    SheetInkContext,
    ink_normal_f64,
    ink_uniform_f64,
    smooth_ink_sheet_field_f64,
)
from vesuvius_ct_synth.ink.strokes import StrokeEval, eval_strokes_at_uv

# === Types & constants ===

_EPS: Final[float] = 1.0e-12
_CRACK_LEVELS: Final[int] = 5
_CRACK_BASE_CELL_UM: Final[float] = 140.0
_CRACK_CRIT_THICK_UM: Final[float] = 1.6


@dataclass(frozen=True, slots=True)
class InkLayerColumn:
    """Physical 4-layer column thicknesses and modulations in recto face coord ``zeta``."""

    cap_lo_um: NDArray[np.float64]  # bottom of cap / lifted island (>= 0)
    cap_hi_um: NDArray[np.float64]  # top of cap (clipped to available air gap)
    cap_survival: NDArray[np.float64]  # surviving cap fraction after crackle & flaking [0, 1]
    infill_depth_um: NDArray[np.float64]  # positive depth into recto pores (zeta in [-d, 0])
    infill_density: NDArray[np.float64]  # volumetric ink fill fraction inside pores [0, 1]
    etch_depth_um: NDArray[np.float64]  # acidic fiber etching depth into recto ply (um)
    etch_fraction: NDArray[np.float64]  # local fraction of host papyrus removed [0, 0.95]
    relief_eta_um: NDArray[np.float64]  # one-sided superficial shift (render-only, NEVER GT!)
    surviving_mass_um: NDArray[np.float64]  # total surviving solid-equivalent ink thickness (um)


# === Trough pooling & Washburn wicking ===


def _trough_indicator(ctx: SheetInkContext) -> NDArray[np.float64]:
    """Compute dimensionless valley/trough indicator ``V in [0, 1]`` from simulated fibres."""
    # Positive when local recto surface attenuation sits BELOW its ~60 um neighborhood mean
    diff = ctx.recto_local_mean_mu - ctx.recto_surface_mu
    return np.clip(0.5 + diff / 0.30, 0.0, 1.0)


def _washburn_wicking_coverage(
    seed: int,
    spec: InteractionSpec,
    stroke: StrokeEval,
    v_trough: NDArray[np.float64],
    sheet_id: NDArray[np.int64],
    v_um: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Anisotropic Washburn capillary feathering along horizontal recto vascular channels."""
    if spec.wick_fraction <= _EPS or spec.wick_length_u_um <= _EPS:
        return np.zeros_like(stroke.coverage)
    # Per-fiber-channel (~36 um pitch along v) stochastic pore-radius multiplier
    chan_idx = np.floor(v_um / 36.0).astype(np.int64)
    zeros = np.zeros_like(chan_idx)
    z_ch = ink_normal_f64(seed, InkFieldChannel.WICKING_CHANNEL, chan_idx, sheet_id, zeros, 1)
    l_u_ch = spec.wick_length_u_um * np.exp(0.45 * np.clip(z_ch, -2.2, 2.2))
    l_v_ch = l_u_ch / max(spec.wick_anisotropy_ratio, 1.0)
    # Outward normal to stroke edge is (-tv, tu): vertical strokes wick strongly along u!
    l_dir = l_u_ch * np.abs(stroke.tangent_v) + l_v_ch * np.abs(stroke.tangent_u)
    outside_d = np.maximum(stroke.sdf_um, 0.0)
    skirt = np.exp(-outside_d / np.maximum(l_dir, 1.0)) * (0.35 + 0.65 * v_trough)
    return np.where(stroke.sdf_um > 0.0, skirt, stroke.coverage)


# === Hierarchical T-junction craquelure ===


def _hierarchical_t_craquelure(
    seed: int,
    spec: InteractionSpec,
    sheet_id: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    cap_thick_um: NDArray[np.float64],
    v_trough: NDArray[np.float64],
    footprint_um: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Bohn-Pauchard-Couder hierarchical T-junction cracking, edge curl, blisters, & flaking.

    Returns ``(survival_mask, island_lift_um)`` without regular Voronoi Y-junction tells.
    """
    # Gentle smooth domain warp so rectangular T-junction cells curve organically
    wu = 14.0 * smooth_ink_sheet_field_f64(
        seed,
        InkFieldChannel.CRAQUELURE_COARSE,
        sheet_id,
        u_um,
        v_um,
        cell_u_um=160.0,
        cell_v_um=160.0,
        sub_salt=1,
    )
    wv = 14.0 * smooth_ink_sheet_field_f64(
        seed,
        InkFieldChannel.CRAQUELURE_COARSE,
        sheet_id,
        u_um,
        v_um,
        cell_u_um=160.0,
        cell_v_um=160.0,
        sub_salt=2,
    )
    xu = u_um + wu
    yv = v_um + wv

    cell_l = max(spec.crackle_coarse_cell_um * 3.0, _CRACK_BASE_CELL_UM)
    cu = np.floor(xu / cell_l).astype(np.int64)
    cv = np.floor(yv / cell_l).astype(np.int64)
    # Local coordinates inside root cell [0, cell_l] x [0, cell_l]
    lu = xu - cu.astype(np.float64) * cell_l
    lv = yv - cv.astype(np.float64) * cell_l
    x0 = np.zeros_like(lu)
    x1 = np.full_like(lu, cell_l)
    y0 = np.zeros_like(lv)
    y1 = np.full_like(lv, cell_l)

    path_bits = np.zeros_like(cu)
    min_edge_d = np.minimum(np.minimum(lu, cell_l - lu), np.minimum(lv, cell_l - lv))
    crack_open = np.zeros_like(lu)
    target_cell = np.maximum(spec.crackle_fine_cell_um, 12.0)

    for lvl in range(_CRACK_LEVELS):
        dx = x1 - x0
        dy = y1 - y0
        # Slight fiber guidance: bias splits slightly toward running along u
        split_x = dx >= 0.88 * dy
        long_side = np.where(split_x, dx, dy)
        can_split = (long_side >= target_cell) & (cap_thick_um >= _CRACK_CRIT_THICK_UM)
        h_s = ink_uniform_f64(
            seed, InkFieldChannel.CRAQUELURE_FINE, cu, cv, sheet_id, path_bits * 13 + lvl + 1
        )
        frac = 0.30 + 0.40 * h_s
        sp_x = x0 + frac * dx
        sp_y = y0 + frac * dy
        dist_s = np.where(split_x, np.abs(lu - sp_x), np.abs(lv - sp_y))
        # Early cracks open wider than later subdivision cracks
        w_lvl = spec.crackle_fissure_half_um * (0.45 + 0.55 * (long_side / cell_l))
        fissure_lvl = np.where(
            can_split,
            np.clip(0.5 + (w_lvl - dist_s) / max(0.35 * footprint_um, 1.0), 0.0, 1.0),
            0.0,
        )
        crack_open = np.maximum(crack_open, fissure_lvl)
        min_edge_d = np.where(can_split, np.minimum(min_edge_d, dist_s), min_edge_d)

        go_hi = np.where(split_x, lu >= sp_x, lv >= sp_y)
        x0 = np.where(can_split & split_x & go_hi, sp_x, x0)
        x1 = np.where(can_split & split_x & (~go_hi), sp_x, x1)
        y0 = np.where(can_split & (~split_x) & go_hi, sp_y, y0)
        y1 = np.where(can_split & (~split_x) & (~go_hi), sp_y, y1)
        path_bits = (path_bits << np.int64(1)) | go_hi.astype(np.int64)

    # Island-level deterministic flaking (crests where v_trough is low flake preferentially!)
    u_fl = ink_uniform_f64(
        seed, InkFieldChannel.FLAKING_ISLAND, cu, cv, sheet_id, path_bits + 77
    )
    crest_factor = 1.0 - v_trough  # 1 on high reed crests, 0 in troughs
    surv_prob = np.clip(
        spec.flake_base_survival - spec.flake_crest_sensitivity * (crest_factor - 0.5),
        0.08,
        0.99,
    )
    # Smooth island survival (surviving islands keep full cap; flaked islands drop to 12% residue)
    island_alive = np.where(u_fl < surv_prob, 1.0, 0.12)
    fissure_surv = 1.0 - spec.crackle_depth_strength * crack_open
    # Only crack where cap thickness exceeds critical threshold (smooth ramp)
    cr_active = np.clip((cap_thick_um - 0.7 * _CRACK_CRIT_THICK_UM) / 1.4, 0.0, 1.0)
    total_surv = island_alive * (1.0 - cr_active * (1.0 - fissure_surv))

    # Curled island margins + localized basal blistering (lift in [0, blister_max_lift_um])
    u_bl = ink_uniform_f64(
        seed, InkFieldChannel.BLISTER_HEIGHT, cu, cv, sheet_id, path_bits + 131
    )
    edge_curl = np.exp(-min_edge_d / max(0.30 * target_cell, 3.0))
    blister = np.where(u_bl < 0.25, u_bl / 0.25, 0.0)
    lift_um = spec.blister_max_lift_um * cr_active * island_alive * (
        0.45 * edge_curl + 0.55 * blister
    )
    return np.clip(total_surv, 0.0, 1.0), lift_um


# === Column assembly & contact ghosting ===


def eval_ink_column(
    recipe: InkRecipe,
    stroke: StrokeEval,
    contam: ContaminantField,
    ctx: SheetInkContext,
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
) -> InkLayerColumn:
    """Assemble physical 4-layer papyrus-ink interaction column in recto coords ``zeta``.

    Examples:
        >>> from vesuvius_ct_synth.ink.strokes import eval_strokes_at_uv
        >>> from vesuvius_ct_synth.ink.contaminants import eval_contaminants_at_uv
        >>> r = InkRecipe(seed=5)
        >>> sid = np.zeros(8, dtype=np.int64)
        >>> u = np.linspace(0.0, 200.0, 8)
        >>> v = np.full(8, 170.0)
        >>> st = eval_strokes_at_uv(5, r.layout, sid, u, v)
        >>> cf = eval_contaminants_at_uv(5, r.contaminants, st, sid, u, v)
        >>> ctx = SheetInkContext(
        ...     sid, np.full(8, 25.0), np.zeros(8), np.full(8, 0.7),
        ...     np.full(8, 0.9), np.full(8, 0.9), np.full(8, 40.0)
        ... )
        >>> col = eval_ink_column(r, st, cf, ctx, u, v)
        >>> bool(np.all(col.cap_hi_um >= col.cap_lo_um))
        True
    """
    inter = recipe.interactions
    v_trough = _trough_indicator(ctx)
    wick_cov = _washburn_wicking_coverage(recipe.seed, inter, stroke, v_trough, ctx.sheet_id, v_um)

    # Wet-to-dry equivalent thickness (um) coupled to actual simulated fiber troughs!
    base_h = recipe.substance.dry_film_thick_um * stroke.raw_load * contam.film_thickness_mult
    pooled_h = base_h * (1.0 + inter.trough_pooling_gain * (v_trough - 0.35))
    pooled_h = np.maximum(pooled_h, 0.0)

    # Mass-conserving partition into connected recto pores and recto cap:
    # Overflow above local pore capacity returns to the cap; lateral wicking is debited from mass.
    open_pore = np.clip(1.0 - ctx.papyrus_solid_frac, 0.05, 0.90)
    d_infill = np.minimum(inter.infill_depth_um, 0.50 * ctx.ply_half_thick_um)
    pore_cap_um = open_pore * np.maximum(d_infill, 0.5)
    wick_debit = 0.35 * inter.wick_fraction
    stroke_infill_um = np.minimum(inter.infill_fraction * pooled_h, pore_cap_um)
    rem_pore_cap = np.maximum(pore_cap_um - stroke_infill_um, 0.0)
    wick_vol = wick_debit * recipe.substance.dry_film_thick_um * wick_cov
    actual_infill_um = stroke_infill_um + np.minimum(wick_vol, rem_pore_cap)
    infill_dens = np.where(d_infill > _EPS, actual_infill_um / np.maximum(d_infill, _EPS), 0.0)

    cap_thick_raw = np.maximum(pooled_h - stroke_infill_um, 0.0) * (1.0 - wick_debit)
    # Apply hierarchical T-junction craquelure, blistering, and crest-preferential flaking
    surv, lift_um = _hierarchical_t_craquelure(
        recipe.seed,
        inter,
        ctx.sheet_id,
        u_um,
        v_um,
        cap_thick_raw,
        v_trough,
        ctx.voxel_um,
    )
    cap_lo = np.minimum(lift_um, np.maximum(ctx.gap_above_um - 0.5, 0.0))
    cap_hi = np.minimum(cap_lo + cap_thick_raw, np.maximum(ctx.gap_above_um, 0.0))
    cap_eff_h = np.maximum(cap_hi - cap_lo, 0.0) * surv

    # Acidic fiber etching (iron-gall / copper vitriol / explicit NEGATIVE_ETCHED endpoint)
    etch_gain = inter.acid_etch_fraction
    if recipe.substance.family is InkFamily.NEGATIVE_ETCHED:
        etch_gain = max(etch_gain, 0.55)
    if etch_gain > _EPS:
        pit_u = smooth_ink_sheet_field_f64(
            recipe.seed,
            InkFieldChannel.ETCH_PITTING,
            ctx.sheet_id,
            u_um,
            v_um,
            cell_u_um=28.0,
            cell_v_um=28.0,
            sub_salt=5,
        )
        pit_mod = 0.55 + 0.45 * np.clip(0.5 + 0.5 * pit_u, 0.0, 1.0)
        etch_frac = np.clip(etch_gain * np.maximum(stroke.coverage, wick_cov) * pit_mod, 0.0, 0.90)
        etch_d = np.minimum(inter.acid_etch_depth_um, 0.50 * ctx.ply_half_thick_um)
    else:
        etch_frac = np.zeros_like(u_um)
        etch_d = np.zeros_like(u_um)

    # One-sided render-only superficial relief (PLUS optional focal-aligner emboss stress!)
    rel_var = smooth_ink_sheet_field_f64(
        recipe.seed,
        InkFieldChannel.SUPERFICIAL_RELIEF,
        ctx.sheet_id,
        u_um,
        v_um,
        cell_u_um=55.0,
        cell_v_um=55.0,
        sub_salt=7,
    )
    eta_ink = inter.superficial_relief_um * stroke.coverage * surv * (0.75 + 0.25 * rel_var)
    eta_emb = recipe.emboss_stress_um * np.clip(rel_var, -1.5, 1.5)
    relief_eta = eta_ink + eta_emb

    surv_mass = cap_eff_h + actual_infill_um
    return InkLayerColumn(
        cap_lo_um=cap_lo,
        cap_hi_um=cap_hi,
        cap_survival=surv,
        infill_depth_um=d_infill,
        infill_density=np.clip(infill_dens, 0.0, 1.0),
        etch_depth_um=etch_d,
        etch_fraction=etch_frac,
        relief_eta_um=relief_eta,
        surviving_mass_um=surv_mass,
    )


def eval_contact_ghost_thickness(
    recipe: InkRecipe,
    ctx: SheetInkContext,
) -> NDArray[np.float64]:
    """Evaluate mass-conserving inter-wrap contact ghost thickness on facing verso surface.

    When tightly pressed against a neighbor recto wrap (``0 <= neighbor_gap < g_thresh``),
    transfers ``tau_g * (1 - g / g_thresh)^2`` of the facing recto stroke onto this verso.

    Examples:
        >>> sid = np.zeros(4, dtype=np.int64)
        >>> ctx = SheetInkContext(
        ...     sid, np.full(4, 25.0), np.zeros(4), np.full(4, 0.7),
        ...     np.full(4, 0.9), np.full(4, 0.9), np.full(4, 40.0)
        ... )
        >>> float(eval_contact_ghost_thickness(InkRecipe(seed=1), ctx).max()) == 0.0
        True
    """
    out = np.zeros(ctx.sheet_id.shape, dtype=np.float64)
    inter = recipe.interactions
    if (
        inter.ghost_transfer_fraction <= _EPS
        or ctx.neighbor_sheet_id is None
        or ctx.neighbor_u_um is None
        or ctx.neighbor_v_um is None
        or ctx.neighbor_gap_um is None
    ):
        return out
    gap = ctx.neighbor_gap_um
    close = (ctx.neighbor_sheet_id >= 0) & (gap >= 0.0) & (gap < inter.ghost_gap_thresh_um)
    if not bool(np.any(close)):
        return out
    st_nb = eval_strokes_at_uv(
        recipe.seed,
        recipe.layout,
        ctx.neighbor_sheet_id[close],
        ctx.neighbor_u_um[close],
        ctx.neighbor_v_um[close],
        footprint_um=ctx.voxel_um,
    )
    t_fac = np.clip(1.0 - gap[close] / max(inter.ghost_gap_thresh_um, _EPS), 0.0, 1.0) ** 2
    u_g = ink_uniform_f64(
        recipe.seed,
        InkFieldChannel.CONTACT_GHOST,
        np.floor(ctx.neighbor_u_um[close] / 40.0).astype(np.int64),
        np.floor(ctx.neighbor_v_um[close] / 40.0).astype(np.int64),
        ctx.neighbor_sheet_id[close],
        3,
    )
    ghost_h = (
        inter.ghost_transfer_fraction
        * t_fac
        * (0.5 + 0.5 * u_g)
        * recipe.substance.dry_film_thick_um
        * st_nb.raw_load
    )
    out[close] = ghost_h
    return out
