"""Stateless ancient ink contaminants, drying artifacts, and zero-leak environmental dust.

Implements all real-world ink preparation imperfections and post-burial deposits strictly
via SplitMix64 counter hashing (O(1) bounded cell queries, zero RNG consumption):
- Dissolved vessel/water metallic contaminants (``Pb, Cu, Sn, Fe, Zn, Mn``) modulated by
  smooth sheet fields and mass-conserving coffee-ring perimeter enrichment.
- Discrete unground particulate grit inside strokes (soot, silica, calcite, clay, metal
  specks) in bounded ``64 um`` cells with Stokes dip-settling (heavier at ``s ~ 0``) and
  writing-time gravity settling along lower stroke edges.
- Gum-arabic binder clumps (thick domes) and dried air-bubble pits (empty center + rim).
- Exogenous post-burial salt/ash crusts keyed WITHOUT the stroke mask so blank papyrus
  (``T0``) and inked papyrus (``T1``) share identical environmental dust (zero shortcut!).

File map:
- Types & constants: ContaminantField frozen record and contaminant NIST XCOM compositions.
- Drying & binder artifacts: mass-conserving coffee ring, gum clumps, and air-bubble pits.
- Dissolved & discrete particulates: vessel metals, Stokes-settled grit, and shared burial dust.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.ink.spec import (
    ContaminantSpec,
    InkFieldChannel,
    ink_uniform_f64,
    smooth_ink_sheet_field_f64,
)
from vesuvius_ct_synth.ink.strokes import StrokeEval
from vesuvius_ct_synth.ink.substances import (
    DryMaterialComposition,
    TwoChannelOpticalCoeffs,
    composition_optical_ratios,
)

# === Types & constants ===

_EPS: Final[float] = 1.0e-12
_GRIT_CELL_UM: Final[float] = 64.0
_GUM_CELL_UM: Final[float] = 110.0
_BUBBLE_CELL_UM: Final[float] = 55.0
_VESSEL_ELEMENTS: Final[tuple[str, ...]] = ("Pb", "Cu", "Sn", "Fe", "Zn", "Mn")

# Representative solid compositions for discrete grit and post-burial salt/ash crusts
_GRIT_SILICA_COMP: Final[DryMaterialComposition] = DryMaterialComposition(
    MappingProxyType({"Si": 0.467, "O": 0.533}), 2.65
)
_GRIT_CALCITE_COMP: Final[DryMaterialComposition] = DryMaterialComposition(
    MappingProxyType({"Ca": 0.400, "C": 0.120, "O": 0.480}), 2.71
)
_BURIAL_SALT_ASH_COMP: Final[DryMaterialComposition] = DryMaterialComposition(
    MappingProxyType({"Na": 0.16, "Cl": 0.24, "Ca": 0.12, "S": 0.10, "Si": 0.14, "O": 0.24}),
    2.35,
)


@dataclass(frozen=True, slots=True)
class ContaminantField:
    """Point-wise contaminant and preparation-artifact modulations for one ink column."""

    film_thickness_mult: NDArray[np.float64]  # coffee ring * gum clumps * bubble pits (>= 0)
    dissolved_phase_add: NDArray[np.float64]  # extra mu_phase inside film from dissolved metals
    dissolved_pe_add: NDArray[np.float64]  # extra mu_pe inside film from dissolved metals
    grit_thick_um: NDArray[np.float64]  # local height of stroke-borne discrete grit (um)
    grit_phase_mu: NDArray[np.float64]  # grit phase-channel attenuation (papyrus units)
    grit_pe_mu: NDArray[np.float64]  # grit PE-channel attenuation residual (papyrus units)
    burial_thick_um: NDArray[np.float64]  # exogenous burial crust thickness (identical on T0/T1!)
    burial_phase_mu: NDArray[np.float64]
    burial_pe_mu: NDArray[np.float64]


# === Drying & binder artifacts ===


def _coffee_ring_multiplier(
    sdf_um: NDArray[np.float64],
    spec: ContaminantSpec,
    nominal_half_width_um: float = 18.0,
) -> NDArray[np.float64]:
    """Mass-conserving Deegan coffee-ring edge enrichment inside strokes (``sdf < 0``)."""
    if spec.coffee_ring_strength <= _EPS:
        return np.ones_like(sdf_um)
    lr = max(spec.coffee_ring_width_um, 1.5)
    d_in = np.maximum(-sdf_um, 0.0)
    # Approximate mean of exp(-d_in / lr) across stroke half-width so mass is conserved
    mean_exp = (lr / max(nominal_half_width_um, lr)) * (
        1.0 - math.exp(-nominal_half_width_um / lr)
    )
    ring = 1.0 + spec.coffee_ring_strength * (np.exp(-d_in / lr) - mean_exp)
    return np.clip(ring, 0.45, 2.2)


def _eval_bubble_and_gum_multiplier(
    seed: int,
    spec: ContaminantSpec,
    sheet_id: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate bounded-cell dried air-bubble pits (0 inside + raised rim) and gum clumps."""
    mult = np.ones_like(u_um)
    # 1. Dried air-bubble pits (radius 4..14 um)
    p_bub = min(spec.bubble_pit_density_per_mm2 * ((_BUBBLE_CELL_UM * 1e-3) ** 2), 0.75)
    if p_bub > 1.0e-5:
        bu0 = np.floor(u_um / _BUBBLE_CELL_UM).astype(np.int64)
        bv0 = np.floor(v_um / _BUBBLE_CELL_UM).astype(np.int64)
        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                cu = bu0 + du
                cv = bv0 + dv
                occ = ink_uniform_f64(seed, InkFieldChannel.GUM_BUBBLE_DEFECT, cu, cv, sheet_id, 1)
                active = occ < p_bub
                if not bool(np.any(active)):
                    continue
                ju = ink_uniform_f64(seed, InkFieldChannel.GUM_BUBBLE_DEFECT, cu, cv, sheet_id, 2)
                jv = ink_uniform_f64(seed, InkFieldChannel.GUM_BUBBLE_DEFECT, cu, cv, sheet_id, 3)
                jr = ink_uniform_f64(seed, InkFieldChannel.GUM_BUBBLE_DEFECT, cu, cv, sheet_id, 4)
                cx = (cu.astype(np.float64) + 0.15 + 0.70 * ju) * _BUBBLE_CELL_UM
                cy = (cv.astype(np.float64) + 0.15 + 0.70 * jv) * _BUBBLE_CELL_UM
                rad = 4.0 + 10.0 * jr
                dist = np.hypot(u_um - cx, v_um - cy)
                in_pit = active & (dist < rad)
                in_rim = active & (dist >= rad) & (dist < rad + 4.5)
                mult = np.where(in_pit, mult * 0.10, mult)
                mult = np.where(in_rim, mult * 1.28, mult)

    # 2. Gum-arabic binder clumping (smooth lognormal modulation + occasional domes)
    if spec.gum_clump_density_per_mm2 > 1.0e-4:
        g_field = smooth_ink_sheet_field_f64(
            seed,
            InkFieldChannel.GUM_BUBBLE_DEFECT,
            sheet_id,
            u_um,
            v_um,
            cell_u_um=_GUM_CELL_UM,
            cell_v_um=_GUM_CELL_UM,
            sub_salt=9,
        )
        sig_g = min(0.28, 0.04 * math.sqrt(spec.gum_clump_density_per_mm2))
        mult = mult * np.exp(sig_g * np.clip(g_field, -2.5, 2.5) - 0.5 * sig_g * sig_g)
    return np.clip(mult, 0.05, 3.0)


# === Dissolved & discrete particulates ===


def _vessel_metal_optical_coeffs(
    spec: ContaminantSpec,
    energy_kev: float,
    alpha_ratio_light: float,
    alpha_ratio_dense: float,
) -> TwoChannelOpticalCoeffs:
    """Compute NIST XCOM optical ratios for the vessel/water metallic contaminant mix."""
    w_raw = spec.vessel_metal_weights
    w_sum = max(sum(max(0.0, float(x)) for x in w_raw), _EPS)
    # Pair metallic ions with ~20 wt% oxygen/sulfate counterion mass
    comp_map: dict[str, float] = {"O": 0.20}
    for el, wt in zip(_VESSEL_ELEMENTS, w_raw, strict=True):
        if wt > 0.0:
            comp_map[el] = 0.80 * (float(wt) / w_sum)
    comp = DryMaterialComposition(MappingProxyType(comp_map), 5.8)
    return composition_optical_ratios(
        comp,
        packing_q=1.0,
        energy_kev=energy_kev,
        alpha_ratio_light=alpha_ratio_light,
        alpha_ratio_dense=alpha_ratio_dense,
    )


def _eval_discrete_grit(
    seed: int,
    spec: ContaminantSpec,
    stroke: StrokeEval,
    sheet_id: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    metal_opt: TwoChannelOpticalCoeffs,
    energy_kev: float,
    alpha_ratio_light: float,
    alpha_ratio_dense: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Bounded-cell unground grit with Stokes dip-settling and writing-time lower-edge bias."""
    shape = u_um.shape
    thick_f = np.zeros(u_um.size, dtype=np.float64)
    mu_ph_f = np.zeros(u_um.size, dtype=np.float64)
    mu_pe_f = np.zeros(u_um.size, dtype=np.float64)
    base_p = spec.grit_density_per_mm2 * ((_GRIT_CELL_UM * 1e-3) ** 2)
    cov_f = stroke.coverage.ravel()
    act_idx = np.flatnonzero(cov_f > 0.0)
    if base_p <= 1.0e-6 or act_idx.size == 0:
        return thick_f.reshape(shape), mu_ph_f.reshape(shape), mu_pe_f.reshape(shape)

    sil_opt = composition_optical_ratios(
        _GRIT_SILICA_COMP,
        0.75,
        energy_kev,
        alpha_ratio_light=alpha_ratio_light,
        alpha_ratio_dense=alpha_ratio_dense,
    )
    cal_opt = composition_optical_ratios(
        _GRIT_CALCITE_COMP,
        0.75,
        energy_kev,
        alpha_ratio_light=alpha_ratio_light,
        alpha_ratio_dense=alpha_ratio_dense,
    )

    u_a = u_um.ravel()[act_idx]
    v_a = v_um.ravel()[act_idx]
    s_a = sheet_id.ravel()[act_idx]
    dip_w = 1.0 + spec.dip_settling_gain * np.exp(-stroke.dip_progress.ravel()[act_idx] / 0.25)
    grav_w = 1.0 + spec.gravity_lower_edge_bias * np.maximum(
        stroke.lower_edge_xi.ravel()[act_idx], 0.0
    )
    local_p = np.minimum(base_p * dip_w * grav_w * cov_f[act_idx], 0.90)
    part_metal_prob = min(
        0.85, spec.vessel_metal_frac * (1.0 - spec.dissolved_fraction) * 8.0
    )

    gu0 = np.floor(u_a / _GRIT_CELL_UM).astype(np.int64)
    gv0 = np.floor(v_a / _GRIT_CELL_UM).astype(np.int64)
    r_span = max(spec.grit_max_radius_um - spec.grit_min_radius_um, 0.5)
    th_a = np.zeros(act_idx.size, dtype=np.float64)
    ph_a = np.zeros(act_idx.size, dtype=np.float64)
    pe_a = np.zeros(act_idx.size, dtype=np.float64)

    for du in (-1, 0, 1):
        for dv in (-1, 0, 1):
            cu = gu0 + du
            cv = gv0 + dv
            u_occ = ink_uniform_f64(seed, InkFieldChannel.CONTAMINANT_GRIT, cu, cv, s_a, 1)
            h_idx = np.flatnonzero(u_occ < local_p)
            if h_idx.size == 0:
                continue
            cu_h = cu[h_idx]
            cv_h = cv[h_idx]
            s_h = s_a[h_idx]
            ju = ink_uniform_f64(seed, InkFieldChannel.CONTAMINANT_GRIT, cu_h, cv_h, s_h, 2)
            jv = ink_uniform_f64(seed, InkFieldChannel.CONTAMINANT_GRIT, cu_h, cv_h, s_h, 3)
            jr = ink_uniform_f64(seed, InkFieldChannel.CONTAMINANT_GRIT, cu_h, cv_h, s_h, 4)
            cx = (cu_h.astype(np.float64) + 0.10 + 0.80 * ju) * _GRIT_CELL_UM
            cy = (cv_h.astype(np.float64) + 0.10 + 0.80 * jv) * _GRIT_CELL_UM
            rad = spec.grit_min_radius_um + r_span * (jr**2.2)
            dist = np.hypot(u_a[h_idx] - cx, v_a[h_idx] - cy)
            in_loc = np.flatnonzero(dist < rad)
            if in_loc.size == 0:
                continue
            g_idx = h_idx[in_loc]
            d_in = dist[in_loc]
            r_in = rad[in_loc]
            h_g = 1.30 * np.sqrt(np.maximum(r_in * r_in - d_in * d_in, 0.0))
            better = h_g > th_a[g_idx]
            if not bool(np.any(better)):
                continue
            b_idx = g_idx[better]
            jt = ink_uniform_f64(
                seed, InkFieldChannel.CONTAMINANT_GRIT, cu_h[in_loc][better],
                cv_h[in_loc][better], s_h[in_loc][better], 5,
            )
            is_met = jt < part_metal_prob
            is_cal = (~is_met) & (jt < 0.55)
            th_a[b_idx] = h_g[better]
            ph_a[b_idx] = np.where(
                is_met,
                metal_opt.mu_phase_channel * 0.65,
                np.where(is_cal, cal_opt.mu_phase_channel, sil_opt.mu_phase_channel),
            )
            pe_a[b_idx] = np.where(
                is_met,
                metal_opt.mu_pe_channel * 0.65,
                np.where(is_cal, cal_opt.mu_pe_channel, sil_opt.mu_pe_channel),
            )
    thick_f[act_idx] = th_a
    mu_ph_f[act_idx] = ph_a
    mu_pe_f[act_idx] = pe_a
    return thick_f.reshape(shape), mu_ph_f.reshape(shape), mu_pe_f.reshape(shape)


def eval_contaminants_at_uv(
    seed: int,
    spec: ContaminantSpec,
    stroke: StrokeEval,
    sheet_id: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    *,
    energy_kev: float = 113.0,
    alpha_ratio_light: float = 1.03,
    alpha_ratio_dense: float = 0.0,
    include_burial_crust: bool = True,
) -> ContaminantField:
    """Evaluate stateless contaminants, coffee rings, bubbles, grit, and shared burial crust.

    Exogenous burial crust is keyed purely by ``(seed, BURIAL_CRUST_ENV, sheet_id, u, v)``
    WITHOUT consulting ``stroke``, so blank and inked regions share identical dust statistics.

    Examples:
        >>> from vesuvius_ct_synth.ink.strokes import eval_strokes_at_uv
        >>> from vesuvius_ct_synth.ink.spec import StrokeLayoutSpec
        >>> sid = np.zeros(8, dtype=np.int64)
        >>> u = np.linspace(0.0, 200.0, 8)
        >>> v = np.full(8, 170.0)
        >>> st = eval_strokes_at_uv(1, StrokeLayoutSpec(), sid, u, v)
        >>> cf = eval_contaminants_at_uv(1, ContaminantSpec(), st, sid, u, v)
        >>> bool(np.all(cf.film_thickness_mult >= 0.0)) and bool(np.all(cf.grit_thick_um >= 0.0))
        True
    """
    ring = _coffee_ring_multiplier(stroke.sdf_um, spec)
    bub_gum = _eval_bubble_and_gum_multiplier(seed, spec, sheet_id, u_um, v_um)
    mult = ring * bub_gum

    metal_opt = _vessel_metal_optical_coeffs(
        spec, energy_kev, alpha_ratio_light, alpha_ratio_dense
    )
    diss_frac = spec.vessel_metal_frac * spec.dissolved_fraction
    if diss_frac > _EPS:
        # Smooth 0.45 mm sheet-space concentration drift + coffee-ring edge concentration
        c_drift = smooth_ink_sheet_field_f64(
            seed,
            InkFieldChannel.CONTAMINANT_DISSOLVED,
            sheet_id,
            u_um,
            v_um,
            cell_u_um=450.0,
            cell_v_um=450.0,
            sub_salt=3,
        )
        c_mod = np.exp(0.35 * np.clip(c_drift, -2.5, 2.5) - 0.5 * 0.35 * 0.35) * ring
        diss_ph = diss_frac * c_mod * metal_opt.mu_phase_channel
        diss_pe = diss_frac * c_mod * metal_opt.mu_pe_channel
    else:
        diss_ph = np.zeros_like(u_um)
        diss_pe = np.zeros_like(u_um)

    grit_t, grit_ph, grit_pe = _eval_discrete_grit(
        seed,
        spec,
        stroke,
        sheet_id,
        u_um,
        v_um,
        metal_opt,
        energy_kev,
        alpha_ratio_light,
        alpha_ratio_dense,
    )

    if include_burial_crust and spec.burial_crust_strength > _EPS:
        # Strictly stroke-independent post-burial salt/ash crust (zero speck shortcut!)
        b_field = smooth_ink_sheet_field_f64(
            seed,
            InkFieldChannel.BURIAL_CRUST_ENV,
            sheet_id,
            u_um,
            v_um,
            cell_u_um=120.0,
            cell_v_um=120.0,
            sub_salt=11,
        )
        b_opt = composition_optical_ratios(
            _BURIAL_SALT_ASH_COMP,
            0.55,
            energy_kev,
            alpha_ratio_light=alpha_ratio_light,
            alpha_ratio_dense=alpha_ratio_dense,
        )
        b_thick = np.maximum(0.0, b_field - 1.65) * (4.5 * spec.burial_crust_strength)
        b_ph = np.full_like(u_um, b_opt.mu_phase_channel)
        b_pe = np.full_like(u_um, b_opt.mu_pe_channel)
    else:
        b_thick = np.zeros_like(u_um)
        b_ph = np.zeros_like(u_um)
        b_pe = np.zeros_like(u_um)

    return ContaminantField(
        film_thickness_mult=mult,
        dissolved_phase_add=diss_ph,
        dissolved_pe_add=diss_pe,
        grit_thick_um=grit_t,
        grit_phase_mu=grit_ph,
        grit_pe_mu=grit_pe,
        burial_thick_um=b_thick,
        burial_phase_mu=b_ph,
        burial_pe_mu=b_pe,
    )
