"""Official NIST XCOM (20-150 keV) elemental cross-sections & 9-family ancient ink zoo.

Implements exact two-channel Paganin ``(delta_mu_phase, delta_mu_pe)`` physics across
20-150 keV (covering 54 keV Diamond Fragments, 88 keV, and 113-116 keV ESRF BM18), using
verbatim NIST X-Ray Mass Attenuation Coefficient knots including exact K-edge left/right
discontinuities for Sn (29.2001 keV), Hg (83.1023 keV), and Pb (88.0045 keV).

Crucially, ``delta_mu_pe = Delta B - Delta P`` is NEVER clipped to zero, preserving pure
carbon's slight negative residual, negative-contrast etched strokes, and signed phase-only
neutral strokes.

File map:
- Official NIST XCOM 20-150 keV table: exact elemental knots, K-edges, and papyrus reference.
- Historical & perturbed ink compositions: 9 ancient ink families + continuous mixing.
- Signed two-channel Paganin solver: exact ``(B, P)`` and ``(delta_phase, delta_pe)`` math.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from vesuvius_ct_synth.ink.spec import InkFamily, InkSubstanceSpec

# === Official NIST XCOM 20-150 keV table ===

_EPS: Final[float] = 1.0e-12
_PAPYRUS_RHO_G_CM3: Final[float] = 0.85  # matches consolidated/grains.py nominal charred papyrus
_PAPYRUS_MASS_FRACS: Final[MappingProxyType[str, float]] = MappingProxyType(
    {"C": 0.67, "H": 0.04, "O": 0.29}
)


@dataclass(frozen=True, slots=True)
class ElementXcomRecord:
    """Official NIST X-ray mass attenuation knots ``(E_keV, mu/rho cm^2/g)`` in 20-150 keV."""

    symbol: str
    z_atomic: int
    atomic_weight: float
    knots: tuple[tuple[float, float], ...]


# Verbatim NIST Hubbell-Seltzer X-Ray Mass Attenuation Coefficients (20-150 keV)
# Duplicate energies encode exact left/right K-edge discontinuities (Sn 29.2, Hg 83.1, Pb 88.0 keV).
NIST_XCOM_ELEMENTS: Final[MappingProxyType[str, ElementXcomRecord]] = MappingProxyType(
    {
        "H": ElementXcomRecord(
            "H",
            1,
            1.008,
            (
                (20.0, 0.3695),
                (30.0, 0.3570),
                (40.0, 0.3458),
                (50.0, 0.3355),
                (60.0, 0.3260),
                (80.0, 0.3091),
                (100.0, 0.2944),
                (150.0, 0.2651),
            ),
        ),
        "C": ElementXcomRecord(
            "C",
            6,
            12.011,
            (
                (20.0, 0.4420),
                (30.0, 0.2562),
                (40.0, 0.2076),
                (50.0, 0.1871),
                (60.0, 0.1753),
                (80.0, 0.1610),
                (100.0, 0.1514),
                (150.0, 0.1347),
            ),
        ),
        "O": ElementXcomRecord(
            "O",
            8,
            15.999,
            (
                (20.0, 0.8651),
                (30.0, 0.3779),
                (40.0, 0.2585),
                (50.0, 0.2132),
                (60.0, 0.1907),
                (80.0, 0.1678),
                (100.0, 0.1551),
                (150.0, 0.1361),
            ),
        ),
        "Na": ElementXcomRecord(
            "Na",
            11,
            22.990,
            (
                (20.0, 2.057),
                (30.0, 0.7197),
                (40.0, 0.3969),
                (50.0, 0.2804),
                (60.0, 0.2268),
                (80.0, 0.1796),
                (100.0, 0.1585),
                (150.0, 0.1335),
            ),
        ),
        "Al": ElementXcomRecord(
            "Al",
            13,
            26.982,
            (
                (20.0, 3.441),
                (30.0, 1.128),
                (40.0, 0.5685),
                (50.0, 0.3681),
                (60.0, 0.2778),
                (80.0, 0.2018),
                (100.0, 0.1704),
                (150.0, 0.1378),
            ),
        ),
        "Si": ElementXcomRecord(
            "Si",
            14,
            28.086,
            (
                (20.0, 4.464),
                (30.0, 1.436),
                (40.0, 0.7012),
                (50.0, 0.4385),
                (60.0, 0.3207),
                (80.0, 0.2228),
                (100.0, 0.1835),
                (150.0, 0.1448),
            ),
        ),
        "P": ElementXcomRecord(
            "P",
            15,
            30.974,
            (
                (20.0, 5.352),
                (30.0, 1.700),
                (40.0, 0.8096),
                (50.0, 0.4916),
                (60.0, 0.3494),
                (80.0, 0.2324),
                (100.0, 0.1865),
                (150.0, 0.1432),
            ),
        ),
        "S": ElementXcomRecord(
            "S",
            16,
            32.060,
            (
                (20.0, 6.708),
                (30.0, 2.113),
                (40.0, 0.9872),
                (50.0, 0.5849),
                (60.0, 0.4053),
                (80.0, 0.2585),
                (100.0, 0.2020),
                (150.0, 0.1506),
            ),
        ),
        "Cl": ElementXcomRecord(
            "Cl",
            17,
            35.450,
            (
                (20.0, 7.739),
                (30.0, 2.425),
                (40.0, 1.117),
                (50.0, 0.6483),
                (60.0, 0.4395),
                (80.0, 0.2696),
                (100.0, 0.2050),
                (150.0, 0.1480),
            ),
        ),
        "K": ElementXcomRecord(
            "K",
            19,
            39.098,
            (
                (20.0, 10.93),
                (30.0, 3.413),
                (40.0, 1.541),
                (50.0, 0.8679),
                (60.0, 0.5678),
                (80.0, 0.3251),
                (100.0, 0.2345),
                (150.0, 0.1582),
            ),
        ),
        "Ca": ElementXcomRecord(
            "Ca",
            20,
            40.078,
            (
                (20.0, 13.06),
                (30.0, 4.080),
                (40.0, 1.830),
                (50.0, 1.019),
                (60.0, 0.6578),
                (80.0, 0.3656),
                (100.0, 0.2571),
                (150.0, 0.1674),
            ),
        ),
        "Mn": ElementXcomRecord(
            "Mn",
            25,
            54.938,
            (
                (20.0, 22.53),
                (30.0, 7.141),
                (40.0, 3.169),
                (50.0, 1.714),
                (60.0, 1.060),
                (80.0, 0.5306),
                (100.0, 0.3367),
                (150.0, 0.1838),
            ),
        ),
        "Fe": ElementXcomRecord(
            "Fe",
            26,
            55.845,
            (
                (20.0, 25.68),
                (30.0, 8.176),
                (40.0, 3.629),
                (50.0, 1.958),
                (60.0, 1.205),
                (80.0, 0.5952),
                (100.0, 0.3717),
                (150.0, 0.1964),
            ),
        ),
        "Cu": ElementXcomRecord(
            "Cu",
            29,
            63.546,
            (
                (20.0, 33.79),
                (30.0, 10.92),
                (40.0, 4.862),
                (50.0, 2.613),
                (60.0, 1.593),
                (80.0, 0.7630),
                (100.0, 0.4584),
                (150.0, 0.2217),
            ),
        ),
        "Zn": ElementXcomRecord(
            "Zn",
            30,
            65.380,
            (
                (20.0, 37.19),
                (30.0, 12.07),
                (40.0, 5.384),
                (50.0, 2.892),
                (60.0, 1.760),
                (80.0, 0.8364),
                (100.0, 0.4973),
                (150.0, 0.2341),
            ),
        ),
        "Sn": ElementXcomRecord(
            "Sn",
            50,
            118.71,
            (
                (20.0, 21.46),
                (29.2001, 7.760),
                (29.2001, 43.60),
                (30.0, 41.21),
                (40.0, 19.42),
                (50.0, 10.70),
                (60.0, 6.564),
                (80.0, 3.029),
                (100.0, 1.676),
                (150.0, 0.6091),
            ),
        ),
        "Hg": ElementXcomRecord(
            "Hg",
            80,
            200.59,
            (
                (20.0, 81.23),
                (30.0, 28.41),
                (40.0, 13.42),
                (50.0, 7.504),
                (60.0, 4.683),
                (80.0, 2.259),
                (83.1023, 2.055),
                (83.1023, 8.464),
                (100.0, 5.279),
                (150.0, 1.909),
            ),
        ),
        "Pb": ElementXcomRecord(
            "Pb",
            82,
            207.20,
            (
                (20.0, 86.36),
                (30.0, 30.32),
                (40.0, 14.36),
                (50.0, 8.041),
                (60.0, 5.021),
                (80.0, 2.419),
                (88.0045, 1.910),
                (88.0045, 7.683),
                (100.0, 5.549),
                (150.0, 2.014),
            ),
        ),
    }
)


def element_mu_over_rho_cm2_g(symbol: str, energy_kev: float) -> float:
    """Edge-aware log-log interpolation of NIST XCOM ``mu/rho`` (cm^2/g) in ``[20, 150] keV``.

    Never interpolates across K-edge discontinuities: a query strictly below an edge uses
    the left branch, and a query at or above the edge uses the right branch.

    Examples:
        >>> lo = element_mu_over_rho_cm2_g("Pb", 88.000)
        >>> hi = element_mu_over_rho_cm2_g("Pb", 88.010)
        >>> lo < 2.0 and hi > 7.5
        True
        >>> hg_lo = element_mu_over_rho_cm2_g("Hg", 83.090)
        >>> hg_hi = element_mu_over_rho_cm2_g("Hg", 83.110)
        >>> hg_lo < 2.2 and hg_hi > 8.2
        True
    """
    rec = NIST_XCOM_ELEMENTS[symbol]
    knots = rec.knots
    e = max(knots[0][0], min(knots[-1][0], float(energy_kev)))
    for i in range(len(knots) - 1):
        e0, m0 = knots[i]
        e1, m1 = knots[i + 1]
        if abs(e1 - e0) < 1.0e-9:
            # Exact K-edge jump: e < e0 was caught in previous interval; e >= e1 enters next.
            continue
        if e0 <= e <= e1:
            t = math.log(e / e0) / math.log(e1 / e0)
            return math.exp((1.0 - t) * math.log(m0) + t * math.log(m1))
    return knots[-1][1]


# === Historical & perturbed ink compositions ===


@dataclass(frozen=True, slots=True)
class DryMaterialComposition:
    """Normalized elemental mass fractions and skeletal solid density (g/cm^3)."""

    mass_fractions: MappingProxyType[str, float]
    skeletal_rho_g_cm3: float


def _normalize_composition(
    raw_weights: Mapping[str, float],
    skeletal_rho_g_cm3: float,
) -> DryMaterialComposition:
    tot = sum(max(0.0, float(v)) for v in raw_weights.values())
    assert tot > _EPS, "Composition weights must have positive sum"
    norm = {el: float(v) / tot for el, v in raw_weights.items() if float(v) > 0.0}
    return DryMaterialComposition(MappingProxyType(norm), skeletal_rho_g_cm3)


# Exact stoichiometric dry recipes (stoichiometric dry-film mineral and carbon recipes)
_BASE_FAMILY_COMPOSITIONS: Final[MappingProxyType[InkFamily, DryMaterialComposition]] = (
    MappingProxyType(
        {
            # 0.70 C + 0.30 charred gum arabic (C 0.65, H 0.04, O 0.31)
            InkFamily.PURE_CARBON: _normalize_composition(
                {"C": 0.8950, "H": 0.0120, "O": 0.0930}, 1.636
            ),
            # Default 1.0 wt% trace metal (0.10% Pb, 0.45% Fe, 0.45% Cu via oxides)
            InkFamily.TRACE_METALLIC_CARBON: _normalize_composition(
                {
                    "C": 0.88324,
                    "H": 0.01184,
                    "O": 0.09492,
                    "Pb": 0.0010,
                    "Fe": 0.0045,
                    "Cu": 0.0045,
                },
                1.652,
            ),
            # 0.35 FeSO4 + 0.45 tannin + 0.20 gum
            InkFamily.IRON_GALL: _normalize_composition(
                {"C": 0.3715, "H": 0.0219, "O": 0.4041, "Fe": 0.1287, "S": 0.0739}, 1.838
            ),
            # 0.60 malachite Cu2CO3(OH)2 + 0.10 CuSO4 + 0.30 gum
            InkFamily.COPPER_VITRIOL: _normalize_composition(
                {"Cu": 0.3847, "C": 0.2276, "O": 0.3502, "H": 0.0175, "S": 0.0201}, 2.500
            ),
            # 0.70 HgS + 0.30 gum
            InkFamily.CINNABAR: _normalize_composition(
                {"Hg": 0.6035, "S": 0.0965, "C": 0.1950, "H": 0.0120, "O": 0.0930}, 3.240
            ),
            # 0.70 Pb3O4 + 0.30 gum
            InkFamily.RED_LEAD: _normalize_composition(
                {"Pb": 0.6347, "O": 0.1583, "C": 0.1950, "H": 0.0120}, 3.343
            ),
            # 0.35 Fe2O3 + 0.20 FeOOH + 0.20 kaolinite + 0.25 gum
            InkFamily.OCHRE_CLAY: _normalize_composition(
                {"Fe": 0.3705, "O": 0.3663, "H": 0.0154, "Al": 0.0418, "Si": 0.0435, "C": 0.1625},
                2.663,
            ),
            # 0.65 Ca3(PO4)2 + 0.20 C + 0.15 gum
            InkFamily.BONE_BLACK: _normalize_composition(
                {"Ca": 0.2520, "P": 0.1298, "O": 0.3147, "C": 0.2975, "H": 0.0060}, 2.304
            ),
            # 0.35 PbCO3 + 0.35 CaSO4.2H2O + 0.30 gum
            InkFamily.WHITE_LEAD_GYPSUM: _normalize_composition(
                {"Pb": 0.2714, "C": 0.2107, "O": 0.3510, "Ca": 0.0815, "S": 0.0652, "H": 0.0202},
                2.346,
            ),
            # Negative etched uses host papyrus composition (subtracted via etch_fraction)
            InkFamily.NEGATIVE_ETCHED: _normalize_composition(
                {"C": 0.67, "H": 0.04, "O": 0.29}, 0.850
            ),
            # Phase-only neutral uses carbon skeleton with explicit Delta B == 0 override
            InkFamily.PHASE_ONLY_NEUTRAL: _normalize_composition(
                {"C": 0.8950, "H": 0.0120, "O": 0.0930}, 1.636
            ),
        }
    )
)


def _trace_metallic_carbon_composition(spec: InkSubstanceSpec) -> DryMaterialComposition:
    """Build trace-metallic carbon with exact oxide stoichiometry and harmonic density."""
    tau = spec.trace_metal_total_frac
    if tau <= _EPS:
        return _BASE_FAMILY_COMPOSITIONS[InkFamily.PURE_CARBON]
    r_pb, r_fe, r_cu = spec.trace_metal_split_pb_fe_cu
    r_sum = max(r_pb + r_fe + r_cu, _EPS)
    w_pb = tau * (r_pb / r_sum)
    w_fe = tau * (r_fe / r_sum)
    w_cu = tau * (r_cu / r_sum)
    # Convert elemental metal fractions to their oxides (PbO, Fe2O3, CuO)
    a_pbo = w_pb / (207.20 / 223.20)
    a_fe2o3 = w_fe / (111.69 / 159.69)
    a_cuo = w_cu / (63.546 / 79.545)
    a_ox = min(a_pbo + a_fe2o3 + a_cuo, 0.70)
    scale = a_ox / max(a_pbo + a_fe2o3 + a_cuo, _EPS)
    a_pbo *= scale
    a_fe2o3 *= scale
    a_cuo *= scale
    a_base = 1.0 - a_ox
    base = _BASE_FAMILY_COMPOSITIONS[InkFamily.PURE_CARBON]
    w_map: dict[str, float] = {
        "C": a_base * base.mass_fractions["C"],
        "H": a_base * base.mass_fractions["H"],
        "O": (
            a_base * base.mass_fractions["O"]
            + a_pbo * (16.0 / 223.20)
            + a_fe2o3 * (48.0 / 159.69)
            + a_cuo * (16.0 / 79.545)
        ),
        "Pb": a_pbo * (207.20 / 223.20),
        "Fe": a_fe2o3 * (111.69 / 159.69),
        "Cu": a_cuo * (63.546 / 79.545),
    }
    inv_rho = (
        a_base / base.skeletal_rho_g_cm3 + a_pbo / 9.53 + a_fe2o3 / 5.25 + a_cuo / 6.31
    )
    return _normalize_composition(w_map, 1.0 / max(inv_rho, _EPS))


def mix_compositions(
    comp_a: DryMaterialComposition,
    comp_b: DryMaterialComposition,
    weight_b: float,
) -> DryMaterialComposition:
    """Mass-conserving continuous mixture of two dry material compositions.

    Examples:
        >>> a = _BASE_FAMILY_COMPOSITIONS[InkFamily.PURE_CARBON]
        >>> b = _BASE_FAMILY_COMPOSITIONS[InkFamily.IRON_GALL]
        >>> m = mix_compositions(a, b, 0.5)
        >>> abs(sum(m.mass_fractions.values()) - 1.0) < 1e-12
        True
    """
    wb = min(max(float(weight_b), 0.0), 1.0)
    wa = 1.0 - wb
    keys = sorted(set(comp_a.mass_fractions) | set(comp_b.mass_fractions))
    merged = {
        k: wa * comp_a.mass_fractions.get(k, 0.0) + wb * comp_b.mass_fractions.get(k, 0.0)
        for k in keys
    }
    inv_rho = wa / comp_a.skeletal_rho_g_cm3 + wb / comp_b.skeletal_rho_g_cm3
    return _normalize_composition(merged, 1.0 / max(inv_rho, _EPS))


def resolve_substance_composition(spec: InkSubstanceSpec) -> DryMaterialComposition:
    """Resolve effective dry elemental composition and skeletal density for ``spec``.

    Examples:
        >>> c = resolve_substance_composition(InkSubstanceSpec(family=InkFamily.CINNABAR))
        >>> c.mass_fractions["Hg"] > 0.55 and c.skeletal_rho_g_cm3 > 3.0
        True
    """
    primary = (
        _trace_metallic_carbon_composition(spec)
        if spec.family is InkFamily.TRACE_METALLIC_CARBON
        else _BASE_FAMILY_COMPOSITIONS[spec.family]
    )
    if spec.secondary_family is None or spec.secondary_mix_weight <= _EPS:
        return primary
    secondary = _BASE_FAMILY_COMPOSITIONS[spec.secondary_family]
    return mix_compositions(primary, secondary, spec.secondary_mix_weight)


# === Signed two-channel Paganin solver ===


@dataclass(frozen=True, slots=True)
class TwoChannelOpticalCoeffs:
    """Exact relative attenuation ``B``, phase ``P``, and signed ``(mu_phase, mu_pe)``."""

    beta_ratio: float  # B = mu_ink / mu_papyrus (linear attenuation in papyrus units)
    phase_ratio: float  # P = n_e_ink / n_e_papyrus (electron-density ratio)
    mu_phase_channel: float  # enters acquisition light channel (alpha_ratio_light)
    mu_pe_channel: float  # signed residual (Delta B - Delta P) entering dense channel


def composition_optical_ratios(
    comp: DryMaterialComposition,
    packing_q: float,
    energy_kev: float,
    *,
    alpha_ratio_light: float = 1.03,
    alpha_ratio_dense: float = 0.0,
    alpha_ratio_papyrus: float = 1.03,
) -> TwoChannelOpticalCoeffs:
    """Compute exact NIST XCOM ``(B, P, mu_phase, mu_pe)`` for one composition at ``energy_kev``.

    Solves the exact two-channel linear system ``x + y = B`` and
    ``r_L * x + r_D * y = r_p * P`` with ZERO clipping so signed residuals survive intact.

    Examples:
        >>> spec = InkSubstanceSpec(family=InkFamily.TRACE_METALLIC_CARBON, film_packing_q=0.50)
        >>> c = resolve_substance_composition(spec)
        >>> o54 = composition_optical_ratios(c, 0.50, 54.0)
        >>> o113 = composition_optical_ratios(c, 0.50, 113.0)
        >>> o54.mu_pe_channel > 2.2 * o113.mu_pe_channel > 0.0
        True
    """
    eff_rho = comp.skeletal_rho_g_cm3 * max(float(packing_q), 0.0)
    mu_mass_ink = 0.0
    za_ink = 0.0
    for sym, w in comp.mass_fractions.items():
        rec = NIST_XCOM_ELEMENTS[sym]
        mu_mass_ink += w * element_mu_over_rho_cm2_g(sym, energy_kev)
        za_ink += w * (float(rec.z_atomic) / rec.atomic_weight)

    mu_mass_pap = 0.0
    za_pap = 0.0
    for sym, w in _PAPYRUS_MASS_FRACS.items():
        rec = NIST_XCOM_ELEMENTS[sym]
        mu_mass_pap += w * element_mu_over_rho_cm2_g(sym, energy_kev)
        za_pap += w * (float(rec.z_atomic) / rec.atomic_weight)

    beta_r = (eff_rho * mu_mass_ink) / max(_PAPYRUS_RHO_G_CM3 * mu_mass_pap, _EPS)
    phase_r = (eff_rho * za_ink) / max(_PAPYRUS_RHO_G_CM3 * za_pap, _EPS)
    denom = alpha_ratio_light - alpha_ratio_dense
    assert abs(denom) > _EPS, "alpha_ratio_light and alpha_ratio_dense must be distinct"
    mu_ph = (alpha_ratio_papyrus * phase_r - alpha_ratio_dense * beta_r) / denom
    mu_pe = beta_r - mu_ph
    return TwoChannelOpticalCoeffs(
        beta_ratio=beta_r,
        phase_ratio=phase_r,
        mu_phase_channel=mu_ph,
        mu_pe_channel=mu_pe,
    )


def substance_optical_coeffs(
    spec: InkSubstanceSpec,
    energy_kev: float,
    *,
    alpha_ratio_light: float = 1.03,
    alpha_ratio_dense: float = 0.0,
) -> TwoChannelOpticalCoeffs:
    """Resolve optical two-channel coefficients for ``InkSubstanceSpec`` (including endpoints).

    Handles ``PHASE_ONLY_NEUTRAL`` (exact ``Delta B == 0, Delta P != 0``) and
    ``NEGATIVE_ETCHED`` (zero positive film; contrast arises from acidic papyrus etching).

    Examples:
        >>> p_only = substance_optical_coeffs(
        ...     InkSubstanceSpec(family=InkFamily.PHASE_ONLY_NEUTRAL), 113.0
        ... )
        >>> abs(p_only.beta_ratio) < 1e-12 and p_only.mu_phase_channel > 0.5
        True
        >>> abs(p_only.mu_phase_channel + p_only.mu_pe_channel) < 1e-12
        True
    """
    comp = resolve_substance_composition(spec)
    base = composition_optical_ratios(
        comp,
        spec.film_packing_q,
        energy_kev,
        alpha_ratio_light=alpha_ratio_light,
        alpha_ratio_dense=alpha_ratio_dense,
    )
    match spec.family:
        case InkFamily.NEGATIVE_ETCHED:
            return TwoChannelOpticalCoeffs(0.0, 0.0, 0.0, 0.0)
        case InkFamily.PHASE_ONLY_NEUTRAL:
            # Zero DC absorption (B = 0), nonzero electron-density phase (P != 0) -> x + y = 0!
            mu_ph = base.mu_phase_channel * spec.phase_scale
            return TwoChannelOpticalCoeffs(
                beta_ratio=0.0,
                phase_ratio=base.phase_ratio * spec.phase_scale,
                mu_phase_channel=mu_ph,
                mu_pe_channel=-mu_ph,
            )
        case _:
            mu_ph = base.mu_phase_channel * spec.phase_scale
            mu_pe = base.mu_pe_channel * spec.pe_scale
            return TwoChannelOpticalCoeffs(
                beta_ratio=mu_ph + mu_pe,
                phase_ratio=base.phase_ratio * spec.phase_scale,
                mu_phase_channel=mu_ph,
                mu_pe_channel=mu_pe,
            )
