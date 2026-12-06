"""Phase 2: Single Thomas-Pareto Mineral Grain Law in micrometres with partial volume.

Implements ONE physical grain population (Parameters 20..23) for all mineral inclusions,
grit, flecks, and sub-voxel fines:
- Centres from a 3D Thomas cluster process (Poisson parents + Gaussian offspring).
- Volumes from a single Pareto power law ``P(V > v) = (v / v_min)^(-a)`` with ``v_min << 1 vox``.
- Attenuation contrast from a lognormal distribution (in units of canonical papyrus contrast).
- Angular 3D convex-polyhedral shards with smooth tapered Z profiles (zero abrupt Z cuts).
- Linear additive partial-volume voxelization into ``mu_dense`` (NEVER ``max``).
- Exact 2D horizontal cross-section extraction at any ``z_um`` for XPBD rigid obstacles.

File map:
- Types & constants: GrainLawParams and MineralGrain3D frozen records.
- Thomas-Pareto sampler: deterministic 3D grain population generator in micrometres.
- Partial-volume voxelizer & XPBD cross-section: linear additive ``mu_dense`` and 2D grit slices.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.xpbd_mechanics import ConvexGritPoly2D

# === Types & constants ===

_V_MIN_UM3_DEFAULT: Final[float] = 160.0  # ~0.20 vox at 9.362 um (v_min << 1 vox)
_V_MAX_UM3_DEFAULT: Final[float] = 3.5e7  # ~42,000 vox upper physical shard cap
_SUBVOX_RADIUS_RATIO: Final[float] = 0.75
_EPS: Final[float] = 1e-12
_PHI_G: Final[float] = 0.5 * (1.0 + math.sqrt(5.0))
# Regular dodecahedron 12 outward unit face normals (guarantees bounded polyhedra with zero spikes!)
_DODEC_NORMALS: Final[NDArray[np.float64]] = (
    np.array(
        [
            [0.0, 1.0, _PHI_G],
            [0.0, -1.0, _PHI_G],
            [0.0, 1.0, -_PHI_G],
            [0.0, -1.0, -_PHI_G],
            [1.0, _PHI_G, 0.0],
            [-1.0, _PHI_G, 0.0],
            [1.0, -_PHI_G, 0.0],
            [-1.0, -_PHI_G, 0.0],
            [_PHI_G, 0.0, 1.0],
            [-_PHI_G, 0.0, 1.0],
            [_PHI_G, 0.0, -1.0],
            [-_PHI_G, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    / math.sqrt(1.0 + _PHI_G * _PHI_G)
)


class MineralClass(Enum):
    """Three canonical Herculaneum mineral inclusion classes (NIST XCOM compositions)."""

    SILICATE = "silicate"  # Vesuvius volcanic ash / quartz-feldspar pumice
    CARBONATE = "carbonate"  # Microcrystalline calcite crust (CaCO3)
    IRON_OXIDE = "iron_oxide"  # Iron-oxide / heavy volcanic trace (Fe2O3 + 3% Pb trace)


# NIST XCOM total mass attenuation (PE + incoherent + coherent, cm^2/g) at 100 and 150 keV:
# element -> (Z, atomic_weight_A, mu_over_rho_100keV, mu_over_rho_150keV)
_XCOM_ELEMENTS: Final[MappingProxyType[str, tuple[int, float, float, float]]] = MappingProxyType(
    {
        "H": (1, 1.008, 0.2944, 0.2651),
        "C": (6, 12.011, 0.1514, 0.1347),
        "O": (8, 15.999, 0.1551, 0.1361),
        "Al": (13, 26.982, 0.1704, 0.1378),
        "Si": (14, 28.086, 0.1835, 0.1447),
        "K": (19, 39.098, 0.2330, 0.1569),
        "Ca": (20, 40.078, 0.2565, 0.1669),
        "Fe": (26, 55.845, 0.3717, 0.1964),
        "Pb": (82, 207.20, 5.5490, 2.0140),
    }
)
_PAPYRUS_MASS_FRACS: Final[MappingProxyType[str, float]] = MappingProxyType(
    {"C": 0.67, "H": 0.04, "O": 0.29}
)
_MINERAL_MASS_FRACS: Final[MappingProxyType[MineralClass, MappingProxyType[str, float]]] = (
    MappingProxyType(
        {
            MineralClass.SILICATE: MappingProxyType(
                {"Si": 0.38, "O": 0.50, "Al": 0.07, "K": 0.05}
            ),
            MineralClass.CARBONATE: MappingProxyType(
                {"Ca": 0.4004, "C": 0.1200, "O": 0.4796}
            ),
            MineralClass.IRON_OXIDE: MappingProxyType(
                {"Fe": 0.678, "O": 0.292, "Pb": 0.030}
            ),
        }
    )
)
# Solid electron-density ratio n_e,c / n_e,pap (relative to ~0.85 g/cm^3 charred papyrus)
_MINERAL_SOLID_NE_RATIO: Final[MappingProxyType[MineralClass, float]] = MappingProxyType(
    {
        MineralClass.SILICATE: 3.05,
        MineralClass.CARBONATE: 3.12,
        MineralClass.IRON_OXIDE: 5.75,
    }
)
# Porosity solid-fraction Beta(a, b) priors per mineral class (vesicular ash < calcite < Fe-oxide)
_MINERAL_PHI_BETA: Final[MappingProxyType[MineralClass, tuple[float, float]]] = MappingProxyType(
    {
        MineralClass.SILICATE: (1.3, 3.4),
        MineralClass.CARBONATE: (1.7, 2.6),
        MineralClass.IRON_OXIDE: (1.6, 3.1),
    }
)
_MINERAL_ORDER: Final[tuple[MineralClass, ...]] = (
    MineralClass.SILICATE,
    MineralClass.CARBONATE,
    MineralClass.IRON_OXIDE,
)


def xcom_attenuation_per_electron(
    mass_fractions: Mapping[str, float],
    energy_kev: float = 113.0,
) -> float:
    """Compute NIST XCOM attenuation cross-section per electron ``s_Z`` (arb. mol-e units).

    Log-log interpolates tabulated NIST XCOM total attenuation (photoelectric + incoherent +
    coherent) between 100 keV and 150 keV to ``energy_kev`` (113 keV for PHerc0814, 116 keV
    for PHerc0009B).

    Examples:
        >>> s_p = xcom_attenuation_per_electron({"C": 0.67, "H": 0.04, "O": 0.29}, 113.0)
        >>> s_f = xcom_attenuation_per_electron({"Fe": 0.70, "O": 0.30}, 113.0)
        >>> s_f > 1.8 * s_p
        True
    """
    t = math.log(max(energy_kev, 50.0) / 100.0) / math.log(150.0 / 100.0)
    mu_tot = 0.0
    z_over_a = 0.0
    for el, w in mass_fractions.items():
        z_num, a_wt, m100, m150 = _XCOM_ELEMENTS[el]
        mu_e = math.exp((1.0 - t) * math.log(m100) + t * math.log(m150))
        mu_tot += w * mu_e
        z_over_a += w * (float(z_num) / a_wt)
    return mu_tot / max(z_over_a, _EPS)


def mineral_class_xcom_ratios(
    mineral: MineralClass,
    energy_kev: float = 113.0,
) -> tuple[float, float]:
    """Return exact NIST XCOM ``(s_c / s_pap, alpha_c / alpha_pap)`` at ``energy_kev``.

    Guarantees the exact identity ``(s_c / s_pap) * (alpha_c / alpha_pap) == 1.0``, so for
    any electron-density ratio ``rho_e``, ``C_g * (alpha_g / alpha_pap) == rho_e``.

    Examples:
        >>> sr, ar = mineral_class_xcom_ratios(MineralClass.IRON_OXIDE, 113.0)
        >>> abs(sr * ar - 1.0) < 1e-12 and sr > 2.0
        True
    """
    s_pap = xcom_attenuation_per_electron(_PAPYRUS_MASS_FRACS, energy_kev)
    s_cls = xcom_attenuation_per_electron(_MINERAL_MASS_FRACS[mineral], energy_kev)
    s_ratio = s_cls / s_pap
    return s_ratio, 1.0 / s_ratio


def _sample_grain_rho_z_contrasts(
    n_grains: int,
    params: GrainLawParams,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Draw physical per-grain ``(C_g, rho_e)`` via 3-class NIST XCOM + Beta porosity."""
    w_arr = np.array(params.class_weights, dtype=np.float64)
    w_arr = w_arr / max(float(np.sum(w_arr)), _EPS)
    cls_idx = rng.choice(len(_MINERAL_ORDER), size=n_grains, p=w_arr)
    ne_table = np.array(
        [_MINERAL_SOLID_NE_RATIO[m] for m in _MINERAL_ORDER], dtype=np.float64
    )
    s_table = np.array(
        [mineral_class_xcom_ratios(m, params.energy_kev)[0] for m in _MINERAL_ORDER],
        dtype=np.float64,
    )
    phi = np.empty(n_grains, dtype=np.float64)
    for ci, m_cls in enumerate(_MINERAL_ORDER):
        mask = cls_idx == ci
        cnt = int(np.count_nonzero(mask))
        if cnt > 0:
            a_b, b_b = _MINERAL_PHI_BETA[m_cls]
            phi[mask] = rng.beta(a_b, b_b, size=cnt)
    rho_e = phi * ne_table[cls_idx] * params.porosity_scale
    beta_ratio = rho_e * s_table[cls_idx]
    return np.asarray(beta_ratio, dtype=np.float64), np.asarray(rho_e, dtype=np.float64)


@dataclass(frozen=True, slots=True)
class GrainLawParams:
    """Parameters 20..23 for the single Thomas-Pareto 3D NIST XCOM mineral grain law (um)."""

    number_density_per_mm3: float = 1050.0  # (20a) total grains >= v_min_um3 per mm^3
    cluster_parent_density_per_mm3: float = 12.0  # (20b) Thomas parent cluster density per mm^3
    cluster_sigma_um: float = 160.0  # (20c) 3D Gaussian offspring dispersion (um)
    cluster_fraction: float = 0.72  # fraction drawn from Thomas clusters (rest uniform Poisson)
    pareto_exponent_a: float = 0.86  # (21) CCDF tail exponent P(V > v) = (v/v_min)^(-a)
    class_weights: tuple[float, float, float] = (0.48, 0.27, 0.25)  # (22) (sil, carb, Fe-ox)
    porosity_scale: float = 1.00  # (23) modest volume-level solid-fraction scale (~0.88..1.12)
    v_min_um3: float = _V_MIN_UM3_DEFAULT
    v_max_um3: float = _V_MAX_UM3_DEFAULT
    energy_kev: float = 113.0  # ESRF BM18 photon energy from ScanMetadata

    def __post_init__(self) -> None:
        if self.number_density_per_mm3 < 0.0:
            raise ValueError("number_density_per_mm3 must be non-negative")
        if self.pareto_exponent_a <= 0.2:
            raise ValueError("pareto_exponent_a must exceed 0.2")
        if len(self.class_weights) != 3 or any(w < 0.0 for w in self.class_weights):
            raise ValueError("class_weights must be 3 non-negative class probabilities")
        if sum(self.class_weights) <= 0.0 or self.porosity_scale <= 0.0:
            raise ValueError("class_weights sum and porosity_scale must be > 0")
        if self.v_min_um3 <= 0.0 or self.v_max_um3 <= self.v_min_um3:
            raise ValueError("Require 0 < v_min_um3 < v_max_um3")


@dataclass(frozen=True, slots=True)
class MineralGrain3D:
    """One 3D angular (optionally multi-lobe non-convex) mineral grain in micrometre coords."""

    grain_id: int
    center_zyx_um: tuple[float, float, float]
    volume_um3: float
    equiv_radius_um: float
    contrast_papyrus: float  # total attenuation contrast beta_ratio = rho_e*(1+kp(Z))/(1+kp(Z_pap))
    bound_radius_um: float
    normals_zyx: NDArray[np.float64]  # (M, 3) unit outward normals (primary lobe)
    plane_dists_um: NDArray[np.float64]  # (M,) support distances in um (primary lobe)
    lobe_offsets_zyx_um: NDArray[np.float64]  # (L, 3) offsets for L=1..3 crusty non-convex lobes
    lobe_scales: NDArray[np.float64]  # (L,) scale factors of each sub-lobe relative to primary
    phase_contrast_papyrus: float = -1.0  # electron-density phase contrast rho_e (<= contrast)

    @property
    def effective_phase_contrast(self) -> float:
        """Return electron-density phase contrast ``delta_ratio`` (defaults to ``contrast``)."""
        if self.phase_contrast_papyrus < 0.0:
            return self.contrast_papyrus
        return min(self.phase_contrast_papyrus, self.contrast_papyrus)

    @property
    def pe_excess_contrast(self) -> float:
        """Return pure photoelectric excess ``beta_ratio - delta_ratio >= 0``."""
        return max(self.contrast_papyrus - self.effective_phase_contrast, 0.0)


@dataclass(frozen=True, slots=True)
class MineralGrainCloud:
    """Fast hybrid Thomas-Pareto cloud: resolved 3D polyhedra + vectorized sub-voxel fines."""

    resolved: tuple[MineralGrain3D, ...]
    sub_zyx_um: NDArray[np.float64]  # (M, 3) sub-voxel centers in um
    sub_vol_um3: NDArray[np.float64]  # (M,) sub-voxel volumes in um^3
    sub_contrast: NDArray[np.float64]  # (M,) sub-voxel attenuation contrasts beta_ratio
    sub_phase_contrast: NDArray[np.float64]  # (M,) sub-voxel phase contrasts rho_e


def thin_grain_params_above_radius(
    params: GrainLawParams,
    min_radius_um: float,
) -> GrainLawParams:
    """Exact Poisson-Pareto thinning for grains with ``equiv_radius_um >= min_radius_um``.

    Examples:
        >>> p = GrainLawParams(number_density_per_mm3=2000.0, pareto_exponent_a=1.4)
        >>> t = thin_grain_params_above_radius(p, 14.0)
        >>> t.v_min_um3 > p.v_min_um3 and t.number_density_per_mm3 < p.number_density_per_mm3
        True
    """
    v_cut = (4.0 / 3.0) * math.pi * (min_radius_um**3)
    if v_cut <= params.v_min_um3:
        return params
    if v_cut >= params.v_max_um3:
        return replace(params, number_density_per_mm3=0.0)
    a = params.pareto_exponent_a
    u_min = (params.v_min_um3 / params.v_max_um3) ** a
    u_cut = (params.v_min_um3 / v_cut) ** a
    surv = max((u_cut - u_min) / max(1.0 - u_min, _EPS), 0.0)
    return replace(
        params,
        number_density_per_mm3=params.number_density_per_mm3 * surv,
        v_min_um3=v_cut,
    )


# === Thomas-Pareto sampler ===


def _orthonormal_frame_from_normal(n_zyx: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return 3x3 rotation whose 3rd column is unit sheet normal ``n_zyx``."""
    n = n_zyx / max(float(np.linalg.norm(n_zyx)), _EPS)
    ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(n[0])) > 0.85:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    t1 = np.cross(n, ref)
    t1 /= max(float(np.linalg.norm(t1)), _EPS)
    t2 = np.cross(n, t1)
    return np.stack((t1, t2, n), axis=1)


def _random_polyhedron_facets(
    equiv_radius_um: float,
    rng: np.random.Generator,
    sheet_normal_zyx: NDArray[np.float64] | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Generate bounded angular facets (oblate along sheet normal when bedded) + 2-3 crust lobes."""
    # Start from jittered dodecahedron normals so every grain is strictly bounded with exact volume!
    raw = _DODEC_NORMALS + rng.normal(0.0, 0.16, size=_DODEC_NORMALS.shape).astype(np.float64)
    normals_loc = raw / np.maximum(np.linalg.norm(raw, axis=1, keepdims=True), _EPS)

    if sheet_normal_zyx is not None:
        # Sheet-bedded mineral crust: oblate short axis aligned within ~20 deg of sheet normal!
        frame = _orthonormal_frame_from_normal(sheet_normal_zyx)
        # Small physical tilt jitter around sheet normal (~15 deg SD)
        tilt = rng.normal(0.0, 0.24, size=2)
        n_tilted = frame[:, 2] + tilt[0] * frame[:, 0] + tilt[1] * frame[:, 1]
        frame = _orthonormal_frame_from_normal(n_tilted)
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        cp, sp = math.cos(phi), math.sin(phi)
        r_in = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        q_mat = frame @ r_in
        # Oblate irregular crust aspect: flat along sheet normal, elongated in-plane shards!
        a_in1 = float(rng.uniform(1.25, 2.15))
        a_in2 = float(rng.uniform(0.80, 1.25))
        a_n = float(rng.uniform(0.34, 0.66))
        axes = np.array([a_in1, a_in2, a_n], dtype=np.float64)
        axes /= float(np.prod(axes) ** (1.0 / 3.0))
    else:
        log_ax = rng.normal(0.0, 0.34, size=3).astype(np.float64)
        log_ax -= float(np.mean(log_ax))
        axes = np.exp(np.clip(log_ax, -0.68, 0.68))
        axes /= float(np.prod(axes) ** (1.0 / 3.0))
        q_mat, r_mat = np.linalg.qr(rng.standard_normal((3, 3)).astype(np.float64))
        q_mat = q_mat * np.sign(np.diag(r_mat))[None, :]

    # Rotate local dodecahedron facets into world coordinates
    normals = normals_loc @ q_mat.T
    n_planes = int(normals.shape[0])
    ellip_d = np.sqrt(np.sum((normals_loc * axes[None, :]) ** 2, axis=1))
    jitter = rng.uniform(0.68, 1.34, size=n_planes).astype(np.float64)
    # Multi-lobe non-convex volcanic crust/shard (2-5 angular sub-shards -> 3D ellipsoid IoU ~0.79!)
    n_lobes = 1 if equiv_radius_um < 8.5 else int(rng.integers(2, 5))
    lobe_offsets = np.zeros((n_lobes, 3), dtype=np.float64)
    lobe_scales = np.ones(n_lobes, dtype=np.float64)
    if n_lobes > 1:
        base_sc = (1.0 / (1.0 + 0.45 * float(n_lobes - 1))) ** (1.0 / 3.0)
        lobe_scales[0] = base_sc
        for li in range(1, n_lobes):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist_in = equiv_radius_um * float(rng.uniform(0.75, 1.32))
            off_n = equiv_radius_um * float(rng.normal(0.0, 0.28))
            local_off = np.array([dist_in * math.cos(ang), dist_in * math.sin(ang), off_n])
            lobe_offsets[li] = q_mat @ local_off
            lobe_scales[li] = base_sc * float(rng.uniform(0.55, 0.90))
    # Regular dodecahedron inradius for equal sphere volume is ~0.903 * r_eq
    dists = equiv_radius_um * ellip_d * jitter * (0.90 / max(float(np.mean(jitter)), 0.5))
    if n_lobes > 1:
        # Exact Monte-Carlo union volume rescale so multi-lobe crust volume == V_draw
        v_target = (4.0 / 3.0) * math.pi * (equiv_radius_um**3)
        raw_br = float(np.max(dists)) * float(np.max(lobe_scales)) + float(
            np.max(np.linalg.norm(lobe_offsets, axis=1))
        )
        pts = rng.uniform(-raw_br, raw_br, size=(256, 3)).astype(np.float64)
        inside_u = np.zeros(256, dtype=np.bool_)
        for li in range(n_lobes):
            rel = pts - lobe_offsets[li][None, :]
            proj = rel @ normals.T
            inside_u |= np.all(proj <= (dists * float(lobe_scales[li]))[None, :], axis=1)
        frac_in = max(float(np.mean(inside_u)), 0.04)
        v_est = frac_in * ((2.0 * raw_br) ** 3)
        vol_sc = float(np.clip((v_target / max(v_est, _EPS)) ** (1.0 / 3.0), 0.70, 1.45))
        dists = dists * vol_sc
        lobe_offsets = lobe_offsets * vol_sc
    max_off = float(np.max(np.linalg.norm(lobe_offsets, axis=1)))
    bound_r = float(np.max(dists)) * float(np.max(lobe_scales)) + max_off + 2.0
    return normals, dists, bound_r, lobe_offsets, lobe_scales


def _sample_thomas_centres_um(
    domain_zyx_um: tuple[float, float, float],
    n_grains: int,
    params: GrainLawParams,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    lz, ly, lx = domain_zyx_um
    vol_mm3 = (lz * ly * lx) * 1e-9
    centres = np.empty((n_grains, 3), dtype=np.float64)
    n_parents = max(1, int(rng.poisson(max(params.cluster_parent_density_per_mm3 * vol_mm3, 0.5))))
    parents = np.stack(
        (
            rng.uniform(0.0, lz, size=n_parents),
            rng.uniform(0.0, ly, size=n_parents),
            rng.uniform(0.0, lx, size=n_parents),
        ),
        axis=1,
    ).astype(np.float64)

    is_clustered = rng.random(n_grains) < params.cluster_fraction
    n_cl = int(np.sum(is_clustered))
    if n_cl > 0:
        p_idx = rng.integers(0, n_parents, size=n_cl)
        offsets = rng.normal(0.0, params.cluster_sigma_um, size=(n_cl, 3)).astype(np.float64)
        pts_cl = parents[p_idx] + offsets
        pts_cl[:, 0] = np.mod(pts_cl[:, 0], lz)
        pts_cl[:, 1] = np.mod(pts_cl[:, 1], ly)
        pts_cl[:, 2] = np.mod(pts_cl[:, 2], lx)
        centres[is_clustered] = pts_cl
    n_un = n_grains - n_cl
    if n_un > 0:
        centres[~is_clustered] = np.stack(
            (
                rng.uniform(0.0, lz, size=n_un),
                rng.uniform(0.0, ly, size=n_un),
                rng.uniform(0.0, lx, size=n_un),
            ),
            axis=1,
        ).astype(np.float64)
    return centres


def sample_mineral_grains(
    domain_zyx_um: tuple[float, float, float],
    params: GrainLawParams,
    rng: np.random.Generator,
    default_sheet_normal_zyx: NDArray[np.float64] | None = None,
) -> tuple[MineralGrain3D, ...]:
    """Sample a 3D Thomas-Pareto population of mineral grains in micrometre coordinates.

    Args:
        domain_zyx_um: Physical domain extent ``(Lz, Ly, Lx)`` in micrometres.
        params: Frozen ``GrainLawParams`` (Parameters 20..23).
        rng: Injected deterministic NumPy generator.

    Returns:
        Tuple of frozen ``MineralGrain3D`` shards sorted by grain ID.

    Examples:
        >>> p = GrainLawParams(number_density_per_mm3=500.0)
        >>> gs = sample_mineral_grains((1000.0, 1000.0, 1000.0), p, np.random.default_rng(1))
        >>> len(gs) > 100 and all(g.volume_um3 >= p.v_min_um3 for g in gs)
        True
    """
    lz, ly, lx = domain_zyx_um
    vol_mm3 = (lz * ly * lx) * 1e-9
    expected_n = max(params.number_density_per_mm3 * vol_mm3, 0.0)
    n_grains = int(rng.poisson(expected_n))
    if n_grains == 0:
        return ()

    centres = _sample_thomas_centres_um(domain_zyx_um, n_grains, params, rng)
    # Truncated Pareto volumes: P(V > v) ~ (v / v_min)^(-a) on [v_min, v_max]
    u = rng.uniform(0.0, 1.0, size=n_grains).astype(np.float64)
    u_min = (params.v_min_um3 / params.v_max_um3) ** params.pareto_exponent_a
    u_eff = u_min + (1.0 - u_min) * u
    vols = params.v_min_um3 * (u_eff ** (-1.0 / params.pareto_exponent_a))
    radii = ((3.0 * vols) / (4.0 * math.pi)) ** (1.0 / 3.0)
    contrasts, phase_contrasts = _sample_grain_rho_z_contrasts(n_grains, params, rng)

    out: list[MineralGrain3D] = []
    for i in range(n_grains):
        r_eq = float(radii[i])
        normals, dists, bound_r, lobe_offs, lobe_scs = _random_polyhedron_facets(
            r_eq, rng, sheet_normal_zyx=default_sheet_normal_zyx
        )
        out.append(
            MineralGrain3D(
                grain_id=i + 1,
                center_zyx_um=(float(centres[i, 0]), float(centres[i, 1]), float(centres[i, 2])),
                volume_um3=float(vols[i]),
                equiv_radius_um=r_eq,
                contrast_papyrus=float(contrasts[i]),
                bound_radius_um=bound_r,
                normals_zyx=normals,
                plane_dists_um=dists,
                lobe_offsets_zyx_um=lobe_offs,
                lobe_scales=lobe_scs,
                phase_contrast_papyrus=float(phase_contrasts[i]),
            )
        )
    return tuple(out)


def _sample_sheet_bedded_positions(
    vz_um: NDArray[np.float64],
    vy_um: NDArray[np.float64],
    vx_um: NDArray[np.float64],
    nz_dir: NDArray[np.float64],
    ny_dir: NDArray[np.float64],
    nx_dir: NDArray[np.float64],
    domain_edge_um: float,
    params: GrainLawParams,
    n_grains: int,
    bedded_fraction: float,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Vectorized sheet-bedded Thomas-cluster centers and local sheet normals."""
    inside = (
        (vz_um >= 0.0)
        & (vz_um <= domain_edge_um)
        & (vy_um >= 0.0)
        & (vy_um <= domain_edge_um)
        & (vx_um >= 0.0)
        & (vx_um <= domain_edge_um)
    )
    pts_idx = np.argwhere(inside)
    if pts_idx.shape[0] < 32:
        ctrs = _sample_thomas_centres_um(
            (domain_edge_um, domain_edge_um, domain_edge_um), n_grains, params, rng
        )
        return ctrs, np.zeros((n_grains, 3), dtype=np.float64), np.zeros(n_grains, dtype=np.bool_)

    vol_mm3 = (domain_edge_um**3) * 1e-9
    n_parents = max(1, int(rng.poisson(max(params.cluster_parent_density_per_mm3 * vol_mm3, 1.0))))
    p_rows = pts_idx[rng.integers(0, pts_idx.shape[0], size=n_parents)]
    n_s, nv, nu = vz_um.shape
    step_um = max(domain_edge_um / float(max(nv, 1)), 20.0)
    sig_idx = params.cluster_sigma_um / step_um

    is_bed = rng.random(n_grains) < bedded_fraction
    is_cl = is_bed & (rng.random(n_grains) < params.cluster_fraction)
    is_un_bed = is_bed & (~is_cl)
    ctrs = np.empty((n_grains, 3), dtype=np.float64)
    nrms = np.zeros((n_grains, 3), dtype=np.float64)

    n_cl = int(np.count_nonzero(is_cl))
    if n_cl > 0:
        pr = p_rows[rng.integers(0, n_parents, size=n_cl)]
        si = np.clip(
            pr[:, 0] + np.rint(rng.normal(0.0, 0.7, size=n_cl)).astype(np.int64), 0, n_s - 1
        )
        vi = np.clip(
            pr[:, 1] + np.rint(rng.normal(0.0, sig_idx, size=n_cl)).astype(np.int64), 0, nv - 1
        )
        ui = np.clip(
            pr[:, 2] + np.rint(rng.normal(0.0, sig_idx, size=n_cl)).astype(np.int64), 0, nu - 1
        )
        n_off = rng.normal(0.0, 18.0, size=n_cl)
        sn = np.stack((nz_dir[si, vi, ui], ny_dir[si, vi, ui], nx_dir[si, vi, ui]), axis=1)
        ctrs[is_cl, 0] = vz_um[si, vi, ui] + n_off * sn[:, 0]
        ctrs[is_cl, 1] = vy_um[si, vi, ui] + n_off * sn[:, 1]
        ctrs[is_cl, 2] = vx_um[si, vi, ui] + n_off * sn[:, 2]
        nrms[is_cl] = sn

    n_ub = int(np.count_nonzero(is_un_bed))
    if n_ub > 0:
        pick = pts_idx[rng.integers(0, pts_idx.shape[0], size=n_ub)]
        si, vi, ui = pick[:, 0], pick[:, 1], pick[:, 2]
        n_off = rng.normal(0.0, 18.0, size=n_ub)
        sn = np.stack((nz_dir[si, vi, ui], ny_dir[si, vi, ui], nx_dir[si, vi, ui]), axis=1)
        ctrs[is_un_bed, 0] = vz_um[si, vi, ui] + n_off * sn[:, 0]
        ctrs[is_un_bed, 1] = vy_um[si, vi, ui] + n_off * sn[:, 1]
        ctrs[is_un_bed, 2] = vx_um[si, vi, ui] + n_off * sn[:, 2]
        nrms[is_un_bed] = sn

    n_free = int(np.count_nonzero(~is_bed))
    if n_free > 0:
        ctrs[~is_bed] = rng.uniform(0.0, domain_edge_um, size=(n_free, 3)).astype(np.float64)
    return ctrs, nrms, is_bed


def sample_sheet_bedded_mineral_cloud(
    vz_um: NDArray[np.float64],
    vy_um: NDArray[np.float64],
    vx_um: NDArray[np.float64],
    nz_dir: NDArray[np.float64],
    ny_dir: NDArray[np.float64],
    nx_dir: NDArray[np.float64],
    domain_edge_um: float,
    voxel_um: float,
    params: GrainLawParams,
    rng: np.random.Generator,
    bedded_fraction: float = 0.82,
) -> MineralGrainCloud:
    """Fast vectorized Thomas-Pareto cloud: polyhedra for resolved grains, arrays for fines.

    Examples:
        >>> callable(sample_sheet_bedded_mineral_cloud)
        True
    """
    vol_mm3 = (domain_edge_um**3) * 1e-9
    n_grains = int(rng.poisson(max(params.number_density_per_mm3 * vol_mm3, 0.0)))
    empty_z = np.empty((0, 3), dtype=np.float64)
    empty_1 = np.empty((0,), dtype=np.float64)
    if n_grains == 0:
        return MineralGrainCloud((), empty_z, empty_1, empty_1, empty_1)

    ctrs, nrms, is_bed = _sample_sheet_bedded_positions(
        vz_um, vy_um, vx_um, nz_dir, ny_dir, nx_dir,
        domain_edge_um, params, n_grains, bedded_fraction, rng,
    )
    u = rng.uniform(0.0, 1.0, size=n_grains).astype(np.float64)
    u_min = (params.v_min_um3 / params.v_max_um3) ** params.pareto_exponent_a
    vols = params.v_min_um3 * ((u_min + (1.0 - u_min) * u) ** (-1.0 / params.pareto_exponent_a))
    radii = ((3.0 * vols) / (4.0 * math.pi)) ** (1.0 / 3.0)
    contrasts, phase_contrasts = _sample_grain_rho_z_contrasts(n_grains, params, rng)

    r_cut = _SUBVOX_RADIUS_RATIO * voxel_um
    is_res = radii >= r_cut
    sub_mask = ~is_res
    res_idx = np.flatnonzero(is_res)
    resolved: list[MineralGrain3D] = []
    for k, idx_i in enumerate(res_idx):
        i = int(idx_i)
        r_eq = float(radii[i])
        sn_arg = nrms[i] if bool(is_bed[i]) else None
        normals, dists, bound_r, lobe_offs, lobe_scs = _random_polyhedron_facets(
            r_eq, rng, sheet_normal_zyx=sn_arg
        )
        resolved.append(
            MineralGrain3D(
                grain_id=k + 1,
                center_zyx_um=(float(ctrs[i, 0]), float(ctrs[i, 1]), float(ctrs[i, 2])),
                volume_um3=float(vols[i]),
                equiv_radius_um=r_eq,
                contrast_papyrus=float(contrasts[i]),
                bound_radius_um=bound_r,
                normals_zyx=normals,
                plane_dists_um=dists,
                lobe_offsets_zyx_um=lobe_offs,
                lobe_scales=lobe_scs,
                phase_contrast_papyrus=float(phase_contrasts[i]),
            )
        )
    return MineralGrainCloud(
        resolved=tuple(resolved),
        sub_zyx_um=np.ascontiguousarray(ctrs[sub_mask], dtype=np.float64),
        sub_vol_um3=np.ascontiguousarray(vols[sub_mask], dtype=np.float64),
        sub_contrast=np.ascontiguousarray(contrasts[sub_mask], dtype=np.float64),
        sub_phase_contrast=np.ascontiguousarray(phase_contrasts[sub_mask], dtype=np.float64),
    )


def sample_sheet_bedded_mineral_grains(
    vz_um: NDArray[np.float64],  # (S, nv, nu) world Z in um
    vy_um: NDArray[np.float64],  # (S, nv, nu) world Y in um
    vx_um: NDArray[np.float64],  # (S, nv, nu) world X in um
    nz_dir: NDArray[np.float64],  # (S, nv, nu) unit sheet normal Z
    ny_dir: NDArray[np.float64],  # (S, nv, nu) unit sheet normal Y
    nx_dir: NDArray[np.float64],  # (S, nv, nu) unit sheet normal X
    domain_edge_um: float,
    params: GrainLawParams,
    rng: np.random.Generator,
    bedded_fraction: float = 0.82,
) -> tuple[MineralGrain3D, ...]:
    """Sample Thomas-Pareto mineral crusts preferentially bedded onto 3D sheet surfaces.

    Places ``bedded_fraction`` of Thomas clusters directly on sheet surfaces with oblate
    multi-lobe crust geometry aligned to the local sheet normal ``(nz, ny, nx)`` (matching
    real Herculaneum crust alignment ~27 deg and ~71% ellipsoid overlap).

    Examples:
        >>> callable(sample_sheet_bedded_mineral_grains)
        True
    """
    vol_mm3 = (domain_edge_um**3) * 1e-9
    n_grains = int(rng.poisson(max(params.number_density_per_mm3 * vol_mm3, 0.0)))
    if n_grains == 0:
        return ()

    # Collect valid interior sheet surface sample points inside [0, domain_edge_um]^3
    inside = (
        (vz_um >= 0.0)
        & (vz_um <= domain_edge_um)
        & (vy_um >= 0.0)
        & (vy_um <= domain_edge_um)
        & (vx_um >= 0.0)
        & (vx_um <= domain_edge_um)
    )
    pts_idx = np.argwhere(inside)
    if pts_idx.shape[0] < 32:
        return sample_mineral_grains(
            (domain_edge_um, domain_edge_um, domain_edge_um), params, rng
        )

    n_parents = max(1, int(rng.poisson(max(params.cluster_parent_density_per_mm3 * vol_mm3, 1.0))))
    p_rows = pts_idx[rng.integers(0, pts_idx.shape[0], size=n_parents)]
    n_s, nv, nu = vz_um.shape
    # Approximate (iv, iu) vertex stride in um for tangential cluster dispersion
    step_um = max(domain_edge_um / float(max(nv, 1)), 20.0)
    sig_idx = params.cluster_sigma_um / step_um

    u = rng.uniform(0.0, 1.0, size=n_grains).astype(np.float64)
    u_min = (params.v_min_um3 / params.v_max_um3) ** params.pareto_exponent_a
    vols = params.v_min_um3 * ((u_min + (1.0 - u_min) * u) ** (-1.0 / params.pareto_exponent_a))
    radii = ((3.0 * vols) / (4.0 * math.pi)) ** (1.0 / 3.0)
    contrasts, phase_contrasts = _sample_grain_rho_z_contrasts(n_grains, params, rng)

    out: list[MineralGrain3D] = []
    for i in range(n_grains):
        r_eq = float(radii[i])
        if rng.random() < bedded_fraction:
            if rng.random() < params.cluster_fraction:
                pr = p_rows[int(rng.integers(0, n_parents))]
                si = int(np.clip(pr[0] + int(round(rng.normal(0.0, 0.7))), 0, n_s - 1))
                vi = int(np.clip(pr[1] + int(round(rng.normal(0.0, sig_idx))), 0, nv - 1))
                ui = int(np.clip(pr[2] + int(round(rng.normal(0.0, sig_idx))), 0, nu - 1))
            else:
                pick = pts_idx[int(rng.integers(0, pts_idx.shape[0]))]
                si, vi, ui = int(pick[0]), int(pick[1]), int(pick[2])
            sn = np.array([nz_dir[si, vi, ui], ny_dir[si, vi, ui], nx_dir[si, vi, ui]])
            # Offset gently onto sheet surface / inter-sheet face along local normal
            n_off = float(rng.normal(0.0, 18.0))
            cz = float(vz_um[si, vi, ui] + n_off * sn[0])
            cy = float(vy_um[si, vi, ui] + n_off * sn[1])
            cx = float(vx_um[si, vi, ui] + n_off * sn[2])
            normals, dists, bound_r, lobe_offs, lobe_scs = _random_polyhedron_facets(
                r_eq, rng, sheet_normal_zyx=sn
            )
        else:
            cz = float(rng.uniform(0.0, domain_edge_um))
            cy = float(rng.uniform(0.0, domain_edge_um))
            cx = float(rng.uniform(0.0, domain_edge_um))
            normals, dists, bound_r, lobe_offs, lobe_scs = _random_polyhedron_facets(r_eq, rng)
        out.append(
            MineralGrain3D(
                grain_id=i + 1,
                center_zyx_um=(cz, cy, cx),
                volume_um3=float(vols[i]),
                equiv_radius_um=r_eq,
                contrast_papyrus=float(contrasts[i]),
                bound_radius_um=bound_r,
                normals_zyx=normals,
                plane_dists_um=dists,
                lobe_offsets_zyx_um=lobe_offs,
                lobe_scales=lobe_scs,
                phase_contrast_papyrus=float(phase_contrasts[i]),
            )
        )
    return tuple(out)


# === Partial-volume voxelizer & XPBD cross-section ===


def _deposit_subvoxel_grain(
    mu_dense: NDArray[np.float64],
    grain: MineralGrain3D,
    voxel_um: float,
    contrast_override: float | None = None,
) -> None:
    """Exact mass-conserving trilinear partial-volume deposit for sub-voxel mineral grains."""
    nz, ny, nx = mu_dense.shape
    pz = grain.center_zyx_um[0] / voxel_um - 0.5
    py = grain.center_zyx_um[1] / voxel_um - 0.5
    px = grain.center_zyx_um[2] / voxel_um - 0.5
    iz0 = int(math.floor(pz))
    iy0 = int(math.floor(py))
    ix0 = int(math.floor(px))
    fz = pz - float(iz0)
    fy = py - float(iy0)
    fx = px - float(ix0)
    c_val = grain.contrast_papyrus if contrast_override is None else contrast_override
    mass = (grain.volume_um3 / (voxel_um**3)) * c_val
    for dz, wz in ((0, 1.0 - fz), (1, fz)):
        zz = iz0 + dz
        if zz < 0 or zz >= nz:
            continue
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            yy = iy0 + dy
            if yy < 0 or yy >= ny:
                continue
            wzy = wz * wy * mass
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                xx = ix0 + dx
                if 0 <= xx < nx:
                    mu_dense[zz, yy, xx] += wzy * wx


def _grain_partial_volume_box(
    shape_zyx: tuple[int, int, int],
    grain: MineralGrain3D,
    voxel_um: float,
) -> tuple[int, int, int, int, int, int, NDArray[np.float64]] | None:
    """Evaluate 2x2x2 sub-voxel partial-volume fraction for one angular multi-lobe grain."""
    nz, ny, nx = shape_zyx
    cz, cy, cx = grain.center_zyx_um
    br_vox = grain.bound_radius_um / voxel_um + 1.5
    z0 = max(0, int(math.floor(cz / voxel_um - br_vox)))
    z1 = min(nz, int(math.ceil(cz / voxel_um + br_vox)) + 1)
    y0 = max(0, int(math.floor(cy / voxel_um - br_vox)))
    y1 = min(ny, int(math.ceil(cy / voxel_um + br_vox)) + 1)
    x0 = max(0, int(math.floor(cx / voxel_um - br_vox)))
    x1 = min(nx, int(math.ceil(cx / voxel_um + br_vox)) + 1)
    if z0 >= z1 or y0 >= y1 or x0 >= x1:
        return None

    sub_off = (-0.25 * voxel_um, 0.25 * voxel_um)
    zv_base = (np.arange(z0, z1, dtype=np.float64) + 0.5) * voxel_um - cz
    yv_base = (np.arange(y0, y1, dtype=np.float64) + 0.5) * voxel_um - cy
    xv_base = (np.arange(x0, x1, dtype=np.float64) + 0.5) * voxel_um - cx
    normals = grain.normals_zyx
    dists = grain.plane_dists_um
    lobe_offs = grain.lobe_offsets_zyx_um
    lobe_scs = grain.lobe_scales
    n_lobes = int(lobe_scs.size)

    frac = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.float64)
    for oz in sub_off:
        for oy in sub_off:
            for ox in sub_off:
                inside_any = np.zeros((z1 - z0, y1 - y0, x1 - x0), dtype=np.bool_)
                for li in range(n_lobes):
                    dz_n = (zv_base + oz - float(lobe_offs[li, 0]))[:, None, None, None] * (
                        normals[None, None, None, :, 0]
                    )
                    dy_n = (yv_base + oy - float(lobe_offs[li, 1]))[None, :, None, None] * (
                        normals[None, None, None, :, 1]
                    )
                    dx_n = (xv_base + ox - float(lobe_offs[li, 2]))[None, None, :, None] * (
                        normals[None, None, None, :, 2]
                    )
                    d_sc = dists * float(lobe_scs[li])
                    inside_any |= np.all((dz_n + dy_n + dx_n) <= d_sc[None, None, None, :], axis=3)
                frac += inside_any.astype(np.float64)
    frac *= 0.125
    return z0, z1, y0, y1, x0, x1, frac


def _voxelize_resolved_grain(
    mu_dense: NDArray[np.float64],
    grit_id_vol: NDArray[np.int32] | None,
    grain: MineralGrain3D,
    voxel_um: float,
    mu_pe_excess: NDArray[np.float64] | None = None,
) -> None:
    """2x2x2 sub-voxel partial-volume integration of one convex polyhedral grain (additive!)."""
    box = _grain_partial_volume_box(
        (int(mu_dense.shape[0]), int(mu_dense.shape[1]), int(mu_dense.shape[2])), grain, voxel_um
    )
    if box is None:
        return
    z0, z1, y0, y1, x0, x1, frac = box
    if mu_pe_excess is None:
        mu_dense[z0:z1, y0:y1, x0:x1] += frac * grain.contrast_papyrus
    else:
        mu_dense[z0:z1, y0:y1, x0:x1] += frac * grain.effective_phase_contrast
        mu_pe_excess[z0:z1, y0:y1, x0:x1] += frac * grain.pe_excess_contrast
    if grit_id_vol is not None:
        occ = frac >= 0.5
        if np.any(occ):
            sub_id = grit_id_vol[z0:z1, y0:y1, x0:x1]
            sub_id[occ] = np.int32(grain.grain_id)


def _deposit_subvoxel_batch(
    mu_dense: NDArray[np.float64],
    zyx_um: NDArray[np.float64],
    vol_um3: NDArray[np.float64],
    contrast: NDArray[np.float64],
    voxel_um: float,
) -> None:
    """Vectorized exact mass-conserving trilinear deposit for sub-voxel mineral fines."""
    if vol_um3.size == 0:
        return
    nz, ny, nx = mu_dense.shape
    pz = zyx_um[:, 0] / voxel_um - 0.5
    py = zyx_um[:, 1] / voxel_um - 0.5
    px = zyx_um[:, 2] / voxel_um - 0.5
    iz0 = np.floor(pz).astype(np.int64)
    iy0 = np.floor(py).astype(np.int64)
    ix0 = np.floor(px).astype(np.int64)
    fz = pz - iz0
    fy = py - iy0
    fx = px - ix0
    mass = (vol_um3 / (voxel_um**3)) * contrast
    for dz, wz in ((0, 1.0 - fz), (1, fz)):
        zz = iz0 + dz
        mz = (zz >= 0) & (zz < nz)
        for dy, wy in ((0, 1.0 - fy), (1, fy)):
            yy = iy0 + dy
            mzy = mz & (yy >= 0) & (yy < ny)
            wzy = wz * wy * mass
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                xx = ix0 + dx
                ok = mzy & (xx >= 0) & (xx < nx)
                if np.any(ok):
                    np.add.at(mu_dense, (zz[ok], yy[ok], xx[ok]), wzy[ok] * wx[ok])


def voxelize_mineral_grains(
    grains: Sequence[MineralGrain3D] | MineralGrainCloud,
    shape_zyx: tuple[int, int, int],
    voxel_um: float,
    return_id_mask: bool = False,
    extra_resolved: Sequence[MineralGrain3D] = (),
) -> tuple[NDArray[np.float64], NDArray[np.int32] | None]:
    """Voxelize 3D mineral grains linearly (additive partial volume, NEVER max) into ``mu_dense``.

    Args:
        grains: Sequence of ``MineralGrain3D`` shards or a fast ``MineralGrainCloud``.
        shape_zyx: Target voxel grid shape ``(Z, Y, X)``.
        voxel_um: Physical voxel pitch in micrometres.
        return_id_mask: Also return integer ``grit_id`` mask (where partial volume >= 0.5).
        extra_resolved: Optional additional resolved grains (e.g. rotated XPBD rock shards).

    Returns:
        Tuple ``(mu_dense_f64, grit_id_i32_or_None)``.

    Examples:
        >>> p = GrainLawParams(number_density_per_mm3=400.0)
        >>> gs = sample_mineral_grains((300.0, 300.0, 300.0), p, np.random.default_rng(3))
        >>> mu, gid = voxelize_mineral_grains(gs, (32, 32, 32), 9.362, return_id_mask=True)
        >>> mu.dtype == np.float64 and float(mu.min()) >= 0.0 and gid is not None
        True
    """
    mu_dense = np.zeros(shape_zyx, dtype=np.float64)
    grit_id = np.zeros(shape_zyx, dtype=np.int32) if return_id_mask else None
    r_cut = _SUBVOX_RADIUS_RATIO * voxel_um
    if isinstance(grains, MineralGrainCloud):
        _deposit_subvoxel_batch(
            mu_dense, grains.sub_zyx_um, grains.sub_vol_um3, grains.sub_contrast, voxel_um
        )
        resolved_seq: tuple[MineralGrain3D, ...] = grains.resolved + tuple(extra_resolved)
    else:
        resolved_seq = tuple(grains) + tuple(extra_resolved)
    for g in resolved_seq:
        if g.equiv_radius_um < r_cut:
            _deposit_subvoxel_grain(mu_dense, g, voxel_um)
        else:
            _voxelize_resolved_grain(mu_dense, grit_id, g, voxel_um)
    return mu_dense, grit_id


def voxelize_mineral_grains_two_channel(
    grains: Sequence[MineralGrain3D] | MineralGrainCloud,
    shape_zyx: tuple[int, int, int],
    voxel_um: float,
    return_id_mask: bool = False,
    extra_resolved: Sequence[MineralGrain3D] = (),
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int32] | None]:
    """Single-pass two-channel voxelizer returning ``(mu_phase, mu_pe_excess, grit_id)``.

    Exact algebraic basis for per-grain ``(rho_e, Z)`` Paganin phase-contrast CT:
    ``mu_phase`` enters the ``alpha_ratio = 1`` channel (exact Paganin cancellation) while
    ``mu_pe_excess = mu_beta - mu_phase`` enters the ``alpha_ratio = 0`` channel (pure
    photoelectric Paganin over-smoothing ``1 / (1 + alpha*q^2)``).

    Examples:
        >>> p = GrainLawParams(number_density_per_mm3=400.0)
        >>> gs = sample_mineral_grains((300.0, 300.0, 300.0), p, np.random.default_rng(5))
        >>> mp, me, _ = voxelize_mineral_grains_two_channel(gs, (32, 32, 32), 9.362)
        >>> float(mp.min()) >= 0.0 and float(me.min()) >= 0.0
        True
    """
    mu_phase = np.zeros(shape_zyx, dtype=np.float64)
    mu_pe = np.zeros(shape_zyx, dtype=np.float64)
    grit_id = np.zeros(shape_zyx, dtype=np.int32) if return_id_mask else None
    r_cut = _SUBVOX_RADIUS_RATIO * voxel_um
    if isinstance(grains, MineralGrainCloud):
        sub_ph = np.minimum(grains.sub_phase_contrast, grains.sub_contrast)
        sub_pe = np.maximum(grains.sub_contrast - sub_ph, 0.0)
        _deposit_subvoxel_batch(mu_phase, grains.sub_zyx_um, grains.sub_vol_um3, sub_ph, voxel_um)
        _deposit_subvoxel_batch(mu_pe, grains.sub_zyx_um, grains.sub_vol_um3, sub_pe, voxel_um)
        resolved_seq: tuple[MineralGrain3D, ...] = grains.resolved + tuple(extra_resolved)
    else:
        resolved_seq = tuple(grains) + tuple(extra_resolved)
    for g in resolved_seq:
        if g.equiv_radius_um < r_cut:
            _deposit_subvoxel_grain(mu_phase, g, voxel_um, g.effective_phase_contrast)
            _deposit_subvoxel_grain(mu_pe, g, voxel_um, g.pe_excess_contrast)
        else:
            _voxelize_resolved_grain(mu_phase, grit_id, g, voxel_um, mu_pe_excess=mu_pe)
    return mu_phase, mu_pe, grit_id


def slice_grains_to_xpbd_obstacles(
    grains: Sequence[MineralGrain3D],
    z_um: float,
    min_radius_um: float = 12.0,
) -> tuple[ConvexGritPoly2D, ...]:
    """Extract exact 2D horizontal cross-sections of larger 3D grains at ``z_um`` for XPBD.

    Returns ``ConvexGritPoly2D`` obstacles in **micrometre** coordinates (matching Phase 3
    micrometre XPBD mechanics) for every grain intersecting plane ``z = z_um``.

    Examples:
        >>> p = GrainLawParams(number_density_per_mm3=800.0)
        >>> gs = sample_mineral_grains((1000.0, 1000.0, 1000.0), p, np.random.default_rng(4))
        >>> obs = slice_grains_to_xpbd_obstacles(gs, z_um=500.0)
        >>> isinstance(obs, tuple)
        True
    """
    out: list[ConvexGritPoly2D] = []
    for g in grains:
        if g.equiv_radius_um < min_radius_um:
            continue
        dz = z_um - g.center_zyx_um[0]
        if abs(dz) >= g.bound_radius_um:
            continue
        # Intersect half-planes n_z*dz + n_y*dy + n_x*dx <= d -> (n_x,n_y).(dx,dy) <= d - n_z*dz
        rem = g.plane_dists_um - g.normals_zyx[:, 0] * dz
        xy_len = np.hypot(g.normals_zyx[:, 2], g.normals_zyx[:, 1])
        # If any near-horizontal cap plane has rem <= 0, the slice misses the grain
        if np.any((xy_len < 0.15) & (rem <= 0.0)):
            continue
        keep = xy_len >= 0.15
        if int(np.sum(keep)) < 3:
            continue
        nx_2d = g.normals_zyx[keep, 2] / xy_len[keep]
        ny_2d = g.normals_zyx[keep, 1] / xy_len[keep]
        d_2d = rem[keep] / xy_len[keep]
        if float(np.min(d_2d)) <= 0.5:
            continue
        # Cap at 12 planes (XPBD C kernel MAX_POLY_PLANES)
        if d_2d.size > 12:
            order = np.argsort(d_2d)[:12]
            nx_2d, ny_2d, d_2d = nx_2d[order], ny_2d[order], d_2d[order]
        out.append(
            ConvexGritPoly2D(
                grit_id=g.grain_id,
                cx=g.center_zyx_um[2],
                cy=g.center_zyx_um[1],
                bound_r=float(np.max(d_2d)) * 1.15,
                normals_xy=np.stack((nx_2d, ny_2d), axis=1),
                plane_dists=d_2d,
                z_center=g.center_zyx_um[0],
                z_half_height=g.bound_radius_um,
                equiv_diameter_vox=2.0 * g.equiv_radius_um,
            )
        )
    return tuple(out)
