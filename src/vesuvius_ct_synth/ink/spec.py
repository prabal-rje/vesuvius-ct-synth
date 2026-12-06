"""Shared immutable records, enums, and stateless SplitMix64 hashing for 3D ancient ink.

Defines the complete parametric data contract for ``consolidated/ink/`` so both Lane L
(``AnalyticalVoxelGeometry``) and Lane W (``StratigraphyEval``) evaluate the exact same
stateless 3D ink scene on-the-fly in O(1) per voxel with ZERO baked bitmaps and ZERO shift
to underlying sheet midsurface ground truth (``0.000 um``).

File map:
- Closed domain enums: ink families, perturbation tiers, scripts, twin kinds, & hash channels.
- Recipe & parameter records: frozen dataclasses for substance, contaminants, interactions, layout.
- Evaluation I/O records: SheetInkContext, InkColumn, and InkDelta point/slab contracts.
- Stateless SplitMix64 counter hashing: order-invariant, RNG-free deterministic ink fields.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

# === Closed domain enums ===

_SM64_C1: Final[np.uint64] = np.uint64(0x9E3779B97F4A7C15)
_SM64_M1: Final[np.uint64] = np.uint64(0xBF58476D1CE4E5B9)
_SM64_M2: Final[np.uint64] = np.uint64(0x94D049BB133111EB)
_SM64_C2: Final[np.uint64] = np.uint64(0xD1B54A32D192ED03)
_MASK_53: Final[np.uint64] = np.uint64((1 << 53) - 1)
_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_EPS: Final[float] = 1.0e-12


class InkFamily(Enum):
    """Closed vocabulary of nine historically attested ancient ink families + special endpoints."""

    PURE_CARBON = "pure_carbon"
    TRACE_METALLIC_CARBON = "trace_metallic_carbon"
    IRON_GALL = "iron_gall"
    COPPER_VITRIOL = "copper_vitriol"
    CINNABAR = "cinnabar"
    RED_LEAD = "red_lead"
    OCHRE_CLAY = "ochre_clay"
    BONE_BLACK = "bone_black"
    WHITE_LEAD_GYPSUM = "white_lead_gypsum"
    NEGATIVE_ETCHED = "negative_etched"
    PHASE_ONLY_NEUTRAL = "phase_only_neutral"


class PerturbationTier(Enum):
    """Four continuous domain-randomization tiers from Herculaneum realism to far OOD."""

    REALISTIC = "realistic"
    NEAR = "near"
    FAR = "far"
    VERY_FAR = "very_far"


class StrokeScript(Enum):
    """Parametric calligraphic stroke grammar families (zero baked bitmaps)."""

    GREEK_BOOKHAND = "greek_bookhand"
    LATIN_CURSIVE = "latin_cursive"
    NON_GREEK_GEOMETRIC = "non_greek_geometric"
    RANDOM_CALLIGRAPHIC = "random_calligraphic"


class InkTwinKind(Enum):
    """Five-way twin protocol for exact counterfactual, sham, and off-sheet controls."""

    T0_BLANK = "t0_blank"
    T1_REALISTIC_CARBON = "t1_realistic_carbon"
    T2_EXOTIC_PERTURBED = "t2_exotic_perturbed"
    T3_ZERO_AMP_SHAM = "t3_zero_amp_sham"
    T4_OFF_SHEET_DEPTH = "t4_off_sheet_depth"


class InkFieldChannel(IntEnum):
    """Independent SplitMix64 channel tags disjoint from ``FieldChannel`` (601..619)."""

    GLYPH_STREAM = 601
    GLYPH_JITTER = 602
    CRAQUELURE_FINE = 603
    CRAQUELURE_COARSE = 604
    FLAKING_ISLAND = 605
    BLISTER_HEIGHT = 606
    WICKING_CHANNEL = 607
    CONTAMINANT_DISSOLVED = 608
    CONTAMINANT_GRIT = 609
    GUM_BUBBLE_DEFECT = 610
    BURIAL_CRUST_ENV = 611
    CONTACT_GHOST = 612
    ETCH_PITTING = 613
    SUPERFICIAL_RELIEF = 614


# === Recipe & parameter records ===


@dataclass(frozen=True, slots=True)
class InkSubstanceSpec:
    """Continuous chemical and optical recipe for one ink batch (NIST XCOM coupled)."""

    family: InkFamily = InkFamily.TRACE_METALLIC_CARBON
    tier: PerturbationTier = PerturbationTier.REALISTIC
    # Continuous mixture weight toward a secondary endmember (0.0 = pure primary family)
    secondary_family: InkFamily | None = None
    secondary_mix_weight: float = 0.0
    # Trace metal elemental mass fraction for TRACE_METALLIC_CARBON (0.001..0.05)
    trace_metal_total_frac: float = 0.010
    trace_metal_split_pb_fe_cu: tuple[float, float, float] = (0.10, 0.45, 0.45)
    # Film packing fraction q in (0.05, 1.0] and dry film thickness in um
    film_packing_q: float = 0.50
    dry_film_thick_um: float = 4.2
    # Direct override multipliers for FAR/VERY_FAR neutral or negative-contrast endpoints
    phase_scale: float = 1.0
    pe_scale: float = 1.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.secondary_mix_weight <= 1.0):
            raise ValueError("secondary_mix_weight must lie in [0, 1]")
        if not (0.05 <= self.film_packing_q <= 1.0):
            raise ValueError("film_packing_q must lie in [0.05, 1.0]")
        if self.dry_film_thick_um < 0.0:
            raise ValueError("dry_film_thick_um must be non-negative")
        if self.trace_metal_total_frac < 0.0 or self.trace_metal_total_frac > 0.50:
            raise ValueError("trace_metal_total_frac must lie in [0, 0.50]")


@dataclass(frozen=True, slots=True)
class ContaminantSpec:
    """Real-world non-uniform vessel, grit, drying, and burial contamination parameters."""

    # Vessel/water dissolved + particulate metallic mass fraction (0.0 = pure reagent)
    vessel_metal_frac: float = 0.003
    # Relative weights across (Pb, Cu, Sn, Fe, Zn, Mn)
    vessel_metal_weights: tuple[float, float, float, float, float, float] = (
        0.15,
        0.20,
        0.05,
        0.45,
        0.10,
        0.05,
    )
    dissolved_fraction: float = 0.65
    # Discrete unground grit areal density inside strokes (particles / mm^2)
    grit_density_per_mm2: float = 140.0
    grit_min_radius_um: float = 1.5
    grit_max_radius_um: float = 11.0
    # Stokes dip settling (heavier near stroke/dip start s~0) & lower-edge gravity bias
    dip_settling_gain: float = 0.65
    gravity_lower_edge_bias: float = 0.35
    gravity_angle_rad: float = 0.5 * math.pi  # down-line along +v at writing time
    # Coffee-ring perimeter enrichment, gum clumps, and dried air-bubble pits
    coffee_ring_strength: float = 0.32
    coffee_ring_width_um: float = 55.0
    gum_clump_density_per_mm2: float = 25.0
    bubble_pit_density_per_mm2: float = 45.0
    # Exogenous post-burial salt/ash crust (applied identically to ink & blank!)
    burial_crust_strength: float = 0.08

    def __post_init__(self) -> None:
        if not (0.0 <= self.vessel_metal_frac <= 0.45):
            raise ValueError("vessel_metal_frac must lie in [0, 0.45]")
        if not (0.0 <= self.dissolved_fraction <= 1.0):
            raise ValueError("dissolved_fraction must lie in [0, 1]")
        if self.grit_density_per_mm2 < 0.0 or self.burial_crust_strength < 0.0:
            raise ValueError("Contaminant densities must be non-negative")


@dataclass(frozen=True, slots=True)
class InteractionSpec:
    """Papyrus-ink physical interaction controls (pooling, wicking, crackle, etching, ghosting)."""

    # Trough pooling & pore infill
    trough_pooling_gain: float = 0.85
    infill_fraction: float = 0.28
    infill_depth_um: float = 8.5
    # Anisotropic capillary wicking along recto vascular fibres (u axis)
    wick_fraction: float = 0.14
    wick_length_u_um: float = 26.0
    wick_anisotropy_ratio: float = 4.0
    # Dual-scale hierarchical T-junction craquelure, island blistering, & crest flaking
    crackle_fine_cell_um: float = 30.0
    crackle_coarse_cell_um: float = 64.0
    crackle_fissure_half_um: float = 6.5
    crackle_depth_strength: float = 0.90
    blister_max_lift_um: float = 2.8
    flake_base_survival: float = 0.78
    flake_crest_sensitivity: float = 0.55
    # Superficial mass-conserving relief shift (render-only, NEVER shifts sheet GT!)
    superficial_relief_um: float = 2.2
    superficial_layer_um: float = 14.0
    # Acidic iron-gall / vitriol fibre etching beneath metallic cap
    acid_etch_fraction: float = 0.0
    acid_etch_depth_um: float = 12.0
    # Inter-wrap contact ghosting onto facing neighbor verso when gap < ghost_gap_thresh_um
    ghost_transfer_fraction: float = 0.06
    ghost_gap_thresh_um: float = 10.0

    def __post_init__(self) -> None:
        if not (0.0 <= self.infill_fraction <= 1.0):
            raise ValueError("infill_fraction must lie in [0, 1]")
        if not (0.0 <= self.wick_fraction <= 1.0):
            raise ValueError("wick_fraction must lie in [0, 1]")
        if not (0.0 <= self.acid_etch_fraction <= 0.95):
            raise ValueError("acid_etch_fraction must lie in [0, 0.95]")
        if not (0.0 <= self.ghost_transfer_fraction <= 0.50):
            raise ValueError("ghost_transfer_fraction must lie in [0, 0.50]")


@dataclass(frozen=True, slots=True)
class StrokeLayoutSpec:
    """Parametric column, line, reed-nib, and script layout in physical micrometres."""

    script: StrokeScript = StrokeScript.GREEK_BOOKHAND
    line_pitch_um: float = 3500.0  # Herculaneum column line spacing (~3.1-4.2 mm)
    char_advance_um: float = 2400.0  # bookhand glyph cell width (~2.1-2.8 mm)
    glyph_height_um: float = 2500.0  # bookhand letter height (~2.2-3.0 mm)
    nib_width_um: float = 580.0  # reed kalamos broad stroke (~480-720 um; real 670-700 um)
    nib_thickness_um: float = 340.0  # reed kalamos thin stroke (~280-420 um)
    nib_angle_rad: float = 0.58  # ~33 deg calligraphic slant
    baseline_wobble_um: float = 110.0
    start_stop_pool_gain: float = 0.35
    dip_decay_length_um: float = 26000.0  # ink depletion over ~2.6 cm of writing per pen dip
    column_width_um: float = 48000.0  # ~4.8 cm column + margin
    margin_width_um: float = 6000.0
    enable_margins: bool = False  # True for full-scroll columns; False for dense 2.4 mm crops

    def __post_init__(self) -> None:
        if self.line_pitch_um <= 20.0 or self.char_advance_um <= 20.0:
            raise ValueError("line_pitch_um and char_advance_um must exceed 20 um")
        if self.nib_width_um <= 2.0 or self.nib_thickness_um <= 1.0:
            raise ValueError("nib dimensions must be positive")


@dataclass(frozen=True, slots=True)
class InkRecipe:
    """Complete immutable ink scene specification keyed by ``seed``."""

    seed: int
    substance: InkSubstanceSpec = InkSubstanceSpec()
    contaminants: ContaminantSpec = ContaminantSpec()
    interactions: InteractionSpec = InteractionSpec()
    layout: StrokeLayoutSpec = StrokeLayoutSpec()
    # Global intervention amplitude (0.0 -> exact T3 zero-amp sham bit-identical to T0 blank!)
    amplitude: float = 1.0
    # Optional explicit off-sheet emboss/deboss stress for focal-aligner invariance testing (um)
    emboss_stress_um: float = 0.0

    def __post_init__(self) -> None:
        if self.amplitude < 0.0:
            raise ValueError("amplitude must be non-negative")


# === Evaluation I/O records ===


@dataclass(frozen=True, slots=True)
class SheetInkContext:
    """Read-only substrate context supplied to ``eval_ink_at_uvn``."""

    sheet_id: NDArray[np.int64]  # non-negative wrap/sheet index (negative = invalid/void)
    ply_half_thick_um: NDArray[np.float64]  # recto ply half-thickness ht_um / t_ply_um
    delam_gap_um: NDArray[np.float64]  # internal delamination opening w_delam_um
    papyrus_solid_frac: NDArray[np.float64]  # local papyrus solid fraction f_p in [0, 1]
    recto_surface_mu: NDArray[np.float64]  # local recto-surface attenuation (for trough/crest)
    recto_local_mean_mu: NDArray[np.float64]  # ~60 um neighborhood mean recto attenuation
    gap_above_um: NDArray[np.float64]  # available air gap outside recto face (um)
    energy_kev: float = 113.0
    voxel_um: float = 9.362
    # Optional facing-wrap neighbor coordinates for inter-wrap contact ghosting
    neighbor_sheet_id: NDArray[np.int64] | None = None
    neighbor_u_um: NDArray[np.float64] | None = None
    neighbor_v_um: NDArray[np.float64] | None = None
    neighbor_n_um: NDArray[np.float64] | None = None
    neighbor_gap_um: NDArray[np.float64] | None = None


@dataclass(frozen=True, slots=True)
class InkDelta:
    """Signed material increments and exact labels returned by ``eval_ink_at_uvn``."""

    delta_mu_phase: NDArray[np.float64]  # signed electron-density phase channel increment
    delta_mu_pe: NDArray[np.float64]  # signed attenuation residual (Delta B - Delta P)
    stroke_coverage: NDArray[np.float64]  # intended geometric stroke coverage in [0, 1]
    deposited_mass_um: NDArray[np.float64]  # surviving dry ink equivalent thickness (um)
    ghost_mass_um: NDArray[np.float64]  # transferred contact ghost thickness (um)
    relief_shift_um: NDArray[np.float64]  # render-only superficial displacement (NEVER alters GT!)


# === Stateless SplitMix64 counter hashing ===


def _sm64_mix(x: NDArray[np.uint64]) -> NDArray[np.uint64]:
    with np.errstate(over="ignore"):
        z = x + _SM64_C1
        z = (z ^ (z >> np.uint64(30))) * _SM64_M1
        z = (z ^ (z >> np.uint64(27))) * _SM64_M2
        return z ^ (z >> np.uint64(31))


def ink_hash_u64(
    seed: int,
    channel: InkFieldChannel,
    c0: NDArray[np.int64],
    c1: NDArray[np.int64],
    c2: NDArray[np.int64],
    c3: NDArray[np.int64] | int = 0,
) -> NDArray[np.uint64]:
    """Deterministic counter-based SplitMix64 uint64 hash for stateless ink fields.

    Examples:
        >>> a = np.array([1, 2], dtype=np.int64)
        >>> h1 = ink_hash_u64(42, InkFieldChannel.CRAQUELURE_FINE, a, a, a)
        >>> h2 = ink_hash_u64(42, InkFieldChannel.CRAQUELURE_FINE, a, a, a)
        >>> bool(np.array_equal(h1, h2))
        True
    """
    b0, b1, b2, b3 = np.broadcast_arrays(
        np.asarray(c0, dtype=np.int64),
        np.asarray(c1, dtype=np.int64),
        np.asarray(c2, dtype=np.int64),
        np.asarray(c3, dtype=np.int64),
    )
    with np.errstate(over="ignore"):
        state = np.full(b0.shape, np.uint64(seed & 0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
        state = _sm64_mix(state ^ np.uint64(int(channel)))
        state = _sm64_mix(state ^ b0.view(np.uint64))
        state = _sm64_mix(state ^ b1.view(np.uint64))
        state = _sm64_mix(state ^ b2.view(np.uint64))
        state = _sm64_mix(state ^ b3.view(np.uint64))
    return state


def ink_uniform_f64(
    seed: int,
    channel: InkFieldChannel,
    c0: NDArray[np.int64],
    c1: NDArray[np.int64],
    c2: NDArray[np.int64],
    c3: NDArray[np.int64] | int = 0,
) -> NDArray[np.float64]:
    """Deterministic counter-based ``Uniform(0, 1)`` float64 samples.

    Examples:
        >>> a = np.arange(4, dtype=np.int64)
        >>> u = ink_uniform_f64(7, InkFieldChannel.FLAKING_ISLAND, a, a, a)
        >>> bool(np.all((u > 0.0) & (u < 1.0)))
        True
    """
    h = ink_hash_u64(seed, channel, c0, c1, c2, c3)
    return ((h & _MASK_53).astype(np.float64) + 0.5) * _INV_2P53


def ink_normal_f64(
    seed: int,
    channel: InkFieldChannel,
    c0: NDArray[np.int64],
    c1: NDArray[np.int64],
    c2: NDArray[np.int64],
    c3: NDArray[np.int64] | int = 0,
) -> NDArray[np.float64]:
    """Deterministic counter-based ``Normal(0, 1)`` float64 samples via Box-Muller.

    Examples:
        >>> a = np.arange(4, dtype=np.int64)
        >>> z = ink_normal_f64(9, InkFieldChannel.BLISTER_HEIGHT, a, a, a)
        >>> bool(np.all(np.isfinite(z))) and z.dtype == np.float64
        True
    """
    h1 = ink_hash_u64(seed, channel, c0, c1, c2, c3)
    h2 = _sm64_mix(h1 ^ _SM64_C2)
    u1 = ((h1 & _MASK_53).astype(np.float64) + 0.5) * _INV_2P53
    u2 = ((h2 & _MASK_53).astype(np.float64) + 0.5) * _INV_2P53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)


def smooth_ink_sheet_field_f64(
    seed: int,
    channel: InkFieldChannel,
    sheet_id: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    *,
    cell_u_um: float,
    cell_v_um: float,
    sub_salt: int = 0,
) -> NDArray[np.float64]:
    """Evaluate a C1 smooth zero-mean unit-variance stateless field in sheet ``(u, v)`` coords.

    Examples:
        >>> sid = np.array([0, 0], dtype=np.int64)
        >>> u = np.array([120.0, 120.0])
        >>> v = np.array([340.0, 340.0])
        >>> f = smooth_ink_sheet_field_f64(
        ...     3, InkFieldChannel.BURIAL_CRUST_ENV, sid, u, v, cell_u_um=100.0, cell_v_um=100.0
        ... )
        >>> float(abs(f[0] - f[1])) == 0.0
        True
    """
    su = u_um / max(cell_u_um, _EPS)
    sv = v_um / max(cell_v_um, _EPS)
    iu = np.floor(su).astype(np.int64)
    iv = np.floor(sv).astype(np.int64)
    fu = su - iu.astype(np.float64)
    fv = sv - iv.astype(np.float64)
    wu = fu * fu * (3.0 - 2.0 * fu)
    wv = fv * fv * (3.0 - 2.0 * fv)

    z00 = ink_normal_f64(seed, channel, iu, iv, sheet_id, sub_salt)
    z10 = ink_normal_f64(seed, channel, iu + 1, iv, sheet_id, sub_salt)
    z01 = ink_normal_f64(seed, channel, iu, iv + 1, sheet_id, sub_salt)
    z11 = ink_normal_f64(seed, channel, iu + 1, iv + 1, sheet_id, sub_salt)

    w00 = (1.0 - wu) * (1.0 - wv)
    w10 = wu * (1.0 - wv)
    w01 = (1.0 - wu) * wv
    w11 = wu * wv
    norm = np.sqrt(np.maximum(w00 * w00 + w10 * w10 + w01 * w01 + w11 * w11, _EPS))
    return (w00 * z00 + w10 * z10 + w01 * z01 + w11 * z11) / norm
