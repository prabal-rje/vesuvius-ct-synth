"""Whole-scroll procedural specification, scanner lattices, and unified morphological prior.

Defines the immutable configuration records shared across the whole-scroll engine:
- ``MorphologyFamily`` covering both ``PHerc0814``-class multi-lobed cylinders and
  ``PHerc0009B``-class flattened pancakes from one unified parametric prior.
- ``ScannerLattice`` matching the exact OME-Zarr L0..L5 voxel dimensions and pitches.
- ``ScrollRecipe`` holding the six macro hyperparameters and stratigraphy physical constants.
- ``PlyKind`` closed enum for exact multi-scale compartment and structural labels.

File map:
- Enums & constants: MorphologyFamily, PlyKind, and physical bounds.
- Scanner lattices: exact OME-Zarr L0..L5 lattice shapes and coordinate conversions.
- Unified scroll prior: ScrollRecipe and seed-deterministic sampling for both scroll classes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, IntEnum, IntFlag
from types import MappingProxyType
from typing import Final

import numpy as np

from vesuvius_ct_synth.presets import ScrollPreset

# === Enums & constants ===

MAX_BLOB_BYTES: Final[int] = 4 * 1024 * 1024  # 4 MiB V2 resident blob ceiling
MAX_BUILD_SECONDS: Final[float] = 60.0
RADIAL_KNOT_COUNT: Final[int] = 16
AXIAL_KNOT_COUNT: Final[int] = 49
ANGULAR_GRID_COUNT: Final[int] = 96
MAX_SHEAR_BANDS: Final[int] = 12
PERIMETER_REL_TOL: Final[float] = 0.02
MAX_SLOT_BETA: Final[float] = 0.45


class MorphologyFamily(Enum):
    """Macroscopic scroll compression regime drawn from one unified procedural prior."""

    CYLINDER = "cylinder"
    PANCAKE = "pancake"


class DeformationRung(Enum):
    """Macro deformation severity rung (default ``REALISTIC`` vs extreme ``HARD`` stress rung)."""

    REALISTIC = "realistic"
    HARD = "hard"


class GeometryVersion(Enum):
    """Whole-scroll physical geometry engine version (V3 continuum, V4 shattered, V5 folded)."""

    V3 = "v3"
    V4 = "v4"
    V5 = "v5"


class PlyKind(IntEnum):
    """Closed compartment and structural material identity at any 3D scroll point."""

    EXTERIOR_MASKED = 0
    AIR_GAP = 1
    RECTO_PLY = 2
    DELAM_GAP = 3
    VERSO_PLY = 4
    KOLLESIS_GLUE = 5
    UMBILICUS_PLUG = 6
    FRACTURE_CORRIDOR = 7
    MINERAL_INCLUSION = 8
    CAVERN = 9
    TORN_GAP = 10
    BRECCIA = 11
    FLAKE = 12
    RIND = 13
    TONGUE = 14
    STRIPPED = 15
    POCKET_ASH = 16
    MASKED_AIR = 17
    WISP = 18
    SCRAP = 19
    RUBBLE = 20
    VEIN = 21


class RegimeFlags(IntFlag):
    """Bitmask recording every active structural destruction regime at a 3D voxel center."""

    NONE = 0
    FUSED = 1 << 0
    LOOSE = 1 << 1
    KINK_BAND = 1 << 2
    HAIRPIN_HINGE = 1 << 3
    DELAM_CAVERN = 1 << 4
    BRECCIA_PLUG = 1 << 5
    DETACHED_FLAKE = 1 << 6
    TORN_TONGUE = 1 << 7
    STEEP_TILT = 1 << 8
    FAULT_ZONE = 1 << 9
    STRIPPED_EDGE = 1 << 10
    RIND = 1 << 11
    ANVIL_ZONE = 1 << 12
    MACRO_KINK = 1 << 13
    CORRUGATED = 1 << 14
    TELESCOPED_END = 1 << 15
    POCKET = 1 << 16
    B_FOLD = 1 << 17
    B_VOID = 1 << 18
    HINGE_BROKEN = 1 << 19
    FRAY = 1 << 20
    BRIDGE = 1 << 21
    CRACK_ZONE = 1 << 22
    MARGIN = 1 << 23
    SHATTERED = 1 << 24
    OVERTURNED = 1 << 25
    PEELED = 1 << 26
    COLLISION_WALL = 1 << 27
    CAVERN_MARGIN = 1 << 28
    EXT_FRINGE = 1 << 29


# === Scanner lattices ===


@dataclass(frozen=True, slots=True)
class ScannerLattice:
    """Registered OME-Zarr scanner lattice across pyramid levels L0..L5.

    Examples:
        >>> lat = scanner_lattice_for(ScrollPreset.CYLINDER_9UM)
        >>> lat.shape_at_level(5)
        (606, 181, 181)
        >>> lat.shape_at_level(4)
        (1212, 362, 362)
    """

    scroll: ScrollPreset
    shape_l0_zyx: tuple[int, int, int]
    voxel_um_l0: float
    rotation_axis_yx_l0: tuple[float, float]
    energy_kev: float

    def shape_at_level(self, level: int) -> tuple[int, int, int]:
        """Exact cascaded ceil(d / 2) pyramid shape matching published OME-Zarr levels."""
        if level < 0 or level > 6:
            raise ValueError(f"level must lie in [0, 6], got {level}")
        z, y, x = self.shape_l0_zyx
        for _ in range(level):
            z = (z + 1) // 2
            y = (y + 1) // 2
            x = (x + 1) // 2
        return (z, y, x)

    def voxel_um_at_level(self, level: int) -> float:
        """Isotropic physical voxel edge in micrometres at pyramid ``level``."""
        if level < 0 or level > 6:
            raise ValueError(f"level must lie in [0, 6], got {level}")
        return self.voxel_um_l0 * float(1 << level)

    @property
    def height_um(self) -> float:
        """Total scanner axial extent in micrometres."""
        return float(self.shape_l0_zyx[0]) * self.voxel_um_l0

    @property
    def fov_y_um(self) -> float:
        """Scanner field-of-view along Y in micrometres."""
        return float(self.shape_l0_zyx[1]) * self.voxel_um_l0

    @property
    def fov_x_um(self) -> float:
        """Scanner field-of-view along X in micrometres."""
        return float(self.shape_l0_zyx[2]) * self.voxel_um_l0

    def center_xy_um(self) -> tuple[float, float]:
        """Scanner transverse center ``(cx_um, cy_um)`` in micrometres."""
        return (0.5 * self.fov_x_um, 0.5 * self.fov_y_um)

    def voxel_center_um(
        self,
        level: int,
        z_idx: float,
        y_idx: float,
        x_idx: float,
    ) -> tuple[float, float, float]:
        """Convert level-``k`` voxel index ``(z, y, x)`` to physical ``(z_um, y_um, x_um)``."""
        pitch = self.voxel_um_at_level(level)
        return ((z_idx + 0.5) * pitch, (y_idx + 0.5) * pitch, (x_idx + 0.5) * pitch)


SCANNER_LATTICES: Final[MappingProxyType[ScrollPreset, ScannerLattice]] = MappingProxyType(
    {
        ScrollPreset.CYLINDER_9UM: ScannerLattice(
            scroll=ScrollPreset.CYLINDER_9UM,
            shape_l0_zyx=(19390, 5784, 5784),
            voxel_um_l0=9.362,
            rotation_axis_yx_l0=(2892.0, 2891.5),
            energy_kev=113.0,
        ),
        ScrollPreset.PANCAKE_9UM: ScannerLattice(
            scroll=ScrollPreset.PANCAKE_9UM,
            shape_l0_zyx=(9598, 7838, 7838),
            voxel_um_l0=8.640,
            rotation_axis_yx_l0=(3919.0, 3918.25),
            energy_kev=116.0,
        ),
    }
)


def scanner_lattice_for(scroll: ScrollPreset) -> ScannerLattice:
    """Return the verified registered ``ScannerLattice`` for a permitted scroll.

    Examples:
        >>> scanner_lattice_for(ScrollPreset.PANCAKE_9UM).shape_at_level(5)
        (300, 245, 245)
    """
    return SCANNER_LATTICES[scroll]


def family_to_scroll(family: MorphologyFamily) -> ScrollPreset:
    """Map a morphology family to its corresponding permitted scanner lattice."""
    match family:
        case MorphologyFamily.CYLINDER:
            return ScrollPreset.CYLINDER_9UM
        case MorphologyFamily.PANCAKE:
            return ScrollPreset.PANCAKE_9UM


# === Unified scroll prior ===


@dataclass(frozen=True, slots=True)
class ScrollRecipe:
    """Immutable physical specification for one procedural Herculaneum scroll.

    Controlled by at most six macro hyperparameters (``n_turns``, ``r_outer_um``,
    ``crush_aspect_ratio``, ``lobe_amplitude``, ``axis_snake_mm``, ``shear_fold_amp_mm``)
    shared across both cylindrical and pancake morphologies.

    Examples:
        >>> r = sample_scroll_recipe(MorphologyFamily.CYLINDER, seed=42)
        >>> 40 <= r.n_turns <= 120 and r.r_outer_um > r.r_inner_um > 0.0
        True
    """

    seed: int
    family: MorphologyFamily
    lattice: ScannerLattice
    # Six macro hyperparameters (unified prior across both scroll families)
    n_turns: int
    r_outer_um: float
    crush_aspect_ratio: float  # target outer b/a (~0.70-0.90 for 0814, ~0.178 for 0009B)
    lobe_amplitude: float  # multi-lobed modal amplitude (~0.18 for 0814, ~0.04 for 0009B)
    axis_snake_mm: float  # transverse centerline RMS excursion (mm)
    shear_fold_amp_mm: float  # O5 affine-spline bend/fold amplitude (mm)
    # Derived & stratigraphy physical constants (um)
    r_inner_um: float
    active_z_lo_um: float
    active_z_hi_um: float
    ply_t0_um: float = 72.0  # nominal single-ply thickness (2 plies = 144 um)
    ply_t_min_um: float = 28.0  # minimum solid compressed single-ply thickness
    gap_min_um: float = 10.0  # minimum non-overlapping clearance in slot
    air_collar_um: float = 340.0  # thin physical air halo inside export mask M(x)
    kollesis_period_um: float = 195_000.0  # sheet join spacing (~19.5 cm)
    kollesis_width_um: float = 14_000.0  # sheet overlap width (~1.4 cm)
    enable_perimeter_rule: bool = True  # ablation toggle (False = positive control)
    enable_export_mask: bool = True  # ablation toggle (False = positive control)
    deformation_rung: DeformationRung = DeformationRung.REALISTIC
    geometry_version: GeometryVersion = GeometryVersion.V3

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}")
        if not (40 <= self.n_turns <= 240):
            raise ValueError(f"n_turns must lie in [40, 240], got {self.n_turns}")
        if not (0.0 < self.r_inner_um < self.r_outer_um):
            raise ValueError("Must satisfy 0 < r_inner_um < r_outer_um")
        if not (0.05 <= self.crush_aspect_ratio <= 1.0):
            raise ValueError(f"crush_aspect_ratio out of range: {self.crush_aspect_ratio}")
        if self.ply_t_min_um <= 0.0 or self.ply_t0_um < self.ply_t_min_um:
            raise ValueError("Invalid ply thickness bounds")
        if self.active_z_hi_um <= self.active_z_lo_um:
            raise ValueError("active_z_hi_um must exceed active_z_lo_um")

    @property
    def nominal_pitch_um(self) -> float:
        """Mean radial pitch derived directly from ``(n_turns, r_inner_um, r_outer_um)``."""
        return (self.r_outer_um - self.r_inner_um) / float(self.n_turns)

    @property
    def min_slot_width_um(self) -> float:
        """Strict crowding floor ``2 * t_min + g_min`` ensuring zero sheet overlap."""
        return 2.0 * self.ply_t_min_um + self.gap_min_um


@dataclass(frozen=True, slots=True)
class ScrollBuildReport:
    """Verified build-time geometry, conservation, and resource metrics for a scroll seed."""

    seed: int
    family: MorphologyFamily
    build_seconds: float
    blob_bytes: int
    max_perimeter_rel_error: float
    min_slot_width_um: float
    crowding_floor_um: float
    crowding_damped_knots: int
    banked_fold_budget_um: float
    mid_eccentricity: float
    mid_minor_over_major: float
    mid_reff_mm: float
    max_round_trip_um: float
    min_det_j: float
    winding_exact: bool
    passed: bool


def _draw_recipe_0814(
    seed: int,
    rng: np.random.Generator,
    rung: DeformationRung,
) -> ScrollRecipe:
    lat = scanner_lattice_for(ScrollPreset.CYLINDER_9UM)
    n_turns = int(rng.integers(115, 136))
    # Collapsed tight umbilicus (no hollow circular eye in XY or XZ)
    r_inner = float(rng.uniform(120.0, 210.0))
    # Target mid R_eff ~ 15.8-18.0 mm after brittle charcoal planar cleavage cuts
    r_outer = float(rng.uniform(20_200.0, 22_000.0))
    aspect = float(rng.uniform(0.64, 0.86))
    is_hard = rung is DeformationRung.HARD
    lobe = float(rng.uniform(0.22, 0.29)) if is_hard else float(rng.uniform(0.15, 0.21))
    snake_mm = float(rng.uniform(3.2, 4.6)) if is_hard else float(rng.uniform(1.8, 2.8))
    fold_mm = float(rng.uniform(3.2, 4.6)) if is_hard else float(rng.uniform(1.7, 2.7))
    z_lo = float(rng.uniform(6_500.0, 10_500.0))
    z_hi = lat.height_um - float(rng.uniform(600.0, 2_000.0))
    # Carbonized thin variable-thickness papyrus: nominal 2-ply ~88 um (t_ply=44 um, pitch ~158 um)
    return ScrollRecipe(
        seed=seed,
        family=MorphologyFamily.CYLINDER,
        lattice=lat,
        n_turns=n_turns,
        r_outer_um=r_outer,
        crush_aspect_ratio=aspect,
        lobe_amplitude=lobe,
        axis_snake_mm=snake_mm,
        shear_fold_amp_mm=fold_mm,
        r_inner_um=r_inner,
        active_z_lo_um=z_lo,
        active_z_hi_um=z_hi,
        ply_t0_um=52.0,
        ply_t_min_um=14.0,
        gap_min_um=2.0,
        air_collar_um=float(rng.uniform(115.0, 165.0)),
        deformation_rung=rung,
    )


def _draw_recipe_0009b(
    seed: int,
    rng: np.random.Generator,
    rung: DeformationRung,
) -> ScrollRecipe:
    lat = scanner_lattice_for(ScrollPreset.PANCAKE_9UM)
    n_turns = int(rng.integers(58, 70))
    r_inner = float(rng.uniform(280.0, 460.0))
    # Under perimeter rule with b/a ~ 0.175: full width 2a ~ 48-53 mm, mid R_eff ~ 10.0-11.5 mm
    r_outer = float(rng.uniform(15_400.0, 17_000.0))
    # Target midsection eccentricity 0.982 +/- 0.005 (intact pointed tapered tips)
    target_ecc = float(rng.uniform(0.9825, 0.9865))
    aspect = math.sqrt(max(1.0e-4, 1.0 - target_ecc * target_ecc))
    lobe = float(rng.uniform(0.045, 0.075))
    snake_mm = float(rng.uniform(1.4, 2.3))
    fold_mm = float(rng.uniform(2.0, 3.2))
    # Clean papyrus scroll body starts ~13 mm from top of scanner volume (below cradle)
    z_lo = float(rng.uniform(12_000.0, 14_500.0))
    z_hi = lat.height_um - float(rng.uniform(1_500.0, 3_500.0))
    # Solid matte weave slab calibration: 2-ply sheet ~92 um (t_ply=46 um)
    return ScrollRecipe(
        seed=seed,
        family=MorphologyFamily.PANCAKE,
        lattice=lat,
        n_turns=n_turns,
        r_outer_um=r_outer,
        crush_aspect_ratio=aspect,
        lobe_amplitude=lobe,
        axis_snake_mm=snake_mm,
        shear_fold_amp_mm=fold_mm,
        r_inner_um=r_inner,
        active_z_lo_um=z_lo,
        active_z_hi_um=z_hi,
        ply_t0_um=58.0,
        ply_t_min_um=16.0,
        gap_min_um=2.0,
        air_collar_um=float(rng.uniform(195.0, 250.0)),
        deformation_rung=rung,
    )


def sample_scroll_recipe(
    family: MorphologyFamily,
    seed: int,
    *,
    enable_perimeter_rule: bool = True,
    enable_export_mask: bool = True,
    deformation_rung: DeformationRung = DeformationRung.REALISTIC,
    geometry_version: GeometryVersion = GeometryVersion.V3,
) -> ScrollRecipe:
    """Deterministically sample a physically valid ``ScrollRecipe`` for ``family`` and ``seed``.

    Examples:
        >>> r8 = sample_scroll_recipe(MorphologyFamily.CYLINDER, 101)
        >>> r9 = sample_scroll_recipe(MorphologyFamily.PANCAKE, 101)
        >>> r8.crush_aspect_ratio > r9.crush_aspect_ratio
        True
    """
    salt = 90210 if family is MorphologyFamily.CYLINDER else 90211
    rng = np.random.default_rng(np.random.SeedSequence([seed, salt]))
    match family:
        case MorphologyFamily.CYLINDER:
            base = _draw_recipe_0814(seed, rng, deformation_rung)
        case MorphologyFamily.PANCAKE:
            base = _draw_recipe_0009b(seed, rng, deformation_rung)
    if enable_perimeter_rule and enable_export_mask and geometry_version is GeometryVersion.V3:
        return base
    ply_t0 = base.ply_t0_um
    ply_t_min = base.ply_t_min_um
    n_turns = base.n_turns
    r_inner = base.r_inner_um
    aspect = base.crush_aspect_ratio
    lobe = base.lobe_amplitude
    snake = base.axis_snake_mm
    fold = base.shear_fold_amp_mm
    air_collar = base.air_collar_um
    if geometry_version is GeometryVersion.V4:
        if family is MorphologyFamily.PANCAKE:
            ply_t0 = 49.0
        else:
            ply_t0 = 59.0
            aspect = float(np.clip(base.crush_aspect_ratio, 0.78, 0.90))
            lobe = base.lobe_amplitude * 1.08
            snake = base.axis_snake_mm * 1.25
            fold = base.shear_fold_amp_mm * 1.15
    elif geometry_version is GeometryVersion.V5:
        ply_t_min = 9.0
        if family is MorphologyFamily.PANCAKE:
            n_turns = int(rng.integers(76, 92))
            ply_t0 = 54.0
            aspect = float(rng.uniform(0.255, 0.285))
            r_inner = float(rng.uniform(45.0, 75.0))
            air_collar = float(rng.uniform(135.0, 185.0))
        else:
            # Finite-thickness granular 2-ply (~88 um nominal) with local fray & compact core
            n_turns = min(132, int(round(base.n_turns * 0.96)))
            ply_t0 = 44.0
            ply_t_min = 9.5
            r_inner = float(rng.uniform(280.0, 540.0))
            aspect = float(np.clip(base.crush_aspect_ratio, 0.68, 0.88))
            lobe = base.lobe_amplitude * 1.32
            snake = base.axis_snake_mm * 0.95
            fold = base.shear_fold_amp_mm * 0.85
            air_collar = float(rng.uniform(100.0, 145.0))
    else:
        n_turns = base.n_turns
        r_inner = base.r_inner_um
    return ScrollRecipe(
        seed=base.seed,
        family=base.family,
        lattice=base.lattice,
        n_turns=n_turns,
        r_outer_um=base.r_outer_um,
        crush_aspect_ratio=aspect,
        lobe_amplitude=lobe,
        axis_snake_mm=snake,
        shear_fold_amp_mm=fold,
        r_inner_um=r_inner,
        active_z_lo_um=base.active_z_lo_um,
        active_z_hi_um=base.active_z_hi_um,
        ply_t0_um=ply_t0,
        ply_t_min_um=ply_t_min,
        gap_min_um=base.gap_min_um,
        air_collar_um=air_collar,
        kollesis_period_um=base.kollesis_period_um,
        kollesis_width_um=base.kollesis_width_um,
        enable_perimeter_rule=enable_perimeter_rule,
        enable_export_mask=enable_export_mask,
        deformation_rung=deformation_rung,
        geometry_version=geometry_version,
    )
