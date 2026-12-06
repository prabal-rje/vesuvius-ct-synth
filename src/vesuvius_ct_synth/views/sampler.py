"""Unified multi-scale ``ScrollSampler`` and cache-aware ``ScrollStreamDataset``.

Streams coherent CT intensities AND exact analytical multi-scale labels from one immutable
``ProceduralScroll`` backed by ``BoundedScrollDiskCache`` (`<= 1,024 MiB`):
- ``.whole(level)``: full-scroll L5/L4 volumes (cached on disk).
- ``.box(level, origin_zyx, shape_zyx)``: canonical scanner-aligned ``64^3`` brick-cached crops
  supporting any context size (``32^3``, ``64^3``, ``128^3``, ``256^3``, regional slabs) with
  bit-identical overlaps (C4).
- ``.grid(...)`` & ``.plane(...)``: continuous resolution and arbitrary oriented/oblique frames
  with rotation and stretch variation.
- ``.pyramid(...)`` & ``.tile_chain(...)``: concentric multi-scale contexts and overlapping
  directional chunk chains for cross-chunk stitching coherence.
- ``.page(...)``: ``16 x 256 x 256`` unrolled pages with exact focal-distance corrector ground
  truth (``focal_offset_gt_vox``, ``recto_depth_vox``, ``verso_depth_vox``, ``neighbor_wrap_mask``).
- Exact per-region hard-case difficulty tags for downstream online hard-negative mining.

File map:
- Label & sample records: HardCaseTag, RegionDifficulty, VoxelLabels, and view sample records.
- Analytical labels & difficulty: coordinate decode, frozen resolvability, and hard-case tagging.
- ScrollSampler: whole, brick-cached box, oblique grid/plane, pyramid, tile chain, and page API.
- ScrollStreamDataset: cache-aware streaming generator maximizing brick reuse R.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scan.pyramid import (
    DEFAULT_RENDER_OPTIONS,
    OutputMode,
    RenderMode,
    RenderOptions,
    render_arbitrary_grid,
    render_level_box,
    render_whole_scroll_level,
)
from vesuvius_ct_synth.scan.scanner import (
    KernelTables,
    ScanProfile,
    build_kernel_tables,
    scan_profile_for,
)
from vesuvius_ct_synth.scroll.kinematics import InverseDecodeResult
from vesuvius_ct_synth.scroll.scroll import ProceduralScroll
from vesuvius_ct_synth.scroll.spec import PlyKind, RegimeFlags
from vesuvius_ct_synth.scroll.stratigraphy import (
    StratigraphyEval,
    smooth_sheet_field_f64,
)
from vesuvius_ct_synth.stateless_fields import FieldChannel
from vesuvius_ct_synth.views.cache import (
    BoundedScrollDiskCache,
    ScrollArtifactKind,
    ScrollCacheKey,
)

# === Label & sample records ===

CANONICAL_BRICK_EDGE: Final[int] = 64
_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12


class HardCaseTag(Enum):
    """Per-region geometric/material difficulty tags for online hard-negative mining."""

    TIGHT_CONTACT = "tight_contact"
    HAIRPIN_HINGE = "hairpin_hinge"
    SHEAR_FAULT = "shear_fault"
    DELAM = "delam"
    KOLLESIS = "kollesis"
    MINERAL_OCCLUSION = "mineral_occlusion"
    CRACK_END = "crack_end"


@dataclass(frozen=True, slots=True)
class RegionDifficulty:
    """Quantitative hard-case occupancy summary and active difficulty tags for one sample."""

    tight_contact_frac: float
    hairpin_hinge_frac: float
    shear_fault_frac: float
    delam_frac: float
    kollesis_frac: float
    mineral_occlusion_frac: float
    crack_end_frac: float
    difficulty_score: float
    tags: tuple[HardCaseTag, ...]


@dataclass(frozen=True, slots=True)
class VoxelLabels:
    """Exact analytical multi-scale ground-truth labels evaluated at every voxel center."""

    wrap_id: NDArray[np.int16]
    piece_id: NDArray[np.int32]
    ply: NDArray[np.int8]
    u_um: NDArray[np.float64]
    v_um: NDArray[np.float64]
    theta_rad: NDArray[np.float64]
    n_um: NDArray[np.float64]
    normal_zyx: NDArray[np.float64]  # shape (*spatial, 3)
    sdf_um: NDArray[np.float64]
    crack: NDArray[np.bool_]
    delam: NDArray[np.bool_]
    hinge: NDArray[np.bool_]
    kollesis: NDArray[np.bool_]
    hull_mask: NDArray[np.bool_]
    is_resolved: NDArray[np.bool_]  # frozen noise-free resolvability (monotone in level k)
    # V2 extended exact-GT fields (P6)
    z_c_um: NDArray[np.float64]
    source_wrap_id: NDArray[np.int16]
    fault_side_mask: NDArray[np.uint16]
    fault_cover_mask: NDArray[np.uint16]
    kunit_band_mask: NDArray[np.uint16]
    kunit_side_mask: NDArray[np.uint16]
    overlay_kind: NDArray[np.int8]
    overlay_id: NDArray[np.int16]
    pocket_id: NDArray[np.int16]
    cavern_id: NDArray[np.int16]
    cavern_floor_wrap: NDArray[np.int16]
    cavern_roof_wrap: NDArray[np.int16]
    free_end_dist_um: NDArray[np.float64]
    tilt_deg: NDArray[np.float64]
    stretch_u: NDArray[np.float64]
    stretch_v: NDArray[np.float64]
    shear_uv: NDArray[np.float64]
    regime_bits: NDArray[np.uint32]
    fracture_mate_kind: NDArray[np.int8]
    fracture_mate_event: NDArray[np.int32]
    fracture_mate_bank: NDArray[np.int8]


@dataclass(frozen=True, slots=True)
class BoxSample:
    """Rendered 3D CT crop with optional exact analytical labels and hard-case difficulty."""

    ct_u8: NDArray[np.uint8]
    level: int | None
    voxel_um: float
    origin_zyx: tuple[int, int, int] | None
    labels: VoxelLabels | None
    difficulty: RegionDifficulty | None


@dataclass(frozen=True, slots=True)
class PlaneSample:
    """Rendered arbitrary 2D oblique plane with optional analytical labels."""

    ct_u8: NDArray[np.uint8]
    step_um: float
    center_um: tuple[float, float, float]
    labels: VoxelLabels | None


@dataclass(frozen=True, slots=True)
class PyramidSample:
    """Concentric multi-scale contexts centered on one physical ``(z_um, y_um, x_um)`` landmark."""

    center_um_zyx: tuple[float, float, float]
    levels: tuple[int, ...]
    boxes: tuple[BoxSample, ...]


@dataclass(frozen=True, slots=True)
class TileChainSample:
    """Directional chain of overlapping 3D bricks sharing exact boundary voxels (C4)."""

    level: int
    step_zyx: tuple[int, int, int]
    tiles: tuple[BoxSample, ...]


@dataclass(frozen=True, slots=True)
class UnrolledPageSample:
    """``16 x H x W`` unrolled surface slab with exact focal-distance corrector supervision."""

    ct_u8: NDArray[np.uint8]  # shape (D, H, W), default (16, 256, 256)
    wrap_id: int
    u0_um: float
    v0_um: float
    step_uv_um: float
    step_d_um: float
    world_xyz_um: NDArray[np.float64]  # shape (D, H, W, 3) physical scanner coordinates
    # Exact focal-distance corrector ground truth (owner hook):
    focal_offset_gt_vox: NDArray[np.float64]  # (H, W) signed drift S_obs - S_true in depth voxels
    recto_depth_vox: NDArray[np.float64]  # (H, W) recto center depth index inside [0, D)
    verso_depth_vox: NDArray[np.float64]  # (H, W) verso center depth index inside [0, D)
    neighbor_wrap_mask: NDArray[np.bool_]  # (D, H, W) True where voxel hits wrap != target wrap
    wrap_id_grid: NDArray[np.int16]  # (D, H, W) exact decoded wrap owner at every slab voxel
    ply_grid: NDArray[np.int8]  # (D, H, W) exact PlyKind at every slab voxel


# === Analytical labels & difficulty ===


def _compute_v2_label_extras(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    st: StratigraphyEval,
    gap_um: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.uint32],
]:
    """Compute exact V2 surface tilt, stretch/shear metrics, and ``RegimeFlags`` bitmask."""
    rec = scroll.recipe
    tilt_deg = np.degrees(np.arcsin(np.clip(np.abs(st.normal_zyx[:, 0]), 0.0, 1.0)))
    r_eff = np.maximum(dec.r_ref_um, 500.0)
    g_u = r_eff[:, None] * dec.grad_phi_xyz
    g_v = dec.grad_z_ref_xyz
    gu_n = np.maximum(np.linalg.norm(g_u, axis=1), _EPS)
    gv_n = np.maximum(np.linalg.norm(g_v, axis=1), _EPS)
    stretch_u = 1.0 / gu_n
    stretch_v = 1.0 / gv_n
    shear_uv = np.sum(g_u * g_v, axis=1) / (gu_n * gv_n)

    bits = np.zeros(dec.lam.size, dtype=np.uint32)
    ply = st.ply_kind
    in_pk = (dec.d_pocket_um < 0.0) & ((dec.d_outside_um > 0.0) | (dec.d_removed_um > 0.0))
    flag_pairs: tuple[tuple[RegimeFlags, NDArray[np.bool_]], ...] = (
        (RegimeFlags.FUSED, st.intact_material_mask & (gap_um < 40.0)),
        (RegimeFlags.LOOSE, st.intact_material_mask & (gap_um >= 80.0)),
        (RegimeFlags.KINK_BAND, dec.kink_mask),
        (RegimeFlags.HAIRPIN_HINGE, st.hinge_mask),
        (RegimeFlags.DELAM_CAVERN, dec.s_cavern_id >= 0),
        (RegimeFlags.BRECCIA_PLUG, ply == int(PlyKind.BRECCIA)),
        (RegimeFlags.DETACHED_FLAKE, ply == int(PlyKind.FLAKE)),
        (RegimeFlags.TORN_TONGUE, ply == int(PlyKind.TONGUE)),
        (RegimeFlags.STEEP_TILT, tilt_deg >= 30.0),
        (RegimeFlags.FAULT_ZONE, dec.in_fracture_gap | (dec.fault_cover_mask != 0)),
        (RegimeFlags.STRIPPED_EDGE, ply == int(PlyKind.STRIPPED)),
        (RegimeFlags.RIND, ply == int(PlyKind.RIND)),
        (RegimeFlags.ANVIL_ZONE, dec.in_anvil),
        (RegimeFlags.MACRO_KINK, dec.kunit_band_mask != 0),
        (RegimeFlags.CORRUGATED, dec.kink_mask & (tilt_deg >= 12.0)),
        (
            RegimeFlags.TELESCOPED_END,
            (dec.z_ref_um < rec.active_z_lo_um + 4000.0)
            | (dec.z_ref_um > rec.active_z_hi_um - 4000.0),
        ),
        (RegimeFlags.POCKET, in_pk),
        (RegimeFlags.B_FOLD, dec.in_b_fold),
        (RegimeFlags.B_VOID, dec.in_b_void),
        (
            RegimeFlags.HINGE_BROKEN,
            st.hinge_broken_mask
            if st.hinge_broken_mask is not None
            else np.zeros(dec.lam.size, dtype=np.bool_),
        ),
        (
            RegimeFlags.CRACK_ZONE,
            st.crack_zone_mask
            if st.crack_zone_mask is not None
            else np.zeros(dec.lam.size, dtype=np.bool_),
        ),
        (
            RegimeFlags.MARGIN,
            st.hull_mask & ((dec.d_outside_um > 0.0) | (dec.d_removed_um > 0.0)),
        ),
    )
    for flag, mask in flag_pairs:
        bits |= np.where(mask, np.uint32(int(flag)), np.uint32(0))
    return tilt_deg, stretch_u, stretch_v, shear_uv, bits


def decode_labels_for_coords(
    scroll: ProceduralScroll,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    voxel_um: float,
) -> tuple[VoxelLabels, RegionDifficulty]:
    """Decode exact analytical ``VoxelLabels`` and ``RegionDifficulty`` on arbitrary coordinates."""
    shape = x_um.shape
    dec, st = scroll.decode_xyz(x_um.ravel(), y_um.ravel(), z_um.ravel())

    # Noise-free directional Nyquist + gap resolvability criterion (strictly monotone in voxel_um!)
    gap_um = st.w_air_lo_um + st.w_air_hi_um
    # Sheet is resolved when voxel pitch resolves both sheet thickness and inter-wrap air gap
    is_res = (
        st.intact_material_mask
        & (voxel_um <= 0.48 * st.slot_width_um)
        & (voxel_um <= 1.25 * np.maximum(gap_um, 1.0))
        & (voxel_um <= 1.60 * st.t_ply_um)
    )
    tilt_deg, stretch_u, stretch_v, shear_uv, regime_bits = _compute_v2_label_extras(
        scroll, dec, st, gap_um
    )

    labels = VoxelLabels(
        wrap_id=st.wrap_id.reshape(shape),
        piece_id=st.piece_id.astype(np.int32).reshape(shape),
        ply=st.ply_kind.reshape(shape),
        u_um=st.u_um.reshape(shape),
        v_um=st.v_um.reshape(shape),
        theta_rad=st.theta_rad.reshape(shape),
        n_um=st.n_um.reshape(shape),
        normal_zyx=st.normal_zyx.reshape((*shape, 3)),
        sdf_um=st.sdf_um.reshape(shape),
        crack=st.crack_mask.reshape(shape),
        delam=st.delam_mask.reshape(shape),
        hinge=st.hinge_mask.reshape(shape),
        kollesis=st.kollesis_mask.reshape(shape),
        hull_mask=st.hull_mask.reshape(shape),
        is_resolved=is_res.reshape(shape),
        z_c_um=dec.z_c_um.reshape(shape),
        source_wrap_id=st.source_wrap_id.reshape(shape),
        fault_side_mask=dec.fault_side_mask.reshape(shape),
        fault_cover_mask=dec.fault_cover_mask.reshape(shape),
        kunit_band_mask=dec.kunit_band_mask.reshape(shape),
        kunit_side_mask=dec.kunit_side_mask.reshape(shape),
        overlay_kind=st.overlay_kind.reshape(shape),
        overlay_id=st.overlay_id.reshape(shape),
        pocket_id=dec.pocket_id.reshape(shape),
        cavern_id=dec.s_cavern_id.astype(np.int16).reshape(shape),
        cavern_floor_wrap=dec.s_cavern_floor_wrap.astype(np.int16).reshape(shape),
        cavern_roof_wrap=dec.s_cavern_roof_wrap.astype(np.int16).reshape(shape),
        free_end_dist_um=st.free_end_dist_um.reshape(shape),
        tilt_deg=tilt_deg.reshape(shape),
        stretch_u=stretch_u.reshape(shape),
        stretch_v=stretch_v.reshape(shape),
        shear_uv=shear_uv.reshape(shape),
        regime_bits=regime_bits.reshape(shape),
        fracture_mate_kind=(
            st.fracture_mate_kind
            if st.fracture_mate_kind is not None
            else np.zeros(st.wrap_id.size, dtype=np.int8)
        ).reshape(shape),
        fracture_mate_event=(
            st.fracture_mate_event
            if st.fracture_mate_event is not None
            else np.full(st.wrap_id.size, -1, dtype=np.int32)
        ).reshape(shape),
        fracture_mate_bank=(
            st.fracture_mate_bank
            if st.fracture_mate_bank is not None
            else np.full(st.wrap_id.size, -1, dtype=np.int8)
        ).reshape(shape),
    )

    denom = float(max(1, int(np.count_nonzero(st.hull_mask))))
    tight_f = float(np.count_nonzero(st.intact_material_mask & (gap_um < 28.0))) / denom
    hinge_f = float(np.count_nonzero(st.hinge_mask)) / denom
    fault_f = float(np.count_nonzero(dec.in_fracture_gap & st.hull_mask)) / denom
    delam_f = float(np.count_nonzero(st.delam_mask)) / denom
    kol_f = float(np.count_nonzero(st.kollesis_mask)) / denom
    min_f = float(np.count_nonzero((dec.cavity_id >= 0) & st.hull_mask)) / denom
    crack_f = float(np.count_nonzero(st.crack_mask)) / denom

    tags: list[HardCaseTag] = []
    if tight_f > 0.08:
        tags.append(HardCaseTag.TIGHT_CONTACT)
    if hinge_f > 0.05:
        tags.append(HardCaseTag.HAIRPIN_HINGE)
    if fault_f > 0.005:
        tags.append(HardCaseTag.SHEAR_FAULT)
    if delam_f > 0.05:
        tags.append(HardCaseTag.DELAM)
    if kol_f > 0.03:
        tags.append(HardCaseTag.KOLLESIS)
    if min_f > 0.01:
        tags.append(HardCaseTag.MINERAL_OCCLUSION)
    if crack_f > 0.01:
        tags.append(HardCaseTag.CRACK_END)

    score = min(
        1.0,
        1.5 * tight_f
        + 1.8 * hinge_f
        + 4.0 * fault_f
        + 1.2 * delam_f
        + 1.5 * kol_f
        + 2.5 * min_f
        + 2.5 * crack_f,
    )
    diff = RegionDifficulty(
        tight_contact_frac=tight_f,
        hairpin_hinge_frac=hinge_f,
        shear_fault_frac=fault_f,
        delam_frac=delam_f,
        kollesis_frac=kol_f,
        mineral_occlusion_frac=min_f,
        crack_end_frac=crack_f,
        difficulty_score=score,
        tags=tuple(tags),
    )
    return labels, diff


# === ScrollSampler ===


class ScrollSampler:
    """Multi-scale coherent sampler backed by one ``ProceduralScroll`` and disk cache.

    Examples:
        >>> from vesuvius_ct_synth.scroll import (
        ...     MorphologyFamily, ProceduralScroll, sample_scroll_recipe
        ... )
        >>> rec = sample_scroll_recipe(MorphologyFamily.CYLINDER, 21)
        >>> sc = ProceduralScroll.build(rec)
        >>> smp = ScrollSampler(sc)
        >>> b = smp.box(level=4, origin_zyx=(500, 150, 150), shape_zyx=(8, 16, 16))
        >>> b.ct_u8.shape == (8, 16, 16) and b.labels is not None
        True
    """

    def __init__(
        self,
        scroll: ProceduralScroll,
        *,
        cache: BoundedScrollDiskCache | None = None,
        profile: ScanProfile | None = None,
        kernels: KernelTables | None = None,
        options: RenderOptions = DEFAULT_RENDER_OPTIONS,
        brick_edge: int = CANONICAL_BRICK_EDGE,
    ) -> None:
        self._scroll = scroll
        self._cache = cache
        self._profile = (
            scan_profile_for(scroll.recipe.lattice.scroll) if profile is None else profile
        )
        self._kernels = self._load_or_build_kernels(kernels)
        self._options = options
        self._brick_edge = brick_edge
        self._seed = scroll.recipe.seed
        self._prof_name = self._profile.scroll.value
        if self._cache is not None and self._cache.enabled:
            self._pin_scroll_blob()

    @property
    def scroll(self) -> ProceduralScroll:
        """Underlying immutable procedural scroll."""
        return self._scroll

    @property
    def profile(self) -> ScanProfile:
        """Scan profile used for rendering."""
        return self._profile

    @property
    def kernels(self) -> KernelTables:
        """Precomputed 1D system marginal kernel tables."""
        return self._kernels

    def _load_or_build_kernels(self, kernels: KernelTables | None) -> KernelTables:
        if kernels is not None:
            return kernels
        if self._cache is None or not self._cache.enabled:
            return build_kernel_tables(self._profile)
        key = ScrollCacheKey(
            epoch=self._cache.epoch,
            profile=self._profile.scroll.value,
            seed=0,
            kind=ScrollArtifactKind.KERNEL_TABLES,
            level=0,
            brick_zyx=(0, 0, 0),
        )
        raw = self._cache.get_or_compute(
            key, lambda: build_kernel_tables(self._profile).to_bytes(), pinned=True
        )
        return KernelTables.from_bytes(raw)

    def _pin_scroll_blob(self) -> None:
        assert self._cache is not None
        key = ScrollCacheKey(
            epoch=self._cache.epoch,
            profile=self._prof_name,
            seed=self._seed,
            kind=ScrollArtifactKind.SCROLL_BLOB,
            level=0,
            brick_zyx=(0, 0, 0),
        )
        if self._cache.get_bytes(key) is None:
            self._cache.put_bytes(
                key,
                self._scroll.to_bytes(),
                cost_s=max(0.05, self._scroll.report.build_seconds),
                pinned=False,
            )

    def whole(self, level: int) -> NDArray[np.uint8]:
        """Render or fetch from disk cache the full-scroll ``uint8`` volume at ``L5`` or ``L4``."""
        if level not in (4, 5):
            raise ValueError(f"whole() supports level 4 or 5, got {level}")
        shape = self._scroll.recipe.lattice.shape_at_level(level)
        if self._cache is None or not self._cache.enabled:
            return render_whole_scroll_level(
                self._scroll,
                level=level,
                profile=self._profile,
                kernels=self._kernels,
                options=self._options,
            )
        kind = ScrollArtifactKind.WHOLE_L5 if level == 5 else ScrollArtifactKind.WHOLE_L4
        key = ScrollCacheKey(
            epoch=self._cache.epoch,
            profile=self._prof_name,
            seed=self._seed,
            kind=kind,
            level=level,
            brick_zyx=(0, 0, 0),
        )
        return self._cache.get_or_compute_u8_array(
            key,
            shape,
            lambda: render_whole_scroll_level(
                self._scroll,
                level=level,
                profile=self._profile,
                kernels=self._kernels,
                options=self._options,
            ),
        )

    def _get_canonical_brick(
        self,
        level: int,
        brick_zyx: tuple[int, int, int],
    ) -> NDArray[np.uint8]:
        be = self._brick_edge
        orig = (brick_zyx[0] * be, brick_zyx[1] * be, brick_zyx[2] * be)
        shape = (be, be, be)

        def _compute() -> NDArray[np.uint8]:
            arr = render_level_box(
                self._scroll,
                level=level,
                origin_zyx=orig,
                shape_zyx=shape,
                mode=RenderMode.FAST_DIRECT,
                output_mode=OutputMode.RELEASE_U8,
                profile=self._profile,
                kernels=self._kernels,
                options=self._options,
            )
            return np.asarray(arr, dtype=np.uint8)

        if self._cache is None or not self._cache.enabled:
            return _compute()
        key = ScrollCacheKey(
            epoch=self._cache.epoch,
            profile=self._prof_name,
            seed=self._seed,
            kind=ScrollArtifactKind.BRICK_CT,
            level=level,
            brick_zyx=brick_zyx,
        )
        return self._cache.get_or_compute_u8_array(key, shape, _compute)

    def _assemble_ct_from_bricks(
        self,
        level: int,
        origin_zyx: tuple[int, int, int],
        shape_zyx: tuple[int, int, int],
    ) -> NDArray[np.uint8]:
        """Assemble any box from canonical scanner-aligned bricks (guarantees C4 bit-identity)."""
        z0, y0, x0 = origin_zyx
        dz, dy, dx = shape_zyx
        if z0 < 0 or y0 < 0 or x0 < 0:
            raise ValueError(f"origin_zyx must be non-negative, got {origin_zyx}")
        # Fast path: slice directly from cached whole L5/L4 volume if already resident
        if self._cache is not None and self._cache.enabled and level in (4, 5):
            kind = ScrollArtifactKind.WHOLE_L5 if level == 5 else ScrollArtifactKind.WHOLE_L4
            wkey = ScrollCacheKey(
                self._cache.epoch, self._prof_name, self._seed, kind, level, (0, 0, 0)
            )
            wraw = self._cache.get_bytes(wkey)
            if wraw is not None:
                wshape = self._scroll.recipe.lattice.shape_at_level(level)
                if z0 + dz <= wshape[0] and y0 + dy <= wshape[1] and x0 + dx <= wshape[2]:
                    vol = np.frombuffer(wraw, dtype=np.uint8).reshape(wshape)
                    return vol[z0 : z0 + dz, y0 : y0 + dy, x0 : x0 + dx].copy()

        be = self._brick_edge
        out = np.empty(shape_zyx, dtype=np.uint8)
        bz0, bz1 = z0 // be, (z0 + dz - 1) // be
        by0, by1 = y0 // be, (y0 + dy - 1) // be
        bx0, bx1 = x0 // be, (x0 + dx - 1) // be

        for bz in range(bz0, bz1 + 1):
            for by in range(by0, by1 + 1):
                for bx in range(bx0, bx1 + 1):
                    brick = self._get_canonical_brick(level, (bz, by, bx))
                    lz0 = max(z0, bz * be)
                    lz1 = min(z0 + dz, (bz + 1) * be)
                    ly0 = max(y0, by * be)
                    ly1 = min(y0 + dy, (by + 1) * be)
                    lx0 = max(x0, bx * be)
                    lx1 = min(x0 + dx, (bx + 1) * be)
                    out[lz0 - z0 : lz1 - z0, ly0 - y0 : ly1 - y0, lx0 - x0 : lx1 - x0] = brick[
                        lz0 - bz * be : lz1 - bz * be,
                        ly0 - by * be : ly1 - by * be,
                        lx0 - bx * be : lx1 - bx * be,
                    ]
        return out

    def box(
        self,
        *,
        level: int,
        origin_zyx: tuple[int, int, int],
        shape_zyx: tuple[int, int, int],
        with_labels: bool = True,
    ) -> BoxSample:
        """Fetch an arbitrary-size CT crop at ``level`` (with optional labels & difficulty)."""
        pitch = self._scroll.recipe.lattice.voxel_um_at_level(level)
        dz, dy, dx = shape_zyx
        # Use canonical brick caching for volumetric crops; render thin full-FOV slabs directly
        # (bit-identical via globally keyed noise & stateless fields, avoids 64x brick over-render)
        is_thin_wide = (min(dz, dy, dx) <= self._brick_edge // 2) and (
            max(dz, dy, dx) > 2 * self._brick_edge
        )
        if self._cache is not None and self._cache.enabled and not is_thin_wide:
            ct_u8 = self._assemble_ct_from_bricks(level, origin_zyx, shape_zyx)
        else:
            raw = render_level_box(
                self._scroll,
                level=level,
                origin_zyx=origin_zyx,
                shape_zyx=shape_zyx,
                mode=RenderMode.FAST_DIRECT,
                output_mode=OutputMode.RELEASE_U8,
                profile=self._profile,
                kernels=self._kernels,
                options=self._options,
            )
            ct_u8 = np.asarray(raw, dtype=np.uint8)

        labels: VoxelLabels | None = None
        diff: RegionDifficulty | None = None
        if with_labels:
            z0, y0, x0 = origin_zyx
            dz, dy, dx = shape_zyx
            z_1d = (np.arange(z0, z0 + dz, dtype=np.float64) + 0.5) * pitch
            y_1d = (np.arange(y0, y0 + dy, dtype=np.float64) + 0.5) * pitch
            x_1d = (np.arange(x0, x0 + dx, dtype=np.float64) + 0.5) * pitch
            zg, yg, xg = np.meshgrid(z_1d, y_1d, x_1d, indexing="ij")
            labels, diff = decode_labels_for_coords(
                self._scroll, x_um=xg, y_um=yg, z_um=zg, voxel_um=pitch
            )
        return BoxSample(
            ct_u8=ct_u8,
            level=level,
            voxel_um=pitch,
            origin_zyx=origin_zyx,
            labels=labels,
            difficulty=diff,
        )

    def grid(
        self,
        *,
        origin_um_zyx: tuple[float, float, float],
        axis_z_um_zyx: tuple[float, float, float],
        axis_y_um_zyx: tuple[float, float, float],
        axis_x_um_zyx: tuple[float, float, float],
        shape_zyx: tuple[int, int, int],
        with_labels: bool = True,
    ) -> BoxSample:
        """Render an arbitrary oriented/oblique/stretched 3D grid at continuous resolution."""
        dz, dy, dx = shape_zyx
        iz = np.arange(dz, dtype=np.float64)[:, None, None]
        iy = np.arange(dy, dtype=np.float64)[None, :, None]
        ix = np.arange(dx, dtype=np.float64)[None, None, :]
        oz0, oy0, ox0 = origin_um_zyx
        az, ay, ax = axis_z_um_zyx, axis_y_um_zyx, axis_x_um_zyx
        zg = oz0 + iz * az[0] + iy * ay[0] + ix * ax[0]
        yg = oy0 + iz * az[1] + iy * ay[1] + ix * ax[1]
        xg = ox0 + iz * az[2] + iy * ay[2] + ix * ax[2]
        hz = math.sqrt(sum(v * v for v in axis_z_um_zyx))
        hy = math.sqrt(sum(v * v for v in axis_y_um_zyx))
        hx = math.sqrt(sum(v * v for v in axis_x_um_zyx))
        vox_eff = (hx * hy * hz) ** (1.0 / 3.0)
        raw = render_arbitrary_grid(
            self._scroll,
            x_um=xg,
            y_um=yg,
            z_um=zg,
            edge_xyz_um=(hx, hy, hz),
            profile=self._profile,
            kernels=self._kernels,
            options=self._options,
            output_mode=OutputMode.RELEASE_U8,
        )
        ct_u8 = np.asarray(raw, dtype=np.uint8)
        labels, diff = (
            decode_labels_for_coords(self._scroll, x_um=xg, y_um=yg, z_um=zg, voxel_um=vox_eff)
            if with_labels
            else (None, None)
        )
        return BoxSample(
            ct_u8=ct_u8,
            level=None,
            voxel_um=vox_eff,
            origin_zyx=None,
            labels=labels,
            difficulty=diff,
        )

    def plane(
        self,
        *,
        center_um_zyx: tuple[float, float, float],
        u_axis_zyx: tuple[float, float, float],
        v_axis_zyx: tuple[float, float, float],
        shape_hw: tuple[int, int],
        step_um: float,
        with_labels: bool = True,
    ) -> PlaneSample:
        """Render an arbitrary 2D oblique plane centered at ``center_um_zyx``."""
        h, w = shape_hw
        un = math.sqrt(sum(v * v for v in u_axis_zyx))
        vn = math.sqrt(sum(v * v for v in v_axis_zyx))
        ua = tuple(v / max(un, _EPS) * step_um for v in u_axis_zyx)
        va = tuple(v / max(vn, _EPS) * step_um for v in v_axis_zyx)
        iu = (np.arange(h, dtype=np.float64) - 0.5 * float(h - 1))[:, None]
        iv = (np.arange(w, dtype=np.float64) - 0.5 * float(w - 1))[None, :]
        zg = center_um_zyx[0] + iu * ua[0] + iv * va[0]
        yg = center_um_zyx[1] + iu * ua[1] + iv * va[1]
        xg = center_um_zyx[2] + iu * ua[2] + iv * va[2]
        raw = render_arbitrary_grid(
            self._scroll,
            x_um=xg,
            y_um=yg,
            z_um=zg,
            edge_xyz_um=(step_um, step_um, step_um),
            profile=self._profile,
            kernels=self._kernels,
            options=self._options,
            output_mode=OutputMode.RELEASE_U8,
        )
        labels = (
            decode_labels_for_coords(self._scroll, x_um=xg, y_um=yg, z_um=zg, voxel_um=step_um)[0]
            if with_labels
            else None
        )
        return PlaneSample(
            ct_u8=np.asarray(raw, dtype=np.uint8),
            step_um=step_um,
            center_um=center_um_zyx,
            labels=labels,
        )

    def pyramid(
        self,
        *,
        center_um_zyx: tuple[float, float, float],
        levels: Sequence[int] = (4, 2, 1, 0),
        shape_zyx: tuple[int, int, int] = (64, 64, 64),
        with_labels: bool = True,
    ) -> PyramidSample:
        """Sample concentric multi-scale contexts centered on one physical 3D landmark."""
        cz, cy, cx = center_um_zyx
        dz, dy, dx = shape_zyx
        boxes: list[BoxSample] = []
        for lvl in levels:
            pitch = self._scroll.recipe.lattice.voxel_um_at_level(lvl)
            z_dim, y_dim, x_dim = self._scroll.recipe.lattice.shape_at_level(lvl)
            oz = max(0, min(z_dim - dz, int(math.floor(cz / pitch)) - dz // 2))
            oy = max(0, min(y_dim - dy, int(math.floor(cy / pitch)) - dy // 2))
            ox = max(0, min(x_dim - dx, int(math.floor(cx / pitch)) - dx // 2))
            boxes.append(
                self.box(
                    level=lvl,
                    origin_zyx=(oz, oy, ox),
                    shape_zyx=shape_zyx,
                    with_labels=with_labels,
                )
            )
        return PyramidSample(
            center_um_zyx=center_um_zyx,
            levels=tuple(levels),
            boxes=tuple(boxes),
        )

    def tile_chain(
        self,
        *,
        level: int,
        origin_zyx: tuple[int, int, int],
        shape_zyx: tuple[int, int, int],
        step_zyx: tuple[int, int, int],
        n_tiles: int,
        with_labels: bool = True,
    ) -> TileChainSample:
        """Sample a directional chain of overlapping 3D bricks for cross-chunk stitching."""
        tiles: list[BoxSample] = []
        for i in range(n_tiles):
            orig = (
                origin_zyx[0] + i * step_zyx[0],
                origin_zyx[1] + i * step_zyx[1],
                origin_zyx[2] + i * step_zyx[2],
            )
            tiles.append(
                self.box(level=level, origin_zyx=orig, shape_zyx=shape_zyx, with_labels=with_labels)
            )
        return TileChainSample(level=level, step_zyx=step_zyx, tiles=tuple(tiles))

    def page(
        self,
        *,
        wrap_id: int,
        u0_um: float,
        v0_um: float,
        shape_duv: tuple[int, int, int] = (16, 256, 256),
        step_uv_um: float | None = None,
        step_d_um: float | None = None,
        drift_amp_vox: float = 1.4,
        drift_seed: int = 0,
        with_slab_labels: bool = True,
    ) -> UnrolledPageSample:
        """Unroll a ``(D, H, W)`` surface page directly from the 3D scroll + focal-distance GT."""
        d_cnt, h_cnt, w_cnt = shape_duv
        l0_pitch = self._scroll.recipe.lattice.voxel_um_l0
        duv = l0_pitch if step_uv_um is None else step_uv_um
        dd = l0_pitch if step_d_um is None else step_d_um

        # Construct unwrapped (u, v) surface grid and invert U(theta) -> (r_ref, phi_ref)
        v_1d = v0_um + np.arange(h_cnt, dtype=np.float64) * duv
        u_1d = u0_um + np.arange(w_cnt, dtype=np.float64) * duv
        vg, ug = np.meshgrid(v_1d, u_1d, indexing="ij")  # (H, W)

        kin = self._scroll.kinematics
        th_grid = np.interp(
            ug.ravel(),
            kin.spiral.arc_u_table,
            np.linspace(0.0, kin.spiral.arc_theta_max, kin.spiral.arc_u_table.size),
        )
        phi_ref = np.mod(th_grid, _TWO_PI)
        q_target = float(wrap_id) + phi_ref / _TWO_PI
        r_ref, _ = kin.spiral.r_of_q(q_target)
        z_ref = vg.ravel()

        # Map nominal mid-surface into world coordinates & evaluate exact sheet normal + thickness
        xw, yw, zw = self._scroll.forward_xyz(r_ref, phi_ref, z_ref)
        _, st_mid = self._scroll.decode_xyz(xw, yw, zw)
        # Shift onto exact analytical sheet midplane (guarded on caverns/faults/tears)
        nz = st_mid.normal_zyx[:, 0]
        ny = st_mid.normal_zyx[:, 1]
        nx = st_mid.normal_zyx[:, 2]
        n_shift = np.where(st_mid.wrap_id == wrap_id, st_mid.n_um, 0.0)
        true_z = zw - n_shift * nz
        true_y = yw - n_shift * ny
        true_x = xw - n_shift * nx

        # Smooth simulated observation surface focal drift S_obs - S_true (in depth voxels)
        if drift_amp_vox > 0.0:
            w_arr = np.full(ug.size, wrap_id, dtype=np.int64)
            drift_raw = smooth_sheet_field_f64(
                self._seed + drift_seed,
                FieldChannel.SHEET_CRINKLE_LOCAL,
                w_arr,
                ug.ravel(),
                vg.ravel(),
                cell_u_um=1400.0,
                cell_v_um=1400.0,
                sub_salt=77,
            )
            focal_offset_vox = (drift_amp_vox * np.tanh(0.75 * drift_raw)).reshape(h_cnt, w_cnt)
        else:
            focal_offset_vox = np.zeros((h_cnt, w_cnt), dtype=np.float64)

        obs_shift_um = focal_offset_vox.ravel() * dd
        obs_z = true_z + obs_shift_um * nz
        obs_y = true_y + obs_shift_um * ny
        obs_x = true_x + obs_shift_um * nx

        # Sweep D depth slices centered at (D - 1) / 2 along local sheet normal
        mid_idx = 0.5 * float(d_cnt - 1)
        d_offsets_um = (np.arange(d_cnt, dtype=np.float64) - mid_idx) * dd  # (D,)
        slab_z = (obs_z[None, :] + d_offsets_um[:, None] * nz[None, :]).reshape(d_cnt, h_cnt, w_cnt)
        slab_y = (obs_y[None, :] + d_offsets_um[:, None] * ny[None, :]).reshape(d_cnt, h_cnt, w_cnt)
        slab_x = (obs_x[None, :] + d_offsets_um[:, None] * nx[None, :]).reshape(d_cnt, h_cnt, w_cnt)

        # Evaluate exact CT intensities directly from the 3D scroll volume (same material + noise!)
        ct_raw = render_arbitrary_grid(
            self._scroll,
            x_um=slab_x,
            y_um=slab_y,
            z_um=slab_z,
            edge_xyz_um=(duv, duv, dd),
            profile=self._profile,
            kernels=self._kernels,
            options=self._options,
            output_mode=OutputMode.RELEASE_U8,
        )
        # Decode exact wrap ownership & ply labels throughout the slab when requested
        if with_slab_labels:
            _, st_slab = self._scroll.decode_xyz(slab_x.ravel(), slab_y.ravel(), slab_z.ravel())
            wrap_grid = st_slab.wrap_id.reshape(d_cnt, h_cnt, w_cnt)
            ply_grid = st_slab.ply_kind.reshape(d_cnt, h_cnt, w_cnt)
            neighbor_mask = (wrap_grid >= 0) & (wrap_grid != wrap_id)
        else:
            wrap_grid = np.broadcast_to(
                st_mid.wrap_id.reshape(1, h_cnt, w_cnt), (d_cnt, h_cnt, w_cnt)
            ).copy()
            ply_grid = np.broadcast_to(
                st_mid.ply_kind.reshape(1, h_cnt, w_cnt), (d_cnt, h_cnt, w_cnt)
            ).copy()
            neighbor_mask = np.zeros((d_cnt, h_cnt, w_cnt), dtype=np.bool_)

        # Exact recto & verso center depths inside [0, D) accounting for focal_offset_gt_vox
        half_dl_vox = (0.5 * st_mid.w_delam_um.reshape(h_cnt, w_cnt)) / dd
        half_ply_vox = (0.5 * st_mid.t_ply_um.reshape(h_cnt, w_cnt)) / dd
        true_center_vox = mid_idx - focal_offset_vox
        recto_depth = true_center_vox - half_dl_vox - half_ply_vox
        verso_depth = true_center_vox + half_dl_vox + half_ply_vox

        world_xyz = np.stack([slab_x, slab_y, slab_z], axis=-1)
        return UnrolledPageSample(
            ct_u8=np.asarray(ct_raw, dtype=np.uint8),
            wrap_id=wrap_id,
            u0_um=u0_um,
            v0_um=v0_um,
            step_uv_um=duv,
            step_d_um=dd,
            world_xyz_um=world_xyz,
            focal_offset_gt_vox=focal_offset_vox,
            recto_depth_vox=recto_depth,
            verso_depth_vox=verso_depth,
            neighbor_wrap_mask=neighbor_mask,
            wrap_id_grid=wrap_grid,
            ply_grid=ply_grid,
        )


# === ScrollStreamDataset ===


class ScrollStreamDataset:
    """Cache-aware multi-scale training stream maximizing canonical brick reuse ``R``."""

    def __init__(
        self,
        sampler: ScrollSampler,
        *,
        level: int = 0,
        shape_zyx: tuple[int, int, int] = (64, 64, 64),
        reuse_per_anchor: int = 4,
        min_difficulty: float = 0.0,
    ) -> None:
        self._sampler = sampler
        self._level = level
        self._shape = shape_zyx
        self._reuse = max(1, reuse_per_anchor)
        self._min_diff = min_difficulty

    def iter_samples(self, n_samples: int, rng: np.random.Generator) -> Iterator[BoxSample]:
        """Yield ``n_samples`` crops with local brick reuse and optional hard-case mining."""
        rec = self._sampler.scroll.recipe
        pitch = rec.lattice.voxel_um_at_level(self._level)
        z_dim, y_dim, x_dim = rec.lattice.shape_at_level(self._level)
        dz, dy, dx = self._shape
        z_lo = max(0, int(rec.active_z_lo_um / pitch) + 2)
        z_hi = max(z_lo + 1, min(z_dim - dz - 1, int(rec.active_z_hi_um / pitch) - dz - 2))
        cx, cy = rec.lattice.center_xy_um()
        cy_v, cx_v = int(cy / pitch), int(cx / pitch)
        rad_v = max(4, int(0.65 * rec.r_outer_um / pitch))

        emitted = 0
        attempts = 0
        max_attempts = max(20, n_samples * 6)
        while emitted < n_samples and attempts < max_attempts:
            az = int(rng.integers(z_lo, max(z_lo + 1, z_hi)))
            ay = max(0, min(y_dim - dy, cy_v + int(rng.integers(-rad_v, rad_v + 1)) - dy // 2))
            ax = max(0, min(x_dim - dx, cx_v + int(rng.integers(-rad_v, rad_v + 1)) - dx // 2))
            for _ in range(self._reuse):
                if emitted >= n_samples or attempts >= max_attempts:
                    break
                attempts += 1
                oz = max(0, min(z_dim - dz, az + int(rng.integers(-8, 9))))
                oy = max(0, min(y_dim - dy, ay + int(rng.integers(-8, 9))))
                ox = max(0, min(x_dim - dx, ax + int(rng.integers(-8, 9))))
                sample = self._sampler.box(
                    level=self._level,
                    origin_zyx=(oz, oy, ox),
                    shape_zyx=self._shape,
                    with_labels=True,
                )
                if (
                    sample.difficulty is not None
                    and sample.difficulty.difficulty_score >= self._min_diff
                ):
                    emitted += 1
                    yield sample
