"""High-level ergonomic Python SDK spanning whole scrolls, multi-size cubes, surfaces, and ink.

Wraps the procedural whole-scroll continuum engine, the 23-parameter XPBD local dual-view
generator, and the stateless 3D ancient ink twin engine behind concise, typed helpers.

File map:
- Types & landmark selection: ScrollSlices, LandmarkPoint, pick_intact_landmark.
- Whole-scroll & multi-scale API: build_scroll, render_whole_scroll_slices, sample_cube,
  sample_scale_cascade, sample_unrolled_surface.
- Local XPBD & ink twin API: simulate_dual_view_cube, simulate_ink_twins.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.acquisition import build_reference_noise_bank
from vesuvius_ct_synth.engine import (
    AcquisitionMode,
    ConsolidatedSimResult,
    default_population_prior,
    sample_volume_params,
    simulate_consolidated_volume,
)
from vesuvius_ct_synth.ink.field import (
    InkTwinVolume,
    render_inked_volume_and_twins,
    sample_ink_recipe,
)
from vesuvius_ct_synth.ink.spec import InkFamily, InkTwinKind, PerturbationTier
from vesuvius_ct_synth.native_build import native_cache_dir
from vesuvius_ct_synth.presets import ScrollPreset, default_scan_metadata
from vesuvius_ct_synth.scan.pyramid import (
    OutputMode,
    RenderMode,
    RenderOptions,
    render_level_box,
)
from vesuvius_ct_synth.scroll.scroll import ProceduralScroll
from vesuvius_ct_synth.scroll.spec import (
    GeometryVersion,
    MorphologyFamily,
    sample_scroll_recipe,
)
from vesuvius_ct_synth.views.cache import BoundedScrollDiskCache
from vesuvius_ct_synth.views.sampler import (
    BoxSample,
    ScrollSampler,
    UnrolledPageSample,
)

# === Types & landmark selection ===

DEFAULT_RENDER_OPTS: Final[RenderOptions] = RenderOptions(
    include_noise=True,
    include_cupping_rings=True,
    include_micro_texture=True,
    include_minerals=True,
    use_system_marginal=True,
    refine_boundaries=False,
    use_native_accel=True,
    ome_zarr_pool=False,
)


@dataclass(frozen=True, slots=True)
class ScrollSlices:
    """Whole-scroll orthogonal CT cross-sections rendered from one procedural scroll."""

    morphology: MorphologyFamily
    seed: int
    xy_u8: NDArray[np.uint8]
    xz_u8: NDArray[np.uint8]
    yz_u8: NDArray[np.uint8]
    level_xy: int
    level_side: int
    voxel_um_xy: float
    voxel_um_side: float


@dataclass(frozen=True, slots=True)
class LandmarkPoint:
    """Physical mid-sheet 3D landmark inside an intact wrap of a procedural scroll."""

    z_um: float
    y_um: float
    x_um: float
    wrap_id: int
    u_um: float
    v_um: float


def _parse_morphology(name: str | MorphologyFamily) -> MorphologyFamily:
    if isinstance(name, MorphologyFamily):
        return name
    key = name.strip().lower()
    if key == "cylinder":
        return MorphologyFamily.CYLINDER
    if key == "pancake":
        return MorphologyFamily.PANCAKE
    raise ValueError(f"Unknown morphology {name!r}; expected 'cylinder' or 'pancake'")


def _parse_geometry_version(name: str | GeometryVersion) -> GeometryVersion:
    if isinstance(name, GeometryVersion):
        return name
    key = name.strip().lower()
    for member in GeometryVersion:
        if member.value == key:
            return member
    raise ValueError(f"Unknown geometry version {name!r}; expected 'v3', 'v4', or 'v5'")


def _parse_preset(name: str | ScrollPreset) -> ScrollPreset:
    if isinstance(name, ScrollPreset):
        return name
    key = name.strip().lower()
    for member in ScrollPreset:
        if member.value == key:
            return member
    raise ValueError(f"Unknown preset {name!r}; expected 'cylinder_9um' or 'pancake_9um'")


def _parse_ink_family(name: str | InkFamily) -> InkFamily:
    if isinstance(name, InkFamily):
        return name
    key = name.strip().lower()
    for member in InkFamily:
        if member.value == key:
            return member
    valid = ", ".join(m.value for m in InkFamily)
    raise ValueError(f"Unknown ink family {name!r}; expected one of: {valid}")


# === Whole-scroll & multi-scale API ===


def build_scroll(
    morphology: str | MorphologyFamily = MorphologyFamily.CYLINDER,
    *,
    seed: int = 9100,
    geometry: str | GeometryVersion = GeometryVersion.V5,
    cache_dir: Path | None = None,
    use_blob_cache: bool = True,
    audit_points: int = 1024,
) -> tuple[ProceduralScroll, ScrollSampler]:
    """Build or load a cached 3D procedural scroll and attach a multi-scale ``ScrollSampler``.

    Examples:
        >>> callable(build_scroll)
        True
    """
    fam = _parse_morphology(morphology)
    geom = _parse_geometry_version(geometry)
    blob_path = (
        native_cache_dir().parent
        / "scroll_blobs"
        / f"{fam.value}_{geom.value}_s{seed}.kscroll"
    )
    if use_blob_cache and blob_path.is_file():
        scroll = ProceduralScroll.from_bytes(blob_path.read_bytes())
    else:
        recipe = sample_scroll_recipe(fam, seed=seed, geometry_version=geom)
        scroll = ProceduralScroll.build(recipe, audit_points=audit_points)
        if use_blob_cache:
            blob_path.parent.mkdir(parents=True, exist_ok=True)
            blob_path.write_bytes(scroll.to_bytes())
    cache = BoundedScrollDiskCache(root=cache_dir) if cache_dir is not None else None
    sampler = ScrollSampler(scroll, cache=cache, options=DEFAULT_RENDER_OPTS)
    return scroll, sampler


def pick_intact_landmark(
    scroll: ProceduralScroll,
    *,
    wrap_frac: float | None = None,
    phi_rad: float | None = None,
    z_frac: float = 0.48,
) -> LandmarkPoint:
    """Locate an exact sheet midplane landmark inside an intact wrap of ``scroll``."""
    rec = scroll.recipe
    w_frac = (
        wrap_frac
        if wrap_frac is not None
        else (0.42 if rec.family is MorphologyFamily.CYLINDER else 0.60)
    )
    phi = (
        phi_rad
        if phi_rad is not None
        else (0.65 if rec.family is MorphologyFamily.CYLINDER else 0.15)
    )
    target_wrap = max(1, min(rec.n_turns - 2, int(round(w_frac * float(rec.n_turns)))))
    z_mark = rec.active_z_lo_um + z_frac * (rec.active_z_hi_um - rec.active_z_lo_um)
    q_mark = float(target_wrap) + phi / (2.0 * math.pi)
    r_arr, _ = scroll.kinematics.spiral.r_of_q(np.array([q_mark], dtype=np.float64))
    xw_a, yw_a, zw_a = scroll.forward_xyz(r_arr, np.array([phi]), np.array([z_mark]))
    xw, yw, zw = float(xw_a[0]), float(yw_a[0]), float(zw_a[0])

    _, st = scroll.decode_xyz(np.array([xw]), np.array([yw]), np.array([zw]))
    zw -= float(st.n_um[0]) * float(st.normal_zyx[0, 0])
    yw -= float(st.n_um[0]) * float(st.normal_zyx[0, 1])
    xw -= float(st.n_um[0]) * float(st.normal_zyx[0, 2])
    _, st = scroll.decode_xyz(np.array([xw]), np.array([yw]), np.array([zw]))
    return LandmarkPoint(
        z_um=zw,
        y_um=yw,
        x_um=xw,
        wrap_id=int(st.wrap_id[0]),
        u_um=float(st.u_um[0]),
        v_um=float(st.v_um[0]),
    )


def render_whole_scroll_slices(
    scroll: ProceduralScroll,
    *,
    level_xy: int = 2,
    level_side: int = 3,
    z_frac: float = 0.50,
    options: RenderOptions = DEFAULT_RENDER_OPTS,
) -> ScrollSlices:
    """Render full-scroll axial XY, longitudinal XZ, and sagittal YZ cross-sections."""
    lat = scroll.recipe.lattice
    sh_xy = lat.shape_at_level(level_xy)
    sh_side = lat.shape_at_level(level_side)
    z_idx = max(0, min(sh_xy[0] - 1, int(round(z_frac * float(sh_xy[0] - 1)))))

    xy_u8 = np.asarray(
        render_level_box(
            scroll,
            level=level_xy,
            origin_zyx=(z_idx, 0, 0),
            shape_zyx=(1, sh_xy[1], sh_xy[2]),
            mode=RenderMode.FAST_DIRECT,
            output_mode=OutputMode.RELEASE_U8,
            options=options,
        ),
        dtype=np.uint8,
    )[0]
    xz_u8 = np.asarray(
        render_level_box(
            scroll,
            level=level_side,
            origin_zyx=(0, sh_side[1] // 2, 0),
            shape_zyx=(sh_side[0], 1, sh_side[2]),
            mode=RenderMode.FAST_DIRECT,
            output_mode=OutputMode.RELEASE_U8,
            options=options,
        ),
        dtype=np.uint8,
    )[:, 0, :]
    yz_u8 = np.asarray(
        render_level_box(
            scroll,
            level=level_side,
            origin_zyx=(0, 0, sh_side[2] // 2),
            shape_zyx=(sh_side[0], sh_side[1], 1),
            mode=RenderMode.FAST_DIRECT,
            output_mode=OutputMode.RELEASE_U8,
            options=options,
        ),
        dtype=np.uint8,
    )[:, :, 0]
    return ScrollSlices(
        morphology=scroll.recipe.family,
        seed=scroll.recipe.seed,
        xy_u8=xy_u8,
        xz_u8=xz_u8,
        yz_u8=yz_u8,
        level_xy=level_xy,
        level_side=level_side,
        voxel_um_xy=lat.voxel_um_at_level(level_xy),
        voxel_um_side=lat.voxel_um_at_level(level_side),
    )


def sample_cube(
    sampler: ScrollSampler,
    *,
    level: int = 0,
    shape_zyx: tuple[int, int, int] = (128, 128, 128),
    origin_zyx: tuple[int, int, int] | None = None,
    with_labels: bool = True,
) -> BoxSample:
    """Sample a 3D rolled CT cube at any pyramid level with optional analytical 3D ground truth."""
    if origin_zyx is None:
        mark = pick_intact_landmark(sampler.scroll)
        lat = sampler.scroll.recipe.lattice
        pitch = lat.voxel_um_at_level(level)
        sh = lat.shape_at_level(level)
        dz, dy, dx = shape_zyx
        oz = max(0, min(sh[0] - dz, int(math.floor(mark.z_um / pitch)) - dz // 2))
        oy = max(0, min(sh[1] - dy, int(math.floor(mark.y_um / pitch)) - dy // 2))
        ox = max(0, min(sh[2] - dx, int(math.floor(mark.x_um / pitch)) - dx // 2))
        origin_zyx = (oz, oy, ox)
    return sampler.box(
        level=level,
        origin_zyx=origin_zyx,
        shape_zyx=shape_zyx,
        with_labels=with_labels,
    )


def sample_unrolled_surface(
    sampler: ScrollSampler,
    *,
    landmark: LandmarkPoint | None = None,
    shape_duv: tuple[int, int, int] = (16, 256, 256),
    drift_amp_vox: float = 1.5,
    drift_seed: int = 0,
    with_slab_labels: bool = False,
) -> UnrolledPageSample:
    """Extract an unrolled ``(D, H, W)`` papyrus surface slab with exact focal-offset GT."""
    mark = pick_intact_landmark(sampler.scroll) if landmark is None else landmark
    p0 = sampler.scroll.recipe.lattice.voxel_um_l0
    _, h_cnt, w_cnt = shape_duv
    return sampler.page(
        wrap_id=mark.wrap_id,
        u0_um=mark.u_um - 0.5 * float(w_cnt) * p0,
        v0_um=mark.v_um - 0.5 * float(h_cnt) * p0,
        shape_duv=shape_duv,
        drift_amp_vox=drift_amp_vox,
        drift_seed=drift_seed,
        with_slab_labels=with_slab_labels,
    )


# === Local XPBD & ink twin API ===


def simulate_dual_view_cube(
    preset: str | ScrollPreset = ScrollPreset.CYLINDER_9UM,
    *,
    seed: int = 42,
    interior_edge: int = 128,
    crop_margin: int = 16,
    extract_unrolled: bool = True,
    mode: AcquisitionMode = AcquisitionMode.FAST,
) -> ConsolidatedSimResult:
    """Run the 23-parameter XPBD local 3D cube + matched unrolled papyrus surface simulator."""
    pr = _parse_preset(preset)
    meta = default_scan_metadata(pr)
    prior = default_population_prior(meta)
    rng = np.random.default_rng(seed)
    vp = sample_volume_params(prior, rng)
    noise_banks = None
    if mode is AcquisitionMode.FAST:
        padded = interior_edge + 2 * crop_margin
        acq_nb = replace(prior.base_acquisition, n_theta=192)
        noise_banks = build_reference_noise_bank(
            (padded, padded, padded),
            acq_nb,
            n_volumes=1,
            rng=np.random.default_rng(seed + 1000),
        )
    return simulate_consolidated_volume(
        volume_id=f"{pr.value}_s{seed}",
        params=vp,
        rng=rng,
        interior_edge=interior_edge,
        crop_margin=crop_margin,
        mode=mode,
        noise_banks=noise_banks,
        extract_unrolled=extract_unrolled,
    )


def simulate_ink_twins(
    preset: str | ScrollPreset = ScrollPreset.CYLINDER_9UM,
    *,
    seed: int = 42,
    ink_family: str | InkFamily = InkFamily.PURE_CARBON,
    tier: PerturbationTier = PerturbationTier.REALISTIC,
    interior_edge: int = 128,
    crop_margin: int = 16,
    exotic_family: str | InkFamily | None = InkFamily.IRON_GALL,
) -> dict[InkTwinKind, InkTwinVolume]:
    """Synthesize matched counterfactual 3D CT and unrolled surface ink twins (T0..T4)."""
    pr = _parse_preset(preset)
    fam = _parse_ink_family(ink_family)
    meta = default_scan_metadata(pr)
    base_prior = default_population_prior(meta)
    prior = replace(
        base_prior,
        window_offset_range=(48.5, 54.0),
        window_gain_range=(74.0, 86.0),
        sheet_period_um_range=(74.0, 118.0),
        delam_area_frac_range=(0.04, 0.14),
        fibre_contrast_range=(0.18, 0.28),
        matrix_porosity_range=(0.26, 0.40),
    )
    rng = np.random.default_rng(seed)
    vp = sample_volume_params(prior, rng)
    padded = interior_edge + 2 * crop_margin
    acq_nb = replace(prior.base_acquisition, n_theta=192)
    noise_banks = build_reference_noise_bank(
        (padded, padded, padded),
        acq_nb,
        n_volumes=1,
        rng=np.random.default_rng(seed + 2000),
    )
    t1 = sample_ink_recipe(tier, np.random.default_rng(seed + 3000), family=fam, seed=seed + 3001)
    twins_req: list[InkTwinKind] = [
        InkTwinKind.T0_BLANK,
        InkTwinKind.T1_REALISTIC_CARBON,
        InkTwinKind.T3_ZERO_AMP_SHAM,
        InkTwinKind.T4_OFF_SHEET_DEPTH,
    ]
    t2 = None
    if exotic_family is not None:
        efam = _parse_ink_family(exotic_family)
        t2 = sample_ink_recipe(
            PerturbationTier.NEAR,
            np.random.default_rng(seed + 4000),
            family=efam,
            seed=seed + 4001,
        )
        twins_req.append(InkTwinKind.T2_EXOTIC_PERTURBED)
    return render_inked_volume_and_twins(
        vp,
        base_seed=seed,
        t1_recipe=t1,
        t2_recipe=t2,
        interior_edge=interior_edge,
        crop_margin=crop_margin,
        mode=AcquisitionMode.FAST,
        noise_banks=noise_banks,
        extract_unrolled=True,
        twins=tuple(twins_req),
    )
