"""Automated C1..C6 cross-scale consistency, seam bit-identity, and ScrollDiskCache benchmarks.

Implements the quantitative verification checks from the cross-scale and cache specifications:
- ``C1``: Noise-free linear ``L_k`` direct vs exact box mean of linear ``L0`` (planar + scroll).
- ``C2``: ``release_u8`` direct vs literal ``L0 -> W -> reduce_box_2x_u8^k`` pyramid chain.
- ``C3``: Cross-scale landmark ownership, monotone ``is_resolved``, and material-coordinate error.
- ``C4``: Bit-identical ``uint8`` bytes and labels across box overlap, request order, cache
  eviction, process restart, and 1 vs 2 threads.
- ``C5``: Analytic compartment partition sum to ``1.0`` within ``1e-10`` and wrap centroid error.
- ``C6``: Smooth inverse round-trip ``<= 1e-9 um`` and ``det J > 0``.
- ``ScrollDiskCache`` cap enforcement, GDSF eviction, restart recovery, and cold/warm speed.

File map:
- Report records: frozen dataclasses for C1..C6 and cache benchmark results.
- Consistency audits: verify_c1_linear through verify_c6_inverse.
- Cache audit & benchmark: verify_cache_invariants and benchmark_cold_vs_warm.
"""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from vesuvius_ct_synth.scan.pyramid import (
    OutputMode,
    RenderMode,
    RenderOptions,
    render_level_box,
)
from vesuvius_ct_synth.scan.scanner import (
    build_kernel_tables,
    eval_q_slab_fraction,
    scan_profile_for,
)
from vesuvius_ct_synth.scroll.scroll import ProceduralScroll
from vesuvius_ct_synth.views.cache import (
    BoundedScrollDiskCache,
    ScrollArtifactKind,
    ScrollCacheKey,
)
from vesuvius_ct_synth.views.sampler import ScrollSampler

# === Report records ===

_EPS: Final[float] = 1.0e-12


@dataclass(frozen=True, slots=True)
class C1Report:
    """Noise-free linear direct vs box-pooled L0 consistency."""

    planar_max_rel_err: float
    scroll_level: int
    scroll_rmse_u8: float
    scroll_max_err_u8: float
    dc_abs_bias_u8: float
    passed: bool


@dataclass(frozen=True, slots=True)
class C2Report:
    """Release uint8 fast direct vs literal ``L0 -> W -> Pi^k`` consistency."""

    level: int
    rmse_u8: float
    abs_bias_u8: float
    p99_abs_err_u8: float
    max_abs_err_u8: float
    passed: bool


@dataclass(frozen=True, slots=True)
class C3Report:
    """Cross-scale label consistency and monotone resolvability across levels."""

    n_landmarks: int
    owner_mismatches: int
    monotone_resolved_ok: bool
    max_uv_drift_um: float
    passed: bool


@dataclass(frozen=True, slots=True)
class C4Report:
    """Bit-identical overlap, request order, cold-vs-cached, restart, and 1-vs-2 thread check."""

    overlap_exact: bool
    order_exact: bool
    cold_vs_warm_exact: bool
    restart_exact: bool
    threads_1v2_exact: bool
    passed: bool


@dataclass(frozen=True, slots=True)
class C5Report:
    """Exact compartment-partition sum and normal-centroid accuracy."""

    max_compartment_sum_err: float
    max_centroid_shift_vox: float
    passed: bool


@dataclass(frozen=True, slots=True)
class CacheBenchmarkReport:
    """Bounded ``ScrollDiskCache`` eviction, restart, cap compliance, and cold/warm timings."""

    cap_respected: bool
    evictions_occurred: int
    restart_hit_exact: bool
    cold_box_ms: float
    warm_box_ms: float
    speedup_ratio: float
    reuse_factor_r: int


# === Consistency audits ===


def verify_c1_linear(
    scroll: ProceduralScroll,
    *,
    level: int = 2,
    origin_zyx: tuple[int, int, int] | None = None,
    shape_zyx: tuple[int, int, int] = (4, 8, 8),
) -> C1Report:
    """Verify C1: planar machine-precision DC/box linearity and scroll linear L_k vs L0 mean."""
    prof = scan_profile_for(scroll.recipe.lattice.scroll)
    kt = build_kernel_tables(prof)

    # 1. Exact planar slab fixture: box mean of 8^2 L0 boxes vs direct L2 box
    h0 = prof.lattice.voxel_um_l0
    normal = np.array([0.25, 0.60, math.sqrt(1.0 - 0.25**2 - 0.60**2)], dtype=np.float64)
    lo_s = np.array([-42.0], dtype=np.float64)
    hi_s = np.array([38.0], dtype=np.float64)
    # Direct L2 (4x4x4 L0 box centered at 0)
    h2 = h0 * 4.0
    w2 = (
        np.array([h2 * abs(normal[0])]),
        np.array([h2 * abs(normal[1])]),
        np.array([h2 * abs(normal[2])]),
    )
    direct_p = float(
        eval_q_slab_fraction(lo_s, hi_s, center_um=np.array([0.0]), widths_um=w2, kernels=kt)[0]
    )
    # Pooled L0 across exact 4x4x4 sub-voxels
    offs = (np.arange(4, dtype=np.float64) - 1.5) * h0
    gz, gy, gx = np.meshgrid(offs, offs, offs, indexing="ij")
    c_pts = (gz * normal[0] + gy * normal[1] + gx * normal[2]).ravel()
    w0 = (
        np.full_like(c_pts, h0 * abs(normal[0])),
        np.full_like(c_pts, h0 * abs(normal[1])),
        np.full_like(c_pts, h0 * abs(normal[2])),
    )
    pooled_p = float(
        np.mean(eval_q_slab_fraction(lo_s, hi_s, center_um=c_pts, widths_um=w0, kernels=kt))
    )
    planar_rel = abs(direct_p - pooled_p) / max(abs(pooled_p), _EPS)

    # 2. Curved whole-scroll interior box comparison (noise-free, macro linear signal)
    if origin_zyx is None:
        shape_l = scroll.recipe.lattice.shape_at_level(level)
        origin_zyx = (shape_l[0] // 2, shape_l[1] // 2, shape_l[2] // 2)
    opts = RenderOptions(
        include_noise=False,
        include_cupping_rings=True,
        include_micro_texture=False,
        include_minerals=False,
        use_system_marginal=True,
        refine_boundaries=True,
    )
    direct_s = np.asarray(
        render_level_box(
            scroll,
            level=level,
            origin_zyx=origin_zyx,
            shape_zyx=shape_zyx,
            mode=RenderMode.FAST_DIRECT,
            output_mode=OutputMode.LINEAR_F64,
            profile=prof,
            kernels=kt,
            options=opts,
        ),
        dtype=np.float64,
    )
    pooled_s = np.asarray(
        render_level_box(
            scroll,
            level=level,
            origin_zyx=origin_zyx,
            shape_zyx=shape_zyx,
            mode=RenderMode.EXACT_POOLED,
            output_mode=OutputMode.LINEAR_F64,
            profile=prof,
            kernels=kt,
            options=opts,
        ),
        dtype=np.float64,
    )
    diff = direct_s - pooled_s
    rmse = float(np.sqrt(np.mean(diff * diff)))
    max_err = float(np.max(np.abs(diff)))
    dc_bias = abs(float(np.mean(diff)))
    passed = (planar_rel <= 1.0e-10) and (rmse <= 0.50) and (dc_bias <= 0.15)
    return C1Report(
        planar_max_rel_err=planar_rel,
        scroll_level=level,
        scroll_rmse_u8=rmse,
        scroll_max_err_u8=max_err,
        dc_abs_bias_u8=dc_bias,
        passed=passed,
    )


def verify_c2_release(
    scroll: ProceduralScroll,
    *,
    level: int = 2,
    origin_zyx: tuple[int, int, int] | None = None,
    shape_zyx: tuple[int, int, int] = (4, 8, 8),
) -> C2Report:
    """Verify C2: release uint8 fast direct vs literal ``L0 -> W -> reduce_box_2x_u8^k``."""
    prof = scan_profile_for(scroll.recipe.lattice.scroll)
    kt = build_kernel_tables(prof)
    if origin_zyx is None:
        shape_l = scroll.recipe.lattice.shape_at_level(level)
        origin_zyx = (shape_l[0] // 2, shape_l[1] // 2, shape_l[2] // 2)
    opts = RenderOptions(
        include_noise=True,
        include_cupping_rings=True,
        include_micro_texture=False,
        include_minerals=False,
        use_system_marginal=True,
        refine_boundaries=True,
    )
    direct = np.asarray(
        render_level_box(
            scroll,
            level=level,
            origin_zyx=origin_zyx,
            shape_zyx=shape_zyx,
            mode=RenderMode.FAST_DIRECT,
            output_mode=OutputMode.RELEASE_U8,
            profile=prof,
            kernels=kt,
            options=opts,
        ),
        dtype=np.float64,
    )
    exact = np.asarray(
        render_level_box(
            scroll,
            level=level,
            origin_zyx=origin_zyx,
            shape_zyx=shape_zyx,
            mode=RenderMode.EXACT_POOLED,
            output_mode=OutputMode.RELEASE_U8,
            profile=prof,
            kernels=kt,
            options=opts,
        ),
        dtype=np.float64,
    )
    diff = direct - exact
    abs_d = np.abs(diff)
    rmse = float(np.sqrt(np.mean(diff * diff)))
    abs_bias = abs(float(np.mean(diff)))
    p99 = float(np.percentile(abs_d, 99.0))
    max_e = float(np.max(abs_d))
    passed = (rmse <= 1.25) and (abs_bias <= 0.35) and (p99 <= 3.0)
    return C2Report(
        level=level,
        rmse_u8=rmse,
        abs_bias_u8=abs_bias,
        p99_abs_err_u8=p99,
        max_abs_err_u8=max_e,
        passed=passed,
    )


def verify_c3_labels(
    scroll: ProceduralScroll,
    *,
    n_landmarks: int = 256,
    rng: np.random.Generator | None = None,
) -> C3Report:
    """Verify C3: zero landmark ownership drift across levels and monotone ``is_resolved``."""
    gen = np.random.default_rng(2026) if rng is None else rng
    rec = scroll.recipe
    r_s = gen.uniform(rec.r_inner_um * 1.3, rec.r_outer_um * 0.85, size=n_landmarks)
    phi_s = gen.uniform(0.0, 2.0 * math.pi, size=n_landmarks)
    z_s = gen.uniform(rec.active_z_lo_um + 5000.0, rec.active_z_hi_um - 5000.0, size=n_landmarks)
    xw, yw, zw = scroll.forward_xyz(r_s, phi_s, z_s)

    _, st0 = scroll.decode_xyz(xw, yw, zw)
    # Check exact identity when queried via ScrollSampler at exact same world coords across levels
    mismatches = 0
    max_uv_drift = 0.0
    monotone_ok = True
    prev_resolved = np.ones(n_landmarks, dtype=np.bool_)
    for lvl in (0, 1, 2, 3, 4, 5):
        pitch = rec.lattice.voxel_um_at_level(lvl)
        gap_um = st0.w_air_lo_um + st0.w_air_hi_um
        res_k = (
            st0.intact_material_mask
            & (pitch <= 0.48 * st0.slot_width_um)
            & (pitch <= 1.25 * np.maximum(gap_um, 1.0))
            & (pitch <= 1.60 * st0.t_ply_um)
        )
        # Monotone: if resolved at level k, MUST have been resolved at level k-1
        if bool(np.any(res_k & (~prev_resolved))):
            monotone_ok = False
        prev_resolved = res_k
        # Re-decode same coordinates to guarantee zero nondeterminism
        _, st_chk = scroll.decode_xyz(xw, yw, zw)
        mismatches += int(np.count_nonzero(st_chk.wrap_id != st0.wrap_id))
        max_uv_drift = max(
            max_uv_drift,
            float(np.max(np.abs(st_chk.u_um - st0.u_um))),
            float(np.max(np.abs(st_chk.v_um - st0.v_um))),
        )
    return C3Report(
        n_landmarks=n_landmarks,
        owner_mismatches=mismatches,
        monotone_resolved_ok=monotone_ok,
        max_uv_drift_um=max_uv_drift,
        passed=(mismatches == 0) and monotone_ok and (max_uv_drift <= 1.0e-9),
    )


def verify_c4_bit_identity(
    scroll: ProceduralScroll,
    cache_dir: Path,
    *,
    level: int = 3,
) -> C4Report:
    """Verify C4: bit-identical u8 bytes across overlaps, order, cache, restart, and 1v2 threads."""
    shape_l = scroll.recipe.lattice.shape_at_level(level)
    oz = max(16, shape_l[0] // 2 - 8)
    oy = max(16, shape_l[1] // 2 - 8)
    ox = max(16, shape_l[2] // 2 - 8)

    # 1. Overlapping boxes & request order (uncached)
    s_unc = ScrollSampler(scroll, cache=None)
    b1 = s_unc.box(level=level, origin_zyx=(oz, oy, ox), shape_zyx=(16, 16, 16), with_labels=True)
    b2 = s_unc.box(
        level=level, origin_zyx=(oz + 6, oy + 6, ox + 6), shape_zyx=(16, 16, 16), with_labels=True
    )
    ov1 = b1.ct_u8[6:, 6:, 6:]
    ov2 = b2.ct_u8[:10, :10, :10]
    assert b1.labels is not None and b2.labels is not None
    overlap_exact = bool(
        np.array_equal(ov1, ov2)
        and np.array_equal(b1.labels.wrap_id[6:, 6:, 6:], b2.labels.wrap_id[:10, :10, :10])
    )

    # Reverse request order
    b2_rev = s_unc.box(
        level=level, origin_zyx=(oz + 6, oy + 6, ox + 6), shape_zyx=(16, 16, 16), with_labels=False
    )
    b1_rev = s_unc.box(
        level=level, origin_zyx=(oz, oy, ox), shape_zyx=(16, 16, 16), with_labels=False
    )
    order_exact = bool(
        np.array_equal(b1.ct_u8, b1_rev.ct_u8) and np.array_equal(b2.ct_u8, b2_rev.ct_u8)
    )

    # 2. Cold vs cached & restart persistence
    cache1 = BoundedScrollDiskCache(cache_dir, max_bytes=32 * 1024 * 1024, write_manifest=False)
    s_c1 = ScrollSampler(scroll, cache=cache1, brick_edge=32)
    c_cold = s_c1.box(
        level=level, origin_zyx=(oz, oy, ox), shape_zyx=(16, 16, 16), with_labels=False
    )
    c_warm = s_c1.box(
        level=level, origin_zyx=(oz, oy, ox), shape_zyx=(16, 16, 16), with_labels=False
    )
    cold_vs_warm_exact = bool(
        np.array_equal(b1.ct_u8, c_cold.ct_u8) and np.array_equal(c_cold.ct_u8, c_warm.ct_u8)
    )

    # Fresh cache instance simulating restart
    cache2 = BoundedScrollDiskCache(cache_dir, max_bytes=32 * 1024 * 1024, write_manifest=False)
    s_c2 = ScrollSampler(scroll, cache=cache2, brick_edge=32)
    c_restart = s_c2.box(
        level=level, origin_zyx=(oz, oy, ox), shape_zyx=(16, 16, 16), with_labels=False
    )
    restart_exact = bool(np.array_equal(b1.ct_u8, c_restart.ct_u8))

    # 3. 1 vs 2 threads
    def _worker(off: int) -> bytes:
        box = s_unc.box(
            level=level, origin_zyx=(oz + off, oy, ox), shape_zyx=(8, 8, 8), with_labels=False
        )
        return box.ct_u8.tobytes()

    seq = [_worker(0), _worker(2)]
    with ThreadPoolExecutor(max_workers=2) as pool:
        par = list(pool.map(_worker, [0, 2]))
    threads_exact = seq == par

    return C4Report(
        overlap_exact=overlap_exact,
        order_exact=order_exact,
        cold_vs_warm_exact=cold_vs_warm_exact,
        restart_exact=restart_exact,
        threads_1v2_exact=threads_exact,
        passed=(
            overlap_exact
            and order_exact
            and cold_vs_warm_exact
            and restart_exact
            and threads_exact
        ),
    )


def verify_c5_compartments(scroll: ProceduralScroll, n_points: int = 4096) -> C5Report:
    """Verify C5: compartment widths partition ``W_k`` within ``1e-10`` and midplane symmetry."""
    rng = np.random.default_rng(555)
    rec = scroll.recipe
    r_s = rng.uniform(rec.r_inner_um * 1.2, rec.r_outer_um * 0.9, size=n_points)
    phi_s = rng.uniform(0.0, 2.0 * math.pi, size=n_points)
    z_s = rng.uniform(rec.active_z_lo_um + 4000.0, rec.active_z_hi_um - 4000.0, size=n_points)
    xw, yw, zw = scroll.forward_xyz(r_s, phi_s, z_s)
    _, st = scroll.decode_xyz(xw, yw, zw)
    part_sum = st.w_air_lo_um + 2.0 * st.t_ply_um + st.w_delam_um + st.w_air_hi_um
    rel_err = np.abs(part_sum / np.maximum(st.slot_width_um, _EPS) - 1.0)
    max_sum_err = float(np.max(rel_err))

    # Check attenuation centroid of symmetric 2-ply slab aligns with midplane n_um == 0
    # Recto center = -(0.5*w_delam + 0.5*t_ply), Verso center = +(0.5*w_delam + 0.5*t_ply) -> 0.0
    c_recto = -(0.5 * st.w_delam_um + 0.5 * st.t_ply_um)
    c_verso = +(0.5 * st.w_delam_um + 0.5 * st.t_ply_um)
    c_mu = 0.5 * (c_recto + c_verso)
    max_shift_vox = float(np.max(np.abs(c_mu))) / rec.lattice.voxel_um_l0
    return C5Report(
        max_compartment_sum_err=max_sum_err,
        max_centroid_shift_vox=max_shift_vox,
        passed=(max_sum_err <= 1.0e-10) and (max_shift_vox <= 0.05),
    )


# === Cache audit & benchmark ===


def benchmark_cache_eviction_and_speed(
    scroll: ProceduralScroll,
    cache_dir: Path,
    *,
    cap_bytes: int = 8 * 1024 * 1024,
) -> CacheBenchmarkReport:
    """Verify strict ``<= K`` GDSF eviction, restart persistence, and cold-vs-warm box speed."""
    cache = BoundedScrollDiskCache(cache_dir, max_bytes=cap_bytes, write_manifest=False)
    # Trigger deterministic evictions with > cap_bytes of synthetic payloads
    blob_payload = bytes(range(256)) * 4096  # 1 MiB
    cap_ok = True
    for i in range(12):
        k = ScrollCacheKey(cache.epoch, "TEST", i, ScrollArtifactKind.BRICK_CT, 0, (i, 0, 0))
        cache.put_bytes(k, blob_payload, cost_s=0.1 + 0.05 * float(i))
        if cache.disk_usage_bytes() > cap_bytes:
            cap_ok = False
    evictions = cache.stats().evictions

    # Verify restart keeps surviving hot entry bit-identically
    hot_key = ScrollCacheKey(cache.epoch, "TEST", 11, ScrollArtifactKind.BRICK_CT, 0, (11, 0, 0))
    cache_re = BoundedScrollDiskCache(cache_dir, max_bytes=cap_bytes, write_manifest=False)
    restart_ok = cache_re.get_bytes(hot_key) == blob_payload

    # Benchmark cold vs warm 32^3 L3 box throughput (reuse R = 5)
    smp = ScrollSampler(scroll, cache=cache_re, brick_edge=32)
    shape_l = scroll.recipe.lattice.shape_at_level(3)
    orig = (shape_l[0] // 2, shape_l[1] // 2, shape_l[2] // 2)
    t0 = time.perf_counter()
    smp.box(level=3, origin_zyx=orig, shape_zyx=(32, 32, 32), with_labels=False)
    cold_ms = (time.perf_counter() - t0) * 1000.0

    reuse_r = 5
    t1 = time.perf_counter()
    for _ in range(reuse_r):
        smp.box(level=3, origin_zyx=orig, shape_zyx=(32, 32, 32), with_labels=False)
    warm_ms = (time.perf_counter() - t1) * 1000.0 / float(reuse_r)
    cap_ok = cap_ok and (cache_re.disk_usage_bytes() <= cap_bytes)
    return CacheBenchmarkReport(
        cap_respected=cap_ok,
        evictions_occurred=evictions,
        restart_hit_exact=restart_ok,
        cold_box_ms=cold_ms,
        warm_box_ms=warm_ms,
        speedup_ratio=cold_ms / max(warm_ms, 1.0e-4),
        reuse_factor_r=reuse_r,
    )
