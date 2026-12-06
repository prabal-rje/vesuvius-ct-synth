"""Counter-based stateless fields, exact dyadic multiresolution noise, and plane-box integration.

Implements the two core scale-invariant mathematical primitives for the procedural whole-scroll
engine strictly in ``float64``:
1. Counter-based SplitMix64 hashing keyed purely by ``(scroll_seed, field_id, global_coord)`` so
   overlapping crops, arbitrary request orders, and worker counts produce bit-identical results.
2. Exact dyadic hierarchical Gaussian white-noise tree where every parent node at level ``k``
   equals the exact arithmetic mean of its ``2x2x2`` children at level ``k-1`` to ``< 1e-13``
   while every leaf is exact i.i.d. ``N(0, 1)`` and coarse levels evaluate in ``O(1)`` depth.
3. Exact closed-form 3D plane-box CDF ``F_Q(t)`` integrating arbitrary planar multi-ply sheet
   intervals across a level-``k`` voxel box for any normal orientation (including axis-aligned
   1D/2D degenerate limits) with zero numerical blow-up.

File map:
- Types & constants: FieldChannel enum, SplitMix64 constants, and dyadic tree bounds.
- Counter-based stateless PRNG: vectorized uint64 hashing and uniform/normal draws.
- Exact dyadic multiresolution noise: O(depth) top-down sum-preserving Gaussian tree.
- Exact plane-box slab integrator: closed-form 1D/2D/3D box-CDF ``F_Q(t)`` and interval fraction.
"""

from __future__ import annotations

import math
from enum import IntEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

# === Types & constants ===

_SM64_C1: Final[np.uint64] = np.uint64(0x9E3779B97F4A7C15)
_SM64_M1: Final[np.uint64] = np.uint64(0xBF58476D1CE4E5B9)
_SM64_M2: Final[np.uint64] = np.uint64(0x94D049BB133111EB)
_MASK_53: Final[np.uint64] = np.uint64((1 << 53) - 1)
_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_DEGEN_W_EPS: Final[float] = 1.0e-12
_REL_DEGEN_TOL: Final[float] = 1.0e-3
_GL2_OFFSET: Final[float] = 0.5 / math.sqrt(3.0)
DEFAULT_DYADIC_MAX_DEPTH: Final[int] = 15  # 2^15 = 32,768 L0 voxels > PHerc0814's 19,390


class FieldChannel(IntEnum):
    """Distinct domain tags so independent stochastic fields never share counter keys."""

    SCANNER_SHOT_NOISE = 101
    SCANNER_FIXED_RING = 102
    SHEET_CRINKLE_SHARED = 201
    SHEET_CRINKLE_LOCAL = 202
    SLOT_BOUNDARY = 203
    PLY_MATRIX = 301
    PLY_FIBERS = 302
    CRACK_STRENGTH = 401
    MINERAL_GRAINS = 501
    V3_BUNDLE_LATTICE = 601
    V3_PLY_CRACKS = 602
    V3_LENS_DELAM = 603
    V3_GAP_FIBERS = 604
    V3_BRECCIA_CUBOID = 605
    V3_CORE_FBM = 606
    V3_CRUMPLE = 607
    V3_FOLD_B = 608
    V3_HINGE_BREAK = 609
    V3_EDGE_FBM = 610
    V3_SHEET_CRACK = 611
    V3_CRACK_ZONE = 612
    V3_FAULT_FBM = 613
    V3_SPALL_FBM = 614
    V3_FLAP = 615
    V4_DAMAGE = 616
    V4_FACE_ROUGH = 617
    V4_APERTURE = 618
    V4_MASK_NOISE = 619
    V4_FRAY = 620
    V4_WISP = 621
    V4_RENEWAL = 622
    V5_COLORED_NOISE = 630
    V5_PACKET_WARP = 631
    V5_SHEET_POS = 632
    V5_BUNDLE_TEX = 633
    V5_BEND_FOLD = 634
    V5_CAVERN_OPEN = 635


# === Counter-based stateless PRNG ===


def _splitmix64_mix(x: NDArray[np.uint64]) -> NDArray[np.uint64]:
    """Apply the bijective SplitMix64 finalizer (uint64 wraparound arithmetic)."""
    with np.errstate(over="ignore"):
        z = x + _SM64_C1
        z = (z ^ (z >> np.uint64(30))) * _SM64_M1
        z = (z ^ (z >> np.uint64(27))) * _SM64_M2
        return z ^ (z >> np.uint64(31))


def counter_hash_u64(
    seed: int,
    channel: FieldChannel,
    c0: NDArray[np.int64],
    c1: NDArray[np.int64],
    c2: NDArray[np.int64],
    c3: NDArray[np.int64] | int = 0,
) -> NDArray[np.uint64]:
    """Hash ``(seed, channel, c0, c1, c2, c3)`` deterministically into uint64 values.

    Examples:
        >>> a = np.array([0, 1], dtype=np.int64)
        >>> h1 = counter_hash_u64(42, FieldChannel.SCANNER_SHOT_NOISE, a, a, a)
        >>> h2 = counter_hash_u64(42, FieldChannel.SCANNER_SHOT_NOISE, a, a, a)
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
        state = _splitmix64_mix(state ^ np.uint64(int(channel)))
        state = _splitmix64_mix(state ^ b0.view(np.uint64))
        state = _splitmix64_mix(state ^ b1.view(np.uint64))
        state = _splitmix64_mix(state ^ b2.view(np.uint64))
        state = _splitmix64_mix(state ^ b3.view(np.uint64))
    return state


def counter_normal_f64(
    seed: int,
    channel: FieldChannel,
    c0: NDArray[np.int64],
    c1: NDArray[np.int64],
    c2: NDArray[np.int64],
    c3: NDArray[np.int64] | int = 0,
) -> NDArray[np.float64]:
    """Draw exact counter-based ``N(0, 1)`` float64 samples via Box-Muller transform.

    Examples:
        >>> idx = np.arange(8, dtype=np.int64)
        >>> z = counter_normal_f64(7, FieldChannel.PLY_MATRIX, idx, idx, idx)
        >>> (z.dtype == np.float64, bool(np.all(np.isfinite(z))))
        (True, True)
    """
    h1 = counter_hash_u64(seed, channel, c0, c1, c2, c3)
    h2 = _splitmix64_mix(h1 ^ np.uint64(0xD1B54A32D192ED03))
    u1 = ((h1 & _MASK_53).astype(np.float64) + 0.5) * _INV_2P53
    u2 = ((h2 & _MASK_53).astype(np.float64) + 0.5) * _INV_2P53
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)


# === Exact dyadic multiresolution noise ===


def _parent_mean_to_children_means(
    parent_means: NDArray[np.float64],
    *,
    seed: int,
    channel: FieldChannel,
    parent_level: int,
    parent_z: NDArray[np.int64],
    parent_y: NDArray[np.int64],
    parent_x: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Split each parent mean at ``parent_level`` into its 8 child means at ``parent_level - 1``.

    Uses exact sum-preserving Gaussian conditioning:
    ``mu_child = mu_parent + (g_child - mean(g_8)) / sqrt(n_child)``
    where ``n_child = 8**(parent_level - 1)``.
    """
    n_child = float(8 ** (parent_level - 1))
    inv_sqrt_n = 1.0 / math.sqrt(n_child)
    pz, py, px = np.meshgrid(parent_z, parent_y, parent_x, indexing="ij")
    nz, ny, nx = pz.shape
    g = np.empty((nz, ny, nx, 2, 2, 2), dtype=np.float64)
    for oz in (0, 1):
        for oy in (0, 1):
            for ox in (0, 1):
                sub_id = (parent_level << 4) | (oz << 2) | (oy << 1) | ox
                g[:, :, :, oz, oy, ox] = counter_normal_f64(seed, channel, pz, py, px, sub_id)
    g_mean = g.mean(axis=(3, 4, 5), keepdims=True)
    children = parent_means[:, :, :, None, None, None] + (g - g_mean) * inv_sqrt_n
    return children.transpose(0, 3, 1, 4, 2, 5).reshape(nz * 2, ny * 2, nx * 2)


def dyadic_noise_mean_grid_f64(
    seed: int,
    *,
    level: int,
    origin_zyx: tuple[int, int, int],
    shape_zyx: tuple[int, int, int],
    channel: FieldChannel = FieldChannel.SCANNER_SHOT_NOISE,
    max_depth: int = DEFAULT_DYADIC_MAX_DEPTH,
) -> NDArray[np.float64]:
    """Evaluate exact dyadic white-noise cell means at pyramid ``level`` on ``origin + shape``.

    Every L0 leaf (``level == 0``) is exact i.i.d. ``N(0, 1)``. Every coarse cell at ``level == k``
    equals the exact arithmetic mean of its ``8**k`` descendant L0 leaves (``Var = 1 / 8**k``),
    evaluated directly top-down in ``O(max_depth - level)`` steps without visiting L0.

    Args:
        seed: Global scroll seed.
        level: Pyramid level ``k >= 0`` (voxel edge is ``2**k`` L0 voxels).
        origin_zyx: Non-negative integer origin in level-``k`` voxel coordinates.
        shape_zyx: Output shape ``(Z, Y, X)`` in level-``k`` voxels.
        channel: Field channel separating independent noise realizations.
        max_depth: Dyadic tree root height (must exceed ``level`` and cover domain coordinates).

    Returns:
        ``float64`` array of shape ``shape_zyx``.

    Examples:
        >>> fine = dyadic_noise_mean_grid_f64(5, level=0, origin_zyx=(0, 0, 0), shape_zyx=(4, 4, 4))
        >>> coarse = dyadic_noise_mean_grid_f64(
        ...     5, level=1, origin_zyx=(0, 0, 0), shape_zyx=(2, 2, 2)
        ... )
        >>> pooled = fine.reshape(2, 2, 2, 2, 2, 2).mean(axis=(1, 3, 5))
        >>> bool(np.allclose(coarse, pooled, atol=1e-13))
        True
    """
    if level < 0 or level > max_depth:
        raise ValueError(f"level must be in [0, {max_depth}], got {level}")
    z0, y0, x0 = origin_zyx
    dz, dy, dx = shape_zyx
    if dz <= 0 or dy <= 0 or dx <= 0:
        raise ValueError(f"shape_zyx must be positive, got {shape_zyx}")
    if z0 < 0 or y0 < 0 or x0 < 0:
        raise ValueError(f"origin_zyx must be non-negative, got {origin_zyx}")

    z1, y1, x1 = z0 + dz - 1, y0 + dy - 1, x0 + dx - 1
    shift_root = max_depth - level
    rz0, rz1 = z0 >> shift_root, z1 >> shift_root
    ry0, ry1 = y0 >> shift_root, y1 >> shift_root
    rx0, rx1 = x0 >> shift_root, x1 >> shift_root

    cur_z = np.arange(rz0, rz1 + 1, dtype=np.int64)
    cur_y = np.arange(ry0, ry1 + 1, dtype=np.int64)
    cur_x = np.arange(rx0, rx1 + 1, dtype=np.int64)
    gz, gy, gx = np.meshgrid(cur_z, cur_y, cur_x, indexing="ij")
    root_std = 1.0 / math.sqrt(float(8**max_depth))
    cur = counter_normal_f64(seed, channel, gz, gy, gx, (max_depth << 4) | 0xF) * root_std

    for cur_lvl in range(max_depth, level, -1):
        nxt_lvl = cur_lvl - 1
        children = _parent_mean_to_children_means(
            cur,
            seed=seed,
            channel=channel,
            parent_level=cur_lvl,
            parent_z=cur_z,
            parent_y=cur_y,
            parent_x=cur_x,
        )
        shift = nxt_lvl - level
        want_z0, want_z1 = z0 >> shift, z1 >> shift
        want_y0, want_y1 = y0 >> shift, y1 >> shift
        want_x0, want_x1 = x0 >> shift, x1 >> shift
        base_z, base_y, base_x = int(cur_z[0]) * 2, int(cur_y[0]) * 2, int(cur_x[0]) * 2
        cur = children[
            want_z0 - base_z : want_z1 - base_z + 1,
            want_y0 - base_y : want_y1 - base_y + 1,
            want_x0 - base_x : want_x1 - base_x + 1,
        ]
        cur_z = np.arange(want_z0, want_z1 + 1, dtype=np.int64)
        cur_y = np.arange(want_y0, want_y1 + 1, dtype=np.int64)
        cur_x = np.arange(want_x0, want_x1 + 1, dtype=np.int64)

    return np.ascontiguousarray(cur, dtype=np.float64)


# === Exact plane-box slab integrator ===


def _cdf_2d_stable(
    u: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Cancellation-free 2D Irwin-Hall CDF for box spans ``a >= b >= 0``."""
    out = np.zeros(u.shape, dtype=np.float64)
    in_supp = (u > 0.0) & (u < a + b)
    out[u >= a + b] = 1.0
    if not bool(np.any(in_supp)):
        return out
    ui, ai, bi = u[in_supp], a[in_supp], b[in_supp]
    well_cond = bi > (_REL_DEGEN_TOL * ai)
    res = np.empty(ui.shape, dtype=np.float64)
    if bool(np.any(well_cond)):
        uw, aw, bw = ui[well_cond], ai[well_cond], bi[well_cond]
        p2 = (
            np.maximum(0.0, uw) ** 2
            - np.maximum(0.0, uw - aw) ** 2
            - np.maximum(0.0, uw - bw) ** 2
            + np.maximum(0.0, uw - aw - bw) ** 2
        )
        res[well_cond] = p2 / (2.0 * aw * bw)
    if bool(np.any(~well_cond)):
        us, as_, bs = ui[~well_cond], ai[~well_cond], bi[~well_cond]
        s1 = np.clip((us - bs * (0.5 - _GL2_OFFSET)) / as_, 0.0, 1.0)
        s2 = np.clip((us - bs * (0.5 + _GL2_OFFSET)) / as_, 0.0, 1.0)
        res[~well_cond] = 0.5 * (s1 + s2)
    out[in_supp] = np.clip(res, 0.0, 1.0)
    return out


def plane_box_cdf_f64(
    t: NDArray[np.float64],
    *,
    phi_center: NDArray[np.float64],
    widths: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Exact fraction of a 3D voxel box where linear phase ``Phi(x) <= t``.

    Evaluates the cancellation-free 3D Irwin-Hall / plane-box CDF ``F_Q(t)`` for three axis
    spans ``w_i = |grad_Phi . a_i| >= 0``, cleanly handling all 0D/1D/2D/3D and near-axis-aligned
    limits without catastrophic floating-point cancellation.

    Examples:
        >>> c = np.array([0.0])
        >>> w = (np.array([0.0]), np.array([0.0]), np.array([1.0]))
        >>> float(plane_box_cdf_f64(np.array([0.25]), phi_center=c, widths=w)[0])
        0.75
    """
    t_b, pc_b, w0, w1, w2 = np.broadcast_arrays(
        np.asarray(t, dtype=np.float64),
        np.asarray(phi_center, dtype=np.float64),
        np.abs(np.asarray(widths[0], dtype=np.float64)),
        np.abs(np.asarray(widths[1], dtype=np.float64)),
        np.abs(np.asarray(widths[2], dtype=np.float64)),
    )
    stacked = np.stack([w0, w1, w2], axis=-1)
    sorted_w = np.sort(stacked, axis=-1)[..., ::-1]
    a = sorted_w[..., 0]
    b = sorted_w[..., 1]
    c = sorted_w[..., 2]

    total_w = a + b + c
    u = t_b - (pc_b - 0.5 * total_w)
    out = np.zeros(t_b.shape, dtype=np.float64)
    out[u >= total_w] = 1.0

    # Zero-width degenerate box: step function at phi_center
    m0 = a <= _DEGEN_W_EPS
    if bool(np.any(m0)):
        out[m0] = np.where(t_b[m0] >= pc_b[m0], 1.0, 0.0)

    active = (~m0) & (u > 0.0) & (u < total_w)
    if not bool(np.any(active)):
        return out

    ua, aa, ba, ca = u[active], a[active], b[active], c[active]
    m3 = ca > (_REL_DEGEN_TOL * aa)
    res = np.empty(ua.shape, dtype=np.float64)
    if bool(np.any(m3)):
        u3, a3, b3, c3 = ua[m3], aa[m3], ba[m3], ca[m3]
        p = (
            np.maximum(0.0, u3) ** 3
            - np.maximum(0.0, u3 - a3) ** 3
            - np.maximum(0.0, u3 - b3) ** 3
            - np.maximum(0.0, u3 - c3) ** 3
            + np.maximum(0.0, u3 - a3 - b3) ** 3
            + np.maximum(0.0, u3 - a3 - c3) ** 3
            + np.maximum(0.0, u3 - b3 - c3) ** 3
            - np.maximum(0.0, u3 - a3 - b3 - c3) ** 3
        )
        res[m3] = np.clip(p / (6.0 * a3 * b3 * c3), 0.0, 1.0)
    if bool(np.any(~m3)):
        us, as_, bs, cs = ua[~m3], aa[~m3], ba[~m3], ca[~m3]
        f1 = _cdf_2d_stable(us - cs * (0.5 - _GL2_OFFSET), as_, bs)
        f2 = _cdf_2d_stable(us - cs * (0.5 + _GL2_OFFSET), as_, bs)
        res[~m3] = 0.5 * (f1 + f2)
    out[active] = res
    return out


def plane_box_interval_fraction_f64(
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    *,
    phi_center: NDArray[np.float64],
    widths: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Exact volume fraction of a 3D voxel box lying inside ``lo <= Phi(x) <= hi``.

    Examples:
        >>> c = np.array([0.0])
        >>> w = (np.array([1.0]), np.array([1.0]), np.array([1.0]))
        >>> f = plane_box_interval_fraction_f64(
        ...     np.array([-2.0]), np.array([2.0]), phi_center=c, widths=w
        ... )
        >>> float(f[0])
        1.0
    """
    cdf_hi = plane_box_cdf_f64(hi, phi_center=phi_center, widths=widths)
    cdf_lo = plane_box_cdf_f64(lo, phi_center=phi_center, widths=widths)
    return np.maximum(0.0, cdf_hi - cdf_lo)
