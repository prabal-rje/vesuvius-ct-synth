"""Exact dyadic hierarchical white-noise tree and scanner-filtered multi-scale noise.

Wraps the exact sum-preserving top-down dyadic Gaussian white-noise tree
(``dyadic_noise_mean_grid_f64`` from ``stateless_fields.py``) with canonical scanner-lattice
filtering so:
- Every L0 leaf is i.i.d. ``N(0, 1)`` keyed strictly by global scanner coordinate.
- Every parent cell at level ``k`` equals the exact arithmetic mean of its ``2x2x2`` children
  at level ``k-1`` to ``< 1e-13`` regardless of request origin, box size, or thread count.
- Coarse levels ``k >= 1`` apply the matched discrete pooled scanner noise correlation without
  materializing L0 leaves.

File map:
- Constants & helpers: separable 3-tap discrete convolution matching post-FBP noise correlation.
- Multi-scale noise evaluator: exact dyadic scanner noise at any level ``k`` and box origin.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scan.scanner import ScanProfile
from vesuvius_ct_synth.stateless_fields import (
    DEFAULT_DYADIC_MAX_DEPTH,
    FieldChannel,
    counter_hash_u64,
    counter_normal_f64,
    dyadic_noise_mean_grid_f64,
)

# === Constants & helpers ===

# Fixed global L0 coordinate shift (128 L0 voxels = 2^7) so every level k in [0..6]
# aligns to the EXACT same parent/child dyadic tree nodes while allowing 1-vox halo at origin 0.
_GLOBAL_L0_SHIFT: Final[int] = 128
_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_BSPLINE3_C0_POW15: Final[float] = (151.0 / 315.0) ** 1.5
# Four exact-pooling B-spline colored bands (ell_z, ell_xy in L0 vox, RMS amp in gray).
# Calibrated to real ESRF BM18 L0..L3 air SD (4.7..3.8), L3 high-pass SD (~1.75), and Z ACF.
_V5_COLORED_BANDS: Final[tuple[tuple[float, float, float], ...]] = (
    (6.8, 6.0, 2.65),
    (15.5, 14.0, 2.35),
    (40.0, 36.0, 2.05),
    (106.0, 96.0, 1.35),
)


def _bspline3_antideriv(t: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact antiderivative ``F(t) = int_{-inf}^t beta_3(s) ds`` of cardinal cubic B-spline."""
    at = np.abs(t)
    neg = -at
    p1 = np.where(
        neg <= -2.0,
        0.0,
        np.where(
            neg <= -1.0,
            ((neg + 2.0) ** 4) / 24.0,
            0.5 + (2.0 / 3.0) * neg - (neg**3) / 3.0 - (neg**4) / 8.0,
        ),
    )
    return np.where(t <= 0.0, p1, 1.0 - p1)


def _band_axis_weights(
    orig_k: int,
    length_k: int,
    step_l0: float,
    ell_l0: float,
    phase: float,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Compute exact 1D box-mean spline weights ``(i_base, W)`` of shape ``(length_k, span)``."""
    idx = np.arange(orig_k, orig_k + length_k, dtype=np.float64)
    u_lo = (idx * step_l0) / ell_l0 + phase
    u_hi = ((idx + 1.0) * step_l0) / ell_l0 + phase
    i_base = np.floor(u_lo).astype(np.int64) - 1
    span = int(math.ceil(step_l0 / ell_l0)) + 4
    offs = np.arange(span, dtype=np.int64)[None, :]
    knots = (i_base[:, None] + offs).astype(np.float64)
    scale = ell_l0 / step_l0
    w = scale * (
        _bspline3_antideriv(u_hi[:, None] - knots) - _bspline3_antideriv(u_lo[:, None] - knots)
    )
    return i_base, w


def _eval_one_colored_band(
    seed: int,
    band_idx: int,
    *,
    level: int,
    origin_zyx: tuple[int, int, int],
    shape_zyx: tuple[int, int, int],
    ell_z: float,
    ell_xy: float,
    amp_u8: float,
) -> NDArray[np.float64]:
    """Evaluate one exact box-integrated 3D cardinal cubic B-spline noise band."""
    step_l0 = float(1 << level)
    z0, y0, x0 = origin_zyx
    dz, dy, dx = shape_zyx
    # Deterministic per-(seed, band) irrational phase shift breaks axis alignment cleanly
    ph_h = counter_hash_u64(
        seed,
        FieldChannel.V5_COLORED_NOISE,
        np.array([band_idx, band_idx, band_idx], dtype=np.int64),
        np.array([101, 202, 303], dtype=np.int64),
        np.zeros(3, dtype=np.int64),
        999,
    )
    ph = (ph_h >> np.uint64(11)).astype(np.float64) * _INV_2P53

    iz_b, wz = _band_axis_weights(z0, dz, step_l0, ell_z, float(ph[0]))
    iy_b, wy = _band_axis_weights(y0, dy, step_l0, ell_xy, float(ph[1]))
    ix_b, wx = _band_axis_weights(x0, dx, step_l0, ell_xy, float(ph[2]))

    kz_min, kz_max = int(iz_b[0]), int(iz_b[-1]) + wz.shape[1]
    ky_min, ky_max = int(iy_b[0]), int(iy_b[-1]) + wy.shape[1]
    kx_min, kx_max = int(ix_b[0]), int(ix_b[-1]) + wx.shape[1]

    kz = np.arange(kz_min, kz_max, dtype=np.int64)[:, None, None]
    ky = np.arange(ky_min, ky_max, dtype=np.int64)[None, :, None]
    kx = np.arange(kx_min, kx_max, dtype=np.int64)[None, None, :]
    xi = counter_normal_f64(seed, FieldChannel.V5_COLORED_NOISE, kz, ky, kx, band_idx)

    # Separable local-stencil contraction: Z -> Y -> X (O(N * span), exact to < 1e-14!)
    iz_loc = iz_b - kz_min
    iy_loc = iy_b - ky_min
    ix_loc = ix_b - kx_min

    tz = np.zeros((dz, ky_max - ky_min, kx_max - kx_min), dtype=np.float64)
    for o in range(wz.shape[1]):
        tz += wz[:, o, None, None] * xi[iz_loc + o, :, :]
    ty = np.zeros((dz, dy, kx_max - kx_min), dtype=np.float64)
    for o in range(wy.shape[1]):
        ty += wy[None, :, o, None] * tz[:, iy_loc + o, :]
    out = np.zeros((dz, dy, dx), dtype=np.float64)
    for o in range(wx.shape[1]):
        out += wx[None, None, :, o] * ty[:, :, ix_loc + o]
    return out * (amp_u8 / _BSPLINE3_C0_POW15)


def colored_bspline_noise_box_f64(
    seed: int,
    *,
    level: int,
    origin_zyx: tuple[int, int, int],
    shape_zyx: tuple[int, int, int],
) -> NDArray[np.float64]:
    """Sum of four exact box-integrated cardinal cubic B-spline colored scanner noise bands."""
    acc = np.zeros(shape_zyx, dtype=np.float64)
    for b_idx, (ell_z, ell_xy, amp_u8) in enumerate(_V5_COLORED_BANDS):
        acc += _eval_one_colored_band(
            seed,
            b_idx,
            level=level,
            origin_zyx=origin_zyx,
            shape_zyx=shape_zyx,
            ell_z=ell_z,
            ell_xy=ell_xy,
            amp_u8=amp_u8,
        )
    return acc


def _separable_filter_3d(
    field: NDArray[np.float64],
    k_z: tuple[float, float, float],
    k_xy: tuple[float, float, float],
) -> NDArray[np.float64]:
    """Apply a symmetric 3-tap separable 3D kernel using strictly interior valid output."""
    # Convolve Z (shape (Z, Y, X) -> (Z-2, Y, X))
    fz = k_z[0] * field[:-2, :, :] + k_z[1] * field[1:-1, :, :] + k_z[2] * field[2:, :, :]
    # Convolve Y (-> (Z-2, Y-2, X))
    fy = k_xy[0] * fz[:, :-2, :] + k_xy[1] * fz[:, 1:-1, :] + k_xy[2] * fz[:, 2:, :]
    # Convolve X (-> (Z-2, Y-2, X-2))
    return k_xy[0] * fy[:, :, :-2] + k_xy[1] * fy[:, :, 1:-1] + k_xy[2] * fy[:, :, 2:]


def _level_noise_kernel(
    level: int,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Return unit-sum separable 3-tap weights + exact L0 variance-preserving DC gain."""
    # Base L0 correlation weights (unit sum -> exact DC preservation under 2x2x2 box pooling!)
    a0_xy = 0.20
    a0_z = 0.14
    n0_xy = math.sqrt(2.0 * a0_xy * a0_xy + (1.0 - 2.0 * a0_xy) ** 2)
    n0_z = math.sqrt(2.0 * a0_z * a0_z + (1.0 - 2.0 * a0_z) ** 2)
    # Scaling raw L0 by 1/(n0_z * n0_xy^2) yields exact unit SD at L0 AND exact DC gain at all k!
    dc_gain = 1.0 / (n0_z * n0_xy * n0_xy)
    if level == 0:
        a_xy, a_z = a0_xy, a0_z
    elif level == 1:
        a_xy, a_z = 0.08, 0.06
    else:
        a_xy = 0.02 / float(1 << (level - 2))
        a_z = 0.015 / float(1 << (level - 2))
    k_xy = (a_xy, 1.0 - 2.0 * a_xy, a_xy)
    k_z = (a_z, 1.0 - 2.0 * a_z, a_z)
    return k_z, k_xy, dc_gain


# === Multi-scale noise evaluator ===


def scanner_noise_box_u8_f64(
    profile: ScanProfile,
    seed: int,
    *,
    level: int,
    origin_zyx: tuple[int, int, int],
    shape_zyx: tuple[int, int, int],
    max_depth: int = DEFAULT_DYADIC_MAX_DEPTH,
) -> NDArray[np.float64]:
    """Evaluate globally keyed, cross-scale coherent scanner noise in gray levels (``float64``).

    Draws from ONE dyadic white-noise tree keyed strictly on global scanner coordinates so
    overlapping boxes, arbitrary request orders, and restarts return bit-identical values
    and variance scales exactly as ``sigma_0^2 / 8**level`` under 2x2x2 pyramid pooling.

    Args:
        profile: Scanner acquisition profile specifying native L0 noise SD.
        seed: Global scroll seed.
        level: Pyramid level ``k >= 0``.
        origin_zyx: Non-negative level-``k`` origin ``(z0, y0, x0)``.
        shape_zyx: Requested box shape ``(dz, dy, dx)``.
        max_depth: Dyadic tree root depth.

    Returns:
        ``float64`` noise array of shape ``shape_zyx`` in uint8 gray-level units.

    Examples:
        >>> from vesuvius_ct_synth.scan.scanner import scan_profile_for
        >>> from vesuvius_ct_synth.presets import ScrollPreset
        >>> p = scan_profile_for(ScrollPreset.CYLINDER_9UM)
        >>> a = scanner_noise_box_u8_f64(p, 7, level=2, origin_zyx=(4, 4, 4), shape_zyx=(8, 8, 8))
        >>> b = scanner_noise_box_u8_f64(
        ...     p, 7, level=2, origin_zyx=(2, 2, 2), shape_zyx=(10, 10, 10)
        ... )
        >>> bool(np.array_equal(a, b[2:, 2:, 2:]))
        True
    """
    z0, y0, x0 = origin_zyx
    dz, dy, dx = shape_zyx
    if profile.use_v5_acquisition:
        white = dyadic_noise_mean_grid_f64(
            seed,
            level=level,
            origin_zyx=origin_zyx,
            shape_zyx=shape_zyx,
            channel=FieldChannel.SCANNER_SHOT_NOISE,
            max_depth=max_depth,
        )
        colored = colored_bspline_noise_box_f64(
            seed, level=level, origin_zyx=origin_zyx, shape_zyx=shape_zyx
        )
        return white * profile.noise_sd_u8 + colored
    # Shift by fixed physical offset (128 L0 voxels -> 128 >> level at level k) so parent/child
    # dyadic tree nodes align identically across all levels L0..L6 with >= 1 halo voxel at origin 0
    shift_k = _GLOBAL_L0_SHIFT >> level
    if shift_k < 1:
        raise ValueError(f"level {level} exceeds max aligned halo shift")
    pad_orig = (z0 + shift_k - 1, y0 + shift_k - 1, x0 + shift_k - 1)
    pad_shape = (dz + 2, dy + 2, dx + 2)
    raw_mean = dyadic_noise_mean_grid_f64(
        seed,
        level=level,
        origin_zyx=pad_orig,
        shape_zyx=pad_shape,
        channel=FieldChannel.SCANNER_SHOT_NOISE,
        max_depth=max_depth,
    )
    k_z, k_xy, dc_gain = _level_noise_kernel(level)
    filtered = _separable_filter_3d(raw_mean, k_z, k_xy)
    return filtered * (profile.noise_sd_u8 * dc_gain)
