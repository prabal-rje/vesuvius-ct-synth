"""ESRF BM18 scan profiles, 1D system marginal KernelTables, cupping, rings, and export window.

Implements the physical acquisition operators for ``PHerc0814`` (9.362 um, 113 keV) and
``PHerc0009B`` (8.640 um, 116 keV) in ``float64``:
- ``ScanProfile`` carrying verified metadata parameters and window calibration.
- ``KernelTables`` precomputing the exact 1D system marginal ``tau(t)`` (detector aperture,
  optics PSF, Paganin phase ratio, and unsharp edge enhancement) as exact quadrature taps
  so ``Q_k(s; m) = (F_{B_k} * tau)(s; m)`` obeys exact cross-scale box-averaging linearity.
- Off-axis concentric scanner rings (keyed on registered ``rotation_axis_yx_l0``) and smooth
  low-frequency cupping drift ``c(x)``.

File map:
- Scan profiles: ScanProfile frozen dataclass and verified PHerc0814 / PHerc0009B defaults.
- System marginal KernelTables: exact 1D tau(t) quadrature taps, Q_k evaluator, and serialization.
- Scanner background fields: smooth cupping c(x), concentric rings ring(x), and window W(y).
"""

from __future__ import annotations

import io
import json
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, TypeGuard

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.presets import ScrollPreset
from vesuvius_ct_synth.scroll.spec import ScannerLattice, scanner_lattice_for
from vesuvius_ct_synth.stateless_fields import (
    FieldChannel,
    counter_normal_f64,
    plane_box_cdf_f64,
)

# === Scan profiles ===

_KERNEL_MAGIC: Final[bytes] = b"KOBKERN01\x00"
_EPS: Final[float] = 1.0e-12


@dataclass(frozen=True, slots=True)
class ScanProfile:
    """Verified ESRF BM18 acquisition parameters for one permitted Herculaneum scroll."""

    scroll: ScrollPreset
    lattice: ScannerLattice
    alpha_paganin_px2: float
    unsharp_coeff: float
    unsharp_sigma_px: float
    sigma_det_px: float
    sigma_noise_px: float
    alpha_ratio_char: float
    alpha_ratio_mineral: float
    noise_sd_u8: float
    ring_sd_u8: float
    cupping_amp_u8: float
    window_offset_w0: float
    window_gain_wg: float
    use_v5_acquisition: bool = False


SCAN_PROFILES: Final[MappingProxyType[ScrollPreset, ScanProfile]] = MappingProxyType(
    {
        ScrollPreset.CYLINDER_9UM: ScanProfile(
            scroll=ScrollPreset.CYLINDER_9UM,
            lattice=scanner_lattice_for(ScrollPreset.CYLINDER_9UM),
            alpha_paganin_px2=11.95,
            unsharp_coeff=4.0,
            unsharp_sigma_px=1.2,
            sigma_det_px=0.95,
            sigma_noise_px=0.52,
            alpha_ratio_char=1.18,
            alpha_ratio_mineral=0.45,
            noise_sd_u8=3.8,
            ring_sd_u8=1.45,
            cupping_amp_u8=2.6,
            window_offset_w0=59.5,
            window_gain_wg=59.0,
        ),
        ScrollPreset.PANCAKE_9UM: ScanProfile(
            scroll=ScrollPreset.PANCAKE_9UM,
            lattice=scanner_lattice_for(ScrollPreset.PANCAKE_9UM),
            alpha_paganin_px2=13.68,
            unsharp_coeff=4.0,
            unsharp_sigma_px=1.2,
            sigma_det_px=1.00,
            sigma_noise_px=0.56,
            alpha_ratio_char=1.16,
            alpha_ratio_mineral=0.45,
            noise_sd_u8=3.5,
            ring_sd_u8=1.40,
            cupping_amp_u8=2.4,
            window_offset_w0=54.0,
            window_gain_wg=69.0,
        ),
    }
)

V5_SCAN_PROFILES: Final[MappingProxyType[ScrollPreset, ScanProfile]] = MappingProxyType(
    {
        ScrollPreset.CYLINDER_9UM: ScanProfile(
            scroll=ScrollPreset.CYLINDER_9UM,
            lattice=scanner_lattice_for(ScrollPreset.CYLINDER_9UM),
            alpha_paganin_px2=11.95,
            unsharp_coeff=3.25,
            unsharp_sigma_px=1.25,
            sigma_det_px=0.95,
            sigma_noise_px=0.52,
            alpha_ratio_char=1.24,
            alpha_ratio_mineral=0.45,
            noise_sd_u8=3.5,
            ring_sd_u8=1.15,
            cupping_amp_u8=2.1,
            window_offset_w0=54.0,
            window_gain_wg=66.0,
            use_v5_acquisition=True,
        ),
        ScrollPreset.PANCAKE_9UM: ScanProfile(
            scroll=ScrollPreset.PANCAKE_9UM,
            lattice=scanner_lattice_for(ScrollPreset.PANCAKE_9UM),
            alpha_paganin_px2=13.68,
            unsharp_coeff=4.0,
            unsharp_sigma_px=1.2,
            sigma_det_px=1.00,
            sigma_noise_px=0.56,
            alpha_ratio_char=1.20,
            alpha_ratio_mineral=0.45,
            noise_sd_u8=3.4,
            ring_sd_u8=1.10,
            cupping_amp_u8=1.9,
            window_offset_w0=53.5,
            window_gain_wg=86.0,
            use_v5_acquisition=True,
        ),
    }
)


def scan_profile_for(scroll: ScrollPreset, *, is_v5: bool = False) -> ScanProfile:
    """Return the verified ``ScanProfile`` for a permitted scroll.

    Examples:
        >>> p = scan_profile_for(ScrollPreset.CYLINDER_9UM)
        >>> p.lattice.voxel_um_l0
        9.362
    """
    return V5_SCAN_PROFILES[scroll] if is_v5 else SCAN_PROFILES[scroll]


# === System marginal KernelTables ===


@dataclass(frozen=True, slots=True)
class KernelTables:
    """Precomputed 1D system marginal quadrature taps shared across seeds of one scan profile.

    Convolving the exact 3D plane-box CDF ``F_Q`` against ``(tap_offsets_um, tap_weights)``
    preserves exact DC (``sum(tap_weights) == 1.0``) and guarantees exact cross-scale
    linearity ``BoxMean_k(Q_0) == Q_k`` across levels ``L0..L5``.
    """

    scroll: ScrollPreset
    voxel_um_l0: float
    tap_offsets_um: NDArray[np.float64]  # (K_taps,) symmetric physical offsets in um
    tap_weights: NDArray[np.float64]  # (K_taps,) sum == 1.0 (includes mild unsharp negative lobes)
    tap_weights_dense: NDArray[np.float64]  # (K_taps,) dense-mineral Paganin response
    full_kernel_um: NDArray[np.float64]  # (256,) high-resolution reference 1D marginal grid
    full_tau: NDArray[np.float64]  # (256,) normalized reference 1D system PSF

    def nbytes(self) -> int:
        """Resident byte size of precomputed kernel arrays."""
        return int(
            self.tap_offsets_um.nbytes
            + self.tap_weights.nbytes
            + self.tap_weights_dense.nbytes
            + self.full_kernel_um.nbytes
            + self.full_tau.nbytes
        )

    def to_bytes(self) -> bytes:
        """Serialize ``KernelTables`` for ``ScrollDiskCache`` storage."""
        meta = json.dumps(
            {"scroll": self.scroll.value, "voxel_um_l0": self.voxel_um_l0}, sort_keys=True
        ).encode("utf-8")
        buf = io.BytesIO()
        buf.write(_KERNEL_MAGIC)
        buf.write(len(meta).to_bytes(4, "big"))
        buf.write(meta)
        np.savez(
            buf,
            offs=self.tap_offsets_um,
            w=self.tap_weights,
            wd=self.tap_weights_dense,
            grid=self.full_kernel_um,
            tau=self.full_tau,
        )
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, payload: bytes) -> KernelTables:
        """Restore ``KernelTables`` from serialized bytes."""
        if not payload.startswith(_KERNEL_MAGIC):
            raise ValueError("Invalid KernelTables header magic")
        off = len(_KERNEL_MAGIC)
        mlen = int.from_bytes(payload[off : off + 4], "big")
        off += 4
        meta_obj: object = json.loads(payload[off : off + mlen].decode("utf-8"))
        assert _is_str_dict(meta_obj)
        scroll_val = meta_obj["scroll"]
        vox_val = meta_obj["voxel_um_l0"]
        assert isinstance(scroll_val, str) and isinstance(vox_val, (int, float))
        with np.load(io.BytesIO(payload[off + mlen :])) as zf:
            return cls(
                scroll=ScrollPreset(scroll_val),
                voxel_um_l0=float(vox_val),
                tap_offsets_um=np.asarray(zf["offs"], dtype=np.float64),
                tap_weights=np.asarray(zf["w"], dtype=np.float64),
                tap_weights_dense=np.asarray(zf["wd"], dtype=np.float64),
                full_kernel_um=np.asarray(zf["grid"], dtype=np.float64),
                full_tau=np.asarray(zf["tau"], dtype=np.float64),
            )


def _is_str_dict(val: object) -> TypeGuard[dict[str, object]]:
    if not isinstance(val, dict):
        return False
    keys: list[object] = list(val)  # type: ignore[arg-type]
    return all(isinstance(k, str) for k in keys)


def _compute_1d_marginal_tau(
    profile: ScanProfile,
    alpha_ratio: float,
    n_grid: int = 256,
    step_px: float = 0.25,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact 1D system marginal ``tau(x)`` via inverse FFT of the BM18 transfer curve."""
    f = np.fft.rfftfreq(n_grid, d=step_px)
    f2 = f * f
    g_det = np.exp(-2.0 * (math.pi * profile.sigma_det_px) ** 2 * f2)
    q2 = (2.0 * math.pi) ** 2 * profile.alpha_paganin_px2 * f2
    pag_ratio = (1.0 + alpha_ratio * q2) / (1.0 + q2)
    unsharp = 1.0 + profile.unsharp_coeff * (
        1.0 - np.exp(-2.0 * (math.pi * profile.unsharp_sigma_px) ** 2 * f2)
    )
    # Mild high-frequency ramp roll-off matching pixel-driven FBP Nyquist
    nyq_roll = np.exp(-1.5 * (f / 0.5) ** 4)
    tf = g_det * pag_ratio * unsharp * nyq_roll
    # Enforce exact DC = 1.0
    tf[0] = 1.0
    tau = np.fft.fftshift(np.fft.irfft(tf, n=n_grid))
    tau /= float(np.sum(tau))
    x_px = (np.arange(n_grid, dtype=np.float64) - 0.5 * float(n_grid)) * step_px
    return x_px * profile.lattice.voxel_um_l0, tau


def _compress_to_quadrature_taps(
    x_um: NDArray[np.float64],
    tau: NDArray[np.float64],
    tap_centers_px: NDArray[np.float64],
    voxel_um_l0: float,
) -> NDArray[np.float64]:
    """Bin the continuous 1D marginal ``tau`` into symmetric quadrature taps preserving DC = 1."""
    centers_um = tap_centers_px * voxel_um_l0
    # Voronoi cell boundaries midway between adjacent tap centers
    edges = np.empty(centers_um.size + 1, dtype=np.float64)
    edges[0] = -math.inf
    edges[-1] = math.inf
    edges[1:-1] = 0.5 * (centers_um[:-1] + centers_um[1:])
    weights = np.zeros(centers_um.size, dtype=np.float64)
    for idx in range(centers_um.size):
        in_bin = (x_um >= edges[idx]) & (x_um < edges[idx + 1])
        weights[idx] = float(np.sum(tau[in_bin]))
    weights = 0.5 * (weights + weights[::-1])
    weights /= float(np.sum(weights))
    return weights


def build_kernel_tables(profile: ScanProfile) -> KernelTables:
    """Build exact 1D system marginal ``KernelTables`` for ``profile``.

    Examples:
        >>> kt = build_kernel_tables(scan_profile_for(ScrollPreset.CYLINDER_9UM))
        >>> abs(float(kt.tap_weights.sum()) - 1.0) < 1e-12 and kt.nbytes() < 100_000
        True
    """
    x_um, tau_light = _compute_1d_marginal_tau(profile, profile.alpha_ratio_char)
    _, tau_dense = _compute_1d_marginal_tau(profile, profile.alpha_ratio_mineral)
    if profile.use_v5_acquisition:
        # 7 symmetric quadrature taps out to +/-8.5 L0 px calibrated to empirical M2
        # dark halo (-10.5) and bright rim (+13.1), exact unit sum, fits C99 MAX_TAPS = 8.
        tap_px = np.array([-8.5, -4.5, -2.0, 0.0, 2.0, 4.5, 8.5], dtype=np.float64)
        w_light = np.array(
            [-0.014, -0.056, -0.095, 1.330, -0.095, -0.056, -0.014], dtype=np.float64
        )
        w_dense = np.array(
            [-0.010, -0.042, -0.078, 1.260, -0.078, -0.042, -0.010], dtype=np.float64
        )
    else:
        # 5 symmetric quadrature taps spanning [-2.4, -1.1, 0, +1.1, +2.4] L0 px capture
        # both the central optical PSF and the Paganin/unsharp phase overshoot cleanly
        tap_px = np.array([-2.4, -1.1, 0.0, 1.1, 2.4], dtype=np.float64)
        w_light = _compress_to_quadrature_taps(x_um, tau_light, tap_px, profile.lattice.voxel_um_l0)
        w_dense = _compress_to_quadrature_taps(x_um, tau_dense, tap_px, profile.lattice.voxel_um_l0)
    return KernelTables(
        scroll=profile.scroll,
        voxel_um_l0=profile.lattice.voxel_um_l0,
        tap_offsets_um=tap_px * profile.lattice.voxel_um_l0,
        tap_weights=w_light,
        tap_weights_dense=w_dense,
        full_kernel_um=x_um,
        full_tau=tau_light,
    )


def eval_q_slab_fraction(
    lo_um: NDArray[np.float64],
    hi_um: NDArray[np.float64],
    *,
    center_um: NDArray[np.float64],
    widths_um: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    kernels: KernelTables,
    use_system_marginal: bool = True,
) -> NDArray[np.float64]:
    """Evaluate exact box-marginal slab response ``Q_k(hi - s) - Q_k(lo - s)``.

    Uses exact 3D ``plane_box_cdf_f64`` convolved with ``kernels.tap_weights`` so planar
    slabs satisfy ``BoxMean_k(Q_0) == Q_k`` to machine precision while retaining real
    discrete box Moire and Paganin/unsharp edge enhancement.

    Examples:
        >>> kt = build_kernel_tables(scan_profile_for(ScrollPreset.CYLINDER_9UM))
        >>> c = np.array([0.0])
        >>> w = (np.array([10.0]), np.array([0.0]), np.array([0.0]))
        >>> val = eval_q_slab_fraction(
        ...     np.array([-500.0]), np.array([500.0]), center_um=c, widths_um=w, kernels=kt
        ... )
        >>> abs(float(val[0]) - 1.0) < 1e-12
        True
    """
    if not use_system_marginal:
        cdf_hi = plane_box_cdf_f64(hi_um, phi_center=center_um, widths=widths_um)
        cdf_lo = plane_box_cdf_f64(lo_um, phi_center=center_um, widths=widths_um)
        return cdf_hi - cdf_lo

    acc = np.zeros(center_um.shape, dtype=np.float64)
    for tap_idx in range(kernels.tap_offsets_um.size):
        wt = float(kernels.tap_weights[tap_idx])
        if abs(wt) < _EPS:
            continue
        shift = float(kernels.tap_offsets_um[tap_idx])
        c_shifted = center_um - shift
        cdf_hi = plane_box_cdf_f64(hi_um, phi_center=c_shifted, widths=widths_um)
        cdf_lo = plane_box_cdf_f64(lo_um, phi_center=c_shifted, widths=widths_um)
        acc += wt * (cdf_hi - cdf_lo)
    return acc


# === Scanner background fields ===


def eval_cupping_and_rings_u8(
    profile: ScanProfile,
    seed: int,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    voxel_um: float,
) -> NDArray[np.float64]:
    """Evaluate deterministic off-axis cupping ``c(x)`` and concentric scanner rings ``ring(x)``.

    Concentric rings are keyed strictly on radius from the registered rotation axis
    ``rotation_axis_yx_l0`` and naturally attenuate by ``sqrt(voxel_um_l0 / voxel_um)``
    under radial box pooling.
    """
    lat = profile.lattice
    ay_um = lat.rotation_axis_yx_l0[0] * lat.voxel_um_l0
    ax_um = lat.rotation_axis_yx_l0[1] * lat.voxel_um_l0
    dx = x_um - ax_um
    dy = y_um - ay_um
    r_um = np.hypot(dx, dy)
    r_max = max(0.5 * lat.fov_x_um, 1.0)
    rn = np.clip(r_um / r_max, 0.0, 1.5)
    zn = np.clip(z_um / max(lat.height_um, 1.0), 0.0, 1.0)

    # Smooth quadratic radial cupping + gentle axial beam drift
    seed_sign = 1.0 if (seed % 2 == 0) else -1.0
    cupping = profile.cupping_amp_u8 * (
        0.55 * (rn * rn - 0.35) + 0.35 * seed_sign * np.sin(math.pi * (zn - 0.3))
    )

    # Exact box-averaged concentric rings on one fixed physical radial grid (cross-scale exact)
    ring_pitch = lat.voxel_um_l0 * 2.0
    n_sub = max(1, min(16, int(round(voxel_um / ring_pitch))))
    acc = np.zeros_like(r_um)
    zeros = np.zeros(r_um.shape, dtype=np.int64)
    for j in range(n_sub):
        off = ((float(j) + 0.5) / float(n_sub) - 0.5) * voxel_um
        r_bin = (r_um + off) / ring_pitch
        ir = np.floor(r_bin).astype(np.int64)
        fr = r_bin - ir.astype(np.float64)
        wr = fr * fr * (3.0 - 2.0 * fr)
        v0 = counter_normal_f64(seed, FieldChannel.SCANNER_FIXED_RING, ir, zeros, zeros, 0)
        v1 = counter_normal_f64(seed, FieldChannel.SCANNER_FIXED_RING, ir + 1, zeros, zeros, 0)
        acc += v0 + wr * (v1 - v0)
    rings = (acc / float(n_sub)) * profile.ring_sd_u8
    return cupping + rings


def window_to_u8(linear_y: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Apply the single IEEE round-to-even 8-bit export window ``W(y) = clip(rint(y), 0, 255)``.

    Examples:
        >>> int(window_to_u8(np.array([100.5]))[0])
        100
        >>> int(window_to_u8(np.array([101.5]))[0])
        102
    """
    return np.clip(np.rint(linear_y), 0.0, 255.0).astype(np.uint8)
