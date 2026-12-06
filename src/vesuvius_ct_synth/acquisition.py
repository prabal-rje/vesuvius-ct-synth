"""Acquisition: First-Principles ESRF BM18 Synchrotron CT Acquisition Chain (R, n, W).

Implements the exact physical acquisition equation ``I(x) = W([R mu](x) + n(x))`` grounded
in the official S3 ``metadata.json`` of PHerc0814 and PHerc0009B (Paganin ``delta/beta = 1000``,
Gaussian unsharp mask ``coeff = 4.0, sigma = 1.2 px``, zero-padded ramp filter, pixel-driven
linear backprojection, off-axis fixed-pattern flat-field residual, and single 8-bit windowing).

Provides BOTH:
- Reference Path: exact Fourier-slice projection -> 2D detector (u, v) filter + noise ->
  zero-padded ramp -> C99 pixel-driven linear backprojection -> single affine window W.
- Fast Path: exact matched cylindrical transfer function T(rho, f_z) + noise crops drawn from
  a small float64 noise bank generated ONCE through the Reference Path, then single window W.

File map:
- Types & constants: RampWindow, AcquisitionParams, NoiseBank, and metadata defaults.
- C99 kernel boundary: clang build/load and typed ctypes wrappers for Fourier-slice & linear BP.
- 2D detector & 3D cylindrical transfer functions: exact Paganin + Unsharp + PSF + Ramp math.
- Reference Path (true 2D projection-domain CT): slab-chunked exact FBP + noise + flat-field.
- Fast Path & noise bank: matched 3D T(rho, f_z) + Reference-Path noise bank + single window W.
"""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.native_build import load_native_kernel
from vesuvius_ct_synth.presets import ScanMetadata, ScrollPreset

# === Types & constants ===

_FBP_CACHE: list[ctypes.CDLL | None] = [None]
_MAX_C_THREADS: Final[int] = 2
_Z_CHUNK: Final[int] = 64
_Z_PAD: Final[int] = 24
_EPS: Final[float] = 1e-12


class RampWindow(Enum):
    """Discrete FBP ramp filter apodization window choices."""

    RAM_LAK = "ram_lak"
    SHEPP_LOGAN = "shepp_logan"
    HAMMING = "hamming"
    HANN = "hann"


@dataclass(frozen=True, slots=True)
class AcquisitionParams:
    """First-principles physical parameters (1..6 + flat-field) for ``I = W(R mu + n)``."""

    scroll: ScrollPreset
    # Known ESRF BM18 Nabu parameters from metadata.json
    voxel_um: float
    alpha_paganin_px2: float  # (lambda*z/(4*pi*dx^2)) * delta_beta_pag
    unsharp_coeff: float  # 4.0 from metadata.json
    unsharp_sigma_px: float  # 1.2 from metadata.json
    # Parameters 1..6 (+ physical detector flat-field residual)
    sigma_det_px: float  # (1) object detector/optics PSF (px)
    sigma_noise_px: float  # (1b) scintillator quantum-noise PSF (px)
    alpha_ratio_light: float  # (2/3) (delta/beta)_char / delta_beta_pag (~1.0)
    alpha_ratio_dense: float  # (3b) (delta/beta)_mineral / delta_beta_pag (< alpha_ratio_light)
    noise_sd_u8: float  # (4) target post-FBP far-void noise SD in gray levels (varies/vol!)
    flat_field_sd_u8: float  # (4b) off-axis fixed-pattern flat-field residual SD in gray levels
    window_gain_wg: float  # (5) gray levels per unit papyrus attenuation (mu=1.0)
    window_offset_w0: float  # (6) air baseline gray level (varies/vol: ~50.8..59.6)
    cupping_amp_u8: float  # (6b) low-frequency ROI cupping/drift SD in gray levels
    # Discrete reconstruction choices
    ramp_window: RampWindow = RampWindow.RAM_LAK
    binning_factor: int = 1  # 1 (native binmean_2 grid) or 2 (post-FBP 2x binning test)
    n_theta: int = 512  # must satisfy >= (pi/2)*N
    axis_radius_px: float = 1100.0  # off-axis distance from scroll rotation center
    axis_azimuth_rad: float = 0.7  # off-axis azimuth angle (drawn uniformly in [0, 2*pi))
    # Optional vertical (Z) PSF widths when continuous-rotation / GHBP XY blur exceeds Z blur
    sigma_det_z_px: float | None = None
    sigma_noise_z_px: float | None = None
    # Post-Paganin slice-wise FBP readout/flat-field residual & Beer-Lambert elliptical-scroll
    # angular photon-noise anisotropy: sigma_sino(theta) = exp(0.5 * a_ell * cos(2*(theta - phi0)))
    post_paganin_noise_ratio: float = 0.0
    elliptical_noise_amp: float = 0.0
    elliptical_noise_azimuth_rad: float = 0.0

    def __post_init__(self) -> None:
        if self.sigma_det_px < 0.0 or self.sigma_noise_px < 0.0:
            raise ValueError("PSF sigma must be non-negative")
        if self.binning_factor not in (1, 2):
            raise ValueError(f"binning_factor must be 1 or 2, got {self.binning_factor}")
        if self.alpha_ratio_dense > self.alpha_ratio_light + 1e-9:
            raise ValueError(
                "Physical violation: iron-rich dense inclusions must have delta/beta <= light char"
            )


@dataclass(frozen=True, slots=True)
class ReferenceNoiseBank:
    """Bank of unrounded float64 Reference-Path noise+flat-field volumes (unit SD)."""

    scroll: ScrollPreset
    params_signature: tuple[float, ...]
    volumes_f64: tuple[NDArray[np.float64], ...]


def default_acquisition_params(meta: ScanMetadata) -> AcquisitionParams:
    """Construct physically grounded default ``AcquisitionParams`` from ESRF ``ScanMetadata``.

    Examples:
        >>> callable(default_acquisition_params)
        True
    """
    is_814 = meta.scroll is ScrollPreset.CYLINDER_9UM
    return AcquisitionParams(
        scroll=meta.scroll,
        voxel_um=meta.voxel_um,
        alpha_paganin_px2=meta.alpha_paganin_px2,
        unsharp_coeff=meta.unsharp_coeff,
        unsharp_sigma_px=meta.unsharp_sigma_px,
        sigma_det_px=0.95 if is_814 else 1.00,
        sigma_noise_px=0.52 if is_814 else 0.56,
        alpha_ratio_light=1.0,
        alpha_ratio_dense=0.35,
        noise_sd_u8=3.8 if is_814 else 3.5,
        flat_field_sd_u8=1.15 if is_814 else 0.75,
        window_gain_wg=92.0 if is_814 else 82.0,
        window_offset_w0=55.0 if is_814 else 54.0,
        cupping_amp_u8=1.4,
        ramp_window=RampWindow.RAM_LAK,
        binning_factor=1,
        n_theta=512,
    )


# === C99 kernel boundary ===


def _load_fbp_kernel() -> ctypes.CDLL:
    if _FBP_CACHE[0] is not None:
        return _FBP_CACHE[0]
    lib = load_native_kernel(
        "ct_fbp_kernel",
        "ct_fbp_kernel.c",
        use_pthreads=True,
    )
    dp = ctypes.POINTER(ctypes.c_double)
    lib.fourier_slice_extract_f64.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        dp,
        ctypes.c_int32,
    ]
    lib.fourier_slice_extract_f64.restype = None
    lib.backproject_linear_f64.argtypes = [
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        dp,
        dp,
        dp,
        ctypes.c_double,
        ctypes.c_int32,
        dp,
        ctypes.c_double,
        ctypes.c_double,
        dp,
        ctypes.c_int32,
    ]
    lib.backproject_linear_f64.restype = None
    _FBP_CACHE[0] = lib
    return lib


# === 2D detector & 3D cylindrical transfer functions ===


def _ramp_apodization(freq_u: NDArray[np.float64], window: RampWindow) -> NDArray[np.float64]:
    af = np.abs(freq_u)
    match window:
        case RampWindow.RAM_LAK:
            return np.ones_like(af)
        case RampWindow.SHEPP_LOGAN:
            return np.asarray(np.sinc(af), dtype=np.float64)
        case RampWindow.HAMMING:
            return np.asarray(0.54 + 0.46 * np.cos(2.0 * np.pi * af), dtype=np.float64)
        case RampWindow.HANN:
            return np.asarray(0.5 * (1.0 + np.cos(2.0 * np.pi * af)), dtype=np.float64)


def detector_object_transfer_2d(
    fv: NDArray[np.float64],
    fu: NDArray[np.float64],
    params: AcquisitionParams,
    is_dense: bool = False,
) -> NDArray[np.float64]:
    """Exact 2D detector transfer function (aperture * PSF * Paganin ratio * Unsharp).

    Examples:
        >>> fv = np.zeros((1, 1), dtype=np.float64)
        >>> fu = np.zeros((1, 1), dtype=np.float64)
        >>> p = AcquisitionParams(
        ...     ScrollPreset.CYLINDER_9UM, 9.362, 11.95, 4.0, 1.2, 0.9, 0.5, 1.0, 0.3,
        ...     3.8, 1.0, 90.0, 55.0, 1.0
        ... )
        >>> abs(float(detector_object_transfer_2d(fv, fu, p)[0, 0]) - 1.0) < 1e-12
        True
    """
    f2 = fv * fv + fu * fu
    aperture = np.sinc(fu) * np.sinc(fv)
    sd_z = params.sigma_det_z_px if params.sigma_det_z_px is not None else params.sigma_det_px
    g_det = np.exp(-2.0 * (np.pi**2) * ((sd_z * fv) ** 2 + (params.sigma_det_px * fu) ** 2))
    alpha_p = params.alpha_paganin_px2
    q2 = (2.0 * np.pi) ** 2 * alpha_p * f2
    alpha_ratio = params.alpha_ratio_dense if is_dense else params.alpha_ratio_light
    pag_ratio = (1.0 + alpha_ratio * q2) / (1.0 + q2)
    unsharp = 1.0 + params.unsharp_coeff * (
        1.0 - np.exp(-2.0 * (np.pi * params.unsharp_sigma_px) ** 2 * f2)
    )
    return np.asarray(aperture * g_det * pag_ratio * unsharp, dtype=np.float64)


def detector_noise_transfer_2d(
    fv: NDArray[np.float64],
    fu: NDArray[np.float64],
    params: AcquisitionParams,
) -> NDArray[np.float64]:
    """Exact 2D detector noise transfer function (noise PSF * Paganin * Unsharp * Ramp).

    Examples:
        >>> fv = np.zeros((1, 1), dtype=np.float64)
        >>> fu = np.array([[0.2]], dtype=np.float64)
        >>> p = AcquisitionParams(
        ...     ScrollPreset.CYLINDER_9UM, 9.362, 11.95, 4.0, 1.2, 0.9, 0.5, 1.0, 0.3,
        ...     3.8, 1.0, 90.0, 55.0, 1.0
        ... )
        >>> float(detector_noise_transfer_2d(fv, fu, p)[0, 0]) > 0.0
        True
    """
    f2 = fv * fv + fu * fu
    sn_z = params.sigma_noise_z_px if params.sigma_noise_z_px is not None else params.sigma_noise_px
    g_n = np.exp(-2.0 * (np.pi**2) * ((sn_z * fv) ** 2 + (params.sigma_noise_px * fu) ** 2))
    q2 = (2.0 * np.pi) ** 2 * params.alpha_paganin_px2 * f2
    pag = 1.0 / (1.0 + q2)
    unsharp = 1.0 + params.unsharp_coeff * (
        1.0 - np.exp(-2.0 * (np.pi * params.unsharp_sigma_px) ** 2 * f2)
    )
    ramp = np.abs(fu) * _ramp_apodization(fu, params.ramp_window)
    h_pre = g_n * pag * unsharp * ramp
    if params.post_paganin_noise_ratio > 0.0:
        h_post = (
            params.post_paganin_noise_ratio
            * np.exp(-2.0 * (np.pi * 1.15) ** 2 * (fu * fu))
            * ramp
        )
        return np.asarray(np.hypot(h_pre, h_post), dtype=np.float64)
    return np.asarray(h_pre, dtype=np.float64)


def cylindrical_object_transfer_3d(
    shape_zyx: tuple[int, int, int],
    params: AcquisitionParams,
    is_dense: bool = False,
) -> NDArray[np.float64]:
    """Matched shift-invariant 3D cylindrical transfer function ``T(rho, f_z)`` for Fast Path.

    Includes detector aperture, PSF, Paganin ratio, Nabu Gaussian unsharp mask, FBP ramp
    apodization, and the linear-backprojection interpolation kernel ``sinc^2(rho)``.

    Examples:
        >>> p = AcquisitionParams(
        ...     ScrollPreset.CYLINDER_9UM, 9.362, 11.95, 4.0, 1.2, 0.9, 0.5, 1.0, 0.3,
        ...     3.8, 1.0, 90.0, 55.0, 1.0
        ... )
        >>> t = cylindrical_object_transfer_3d((16, 16, 16), p)
        >>> abs(float(t[0, 0, 0]) - 1.0) < 1e-12
        True
    """
    nz, ny, nx = shape_zyx
    fz = np.fft.fftfreq(nz).astype(np.float64)[:, None, None]
    fy = np.fft.fftfreq(ny).astype(np.float64)[None, :, None]
    fx = np.fft.rfftfreq(nx).astype(np.float64)[None, None, :]
    rho = np.sqrt(fy * fy + fx * fx)
    # Match 2x-oversampled Reference Path: detector transfer * ramp window * 2x linear BP sinc^2
    h2d = detector_object_transfer_2d(fz, rho, params, is_dense=is_dense)
    bp_lin = np.sinc(0.5 * rho) ** 2
    ramp_w = _ramp_apodization(np.minimum(rho, 0.5), params.ramp_window)
    cutoff = (rho <= 0.5).astype(np.float64)
    return np.asarray(h2d * ramp_w * bp_lin * cutoff, dtype=np.float64)


# === Reference Path (true 2D projection-domain CT) ===


def _next_pow2(n: int) -> int:
    return 1 << int(math.ceil(math.log2(max(n, 2))))


def _project_fourier_slice_slab(
    slab_f64: NDArray[np.float64],
    thetas: NDArray[np.float64],
    nu: int,
) -> NDArray[np.float64]:
    """Exact parallel-beam Radon projection of a ``(dz, N, N)`` slab via Fourier-slice theorem."""
    dz, ny, nx = slab_f64.shape
    assert ny == nx
    m = _next_pow2(max(nu, ny * 2))
    o0 = (m - ny) // 2
    pad = np.zeros((dz, m, m), dtype=np.float64)
    pad[:, o0 : o0 + ny, o0 : o0 + nx] = slab_f64
    f2 = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pad, axes=(1, 2)), axes=(1, 2)), axes=(1, 2))
    f_re = np.ascontiguousarray(f2.real, dtype=np.float64)
    f_im = np.ascontiguousarray(f2.imag, dtype=np.float64)
    cos_th = np.ascontiguousarray(np.cos(thetas), dtype=np.float64)
    sin_th = np.ascontiguousarray(np.sin(thetas), dtype=np.float64)
    freq_s = np.ascontiguousarray(np.fft.fftshift(np.fft.fftfreq(m)), dtype=np.float64)

    n_th = int(thetas.size)
    out_re = np.empty((n_th, dz, m), dtype=np.float64)
    out_im = np.empty((n_th, dz, m), dtype=np.float64)
    lib = _load_fbp_kernel()
    dp = ctypes.POINTER(ctypes.c_double)
    lib.fourier_slice_extract_f64(
        dz,
        m,
        n_th,
        f_re.ctypes.data_as(dp),
        f_im.ctypes.data_as(dp),
        cos_th.ctypes.data_as(dp),
        sin_th.ctypes.data_as(dp),
        freq_s.ctypes.data_as(dp),
        out_re.ctypes.data_as(dp),
        out_im.ctypes.data_as(dp),
        _MAX_C_THREADS,
    )
    slices_c = out_re + 1j * out_im
    profs = np.fft.fftshift(
        np.fft.ifft(np.fft.ifftshift(slices_c, axes=2), axis=2), axes=2
    ).real
    u0 = (m - nu) // 2
    return np.ascontiguousarray(profs[:, :, u0 : u0 + nu], dtype=np.float64)


def _filter_sinogram_2d(
    sino: NDArray[np.float64],
    filt2d: NDArray[np.float64],
    nu_pad: int,
    oversample_2x: bool = True,
) -> NDArray[np.float64]:
    n_th, dz, nu = sino.shape
    pad = np.zeros((n_th, dz, nu_pad), dtype=np.float64)
    pad[:, :, :nu] = sino
    ft = np.fft.rfft2(pad, axes=(1, 2))
    ft *= filt2d[None, :, :]
    if oversample_2x:
        ft_2x = np.zeros((n_th, dz, nu_pad + 1), dtype=np.complex128)
        ft_2x[:, :, : nu_pad // 2 + 1] = ft
        out = np.fft.irfft2(ft_2x, s=(dz, nu_pad * 2), axes=(1, 2))[:, :, : nu * 2] * 2.0
    else:
        out = np.fft.irfft2(ft, s=(dz, nu_pad), axes=(1, 2))[:, :, :nu]
    return np.ascontiguousarray(out, dtype=np.float64)


def _backproject_slab_c(
    sino_f: NDArray[np.float64],
    ny: int,
    nx: int,
    cos_th: NDArray[np.float64],
    sin_th: NDArray[np.float64],
    ff_sino: NDArray[np.float64] | None = None,
    axis_off_xy: tuple[float, float] = (0.0, 0.0),
) -> NDArray[np.float64]:
    n_th, dz, nu = sino_f.shape
    vol = np.empty((dz, ny, nx), dtype=np.float64)
    lib = _load_fbp_kernel()
    dp = ctypes.POINTER(ctypes.c_double)
    sino_c = np.ascontiguousarray(sino_f, dtype=np.float64)
    nu_ff = int(ff_sino.shape[1]) if ff_sino is not None else 0
    ff_c = np.ascontiguousarray(ff_sino, dtype=np.float64) if ff_sino is not None else None
    ff_ptr = ff_c.ctypes.data_as(dp) if ff_c is not None else ctypes.cast(0, dp)
    lib.backproject_linear_f64(
        dz,
        ny,
        nx,
        n_th,
        nu,
        sino_c.ctypes.data_as(dp),
        cos_th.ctypes.data_as(dp),
        sin_th.ctypes.data_as(dp),
        float(math.pi / float(n_th)),
        nu_ff,
        ff_ptr,
        float(axis_off_xy[0]),
        float(axis_off_xy[1]),
        vol.ctypes.data_as(dp),
        _MAX_C_THREADS,
    )
    return vol


def _reference_fbp_object_component(
    mu: NDArray[np.float64],
    params: AcquisitionParams,
    is_dense: bool,
) -> NDArray[np.float64]:
    """Run slab-chunked exact Reference-Path projection, filtering, and linear BP on one field."""
    nz, ny, nx = mu.shape
    assert ny == nx
    n_th = max(params.n_theta, int(math.ceil(0.5 * math.pi * float(ny))) + 16)
    thetas = np.linspace(0.0, math.pi, n_th, endpoint=False, dtype=np.float64)
    cos_th = np.ascontiguousarray(np.cos(thetas), dtype=np.float64)
    sin_th = np.ascontiguousarray(np.sin(thetas), dtype=np.float64)
    nu = int(math.ceil(float(ny) * math.sqrt(2.0))) + 16
    if nu % 2 == 1:
        nu += 1
    nu_pad = _next_pow2(nu * 2)
    out = np.empty((nz, ny, nx), dtype=np.float64)

    for z0 in range(0, nz, _Z_CHUNK):
        z1 = min(z0 + _Z_CHUNK, nz)
        zp0 = max(0, z0 - _Z_PAD)
        zp1 = min(nz, z1 + _Z_PAD)
        # Reflect-pad z boundary to avoid vertical wrap in Paganin+Unsharp
        slab = np.pad(
            mu[zp0:zp1],
            ((z0 - zp0 if zp0 == 0 and z0 > 0 else 0, 0), (0, 0), (0, 0)),
            mode="reflect",
        )
        dz_slab = int(slab.shape[0])
        sino = _project_fourier_slice_slab(slab, thetas, nu)
        fv = np.fft.fftfreq(dz_slab).astype(np.float64)[:, None]
        fu = np.fft.rfftfreq(nu_pad).astype(np.float64)[None, :]
        h_obj = detector_object_transfer_2d(fv, fu, params, is_dense=is_dense)
        ramp = np.abs(fu) * _ramp_apodization(fu, params.ramp_window)
        sino_f = _filter_sinogram_2d(sino, h_obj * ramp, nu_pad, oversample_2x=True)
        rec = _backproject_slab_c(sino_f, ny, nx, cos_th * 2.0, sin_th * 2.0)
        off0 = z0 - zp0
        out[z0:z1] = rec[off0 : off0 + (z1 - z0)]
    return out


def _continuous_angle_ring_backproject(
    ff_filt: NDArray[np.float64],
    n_ext: int,
    ax_x: float,
    ax_y: float,
) -> NDArray[np.float64]:
    """Exact continuous-angle (tomo_n >= 4096) Abel-radial backprojection of detector rings.

    Eliminates discrete ``rad * pi / n_theta`` angular-aliasing echoes while preserving the
    exact off-axis concentric synchrotron ring geometry around ``(ax_x, ax_y)``.
    """
    nz, nu_ff = ff_filt.shape
    yy, xx = np.mgrid[0:n_ext, 0:n_ext].astype(np.float64)
    r_map = np.hypot((xx - 0.5 * float(n_ext)) - ax_x, (yy - 0.5 * float(n_ext)) - ax_y)
    r_min = max(0.0, float(np.min(r_map)) - 4.0)
    r_max = float(np.max(r_map)) + 4.0
    dr = 0.5
    n_r = int(math.ceil((r_max - r_min) / dr)) + 1
    r_grid = r_min + np.arange(n_r, dtype=np.float64) * dr

    # Ensure angular arc step r_max * pi / n_psi <= 1.0 px (matches BM18 tomo_n / 2 ~ 6,000!)
    n_psi = max(4096, int(math.ceil(math.pi * r_max)))
    psi = (np.arange(n_psi, dtype=np.float64) + 0.5) * (math.pi / float(n_psi))
    cos_p = np.cos(psi)
    u_ctr = 0.5 * float(nu_ff)
    ring_1d = np.zeros((nz, n_r), dtype=np.float64)
    for ki in range(n_psi):
        u_idx = u_ctr + r_grid * float(cos_p[ki])
        i0 = np.clip(np.floor(u_idx).astype(np.int64), 0, nu_ff - 2)
        frac = u_idx - i0
        ring_1d += (1.0 - frac)[None, :] * ff_filt[:, i0] + frac[None, :] * ff_filt[:, i0 + 1]
    ring_1d /= float(n_psi)

    r_pos = (r_map - r_min) / dr
    ri0 = np.clip(np.floor(r_pos).astype(np.int64), 0, n_r - 2)
    rf = r_pos - ri0
    return np.ascontiguousarray(
        (1.0 - rf)[None, :, :] * ring_1d[:, ri0] + rf[None, :, :] * ring_1d[:, ri0 + 1],
        dtype=np.float64,
    )


def simulate_reference_noise_f64(
    shape_zyx: tuple[int, int, int],
    params: AcquisitionParams,
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simulate unrounded Reference-Path photon noise AND off-axis flat-field ring noise.

    Returns two independent zero-mean float64 volumes ``(shot_noise, flat_field_noise)``
    each normalized to unit standard deviation on the interior crop so callers can combine
    them with any per-volume ``(noise_sd_u8, flat_field_sd_u8)`` without re-running FBP.

    Examples:
        >>> p = AcquisitionParams(
        ...     ScrollPreset.CYLINDER_9UM, 9.362, 11.95, 4.0, 1.2, 0.9, 0.5, 1.0, 0.3,
        ...     3.8, 1.0, 90.0, 55.0, 1.0, n_theta=128
        ... )
        >>> sn, ff = simulate_reference_noise_f64((32, 32, 32), p, np.random.default_rng(1))
        >>> sn.shape == (32, 32, 32) and abs(float(sn.std()) - 1.0) < 0.05
        True
    """
    nz, ny, nx = shape_zyx
    assert ny == nx
    pad_xy = 16
    n_ext = ny + 2 * pad_xy
    n_th = max(params.n_theta, int(math.ceil(0.5 * math.pi * float(n_ext))) + 16)
    thetas = np.linspace(0.0, math.pi, n_th, endpoint=False, dtype=np.float64)
    cos_th = np.ascontiguousarray(np.cos(thetas), dtype=np.float64)
    sin_th = np.ascontiguousarray(np.sin(thetas), dtype=np.float64)
    nu = int(math.ceil(float(n_ext) * math.sqrt(2.0))) + 16
    if nu % 2 == 1:
        nu += 1
    nu_pad = _next_pow2(nu * 2)

    # Full Z-padded detector noise passes through exact 2D Paganin * Unsharp * Ramp
    nz_pad = nz + 2 * _Z_PAD
    fv = np.fft.fftfreq(nz_pad).astype(np.float64)[:, None]
    fu = np.fft.rfftfreq(nu_pad).astype(np.float64)[None, :]
    h_noise = detector_noise_transfer_2d(fv, fu, params)

    rad = params.axis_radius_px
    ax_x = rad * math.cos(params.axis_azimuth_rad)
    ax_y = rad * math.sin(params.axis_azimuth_rad)

    # 1. Per-angle, per-pixel photon shot noise via literal 1x pixel-driven linear BP
    # With true off-axis rotation center (ax_x, ax_y) (eliminates (64,64) cube-centered
    # radial alias lock!) and Beer-Lambert elliptical-scroll angular attenuation sigma_sino(theta)
    shot_vol = np.zeros((nz, ny, nx), dtype=np.float64)
    ell_w = (
        np.exp(
            0.5
            * params.elliptical_noise_amp
            * np.cos(2.0 * (thetas - params.elliptical_noise_azimuth_rad))
        )
        if params.elliptical_noise_amp > 0.0
        else np.ones(n_th, dtype=np.float64)
    )
    th_chunk = 128
    for t0 in range(0, n_th, th_chunk):
        t1 = min(t0 + th_chunk, n_th)
        dt = t1 - t0
        sino_chunk = (
            rng.standard_normal((dt, nz_pad, nu)).astype(np.float64) * ell_w[t0:t1, None, None]
        )
        sino_f = _filter_sinogram_2d(sino_chunk, h_noise, nu_pad, oversample_2x=False)[
            :, _Z_PAD : _Z_PAD + nz, :
        ]
        rec = _backproject_slab_c(
            sino_f,
            n_ext,
            n_ext,
            cos_th[t0:t1],
            sin_th[t0:t1],
            axis_off_xy=(ax_x, ax_y),
        )
        shot_vol += (float(dt) / float(n_th)) * rec[:, pad_xy : pad_xy + ny, pad_xy : pad_xy + nx]
    shot_vol -= float(np.mean(shot_vol))
    shot_vol /= max(float(np.std(shot_vol)), _EPS)

    # 2. Off-axis Z-persistent detector pixel-column flat-field residual (synchrotron ring arcs!)
    nu_ff = _next_pow2(int(2.0 * (rad + float(n_ext))) + 128)
    ff_raw = rng.standard_normal((nz_pad, nu_ff)).astype(np.float64)
    fu_ff = np.fft.rfftfreq(nu_ff).astype(np.float64)[None, :]
    h_ff = (
        np.exp(-2.0 * (np.pi * 1.6) ** 2 * (fv * fv) - 2.0 * (np.pi * 0.15) ** 2 * (fu_ff * fu_ff))
        * np.abs(fu_ff)
        * _ramp_apodization(fu_ff, params.ramp_window)
    )
    ff_filt = np.fft.irfft2(
        np.fft.rfft2(ff_raw) * h_ff, s=(nz_pad, nu_ff), axes=(0, 1)
    )[_Z_PAD : _Z_PAD + nz, :]
    ff_rec = _continuous_angle_ring_backproject(ff_filt, n_ext, ax_x, ax_y)[
        :, pad_xy : pad_xy + ny, pad_xy : pad_xy + nx
    ]
    ff_rec -= float(np.mean(ff_rec))
    ff_rec /= max(float(np.std(ff_rec)), _EPS)
    return shot_vol, ff_rec


def _cupping_offset_field(
    shape_zyx: tuple[int, int, int],
    amp_u8: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    if amp_u8 <= _EPS:
        return np.zeros(shape_zyx, dtype=np.float64)
    nz, ny, nx = shape_zyx
    white = rng.standard_normal(shape_zyx).astype(np.float64)
    fz = np.fft.fftfreq(nz).astype(np.float64)[:, None, None]
    fy = np.fft.fftfreq(ny).astype(np.float64)[None, :, None]
    fx = np.fft.rfftfreq(nx).astype(np.float64)[None, None, :]
    # Very smooth low-frequency ROI cupping/drift (sigma ~ 48 vox)
    filt = np.exp(-2.0 * (np.pi * 48.0) ** 2 * (fz * fz + fy * fy + fx * fx))
    filt[0, 0, 0] = 0.0
    field = np.fft.irfftn(np.fft.rfftn(white) * filt, s=shape_zyx, axes=(0, 1, 2))
    sd = float(np.std(field))
    return (field - float(np.mean(field))) * (amp_u8 / max(sd, _EPS))


def apply_single_affine_window(
    signal_u8_f64: NDArray[np.float64],
) -> NDArray[np.uint8]:
    """Apply the final single 8-bit rounding and [0, 255] clip ``W(x)``.

    Examples:
        >>> apply_single_affine_window(np.array([-5.0, 55.4, 260.0], dtype=np.float64)).tolist()
        [0, 55, 255]
    """
    return np.clip(np.rint(signal_u8_f64), 0.0, 255.0).astype(np.uint8)


def acquire_reference_ct(
    mu_light: NDArray[np.float64],
    params: AcquisitionParams,
    rng: np.random.Generator,
    mu_dense: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Run the TRUE 2D Projection-Domain Reference Path ``I = W(R mu + n)`` in strict float64.

    Returns ``(ct_u8, ct_unrounded_f64)`` with ZERO post-hoc halo clamps and single rounding.

    Examples:
        >>> p = AcquisitionParams(
        ...     ScrollPreset.CYLINDER_9UM, 9.362, 11.95, 4.0, 1.2, 0.9, 0.5, 1.0, 0.3,
        ...     3.8, 0.8, 90.0, 55.0, 0.5, n_theta=128
        ... )
        >>> u8, f64 = acquire_reference_ct(np.zeros((32, 32, 32)), p, np.random.default_rng(0))
        >>> u8.dtype == np.uint8 and 48.0 < float(f64.mean()) < 62.0
        True
    """
    assert mu_light.dtype == np.float64 and mu_light.ndim == 3
    if params.binning_factor == 2:
        # Optional 2x post-FBP binning mode: run at 2x resolution and average 2x2x2 blocks
        p2 = replace(params, binning_factor=1)
        rec = _reference_fbp_object_component(mu_light, p2, is_dense=False)
        if mu_dense is not None and np.any(mu_dense != 0.0):
            rec = rec + _reference_fbp_object_component(mu_dense, p2, is_dense=True)
        sn, ff = simulate_reference_noise_f64(mu_light.shape, p2, rng)
        tot = params.window_gain_wg * rec
        nz, ny, nx = mu_light.shape
        tot_b = tot.reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).mean(axis=(1, 3, 5))
        sn_b = sn.reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).mean(axis=(1, 3, 5))
        ff_b = ff.reshape(nz // 2, 2, ny // 2, 2, nx // 2, 2).mean(axis=(1, 3, 5))
        sn_b /= max(float(np.std(sn_b)), _EPS)
        ff_b /= max(float(np.std(ff_b)), _EPS)
        cup = _cupping_offset_field(tot_b.shape, params.cupping_amp_u8, rng)
        raw = (
            params.window_offset_w0
            + tot_b
            + params.noise_sd_u8 * sn_b
            + params.flat_field_sd_u8 * ff_b
            + cup
        )
        return apply_single_affine_window(raw), raw

    rec_light = (
        _reference_fbp_object_component(mu_light, params, is_dense=False)
        if np.any(mu_light != 0.0)
        else np.zeros_like(mu_light)
    )
    if mu_dense is not None and np.any(mu_dense != 0.0):
        rec_dense = _reference_fbp_object_component(mu_dense, params, is_dense=True)
        rec_obj = rec_light + rec_dense
    else:
        rec_obj = rec_light

    sn, ff = simulate_reference_noise_f64(mu_light.shape, params, rng)
    cup = _cupping_offset_field(mu_light.shape, params.cupping_amp_u8, rng)
    raw = (
        params.window_offset_w0
        + params.window_gain_wg * rec_obj
        + params.noise_sd_u8 * sn
        + params.flat_field_sd_u8 * ff
        + cup
    )
    return apply_single_affine_window(raw), raw


# === Fast Path & noise bank ===


def build_reference_noise_bank(
    shape_zyx: tuple[int, int, int],
    params: AcquisitionParams,
    n_volumes: int,
    rng: np.random.Generator,
) -> tuple[ReferenceNoiseBank, ReferenceNoiseBank]:
    """Generate small unrounded float64 Reference-Path shot & flat-field noise banks ONCE.

    Examples:
        >>> p = AcquisitionParams(
        ...     ScrollPreset.CYLINDER_9UM, 9.362, 11.95, 4.0, 1.2, 0.9, 0.5, 1.0, 0.3,
        ...     3.8, 0.8, 90.0, 55.0, 0.5, n_theta=128
        ... )
        >>> sb, fb = build_reference_noise_bank((32, 32, 32), p, 1, np.random.default_rng(2))
        >>> len(sb.volumes_f64) == 1 and len(fb.volumes_f64) == 1
        True
    """
    sig = (
        params.alpha_paganin_px2,
        params.unsharp_coeff,
        params.unsharp_sigma_px,
        params.sigma_noise_px,
        float(params.binning_factor),
    )
    shots: list[NDArray[np.float64]] = []
    ffs: list[NDArray[np.float64]] = []
    for _ in range(n_volumes):
        az = float(rng.uniform(0.0, 2.0 * math.pi))
        rad = float(rng.uniform(700.0, 1800.0))
        p_i = replace(params, axis_azimuth_rad=az, axis_radius_px=rad)
        sn, ff = simulate_reference_noise_f64(shape_zyx, p_i, rng)
        shots.append(sn)
        ffs.append(ff)
    return (
        ReferenceNoiseBank(params.scroll, sig, tuple(shots)),
        ReferenceNoiseBank(params.scroll, sig, tuple(ffs)),
    )


def _draw_bank_crop(
    bank: ReferenceNoiseBank,
    target_shape: tuple[int, int, int],
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    src = bank.volumes_f64[int(rng.integers(0, len(bank.volumes_f64)))]
    sz, sy, sx = src.shape
    tz, ty, tx = target_shape
    assert sz >= tz and sy >= ty and sx >= tx, f"Noise bank {src.shape} < target {target_shape}"
    z0 = int(rng.integers(0, sz - tz + 1))
    y0 = int(rng.integers(0, sy - ty + 1))
    x0 = int(rng.integers(0, sx - tx + 1))
    crop = src[z0 : z0 + tz, y0 : y0 + ty, x0 : x0 + tx]
    # Random dihedral symmetry in XY (preserves Z-axis reconstruction structure!)
    k_rot = int(rng.integers(0, 4))
    crop = np.rot90(crop, k=k_rot, axes=(1, 2))
    if bool(rng.integers(0, 2)):
        crop = crop[:, :, ::-1]
    if bool(rng.integers(0, 2)):
        crop = crop[::-1, :, :]
    return np.ascontiguousarray(crop, dtype=np.float64)


def acquire_fast_ct(
    mu_light: NDArray[np.float64],
    params: AcquisitionParams,
    shot_bank: ReferenceNoiseBank,
    ff_bank: ReferenceNoiseBank,
    rng: np.random.Generator,
    mu_dense: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.uint8], NDArray[np.float64]]:
    """Run the matched Fast Path ``I = W(T*mu + n_ref_bank)`` with single 8-bit rounding.

    Examples:
        >>> p = AcquisitionParams(
        ...     ScrollPreset.CYLINDER_9UM, 9.362, 11.95, 4.0, 1.2, 0.9, 0.5, 1.0, 0.3,
        ...     3.8, 0.8, 90.0, 55.0, 0.5, n_theta=128
        ... )
        >>> sb, fb = build_reference_noise_bank((32, 32, 32), p, 1, np.random.default_rng(2))
        >>> u8, f64 = acquire_fast_ct(np.zeros((32, 32, 32)), p, sb, fb, np.random.default_rng(3))
        >>> u8.dtype == np.uint8 and 48.0 < float(f64.mean()) < 62.0
        True
    """
    assert mu_light.dtype == np.float64 and mu_light.ndim == 3
    shape = (int(mu_light.shape[0]), int(mu_light.shape[1]), int(mu_light.shape[2]))
    if np.any(mu_light != 0.0):
        t_light = cylindrical_object_transfer_3d(shape, params, is_dense=False)
        rec = np.fft.irfftn(np.fft.rfftn(mu_light) * t_light, s=shape, axes=(0, 1, 2))
    else:
        rec = np.zeros(shape, dtype=np.float64)

    if mu_dense is not None and np.any(mu_dense != 0.0):
        t_dense = cylindrical_object_transfer_3d(shape, params, is_dense=True)
        rec = rec + np.fft.irfftn(np.fft.rfftn(mu_dense) * t_dense, s=shape, axes=(0, 1, 2))

    sn = _draw_bank_crop(shot_bank, shape, rng)
    ff = _draw_bank_crop(ff_bank, shape, rng)
    cup = _cupping_offset_field(shape, params.cupping_amp_u8, rng)
    raw = (
        params.window_offset_w0
        + params.window_gain_wg * rec
        + params.noise_sd_u8 * sn
        + params.flat_field_sd_u8 * ff
        + cup
    )
    return apply_single_affine_window(raw), raw
