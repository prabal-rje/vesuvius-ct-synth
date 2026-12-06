"""Procedural synchrotron geometry presets and acquisition metadata records.

Provides self-contained physical scanner geometry and phase-contrast parameters
calibrated to published open-access synchrotron tomography configurations, with
zero external data files or network access required.

File map:
- Presets: ScrollPreset closed enum for cylindrical and flattened scroll lattices.
- Metadata: ScanMetadata frozen dataclass and default_scan_metadata lookup.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Final

_HC_EV_NM: Final[float] = 1239.841984


class ScrollPreset(Enum):
    """Built-in synchrotron micro-CT scan presets for procedural scrolls."""

    CYLINDER_9UM = "cylinder_9um"
    PANCAKE_9UM = "pancake_9um"


@dataclass(frozen=True, slots=True)
class ScanMetadata:
    """Synchrotron beamline geometry and phase-contrast reconstruction parameters.

    Examples:
        >>> m = default_scan_metadata(ScrollPreset.CYLINDER_9UM)
        >>> round(m.alpha_paganin_px2, 2)
        11.95
    """

    scroll: ScrollPreset
    scan_radix: str
    beamline: str
    voxel_um: float
    energy_kev: float
    distance_mm: float
    sensor: str
    sensor_binning: int
    scintillator: str
    tomo_n: int
    half_acquisition: bool
    detector_distortion_correction: bool
    phase_method: str
    delta_beta: float
    unsharp_method: str
    unsharp_coeff: float
    unsharp_sigma_px: float
    reconstruction_method: str
    window_f32_min: float
    window_f32_max: float

    @property
    def alpha_paganin_px2(self) -> float:
        """Paganin phase-retrieval length squared in detector pixels."""
        lam_um = (_HC_EV_NM / (self.energy_kev * 1000.0)) * 1e-3
        z_um = self.distance_mm * 1000.0
        return (lam_um * z_um / (4.0 * math.pi * self.voxel_um * self.voxel_um)) * self.delta_beta

    @property
    def ell_paganin_px(self) -> float:
        """Characteristic Paganin filter length in detector pixels."""
        return math.sqrt(max(self.alpha_paganin_px2, 1e-12))

    @property
    def zero_attenuation_u8(self) -> float:
        """Uint8 gray level corresponding to zero attenuation under the export window."""
        span = max(self.window_f32_max - self.window_f32_min, 1e-9)
        return (-self.window_f32_min / span) * 255.0


DEFAULT_SCAN_METADATA: Final[MappingProxyType[ScrollPreset, ScanMetadata]] = MappingProxyType(
    {
        ScrollPreset.CYLINDER_9UM: ScanMetadata(
            scroll=ScrollPreset.CYLINDER_9UM,
            scan_radix="procedural_cylinder_9um",
            beamline="synchrotron_113kev",
            voxel_um=9.362,
            energy_kev=113.0,
            distance_mm=1200.0,
            sensor="sCMOS",
            sensor_binning=2,
            scintillator="LuAG_Ce",
            tomo_n=6000,
            half_acquisition=True,
            detector_distortion_correction=True,
            phase_method="paganin",
            delta_beta=1000.0,
            unsharp_method="gaussian",
            unsharp_coeff=4.0,
            unsharp_sigma_px=1.2,
            reconstruction_method="FBP",
            window_f32_min=-0.015,
            window_f32_max=0.055,
        ),
        ScrollPreset.PANCAKE_9UM: ScanMetadata(
            scroll=ScrollPreset.PANCAKE_9UM,
            scan_radix="procedural_pancake_9um",
            beamline="synchrotron_116kev",
            voxel_um=8.640,
            energy_kev=116.0,
            distance_mm=1200.0,
            sensor="sCMOS",
            sensor_binning=2,
            scintillator="LuAG_Ce",
            tomo_n=6000,
            half_acquisition=True,
            detector_distortion_correction=True,
            phase_method="paganin",
            delta_beta=1000.0,
            unsharp_method="gaussian",
            unsharp_coeff=4.0,
            unsharp_sigma_px=1.2,
            reconstruction_method="FBP",
            window_f32_min=-0.015,
            window_f32_max=0.055,
        ),
    }
)


def default_scan_metadata(preset: ScrollPreset) -> ScanMetadata:
    """Return built-in synchrotron scan metadata for a procedural scroll preset.

    Examples:
        >>> default_scan_metadata(ScrollPreset.PANCAKE_9UM).voxel_um
        8.64
    """
    return DEFAULT_SCAN_METADATA[preset]
