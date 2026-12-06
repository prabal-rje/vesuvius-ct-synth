"""Multi-scale procedural micro-CT simulator for rolled Herculaneum papyrus scrolls.

Generates 100% procedural, MIT-licensed synthetic synchrotron micro-CT data across
every spatial scale from one consistent physical scroll model:
- Whole rolled scrolls (cylindrical and flattened pancake morphologies, L5..L2)
- Arbitrary-size 3D rolled cubes (64^3, 128^3, 192^3, 256^3) at L0..L3 with exact 3D GT
- Matched unrolled papyrus surface slabs (16x256x256) with exact focal-offset GT
- Stateless 3D ancient ink simulation with counterfactual matched twins (T0..T4)
"""

from __future__ import annotations

from vesuvius_ct_synth.engine import AcquisitionMode, ConsolidatedSimResult
from vesuvius_ct_synth.exporters import (
    export_ome_zarr,
    export_tiff_stack_u8,
    export_tifxyz_surface,
    export_volpkg,
)
from vesuvius_ct_synth.ink.spec import InkFamily, InkTwinKind, PerturbationTier
from vesuvius_ct_synth.native_build import build_all_native_kernels
from vesuvius_ct_synth.presets import ScanMetadata, ScrollPreset, default_scan_metadata
from vesuvius_ct_synth.scroll.scroll import ProceduralScroll
from vesuvius_ct_synth.scroll.spec import GeometryVersion, MorphologyFamily, PlyKind
from vesuvius_ct_synth.sdk import (
    LandmarkPoint,
    ScrollSlices,
    build_scroll,
    pick_intact_landmark,
    render_whole_scroll_slices,
    sample_cube,
    sample_unrolled_surface,
    simulate_dual_view_cube,
    simulate_ink_twins,
)
from vesuvius_ct_synth.views.sampler import BoxSample, ScrollSampler, UnrolledPageSample

__version__ = "0.2.0"

__all__ = [
    "AcquisitionMode",
    "BoxSample",
    "ConsolidatedSimResult",
    "GeometryVersion",
    "InkFamily",
    "InkTwinKind",
    "LandmarkPoint",
    "MorphologyFamily",
    "PerturbationTier",
    "PlyKind",
    "ProceduralScroll",
    "ScanMetadata",
    "ScrollPreset",
    "ScrollSampler",
    "ScrollSlices",
    "UnrolledPageSample",
    "__version__",
    "build_all_native_kernels",
    "build_scroll",
    "default_scan_metadata",
    "export_ome_zarr",
    "export_tiff_stack_u8",
    "export_tifxyz_surface",
    "export_volpkg",
    "pick_intact_landmark",
    "render_whole_scroll_slices",
    "sample_cube",
    "sample_unrolled_surface",
    "simulate_dual_view_cube",
    "simulate_ink_twins",
]
