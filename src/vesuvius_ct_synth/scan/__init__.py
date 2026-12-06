"""Cross-scale ESRF BM18 scanner profiles, dyadic noise tree, and pyramid CT renderer."""

from __future__ import annotations

from vesuvius_ct_synth.scan.noise_tree import scanner_noise_box_u8_f64
from vesuvius_ct_synth.scan.pyramid import (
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
    eval_cupping_and_rings_u8,
    eval_q_slab_fraction,
    scan_profile_for,
    window_to_u8,
)

__all__ = [
    "KernelTables",
    "OutputMode",
    "RenderMode",
    "RenderOptions",
    "ScanProfile",
    "build_kernel_tables",
    "eval_cupping_and_rings_u8",
    "eval_q_slab_fraction",
    "render_arbitrary_grid",
    "render_level_box",
    "render_whole_scroll_level",
    "scan_profile_for",
    "scanner_noise_box_u8_f64",
    "window_to_u8",
]
