"""Procedural whole-scroll kinematics, stratigraphy, and immutable ScrollBlob package."""

from __future__ import annotations

from vesuvius_ct_synth.scroll.builder import build_scroll_kinematics
from vesuvius_ct_synth.scroll.kinematics import (
    InverseDecodeResult,
    ScrollKinematics,
    forward_map_xyz,
    inverse_decode_xyz,
)
from vesuvius_ct_synth.scroll.scroll import ProceduralScroll, ScrollBlob
from vesuvius_ct_synth.scroll.spec import (
    MAX_BLOB_BYTES,
    MAX_BUILD_SECONDS,
    PERIMETER_REL_TOL,
    MorphologyFamily,
    PlyKind,
    ScannerLattice,
    ScrollBuildReport,
    ScrollRecipe,
    family_to_scroll,
    sample_scroll_recipe,
    scanner_lattice_for,
)
from vesuvius_ct_synth.scroll.stratigraphy import (
    StratigraphyEval,
    eval_internal_cleft_sdf_um,
    evaluate_stratigraphy,
    smooth_sheet_field_f64,
)

__all__ = [
    "InverseDecodeResult",
    "MAX_BLOB_BYTES",
    "MAX_BUILD_SECONDS",
    "MorphologyFamily",
    "PERIMETER_REL_TOL",
    "PlyKind",
    "ProceduralScroll",
    "ScannerLattice",
    "ScrollBlob",
    "ScrollBuildReport",
    "ScrollKinematics",
    "ScrollRecipe",
    "StratigraphyEval",
    "build_scroll_kinematics",
    "eval_internal_cleft_sdf_um",
    "evaluate_stratigraphy",
    "family_to_scroll",
    "forward_map_xyz",
    "inverse_decode_xyz",
    "sample_scroll_recipe",
    "scanner_lattice_for",
    "smooth_sheet_field_f64",
]
