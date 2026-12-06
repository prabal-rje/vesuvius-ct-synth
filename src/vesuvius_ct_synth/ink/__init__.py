"""Parametric, stateless, streamable 3D ancient ink simulation engine (``consolidated/ink/``)."""

from __future__ import annotations

from vesuvius_ct_synth.ink.contaminants import ContaminantField, eval_contaminants_at_uv
from vesuvius_ct_synth.ink.field import (
    InkTwinVolume,
    eval_ink_at_uvn,
    eval_ink_for_stratigraphy,
    render_inked_volume_and_twins,
    sample_ink_recipe,
)
from vesuvius_ct_synth.ink.interactions import (
    InkLayerColumn,
    eval_contact_ghost_thickness,
    eval_ink_column,
)
from vesuvius_ct_synth.ink.spec import (
    ContaminantSpec,
    InkDelta,
    InkFamily,
    InkFieldChannel,
    InkRecipe,
    InkSubstanceSpec,
    InkTwinKind,
    InteractionSpec,
    PerturbationTier,
    SheetInkContext,
    StrokeLayoutSpec,
    StrokeScript,
)
from vesuvius_ct_synth.ink.strokes import StrokeEval, eval_strokes_at_uv
from vesuvius_ct_synth.ink.substances import (
    NIST_XCOM_ELEMENTS,
    DryMaterialComposition,
    TwoChannelOpticalCoeffs,
    composition_optical_ratios,
    element_mu_over_rho_cm2_g,
    mix_compositions,
    resolve_substance_composition,
    substance_optical_coeffs,
)

__all__ = [
    "ContaminantField",
    "ContaminantSpec",
    "DryMaterialComposition",
    "InkDelta",
    "InkFamily",
    "InkFieldChannel",
    "InkLayerColumn",
    "InkRecipe",
    "InkSubstanceSpec",
    "InkTwinKind",
    "InkTwinVolume",
    "InteractionSpec",
    "NIST_XCOM_ELEMENTS",
    "PerturbationTier",
    "SheetInkContext",
    "StrokeEval",
    "StrokeLayoutSpec",
    "StrokeScript",
    "TwoChannelOpticalCoeffs",
    "composition_optical_ratios",
    "element_mu_over_rho_cm2_g",
    "eval_contact_ghost_thickness",
    "eval_contaminants_at_uv",
    "eval_ink_at_uvn",
    "eval_ink_column",
    "eval_ink_for_stratigraphy",
    "eval_strokes_at_uv",
    "mix_compositions",
    "render_inked_volume_and_twins",
    "resolve_substance_composition",
    "sample_ink_recipe",
    "substance_optical_coeffs",
]
