"""Stateless O(1)-per-voxel parametric calligraphic writing geometry (zero baked bitmaps).

Evaluates authentic 24-letter Greek Herculaneum uncial/lunate bookhand, Latin cursive,
non-Greek geometric, and counter-hashed random calligraphic stroke grammars on arbitrary
``(sheet_id, u_um, v_um)`` arrays using closed-form line-segment distance math:
- Exact segment distance ``d``, tangent ``(tu, tv)``, arc-length fraction ``s in [0, 1]``.
- Rotated reed-pen (kalamos) nib width ``w(phi, s)`` with touch-down/lift-off pooling and
  optional split-nib central groove modulation.
- Per-glyph counter-hashed affine jitter (rotation, shear, scale, offset) and baseline
  wobble so no two instances of a character repeat identically.
- Per-dip ink depletion ``L_dip(S_dip)`` and cross-stroke gravity coordinate ``xi_v``.

File map:
- Types & constants: StrokeEval frozen record and glyph-atlas geometry types.
- Parametric glyph atlases: Greek Herculaneum bookhand, Latin, geometric, and random strokes.
- Closed-form stroke evaluator: O(1) tiled cell lookup and vectorized reed-nib coverage.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.ink.spec import (
    InkFieldChannel,
    StrokeLayoutSpec,
    StrokeScript,
    ink_hash_u64,
    ink_normal_f64,
    ink_uniform_f64,
)

# === Types & constants ===

_EPS: Final[float] = 1.0e-12
_TWO_PI: Final[float] = 2.0 * math.pi
# Segment representation: (u0, v0, u1, v1, s0_frac, s1_frac) in unit glyph box [-0.45, 0.45]^2
Segment6 = tuple[float, float, float, float, float, float]
GlyphDef = tuple[Segment6, ...]


@dataclass(frozen=True, slots=True)
class StrokeEval:
    """Point-wise parametric stroke geometry returned in O(1) for any ``(u_um, v_um)``."""

    sdf_um: NDArray[np.float64]  # signed distance to stroke edge (<0 inside, >0 outside)
    coverage: NDArray[np.float64]  # footprint-antialiased ink stroke mask in [0, 1]
    raw_load: NDArray[np.float64]  # relative wet load (dip depletion * pooling * pass sum)
    arc_s: NDArray[np.float64]  # normalized arc-length fraction along owning stroke in [0, 1]
    dip_progress: NDArray[np.float64]  # normalized progress since pen dip in [0, 1]
    tangent_u: NDArray[np.float64]  # unit stroke tangent along u
    tangent_v: NDArray[np.float64]  # unit stroke tangent along v
    lower_edge_xi: NDArray[np.float64]  # signed cross-stroke gravity coord in [-1, 1]
    glyph_id: NDArray[np.int32]  # owning glyph index (-1 in blank space/margins)


# === Parametric glyph atlases ===


def _poly_to_segs(pts: tuple[tuple[float, float], ...]) -> tuple[Segment6, ...]:
    """Convert one open/closed stroke polyline into arc-length-parameterized segments."""
    lens: list[float] = []
    tot = 0.0
    for i in range(len(pts) - 1):
        du = pts[i + 1][0] - pts[i][0]
        dv = pts[i + 1][1] - pts[i][1]
        seg_l = math.hypot(du, dv)
        lens.append(seg_l)
        tot += seg_l
    inv_t = 1.0 / max(tot, _EPS)
    out: list[Segment6] = []
    acc = 0.0
    for i, seg_l in enumerate(lens):
        s0 = acc * inv_t
        acc += seg_l
        s1 = acc * inv_t
        out.append((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], s0, s1))
    return tuple(out)


def _arc_pts(
    cu: float,
    cv: float,
    ru: float,
    rv: float,
    a0: float,
    a1: float,
    n_seg: int = 5,
) -> tuple[tuple[float, float], ...]:
    """Sample a smooth elliptical arc polyline (exact G1 representation for lunate bookhand)."""
    return tuple(
        (
            cu + ru * math.cos(a0 + (a1 - a0) * (k / float(n_seg))),
            cv + rv * math.sin(a0 + (a1 - a0) * (k / float(n_seg))),
        )
        for k in range(n_seg + 1)
    )


def _glyph(*polylines: tuple[tuple[float, float], ...]) -> GlyphDef:
    segs: list[Segment6] = []
    for pl in polylines:
        segs.extend(_poly_to_segs(pl))
    return tuple(segs)


# Authentic 24-letter Herculaneum Greek uncial/lunate bookhand (lunate C, curved E, open omega)
_GREEK_BOOKHAND_ATLAS: Final[tuple[GlyphDef, ...]] = (
    # Alpha (A): curved left bow + diagonal right stem
    _glyph(((-0.34, 0.36), (0.04, -0.36), (0.34, 0.36)), ((-0.20, 0.06), (0.20, 0.02))),
    # Beta (B): stem + two bowls
    _glyph(
        ((-0.28, -0.38), (-0.28, 0.38)),
        ((-0.28, -0.38), (0.12, -0.34), (0.20, -0.16), (0.06, -0.02), (-0.28, -0.02)),
        ((-0.28, -0.02), (0.18, 0.02), (0.26, 0.20), (0.12, 0.36), (-0.28, 0.38)),
    ),
    # Gamma (Γ)
    _glyph(((-0.24, 0.38), (-0.24, -0.36), (0.30, -0.36))),
    # Delta (Δ)
    _glyph(((-0.34, 0.36), (0.0, -0.36), (0.34, 0.36), (-0.34, 0.36))),
    # Lunate Epsilon (Є)
    _glyph(_arc_pts(0.06, 0.0, 0.34, 0.38, 0.55, 5.73, 6), ((-0.26, 0.0), (0.26, 0.0))),
    # Zeta (Z)
    _glyph(((-0.28, -0.34), (0.28, -0.34), (-0.28, 0.34), (0.30, 0.34))),
    # Eta (H)
    _glyph(
        ((-0.28, -0.38), (-0.28, 0.38)),
        ((0.28, -0.38), (0.28, 0.38)),
        ((-0.28, 0.0), (0.28, 0.0)),
    ),
    # Theta (Θ)
    _glyph(_arc_pts(0.0, 0.0, 0.32, 0.38, 0.0, _TWO_PI, 8), ((-0.28, 0.0), (0.28, 0.0))),
    # Iota (I)
    _glyph(((0.0, -0.38), (0.0, 0.38))),
    # Kappa (K)
    _glyph(((-0.26, -0.38), (-0.26, 0.38)), ((0.28, -0.34), (-0.24, 0.02), (0.30, 0.36))),
    # Lambda (Λ)
    _glyph(((-0.32, 0.38), (0.0, -0.36), (0.32, 0.38))),
    # Mu (M) with gently bowed outer stems
    _glyph(((-0.34, 0.38), (-0.28, -0.34), (0.0, 0.14), (0.28, -0.34), (0.34, 0.38))),
    # Nu (N)
    _glyph(((-0.28, 0.38), (-0.28, -0.36), (0.28, 0.36), (0.28, -0.36))),
    # Xi (Ξ)
    _glyph(
        ((-0.28, -0.34), (0.28, -0.34)),
        ((-0.22, 0.0), (0.22, 0.0)),
        ((-0.28, 0.34), (0.28, 0.34)),
    ),
    # Omicron (O)
    _glyph(_arc_pts(0.0, 0.0, 0.30, 0.34, 0.0, _TWO_PI, 8)),
    # Pi (Π)
    _glyph(((-0.28, 0.38), (-0.28, -0.34), (0.28, -0.34), (0.28, 0.38))),
    # Rho (P)
    _glyph(
        ((-0.24, -0.36), (-0.24, 0.42)),
        _arc_pts(-0.08, -0.14, 0.28, 0.22, -1.57, 1.57, 5),
    ),
    # Lunate Sigma (C)  -  iconic Herculaneum papyrus letter!
    _glyph(_arc_pts(0.08, 0.0, 0.34, 0.38, 0.65, 5.63, 7)),
    # Tau (T)
    _glyph(((-0.34, -0.34), (0.34, -0.34)), ((0.0, -0.34), (0.0, 0.38))),
    # Upsilon (Y)
    _glyph(((-0.30, -0.36), (0.0, 0.02), (0.30, -0.36)), ((0.0, 0.02), (0.0, 0.38))),
    # Phi (Φ)
    _glyph(((0.0, -0.44), (0.0, 0.44)), _arc_pts(0.0, 0.0, 0.30, 0.24, 0.0, _TWO_PI, 8)),
    # Chi (X)
    _glyph(((-0.30, -0.36), (0.30, 0.36)), ((0.30, -0.36), (-0.30, 0.36))),
    # Psi (Ψ)
    _glyph(((0.0, -0.40), (0.0, 0.42)), _arc_pts(0.0, -0.12, 0.30, 0.24, 0.15, math.pi - 0.15, 5)),
    # Uncial Omega (ω)
    _glyph(
        _arc_pts(-0.16, 0.06, 0.18, 0.28, 0.0, math.pi + 0.6, 5),
        _arc_pts(0.16, 0.06, 0.18, 0.28, -0.6, math.pi, 5),
    ),
)

# Latin rustic/cursive subset (distinct slant & bowls for cross-script generalization)
_LATIN_CURSIVE_ATLAS: Final[tuple[GlyphDef, ...]] = (
    _glyph(((-0.30, 0.36), (-0.10, -0.36), (0.28, 0.36)), ((-0.20, 0.08), (0.18, 0.06))),
    _glyph(_arc_pts(0.08, 0.0, 0.32, 0.36, 0.70, 5.58, 6)),
    _glyph(((-0.26, -0.36), (-0.26, 0.36)), _arc_pts(-0.18, 0.0, 0.38, 0.36, -1.57, 1.57, 6)),
    _glyph(
        ((-0.24, -0.36), (-0.24, 0.36)),
        ((-0.24, -0.36), (0.26, -0.36)),
        ((-0.24, 0.0), (0.20, 0.0)),
    ),
    _glyph(((-0.26, -0.36), (-0.26, 0.36), (0.26, 0.36))),
    _glyph(
        ((-0.28, -0.36), (-0.28, 0.36)),
        _arc_pts(-0.12, -0.14, 0.28, 0.22, -1.57, 1.57, 5),
        ((-0.04, 0.06), (0.28, 0.36)),
    ),
    _glyph(
        _arc_pts(0.0, -0.16, 0.24, 0.18, -0.4, math.pi + 0.4, 5),
        _arc_pts(0.0, 0.18, 0.24, 0.18, -math.pi + 0.4, 0.4, 5),
    ),
    _glyph(((-0.28, -0.36), (0.0, 0.36), (0.28, -0.36))),
)

# Non-Greek geometric / syllabic-like signs (for aligner & cross-script robustness)
_GEOMETRIC_ATLAS: Final[tuple[GlyphDef, ...]] = (
    _glyph(((-0.32, -0.32), (0.32, -0.32), (0.32, 0.32), (-0.32, 0.32), (-0.32, -0.32))),
    _glyph(((0.0, -0.38), (0.34, 0.0), (0.0, 0.38), (-0.34, 0.0), (0.0, -0.38))),
    _glyph(
        ((-0.34, 0.0), (0.34, 0.0)),
        ((0.0, -0.36), (0.0, 0.36)),
        _arc_pts(0.0, 0.0, 0.24, 0.24, 0.0, _TWO_PI, 6),
    ),
    _glyph(((-0.32, -0.32), (0.0, 0.0), (0.32, -0.32)), ((-0.32, 0.32), (0.0, 0.0), (0.32, 0.32))),
    _glyph(
        ((-0.32, -0.24), (0.32, -0.24)),
        ((-0.32, 0.0), (0.32, 0.0)),
        ((-0.32, 0.24), (0.32, 0.24)),
    ),
    _glyph(_arc_pts(0.0, 0.0, 0.32, 0.32, 0.0, 4.71, 6), ((0.0, 0.0), (0.32, 0.32))),
)

# Pre-pack each atlas into contiguous float64 arrays for O(1) vectorized segment evaluation:
# segs shape (N_glyphs, max_segs, 6), n_segs shape (N_glyphs,)
_MAX_SEGS: Final[int] = 18


def _pack_atlas(atlas: tuple[GlyphDef, ...]) -> tuple[NDArray[np.float64], NDArray[np.int32]]:
    n_g = len(atlas)
    arr = np.zeros((n_g, _MAX_SEGS, 6), dtype=np.float64)
    cnt = np.zeros(n_g, dtype=np.int32)
    for gi, gdef in enumerate(atlas):
        m = min(len(gdef), _MAX_SEGS)
        cnt[gi] = m
        for si in range(m):
            arr[gi, si] = gdef[si]
    return arr, cnt


_PackedAtlas = tuple[NDArray[np.float64], NDArray[np.int32]]
_PACKED_ATLASES: Final[MappingProxyType[StrokeScript, _PackedAtlas]] = MappingProxyType(
    {
        StrokeScript.GREEK_BOOKHAND: _pack_atlas(_GREEK_BOOKHAND_ATLAS),
        StrokeScript.LATIN_CURSIVE: _pack_atlas(_LATIN_CURSIVE_ATLAS),
        StrokeScript.NON_GREEK_GEOMETRIC: _pack_atlas(_GEOMETRIC_ATLAS),
        StrokeScript.RANDOM_CALLIGRAPHIC: _pack_atlas(
            _GREEK_BOOKHAND_ATLAS[:8] + _LATIN_CURSIVE_ATLAS + _GEOMETRIC_ATLAS
        ),
    }
)


# === Closed-form stroke evaluator ===


def _eval_slot_candidate(
    seed: int,
    layout: StrokeLayoutSpec,
    atlas_segs: NDArray[np.float64],
    atlas_cnt: NDArray[np.int32],
    sheet_id: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    slot_j: NDArray[np.int64],
    line_l: NDArray[np.int64],
    fp_um: float,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.int32],
]:
    """Evaluate exact closed-form segment distances for one ``(slot_j, line_l)`` cell."""
    n_pts = u_um.size
    n_glyphs = int(atlas_cnt.size)
    # Deterministic glyph choice + ~11% word-space gaps
    h_slot = ink_hash_u64(seed, InkFieldChannel.GLYPH_STREAM, slot_j, line_l, sheet_id, 0)
    is_space = (h_slot & np.uint64(15)) == np.uint64(0)
    gid = (h_slot % np.uint64(n_glyphs)).astype(np.int32)
    gid = np.where(is_space, -1, gid)

    # Optional column margins for whole-scroll views
    if layout.enable_margins:
        period = layout.column_width_um + layout.margin_width_um
        in_margin = np.mod(u_um, period) >= layout.column_width_um
        gid = np.where(in_margin, -1, gid)

    # Per-glyph baseline wobble & counter-hashed affine jitter (never identical stamps!)
    wob = layout.baseline_wobble_um * ink_normal_f64(
        seed, InkFieldChannel.GLYPH_JITTER, slot_j // 3, line_l, sheet_id, 1
    )
    du_j = 0.10 * layout.char_advance_um * ink_normal_f64(
        seed, InkFieldChannel.GLYPH_JITTER, slot_j, line_l, sheet_id, 2
    )
    dv_j = 0.08 * layout.glyph_height_um * ink_normal_f64(
        seed, InkFieldChannel.GLYPH_JITTER, slot_j, line_l, sheet_id, 3
    )
    rot_j = 0.09 * ink_normal_f64(
        seed, InkFieldChannel.GLYPH_JITTER, slot_j, line_l, sheet_id, 4
    )
    sc_raw = ink_normal_f64(seed, InkFieldChannel.GLYPH_JITTER, slot_j, line_l, sheet_id, 5)
    sc_j = np.clip(1.0 + 0.09 * sc_raw, 0.78, 1.25)
    shear_j = 0.12 * ink_normal_f64(
        seed, InkFieldChannel.GLYPH_JITTER, slot_j, line_l, sheet_id, 6
    )

    cu = (slot_j.astype(np.float64) + 0.5) * layout.char_advance_um + du_j
    cv = (line_l.astype(np.float64) + 0.5) * layout.line_pitch_um + wob + dv_j
    # Map query (u, v) into glyph unit box via inverse affine jitter
    ru = u_um - cu
    rv = v_um - cv
    cos_r = np.cos(-rot_j)
    sin_r = np.sin(-rot_j)
    gu_rot = cos_r * ru - sin_r * rv
    gv_rot = sin_r * ru + cos_r * rv
    scale_u = layout.char_advance_um * 0.88 * sc_j
    scale_v = layout.glyph_height_um * sc_j
    pu = (gu_rot - shear_j * gv_rot) / np.maximum(scale_u, _EPS)
    pv = gv_rot / np.maximum(scale_v, _EPS)
    mean_scale = 0.5 * (scale_u + scale_v)

    best_sdf = np.full(n_pts, 1.0e6, dtype=np.float64)
    best_s = np.zeros(n_pts, dtype=np.float64)
    best_tu = np.ones(n_pts, dtype=np.float64)
    best_tv = np.zeros(n_pts, dtype=np.float64)
    best_xi_v = np.zeros(n_pts, dtype=np.float64)
    pass_cov_sum = np.zeros(n_pts, dtype=np.float64)

    # Bounding-box quick cull: only evaluate points near active non-space glyphs
    active = (gid >= 0) & (np.abs(pu) < 0.95) & (np.abs(pv) < 0.95)
    if not bool(np.any(active)):
        return (
            best_sdf,
            np.zeros(n_pts, dtype=np.float64),
            best_s,
            best_tu,
            best_tv,
            best_xi_v,
            np.ones(n_pts, dtype=np.float64),
            gid,
        )

    idx = np.flatnonzero(active)
    g_act = gid[idx]
    pu_a = pu[idx]
    pv_a = pv[idx]
    ms_a = mean_scale[idx]
    segs_a = atlas_segs[g_act]  # (M, _MAX_SEGS, 6)
    cnt_a = atlas_cnt[g_act]  # (M,)
    max_k = int(np.max(cnt_a))

    cos_nib = math.cos(layout.nib_angle_rad)
    sin_nib = math.sin(layout.nib_angle_rad)
    hw_w = 0.5 * layout.nib_width_um
    hw_t = 0.5 * layout.nib_thickness_um

    sdf_a = np.full(idx.size, 1.0e6, dtype=np.float64)
    s_a = np.zeros(idx.size, dtype=np.float64)
    tu_a = np.ones(idx.size, dtype=np.float64)
    tv_a = np.zeros(idx.size, dtype=np.float64)
    xiv_a = np.zeros(idx.size, dtype=np.float64)
    cov_sum_a = np.zeros(idx.size, dtype=np.float64)

    for k in range(max_k):
        valid_k = k < cnt_a
        if not bool(np.any(valid_k)):
            break
        u0 = segs_a[:, k, 0]
        v0 = segs_a[:, k, 1]
        u1 = segs_a[:, k, 2]
        v1 = segs_a[:, k, 3]
        s0 = segs_a[:, k, 4]
        s1 = segs_a[:, k, 5]
        du = u1 - u0
        dv = v1 - v0
        len2 = np.maximum(du * du + dv * dv, _EPS)
        t_proj = np.clip(((pu_a - u0) * du + (pv_a - v0) * dv) / len2, 0.0, 1.0)
        cu_p = u0 + t_proj * du
        cv_p = v0 + t_proj * dv
        rx = (pu_a - cu_p) * ms_a
        ry = (pv_a - cv_p) * ms_a
        dist_um = np.hypot(rx, ry)

        seg_len = np.sqrt(len2)
        tx = du / seg_len
        ty = dv / seg_len
        s_loc = s0 + t_proj * (s1 - s0)
        # Rectangular reed-nib (kalamos) directional half-width + touch-down/lift-off pooling
        cross_nib = np.abs(tx * sin_nib - ty * cos_nib)
        dot_nib = np.abs(tx * cos_nib + ty * sin_nib)
        pool = 1.0 + layout.start_stop_pool_gain * (
            np.exp(-s_loc / 0.12) + np.exp(-(1.0 - s_loc) / 0.10)
        )
        half_w = (hw_w * cross_nib + hw_t * dot_nib) * (0.88 + 0.12 * pool)
        sdf_k = np.where(valid_k, dist_um - half_w, 1.0e6)

        cov_k = np.where(valid_k, np.clip(0.5 - sdf_k / max(fp_um, 2.0), 0.0, 1.0), 0.0)
        cov_sum_a += cov_k * pool

        better = sdf_k < sdf_a
        sdf_a = np.where(better, sdf_k, sdf_a)
        s_a = np.where(better, s_loc, s_a)
        tu_a = np.where(better, tx, tu_a)
        tv_a = np.where(better, ty, tv_a)
        xiv_a = np.where(better, np.clip(ry / np.maximum(half_w, 2.0), -1.0, 1.0), xiv_a)

    best_sdf[idx] = sdf_a
    best_s[idx] = s_a
    best_tu[idx] = tu_a
    best_tv[idx] = tv_a
    best_xi_v[idx] = xiv_a
    pass_cov_sum[idx] = np.minimum(cov_sum_a, 2.2)

    # Per-dip ink depletion cycle (~18-32 characters per pen dip)
    dip_len_slots = max(int(round(layout.dip_decay_length_um / layout.char_advance_um)), 6)
    phase = (
        ink_hash_u64(seed, InkFieldChannel.GLYPH_STREAM, line_l, sheet_id, np.zeros_like(line_l), 7)
        % np.uint64(dip_len_slots)
    ).astype(np.int64)
    dip_pos = np.mod(slot_j + phase, dip_len_slots).astype(np.float64) / float(dip_len_slots)
    dip_gain = 0.58 + 0.42 * np.exp(-2.2 * dip_pos)
    return best_sdf, pass_cov_sum, best_s, best_tu, best_tv, best_xi_v, dip_gain, gid


def eval_strokes_at_uv(
    seed: int,
    layout: StrokeLayoutSpec,
    sheet_id: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    *,
    footprint_um: float = 9.362,
) -> StrokeEval:
    """Evaluate exact stateless O(1)-per-voxel calligraphic strokes at arbitrary ``(u, v)``.

    Checks the owning glyph cell plus horizontal neighbors ``j-1, j+1`` (preventing any
    glyph clipping at cell seams) with zero baked bitmaps and zero RNG consumption.

    Examples:
        >>> sid = np.zeros(16, dtype=np.int64)
        >>> u = np.linspace(0.0, 500.0, 16)
        >>> v = np.full(16, 170.0)
        >>> st = eval_strokes_at_uv(42, StrokeLayoutSpec(), sid, u, v)
        >>> st.coverage.shape == (16,) and bool(np.all((st.coverage >= 0.0) & (st.coverage <= 1.0)))
        True
    """
    orig_shape = u_um.shape
    u_f = np.asarray(u_um, dtype=np.float64).ravel()
    v_f = np.asarray(v_um, dtype=np.float64).ravel()
    s_f = np.asarray(sheet_id, dtype=np.int64).ravel()
    n_pts = u_f.size

    atlas_segs, atlas_cnt = _PACKED_ATLASES[layout.script]
    j0 = np.floor(u_f / layout.char_advance_um).astype(np.int64)
    l0 = np.floor(v_f / layout.line_pitch_um).astype(np.int64)

    best_sdf = np.full(n_pts, 1.0e6, dtype=np.float64)
    total_load = np.zeros(n_pts, dtype=np.float64)
    best_s = np.zeros(n_pts, dtype=np.float64)
    best_tu = np.ones(n_pts, dtype=np.float64)
    best_tv = np.zeros(n_pts, dtype=np.float64)
    best_xi = np.zeros(n_pts, dtype=np.float64)
    best_dip = np.zeros(n_pts, dtype=np.float64)
    best_gid = np.full(n_pts, -1, dtype=np.int32)

    for dj in (-1, 0, 1):
        sdf_c, load_c, s_c, tu_c, tv_c, xi_c, dip_c, gid_c = _eval_slot_candidate(
            seed, layout, atlas_segs, atlas_cnt, s_f, u_f, v_f, j0 + dj, l0, footprint_um
        )
        total_load += load_c * dip_c
        better = sdf_c < best_sdf
        best_sdf = np.where(better, sdf_c, best_sdf)
        best_s = np.where(better, s_c, best_s)
        best_tu = np.where(better, tu_c, best_tu)
        best_tv = np.where(better, tv_c, best_tv)
        best_xi = np.where(better, xi_c, best_xi)
        best_dip = np.where(better, 1.0 - np.clip((dip_c - 0.58) / 0.42, 0.0, 1.0), best_dip)
        best_gid = np.where(better, gid_c, best_gid)

    # Subtle reed split-nib groove modulation near stroke center (15% dip on ~12% of strokes)
    nib_hash = ink_uniform_f64(seed, InkFieldChannel.GLYPH_JITTER, j0, l0, s_f, 19)
    split_active = nib_hash < 0.14
    center_groove = np.exp(-((best_xi * 4.5) ** 2))
    total_load = np.where(split_active, total_load * (1.0 - 0.18 * center_groove), total_load)

    cov = np.clip(0.5 - best_sdf / max(footprint_um, 2.0), 0.0, 1.0)
    # Zero out invalid negative sheet IDs cleanly
    valid_s = s_f >= 0
    cov = np.where(valid_s, cov, 0.0)
    total_load = np.where(valid_s, np.minimum(total_load, 2.4), 0.0)
    best_sdf = np.where(valid_s, best_sdf, 1.0e6)
    best_gid = np.where(valid_s & (cov > 0.01), best_gid, -1)

    return StrokeEval(
        sdf_um=best_sdf.reshape(orig_shape),
        coverage=cov.reshape(orig_shape),
        raw_load=total_load.reshape(orig_shape),
        arc_s=best_s.reshape(orig_shape),
        dip_progress=best_dip.reshape(orig_shape),
        tangent_u=best_tu.reshape(orig_shape),
        tangent_v=best_tv.reshape(orig_shape),
        lower_edge_xi=best_xi.reshape(orig_shape),
        glyph_id=best_gid.reshape(orig_shape),
    )
