"""Seed-deterministic physical builders for V5 bends, oblique GHSS folds, tears, and warp.

Constructs a certified ``V5StackOp`` for both ``PHerc0814``-class multi-lobed cylinders and
``PHerc0009B``-class flattened pancakes while analytically guaranteeing:
- ``det J == 1`` on every compact 3D bend ``V5BendOp``.
- ``1 + h_s >= 0.25`` on every oblique GHSS fold ``V5GhssOp`` via ``ls_um >= 2.65 * |amp_um|``.
- Strictly disjoint bank images on every localized drag-folded widening tear ``V5TearOp`` via
  ``|slip_s0| <= 0.65 * half_len_a``.
- Strictly positive wrap slope ``dWp/dkappa >= 0.35`` on ``V5PacketWarpOp``.

File map:
- Orthonormal & AABB helpers: deterministic unit-axis sampling and tight world-space boxes.
- Family builders: PHerc0814 and PHerc0009B bend, GHSS, tear, and packet-warp constructors.
- Public factory: build_v5_stack_op(recipe, o7, rng).
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.kinematics import CenterlineOp, eval_bspline_1d
from vesuvius_ct_synth.scroll.spec import MorphologyFamily, ScrollRecipe
from vesuvius_ct_synth.scroll.v5_folds import (
    V5BendOp,
    V5GhssOp,
    V5PacketWarpOp,
    V5StackOp,
    V5TearOp,
)
from vesuvius_ct_synth.scroll.v5_kinks import (
    V5CutterOp,
    V5KinkOp,
    empty_v5_cutters,
    empty_v5_kinks,
)
from vesuvius_ct_synth.scroll.v5_ribbons import (
    v5_ribbons_from_npz,
    v5_ribbons_to_arrays,
)

# === Orthonormal & AABB helpers ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12


def _unit_vec(v: NDArray[np.float64]) -> NDArray[np.float64]:
    n = float(np.linalg.norm(v))
    if n < _EPS:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return v / n


def _orthonormal_frame(a_in: NDArray[np.float64], roll_rad: float) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    a = _unit_vec(a_in)
    ref = (
        np.array([0.0, 0.0, 1.0], dtype=np.float64)
        if abs(float(a[2])) < 0.85
        else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    )
    t1 = _unit_vec(np.cross(a, ref))
    t2 = _unit_vec(np.cross(a, t1))
    cr, sr = math.cos(roll_rad), math.sin(roll_rad)
    e1 = cr * t1 + sr * t2
    e2 = -sr * t1 + cr * t2
    return a, e1, e2


def _axis_center_at_z(o7: CenterlineOp, z_um: float) -> tuple[float, float]:
    za = np.array([z_um], dtype=np.float64)
    cx, _ = eval_bspline_1d(o7.ctrl_x_um, za, o7.dz_um, o7.height_um)
    cy, _ = eval_bspline_1d(o7.ctrl_y_um, za, o7.dz_um, o7.height_um)
    return float(cx[0]), float(cy[0])


def _box_from_frame(
    center: NDArray[np.float64],
    u0: NDArray[np.float64],
    r0: float,
    u1: NDArray[np.float64],
    r1: float,
    u2: NDArray[np.float64],
    r2: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    ext = np.abs(u0) * r0 + np.abs(u1) * r1 + np.abs(u2) * r2 + 120.0
    return center - ext, center + ext


# === Family builders ===


def _build_bends_0814(
    recipe: ScrollRecipe, o7: CenterlineOp, rng: np.random.Generator
) -> V5BendOp:
    """Three gentle XY petal hooks (zero horizontal cylinder tilts, zero XZ/YZ bullseyes)."""
    z_lo = recipe.active_z_lo_um + 5_000.0
    z_hi = recipe.active_z_hi_um - 5_000.0
    z_span = max(z_hi - z_lo, 20_000.0)
    n_b = 3
    centers = np.zeros((n_b, 3), dtype=np.float64)
    axes = np.zeros((n_b, 3), dtype=np.float64)
    angles = np.zeros(n_b, dtype=np.float64)
    r_in = np.zeros(n_b, dtype=np.float64)
    r_out = np.zeros(n_b, dtype=np.float64)
    l_in = np.zeros(n_b, dtype=np.float64)
    l_out = np.zeros(n_b, dtype=np.float64)
    b_lo = np.zeros((n_b, 3), dtype=np.float64)
    b_hi = np.zeros((n_b, 3), dtype=np.float64)

    for i in range(n_b):
        z_c = z_lo + ((float(i) + float(rng.uniform(0.20, 0.80))) / float(n_b)) * z_span
        cx, cy = _axis_center_at_z(o7, z_c)
        phi = float(rng.uniform(0.0, _TWO_PI))
        rad_off = float(rng.uniform(0.26, 0.58)) * recipe.r_outer_um
        c = np.array([cx + rad_off * math.cos(phi), cy + rad_off * math.sin(phi), z_c])
        ax = _unit_vec(
            np.array(
                [float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14)), 1.0],
                dtype=np.float64,
            )
        )
        deg = float(rng.uniform(28.0, 46.0))
        ri = float(rng.uniform(2_200.0, 3_600.0))
        ro = float(rng.uniform(7_500.0, 11_500.0))
        li = float(rng.uniform(3_600.0, 6_000.0))
        lo = float(rng.uniform(9_000.0, 14_000.0))
        sgn = float(rng.choice([-1.0, 1.0]))
        a_u, e1, e2 = _orthonormal_frame(ax, 0.0)
        lo_box, hi_box = _box_from_frame(c, a_u, lo, e1, ro, e2, ro)
        centers[i], axes[i], angles[i] = c, a_u, sgn * math.radians(deg)
        r_in[i], r_out[i], l_in[i], l_out[i] = ri, ro, li, lo
        b_lo[i], b_hi[i] = lo_box, hi_box
    return V5BendOp(centers, axes, angles, r_in, r_out, l_in, l_out, b_lo, b_hi)


def _build_bends_0009b(
    recipe: ScrollRecipe, o7: CenterlineOp, rng: np.random.Generator
) -> V5BendOp:
    """Ultra-gentle interior bends plus outer-margin bends for shredded left edge."""
    z_lo = recipe.active_z_lo_um + 4_000.0
    z_hi = recipe.active_z_hi_um - 4_000.0
    z_span = max(z_hi - z_lo, 15_000.0)
    n_b = 4
    centers = np.zeros((n_b, 3), dtype=np.float64)
    axes = np.zeros((n_b, 3), dtype=np.float64)
    angles = np.zeros(n_b, dtype=np.float64)
    r_in = np.zeros(n_b, dtype=np.float64)
    r_out = np.zeros(n_b, dtype=np.float64)
    l_in = np.zeros(n_b, dtype=np.float64)
    l_out = np.zeros(n_b, dtype=np.float64)
    b_lo = np.zeros((n_b, 3), dtype=np.float64)
    b_hi = np.zeros((n_b, 3), dtype=np.float64)

    for i in range(n_b):
        z_c = z_lo + ((float(i) + float(rng.uniform(0.2, 0.8))) / float(n_b)) * z_span
        cx, cy = _axis_center_at_z(o7, z_c)
        if i == 0:
            # Gentle centered macro bow across pancake width (stays well inside FOV)
            c = np.array([cx + float(rng.uniform(-4_000.0, 4_000.0)), cy, z_c])
            ax = _unit_vec(
                np.array([float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.15, 0.15)), 1.0])
            )
            deg = float(rng.uniform(14.0, 22.0))
            ri, ro = float(rng.uniform(8_000.0, 12_000.0)), float(rng.uniform(24_000.0, 32_000.0))
            li, lo = float(rng.uniform(10_000.0, 14_000.0)), float(rng.uniform(26_000.0, 36_000.0))
        else:
            # Distributed gentle body/edge bends (never piled solely on left edge)
            c = np.array([cx + float(rng.uniform(-16_000.0, 16_000.0)), cy, z_c])
            ax = _unit_vec(
                np.array([float(rng.uniform(-0.25, 0.25)), 0.85, float(rng.uniform(-0.45, 0.45))])
            )
            deg = float(rng.uniform(6.0, 14.0))
            ri, ro = float(rng.uniform(2_500.0, 4_500.0)), float(rng.uniform(8_500.0, 14_500.0))
            li, lo = float(rng.uniform(3_500.0, 6_500.0)), float(rng.uniform(10_000.0, 16_000.0))
        sgn = float(rng.choice([-1.0, 1.0]))
        a_u, e1, e2 = _orthonormal_frame(ax, 0.0)
        lo_box, hi_box = _box_from_frame(c, a_u, lo, e1, ro, e2, ro)
        centers[i], axes[i], angles[i] = c, a_u, sgn * math.radians(deg)
        r_in[i], r_out[i], l_in[i], l_out[i] = ri, ro, li, lo
        b_lo[i], b_hi[i] = lo_box, hi_box
    return V5BendOp(centers, axes, angles, r_in, r_out, l_in, l_out, b_lo, b_hi)


def _build_ghss_0814(
    recipe: ScrollRecipe, o7: CenterlineOp, rng: np.random.Generator
) -> V5GhssOp:
    """Zero Gaussian domes on V5d 0814 (replaced entirely by planar kink-hinge slabs)."""
    del recipe, o7, rng
    z0 = np.zeros(0, dtype=np.float64)
    z03 = np.zeros((0, 3), dtype=np.float64)
    z0i = np.zeros(0, dtype=np.int32)
    return V5GhssOp(z0i, z0i, z03, z03, z03, z03, z0, z0, z0, z0, z0, z03, z03)


def _build_ghss_0009b(
    recipe: ScrollRecipe, o7: CenterlineOp, rng: np.random.Generator
) -> V5GhssOp:
    """Zero Gaussian domes on V5i 0009B (eliminates AABB edge seams and dome bullseyes)."""
    del recipe, o7, rng
    z0 = np.zeros(0, dtype=np.float64)
    z03 = np.zeros((0, 3), dtype=np.float64)
    z0i = np.zeros(0, dtype=np.int32)
    return V5GhssOp(z0i, z0i, z03, z03, z03, z03, z0, z0, z0, z0, z0, z03, z03)


def _axial_hinge_frame(
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Sample an oblique 3D crumpled crush frame (organic XZ/YZ folds, zero compact domes)."""
    phi = float(rng.uniform(0.0, _TWO_PI))
    z_tilt = float(rng.uniform(-0.24, 0.24))
    a_u = _unit_vec(np.array([math.cos(phi), math.sin(phi), z_tilt], dtype=np.float64))
    z_ref = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    e1 = _unit_vec(np.cross(a_u, z_ref))
    e2 = _unit_vec(np.cross(a_u, e1))
    return a_u, e1, e2


def _sample_0814_kink_tier(
    idx: int, rng: np.random.Generator
) -> tuple[float, float, float, float, float, float, float, float, float]:
    """Return ``(slot, rad_frac, a_mag, wh, ht, hb, lp, ws, wa)`` for 3D crumpled folds."""
    if idx < 12:
        slot = (float(idx) + float(rng.uniform(0.10, 0.90))) / 12.0
        a_mag = float(rng.uniform(1_250.0, 1_950.0))
        return (
            slot,
            float(rng.uniform(0.06, 0.58)),
            a_mag,
            float(rng.uniform(1_350.0, 2_250.0)),
            float(rng.uniform(3_200.0, 5_600.0)),
            float(rng.uniform(5_400.0, 9_800.0)),
            float(rng.uniform(3_200.0, 5_600.0)),
            max(a_mag / 0.16, float(rng.uniform(11_000.0, 16_000.0))),
            float(rng.uniform(750.0, 1_450.0)),
        )
    if idx < 24:
        slot = (float(idx - 12) + float(rng.uniform(0.10, 0.90))) / 12.0
        a_mag = float(rng.uniform(580.0, 1_050.0))
        return (
            slot,
            float(rng.uniform(0.08, 0.76)),
            a_mag,
            float(rng.uniform(820.0, 1_450.0)),
            float(rng.uniform(1_600.0, 2_900.0)),
            float(rng.uniform(3_000.0, 6_000.0)),
            float(rng.uniform(1_700.0, 3_100.0)),
            max(a_mag / 0.16, float(rng.uniform(6_000.0, 9_800.0))),
            float(rng.uniform(420.0, 820.0)),
        )
    slot = (float(idx - 24) + float(rng.uniform(0.10, 0.90))) / 12.0
    a_mag = float(rng.uniform(240.0, 460.0))
    return (
        slot,
        float(rng.uniform(0.10, 0.84)),
        a_mag,
        float(rng.uniform(480.0, 860.0)),
        float(rng.uniform(850.0, 1_550.0)),
        float(rng.uniform(1_500.0, 3_200.0)),
        float(rng.uniform(950.0, 1_750.0)),
        max(a_mag / 0.16, float(rng.uniform(3_400.0, 5_600.0))),
        float(rng.uniform(240.0, 480.0)),
    )


def _build_kinks_0814(
    recipe: ScrollRecipe, o7: CenterlineOp, rng: np.random.Generator
) -> V5KinkOp:
    """36 nested 3-scale axial-hinged radial crush & crinkle folds (zero XZ/YZ bullseyes)."""
    z_lo = recipe.active_z_lo_um + 4_500.0
    z_hi = recipe.active_z_hi_um - 4_500.0
    z_span = max(z_hi - z_lo, 20_000.0)
    n_k = 36
    centers = np.zeros((n_k, 3), dtype=np.float64)
    a_arr = np.zeros((n_k, 3), dtype=np.float64)
    e1_arr = np.zeros((n_k, 3), dtype=np.float64)
    e2_arr = np.zeros((n_k, 3), dtype=np.float64)
    amp = np.zeros(n_k, dtype=np.float64)
    wh = np.zeros(n_k, dtype=np.float64)
    ht = np.zeros(n_k, dtype=np.float64)
    hb = np.zeros(n_k, dtype=np.float64)
    lp = np.zeros(n_k, dtype=np.float64)
    ws = np.zeros(n_k, dtype=np.float64)
    wa = np.zeros(n_k, dtype=np.float64)
    salt = np.arange(401, 401 + n_k, dtype=np.int32)
    b_lo = np.zeros((n_k, 3), dtype=np.float64)
    b_hi = np.zeros((n_k, 3), dtype=np.float64)

    for i in range(n_k):
        slot, rad_frac, a_mag, wh_v, ht_v, hb_v, lp_v, ws_v, wa_v = _sample_0814_kink_tier(i, rng)
        z_c = z_lo + slot * z_span
        cx, cy = _axis_center_at_z(o7, z_c)
        phi = float(rng.uniform(0.0, _TWO_PI))
        rad_off = rad_frac * recipe.r_outer_um
        c = np.array([cx + rad_off * math.cos(phi), cy + rad_off * math.sin(phi), z_c])
        a_u, e1, e2 = _axial_hinge_frame(rng)
        sgn = float(rng.choice([-1.0, 1.0]))
        lo_box, hi_box = _box_from_frame(c, a_u, lp_v + ws_v + a_mag, e1, ht_v, e2, hb_v)
        centers[i], a_arr[i], e1_arr[i], e2_arr[i] = c, a_u, e1, e2
        amp[i], wh[i], ht[i], hb[i], lp[i], ws[i], wa[i] = (
            sgn * a_mag, wh_v, ht_v, hb_v, lp_v, ws_v, wa_v
        )
        b_lo[i], b_hi[i] = lo_box, hi_box
    return V5KinkOp(
        centers, a_arr, e1_arr, e2_arr, amp, wh, ht, hb, lp, ws, wa, salt, b_lo, b_hi
    )


def _build_kinks_0009b(
    recipe: ScrollRecipe, o7: CenterlineOp, rng: np.random.Generator
) -> V5KinkOp:
    """Six localized pancake shoulder/crown undulations shifting across Z."""
    z_lo = recipe.active_z_lo_um + 3_000.0
    z_hi = recipe.active_z_hi_um - 3_000.0
    z_span = max(z_hi - z_lo, 15_000.0)
    n_k = 6
    centers = np.zeros((n_k, 3), dtype=np.float64)
    a_arr = np.zeros((n_k, 3), dtype=np.float64)
    e1_arr = np.zeros((n_k, 3), dtype=np.float64)
    e2_arr = np.zeros((n_k, 3), dtype=np.float64)
    amp = np.zeros(n_k, dtype=np.float64)
    wh = np.zeros(n_k, dtype=np.float64)
    ht = np.zeros(n_k, dtype=np.float64)
    hb = np.zeros(n_k, dtype=np.float64)
    lp = np.zeros(n_k, dtype=np.float64)
    ws = np.zeros(n_k, dtype=np.float64)
    wa = np.zeros(n_k, dtype=np.float64)
    salt = np.arange(451, 451 + n_k, dtype=np.int32)
    b_lo = np.zeros((n_k, 3), dtype=np.float64)
    b_hi = np.zeros((n_k, 3), dtype=np.float64)

    for i in range(n_k):
        z_c = z_lo + ((float(i) + float(rng.uniform(0.15, 0.85))) / float(n_k)) * z_span
        cx, cy = _axis_center_at_z(o7, z_c)
        # Asymmetric upper-cap folds leaving lower bed denser & compact (real 0009B morphology)
        y_off = float(rng.uniform(2_200.0, 4_600.0))
        c = np.array([cx + float(rng.uniform(-15_000.0, 15_000.0)), cy + y_off, z_c])
        a_u, e1, e2 = _orthonormal_frame(
            np.array([float(rng.uniform(-0.35, 0.35)), 0.92, float(rng.uniform(-0.22, 0.22))]),
            float(rng.uniform(0.0, _TWO_PI)),
        )
        a_mag = float(rng.uniform(550.0, 1_150.0))
        wh_v = float(rng.uniform(1_150.0, 1_950.0))
        ht_v = float(rng.uniform(2_600.0, 4_800.0))
        hb_v = float(rng.uniform(3_600.0, 6_800.0))
        lp_v = float(rng.uniform(1_400.0, 2_600.0))
        ws_v = max(a_mag / 0.18, 4_800.0)
        wa_v = float(rng.uniform(260.0, 680.0))
        sgn = float(rng.choice([-1.0, 1.0]))
        lo_box, hi_box = _box_from_frame(c, a_u, lp_v + ws_v + a_mag, e1, ht_v, e2, hb_v)
        centers[i], a_arr[i], e1_arr[i], e2_arr[i] = c, a_u, e1, e2
        amp[i], wh[i], ht[i], hb[i], lp[i], ws[i], wa[i] = (
            sgn * a_mag, wh_v, ht_v, hb_v, lp_v, ws_v, wa_v
        )
        b_lo[i], b_hi[i] = lo_box, hi_box
    return V5KinkOp(
        centers, a_arr, e1_arr, e2_arr, amp, wh, ht, hb, lp, ws, wa, salt, b_lo, b_hi
    )


def _build_cutters(
    recipe: ScrollRecipe, o7: CenterlineOp, rng: np.random.Generator
) -> V5CutterOp:
    """Irregular top-left break on 0009B; 0814 silhouette comes purely from folded lobes."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    z_lo = recipe.active_z_lo_um + 4_500.0
    z_hi = recipe.active_z_hi_um - 4_500.0
    z_span = max(z_hi - z_lo, 15_000.0)
    n_c = 2 if is_pan else 0
    orig = np.zeros((n_c, 3), dtype=np.float64)
    d_in = np.zeros((n_c, 3), dtype=np.float64)
    lat = np.zeros((n_c, 3), dtype=np.float64)
    thk = np.zeros((n_c, 3), dtype=np.float64)
    depth = np.zeros(n_c, dtype=np.float64)
    hw_l = np.zeros(n_c, dtype=np.float64)
    hw_t = np.zeros(n_c, dtype=np.float64)
    hw_b = np.zeros(n_c, dtype=np.float64)
    rough = np.zeros(n_c, dtype=np.float64)
    salt = np.arange(501, 501 + n_c, dtype=np.int32)
    b_lo = np.zeros((n_c, 3), dtype=np.float64)
    b_hi = np.zeros((n_c, 3), dtype=np.float64)

    for i in range(n_c):
        if is_pan:
            # Irregular outer left-margin spall notch staying strictly on exterior skin
            z_c = z_lo + (0.42 if i == 0 else 0.72) * z_span
            cx, cy = _axis_center_at_z(o7, z_c)
            o_pt = np.array([cx - float(rng.uniform(22_000.0, 25_500.0)), cy, z_c])
            di_u = _unit_vec(np.array([0.88, float(rng.uniform(-0.15, 0.15)), -0.46]))
            th_raw = np.array([0.46, 0.0, 0.88])
            tk_u = _unit_vec(th_raw - float(np.dot(th_raw, di_u)) * di_u)
            lt_u = _unit_vec(np.cross(di_u, tk_u))
            dep_v = float(rng.uniform(2_200.0, 3_800.0))
            hl_v = float(rng.uniform(4_500.0, 8_000.0))
            ht_v = float(rng.uniform(900.0, 1_800.0))
            hb_v = float(rng.uniform(1_200.0, 2_400.0))
            r_v = float(rng.uniform(220.0, 420.0))
        else:
            # Five organic exterior fold-pinch bays across 0814 XZ & YZ flanks
            z_c = z_lo + ((float(i) + float(rng.uniform(0.14, 0.86))) / float(n_c)) * z_span
            cx, cy = _axis_center_at_z(o7, z_c)
            phi = (float(i) * (math.pi * 0.52) + float(rng.uniform(-0.48, 0.48))) % _TWO_PI
            r_m = recipe.r_outer_um * float(rng.uniform(0.86, 1.00))
            o_pt = np.array([cx + r_m * math.cos(phi), cy + r_m * math.sin(phi), z_c])
            z_tilt = float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.15, 0.55))
            di_u = _unit_vec(np.array([-math.cos(phi), -math.sin(phi), z_tilt]))
            lt_raw = np.array([-math.sin(phi), math.cos(phi), float(rng.uniform(-0.22, 0.22))])
            lt_u = _unit_vec(lt_raw - float(np.dot(lt_raw, di_u)) * di_u)
            tk_u = _unit_vec(np.cross(di_u, lt_u))
            dep_v = float(rng.uniform(2_800.0, 5_200.0))
            hl_v = float(rng.uniform(7_500.0, 15_000.0))
            ht_v = float(rng.uniform(750.0, 1_500.0))
            hb_v = float(rng.uniform(max(ht_v * 1.15, 1_050.0), 2_100.0))
            r_v = float(rng.uniform(280.0, 580.0))
        # AABB spans mouth (-5500 um) to tip (dep_v + r_v) along di_u
        mid_pt = o_pt + 0.5 * (dep_v - 5_500.0) * di_u
        half_in = 0.5 * (dep_v + 5_500.0) + r_v + 400.0
        half_tk = max(ht_v, hb_v) * 1.35 + r_v + 400.0
        lo_box, hi_box = _box_from_frame(mid_pt, di_u, half_in, lt_u, hl_v + 400.0, tk_u, half_tk)
        orig[i], d_in[i], lat[i], thk[i] = o_pt, di_u, lt_u, tk_u
        depth[i], hw_l[i], hw_t[i], hw_b[i], rough[i] = dep_v, hl_v, ht_v, hb_v, r_v
        b_lo[i], b_hi[i] = lo_box, hi_box
    return V5CutterOp(orig, d_in, lat, thk, depth, hw_l, hw_t, hw_b, rough, salt, b_lo, b_hi)


def _build_tears(
    recipe: ScrollRecipe, o7: CenterlineOp, rng: np.random.Generator
) -> V5TearOp:
    """Disabled planar slit tears on V5 (inter-lobe voids come organically from 3D folding)."""
    del recipe, o7, rng
    z0 = np.zeros(0, dtype=np.float64)
    z03 = np.zeros((0, 3), dtype=np.float64)
    z0i = np.zeros(0, dtype=np.int32)
    return V5TearOp(z03, z03, z03, z03, z0, z0, z0, z0, z0, z0, z0, z0i, z03, z03)


# === Public factory ===


def build_v5_stack_op(
    recipe: ScrollRecipe,
    o7: CenterlineOp,
    rng: np.random.Generator,
) -> V5StackOp:
    """Build a complete certified ``V5StackOp`` for ``recipe``."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    bends = _build_bends_0009b(recipe, o7, rng) if is_pan else _build_bends_0814(recipe, o7, rng)
    ghss = _build_ghss_0009b(recipe, o7, rng) if is_pan else _build_ghss_0814(recipe, o7, rng)
    kinks = _build_kinks_0009b(recipe, o7, rng) if is_pan else _build_kinks_0814(recipe, o7, rng)
    cutters = _build_cutters(recipe, o7, rng)
    tears = _build_tears(recipe, o7, rng)
    if is_pan:
        pw = V5PacketWarpOp(
            enabled=True,
            delta0=2.8, amp0=0.16, cell_xy0=1_800.0, cell_z0=1_250.0,
            delta1=6.0, amp1=0.42, cell_xy1=3_800.0, cell_z1=2_400.0,
            calm_cell_xy=4_400.0, calm_cell_z=3_000.0,
            r_inner_um=recipe.r_inner_um, r_outer_um=recipe.r_outer_um, n_turns=recipe.n_turns,
        )
    else:
        # Short-Z differential packet buckling & splay pockets (evolves dynamically across L2 Z)
        pw = V5PacketWarpOp(
            enabled=True,
            delta0=2.2, amp0=0.52, cell_xy0=680.0, cell_z0=620.0,
            delta1=5.8, amp1=1.05, cell_xy1=1_850.0, cell_z1=1_350.0,
            calm_cell_xy=2_400.0, calm_cell_z=1_800.0,
            r_inner_um=recipe.r_inner_um, r_outer_um=recipe.r_outer_um, n_turns=recipe.n_turns,
        )
    return V5StackOp(
        enabled=True,
        bends=bends,
        ghss=ghss,
        tears=tears,
        packet_warp=pw,
        kinks=kinks,
        cutters=cutters,
    )


V5ArrType = (
    NDArray[np.float64]
    | NDArray[np.int32]
    | NDArray[np.int16]
    | NDArray[np.int8]
    | NDArray[np.float32]
)
_V5Arr = V5ArrType


def v5_stack_to_meta_and_arrays(
    stack: V5StackOp,
) -> tuple[dict[str, object], dict[str, _V5Arr]]:
    """Serialize ``V5StackOp`` into deterministic JSON metadata and flat arrays."""
    pw = stack.packet_warp
    b = stack.bends
    g = stack.ghss
    t = stack.tears
    k = stack.kinks
    c = stack.cutters
    meta: dict[str, object] = {
        "enabled": stack.enabled,
        "pw_enabled": pw.enabled,
        "pw_delta0": pw.delta0,
        "pw_amp0": pw.amp0,
        "pw_cxy0": pw.cell_xy0,
        "pw_cz0": pw.cell_z0,
        "pw_delta1": pw.delta1,
        "pw_amp1": pw.amp1,
        "pw_cxy1": pw.cell_xy1,
        "pw_cz1": pw.cell_z1,
        "pw_calm_xy": pw.calm_cell_xy,
        "pw_calm_z": pw.calm_cell_z,
        "pw_r_in": pw.r_inner_um,
        "pw_r_out": pw.r_outer_um,
        "pw_n_turns": pw.n_turns,
        "has_kinks": True,
    }
    arrs: dict[str, _V5Arr] = {
        "v5_b_ctr": b.center_xyz,
        "v5_b_ax": b.axis_xyz,
        "v5_b_ang": b.angle_rad,
        "v5_b_ri": b.r_in_um,
        "v5_b_ro": b.r_out_um,
        "v5_b_li": b.l_in_um,
        "v5_b_lo": b.l_out_um,
        "v5_b_blo": b.aabb_lo,
        "v5_b_bhi": b.aabb_hi,
        "v5_g_knd": g.kind,
        "v5_g_slt": g.salt_id,
        "v5_g_ctr": g.center_xyz,
        "v5_g_a": g.a_xyz,
        "v5_g_e1": g.e1_xyz,
        "v5_g_e2": g.e2_xyz,
        "v5_g_amp": g.amp_um,
        "v5_g_wl": g.wl_um,
        "v5_g_w2": g.w2_um,
        "v5_g_ls": g.ls_um,
        "v5_g_br": g.b_ref,
        "v5_g_blo": g.aabb_lo,
        "v5_g_bhi": g.aabb_hi,
        "v5_t_ctr": t.center_xyz,
        "v5_t_a": t.a_xyz,
        "v5_t_b": t.b_xyz,
        "v5_t_n": t.n_xyz,
        "v5_t_ha": t.half_len_a,
        "v5_t_hb": t.half_len_b,
        "v5_t_dw": t.drag_w,
        "v5_t_s0": t.slip_s0,
        "v5_t_op": t.open_peak,
        "v5_t_oa": t.open_asym,
        "v5_t_ra": t.rough_amp,
        "v5_t_slt": t.salt_id,
        "v5_t_blo": t.aabb_lo,
        "v5_t_bhi": t.aabb_hi,
        "v5_k_ctr": k.center_xyz,
        "v5_k_a": k.a_xyz,
        "v5_k_e1": k.e1_xyz,
        "v5_k_e2": k.e2_xyz,
        "v5_k_amp": k.amp_um,
        "v5_k_wh": k.w_hinge_um,
        "v5_k_ht": k.half_t_um,
        "v5_k_hb": k.half_b_um,
        "v5_k_lp": k.l_plat_um,
        "v5_k_ws": k.w_sh_um,
        "v5_k_wa": k.wander_amp_um,
        "v5_k_slt": k.salt_id,
        "v5_k_blo": k.aabb_lo,
        "v5_k_bhi": k.aabb_hi,
        "v5_c_ori": c.origin_xyz,
        "v5_c_din": c.dir_in_xyz,
        "v5_c_lat": c.lat_xyz,
        "v5_c_thk": c.thk_xyz,
        "v5_c_dep": c.depth_um,
        "v5_c_hwl": c.hw_lat_um,
        "v5_c_hwt": c.hw_throat_um,
        "v5_c_hwb": c.hw_belly_um,
        "v5_c_rgh": c.rough_um,
        "v5_c_slt": c.salt_id,
        "v5_c_blo": c.aabb_lo,
        "v5_c_bhi": c.aabb_hi,
    }
    if stack.ribbons.n_strips > 0:
        arrs.update(v5_ribbons_to_arrays(stack.ribbons))
    return meta, arrs


def _v5_f(meta: dict[str, object], key: str) -> float:
    val = meta[key]
    assert isinstance(val, (int, float)), f"Expected numeric {key}"
    return float(val)


def _v5_b(meta: dict[str, object], key: str) -> bool:
    val = meta[key]
    assert isinstance(val, bool), f"Expected bool {key}"
    return val


def _v5_i(meta: dict[str, object], key: str) -> int:
    val = meta[key]
    assert isinstance(val, int) and not isinstance(val, bool), f"Expected int {key}"
    return val


def v5_stack_from_meta_and_npz(
    meta: dict[str, object],
    zf: np.lib.npyio.NpzFile,
) -> V5StackOp:
    """Reconstruct ``V5StackOp`` losslessly from ``KOBSCROLL04`` metadata and npz."""
    f64, i32 = np.float64, np.int32
    bends = V5BendOp(
        center_xyz=np.asarray(zf["v5_b_ctr"], dtype=f64),
        axis_xyz=np.asarray(zf["v5_b_ax"], dtype=f64),
        angle_rad=np.asarray(zf["v5_b_ang"], dtype=f64),
        r_in_um=np.asarray(zf["v5_b_ri"], dtype=f64),
        r_out_um=np.asarray(zf["v5_b_ro"], dtype=f64),
        l_in_um=np.asarray(zf["v5_b_li"], dtype=f64),
        l_out_um=np.asarray(zf["v5_b_lo"], dtype=f64),
        aabb_lo=np.asarray(zf["v5_b_blo"], dtype=f64),
        aabb_hi=np.asarray(zf["v5_b_bhi"], dtype=f64),
    )
    ghss = V5GhssOp(
        kind=np.asarray(zf["v5_g_knd"], dtype=i32),
        salt_id=np.asarray(zf["v5_g_slt"], dtype=i32),
        center_xyz=np.asarray(zf["v5_g_ctr"], dtype=f64),
        a_xyz=np.asarray(zf["v5_g_a"], dtype=f64),
        e1_xyz=np.asarray(zf["v5_g_e1"], dtype=f64),
        e2_xyz=np.asarray(zf["v5_g_e2"], dtype=f64),
        amp_um=np.asarray(zf["v5_g_amp"], dtype=f64),
        wl_um=np.asarray(zf["v5_g_wl"], dtype=f64),
        w2_um=np.asarray(zf["v5_g_w2"], dtype=f64),
        ls_um=np.asarray(zf["v5_g_ls"], dtype=f64),
        b_ref=np.asarray(zf["v5_g_br"], dtype=f64),
        aabb_lo=np.asarray(zf["v5_g_blo"], dtype=f64),
        aabb_hi=np.asarray(zf["v5_g_bhi"], dtype=f64),
    )
    tears = V5TearOp(
        center_xyz=np.asarray(zf["v5_t_ctr"], dtype=f64),
        a_xyz=np.asarray(zf["v5_t_a"], dtype=f64),
        b_xyz=np.asarray(zf["v5_t_b"], dtype=f64),
        n_xyz=np.asarray(zf["v5_t_n"], dtype=f64),
        half_len_a=np.asarray(zf["v5_t_ha"], dtype=f64),
        half_len_b=np.asarray(zf["v5_t_hb"], dtype=f64),
        drag_w=np.asarray(zf["v5_t_dw"], dtype=f64),
        slip_s0=np.asarray(zf["v5_t_s0"], dtype=f64),
        open_peak=np.asarray(zf["v5_t_op"], dtype=f64),
        open_asym=np.asarray(zf["v5_t_oa"], dtype=f64),
        rough_amp=np.asarray(zf["v5_t_ra"], dtype=f64),
        salt_id=np.asarray(zf["v5_t_slt"], dtype=i32),
        aabb_lo=np.asarray(zf["v5_t_blo"], dtype=f64),
        aabb_hi=np.asarray(zf["v5_t_bhi"], dtype=f64),
    )
    pw = V5PacketWarpOp(
        enabled=_v5_b(meta, "pw_enabled"),
        delta0=_v5_f(meta, "pw_delta0"),
        amp0=_v5_f(meta, "pw_amp0"),
        cell_xy0=_v5_f(meta, "pw_cxy0"),
        cell_z0=_v5_f(meta, "pw_cz0"),
        delta1=_v5_f(meta, "pw_delta1"),
        amp1=_v5_f(meta, "pw_amp1"),
        cell_xy1=_v5_f(meta, "pw_cxy1"),
        cell_z1=_v5_f(meta, "pw_cz1"),
        calm_cell_xy=_v5_f(meta, "pw_calm_xy"),
        calm_cell_z=_v5_f(meta, "pw_calm_z"),
        r_inner_um=_v5_f(meta, "pw_r_in"),
        r_outer_um=_v5_f(meta, "pw_r_out"),
        n_turns=_v5_i(meta, "pw_n_turns"),
    )
    kinks = (
        V5KinkOp(
            center_xyz=np.asarray(zf["v5_k_ctr"], dtype=f64),
            a_xyz=np.asarray(zf["v5_k_a"], dtype=f64),
            e1_xyz=np.asarray(zf["v5_k_e1"], dtype=f64),
            e2_xyz=np.asarray(zf["v5_k_e2"], dtype=f64),
            amp_um=np.asarray(zf["v5_k_amp"], dtype=f64),
            w_hinge_um=np.asarray(zf["v5_k_wh"], dtype=f64),
            half_t_um=np.asarray(zf["v5_k_ht"], dtype=f64),
            half_b_um=np.asarray(zf["v5_k_hb"], dtype=f64),
            l_plat_um=np.asarray(zf["v5_k_lp"], dtype=f64),
            w_sh_um=np.asarray(zf["v5_k_ws"], dtype=f64),
            wander_amp_um=np.asarray(zf["v5_k_wa"], dtype=f64),
            salt_id=np.asarray(zf["v5_k_slt"], dtype=i32),
            aabb_lo=np.asarray(zf["v5_k_blo"], dtype=f64),
            aabb_hi=np.asarray(zf["v5_k_bhi"], dtype=f64),
        )
        if "v5_k_ctr" in zf.files
        else empty_v5_kinks()
    )
    cutters = (
        V5CutterOp(
            origin_xyz=np.asarray(zf["v5_c_ori"], dtype=f64),
            dir_in_xyz=np.asarray(zf["v5_c_din"], dtype=f64),
            lat_xyz=np.asarray(zf["v5_c_lat"], dtype=f64),
            thk_xyz=np.asarray(zf["v5_c_thk"], dtype=f64),
            depth_um=np.asarray(zf["v5_c_dep"], dtype=f64),
            hw_lat_um=np.asarray(zf["v5_c_hwl"], dtype=f64),
            hw_throat_um=np.asarray(zf["v5_c_hwt"], dtype=f64),
            hw_belly_um=np.asarray(zf["v5_c_hwb"], dtype=f64),
            rough_um=np.asarray(zf["v5_c_rgh"], dtype=f64),
            salt_id=np.asarray(zf["v5_c_slt"], dtype=i32),
            aabb_lo=np.asarray(zf["v5_c_blo"], dtype=f64),
            aabb_hi=np.asarray(zf["v5_c_bhi"], dtype=f64),
        )
        if "v5_c_ori" in zf.files
        else empty_v5_cutters()
    )
    return V5StackOp(
        enabled=_v5_b(meta, "enabled"),
        bends=bends,
        ghss=ghss,
        tears=tears,
        packet_warp=pw,
        kinks=kinks,
        cutters=cutters,
        ribbons=v5_ribbons_from_npz(zf),
    )
