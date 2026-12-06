"""Build-time perimeter conservation solver, crowding damper, and operator-stack factory.

Constructs ``ScrollKinematics`` from a ``ScrollRecipe``:
- Solves the 16-knot monotone polar radial crush under the +/-2% perimeter conservation law
  using exact FFT cubic B-spline interpolation in ``chi`` and post-O5 per-knot refinement.
- Enforces the strict crowding floor ``W_k >= 2 t_min + g_min`` by damping crowded inner
  non-DC modes and banking excess length into the O5 affine-spline fold budget.
- Generates matching O1..O10 operators for both ``PHerc0814``-class cylinders and
  ``PHerc0009B``-class flattened pancakes from one unified parametric prior.

File map:
- Spiral & smooth field helpers: reference arc-length table and low-frequency axial profiles.
- Radial crush & perimeter solver: ellipse base, crowding damper, FFT B-spline fit, post-O5 tune.
- Macro operators & factory: O1, O2, O5, O6, O7, O8-O9, O10 builders and build_scroll_kinematics.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.certify import certify_and_damp_v2_stack
from vesuvius_ct_synth.scroll.destruction import empty_flaps, empty_v2_stack
from vesuvius_ct_synth.scroll.kinematics import (
    ArcLengthOp,
    CavityInclusionsOp,
    CenterlineOp,
    HullRemovalOp,
    RadialCrushOp,
    ScrollKinematics,
    ShearBandsOp,
    SpiralRefLaw,
    TransverseBreaksOp,
    TwistOp,
    eval_bspline_1d,
    eval_crush_u_grid,
    forward_map_xyz,
    inverse_decode_xyz,
    o5_forward_val,
)
from vesuvius_ct_synth.scroll.spec import (
    ANGULAR_GRID_COUNT,
    AXIAL_KNOT_COUNT,
    MAX_SHEAR_BANDS,
    PERIMETER_REL_TOL,
    RADIAL_KNOT_COUNT,
    GeometryVersion,
    MorphologyFamily,
    PlyKind,
    ScrollRecipe,
)
from vesuvius_ct_synth.scroll.stratigraphy import evaluate_stratigraphy
from vesuvius_ct_synth.scroll.v2_builders import (
    build_a_block,
    build_b_block,
    build_crumple_op,
    build_eccentric_nested_ellipses,
    build_h_block,
    build_o1_prime,
    build_r_block,
    build_s_block,
    build_stripping_op,
)
from vesuvius_ct_synth.scroll.v2_overlay_builders import (
    build_certified_overlays_and_tears,
    build_certified_pockets,
    build_exterior_flaps,
    build_source_edges,
)
from vesuvius_ct_synth.scroll.v2_world_builders import (
    build_crack_zones_causal,
    build_f_block_causal,
    build_k_block,
    build_t_stage,
)
from vesuvius_ct_synth.scroll.v5_builders import build_v5_stack_op
from vesuvius_ct_synth.scroll.v5_ribbon_builders import build_v5_ribbons_causal

# === Spiral & smooth field helpers ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12
_ARC_TABLE_SIZE: Final[int] = 4096
_SHEAR_DIRS: Final[tuple[tuple[float, float], ...]] = (
    (1.0, 0.0),
    (0.0, 1.0),
    (math.sqrt(0.5), math.sqrt(0.5)),
    (math.sqrt(0.5), -math.sqrt(0.5)),
)


def _build_spiral_ref_law(recipe: ScrollRecipe, rng: np.random.Generator) -> SpiralRefLaw:
    pitch_grad = float(rng.uniform(-0.10, 0.12))
    theta_max = _TWO_PI * float(recipe.n_turns)
    law_stub = SpiralRefLaw(
        n_turns=recipe.n_turns,
        r_inner_um=recipe.r_inner_um,
        r_outer_um=recipe.r_outer_um,
        pitch_grad=pitch_grad,
        arc_theta_max=theta_max,
        arc_u_table=np.zeros(_ARC_TABLE_SIZE, dtype=np.float64),
    )
    thetas = np.linspace(0.0, theta_max, _ARC_TABLE_SIZE, dtype=np.float64)
    r_vals, dr_dq = law_stub.r_of_q(thetas / _TWO_PI)
    ds_dtheta = np.hypot(r_vals, dr_dq / _TWO_PI)
    dth = theta_max / float(_ARC_TABLE_SIZE - 1)
    u_tab = np.zeros(_ARC_TABLE_SIZE, dtype=np.float64)
    u_tab[1:] = np.cumsum(0.5 * (ds_dtheta[:-1] + ds_dtheta[1:]) * dth)
    return SpiralRefLaw(
        n_turns=recipe.n_turns,
        r_inner_um=recipe.r_inner_um,
        r_outer_um=recipe.r_outer_um,
        pitch_grad=pitch_grad,
        arc_theta_max=theta_max,
        arc_u_table=u_tab,
    )


def _closed_perimeter_xy(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    dx = np.roll(x, -1) - x
    dy = np.roll(y, -1) - y
    return float(np.sum(np.hypot(dx, dy)))


def _smooth_z_profile(
    n_z: int,
    rng: np.random.Generator,
    n_modes: int = 5,
    power: float = 1.35,
) -> NDArray[np.float64]:
    t = np.linspace(0.0, 1.0, n_z, dtype=np.float64)
    out = np.zeros(n_z, dtype=np.float64)
    for m in range(1, n_modes + 1):
        ph = float(rng.uniform(0.0, _TWO_PI))
        amp = float(rng.normal(0.0, 1.0 / math.pow(float(m), power)))
        out += amp * np.sin(math.pi * float(m) * t + ph)
    sd = float(np.sqrt(np.mean((out - float(np.mean(out))) ** 2)))
    return out / max(sd, _EPS)


def _pad_z_bspline_ctrl(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.concatenate([values[:1], values, values[-1:]], axis=0)


def _deconvolve_periodic_bspline_chi(u_grid: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact FFT deconvolution so periodic cubic B-spline interpolates ``u_grid`` along axis 1."""
    n_c = u_grid.shape[1]
    freqs = np.fft.rfftfreq(n_c, d=1.0) * _TWO_PI
    # Uniform cubic B-spline kernel [1/6, 4/6, 1/6] has exact symbol (2 + cos(w)) / 3 >= 1/3
    eig = (2.0 + np.cos(freqs)) / 3.0
    spec = np.fft.rfft(u_grid, axis=1)
    return np.fft.irfft(spec / eig[None, :, None], n=n_c, axis=1)


# === Radial crush & perimeter solver ===


def _solve_1d_perimeter_shift(
    g_prev: NDArray[np.float64],
    base_inc: NDArray[np.float64],
    d_mod: NDArray[np.float64],
    chi: NDArray[np.float64],
    target_p: float,
) -> float:
    cos_c = np.cos(chi)
    sin_c = np.sin(chi)
    lo, hi = -1.25, 1.25
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        g_cur = g_prev + base_inc * np.exp(d_mod + mid)
        p_cur = _closed_perimeter_xy(g_cur * cos_c, g_cur * sin_c)
        if p_cur < target_p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _solve_knot_slice_perimeter(
    r_knots: NDArray[np.float64],
    aspect_z: float,
    psi_z: float,
    delta_raw: NDArray[np.float64],
    *,
    turns_per_interval: float,
    w_floor_um: float,
    enable_perimeter: bool,
    ecc_offset_frac: float = 0.0,
    ecc_angle_rad: float = 0.0,
    is_pancake: bool = False,
    super_exp_pancake: float = 5.0,
) -> tuple[NDArray[np.float64], int, float, float, float]:
    chi = np.linspace(0.0, _TWO_PI, ANGULAR_GRID_COUNT, endpoint=False, dtype=np.float64)
    k_r = r_knots.size
    hr = np.empty(k_r, dtype=np.float64)
    hr[0] = r_knots[0]
    hr[1:] = np.diff(r_knots)
    e_knots, hull_dx, hull_dy = build_eccentric_nested_ellipses(
        r_knots,
        aspect_z,
        psi_z,
        turns_per_interval=turns_per_interval,
        w_floor_um=w_floor_um,
        ecc_offset_frac=ecc_offset_frac,
        ecc_angle_rad=ecc_angle_rad,
        is_pancake=is_pancake,
        super_exp_pancake=super_exp_pancake,
    )

    u_out = np.zeros((k_r, ANGULAR_GRID_COUNT), dtype=np.float64)
    g_prev = np.zeros(ANGULAR_GRID_COUNT, dtype=np.float64)
    damped_count = 0
    banked_um = 0.0

    for j in range(k_r):
        base_inc = e_knots[0] if j == 0 else np.maximum(e_knots[j] - e_knots[j - 1], 10.0)
        d_mod: NDArray[np.float64] = np.asarray(delta_raw[j], dtype=np.float64).copy()
        target_p = _TWO_PI * float(r_knots[j])
        min_inc_req = (w_floor_um * turns_per_interval) if j > 0 else 50.0

        for _ in range(10):
            c_shift = 0.0
            if enable_perimeter:
                c_shift = _solve_1d_perimeter_shift(g_prev, base_inc, d_mod, chi, target_p)
            inc = base_inc * np.exp(d_mod + c_shift)
            if float(np.min(inc)) >= min_inc_req or j == 0:
                u_out[j] = np.log(inc / hr[j])
                g_prev = g_prev + inc
                break
            damped_count += 1
            mod_sd = float(np.sqrt(np.mean((d_mod - float(np.mean(d_mod))) ** 2)))
            banked_um += 0.25 * mod_sd * target_p * 0.15
            d_mod *= 0.68
        else:
            inc = np.maximum(base_inc * np.exp(d_mod), min_inc_req)
            u_out[j] = np.log(inc / hr[j])
            g_prev = g_prev + inc
    return u_out, damped_count, banked_um, hull_dx, hull_dy


def _add_v5_collapse_valleys(
    out: NDArray[np.float64],
    chi: NDArray[np.float64],
    r_frac: NDArray[np.float64],
    rng: np.random.Generator,
) -> None:
    """Inject 5-6 deep multi-lobed star collapse valleys reaching near the core (smooth in Z)."""
    n_valleys = int(rng.integers(5, 7))
    phi0 = float(rng.uniform(0.0, _TWO_PI))
    r_val = 0.22 + 0.78 * (r_frac**0.55)
    for i in range(n_valleys):
        step = _TWO_PI / float(n_valleys)
        chi_v0 = phi0 + float(i) * step + float(rng.uniform(-0.26, 0.26))
        w_chi = float(rng.uniform(0.14, 0.22))
        depth = float(rng.uniform(0.62, 0.88))
        z_env = 1.0 + 0.28 * _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=5, power=1.35)
        z_drift = float(rng.uniform(-0.42, 0.42)) * _smooth_z_profile(
            AXIAL_KNOT_COUNT, rng, n_modes=4, power=1.35
        )
        chi_z = chi_v0 + z_drift[:, None]
        ang_d = np.sin(0.5 * (chi[None, :] - chi_z)) / w_chi
        c_env = np.exp(-0.5 * ang_d * ang_d)
        out += (-depth) * (z_env[:, None] * c_env)[:, None, :] * r_val[None, :, None]


def _add_radial_fold_packets(
    out: NDArray[np.float64],
    chi: NDArray[np.float64],
    r_frac: NDArray[np.float64],
    recipe: ScrollRecipe,
    rng: np.random.Generator,
) -> None:
    """Inject sharp angular V-fold creases & colliding differential-shrinkage packet domains."""
    amp0 = recipe.lobe_amplitude
    is_v5 = recipe.geometry_version is GeometryVersion.V5
    is_v4 = recipe.geometry_version is GeometryVersion.V4
    if recipe.family is MorphologyFamily.CYLINDER:
        if is_v5:
            _add_v5_collapse_valleys(out, chi, r_frac, rng)
            return
        n_pkts = 28 if is_v4 else 18
        for _ in range(n_pkts):
            chi_t = float(rng.uniform(0.0, _TWO_PI))
            w_chi = float(rng.uniform(0.07, 0.21) if is_v4 else rng.uniform(0.11, 0.28))
            r_c = float(rng.uniform(0.10, 0.94) if is_v4 else rng.uniform(0.16, 0.94))
            w_r = float(rng.uniform(0.09, 0.24) if is_v4 else rng.uniform(0.12, 0.28))
            sign = float(rng.choice([-1.0, 1.0]))
            z_env = _smooth_z_profile(
                AXIAL_KNOT_COUNT,
                rng,
                n_modes=12 if is_v4 else 10,
                power=1.05 if is_v4 else 1.12,
            )
            r_env = np.exp(-0.5 * ((r_frac - r_c) / w_r) ** 2) * (
                (0.42 + 0.58 * r_frac) if is_v4 else (0.28 + 0.72 * r_frac)
            )
            # Crisp V-ridge angular envelope (smooth C-inf at tip, angular buckled fold flanks)
            c_env = np.exp(-np.sqrt(np.sin(0.5 * (chi - chi_t)) ** 2 + 0.004) / w_chi)
            out += (
                (sign * (0.64 if is_v4 else 0.56) * amp0)
                * z_env[:, None, None]
                * r_env[None, :, None]
                * c_env[None, None, :]
            )
        return

    # PHerc0009B: sharp pointed intact left beak + thicker wavy flared right wedge along Z
    z_beak = _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=5)
    c_left_tip = np.exp(-(1.0 - np.cos(chi - math.pi)) / (0.20 * 0.20))
    c_left_pinch = np.exp(-(1.0 - np.cos(chi - (math.pi - 0.44))) / (0.28 * 0.28)) + np.exp(
        -(1.0 - np.cos(chi - (math.pi + 0.44))) / (0.28 * 0.28)
    )
    c_right_flare = np.exp(-(1.0 - np.cos(chi - 0.42)) / (0.36 * 0.36)) + np.exp(
        -(1.0 - np.cos(chi + 0.42)) / (0.36 * 0.36)
    )
    out += (
        (0.70 * amp0)
        * (1.0 + 0.22 * z_beak)[:, None, None]
        * (r_frac**1.05)[None, :, None]
        * c_left_tip[None, None, :]
    )
    out += (
        (-0.42 * amp0)
        * (1.0 + 0.20 * z_beak)[:, None, None]
        * (r_frac**1.0)[None, :, None]
        * c_left_pinch[None, None, :]
    )
    out += (
        (0.46 * amp0)
        * (1.0 + 0.30 * _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=6))[:, None, None]
        * (r_frac**1.1)[None, :, None]
        * c_right_flare[None, None, :]
    )


def _sample_lobe_field(
    recipe: ScrollRecipe,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    chi = np.linspace(0.0, _TWO_PI, ANGULAR_GRID_COUNT, endpoint=False, dtype=np.float64)
    out = np.zeros((AXIAL_KNOT_COUNT, RADIAL_KNOT_COUNT, ANGULAR_GRID_COUNT), dtype=np.float64)
    r_frac = np.linspace(0.0, 1.0, RADIAL_KNOT_COUNT, dtype=np.float64)
    is_v4 = recipe.geometry_version is GeometryVersion.V4
    is_v5 = recipe.geometry_version is GeometryVersion.V5
    is_cyl = recipe.family is MorphologyFamily.CYLINDER
    if is_v5 and is_cyl:
        r_global = 0.08 + 0.92 * (r_frac**1.35)
    elif is_v4:
        r_global = 0.36 + 0.64 * (r_frac**0.95)
    else:
        r_global = 0.22 + 0.78 * (r_frac**1.1)
    amp0 = recipe.lobe_amplitude
    n_z_modes = (7 if is_v5 else (20 if is_v4 else 18)) if is_cyl else 7
    z_pow = (1.30 if is_v5 else (0.76 if is_v4 else 0.80)) if is_cyl else 1.45
    m_hi = (8 if is_v5 else (16 if is_v4 else 10)) if is_cyl else 8
    m_shell_hi = (6 if is_v5 else (10 if is_v4 else 6)) if is_cyl else 5

    m_exp = 1.05 if (is_v5 and is_cyl) else (0.95 if (is_v4 and is_cyl) else 0.90)
    r_sh_w = (
        (0.18 + 0.82 * (r_frac**1.05))
        if is_v5
        else ((0.45 + 0.55 * r_frac) if is_v4 else (0.25 + 0.75 * r_frac))
    )
    for m in range(2, m_hi):
        scale_m = amp0 / (float(m - 1) ** m_exp)
        zc = _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=n_z_modes, power=z_pow) * scale_m
        zs = _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=n_z_modes, power=z_pow) * scale_m
        basis = zc[:, None, None] * np.cos(float(m) * chi)[None, None, :] + zs[
            :, None, None
        ] * np.sin(float(m) * chi)[None, None, :]
        out += basis * r_global[None, :, None]

        # Independent radial-shell modes so neighboring wrap packets shift phase & splay apart
        if m <= m_shell_hi:
            r_ph = float(rng.uniform(0.0, _TWO_PI))
            kr = 1.0 if m % 2 == 0 else (3.0 if (is_v4 and m >= 7) else 2.0)
            r_shell = np.sin(math.pi * kr * r_frac + r_ph) * r_sh_w
            sh_modes = (7 if is_v5 else 15) if is_cyl else 8
            sh_pow = (1.28 if is_v5 else 0.68) if is_cyl else 1.45
            sh_gain = (0.60 if is_v5 else 0.72) if is_cyl else 0.42
            zc2 = _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=sh_modes, power=sh_pow) * (
                sh_gain * scale_m
            )
            zs2 = _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=sh_modes, power=sh_pow) * (
                sh_gain * scale_m
            )
            basis2 = zc2[:, None, None] * np.cos(float(m) * chi)[None, None, :] + zs2[
                :, None, None
            ] * np.sin(float(m) * chi)[None, None, :]
            out += basis2 * r_shell[None, :, None]

    _add_radial_fold_packets(out, chi, r_frac, recipe, rng)
    clip_lim = 0.78 if (is_v5 and is_cyl) else (0.62 if (is_v4 and is_cyl) else 0.86)
    return np.clip(out, -clip_lim, clip_lim)


def _measure_post_o5_bounds(
    crush: RadialCrushOp,
    o5: ShearBandsOp,
    turns_per_interval: float,
) -> tuple[float, float]:
    chi = np.linspace(0.0, _TWO_PI, ANGULAR_GRID_COUNT, endpoint=False, dtype=np.float64)
    rk = crush.r_knots_um
    hr = np.empty_like(rk)
    hr[0] = rk[0]
    hr[1:] = np.diff(rk)
    cos_c, sin_c = np.cos(chi), np.sin(chi)
    k_r = rk.size
    max_perim_err = 0.0
    min_slot_w = math.inf
    for iz in range(AXIAL_KNOT_COUNT):
        zv = np.full(ANGULAR_GRID_COUNT, float(crush.z_knots_um[iz]), dtype=np.float64)
        u_z, _, _ = eval_crush_u_grid(crush, chi, zv)
        inc_z = np.exp(u_z) * hr[None, :]
        g_z = np.cumsum(inc_z, axis=1)
        min_slot_w = min(min_slot_w, float(np.min(inc_z[:, 1:])) / turns_per_interval)
        for j in (0, k_r // 3, (2 * k_r) // 3, k_r - 1):
            x5, y5 = o5_forward_val(o5, g_z[:, j] * cos_c, g_z[:, j] * sin_c, zv)
            err = abs(_closed_perimeter_xy(x5, y5) / (_TWO_PI * float(rk[j])) - 1.0)
            max_perim_err = max(max_perim_err, err)
    return max_perim_err, min_slot_w


def _refine_post_o5_perimeters(
    crush: RadialCrushOp,
    o5: ShearBandsOp,
    *,
    turns_per_interval: float,
    w_floor_um: float,
    enable_perimeter: bool,
) -> tuple[RadialCrushOp, float, float]:
    """Per-knot post-O5 adjustment keeping EVERY radial knot within +/-2% perimeter & crowding."""
    chi = np.linspace(0.0, _TWO_PI, ANGULAR_GRID_COUNT, endpoint=False, dtype=np.float64)
    cos_c, sin_c = np.cos(chi), np.sin(chi)
    ctrl = crush.log_scale_ctrl.copy()
    rk = crush.r_knots_um
    hr = np.empty_like(rk)
    hr[0] = rk[0]
    hr[1:] = np.diff(rk)
    k_r = rk.size
    min_inc_req = w_floor_um * turns_per_interval * 1.01

    if enable_perimeter:
        for _ in range(5):
            cur = RadialCrushOp(rk, crush.z_knots_um, ctrl, crush.dz_um, crush.height_um)
            for iz in range(AXIAL_KNOT_COUNT):
                zv = np.full(ANGULAR_GRID_COUNT, float(crush.z_knots_um[iz]), dtype=np.float64)
                u_z, _, _ = eval_crush_u_grid(cur, chi, zv)
                inc_z = np.exp(u_z) * hr[None, :]
                g_z = np.cumsum(inc_z, axis=1)
                for j in range(k_r):
                    x5, y5 = o5_forward_val(o5, g_z[:, j] * cos_c, g_z[:, j] * sin_c, zv)
                    p_cur = _closed_perimeter_xy(x5, y5)
                    target_p = _TWO_PI * float(rk[j])
                    ratio = target_p / max(p_cur, _EPS)
                    # Respect crowding floor when shrinking an increment
                    raw_shift = math.log(max(0.88, min(1.14, ratio)))
                    if j > 0:
                        min_safe = math.log(min_inc_req / max(float(np.min(inc_z[:, j])), _EPS))
                        raw_shift = max(raw_shift, min_safe)
                    # Damped update on knot j (proportional to fraction of total radius)
                    gain = 0.72 if j == 0 else min(1.4, float(rk[j]) / float(hr[j]) * 0.14)
                    step = max(-0.18, min(0.18, raw_shift * gain))
                    ctrl[iz + 1, :, j] += step
                    inc_z[:, j] *= math.exp(step)
                    g_z = np.cumsum(inc_z, axis=1)
            ctrl[0] = ctrl[1]
            ctrl[-1] = ctrl[-2]

    final_crush = RadialCrushOp(rk, crush.z_knots_um, ctrl, crush.dz_um, crush.height_um)
    max_perim_err, min_slot_w = _measure_post_o5_bounds(final_crush, o5, turns_per_interval)
    if enable_perimeter and min_slot_w < w_floor_um:
        boost = math.log(w_floor_um / max(min_slot_w, 1.0) * 1.02)
        ctrl[:, :, 1:] += boost
        final_crush = RadialCrushOp(rk, crush.z_knots_um, ctrl, crush.dz_um, crush.height_um)
        max_perim_err, min_slot_w = _measure_post_o5_bounds(final_crush, o5, turns_per_interval)
    return final_crush, max_perim_err, min_slot_w


# === Macro operators & factory ===


def _build_o1_arc(rng: np.random.Generator) -> ArcLengthOp:
    c = np.array([rng.normal(0.0, 0.035 / float(m)) for m in range(1, 5)], dtype=np.float64)
    s = np.array([rng.normal(0.0, 0.035 / float(m)) for m in range(1, 5)], dtype=np.float64)
    grad_bound = float(np.sum(np.arange(1, 5, dtype=np.float64) * np.hypot(c, s)))
    if grad_bound > 0.35:
        scale = 0.35 / grad_bound
        c *= scale
        s *= scale
    return ArcLengthOp(
        cos_coeffs=(float(c[0]), float(c[1]), float(c[2]), float(c[3])),
        sin_coeffs=(float(s[0]), float(s[1]), float(s[2]), float(s[3])),
    )


def _build_o2_twist(recipe: ScrollRecipe, rng: np.random.Generator) -> TwistOp:
    scale = 1.15 if recipe.family is MorphologyFamily.CYLINDER else 0.14
    return TwistOp(
        c_lin=float(rng.normal(0.0, 0.30 * scale)),
        c_rad_sin=float(rng.normal(0.0, 0.40 * scale)),
        c_quad=float(rng.normal(0.0, 0.25 * scale)),
        r_scale_um=recipe.r_outer_um,
        height_um=recipe.lattice.height_um,
    )


def _build_o5_shears(
    recipe: ScrollRecipe,
    banked_budget_um: float,
    rng: np.random.Generator,
) -> ShearBandsOp:
    m = MAX_SHEAR_BANDS
    ex = np.array([_SHEAR_DIRS[i % 4][0] for i in range(m)], dtype=np.float64)
    ey = np.array([_SHEAR_DIRS[i % 4][1] for i in range(m)], dtype=np.float64)
    h_um = recipe.lattice.height_um
    r_um = recipe.r_outer_um

    y_center = np.zeros(m, dtype=np.float64)
    y_width = np.full(m, 0.55 * r_um, dtype=np.float64)
    z_center = np.linspace(0.08 * h_um, 0.92 * h_um, m, dtype=np.float64)
    z_width = np.full(m, 0.16 * h_um, dtype=np.float64)
    amp_a = np.zeros(m, dtype=np.float64)
    amp_b = np.zeros(m, dtype=np.float64)
    freq_y = np.zeros(m, dtype=np.float64)
    phase_y = rng.uniform(0.0, _TWO_PI, size=m)

    fold_scale = min(1.5, 1.0 + banked_budget_um / 80_000.0)
    base_amp = recipe.shear_fold_amp_mm * 1000.0 * fold_scale

    match recipe.family:
        case MorphologyFamily.CYLINDER:
            is_v4 = recipe.geometry_version is GeometryVersion.V4
            for b in range(m):
                y_center[b] = float(rng.uniform(-0.62 * r_um, 0.62 * r_um))
                y_width[b] = float(
                    rng.uniform(0.24 * r_um, 0.52 * r_um)
                    if is_v4
                    else rng.uniform(0.18 * r_um, 0.45 * r_um)
                )
                z_width[b] = float(
                    rng.uniform(0.036 * h_um, 0.088 * h_um)
                    if is_v4
                    else rng.uniform(0.042 * h_um, 0.115 * h_um)
                )
                amp_a[b] = float(rng.normal(0.0, (0.64 if is_v4 else 0.62) * base_amp))
                amp_b[b] = float(
                    rng.uniform(-0.06, 0.06) if is_v4 else rng.uniform(-0.050, 0.050)
                )
                freq_y[b] = float(rng.uniform(0.5 / r_um, 2.5 / r_um))
        case MorphologyFamily.PANCAKE:
            # Gentle shallow V-bend + secondary ripples (stays strictly connected on XZ midplane)
            is_v4 = recipe.geometry_version is GeometryVersion.V4
            y_center[1] = float(rng.uniform(-1800.0, 1800.0))
            y_width[1] = float(rng.uniform(7500.0, 10_500.0))
            z_center[1] = 0.52 * h_um
            z_width[1] = 0.90 * h_um
            a1_lo, a1_hi = (450.0, 820.0) if is_v4 else (700.0, 1250.0)
            amp_a[1] = float(rng.choice([-1.0, 1.0]) * rng.uniform(a1_lo, a1_hi))
            amp_b[1] = 0.0
            phase_y[1] = 0.0
            sec_sd = 300.0 if is_v4 else 420.0
            for idx_b, zf_b in ((5, 0.24), (9, 0.54), (3, 0.78)):
                y_center[idx_b] = float(rng.uniform(-8000.0, 8000.0))
                y_width[idx_b] = float(rng.uniform(5500.0, 9000.0))
                z_center[idx_b] = zf_b * h_um
                z_width[idx_b] = float(rng.uniform(0.16 * h_um, 0.28 * h_um))
                amp_a[idx_b] = float(rng.normal(0.0, sec_sd))
                freq_y[idx_b] = float(rng.uniform(0.0, 0.7 / r_um))
                phase_y[idx_b] = float(rng.uniform(0.0, _TWO_PI))

    return ShearBandsOp(
        ex=ex,
        ey=ey,
        y_center=y_center,
        y_width=y_width,
        z_center=z_center,
        z_width=z_width,
        amp_a=amp_a,
        amp_b=amp_b,
        freq_y=freq_y,
        phase_y=phase_y,
    )


def _build_o6_cavities(recipe: ScrollRecipe, rng: np.random.Generator) -> CavityInclusionsOp:
    """V2 retires O6 AIR_GAP ellipsoids (replaced by S-block sheet-following arched caverns)."""
    h_um = recipe.lattice.height_um
    if recipe.family is MorphologyFamily.CYLINDER:
        centers = np.array(
            [
                [
                    float(rng.uniform(-4500.0, 4500.0)),
                    float(rng.uniform(-4500.0, 4500.0)),
                    float(rng.uniform(0.30 * h_um, 0.72 * h_um)),
                ]
            ],
            dtype=np.float64,
        )
        radii = np.array(
            [
                [
                    float(rng.uniform(1000.0, 1600.0)),
                    float(rng.uniform(1000.0, 1500.0)),
                    float(rng.uniform(3500.0, 7000.0)),
                ]
            ],
            dtype=np.float64,
        )
        strength = np.array([0.14], dtype=np.float64)
        kinds = np.array([int(PlyKind.MINERAL_INCLUSION)], dtype=np.int32)
    else:
        centers = np.array(
            [
                [
                    float(rng.uniform(-5000.0, 5000.0)),
                    float(rng.uniform(-500.0, 500.0)),
                    float(rng.uniform(0.35 * h_um, 0.65 * h_um)),
                ]
            ],
            dtype=np.float64,
        )
        radii = np.array([[1400.0, 550.0, 3800.0]], dtype=np.float64)
        strength = np.array([0.14], dtype=np.float64)
        kinds = np.array([int(PlyKind.MINERAL_INCLUSION)], dtype=np.int32)
    return CavityInclusionsOp(
        centers_xyz=centers,
        radii_xyz=radii,
        strength_c=strength,
        cavity_kinds=kinds,
    )


def _build_o7_axis(
    recipe: ScrollRecipe,
    rng: np.random.Generator,
    hull_dx_z: NDArray[np.float64],
    hull_dy_z: NDArray[np.float64],
) -> CenterlineOp:
    """Place outer hull centroid smoothly in scanner FOV while core sits eccentrically."""
    h_um = recipe.lattice.height_um
    dz = h_um / float(AXIAL_KNOT_COUNT - 1)
    cx0, cy0 = recipe.lattice.center_xy_um()
    amp_um = recipe.axis_snake_mm * 1000.0
    if recipe.family is MorphologyFamily.CYLINDER:
        is_v4 = recipe.geometry_version is GeometryVersion.V4
        is_v5 = recipe.geometry_version is GeometryVersion.V5
        t_z = np.linspace(-0.5, 0.5, AXIAL_KNOT_COUNT, dtype=np.float64)
        tilt_ang = float(rng.uniform(0.0, _TWO_PI))
        tilt_mag = float(
            rng.uniform(2_000.0, 3_600.0)
            if is_v4
            else (rng.uniform(1_800.0, 3_200.0) if is_v5 else rng.uniform(2_000.0, 3_800.0))
        )
        n_m_ax = 6 if is_v4 else (3 if is_v5 else 5)
        p_ax = 1.15 if is_v4 else (1.42 if is_v5 else 1.25)
        px = (
            _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=n_m_ax, power=p_ax)
            * ((0.62 if is_v4 else (0.46 if is_v5 else 0.55)) * amp_um)
            + (tilt_mag * math.cos(tilt_ang)) * t_z
        )
        py = (
            _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=n_m_ax, power=p_ax)
            * ((0.76 if is_v4 else (0.46 if is_v5 else 0.78)) * amp_um)
            + (tilt_mag * math.sin(tilt_ang)) * t_z
        )
        margin_f = 0.88 if is_v4 else 0.90
        max_shift_x = max(3500.0, 0.5 * recipe.lattice.fov_x_um - recipe.r_outer_um * margin_f)
        max_shift_y = max(3500.0, 0.5 * recipe.lattice.fov_y_um - recipe.r_outer_um * margin_f)
        px = max_shift_x * np.tanh(px / max_shift_x)
        py = max_shift_y * np.tanh(py / max_shift_y)
    else:
        if recipe.geometry_version is GeometryVersion.V4:
            # Gentle shallow burial Y-tilt exposes broad continuous matte woven faces on XZ
            # with px offset shifting core seam off-crop and bringing frayed left rim into view.
            t_wave = np.linspace(0.0, 1.0, AXIAL_KNOT_COUNT, dtype=np.float64)
            ph1 = float(rng.uniform(0.0, _TWO_PI))
            px = 11_500.0 + _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=3) * (0.20 * amp_um)
            tilt_sgn = 1.0 if (recipe.seed % 2 == 0) else -1.0
            py = (
                tilt_sgn * 1_950.0 * (2.0 * t_wave - 1.0)
                + 220.0 * np.sin(2.0 * _TWO_PI * t_wave + ph1)
            )
            px = np.clip(px, 9_800.0, 13_200.0)
            py = np.clip(py, -2_600.0, 2_600.0)
        elif recipe.geometry_version is GeometryVersion.V5:
            # Offset py onto the flat upper/lower sheet face (no core zipper!) + frayed left 30%
            t_wave = np.linspace(0.0, 1.0, AXIAL_KNOT_COUNT, dtype=np.float64)
            ph1 = float(rng.uniform(0.0, _TWO_PI))
            px = 12_400.0 + _smooth_z_profile(
                AXIAL_KNOT_COUNT, rng, n_modes=3
            ) * (0.16 * amp_um)
            tilt_sgn = 1.0 if (recipe.seed % 2 == 0) else -1.0
            py = (
                tilt_sgn * (1_550.0 + 320.0 * (2.0 * t_wave - 1.0))
                + 120.0 * np.sin(2.0 * _TWO_PI * t_wave + ph1)
            )
            px = np.clip(px, 11_000.0, 14_000.0)
            py = np.clip(py, -2_600.0, 2_600.0)
        else:
            px = _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=4) * (0.65 * amp_um)
            py = _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=3) * (0.18 * amp_um)
            px = np.clip(px, -5500.0, 5500.0)
            py = np.clip(py, -1200.0, 1200.0)
    ctrl_x = _pad_z_bspline_ctrl(cx0 + px - hull_dx_z)
    ctrl_y = _pad_z_bspline_ctrl(cy0 + py - hull_dy_z)
    return CenterlineOp(ctrl_x_um=ctrl_x, ctrl_y_um=ctrl_y, dz_um=dz, height_um=h_um)


def _build_o8_breaks(recipe: ScrollRecipe, rng: np.random.Generator) -> TransverseBreaksOp:
    """V2 retires flat horizontal O8 knife cuts (replaced by causal F-block stepped faults)."""
    del recipe, rng
    z0_f = np.zeros(0, dtype=np.float64)
    z0_f2 = np.zeros((0, 2), dtype=np.float64)
    return TransverseBreaksOp(
        z0_um=z0_f,
        tilt_xy=z0_f2,
        ripple_amp_um=z0_f,
        ripple_kxy=z0_f2,
        ripple_phase=z0_f,
        gap_base_um=z0_f,
        gap_slope_xy=z0_f2,
        slip_angle_rad=z0_f,
        slip_shift_xy_um=z0_f2,
        pivot_xy_um=z0_f2,
    )


def _build_o10_hull(
    recipe: ScrollRecipe,
    o7: CenterlineOp,
    rng: np.random.Generator,
) -> HullRemovalOp:
    """Place brittle planar cleavage cuts (broken 0009B ends; V2 0814 uses Q_strip + F-block)."""
    is_cyl = recipe.family is MorphologyFamily.CYLINDER
    r_out = recipe.r_outer_um
    z_span = recipe.active_z_hi_um - recipe.active_z_lo_um
    z_mid = 0.5 * (recipe.active_z_lo_um + recipe.active_z_hi_um)

    if is_cyl:
        # V2 0814 outer walls come from Q_strip + F-block (no pre-K world planes slicing beaks)
        centers = np.zeros((0, 3), dtype=np.float64)
        radii = np.zeros((0, 3), dtype=np.float64)
    else:
        # PHerc0009B: sharp intact tapered left beak + diagonal notched right break + 2 ledges
        n_spall = 4
        centers = np.zeros((n_spall, 3), dtype=np.float64)
        radii = np.zeros((n_spall, 3), dtype=np.float64)
        cx_m, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([z_mid]), o7.dz_um, o7.height_um)
        cy_m, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([z_mid]), o7.dz_um, o7.height_um)
        # s=0: Right diagonal fractured shard break (layers terminate cleanly at angled break)
        sgn_r = float(rng.choice([-1.0, 1.0]))
        ang_r = sgn_r * float(rng.uniform(0.32, 0.56))
        dist_r = float(rng.uniform(21_000.0, 23_800.0))
        centers[0] = [
            float(cx_m[0]) + dist_r * math.cos(ang_r),
            float(cy_m[0]) + dist_r * math.sin(ang_r),
            z_mid,
        ]
        radii[0] = [float(rng.uniform(600.0, 1800.0)), 14_000.0, 0.72 * z_span]
        # s=1: Opposing corner notch on right shoulder (flared/stepped broken shard edge)
        ang_n = -sgn_r * float(rng.uniform(0.55, 0.85))
        dist_n = float(rng.uniform(19_800.0, 22_800.0))
        centers[1] = [
            float(cx_m[0]) + dist_n * math.cos(ang_n),
            float(cy_m[0]) + dist_n * math.sin(ang_n),
            z_mid + float(rng.uniform(-0.15 * z_span, 0.15 * z_span)),
        ]
        radii[1] = [float(rng.uniform(250.0, 850.0)), 5500.0, 0.45 * z_span]
        # s=2,3: 2 shallow strictly-horizontal top/bottom charcoal shelves (zero waist cut!)
        for s in range(2, 4):
            zs = float(rng.uniform(recipe.active_z_lo_um + 4000.0, recipe.active_z_hi_um - 4000.0))
            cx_s, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([zs]), o7.dz_um, o7.height_um)
            cy_s, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([zs]), o7.dz_um, o7.height_um)
            side_y = 1.0 if (s % 2 == 0) else -1.0
            dist_s = float(rng.uniform(0.31 * r_out, 0.37 * r_out))
            centers[s] = [
                float(cx_s[0]) + float(rng.uniform(-7500.0, 7500.0)),
                float(cy_s[0]) + side_y * dist_s,
                zs,
            ]
            radii[s] = [
                float(rng.uniform(100.0, 260.0)),
                float(rng.uniform(6000.0, 11_000.0)),
                float(rng.uniform(12_000.0, 24_000.0)),
            ]

    return HullRemovalOp(
        z_lo_base_um=recipe.active_z_lo_um,
        z_hi_base_um=recipe.active_z_hi_um,
        end_tilt_lo=(float(rng.uniform(-0.18, 0.18)), float(rng.uniform(-0.18, 0.18))),
        end_tilt_hi=(float(rng.uniform(-0.14, 0.14)), float(rng.uniform(-0.14, 0.14))),
        end_ripple_um=1400.0 if is_cyl else 900.0,
        spall_centers_xyz=centers,
        spall_radii_xyz=radii,
        air_collar_um=recipe.air_collar_um,
        enable_export_mask=recipe.enable_export_mask,
    )


def _solve_mass_identity_c_mu(kin_raw: ScrollKinematics) -> float:
    """Solve per-seed ``c_mu_scale`` locking world-space bulk mean attenuation to real CT."""
    rec = kin_raw.recipe
    is_pan = rec.family is MorphologyFamily.PANCAKE
    rng_m = np.random.default_rng(np.random.SeedSequence([rec.seed, 202612029]))
    n_pts = 1024
    r_s = rng_m.uniform(rec.r_inner_um + 400.0, 0.90 * rec.r_outer_um, size=n_pts)
    phi_s = rng_m.uniform(0.0, _TWO_PI, size=n_pts)
    z_lo = min(rec.active_z_lo_um + 3000.0, 0.45 * rec.lattice.height_um)
    z_hi = max(z_lo + 1000.0, rec.active_z_hi_um - 3000.0)
    z_s = rng_m.uniform(z_lo, z_hi, size=n_pts)
    xw, yw, zw = forward_map_xyz(kin_raw, r_s, phi_s, z_s)
    dec = inverse_decode_xyz(kin_raw, xw, yw, zw)
    st = evaluate_stratigraphy(kin_raw, dec)
    ok = st.intact_material_mask & (st.slot_width_um > 10.0)
    if int(np.sum(ok)) < 128:
        return 1.55 if not is_pan else 1.45
    # Change-of-variables world volume weight: dV_world = (r_s / det_j_inv) dr dphi dz
    w_vol = r_s[ok] / np.maximum(np.abs(dec.det_j_inv[ok]), 0.12)
    w_vol /= max(float(np.sum(w_vol)), 1.0e-12)
    w_sl = st.slot_width_um[ok]
    t_p = st.t_ply_um[ok]
    mu_b = st.mu_ply[ok] * st.crack_atten[ok]
    f_p = (2.0 * t_p) / w_sl
    # Empty air gaps (mu_gap == 0) + mass-conserving discrete bundles + small gap-fiber mean
    a_ply = float(np.sum(w_vol * (f_p * 1.02) * mu_b))
    void_dil = 0.92 if is_pan else 0.90
    if rec.geometry_version is GeometryVersion.V5:
        mu_target = (0.66 if is_pan else 0.66) / void_dil
    else:
        mu_target = (0.668 if is_pan else 0.755) / void_dil
    hi_cap = (2.65 if is_pan else 1.65) if rec.geometry_version is GeometryVersion.V5 else 2.35
    return float(np.clip(mu_target / max(a_ply, 0.05), 0.75, hi_cap))


def _solve_mass_identity_c_mu_v4(kin_v4: ScrollKinematics) -> float:
    """Solve per-seed ``c_mu_scale`` on visible V4 shattered material points."""
    from vesuvius_ct_synth.scroll.intact import intact_forward_xyz
    from vesuvius_ct_synth.scroll.v4_eval import evaluate_stratigraphy_v4

    rec = kin_v4.recipe
    is_pan = rec.family is MorphologyFamily.PANCAKE
    rng_m = np.random.default_rng(np.random.SeedSequence([rec.seed, 202612031]))
    n_pts = 1024
    r_s = rng_m.uniform(rec.r_inner_um + 400.0, 0.90 * rec.r_outer_um, size=n_pts)
    phi_s = rng_m.uniform(0.0, _TWO_PI, size=n_pts)
    z_lo = min(rec.active_z_lo_um + 3000.0, 0.45 * rec.lattice.height_um)
    z_hi = max(z_lo + 1000.0, rec.active_z_hi_um - 3000.0)
    z_s = rng_m.uniform(z_lo, z_hi, size=n_pts)
    xw, yw, zw = intact_forward_xyz(kin_v4, r_s, phi_s, z_s)
    _, dec, st = evaluate_stratigraphy_v4(kin_v4, xw, yw, zw, compute_closing_mask=False)
    ok = st.intact_material_mask & (st.slot_width_um > 10.0)
    if int(np.count_nonzero(ok)) < 96:
        return 1.45 if is_pan else 1.55
    w_vol = r_s[ok] / np.maximum(np.abs(dec.det_j_inv[ok]), 0.12)
    w_vol /= max(float(np.sum(w_vol)), 1.0e-12)
    w_sl = st.slot_width_um[ok]
    t_p = st.t_ply_um[ok]
    mu_b = st.mu_ply[ok] * st.crack_atten[ok]
    f_p = (2.0 * t_p) / w_sl
    a_ply = float(np.sum(w_vol * (f_p * 1.02) * mu_b))
    void_dil = 0.92 if is_pan else 0.90
    mu_target = (0.625 if is_pan else 0.720) / void_dil
    return float(np.clip(mu_target / max(a_ply, 0.05), 0.75, 2.35))


def _build_v5_scroll_from_intact(
    recipe: ScrollRecipe,
    spiral: SpiralRefLaw,
    o1: ArcLengthOp,
    o2: TwistOp,
    o3_final: RadialCrushOp,
    o5_zero: ShearBandsOp,
    o7: CenterlineOp,
    max_p_err: float,
    min_slot_w: float,
    total_damped: int,
    total_banked: float,
    rng: np.random.Generator,
) -> ScrollKinematics:
    """Assemble V5 folded-laminate continuum ``ScrollKinematics`` (zero BSP shards, zero O5)."""
    is_pancake = recipe.family is MorphologyFamily.PANCAKE
    empty_o6 = CavityInclusionsOp(
        centers_xyz=np.empty((0, 3), dtype=np.float64),
        radii_xyz=np.empty((0, 3), dtype=np.float64),
        strength_c=np.empty(0, dtype=np.float64),
        cavity_kinds=np.empty(0, dtype=np.int32),
    )
    empty_o8 = TransverseBreaksOp(
        z0_um=np.empty(0, dtype=np.float64),
        tilt_xy=np.empty((0, 2), dtype=np.float64),
        ripple_amp_um=np.empty(0, dtype=np.float64),
        ripple_kxy=np.empty((0, 2), dtype=np.float64),
        ripple_phase=np.empty(0, dtype=np.float64),
        gap_base_um=np.empty(0, dtype=np.float64),
        gap_slope_xy=np.empty((0, 2), dtype=np.float64),
        slip_angle_rad=np.empty(0, dtype=np.float64),
        slip_shift_xy_um=np.empty((0, 2), dtype=np.float64),
        pivot_xy_um=np.empty((0, 2), dtype=np.float64),
    )
    o10_raw = _build_o10_hull(recipe, o7, rng)

    # Calibrated cylindrical thin-sheet/splay + pancake roof-buckling & continuous fissures
    s_block = build_s_block(recipe, rng)
    b_raw = build_b_block(recipe, rng)
    b_scale = 0.72 if is_pancake else 0.28
    b_block = replace(
        b_raw,
        amp_a=b_raw.amp_a * b_scale,
        pkt_amp_b=b_raw.pkt_amp_b * b_scale,
        iface_q_jump=np.zeros_like(b_raw.iface_q_jump),
        iface_conn=np.zeros_like(b_raw.iface_conn),
    )
    crumple = build_crumple_op(recipe, rng)
    v2_base = empty_v2_stack(c_mu_scale=1.0, height_um=recipe.lattice.height_um)
    t_stage = build_t_stage(recipe, s_block, v2_base.k_block, rng, b_block=b_block)
    o10 = (
        replace(
            o10_raw,
            z_lo_base_um=max(1000.0, o10_raw.z_lo_base_um - 6000.0),
            z_hi_base_um=min(recipe.lattice.height_um - 1000.0, o10_raw.z_hi_base_um + 6000.0),
        )
        if t_stage.enabled
        else o10_raw
    )
    v2_pre = replace(
        v2_base,
        o1_prime=build_o1_prime(recipe, o3_final),
        t_stage=t_stage,
        s_block=s_block,
        b_block=b_block,
        crumple=crumple,
        a_block=v2_base.a_block if is_pancake else build_a_block(recipe, o7, rng),
        h_block=v2_base.h_block,
        r_block=v2_base.r_block,
        stripping=build_stripping_op(recipe, rng),
    )
    rng_v5 = np.random.default_rng(np.random.SeedSequence([recipe.seed, 20261205]))
    v5_stack = build_v5_stack_op(recipe, o7, rng_v5)
    kin_pre = ScrollKinematics(
        recipe=recipe,
        spiral=spiral,
        o1_arc=o1,
        o2_twist=o2,
        o3_crush=o3_final,
        o5_shear=o5_zero,
        o6_cavities=empty_o6,
        o7_axis=o7,
        o8_breaks=empty_o8,
        o10_hull=o10,
        max_perimeter_rel_error=max_p_err,
        min_slot_width_um=min_slot_w,
        crowding_damped_knots=total_damped,
        banked_fold_budget_um=total_banked,
        v2=v2_pre,
        v5_stack=v5_stack,
    )
    v2_cert, _ = certify_and_damp_v2_stack(kin_pre)
    kin_cert = replace(kin_pre, v2=v2_cert)
    crack_zones = build_crack_zones_causal(kin_cert, rng)
    kin_cz = replace(kin_cert, v2=replace(v2_cert, crack_zones=crack_zones))
    _, overlays_raw = build_certified_overlays_and_tears(kin_cz, rng)
    # Keep certified curled rooted tongues (tongue_is_web == 0) & detached flakes; drop stiff webs
    keep_t = overlays_raw.tongue_is_web == 0
    overlays_v5 = replace(
        overlays_raw,
        tongue_cav_id=overlays_raw.tongue_cav_id[keep_t],
        tongue_wrap_id=overlays_raw.tongue_wrap_id[keep_t],
        tongue_is_web=overlays_raw.tongue_is_web[keep_t],
        tongue_n_arcs=overlays_raw.tongue_n_arcs[keep_t],
        tongue_u_root=overlays_raw.tongue_u_root[keep_t],
        tongue_z_lo=overlays_raw.tongue_z_lo[keep_t],
        tongue_z_hi=overlays_raw.tongue_z_hi[keep_t],
        tongue_thick_um=overlays_raw.tongue_thick_um[keep_t],
        arc_cx=overlays_raw.arc_cx[keep_t],
        arc_cy=overlays_raw.arc_cy[keep_t],
        arc_r=overlays_raw.arc_r[keep_t],
        arc_th0=overlays_raw.arc_th0[keep_t],
        arc_dth=overlays_raw.arc_dth[keep_t],
        arc_s0=overlays_raw.arc_s0[keep_t],
        breccia_enabled=False,
        rind_enabled=overlays_raw.rind_enabled if is_pancake else False,
    )
    v2_p5 = replace(
        kin_cz.v2,
        stripping=kin_cz.v2.stripping,
        overlays=overlays_v5,
        pockets=v2_base.pockets,
        flaps=empty_flaps(),
    )
    v2_p5 = replace(v2_p5, source_edges=build_source_edges(v2_p5))
    kin_p5 = replace(kin_cz, v2=v2_p5)
    rng_rib = np.random.default_rng(np.random.SeedSequence([recipe.seed, 20261206]))
    ribbons_v5 = build_v5_ribbons_causal(kin_p5, rng_rib)
    assert kin_p5.v5_stack is not None
    kin_p5 = replace(kin_p5, v5_stack=replace(kin_p5.v5_stack, ribbons=ribbons_v5))
    if recipe.enable_export_mask:
        from vesuvius_ct_synth.scan.native_render import build_export_mask_grid_native

        rho_bar = 250.0 if is_pancake else 255.0
        r_close = 400.0 if is_pancake else 650.0
        em_grid = build_export_mask_grid_native(kin_p5, rho_bar_um=rho_bar, r_close_um=r_close)
        v2_p5 = replace(v2_p5, export_mask=em_grid)
        kin_p5 = replace(kin_p5, v2=v2_p5)
    c_mu = _solve_mass_identity_c_mu(kin_p5)
    return replace(kin_p5, v2=replace(v2_p5, c_mu_scale=c_mu))


def _build_v4_scroll_from_intact(
    recipe: ScrollRecipe,
    spiral: SpiralRefLaw,
    o1: ArcLengthOp,
    o2: TwistOp,
    o3_final: RadialCrushOp,
    o5: ShearBandsOp,
    o7: CenterlineOp,
    max_p_err: float,
    min_slot_w: float,
    total_damped: int,
    total_banked: float,
    rng: np.random.Generator,
) -> ScrollKinematics:
    """Assemble V4 shattered-slab ``ScrollKinematics`` bypassing all V3 continuum warps."""
    from vesuvius_ct_synth.scroll.v4_collapse import build_v4_shards_stack
    from vesuvius_ct_synth.scroll.v4_fracture import build_v4_fracture_tree

    is_cyl = recipe.family is MorphologyFamily.CYLINDER
    empty_o6 = CavityInclusionsOp(
        centers_xyz=np.empty((0, 3), dtype=np.float64),
        radii_xyz=np.empty((0, 3), dtype=np.float64),
        strength_c=np.empty(0, dtype=np.float64),
        cavity_kinds=np.empty(0, dtype=np.int32),
    )
    empty_o8 = TransverseBreaksOp(
        z0_um=np.empty(0, dtype=np.float64),
        tilt_xy=np.empty((0, 2), dtype=np.float64),
        ripple_amp_um=np.empty(0, dtype=np.float64),
        ripple_kxy=np.empty((0, 2), dtype=np.float64),
        ripple_phase=np.empty(0, dtype=np.float64),
        gap_base_um=np.empty(0, dtype=np.float64),
        gap_slope_xy=np.empty((0, 2), dtype=np.float64),
        slip_angle_rad=np.empty(0, dtype=np.float64),
        slip_shift_xy_um=np.empty((0, 2), dtype=np.float64),
        pivot_xy_um=np.empty((0, 2), dtype=np.float64),
    )
    o10_v4 = HullRemovalOp(
        z_lo_base_um=recipe.active_z_lo_um,
        z_hi_base_um=recipe.active_z_hi_um,
        end_tilt_lo=(float(rng.uniform(-0.16, 0.16)), float(rng.uniform(-0.16, 0.16))),
        end_tilt_hi=(float(rng.uniform(-0.12, 0.12)), float(rng.uniform(-0.12, 0.12))),
        end_ripple_um=1400.0 if is_cyl else 900.0,
        spall_centers_xyz=np.empty((0, 3), dtype=np.float64),
        spall_radii_xyz=np.empty((0, 3), dtype=np.float64),
        air_collar_um=recipe.air_collar_um,
        enable_export_mask=recipe.enable_export_mask,
    )
    v2_clean = empty_v2_stack(c_mu_scale=1.0, height_um=recipe.lattice.height_um)
    kin_intact = ScrollKinematics(
        recipe=recipe,
        spiral=spiral,
        o1_arc=o1,
        o2_twist=o2,
        o3_crush=o3_final,
        o5_shear=o5,
        o6_cavities=empty_o6,
        o7_axis=o7,
        o8_breaks=empty_o8,
        o10_hull=o10_v4,
        max_perimeter_rel_error=max_p_err,
        min_slot_width_um=min_slot_w,
        crowding_damped_knots=total_damped,
        banked_fold_budget_um=total_banked,
        v2=v2_clean,
    )
    rng_v4 = np.random.default_rng(np.random.SeedSequence([recipe.seed, 20261204]))
    tree = build_v4_fracture_tree(kin_intact, rng_v4)
    shards = build_v4_shards_stack(
        kin_intact, tree, rng_v4, enable_v4_damage=True, use_hole_fill_mask=True
    )
    kin_v4 = replace(kin_intact, v4_shards=shards)
    c_mu = _solve_mass_identity_c_mu_v4(kin_v4)
    return replace(kin_v4, v2=replace(v2_clean, c_mu_scale=c_mu))


def _tune_o5_for_version(
    recipe: ScrollRecipe, o5: ShearBandsOp, *, is_pancake: bool
) -> ShearBandsOp:
    """Apply geometry-version shear policy before perimeter refinement."""
    if recipe.geometry_version is GeometryVersion.V5:
        return replace(
            o5,
            amp_a=np.zeros_like(o5.amp_a),
            amp_b=np.zeros_like(o5.amp_b),
            freq_y=np.zeros_like(o5.freq_y),
        )
    if recipe.geometry_version is GeometryVersion.V4:
        amp_scale = 0.35 if is_pancake else 1.0
        return replace(o5, freq_y=np.zeros_like(o5.freq_y), amp_a=o5.amp_a * amp_scale)
    return o5


def _solve_o3_and_o5(
    recipe: ScrollRecipe,
    crush_init: RadialCrushOp,
    total_banked: float,
    turns_per_int: float,
    rng: np.random.Generator,
    *,
    is_pancake: bool,
) -> tuple[RadialCrushOp, ShearBandsOp, float, float]:
    """Refine post-O5 perimeters within +/-2% tolerance."""
    o5 = _tune_o5_for_version(
        recipe, _build_o5_shears(recipe, total_banked, rng), is_pancake=is_pancake
    )
    o3_final, max_p_err, min_slot_w = _refine_post_o5_perimeters(
        crush_init,
        o5,
        turns_per_interval=turns_per_int,
        w_floor_um=recipe.min_slot_width_um,
        enable_perimeter=recipe.enable_perimeter_rule,
    )
    for _ in range(5):
        if not (recipe.enable_perimeter_rule and max_p_err > PERIMETER_REL_TOL):
            break
        o5 = replace(o5, amp_a=o5.amp_a * 0.72, amp_b=o5.amp_b * 0.35)
        o3_final, max_p_err, min_slot_w = _refine_post_o5_perimeters(
            crush_init,
            o5,
            turns_per_interval=turns_per_int,
            w_floor_um=recipe.min_slot_width_um,
            enable_perimeter=True,
        )
    return o3_final, o5, max_p_err, min_slot_w


def build_scroll_kinematics(recipe: ScrollRecipe) -> ScrollKinematics:
    """Build the complete invertible ``O1..O10`` operator stack for ``recipe``.

    Examples:
        >>> from vesuvius_ct_synth.scroll.spec import sample_scroll_recipe
        >>> rec = sample_scroll_recipe(MorphologyFamily.PANCAKE, 3)
        >>> k9 = build_scroll_kinematics(rec)
        >>> k9.max_perimeter_rel_error <= 0.02 and k9.nbytes() < 5_000_000
        True
    """
    rng = np.random.default_rng(np.random.SeedSequence([recipe.seed, 20261202]))
    spiral = _build_spiral_ref_law(recipe, rng)
    o1 = _build_o1_arc(rng)
    o2 = _build_o2_twist(recipe, rng)

    q_knots = np.linspace(0.0, float(recipe.n_turns), RADIAL_KNOT_COUNT, dtype=np.float64)
    r_knots, _ = spiral.r_of_q(q_knots)
    z_knots = np.linspace(0.0, recipe.lattice.height_um, AXIAL_KNOT_COUNT, dtype=np.float64)
    dz_um = recipe.lattice.height_um / float(AXIAL_KNOT_COUNT - 1)
    turns_per_int = float(recipe.n_turns) / float(RADIAL_KNOT_COUNT - 1)

    delta_raw = _sample_lobe_field(recipe, rng)
    is_pancake = recipe.family is MorphologyFamily.PANCAKE
    is_v5_cyl = (not is_pancake) and (recipe.geometry_version is GeometryVersion.V5)
    z_aspect_var = _smooth_z_profile(
        AXIAL_KNOT_COUNT,
        rng,
        n_modes=3 if is_pancake else (4 if is_v5_cyl else 8),
        power=1.35 if is_pancake else (1.75 if is_v5_cyl else 0.85),
    )
    z_psi_var = _smooth_z_profile(
        AXIAL_KNOT_COUNT,
        rng,
        n_modes=2 if is_pancake else (4 if is_v5_cyl else 8),
        power=1.35 if is_pancake else (1.75 if is_v5_cyl else 0.80),
    )
    is_flat_pan = is_pancake and recipe.geometry_version in (
        GeometryVersion.V4, GeometryVersion.V5
    )
    psi0 = (
        float(rng.uniform(-0.025, 0.025))
        if (is_pancake and recipe.geometry_version is GeometryVersion.V5)
        else (
            float(rng.uniform(-0.035, 0.035))
            if is_flat_pan
            else (
                float(rng.uniform(-0.15, 0.15)) if is_pancake else float(rng.uniform(0.0, _TWO_PI))
            )
        )
    )

    u_grid = np.empty((AXIAL_KNOT_COUNT, ANGULAR_GRID_COUNT, RADIAL_KNOT_COUNT), dtype=np.float64)
    hull_dx_z = np.zeros(AXIAL_KNOT_COUNT, dtype=np.float64)
    hull_dy_z = np.zeros(AXIAL_KNOT_COUNT, dtype=np.float64)
    ecc_base = (
        0.0
        if is_pancake
        else (float(rng.uniform(0.06, 0.14)) if is_v5_cyl else float(rng.uniform(0.32, 0.48)))
    )
    ecc_ang0 = float(rng.uniform(0.0, _TWO_PI))
    ecc_ang_z = ecc_ang0 + 0.35 * _smooth_z_profile(AXIAL_KNOT_COUNT, rng, n_modes=4, power=1.2)
    ecc_mag_z = np.clip(
        ecc_base + (0.04 if is_v5_cyl else 0.08) * _smooth_z_profile(
            AXIAL_KNOT_COUNT, rng, n_modes=4, power=1.5 if is_v5_cyl else 1.2
        ),
        0.0 if is_pancake else (0.04 if is_v5_cyl else 0.22),
        0.18 if is_v5_cyl else 0.52,
    )
    total_damped = 0
    total_banked = 0.0
    for iz in range(AXIAL_KNOT_COUNT):
        if is_pancake:
            is_v5_pan = recipe.geometry_version is GeometryVersion.V5
            asp_raw = recipe.crush_aspect_ratio + (0.018 if is_v5_pan else 0.010) * float(
                z_aspect_var[iz]
            )
            asp_lo_p = 0.240 if is_v5_pan else 0.145
            asp_hi_p = 0.305 if is_v5_pan else 0.195
            asp_z = float(np.clip(asp_raw, asp_lo_p, asp_hi_p))
            psi_gain = (
                0.014
                if recipe.geometry_version is GeometryVersion.V5
                else (0.020 if recipe.geometry_version is GeometryVersion.V4 else 0.06)
            )
            psi_z = psi0 + psi_gain * float(z_psi_var[iz])
        else:
            is_v4_cyl = recipe.geometry_version is GeometryVersion.V4
            asp_raw = recipe.crush_aspect_ratio + (
                0.08 if (is_v4_cyl or is_v5_cyl) else 0.16
            ) * float(z_aspect_var[iz])
            asp_lo = 0.70 if is_v4_cyl else (0.62 if is_v5_cyl else 0.42)
            asp_z = float(np.clip(asp_raw, asp_lo, 0.96))
            psi_z = psi0 + (0.35 if is_v5_cyl else 0.65) * float(z_psi_var[iz])
        p_se_pan = 7.5 if recipe.geometry_version is GeometryVersion.V5 else 5.0
        u_slice, n_d, bank_u, hdx, hdy = _solve_knot_slice_perimeter(
            r_knots,
            asp_z,
            psi_z,
            delta_raw[iz],
            turns_per_interval=turns_per_int,
            w_floor_um=recipe.min_slot_width_um,
            enable_perimeter=recipe.enable_perimeter_rule,
            ecc_offset_frac=0.0 if is_pancake else float(ecc_mag_z[iz]),
            ecc_angle_rad=float(ecc_ang_z[iz]),
            is_pancake=is_pancake,
            super_exp_pancake=p_se_pan,
        )
        u_grid[iz] = u_slice.T
        hull_dx_z[iz] = hdx
        hull_dy_z[iz] = hdy
        total_damped += n_d
        total_banked += bank_u

    # Exact FFT periodic cubic B-spline interpolation along chi preserves sharp pancake tips
    u_ctrl_chi = _deconvolve_periodic_bspline_chi(u_grid)
    ctrl_u = np.ascontiguousarray(_pad_z_bspline_ctrl(u_ctrl_chi), dtype=np.float64)
    crush_init = RadialCrushOp(
        r_knots_um=r_knots,
        z_knots_um=z_knots,
        log_scale_ctrl=ctrl_u,
        dz_um=dz_um,
        height_um=recipe.lattice.height_um,
    )
    o3_final, o5, max_p_err, min_slot_w = _solve_o3_and_o5(
        recipe, crush_init, total_banked, turns_per_int, rng, is_pancake=is_pancake
    )

    o7 = _build_o7_axis(recipe, rng, hull_dx_z, hull_dy_z)
    if recipe.geometry_version is GeometryVersion.V5:
        return _build_v5_scroll_from_intact(
            recipe, spiral, o1, o2, o3_final, o5, o7,
            max_p_err, min_slot_w, total_damped, total_banked, rng,
        )
    if recipe.geometry_version is GeometryVersion.V4:
        return _build_v4_scroll_from_intact(
            recipe, spiral, o1, o2, o3_final, o5, o7,
            max_p_err, min_slot_w, total_damped, total_banked, rng,
        )
    o6 = _build_o6_cavities(recipe, rng)
    o8 = _build_o8_breaks(recipe, rng)
    o10_raw = _build_o10_hull(recipe, o7, rng)

    # Assemble V3 destruction stack (S + B + K_crumple + H + O1' + A + K + R + T -> F + CrackZones)
    s_block = build_s_block(recipe, rng)
    b_block = build_b_block(recipe, rng)
    crumple = build_crumple_op(recipe, rng)
    k_block = build_k_block(recipe, o7, rng, hull_dx_z=hull_dx_z)
    t_stage = build_t_stage(recipe, s_block, k_block, rng, b_block=b_block)
    # Give O10 world Z bounds 6 mm clearance when T-stage ragged material ends are active
    o10 = (
        replace(
            o10_raw,
            z_lo_base_um=max(1000.0, o10_raw.z_lo_base_um - 6000.0),
            z_hi_base_um=min(recipe.lattice.height_um - 1000.0, o10_raw.z_hi_base_um + 6000.0),
        )
        if t_stage.enabled
        else o10_raw
    )
    v2_pre_f = replace(
        empty_v2_stack(c_mu_scale=1.0, height_um=recipe.lattice.height_um),
        o1_prime=build_o1_prime(recipe, o3_final),
        t_stage=t_stage,
        s_block=s_block,
        b_block=b_block,
        crumple=crumple,
        h_block=build_h_block(recipe, rng),
        a_block=build_a_block(recipe, o7, rng),
        k_block=k_block,
        r_block=build_r_block(recipe, o7, rng),
        stripping=build_stripping_op(recipe, rng),
    )
    kin_pre_f = ScrollKinematics(
        recipe=recipe,
        spiral=spiral,
        o1_arc=o1,
        o2_twist=o2,
        o3_crush=o3_final,
        o5_shear=o5,
        o6_cavities=o6,
        o7_axis=o7,
        o8_breaks=o8,
        o10_hull=o10,
        max_perimeter_rel_error=max_p_err,
        min_slot_width_um=min_slot_w,
        crowding_damped_knots=total_damped,
        banked_fold_budget_um=total_banked,
        v2=v2_pre_f,
    )
    v2_cert_pre, _ = certify_and_damp_v2_stack(kin_pre_f)
    kin_cert_pre = replace(kin_pre_f, v2=v2_cert_pre)
    f_block = build_f_block_causal(kin_cert_pre, rng)
    crack_zones = build_crack_zones_causal(kin_cert_pre, rng)
    v2_with_f = replace(v2_cert_pre, f_block=f_block, crack_zones=crack_zones)
    kin_with_f = replace(kin_cert_pre, v2=v2_with_f)
    # P5 certified overlays, donor-conserving tears, D2 torn flaps & D1 3D ball-dilated mask
    strip_p5, overlays_p5 = build_certified_overlays_and_tears(kin_with_f, rng)
    pockets_p5 = build_certified_pockets(kin_with_f, rng)
    flaps_p5 = build_exterior_flaps(kin_with_f, rng)
    v2_p5 = replace(
        v2_with_f,
        stripping=strip_p5,
        overlays=overlays_p5,
        pockets=pockets_p5,
        flaps=flaps_p5,
    )
    v2_p5 = replace(v2_p5, source_edges=build_source_edges(v2_p5))
    kin_p5 = replace(kin_with_f, v2=v2_p5)
    if recipe.enable_export_mask:
        from vesuvius_ct_synth.scan.native_render import build_export_mask_grid_native

        rho_bar = 250.0 if is_pancake else 255.0
        em_grid = build_export_mask_grid_native(kin_p5, rho_bar_um=rho_bar)
        v2_p5 = replace(v2_p5, export_mask=em_grid)
        kin_p5 = replace(kin_p5, v2=v2_p5)
    c_mu = _solve_mass_identity_c_mu(kin_p5)
    return replace(kin_p5, v2=replace(v2_p5, c_mu_scale=c_mu))
