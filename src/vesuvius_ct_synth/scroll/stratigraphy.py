"""Ordered 5-compartment wrap stratigraphy, mass conservation, cracks, and kollesis joins.

Maps inverted reference coordinates ``(lam, grad_lam, r_ref, phi_ref, z_ref)`` into:
- Shared neighbor slot boundaries ``b_{k+1/2} = k + 1/2 + beta_{k+1/2}(u, v)`` (``|beta| < 0.45``)
  partitioning space disjointly into half-open wrap slots ``[b_{k-1/2}, b_{k+1/2})``.
- Ordered 5 compartments per slot: ``lower_air | recto | delam | verso | upper_air`` with
  air closing first (``t_w = clamp(t0, t_min, (W_k - g_min) / 2)``) and mass-conserving
  attenuation density ``mu_ply = mu0 * (t0 / t_w)``.
- Periodic 4-ply *kollesis* sheet joins, finite fiber-aligned micro-cracks, and cavity plugs.

File map:
- Types & constants: StratigraphyEval frozen record and physical constants.
- Stateless sheet-space fields: C1 counter-based value noise on unwrapped ``(u, v)`` coordinates.
- Slot partition & compartments: shared boundary resolution and analytical slab geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import (
    FractureMateKind,
    OverlayKind,
    PocketKind,
)
from vesuvius_ct_synth.scroll.kinematics import (
    InverseDecodeResult,
    ScrollKinematics,
    inverse_decode_xyz,
    smooth_3d_field_f64,
)
from vesuvius_ct_synth.scroll.overlays import (
    eval_cavern_overlays_vec,
    eval_exterior_rind_occ,
    eval_tear_keep_frac_vec,
)
from vesuvius_ct_synth.scroll.spec import (
    MAX_SLOT_BETA,
    GeometryVersion,
    MorphologyFamily,
    PlyKind,
)
from vesuvius_ct_synth.scroll.stack_ops import (
    eval_shared_beta_grad_vec,
    eval_shared_beta_v5_grad_vec,
)
from vesuvius_ct_synth.scroll.v3_buckling import (
    eval_crack_zones_scalar,
    eval_hinge_shatter_scalar,
    eval_sheet_staircase_crack_scalar,
    eval_wrap_crumple_hinge_scalar,
    forward_lambda_chain_val_grad,
)
from vesuvius_ct_synth.scroll.v3_exterior import (
    eval_exterior_crust_occ_scalar,
    eval_flaps_scalar,
    eval_v3_strip_edge_eps_scalar,
)
from vesuvius_ct_synth.scroll.v5_folds import eval_v5_packet_warp_fwd_grad_vec
from vesuvius_ct_synth.scroll.v5_ribbons import (
    RibbonPointHit,
    V5RibbonGrid,
    eval_ribbon_dst_point_gt,
    eval_ribbon_src_cut_point,
)
from vesuvius_ct_synth.stateless_fields import (
    FieldChannel,
    counter_hash_u64,
    counter_normal_f64,
)

# === Types & constants ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12
_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_INV_2P20: Final[float] = 1.0 / float(1 << 20)
_PHASE_SALT_OFFSET: Final[int] = 7919
_BASE_MU_CHAR: Final[float] = 1.0
_HINGE_SLOPE_THRESH: Final[float] = 1.55
_LENS_CELL_UM: Final[float] = 2500.0
_LENS_JITTER: Final[float] = 0.25
_LENS_PROB_0814: Final[float] = 0.35
_LENS_PROB_0009B: Final[float] = 0.22


@dataclass(frozen=True, slots=True)
class StratigraphyEval:
    """Exact point-wise wrap ownership, material coordinates, compartments, and structural masks."""

    wrap_id: NDArray[np.int16]  # [0, n_turns) inside intact papyrus, -1 otherwise
    piece_id: NDArray[np.int32] | NDArray[np.int16]
    ply_kind: NDArray[np.int8]  # PlyKind values
    u_um: NDArray[np.float64]
    v_um: NDArray[np.float64]
    theta_rad: NDArray[np.float64]
    n_um: NDArray[np.float64]  # signed distance from sheet midplane (um)
    normal_zyx: NDArray[np.float64]  # (N, 3) unit normal along increasing wrap index in (z, y, x)
    sdf_um: NDArray[np.float64]  # negative inside paper solid, positive in air
    slot_width_um: NDArray[np.float64]
    s_slot_um: NDArray[np.float64]  # position inside [0, slot_width_um)
    w_air_lo_um: NDArray[np.float64]
    t_ply_um: NDArray[np.float64]
    w_delam_um: NDArray[np.float64]
    w_air_hi_um: NDArray[np.float64]
    mu_ply: NDArray[np.float64]  # mass-conserving papyrus attenuation
    crack_atten: NDArray[np.float64]  # smooth C1 crack + cross-wrap fissure attenuation in (0, 1]
    crack_mask: NDArray[np.bool_]
    delam_mask: NDArray[np.bool_]
    hinge_mask: NDArray[np.bool_]
    kollesis_mask: NDArray[np.bool_]
    hull_mask: NDArray[np.bool_]  # True inside export mask M(x)
    intact_material_mask: NDArray[np.bool_]  # True inside intact scroll body (0 <= k < N)
    # P5/P6 exact-GT overlay & tear metadata
    source_wrap_id: NDArray[np.int16]
    overlay_kind: NDArray[np.int8]
    overlay_id: NDArray[np.int16]
    free_end_dist_um: NDArray[np.float64]
    # V3 Upgrade B exact-GT hinge shatter & fracture-mate metadata (default None for legacy tests)
    hinge_broken_mask: NDArray[np.bool_] | None = None
    crack_zone_mask: NDArray[np.bool_] | None = None
    fracture_mate_kind: NDArray[np.int8] | None = None
    fracture_mate_event: NDArray[np.int32] | None = None
    fracture_mate_bank: NDArray[np.int8] | None = None


# === Stateless sheet-space fields ===


def _eval_bspline4_v_col(
    seed: int,
    channel: FieldChannel,
    iu: NDArray[np.int64],
    wrap_idx: NDArray[np.int64],
    sv_base: NDArray[np.float64],
    sub_salt: int,
) -> NDArray[np.float64]:
    """Evaluate a per-(u, wrap) phase-staggered C2 4-tap cubic B-spline along v (unit variance)."""
    zeros = np.zeros_like(iu)
    h_ph = counter_hash_u64(seed, channel, iu, zeros, wrap_idx, sub_salt + _PHASE_SALT_OFFSET)
    phase = (h_ph >> np.uint64(11)).astype(np.float64) * _INV_2P53
    sv = sv_base + phase
    iv = np.floor(sv).astype(np.int64)
    f = sv - iv.astype(np.float64)
    om = 1.0 - f
    b0 = (om * om * om) / 6.0
    b1 = (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0
    b2 = (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0
    b3 = (f * f * f) / 6.0
    norm = np.sqrt(b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3)
    c0 = counter_normal_f64(seed, channel, iu, iv - 1, wrap_idx, sub_salt)
    c1 = counter_normal_f64(seed, channel, iu, iv, wrap_idx, sub_salt)
    c2 = counter_normal_f64(seed, channel, iu, iv + 1, wrap_idx, sub_salt)
    c3 = counter_normal_f64(seed, channel, iu, iv + 2, wrap_idx, sub_salt)
    return (b0 * c0 + b1 * c1 + b2 * c2 + b3 * c3) / norm


def smooth_sheet_field_f64(
    seed: int,
    channel: FieldChannel,
    wrap_idx: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    *,
    cell_u_um: float,
    cell_v_um: float,
    sub_salt: int = 0,
) -> NDArray[np.float64]:
    """Evaluate a v-stationary C1(u)/C2(v) counter-based field on unwrapped ``(u, v)``.

    Examples:
        >>> w = np.array([3, 3], dtype=np.int64)
        >>> u = np.array([100.0, 100.0])
        >>> v = np.array([500.0, 500.0])
        >>> f = smooth_sheet_field_f64(
        ...     7, FieldChannel.SLOT_BOUNDARY, w, u, v, cell_u_um=1000.0, cell_v_um=1000.0
        ... )
        >>> abs(float(f[0] - f[1])) == 0.0
        True
    """
    su = u_um / cell_u_um
    sv_base = v_um / cell_v_um
    iu = np.floor(su).astype(np.int64)
    fu = su - iu.astype(np.float64)
    wu = fu * fu * (3.0 - 2.0 * fu)

    c0 = _eval_bspline4_v_col(seed, channel, iu, wrap_idx, sv_base, sub_salt)
    c1 = _eval_bspline4_v_col(seed, channel, iu + 1, wrap_idx, sv_base, sub_salt)
    nu = (1.0 - wu) * (1.0 - wu) + wu * wu
    return (c0 + wu * (c1 - c0)) / np.sqrt(nu)


def eval_shared_beta(
    seed: int,
    k_half: NDArray[np.int64],
    theta_ref: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Shared boundary displacement ``beta_{k+1/2}`` strictly inside ``(-0.45, 0.45)``."""
    # Key purely on continuous theta*1200 (7540 um/turn) so phi=0/2*pi seam is C-infinity smooth
    zeros_k = np.zeros_like(k_half)
    raw_c = smooth_sheet_field_f64(
        seed,
        FieldChannel.SLOT_BOUNDARY,
        zeros_k,
        theta_ref * 1200.0,
        z_um,
        cell_u_um=2400.0,
        cell_v_um=2800.0,
        sub_salt=1,
    )
    raw_f = smooth_sheet_field_f64(
        seed,
        FieldChannel.SLOT_BOUNDARY,
        zeros_k,
        theta_ref * 1200.0,
        z_um,
        cell_u_um=950.0,
        cell_v_um=1150.0,
        sub_salt=2,
    )
    beta = 0.42 * np.tanh(0.68 * raw_c + 0.38 * raw_f)
    assert float(np.max(np.abs(beta))) < MAX_SLOT_BETA if beta.size > 0 else True
    return beta


# === Slot partition & compartments ===


def _eval_beta_for_boundary(
    kin: ScrollKinematics,
    k_half: NDArray[np.int64],
    th_h: NDArray[np.float64],
    z_c: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate shared slot boundary ``(beta, db/dtheta, db/dz)`` (V5 arc-length vs V1-V4)."""
    if kin.recipe.geometry_version is GeometryVersion.V5:
        u_b = kin.spiral.arc_length_u(th_h)
        r_b, dr_dq = kin.spiral.r_of_q(th_h / _TWO_PI)
        du_dth = np.hypot(r_b, dr_dq / _TWO_PI)
        return eval_shared_beta_v5_grad_vec(kin.recipe.seed, u_b, du_dth, z_c)
    return eval_shared_beta_grad_vec(kin.recipe.seed, k_half, th_h, z_c)


def _resolve_slot_owner(
    kin: ScrollKinematics,
    lam: NDArray[np.float64],
    phi_ref: NDArray[np.float64],
    z_ref: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Assign each point to a unique disjoint half-open slot ``[b_{k-1/2}, b_{k+1/2})``."""
    k0 = np.rint(lam).astype(np.int64)
    # Use boundary angle theta = 2*pi*(k_half - 0.5) + phi for shared neighbor lookup
    th_lo = _TWO_PI * (k0.astype(np.float64) - 0.5) + phi_ref
    th_hi = _TWO_PI * (k0.astype(np.float64) + 0.5) + phi_ref
    beta_lo, _, _ = _eval_beta_for_boundary(kin, k0, th_lo, z_ref)
    beta_hi, _, _ = _eval_beta_for_boundary(kin, k0 + 1, th_hi, z_ref)
    b_lo = k0.astype(np.float64) - 0.5 + beta_lo
    b_hi = k0.astype(np.float64) + 0.5 + beta_hi

    go_lo = lam < b_lo
    go_hi = lam >= b_hi
    k_own = np.where(go_lo, k0 - 1, np.where(go_hi, k0 + 1, k0))

    own_lo = b_lo.copy()
    own_hi = b_hi.copy()
    if bool(np.any(go_lo)):
        idx = np.nonzero(go_lo)[0]
        kl = k_own[idx]
        th_ll = _TWO_PI * (kl.astype(np.float64) - 0.5) + phi_ref[idx]
        own_hi[idx] = b_lo[idx]
        b_ll, _, _ = _eval_beta_for_boundary(kin, kl, th_ll, z_ref[idx])
        own_lo[idx] = kl.astype(np.float64) - 0.5 + b_ll
    if bool(np.any(go_hi)):
        idx = np.nonzero(go_hi)[0]
        kh = k_own[idx]
        th_hh = _TWO_PI * (kh.astype(np.float64) + 0.5) + phi_ref[idx]
        own_lo[idx] = b_hi[idx]
        b_hh, _, _ = _eval_beta_for_boundary(kin, kh + 1, th_hh, z_ref[idx])
        own_hi[idx] = kh.astype(np.float64) + 0.5 + b_hh
    return k_own, own_lo, own_hi


def eval_lens_delam_um(
    seed: int,
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    *,
    is_pancake: bool,
) -> NDArray[np.float64]:
    """Discrete elliptic lens delamination opening ``w_delam_lens(u, v)`` (A2, exact 3x3)."""
    n_pts = u_um.size
    if n_pts == 0:
        return np.zeros(0, dtype=np.float64)
    prob = _LENS_PROB_0009B if is_pancake else _LENS_PROB_0814
    iu0 = np.floor(u_um / _LENS_CELL_UM).astype(np.int64)
    iv0 = np.floor(v_um / _LENS_CELL_UM).astype(np.int64)
    zeros = np.zeros(n_pts, dtype=np.int64)
    mask20 = np.uint64(0xFFFFF)
    w_max = np.zeros(n_pts, dtype=np.float64)
    for di in (-1, 0, 1):
        iu = iu0 + di
        for dj in (-1, 0, 1):
            iv = iv0 + dj
            h0 = counter_hash_u64(seed, FieldChannel.V3_LENS_DELAM, iu, iv, zeros, 1)
            u_ex = (h0 & mask20).astype(np.float64) * _INV_2P20
            active = u_ex < prob
            if not bool(np.any(active)):
                continue
            idx = np.nonzero(active)[0]
            h0a = h0[idx]
            h1a = counter_hash_u64(
                seed, FieldChannel.V3_LENS_DELAM, iu[idx], iv[idx], zeros[idx], 2
            )
            h2a = counter_hash_u64(
                seed, FieldChannel.V3_LENS_DELAM, iu[idx], iv[idx], zeros[idx], 3
            )
            uu = ((h0a >> np.uint64(20)) & mask20).astype(np.float64) * _INV_2P20
            uv = ((h0a >> np.uint64(40)) & mask20).astype(np.float64) * _INV_2P20
            ua = (h1a & mask20).astype(np.float64) * _INV_2P20
            ub = ((h1a >> np.uint64(20)) & mask20).astype(np.float64) * _INV_2P20
            uan = ((h1a >> np.uint64(40)) & mask20).astype(np.float64) * _INV_2P20
            ug = (h2a & mask20).astype(np.float64) * _INV_2P20
            up1 = ((h2a >> np.uint64(20)) & mask20).astype(np.float64) * _INV_2P20 * _TWO_PI
            up2 = ((h2a >> np.uint64(40)) & mask20).astype(np.float64) * _INV_2P20 * _TWO_PI
            uc = (
                iu[idx].astype(np.float64) + 0.5 + _LENS_JITTER * (2.0 * uu - 1.0)
            ) * _LENS_CELL_UM
            vc = (
                iv[idx].astype(np.float64) + 0.5 + _LENS_JITTER * (2.0 * uv - 1.0)
            ) * _LENS_CELL_UM
            a_ax = 500.0 + 1500.0 * ua
            b_ax = 300.0 + 700.0 * ub
            ang = math.pi * uan
            g_l = 15.0 + 45.0 * ug
            du = u_um[idx] - uc
            dv = v_um[idx] - vc
            ca = np.cos(ang)
            sa = np.sin(ang)
            dup = du * ca + dv * sa
            dvp = -du * sa + dv * ca
            # Organic ragged rim perturbation (breaks smooth L1 ovals)
            th_loc = np.arctan2(dvp / b_ax, dup / a_ax)
            rim_j = 1.0 + 0.18 * np.sin(3.0 * th_loc + up1) + 0.12 * np.cos(5.0 * th_loc + up2)
            rho2 = ((dup / a_ax) ** 2 + (dvp / b_ax) ** 2) / (rim_j * rim_j)
            w_d = np.where(rho2 < 1.0, g_l * np.sqrt(np.maximum(0.0, 1.0 - rho2)), 0.0)
            w_max[idx] = np.maximum(w_max[idx], w_d)
    return w_max


def _v5_crinkle_and_wrap_scale(
    *, is_v5: bool, is_pan: bool, u_wk: NDArray[np.float64]
) -> tuple[float, float, NDArray[np.float64]]:
    """Return ``(crinkle_cell_u, crinkle_cell_v, wrap_t)`` for sheet thickness and crinkle."""
    if is_v5 and not is_pan:
        return 760.0, 820.0, 0.62 + 0.78 * u_wk
    cell_u = 760.0 if is_v5 else 720.0
    cell_v = 820.0 if is_v5 else 960.0
    wrap_t = (0.85 + 0.30 * u_wk) if is_pan else (0.72 + 0.58 * u_wk)
    return cell_u, cell_v, wrap_t


def _eval_thick_mod(
    seed: int,
    zeros_k: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    f_thick: NDArray[np.float64],
    f_thick_hi: NDArray[np.float64],
    *,
    is_v5: bool,
    is_pan: bool,
) -> NDArray[np.float64]:
    """Evaluate multi-scale ply thickness modulation (including V5 0814 crinkle pinches)."""
    if is_v5 and not is_pan:
        f_t_mic = smooth_sheet_field_f64(
            seed, FieldChannel.SHEET_CRINKLE_SHARED, zeros_k, u_um, v_um,
            cell_u_um=780.0, cell_v_um=860.0, sub_salt=28,
        )
        return (1.0 + 0.20 * np.tanh(0.85 * f_thick) + 0.34 * np.tanh(1.00 * f_thick_hi)) * (
            0.86 + 0.48 * np.tanh(1.00 * f_t_mic)
        )
    return (
        1.0
        + (0.10 if is_pan else 0.15) * np.tanh(0.75 * f_thick)
        + (0.14 if is_pan else 0.32) * np.tanh(0.85 * f_thick_hi)
    )


def _eval_frac_lo(
    seed: int,
    zeros_k: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    f_pos: NDArray[np.float64],
    f_pos_crinkle: NDArray[np.float64],
    *,
    is_v5: bool,
    is_pan: bool,
) -> NDArray[np.float64]:
    """Evaluate per-wrap normal position fraction inside open slot air (V5 0814 micro-crinkle)."""
    if is_v5 and not is_pan:
        f_pm = smooth_sheet_field_f64(
            seed, FieldChannel.SHEET_CRINKLE_LOCAL, zeros_k, u_um, v_um,
            cell_u_um=780.0, cell_v_um=860.0, sub_salt=23,
        )
        ep = np.clip(0.55 * f_pos + 0.55 * f_pos_crinkle + 0.65 * np.tanh(1.15 * f_pm), -4.0, 4.0)
        return 0.04 + 0.92 / (1.0 + np.exp(-1.55 * ep))
    pos_raw = (
        (0.75 * f_pos + 0.60 * f_pos_crinkle) if is_v5 else (0.85 * f_pos + 0.95 * f_pos_crinkle)
    )
    pos_mix = np.clip(pos_raw, -4.0, 4.0)
    if is_v5:
        return 0.04 + 0.92 / (1.0 + np.exp(-1.65 * pos_mix))
    return 1.0 / (1.0 + np.exp(-2.0 * pos_mix))


def _eval_mass_ratio_and_mottle(
    *,
    is_v5: bool,
    is_pan: bool,
    t0: NDArray[np.float64],
    t_w: NDArray[np.float64],
    w_fuse: NDArray[np.float64],
    yr: NDArray[np.float64],
    rr: NDArray[np.float64],
    r_norm: NDArray[np.float64],
    f_thick: NDArray[np.float64],
    f_thick_hi: NDArray[np.float64],
    f_gran: NDArray[np.float64],
    f_por: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute mass-conserving thickness ratio and V5 fused-charcoal mottling factor."""
    t_ref_mass = (t0 + w_fuse * (t_w - t0)) if is_v5 else t0
    ratio_hi = (1.14 if is_pan else 1.06) if is_v5 else 1.18
    ratio_t = np.clip(t_ref_mass / np.maximum(t_w, 1.0), 0.84, ratio_hi)
    if not is_v5:
        return ratio_t, np.ones_like(t_w)
    if is_pan:
        sin_phi_b = yr / np.maximum(rr, 1.0)
        flat_wb = (sin_phi_b * sin_phi_b) ** 3
        u_bend = (1.0 - flat_wb) * np.clip((0.82 - r_norm) / 0.28, 0.0, 1.0)
        ratio_t = ratio_t + u_bend * (1.0 - ratio_t)
        wrap_keep = 1.0 - 0.85 * u_bend
        mottle = 1.0 + w_fuse * (
            wrap_keep * (0.09 * np.tanh(f_thick) + 0.08 * np.tanh(f_thick_hi))
            + 0.24 * np.tanh(0.95 * f_gran)
            + 0.14 * np.tanh(f_por)
        )
        return ratio_t, mottle
    mottle = 1.0 + w_fuse * (
        0.06 * np.tanh(f_thick)
        + 0.05 * np.tanh(f_thick_hi)
        + 0.08 * np.tanh(0.90 * f_gran)
    )
    return ratio_t, mottle


def partition_slot_compartments(
    kin: ScrollKinematics,
    k_own: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    w_slot: NDArray[np.float64],
    *,
    x_ref_um: NDArray[np.float64] | None = None,
    y_ref_um: NDArray[np.float64] | None = None,
    r_ref_um: NDArray[np.float64] | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.float64],
]:
    """Split ``W_k`` into ordered compartments, mass-conserved ``mu_ply``, and discrete lenses."""
    rec = kin.recipe
    seed = rec.seed
    is_pan = rec.family is MorphologyFamily.PANCAKE
    is_v5 = rec.geometry_version is GeometryVersion.V5
    xr = np.zeros_like(u_um) if x_ref_um is None else x_ref_um
    yr = np.zeros_like(u_um) if y_ref_um is None else y_ref_um
    rr = np.full_like(u_um, 0.5 * rec.r_outer_um) if r_ref_um is None else r_ref_um

    # Key on continuous u_um (k=0) so zero phi=0/2*pi seam exists anywhere on the spiral!
    zeros_k = np.zeros_like(k_own)
    f_thick = smooth_sheet_field_f64(
        seed,
        FieldChannel.SHEET_CRINKLE_SHARED,
        zeros_k,
        u_um,
        v_um,
        cell_u_um=2400.0 if is_v5 else 4500.0,
        cell_v_um=2000.0 if is_v5 else 2400.0,
    )
    f_pos = smooth_sheet_field_f64(
        seed,
        FieldChannel.SHEET_CRINKLE_LOCAL,
        zeros_k,
        u_um,
        v_um,
        cell_u_um=1800.0 if is_v5 else 4200.0,
        cell_v_um=1900.0 if is_v5 else 3800.0,
    )
    f_wrap = smooth_sheet_field_f64(
        seed,
        FieldChannel.SHEET_CRINKLE_SHARED,
        zeros_k,
        u_um,
        v_um,
        cell_u_um=14_000.0,
        cell_v_um=24_000.0,
        sub_salt=77,
    )
    u_wk = 0.5 + 0.5 * np.tanh(0.85 * f_wrap)
    cr_u, cr_v, wrap_t = _v5_crinkle_and_wrap_scale(is_v5=is_v5, is_pan=is_pan, u_wk=u_wk)
    f_pos_crinkle = smooth_sheet_field_f64(
        seed,
        FieldChannel.SHEET_CRINKLE_LOCAL,
        zeros_k,
        u_um,
        v_um,
        cell_u_um=cr_u,
        cell_v_um=cr_v,
        sub_salt=19,
    )
    # Keep f_comp strictly for ply thickness compaction t0 (no smooth density blotches!)
    f_comp = smooth_3d_field_f64(
        seed,
        FieldChannel.PLY_MATRIX,
        xr,
        yr,
        v_um,
        cell_xy_um=3600.0,
        cell_z_um=4800.0,
        sub_salt=41,
    )
    f_thick_hi = smooth_sheet_field_f64(
        seed,
        FieldChannel.SHEET_CRINKLE_SHARED,
        zeros_k,
        u_um,
        v_um,
        cell_u_um=600.0 if is_v5 else 650.0,
        cell_v_um=540.0 if is_v5 else 550.0,
        sub_salt=27,
    )
    comp_t = 1.0 + 0.14 * np.tanh(0.75 * f_comp)
    thick_mod = _eval_thick_mod(
        seed, zeros_k, u_um, v_um, f_thick, f_thick_hi, is_v5=is_v5, is_pan=is_pan
    )
    t0 = rec.ply_t0_um * wrap_t * thick_mod * comp_t
    u_mod = np.mod(u_um + float(seed % 97) * 1700.0, rec.kollesis_period_um)
    is_kol = (u_mod >= 0.0) & (u_mod < rec.kollesis_width_um)

    # Air closes first; strictly enforce 2 * t_eff <= w_slot so compartments sum to W_k to 1e-16
    r_norm = np.clip(rr / max(rec.r_outer_um, 1.0), 0.0, 1.2)
    safe_gap_base = np.minimum(rec.gap_min_um, 0.15 * w_slot)
    if is_v5 and is_pan:
        skin_u = np.clip((r_norm - 0.84) / 0.14, 0.0, 1.0)
        s_skin = skin_u * skin_u * (3.0 - 2.0 * skin_u)
        safe_gap = s_skin * safe_gap_base
    else:
        s_skin = np.ones_like(w_slot)
        safe_gap = safe_gap_base
    t_cap = np.maximum(0.5, 0.5 * (w_slot - safe_gap))
    t_floor = np.minimum(rec.ply_t_min_um, t_cap)
    t_w = np.clip(t0, t_floor, t_cap)
    w_fuse = np.zeros_like(w_slot)
    f_gran = np.zeros_like(w_slot)
    f_por = np.zeros_like(w_slot)
    if is_v5:
        f_gran = smooth_3d_field_f64(
            seed,
            FieldChannel.PLY_MATRIX,
            xr,
            yr,
            v_um,
            cell_xy_um=540.0 if is_pan else 720.0,
            cell_z_um=480.0 if is_pan else 720.0,
            sub_salt=43,
        )
        if is_pan:
            f_por = smooth_3d_field_f64(
                seed,
                FieldChannel.PLY_MATRIX,
                xr,
                yr,
                v_um,
                cell_xy_um=200.0,
                cell_z_um=180.0,
                sub_salt=47,
            )
            # 100% fused hairpin U-turn tips & inner core (zero C-hook rings!), patchy flat seams
            sin_phi = yr / np.maximum(rr, 1.0)
            flat_w = (sin_phi * sin_phi) ** 3
            r_tap = np.clip((r_norm - 0.24) / 0.28, 0.0, 1.0)
            u_op = np.clip(0.5 + 0.5 * np.tanh(1.45 * f_gran + 0.55 * f_comp - 0.35), 0.0, 1.0)
            open_pan = np.maximum(s_skin * flat_w, np.clip(flat_w * r_tap * u_op, 0.0, 1.0))
            w_fuse = 1.0 - 0.86 * open_pan
            g_mat = open_pan * (
                10.0 + 24.0 * (0.5 + 0.5 * np.tanh(0.9 * f_thick_hi + 0.55 * f_gran))
            )
            t_loose = np.clip(t_w * (0.88 + 0.12 * w_fuse), t_floor, t_cap)
        else:
            f_sig = np.clip(
                2.6 * (f_comp + 0.40 * f_gran + 0.55 * f_wrap + 0.05), -12.0, 12.0
            )
            w_fuse = (
                0.92
                * (1.0 / (1.0 + np.exp(-f_sig)))
                * np.clip((220.0 - w_slot) / 95.0, 0.0, 1.0)
            )
            g_mat = 2.5 + 7.5 * (0.5 + 0.5 * np.tanh(f_thick_hi))
            t_loose = np.clip(t_w * (0.82 + 0.18 * w_fuse), t_floor, t_cap)
        t_mat = np.maximum(t_loose, 0.5 * (w_slot - g_mat))
        t_w = np.clip(t_loose + w_fuse * (t_mat - t_loose), t_floor, t_cap)
    t_eff = np.where(is_kol, np.clip(1.38 * t_w, t_floor, t_cap), t_w)

    # A2 discrete elliptic lens delamination (+ V5 asymmetric sheet-following parting pockets)
    w_air = np.maximum(w_slot - 2.0 * t_eff, 0.0)
    w_lens = eval_lens_delam_um(seed, u_um, v_um, is_pancake=is_pan)
    if is_v5:
        if is_pan:
            f_sp_p = smooth_sheet_field_f64(
                seed, FieldChannel.SHEET_CRINKLE_LOCAL, zeros_k, u_um, v_um,
                cell_u_um=640.0, cell_v_um=520.0, sub_salt=29,
            )
            sin_phi_l = yr / np.maximum(rr, 1.0)
            flat_w_l = (sin_phi_l * sin_phi_l) ** 3
            env_p = np.maximum(s_skin * flat_w_l, 0.85 * flat_w_l)
            s_op_p = np.clip((w_air - 14.0) / 55.0, 0.0, 1.0) * flat_w_l
            w_lens = (
                w_lens * env_p * (1.0 - 0.80 * w_fuse)
                + (16.0 + 0.35 * w_air)
                * s_op_p
                * np.clip(np.tanh(1.5 * f_sp_p - 0.55), 0.0, 1.0)
            )
        else:
            w_lens = w_lens * (1.0 - 0.35 * w_fuse)
            f_sp = smooth_sheet_field_f64(
                seed, FieldChannel.SHEET_CRINKLE_LOCAL, zeros_k, u_um, v_um,
                cell_u_um=620.0, cell_v_um=640.0, sub_salt=29,
            )
            s_op = np.clip((w_air - 30.0) / 75.0, 0.0, 1.0)
            w_lens = w_lens + w_air * 0.64 * s_op * (0.5 + 0.5 * np.tanh(1.65 * f_sp))
    t_floor_dl = np.minimum(0.5 * t_floor, 0.25 * w_slot)
    w_delam = np.minimum(w_lens, np.maximum(0.0, w_slot - 2.0 * t_floor_dl))
    thin_need = np.maximum(0.0, w_delam - w_air)
    t_eff_new = t_eff - 0.5 * thin_need
    w_air_rem = np.maximum(w_slot - 2.0 * t_eff_new - w_delam, 0.0)

    frac_lo = _eval_frac_lo(
        seed, zeros_k, u_um, v_um, f_pos, f_pos_crinkle, is_v5=is_v5, is_pan=is_pan
    )
    w_air_lo = w_air_rem * frac_lo
    w_air_hi = w_air_rem - w_air_lo

    # Mass-conserving attenuation density + isotropic granular matted heterogeneity
    dl_cap = 1.12 if (is_v5 and not is_pan) else 1.8
    delam_mass = np.clip(t_eff / np.maximum(t_eff_new, 1.0), 1.0, dl_cap)
    fuse_w = np.clip((18.0 - w_air_rem) / 18.0, 0.0, 1.0)
    lig_c = 0.05 if (is_v5 and not is_pan) else (0.06 if is_pan else 0.16)
    lignin = 1.0 + lig_c * fuse_w * (0.65 + 0.35 * np.tanh(0.8 * f_comp))
    ratio_t, mottle = _eval_mass_ratio_and_mottle(
        is_v5=is_v5,
        is_pan=is_pan,
        t0=t0,
        t_w=t_w,
        w_fuse=w_fuse,
        yr=yr,
        rr=rr,
        r_norm=r_norm,
        f_thick=f_thick,
        f_thick_hi=f_thick_hi,
        f_gran=f_gran,
        f_por=f_por,
    )
    mu_ply = (
        (_BASE_MU_CHAR * kin.v2.c_mu_scale)
        * ratio_t
        * delam_mass
        * lignin
        * mottle
    )
    rad_grad = (1.12 - 0.20 * r_norm) if is_pan else (0.96 + 0.07 * r_norm)
    kol_gain = 1.04 if (is_v5 and is_pan) else 1.10
    mu_ply = np.where(is_kol, mu_ply * rad_grad * kol_gain, mu_ply * rad_grad)

    has_delam = w_delam > 12.0
    has_crack = np.zeros_like(has_delam)
    crack_atten = np.ones_like(mu_ply)
    return w_air_lo, t_eff_new, w_delam, w_air_hi, mu_ply, has_delam, has_crack, is_kol, crack_atten


def eval_internal_cleft_sdf_um(
    kin: ScrollKinematics,
    dec: InverseDecodeResult,
) -> NDArray[np.float64]:
    """Signed distance (um) to macroscopic folded internal air clefts (``< 0`` inside air void).

    Defined in deforming reference coordinates ``(r_ref, x_ref, y_ref, z_ref)`` so cavities
    bend, twist, and follow folded wrap packets cleanly across ``O1..O9`` with exact ground-truth
    coupling between ``evaluate_stratigraphy`` and the multi-scale CT renderer.

    Examples:
        >>> from vesuvius_ct_synth.scroll.builder import build_scroll_kinematics
        >>> from vesuvius_ct_synth.scroll.kinematics import (
        ...     forward_map_xyz, inverse_decode_xyz
        ... )
        >>> from vesuvius_ct_synth.scroll.spec import (
        ...     MorphologyFamily, sample_scroll_recipe
        ... )
        >>> rec = sample_scroll_recipe(MorphologyFamily.PANCAKE, 4)
        >>> kin = build_scroll_kinematics(rec)
        >>> xw, yw, zw = forward_map_xyz(
        ...     kin, np.array([5000.0]), np.array([0.4]), np.array([25000.0])
        ... )
        >>> float(eval_internal_cleft_sdf_um(kin, inverse_decode_xyz(kin, xw, yw, zw))[0]) > 0.0
        True
    """
    rec = kin.recipe
    n_pts = dec.lam.size
    if n_pts == 0:
        return np.full(n_pts, 1000.0, dtype=np.float64)
    seed = rec.seed
    x_ref = dec.r_ref_um * np.cos(dec.phi_ref_rad)
    y_ref = dec.r_ref_um * np.sin(dec.phi_ref_rad)
    zeros = np.zeros(n_pts, dtype=np.float64)
    if rec.family is MorphologyFamily.PANCAKE:
        # Thin sheet-following horizontal delamination seams inside pancake body
        f_rad_p = smooth_3d_field_f64(
            seed, FieldChannel.CRACK_STRENGTH, dec.r_ref_um, zeros, dec.z_ref_um,
            cell_xy_um=650.0, cell_z_um=3600.0, sub_salt=86,
        )
        f_ang_p = smooth_3d_field_f64(
            seed, FieldChannel.CRACK_STRENGTH, x_ref, y_ref, dec.z_ref_um,
            cell_xy_um=3200.0, cell_z_um=3600.0, sub_salt=87,
        )
        f_wl_p = smooth_3d_field_f64(
            seed, FieldChannel.CRACK_STRENGTH, x_ref, y_ref, dec.z_ref_um,
            cell_xy_um=480.0, cell_z_um=320.0, sub_salt=88,
        )
        r_keep_p = np.clip((0.80 - dec.r_ref_um / max(rec.r_outer_um, 1.0)) / 0.14, 0.0, 1.0)
        score_p = (0.55 * f_rad_p + 0.65 * f_ang_p + 0.30 * f_wl_p) * r_keep_p - 1.92
        return -score_p * 700.0
    f_rad = smooth_3d_field_f64(
        seed,
        FieldChannel.CRACK_STRENGTH,
        dec.r_ref_um,
        zeros,
        dec.z_ref_um,
        cell_xy_um=1050.0,
        cell_z_um=3800.0,
        sub_salt=86,
    )
    f_ang = smooth_3d_field_f64(
        seed,
        FieldChannel.CRACK_STRENGTH,
        x_ref,
        y_ref,
        dec.z_ref_um,
        cell_xy_um=2100.0,
        cell_z_um=3800.0,
        sub_salt=87,
    )
    f_wall = smooth_3d_field_f64(
        seed,
        FieldChannel.CRACK_STRENGTH,
        x_ref,
        y_ref,
        dec.z_ref_um,
        cell_xy_um=520.0,
        cell_z_um=260.0,
        sub_salt=88,
    )
    r_keep = np.clip((0.82 - dec.r_ref_um / max(rec.r_outer_um, 1.0)) / 0.14, 0.0, 1.0)
    score = (0.38 * f_rad + 0.78 * f_ang + 0.42 * f_wall) * r_keep - 1.68
    return -score * 900.0


def is_wrap_stripped_vec(
    seed: int,
    k_nb: NDArray[np.int64],
    u_nb: NDArray[np.float64],
    z_um: NDArray[np.float64],
    q_strip: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Deterministic D2 6-octave fBm ragged outer wrap stripping predicate (mirrors C99)."""
    n = k_nb.size
    out = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        eps_k = eval_v3_strip_edge_eps_scalar(
            seed, int(k_nb[i]), float(u_nb[i]), float(z_um[i])
        )
        out[i] = float(k_nb[i]) > (float(q_strip[i]) + eps_k)
    return out


def _eval_v2_slot_geometry(
    kin: ScrollKinematics,
    dec: InverseDecodeResult,
    k_own: NDArray[np.int64],
    b_lo: NDArray[np.float64],
    b_hi: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Return ``(d_pitch, w_slot, s_slot, normal_zyx)`` using A4 per-slot material normals."""
    rec = kin.recipe
    v2 = kin.v2
    v5 = kin.v5_stack
    has_v5_pw = v5 is not None and v5.enabled and v5.packet_warp.enabled
    has_chain = (
        (v2.s_block.kind.size > 0)
        or (v2.b_block.k_e.size > 0)
        or (v2.crumple.enabled and (v2.crumple.amp_b > 0.0 or v2.crumple.amp_b_c > 0.0))
        or has_v5_pw
    )
    if has_chain:
        th_lo = _TWO_PI * (k_own.astype(np.float64) - 0.5) + dec.phi_ref_rad
        th_hi = _TWO_PI * (k_own.astype(np.float64) + 0.5) + dec.phi_ref_rad
        _, db_lo_dp, db_lo_dz = _eval_beta_for_boundary(kin, k_own, th_lo, dec.z_c_um)
        _, db_hi_dp, db_hi_dz = _eval_beta_for_boundary(kin, k_own + 1, th_hi, dec.z_c_um)
        blo_w, dbl_dp, dbl_dz = (
            eval_v5_packet_warp_fwd_grad_vec(
                v5.packet_warp, rec.seed, b_lo, db_lo_dp, db_lo_dz, dec.phi_ref_rad, dec.z_c_um
            )
            if (has_v5_pw and v5 is not None)
            else (b_lo, db_lo_dp, db_lo_dz)
        )
        bhi_w, dbh_dp, dbh_dz = (
            eval_v5_packet_warp_fwd_grad_vec(
                v5.packet_warp, rec.seed, b_hi, db_hi_dp, db_hi_dz, dec.phi_ref_rad, dec.z_c_um
            )
            if (has_v5_pw and v5 is not None)
            else (b_hi, db_hi_dp, db_hi_dz)
        )
        lam_lo, ll_dp, ll_dz = forward_lambda_chain_val_grad(
            v2,
            rec.seed,
            blo_w,
            dbl_dp,
            dbl_dz,
            dec.phi_ref_rad,
            dec.z_c_um,
            right_limit=True,
        )
        lam_hi, lh_dp, lh_dz = forward_lambda_chain_val_grad(
            v2,
            rec.seed,
            bhi_w,
            dbh_dp,
            dbh_dz,
            dec.phi_ref_rad,
            dec.z_c_um,
            right_limit=False,
        )
        dm_dp = 0.5 * (ll_dp + lh_dp)
        dm_dz = 0.5 * (ll_dz + lh_dz)
        g_use = (
            dec.grad_lam_carrier_xyz
            - dm_dp[:, None] * dec.grad_phi_xyz
            - dm_dz[:, None] * dec.grad_z_c_xyz
        )
        g_norm = np.maximum(np.linalg.norm(g_use, axis=1), _EPS)
        d_pitch = 1.0 / g_norm
        w_slot = np.maximum((lam_hi - lam_lo) * d_pitch, 5.0)
        s_slot = np.clip((dec.lam_carrier - lam_lo) * d_pitch, 0.0, w_slot)
    else:
        g_use = dec.grad_lam_xyz
        g_norm = np.maximum(np.linalg.norm(g_use, axis=1), _EPS)
        d_pitch = 1.0 / g_norm
        w_slot = np.maximum((b_hi - b_lo) * d_pitch, rec.min_slot_width_um * 0.5)
        s_slot = np.clip((dec.lam - b_lo) * d_pitch, 0.0, w_slot)
    normal_zyx = np.stack(
        [g_use[:, 2] / g_norm, g_use[:, 1] / g_norm, g_use[:, 0] / g_norm], axis=1
    )
    return d_pitch, w_slot, s_slot, normal_zyx


def _apply_v3_crust_labels(
    kin: ScrollKinematics,
    dec: InverseDecodeResult,
    ply: NDArray[np.int8],
    ov_kind: NDArray[np.int8],
    hull_mask: NDArray[np.bool_],
) -> None:
    is_pan = kin.recipe.family is MorphologyFamily.PANCAKE
    if (not kin.v2.export_mask.enabled) or is_pan:
        return
    for i in np.nonzero(hull_mask)[0]:
        c_occ = eval_exterior_crust_occ_scalar(
            float(dec.d_from_mat_um[i]),
            float(dec.export_mask_sdf_um[i]),
            float(dec.ext_conc[i]),
            float(dec.ext_up_nz[i]),
            20.0,
            is_pancake=False,
        )
        if c_occ > 0.5:
            ply[i] = np.int8(PlyKind.POCKET_ASH)
            ov_kind[i] = np.int8(OverlayKind.CRUST)


def _apply_v3_exterior_labels(
    kin: ScrollKinematics,
    dec: InverseDecodeResult,
    *,
    ply: NDArray[np.int8],
    src_wrap: NDArray[np.int16],
    ov_kind: NDArray[np.int8],
    ov_id: NDArray[np.int16],
    hull_mask: NDArray[np.bool_],
    world_xyz: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None,
) -> None:
    """Stamp D1 organic exterior granular crusts and D2 hinged torn flaps in-place."""
    _apply_v3_crust_labels(kin, dec, ply, ov_kind, hull_mask)
    if world_xyz is None or kin.v2.flaps.thick_um.size == 0:
        return
    xw_f, yw_f, zw_f = world_xyz
    for i in np.nonzero(hull_mask)[0]:
        f_occ, fid, fwrap = eval_flaps_scalar(
            kin.v2.flaps, float(xw_f[i]), float(yw_f[i]), float(zw_f[i]), 16.0
        )
        if f_occ > 0.5:
            ply[i] = np.int8(PlyKind.FLAKE)
            ov_kind[i] = np.int8(OverlayKind.FLAP)
            ov_id[i] = np.int16(fid)
            src_wrap[i] = np.int16(fwrap)


def _nonempty_ribbon_grid_indices(
    grid: V5RibbonGrid,
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
    base_mask: NDArray[np.bool_],
) -> NDArray[np.intp]:
    """Return indices in ``base_mask`` whose ribbon grid cell holds >= 1 segment."""
    if grid.nx <= 0 or grid.ny <= 0 or grid.nz <= 0:
        return np.empty(0, dtype=np.intp)
    cand = np.nonzero(base_mask)[0]
    if cand.size == 0:
        return cand
    ox, oy, oz = float(grid.origin_xyz[0]), float(grid.origin_xyz[1]), float(grid.origin_xyz[2])
    inv = 1.0 / grid.cell_um
    ix = np.floor((xw[cand] - ox) * inv).astype(np.int64)
    iy = np.floor((yw[cand] - oy) * inv).astype(np.int64)
    iz = np.floor((zw[cand] - oz) * inv).astype(np.int64)
    in_b = (ix >= 0) & (ix < grid.nx) & (iy >= 0) & (iy < grid.ny) & (iz >= 0) & (iz < grid.nz)
    if not bool(np.any(in_b)):
        return np.empty(0, dtype=np.intp)
    cand = cand[in_b]
    cid = (iz[in_b] * grid.ny + iy[in_b]) * grid.nx + ix[in_b]
    nonempty = grid.cell_off[cid + 1] > grid.cell_off[cid]
    return cand[nonempty]


def _apply_v5_ribbon_src_cuts(
    kin: ScrollKinematics,
    k_own: NDArray[np.int64],
    n_um: NDArray[np.float64],
    intact_body: NDArray[np.bool_],
    ply: NDArray[np.int8],
    world_xyz: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None,
) -> NDArray[np.bool_]:
    """Vacate donor papyrus points peeled out into V5s 3D tetrahedral ribbons."""
    v5 = kin.v5_stack
    if world_xyz is None or v5 is None or not v5.enabled or v5.ribbons.n_segments == 0:
        return intact_body
    xw, yw, zw = world_xyz
    rib = v5.ribbons
    cand = _nonempty_ribbon_grid_indices(rib.src_grid, xw, yw, zw, intact_body)
    if cand.size == 0:
        return intact_body
    out_intact = intact_body.copy()
    for idx in cand:
        i = int(idx)
        pk = int(ply[i])
        if pk == int(PlyKind.RECTO_PLY):
            donor_ply = int(PlyKind.RECTO_PLY)
        elif pk == int(PlyKind.VERSO_PLY):
            donor_ply = int(PlyKind.VERSO_PLY)
        elif pk == int(PlyKind.KOLLESIS_GLUE):
            donor_ply = int(PlyKind.RECTO_PLY) if float(n_um[i]) < 0.0 else int(PlyKind.VERSO_PLY)
        else:
            continue
        if eval_ribbon_src_cut_point(
            rib, float(xw[i]), float(yw[i]), float(zw[i]), int(k_own[i]), donor_ply
        ):
            out_intact[i] = False
            ply[i] = np.int8(PlyKind.AIR_GAP)
    return out_intact


def _apply_v5_ribbon_dst_labels(
    kin: ScrollKinematics,
    *,
    ply: NDArray[np.int8],
    wrap_out: NDArray[np.int16],
    src_wrap: NDArray[np.int16],
    ov_kind: NDArray[np.int8],
    ov_id: NDArray[np.int16],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    n_um: NDArray[np.float64],
    normal_zyx: NDArray[np.float64],
    hull_mask: NDArray[np.bool_],
    world_xyz: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None,
) -> None:
    """Apply exact barycentric donor-mapped GT labels for V5s destination ribbons."""
    v5 = kin.v5_stack
    if world_xyz is None or v5 is None or not v5.enabled or v5.ribbons.n_segments == 0:
        return
    xw, yw, zw = world_xyz
    rib = v5.ribbons
    cand = _nonempty_ribbon_grid_indices(rib.dst_grid, xw, yw, zw, hull_mask)
    if cand.size == 0:
        return
    hits: list[tuple[int, RibbonPointHit]] = []
    for idx in cand:
        i = int(idx)
        h = eval_ribbon_dst_point_gt(rib, float(xw[i]), float(yw[i]), float(zw[i]))
        if h is not None:
            hits.append((i, h))
    if not hits:
        return
    px = np.array([h.pre_xyz[0] for _, h in hits], dtype=np.float64)
    py = np.array([h.pre_xyz[1] for _, h in hits], dtype=np.float64)
    pz = np.array([h.pre_xyz[2] for _, h in hits], dtype=np.float64)
    dec_d = inverse_decode_xyz(kin, px, py, pz)
    k_arr = np.array([h.src_wrap for _, h in hits], dtype=np.int64)
    th_lo = _TWO_PI * (k_arr.astype(np.float64) - 0.5) + dec_d.phi_ref_rad
    th_hi = _TWO_PI * (k_arr.astype(np.float64) + 0.5) + dec_d.phi_ref_rad
    b_lo_v, _, _ = _eval_beta_for_boundary(kin, k_arr, th_lo, dec_d.z_c_um)
    b_hi_v, _, _ = _eval_beta_for_boundary(kin, k_arr + 1, th_hi, dec_d.z_c_um)
    b_lo = k_arr.astype(np.float64) - 0.5 + b_lo_v
    b_hi = k_arr.astype(np.float64) + 0.5 + b_hi_v
    _, w_slot_d, s_slot_d, norm_d = _eval_v2_slot_geometry(kin, dec_d, k_arr, b_lo, b_hi)
    th_d = _TWO_PI * k_arr.astype(np.float64) + dec_d.phi_ref_rad
    u_d = kin.spiral.arc_length_u(th_d)
    v_d = dec_d.z_ref_um
    xr_d = dec_d.r_ref_um * np.cos(dec_d.phi_ref_rad)
    yr_d = dec_d.r_ref_um * np.sin(dec_d.phi_ref_rad)
    a_lo_d, t_p_d, w_dl_d, _, _, _, _, _, _ = partition_slot_compartments(
        kin, k_arr, u_d, v_d, w_slot_d, x_ref_um=xr_d, y_ref_um=yr_d, r_ref_um=dec_d.r_ref_um
    )
    n_d = s_slot_d - (a_lo_d + t_p_d + 0.5 * w_dl_d)
    for j, (i, h) in enumerate(hits):
        ply[i] = np.int8(PlyKind.FLAKE if h.detached else PlyKind.TONGUE)
        wrap_out[i] = np.int16(-1 if h.detached else h.src_wrap)
        src_wrap[i] = np.int16(h.src_wrap)
        ov_kind[i] = np.int8(OverlayKind.FLAKE if h.detached else OverlayKind.TONGUE)
        ov_id[i] = np.int16(min(h.strip_id, 32767))
        u_um[i] = float(u_d[j])
        v_um[i] = float(v_d[j])
        n_um[i] = float(n_d[j])
        nx_d, ny_d, nz_d = float(norm_d[j, 2]), float(norm_d[j, 1]), float(norm_d[j, 0])
        r0, r1, r2 = h.inv_jac_t
        tx = r0[0] * nx_d + r0[1] * ny_d + r0[2] * nz_d
        ty = r1[0] * nx_d + r1[1] * ny_d + r1[2] * nz_d
        tz = r2[0] * nx_d + r2[1] * ny_d + r2[2] * nz_d
        tn = math.sqrt(tx * tx + ty * ty + tz * tz)
        if tn > 1.0e-12:
            normal_zyx[i, 0] = tz / tn
            normal_zyx[i, 1] = ty / tn
            normal_zyx[i, 2] = tx / tn


def _apply_p5_labels(
    kin: ScrollKinematics,
    dec: InverseDecodeResult,
    *,
    ply: NDArray[np.int8],
    wrap_out: NDArray[np.int16],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    n_um: NDArray[np.float64],
    normal_zyx: NDArray[np.float64],
    hull_mask: NDArray[np.bool_],
    in_s_cavern: NDArray[np.bool_],
    in_core: NDArray[np.bool_],
    world_xyz: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None,
) -> tuple[NDArray[np.int16], NDArray[np.int8], NDArray[np.int16]]:
    """Apply P5 exact-GT overlay/breccia/pocket/rind labels in-place and return overlay IDs."""
    n_pts = ply.size
    v2 = kin.v2
    src_wrap = wrap_out.copy()
    ov_kind = np.zeros(n_pts, dtype=np.int8)
    ov_id = np.full(n_pts, -1, dtype=np.int16)
    valid_in = hull_mask & (dec.d_removed_um <= 0.0)

    # Breccia teardrop core plug & breccia-filled S-block caverns / connected B-voids
    if v2.overlays.breccia_enabled:
        core_b = in_core & valid_in
        ply[core_b] = np.int8(PlyKind.BRECCIA)
        ov_kind[core_b] = np.int8(OverlayKind.BRECCIA_GRAIN)
        n_s_ops = v2.s_block.cavern_fill_kind.size
        if n_s_ops > 0 and bool(np.any(in_s_cavern)):
            is_s_only = in_s_cavern & (~dec.in_b_void) & (dec.s_cavern_id < n_s_ops)
            cav_idx = np.clip(dec.s_cavern_id, 0, max(n_s_ops - 1, 0))
            is_b_cav = is_s_only & valid_in & (v2.s_block.cavern_fill_kind[cav_idx] == 1)
            ply[is_b_cav] = np.int8(PlyKind.BRECCIA)
            ov_kind[is_b_cav] = np.int8(OverlayKind.BRECCIA_GRAIN)
        if bool(np.any(dec.in_b_void)):
            is_b_conn = dec.in_b_void & valid_in & (dec.b_void_conn != 0)
            ply[is_b_conn] = np.int8(PlyKind.BRECCIA)
            ov_kind[is_b_conn] = np.int8(OverlayKind.BRECCIA_GRAIN)

    # Exterior up-facing ASH ledge crusts & enclosed MASKED_AIR alcoves
    in_ext_pk = hull_mask & (dec.d_pocket_um < 0.0) & (
        (dec.d_outside_um > 0.0) | (dec.d_removed_um > 0.0)
    )
    if bool(np.any(in_ext_pk)):
        is_ash = in_ext_pk & (dec.pocket_kind == int(PocketKind.ASH))
        is_ma = in_ext_pk & (dec.pocket_kind == int(PocketKind.MASKED_AIR))
        ply[is_ash] = np.int8(PlyKind.POCKET_ASH)
        ov_kind[is_ash] = np.int8(OverlayKind.BRECCIA_GRAIN)
        ply[is_ma] = np.int8(PlyKind.MASKED_AIR)

    # Partial bright exterior mineral rind inside the collar
    if v2.overlays.rind_enabled:
        _, is_r = eval_exterior_rind_occ(
            v2.overlays, kin.recipe.seed, dec.phi_ref_rad, dec.z_ref_um,
            dec.d_outside_um, dec.d_removed_um, 20.0,
        )
        r_hit = is_r & hull_mask & (~in_ext_pk)
        ply[r_hit] = np.int8(PlyKind.RIND)
        ov_kind[r_hit] = np.int8(OverlayKind.RIND)

    _apply_v3_exterior_labels(
        kin, dec, ply=ply, src_wrap=src_wrap, ov_kind=ov_kind, ov_id=ov_id,
        hull_mask=hull_mask, world_xyz=world_xyz,
    )

    # Certified cavern tongues, bridging webs & tumbled SO(3) flakes
    if world_xyz is not None and bool(np.any(in_s_cavern)):
        xw, yw, zw = world_xyz
        hit = eval_cavern_overlays_vec(v2.overlays, dec.s_cavern_id, xw, yw, zw, 10.0)
        got = (hit.hit_kind > 0) & valid_in
        if bool(np.any(got)):
            is_flk = got & (hit.hit_kind == int(OverlayKind.FLAKE))
            is_tng = got & (~is_flk)
            ply[is_tng] = np.int8(PlyKind.TONGUE)
            ply[is_flk] = np.int8(PlyKind.FLAKE)
            wrap_out[got] = hit.wrap_id[got]
            src_wrap[got] = hit.source_wrap_id[got]
            ov_kind[got] = hit.hit_kind[got]
            ov_id[got] = hit.hit_id[got]
            u_um[got] = hit.u_um[got]
            v_um[got] = hit.v_um[got]
            n_um[got] = hit.n_um[got]
            normal_zyx[got, 0] = hit.normal_xyz[got, 2]
            normal_zyx[got, 1] = hit.normal_xyz[got, 1]
            normal_zyx[got, 2] = hit.normal_xyz[got, 0]
    _apply_v5_ribbon_dst_labels(
        kin,
        ply=ply,
        wrap_out=wrap_out,
        src_wrap=src_wrap,
        ov_kind=ov_kind,
        ov_id=ov_id,
        u_um=u_um,
        v_um=v_um,
        n_um=n_um,
        normal_zyx=normal_zyx,
        hull_mask=hull_mask,
        world_xyz=world_xyz,
    )
    return src_wrap, ov_kind, ov_id


def _resolve_wrap_hinge_pt(
    kin: ScrollKinematics,
    dec: InverseDecodeResult,
    i: int,
    kw: int,
) -> tuple[int, float, float]:
    """Return strongest wrap-consistent ``(hinge_key, strain, s_tau_um)`` for point ``i``."""
    st_i = float(dec.hinge_strain[i])
    stau_i = float(dec.hinge_s_tau_um[i])
    hk_i = int(dec.hinge_key[i])
    cr_e, cr_s, _, _, cr_hk = eval_wrap_crumple_hinge_scalar(
        kin.v2.crumple, kin.recipe.seed, kw, float(dec.phi_ref_rad[i]), float(dec.z_c_um[i])
    )
    return (cr_hk, cr_e, cr_s) if cr_e > st_i else (hk_i, st_i, stau_i)


def _apply_v3_fracture_labels(
    kin: ScrollKinematics,
    dec: InverseDecodeResult,
    k_own: NDArray[np.int64],
    u_um: NDArray[np.float64],
    v_um: NDArray[np.float64],
    n_um: NDArray[np.float64],
    intact_body: NDArray[np.bool_],
    ply: NDArray[np.int8],
    wrap_out: NDArray[np.int16],
    world_xyz: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None,
) -> tuple[
    NDArray[np.int32],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.int8],
    NDArray[np.int32],
    NDArray[np.int8],
]:
    """Evaluate B5 hinge shatter & B6 natural fractures for ``piece_id`` & ``fracture_mate``."""
    n_pts = k_own.size
    piece_out = dec.piece_id.astype(np.int32).copy()
    hinge_brk = np.zeros(n_pts, dtype=np.bool_)
    cz_mask = np.zeros(n_pts, dtype=np.bool_)
    extra_crack = np.zeros(n_pts, dtype=np.bool_)
    mate_kind = np.zeros(n_pts, dtype=np.int8)
    mate_ev = np.full(n_pts, -1, dtype=np.int32)
    mate_bank = np.full(n_pts, -1, dtype=np.int8)
    seed = kin.recipe.seed
    eps0 = kin.v2.crumple.eps0_strain if kin.v2.crumple.enabled else 0.0
    is_pan = kin.recipe.family is MorphologyFamily.PANCAKE
    is_v5 = kin.recipe.geometry_version is GeometryVersion.V5
    has_cz = world_xyz is not None and kin.v2.crack_zones.aperture_um.size > 0
    for i in range(n_pts):
        if not bool(intact_body[i]):
            continue
        kw = int(k_own[i])
        is_v = float(n_um[i]) >= 0.0
        hk_i, st_i, stau_i = _resolve_wrap_hinge_pt(kin, dec, i, kw)
        _, brk, in_sc, stub_i, mb, ev_id = eval_hinge_shatter_scalar(
            seed, kw, hk_i, st_i, eps0, stau_i, 0.0, is_verso=is_v,
        )
        if brk:
            hinge_brk[i] = True
            mate_kind[i] = np.int8(FractureMateKind.HINGE_STUB)
            mate_ev[i] = np.int32(ev_id)
            mate_bank[i] = np.int8(mb)
            piece_out[i] = np.int32(
                ((int(piece_out[i]) & 0xFF) << 16) | ((kw & 0xFF) << 8) | (stub_i & 0xFF)
            )
            if in_sc:
                extra_crack[i] = True
                wrap_out[i] = np.int16(-1)
                ply[i] = np.int8(PlyKind.TORN_GAP)
        _, hit_st, _ = eval_sheet_staircase_crack_scalar(
            seed, kw, float(u_um[i]), float(v_um[i]), 0.0, 0.0, is_pancake=is_pan
        )
        if hit_st:
            extra_crack[i] = True
            wrap_out[i] = np.int16(-1)
            ply[i] = np.int8(PlyKind.TORN_GAP)
        if has_cz and world_xyz is not None:
            _, in_z, zid, _, _, zbank = eval_crack_zones_scalar(
                kin.v2.crack_zones, seed,
                float(world_xyz[0][i]), float(world_xyz[1][i]), float(world_xyz[2][i]),
                -1 if is_v5 else kw, 0.0,
            )
            if in_z:
                cz_mask[i] = True
                extra_crack[i] = True
                wrap_out[i] = np.int16(-1)
                ply[i] = np.int8(PlyKind.FRACTURE_CORRIDOR)
                mate_kind[i] = np.int8(FractureMateKind.CRACK_ZONE)
                mate_ev[i] = np.int32(zid)
                mate_bank[i] = np.int8(zbank)
    return piece_out, hinge_brk, cz_mask, extra_crack, mate_kind, mate_ev, mate_bank


def evaluate_stratigraphy(
    kin: ScrollKinematics,
    dec: InverseDecodeResult,
    *,
    world_xyz: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]] | None = None,
) -> StratigraphyEval:
    """Resolve disjoint wrap slots, ordered 5 compartments, and exact multi-scale labels.

    Examples:
        >>> from vesuvius_ct_synth.scroll.builder import build_scroll_kinematics
        >>> from vesuvius_ct_synth.scroll.kinematics import (
        ...     forward_map_xyz, inverse_decode_xyz
        ... )
        >>> from vesuvius_ct_synth.scroll.spec import (
        ...     MorphologyFamily, sample_scroll_recipe
        ... )
        >>> rec = sample_scroll_recipe(MorphologyFamily.CYLINDER, 5)
        >>> kin = build_scroll_kinematics(rec)
        >>> xw, yw, zw = forward_map_xyz(
        ...     kin, np.array([9000.0]), np.array([1.2]), np.array([90000.0])
        ... )
        >>> st = evaluate_stratigraphy(kin, inverse_decode_xyz(kin, xw, yw, zw))
        >>> int(st.wrap_id[0]) >= 0 and bool(st.hull_mask[0])
        True
    """
    rec = kin.recipe
    k_own, b_lo, b_hi = _resolve_slot_owner(kin, dec.lam, dec.phi_ref_rad, dec.z_c_um)
    theta = _TWO_PI * k_own.astype(np.float64) + dec.phi_ref_rad
    u_um = kin.spiral.arc_length_u(theta)
    v_um = dec.z_ref_um

    d_pitch, w_slot, s_slot, normal_zyx = _eval_v2_slot_geometry(kin, dec, k_own, b_lo, b_hi)

    x_ref = dec.r_ref_um * np.cos(dec.phi_ref_rad)
    y_ref = dec.r_ref_um * np.sin(dec.phi_ref_rad)
    w_air_lo, t_ply, w_delam, w_air_hi, mu_ply, has_delam, has_crack, is_kol, crack_atten = (
        partition_slot_compartments(
            kin,
            k_own,
            u_um,
            v_um,
            w_slot,
            x_ref_um=x_ref,
            y_ref_um=y_ref,
            r_ref_um=dec.r_ref_um,
        )
    )

    mid_slot = w_air_lo + t_ply + 0.5 * w_delam
    n_um = s_slot - mid_slot
    abs_n = np.abs(n_um)
    half_dl = 0.5 * w_delam
    outer_edge = t_ply + half_dl
    sdf_outer = abs_n - outer_edge
    sdf_inner = half_dl - abs_n
    sdf_um = np.where(w_delam > 1.0, np.maximum(sdf_outer, sdf_inner), sdf_outer)

    hull_mask = dec.export_mask_sdf_um <= 0.0
    in_cavity = dec.cavity_id >= 0
    in_s_cavern = dec.s_cavern_id >= 0
    has_s = kin.v2.s_block.kind.size > 0
    cleft_sdf = (
        np.full(dec.lam.size, 1000.0, dtype=np.float64)
        if has_s
        else eval_internal_cleft_sdf_um(kin, dec)
    )
    in_cleft = cleft_sdf < 0.0
    if kin.v2.stripping.enabled:
        stripped = is_wrap_stripped_vec(rec.seed, k_own, u_um, dec.z_ref_um, dec.q_strip)
        in_core = (dec.r_core_um > 1.0) & (dec.r_ref_um < dec.r_core_um)
        _, torn_gap, free_end_dist = eval_tear_keep_frac_vec(
            kin.v2.stripping,
            kin.spiral,
            k_own,
            dec.phi_ref_rad,
            v_um,
            np.full(dec.lam.size, 36.0, dtype=np.float64),
        )
    else:
        stripped = np.zeros(dec.lam.size, dtype=np.bool_)
        in_core = np.zeros(dec.lam.size, dtype=np.bool_)
        torn_gap = np.zeros(dec.lam.size, dtype=np.bool_)
        free_end_dist = np.full(dec.lam.size, 1.0e6, dtype=np.float64)

    in_valid_turns = (k_own >= 0) & (k_own < rec.n_turns)
    intact_body = (
        hull_mask
        & in_valid_turns
        & (dec.d_removed_um <= 0.0)
        & (~dec.in_fracture_gap)
        & (~in_cavity)
        & (~in_s_cavern)
        & (~in_cleft)
        & (~stripped)
        & (~torn_gap)
        & (~in_core)
    )
    is_air_void = (
        in_cleft | in_s_cavern | torn_gap | (in_cavity & (dec.cavity_kind == int(PlyKind.AIR_GAP)))
    )
    sdf_um = np.where(is_air_void, np.maximum(sdf_um, np.maximum(-cleft_sdf, 10.0)), sdf_um)

    ply = np.full(dec.lam.size, int(PlyKind.AIR_GAP), dtype=np.int8)
    in_recto = intact_body & (s_slot >= w_air_lo) & (s_slot < w_air_lo + t_ply) & (~has_crack)
    in_delam = (
        intact_body & (s_slot >= w_air_lo + t_ply) & (s_slot < w_air_lo + t_ply + w_delam)
    )
    in_verso = (
        intact_body
        & (s_slot >= w_air_lo + t_ply + w_delam)
        & (s_slot < w_air_lo + 2.0 * t_ply + w_delam)
        & (~has_crack)
    )
    ply[in_recto] = np.int8(PlyKind.RECTO_PLY)
    ply[in_delam] = np.int8(PlyKind.DELAM_GAP)
    ply[in_verso] = np.int8(PlyKind.VERSO_PLY)
    in_kol_glue = intact_body & is_kol & (abs_n < 6.0) & (~has_crack)
    ply[in_kol_glue] = np.int8(PlyKind.KOLLESIS_GLUE)
    ply[in_s_cavern & hull_mask & (dec.d_removed_um <= 0.0)] = np.int8(PlyKind.CAVERN)
    core_ply = (
        PlyKind.AIR_GAP
        if (rec.geometry_version is GeometryVersion.V5 and not kin.v2.overlays.breccia_enabled)
        else PlyKind.UMBILICUS_PLUG
    )
    ply[in_core & hull_mask & (dec.d_removed_um <= 0.0)] = np.int8(core_ply)
    ply[
        stripped & hull_mask & (dec.d_removed_um <= 0.0) & (~in_s_cavern) & (~in_core)
    ] = np.int8(PlyKind.STRIPPED)
    ply[
        torn_gap & hull_mask & (dec.d_removed_um <= 0.0) & (~stripped) & (~in_s_cavern) & (~in_core)
    ] = np.int8(PlyKind.TORN_GAP)
    ply[dec.in_fracture_gap & hull_mask] = np.int8(PlyKind.FRACTURE_CORRIDOR)
    ply[in_cavity & hull_mask & (dec.d_removed_um <= 0.0)] = dec.cavity_kind[
        in_cavity & hull_mask & (dec.d_removed_um <= 0.0)
    ]

    intact_body = _apply_v5_ribbon_src_cuts(kin, k_own, n_um, intact_body, ply, world_xyz)

    wrap_out = np.where(intact_body, k_own, -1).astype(np.int16)
    src_base = np.where(intact_body, k_own, -1).astype(np.int16)
    piece_out, hinge_brk, cz_mask, v3_crack, mate_kind, mate_ev, mate_bank = (
        _apply_v3_fracture_labels(
            kin, dec, k_own, u_um, v_um, n_um, intact_body, ply, wrap_out, world_xyz
        )
    )
    u_out = u_um.copy()
    v_out = v_um.copy()
    n_out = n_um.copy()
    norm_out = normal_zyx.copy()
    src_wrap, ov_kind, ov_id = _apply_p5_labels(
        kin, dec, ply=ply, wrap_out=wrap_out, u_um=u_out, v_um=v_out, n_um=n_out,
        normal_zyx=norm_out, hull_mask=hull_mask, in_s_cavern=in_s_cavern,
        in_core=in_core, world_xyz=world_xyz,
    )
    # Preserve donor source_wrap_id across B5/B6 cracks for read-only ink hooks!
    src_wrap = np.where(src_wrap >= 0, src_wrap, src_base).astype(np.int16)
    ply[~hull_mask] = np.int8(PlyKind.EXTERIOR_MASKED)

    pitch_ratio = rec.nominal_pitch_um / np.maximum(d_pitch, 1.0)
    hinge_mask = intact_body & (
        (pitch_ratio > _HINGE_SLOPE_THRESH) | dec.hairpin_mask | hinge_brk
    )
    return StratigraphyEval(
        wrap_id=wrap_out,
        piece_id=piece_out,
        ply_kind=ply,
        u_um=u_out,
        v_um=v_out,
        theta_rad=theta,
        n_um=n_out,
        normal_zyx=norm_out,
        sdf_um=sdf_um,
        slot_width_um=w_slot,
        s_slot_um=s_slot,
        w_air_lo_um=w_air_lo,
        t_ply_um=t_ply,
        w_delam_um=w_delam,
        w_air_hi_um=w_air_hi,
        mu_ply=mu_ply,
        crack_atten=crack_atten,
        crack_mask=intact_body & (has_crack | v3_crack),
        delam_mask=intact_body & has_delam,
        hinge_mask=hinge_mask,
        kollesis_mask=intact_body & is_kol,
        hull_mask=hull_mask,
        intact_material_mask=intact_body,
        source_wrap_id=src_wrap,
        overlay_kind=ov_kind,
        overlay_id=ov_id,
        free_end_dist_um=free_end_dist,
        hinge_broken_mask=hinge_brk,
        crack_zone_mask=cz_mask,
        fracture_mate_kind=mate_kind,
        fracture_mate_event=mate_ev,
        fracture_mate_bank=mate_bank,
    )
