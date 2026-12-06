"""Invertible physical operator stack (O1..O10), dual numbers, and perimeter-crowding solver.

Implements Decision A from the Round 2 consensus strictly in ``float64`` micrometres:
- Forward-mode 3-directional dual numbers (``Dual3``) propagating exact analytical gradients
  ``grad lambda`` and Jacobian determinants ``det J > 0`` through every operator.
- Reference open Archimedean spiral ribbon ``r_ref(q)`` with pre-tabulated arc length ``U(theta)``.
- Explicitly invertible operators ``O1`` (periodic arc-length), ``O2`` (radius/height twist),
  ``O3-O4`` (16-knot monotone Hermite polar radial crush under the +/-2% perimeter conservation
  law and crowding floor ``W_k >= 2 t_min + g_min``), ``O5`` (up to 12 directional affine-spline
  shears), ``O6`` (ellipsoidal cavity inclusions), ``O7`` (centerline snaking), ``O8-O9``
  (flattened-fracture open transverse breaks), and ``O10`` (broken-hull spall removal mask).

File map:
- Dual3 arithmetic: vectorized 3-directional forward-mode dual numbers in float64.
- Operator records: immutable parameter containers for O1..O10 and ScrollKinematics.
- B-spline & Hermite primitives: C2 periodic/clamped cubic B-splines and Fritsch-Carlson Hermite.
- Forward & inverse operators: exact bidirectional O1..O10 maps with Dual3 implicit derivatives.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import Dual3, V2DestructionStack, empty_v2_stack
from vesuvius_ct_synth.scroll.spec import MorphologyFamily, PlyKind, ScrollRecipe
from vesuvius_ct_synth.scroll.stack_ops import (
    eval_h_block_forward_val,
    eval_h_block_inverse_dual,
    eval_o1_prime_forward_val,
    eval_o1_prime_inverse_dual,
    eval_s_block_forward_val,
    eval_s_block_inverse_dual,
    eval_stripping_grids,
    eval_t_stage_decode_dual,
    eval_t_stage_ends,
    eval_t_stage_forward_val,
)
from vesuvius_ct_synth.scroll.v3_buckling import (
    eval_b_macro_forward_val,
    eval_b_macro_inverse_dual,
    eval_b_pkt_forward_val,
    eval_b_pkt_inverse_dual,
    eval_crumple_forward_val,
    eval_crumple_inverse_dual,
    merge_hinge_states,
)
from vesuvius_ct_synth.scroll.v3_exterior import (
    eval_export_mask_grid_vec,
    eval_v3_spall_fbm_scalar,
)
from vesuvius_ct_synth.scroll.v4_spec import V4ShardsStack
from vesuvius_ct_synth.scroll.v5_folds import (
    V5StackOp,
    eval_v5_bends_forward_val,
    eval_v5_bends_inverse_dual,
    eval_v5_ghss_forward_val,
    eval_v5_ghss_inverse_dual,
    eval_v5_packet_warp_fwd_val,
    eval_v5_packet_warp_inverse_dual,
    eval_v5_tears_forward_val,
    eval_v5_tears_inverse_dual,
)
from vesuvius_ct_synth.scroll.v5_kinks import (
    eval_v5_cutters_sdf_vec,
    eval_v5_kinks_forward_val,
    eval_v5_kinks_inverse_dual,
)
from vesuvius_ct_synth.scroll.world_ops import (
    eval_a_block_forward_val,
    eval_a_block_inverse_dual,
    eval_f_block_forward_val,
    eval_f_block_inverse_dual,
    eval_k_block_forward_val,
    eval_k_block_inverse_dual,
    eval_pockets_sdf_and_kind,
    eval_r_block_forward_val,
    eval_r_block_inverse_dual,
)
from vesuvius_ct_synth.stateless_fields import (
    FieldChannel,
    counter_hash_u64,
    counter_normal_f64,
)

# === Dual3 arithmetic ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12
_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_PHASE_SALT_OFFSET: Final[int] = 7919
_ARC_TABLE_SIZE: Final[int] = 4096
_NEWTON_STEPS: Final[int] = 12


def _eval_bspline4_z_col(
    seed: int,
    channel: FieldChannel,
    ix: NDArray[np.int64],
    iy: NDArray[np.int64],
    sz_base: NDArray[np.float64],
    sub_salt: int,
) -> NDArray[np.float64]:
    """Evaluate a per-column phase-staggered C2 4-tap cubic B-spline along Z (unit variance)."""
    zeros = np.zeros_like(ix)
    h_ph = counter_hash_u64(seed, channel, ix, iy, zeros, sub_salt + _PHASE_SALT_OFFSET)
    phase = (h_ph >> np.uint64(11)).astype(np.float64) * _INV_2P53
    sz = sz_base + phase
    iz = np.floor(sz).astype(np.int64)
    f = sz - iz.astype(np.float64)
    om = 1.0 - f
    b0 = (om * om * om) / 6.0
    b1 = (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0
    b2 = (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0
    b3 = (f * f * f) / 6.0
    norm = np.sqrt(b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3)
    c0 = counter_normal_f64(seed, channel, ix, iy, iz - 1, sub_salt)
    c1 = counter_normal_f64(seed, channel, ix, iy, iz, sub_salt)
    c2 = counter_normal_f64(seed, channel, ix, iy, iz + 1, sub_salt)
    c3 = counter_normal_f64(seed, channel, ix, iy, iz + 2, sub_salt)
    return (b0 * c0 + b1 * c1 + b2 * c2 + b3 * c3) / norm


def smooth_3d_field_f64(
    seed: int,
    channel: FieldChannel,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    *,
    cell_xy_um: float,
    cell_z_um: float,
    sub_salt: int = 0,
) -> NDArray[np.float64]:
    """Evaluate a Z-stationary C1(XY)/C2(Z) non-repeating 3D counter-based field in um."""
    sx = x_um / cell_xy_um
    sy = y_um / cell_xy_um
    sz_base = z_um / cell_z_um
    ix = np.floor(sx).astype(np.int64)
    iy = np.floor(sy).astype(np.int64)
    fx = sx - ix.astype(np.float64)
    fy = sy - iy.astype(np.float64)
    wx = fx * fx * (3.0 - 2.0 * fx)
    wy = fy * fy * (3.0 - 2.0 * fy)

    # Per-column staggered Z-phase + 4-tap cubic B-spline eliminates Z-slice lattice phase-beating
    c00 = _eval_bspline4_z_col(seed, channel, ix, iy, sz_base, sub_salt)
    c10 = _eval_bspline4_z_col(seed, channel, ix + 1, iy, sz_base, sub_salt)
    c01 = _eval_bspline4_z_col(seed, channel, ix, iy + 1, sz_base, sub_salt)
    c11 = _eval_bspline4_z_col(seed, channel, ix + 1, iy + 1, sz_base, sub_salt)

    x0 = c00 + wx * (c10 - c00)
    x1 = c01 + wx * (c11 - c01)
    nx = (1.0 - wx) * (1.0 - wx) + wx * wx
    ny = (1.0 - wy) * (1.0 - wy) + wy * wy
    return (x0 + wy * (x1 - x0)) / np.sqrt(nx * ny)


def _d_add(a: Dual3, b: Dual3) -> Dual3:
    return Dual3(val=a.val + b.val, grad=a.grad + b.grad)


def _d_sub(a: Dual3, b: Dual3) -> Dual3:
    return Dual3(val=a.val - b.val, grad=a.grad - b.grad)


def _d_mul(a: Dual3, b: Dual3) -> Dual3:
    return Dual3(
        val=a.val * b.val,
        grad=a.grad * b.val[:, None] + b.grad * a.val[:, None],
    )


def _d_scale(a: Dual3, s: float) -> Dual3:
    return Dual3(val=a.val * s, grad=a.grad * s)


def _d_exp(a: Dual3) -> Dual3:
    ev = np.exp(a.val)
    return Dual3(val=ev, grad=a.grad * ev[:, None])


def _d_hypot(a: Dual3, b: Dual3) -> Dual3:
    r = np.hypot(a.val, b.val)
    inv_r = 1.0 / np.maximum(r, _EPS)
    g = (a.val[:, None] * a.grad + b.val[:, None] * b.grad) * inv_r[:, None]
    return Dual3(val=r, grad=g)


def _d_atan2(y: Dual3, x: Dual3) -> Dual3:
    ang = np.mod(np.arctan2(y.val, x.val), _TWO_PI)
    r2 = np.maximum(x.val * x.val + y.val * y.val, _EPS * _EPS)
    g = (x.val[:, None] * y.grad - y.val[:, None] * x.grad) / r2[:, None]
    return Dual3(val=ang, grad=g)


# === Operator records ===


@dataclass(frozen=True, slots=True)
class SpiralRefLaw:
    """Strictly monotone reference radial map ``r_ref(q)`` and pre-tabulated arc length."""

    n_turns: int
    r_inner_um: float
    r_outer_um: float
    pitch_grad: float  # |pitch_grad| < 0.18
    arc_theta_max: float
    arc_u_table: NDArray[np.float64]  # shape (_ARC_TABLE_SIZE,)

    def r_of_q(self, q: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Evaluate ``r_ref(q)`` and strictly positive derivative ``dr/dq``."""
        span = self.r_outer_um - self.r_inner_um
        inv_n = 1.0 / float(self.n_turns)
        t = q * inv_n
        # Smooth strictly increasing radial pitch variation: f(t) = t + alpha * t * (1 - t) * (-0.5)
        # Derivative: 1 + alpha * (t - 0.5) >= 1 - 0.5*|alpha| > 0.90 for |alpha| <= 0.18
        alpha = self.pitch_grad
        f = t + 0.5 * alpha * t * (t - 1.0)
        df_dt = 1.0 + alpha * (t - 0.5)
        return self.r_inner_um + span * f, (span * inv_n) * df_dt

    def q_of_r(self, r: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Exact closed-form inverse ``q = r_ref^-1(r)`` and ``dq/dr`` (cancellation-free)."""
        span = self.r_outer_um - self.r_inner_um
        y = (r - self.r_inner_um) / span
        alpha = self.pitch_grad
        # Citardq form (2*y)/(b + sqrt(b^2 + 2*alpha*y)) avoids cancellation for small |alpha|
        b = 1.0 - 0.5 * alpha
        disc = np.maximum(b * b + 2.0 * alpha * y, 1.0e-12)
        sq = np.sqrt(disc)
        t = (2.0 * y) / (b + sq)
        dt_dy = 1.0 / sq
        n_f = float(self.n_turns)
        return t * n_f, (n_f / span) * dt_dy

    def arc_length_u(self, theta: NDArray[np.float64]) -> NDArray[np.float64]:
        """Lookup reference arc length ``U(theta)`` in micrometres via linear-cubic table."""
        t_clamped = np.clip(theta, 0.0, self.arc_theta_max)
        pos = (t_clamped / self.arc_theta_max) * float(_ARC_TABLE_SIZE - 1)
        idx = np.minimum(np.floor(pos).astype(np.int64), _ARC_TABLE_SIZE - 2)
        frac = pos - idx.astype(np.float64)
        u0 = self.arc_u_table[idx]
        u1 = self.arc_u_table[idx + 1]
        u = u0 + frac * (u1 - u0)
        # Linear extension outside [0, theta_max]
        over = np.maximum(0.0, theta - self.arc_theta_max)
        under = np.minimum(0.0, theta)
        return u + over * self.r_outer_um + under * self.r_inner_um


@dataclass(frozen=True, slots=True)
class ArcLengthOp:
    """O1: monotone periodic angular reparameterization ``psi(phi)``."""

    cos_coeffs: tuple[float, float, float, float]
    sin_coeffs: tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class TwistOp:
    """O2: radius- and height-dependent twist ``chi = psi + omega(r_ref, z)``."""

    c_lin: float
    c_rad_sin: float
    c_quad: float
    r_scale_um: float
    height_um: float


@dataclass(frozen=True, slots=True)
class RadialCrushOp:
    """O3-O4: 16-knot monotone Hermite radial crush with C2 cubic B-spline control grid."""

    r_knots_um: NDArray[np.float64]  # (16,)
    z_knots_um: NDArray[np.float64]  # (33,)
    log_scale_ctrl: NDArray[np.float64]  # (35, 96, 16) C-contiguous in radial knot axis
    dz_um: float
    height_um: float


@dataclass(frozen=True, slots=True)
class ShearBandsOp:
    """O5: up to 12 explicitly invertible directional affine-spline shear/stretch bands."""

    ex: NDArray[np.float64]  # (M,)
    ey: NDArray[np.float64]  # (M,)
    y_center: NDArray[np.float64]
    y_width: NDArray[np.float64]
    z_center: NDArray[np.float64]
    z_width: NDArray[np.float64]
    amp_a: NDArray[np.float64]
    amp_b: NDArray[np.float64]
    freq_y: NDArray[np.float64]
    phase_y: NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class CavityInclusionsOp:
    """O6: disjoint ellipsoidal cavity inclusions ``s' = s + c(1 - s)^2`` (0 < c < 0.5)."""

    centers_xyz: NDArray[np.float64]  # (K, 3)
    radii_xyz: NDArray[np.float64]  # (K, 3)
    strength_c: NDArray[np.float64]  # (K,)
    cavity_kinds: NDArray[np.int32]  # (K,)


@dataclass(frozen=True, slots=True)
class CenterlineOp:
    """O7: smooth C2 transverse axis snaking ``(cx(z), cy(z))`` in scanner coordinates."""

    ctrl_x_um: NDArray[np.float64]  # (35,)
    ctrl_y_um: NDArray[np.float64]  # (35,)
    dz_um: float
    height_um: float


@dataclass(frozen=True, slots=True)
class TransverseBreaksOp:
    """O8-O9: non-overlapping open transverse breaks with bounded tangential slip."""

    z0_um: NDArray[np.float64]  # (B,) sorted ascending
    tilt_xy: NDArray[np.float64]  # (B, 2)
    ripple_amp_um: NDArray[np.float64]  # (B,)
    ripple_kxy: NDArray[np.float64]  # (B, 2)
    ripple_phase: NDArray[np.float64]  # (B,)
    gap_base_um: NDArray[np.float64]  # (B,)
    gap_slope_xy: NDArray[np.float64]  # (B, 2)
    slip_angle_rad: NDArray[np.float64]  # (B,)
    slip_shift_xy_um: NDArray[np.float64]  # (B, 2)
    pivot_xy_um: NDArray[np.float64]  # (B, 2)


@dataclass(frozen=True, slots=True)
class HullRemovalOp:
    """O10: outer broken-hull spall chunks and rough end-cap removal CSG (signed distance)."""

    z_lo_base_um: float
    z_hi_base_um: float
    end_tilt_lo: tuple[float, float]
    end_tilt_hi: tuple[float, float]
    end_ripple_um: float
    spall_centers_xyz: NDArray[np.float64]  # (S, 3)
    spall_radii_xyz: NDArray[np.float64]  # (S, 3)
    air_collar_um: float
    enable_export_mask: bool


@dataclass(frozen=True, slots=True)
class ScrollKinematics:
    """Complete invertible O1..O10 kinematic operator stack for one scroll seed."""

    recipe: ScrollRecipe
    spiral: SpiralRefLaw
    o1_arc: ArcLengthOp
    o2_twist: TwistOp
    o3_crush: RadialCrushOp
    o5_shear: ShearBandsOp
    o6_cavities: CavityInclusionsOp
    o7_axis: CenterlineOp
    o8_breaks: TransverseBreaksOp
    o10_hull: HullRemovalOp
    max_perimeter_rel_error: float
    min_slot_width_um: float
    crowding_damped_knots: int
    banked_fold_budget_um: float
    v2: V2DestructionStack = field(default_factory=empty_v2_stack)
    v4_shards: V4ShardsStack | None = None
    v5_stack: V5StackOp | None = None

    def nbytes(self) -> int:
        """Exact byte size of all array state held in memory."""
        arrays: tuple[NDArray[np.float64] | NDArray[np.int32], ...] = (
            self.spiral.arc_u_table,
            self.o3_crush.r_knots_um,
            self.o3_crush.z_knots_um,
            self.o3_crush.log_scale_ctrl,
            self.o5_shear.ex,
            self.o5_shear.ey,
            self.o5_shear.y_center,
            self.o5_shear.y_width,
            self.o5_shear.z_center,
            self.o5_shear.z_width,
            self.o5_shear.amp_a,
            self.o5_shear.amp_b,
            self.o5_shear.freq_y,
            self.o5_shear.phase_y,
            self.o6_cavities.centers_xyz,
            self.o6_cavities.radii_xyz,
            self.o6_cavities.strength_c,
            self.o6_cavities.cavity_kinds,
            self.o7_axis.ctrl_x_um,
            self.o7_axis.ctrl_y_um,
            self.o8_breaks.z0_um,
            self.o8_breaks.tilt_xy,
            self.o8_breaks.ripple_amp_um,
            self.o8_breaks.ripple_kxy,
            self.o8_breaks.ripple_phase,
            self.o8_breaks.gap_base_um,
            self.o8_breaks.gap_slope_xy,
            self.o8_breaks.slip_angle_rad,
            self.o8_breaks.slip_shift_xy_um,
            self.o8_breaks.pivot_xy_um,
            self.o10_hull.spall_centers_xyz,
            self.o10_hull.spall_radii_xyz,
        )
        v4_b = self.v4_shards.nbytes() if self.v4_shards is not None else 0
        v5_b = self.v5_stack.nbytes() if self.v5_stack is not None else 0
        return sum(int(a.nbytes) for a in arrays) + self.v2.nbytes() + v4_b + v5_b


@dataclass(frozen=True, slots=True)
class InverseDecodeResult:
    """Exact inverted reference coordinates, analytical Jacobians, and structural flags."""

    r_ref_um: NDArray[np.float64]
    phi_ref_rad: NDArray[np.float64]
    z_ref_um: NDArray[np.float64]
    lam: NDArray[np.float64]
    grad_lam_xyz: NDArray[np.float64]  # (N, 3) in (x, y, z) um^-1
    grad_r_ref_xyz: NDArray[np.float64]  # (N, 3) dimensionless
    grad_phi_xyz: NDArray[np.float64]  # (N, 3) rad / um
    grad_z_ref_xyz: NDArray[np.float64]  # (N, 3) dimensionless
    det_j_inv: NDArray[np.float64]  # det(dX_ref / dx_world) > 0
    piece_id: NDArray[np.int32]
    in_fracture_gap: NDArray[np.bool_]
    cavity_id: NDArray[np.int16]  # -1 if none, else inclusion index
    cavity_kind: NDArray[np.int8]
    d_removed_um: NDArray[np.float64]  # > 0 inside O10 spall/end-cap cut
    d_outside_um: NDArray[np.float64]  # signed distance outside intact scroll hull (um)
    export_mask_sdf_um: NDArray[np.float64]  # <= 0 inside export mask M(x)
    # V2 exact-GT fields (populated identically for V1 with neutral defaults)
    lam_carrier: NDArray[np.float64]
    grad_lam_carrier_xyz: NDArray[np.float64]  # (N, 3) carrier normal before S-block^-1
    s_cavern_id: NDArray[np.int32]  # -1 if none, else S-block cavern index
    s_cavern_floor_wrap: NDArray[np.int32]
    s_cavern_roof_wrap: NDArray[np.int32]
    s_cavern_xi: NDArray[np.float64]
    kink_mask: NDArray[np.bool_]
    hairpin_mask: NDArray[np.bool_]
    in_anvil: NDArray[np.bool_]
    fault_side_mask: NDArray[np.uint16]
    fault_cover_mask: NDArray[np.uint16]
    fault_dist_um: NDArray[np.float64]
    fault_slip_um: NDArray[np.float64]
    q_strip: NDArray[np.float64]
    r_core_um: NDArray[np.float64]
    z_c_um: NDArray[np.float64]
    grad_z_c_xyz: NDArray[np.float64]  # (N, 3) carrier axial gradient for A4 slot normals
    kunit_band_mask: NDArray[np.uint16]
    kunit_side_mask: NDArray[np.uint16]
    d_pocket_um: NDArray[np.float64]
    pocket_id: NDArray[np.int16]
    pocket_kind: NDArray[np.int8]
    pocket_ash_scale: NDArray[np.float64]
    # V3 Upgrade B fields (B-voids, B-folds, and strongest analytical hinge state)
    in_b_void: NDArray[np.bool_]
    b_void_conn: NDArray[np.int32]
    b_void_width_lam: NDArray[np.float64]
    in_b_fold: NDArray[np.bool_]
    hinge_strain: NDArray[np.float64]
    hinge_s_tau_um: NDArray[np.float64]
    hinge_grad_s_xyz: NDArray[np.float64]
    hinge_key: NDArray[np.int64]
    # V3 Upgrade D1 exact 3D ball-dilated export mask gradient & crust metadata
    export_grad_xyz: NDArray[np.float64]
    d_from_mat_um: NDArray[np.float64]
    ext_conc: NDArray[np.float64]
    ext_up_nz: NDArray[np.float64]
    # V5c undercut cutter SDF & tear bank distance (None on V1..V4)
    v5_cut_sdf_um: NDArray[np.float64] | None = None
    v5_tear_dist_um: NDArray[np.float64] | None = None


# === B-spline & Hermite primitives ===


def _bspline3_weights(t: NDArray[np.float64]) -> tuple[
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
]:
    omt = 1.0 - t
    t2 = t * t
    t3 = t2 * t
    w0 = (omt * omt * omt) / 6.0
    w1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
    w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
    w3 = t3 / 6.0
    dw0 = -0.5 * omt * omt
    dw1 = 1.5 * t2 - 2.0 * t
    dw2 = -1.5 * t2 + t + 0.5
    dw3 = 0.5 * t2
    return (w0, w1, w2, w3), (dw0, dw1, dw2, dw3)


def eval_bspline_1d(
    ctrl: NDArray[np.float64],
    z_um: NDArray[np.float64],
    dz_um: float,
    height_um: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate clamped uniform cubic B-spline ``f(z)`` and ``df/dz``."""
    n_int = ctrl.shape[0] - 3
    s = np.clip(z_um / dz_um, 0.0, float(n_int) - 1.0e-12)
    i0 = np.floor(s).astype(np.int64)
    t = s - i0.astype(np.float64)
    (w0, w1, w2, w3), (dw0, dw1, dw2, dw3) = _bspline3_weights(t)
    val = (
        w0 * ctrl[i0]
        + w1 * ctrl[i0 + 1]
        + w2 * ctrl[i0 + 2]
        + w3 * ctrl[i0 + 3]
    )
    dv_dz = (
        dw0 * ctrl[i0]
        + dw1 * ctrl[i0 + 1]
        + dw2 * ctrl[i0 + 2]
        + dw3 * ctrl[i0 + 3]
    ) / dz_um
    # Zero derivative cleanly outside [0, height_um]
    in_dom = (z_um >= 0.0) & (z_um <= height_um)
    return val, np.where(in_dom, dv_dz, 0.0)


def eval_crush_u_grid(
    crush: RadialCrushOp,
    chi_rad: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate ``u(chi, z)`` and exact ``(du/dchi, du/dz)`` for all 16 radial knots."""
    ctrl = crush.log_scale_ctrl  # (Kz+2, Nc, Kr)
    n_z_int = ctrl.shape[0] - 3
    n_c = ctrl.shape[1]
    sz = np.clip(z_um / crush.dz_um, 0.0, float(n_z_int) - 1.0e-12)
    iz = np.floor(sz).astype(np.int64)
    tz = sz - iz.astype(np.float64)
    wz, dwz = _bspline3_weights(tz)

    sc = (np.mod(chi_rad, _TWO_PI) / _TWO_PI) * float(n_c)
    ic = np.floor(sc).astype(np.int64)
    tc = sc - ic.astype(np.float64)
    wc, dwc = _bspline3_weights(tc)
    ic_idx = tuple(np.mod(ic + off, n_c) for off in (-1, 0, 1, 2))

    # Separable evaluation: first contract along chi for each of 4 z taps
    n_pts = chi_rad.size
    k_r = ctrl.shape[2]
    val = np.zeros((n_pts, k_r), dtype=np.float64)
    du_dc = np.zeros((n_pts, k_r), dtype=np.float64)
    du_dz = np.zeros((n_pts, k_r), dtype=np.float64)
    for az in range(4):
        za = iz + az
        row_v = np.zeros((n_pts, k_r), dtype=np.float64)
        row_dc = np.zeros((n_pts, k_r), dtype=np.float64)
        for ac in range(4):
            c_slice = ctrl[za, ic_idx[ac]]
            row_v += wc[ac][:, None] * c_slice
            row_dc += dwc[ac][:, None] * c_slice
        val += wz[az][:, None] * row_v
        du_dc += wz[az][:, None] * row_dc
        du_dz += dwz[az][:, None] * row_v

    scale_c = float(n_c) / _TWO_PI
    in_z = (z_um >= 0.0) & (z_um <= crush.height_um)
    du_dz = np.where(in_z[:, None], du_dz / crush.dz_um, 0.0)
    return val, du_dc * scale_c, du_dz


def _knots_and_slopes(
    r_knots: NDArray[np.float64],
    u: NDArray[np.float64],
    du_dc: NDArray[np.float64],
    du_dz: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Compute monotone knot positions ``g``, slopes ``d``, and their ``(chi, z)`` derivatives."""
    hr = np.empty_like(r_knots)
    hr[0] = r_knots[0]
    hr[1:] = np.diff(r_knots)
    exp_u = np.exp(u)  # (N, 16) > 0 everywhere
    inc = exp_u * hr[None, :]
    g = np.cumsum(inc, axis=1)
    dg_dc = np.cumsum(inc * du_dc, axis=1)
    dg_dz = np.cumsum(inc * du_dz, axis=1)

    # Interval secants m_j = exp(u_j) for j=1..15 (exact because inc_j = hr_j * exp(u_j))
    m = exp_u[:, 1:]  # (N, 15)
    dm_dc = m * du_dc[:, 1:]
    dm_dz = m * du_dz[:, 1:]

    # Smooth harmonic-mean Fritsch-Carlson slopes: strictly in (0, 2*min(m_L, m_R)]
    k_r = r_knots.size
    d = np.empty_like(g)
    dd_dc = np.empty_like(g)
    dd_dz = np.empty_like(g)
    d[:, 0] = m[:, 0]
    dd_dc[:, 0] = dm_dc[:, 0]
    dd_dz[:, 0] = dm_dz[:, 0]
    d[:, k_r - 1] = m[:, -1]
    dd_dc[:, k_r - 1] = dm_dc[:, -1]
    dd_dz[:, k_r - 1] = dm_dz[:, -1]

    m_l = m[:, :-1]
    m_r = m[:, 1:]
    s_lr = m_l + m_r
    inv_s2 = 2.0 / (s_lr * s_lr)
    d[:, 1:-1] = (2.0 * m_l * m_r) / s_lr
    dd_dc[:, 1:-1] = inv_s2 * (m_r * m_r * dm_dc[:, :-1] + m_l * m_l * dm_dc[:, 1:])
    dd_dz[:, 1:-1] = inv_s2 * (m_r * m_r * dm_dz[:, :-1] + m_l * m_l * dm_dz[:, 1:])
    return g, dg_dc, dg_dz, d, dd_dc, dd_dz


def _hermite_eval(
    s: NDArray[np.float64],
    g0: NDArray[np.float64],
    g1: NDArray[np.float64],
    d0: NDArray[np.float64],
    d1: NDArray[np.float64],
    h: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate cubic Hermite value and derivative w.r.t. ``s in [0, 1]``."""
    s2 = s * s
    s3 = s2 * s
    h00 = 2.0 * s3 - 3.0 * s2 + 1.0
    h10 = s3 - 2.0 * s2 + s
    h01 = -2.0 * s3 + 3.0 * s2
    h11 = s3 - s2
    val = h00 * g0 + h10 * h * d0 + h01 * g1 + h11 * h * d1
    dh00 = 6.0 * s2 - 6.0 * s
    dh10 = 3.0 * s2 - 4.0 * s + 1.0
    dh01 = -6.0 * s2 + 6.0 * s
    dh11 = 3.0 * s2 - 2.0 * s
    dval_ds = dh00 * g0 + dh10 * h * d0 + dh01 * g1 + dh11 * h * d1
    return val, dval_ds


# === Forward & inverse operators ===


def _o1_forward_val(op: ArcLengthOp, phi: NDArray[np.float64]) -> NDArray[np.float64]:
    psi = phi.copy()
    for m_idx in range(4):
        m = float(m_idx + 1)
        psi += op.sin_coeffs[m_idx] * np.sin(m * phi) + op.cos_coeffs[m_idx] * np.cos(m * phi)
    return psi


def _o1_inverse_dual(op: ArcLengthOp, psi: Dual3) -> Dual3:
    phi = psi.val.copy()
    for _ in range(_NEWTON_STEPS):
        f = phi - psi.val
        df = np.ones_like(phi)
        for m_idx in range(4):
            m = float(m_idx + 1)
            a, b = op.sin_coeffs[m_idx], op.cos_coeffs[m_idx]
            f += a * np.sin(m * phi) + b * np.cos(m * phi)
            df += m * (a * np.cos(m * phi) - b * np.sin(m * phi))
        phi -= f / df
    df_final = np.ones_like(phi)
    for m_idx in range(4):
        m = float(m_idx + 1)
        a, b = op.sin_coeffs[m_idx], op.cos_coeffs[m_idx]
        df_final += m * (a * np.cos(m * phi) - b * np.sin(m * phi))
    return Dual3(val=np.mod(phi, _TWO_PI), grad=psi.grad / df_final[:, None])


def _o2_omega(
    op: TwistOp,
    r_ref: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    rn = r_ref / op.r_scale_um
    zn = z_um / op.height_um
    sin_pz = np.sin(math.pi * zn)
    cos_pz = np.cos(math.pi * zn)
    om = op.c_lin * (zn - 0.5) + op.c_rad_sin * rn * sin_pz + op.c_quad * (rn * rn) * (zn - 0.5)
    dom_dr = (op.c_rad_sin * sin_pz + 2.0 * op.c_quad * rn * (zn - 0.5)) / op.r_scale_um
    dom_dz = (
        op.c_lin + op.c_rad_sin * rn * math.pi * cos_pz + op.c_quad * rn * rn
    ) / op.height_um
    return om, dom_dr, dom_dz


def _o3_forward_val(
    crush: RadialCrushOp,
    r_ref: NDArray[np.float64],
    chi_rad: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> NDArray[np.float64]:
    u, du_dc, du_dz = eval_crush_u_grid(crush, chi_rad, z_um)
    g, _, _, d, _, _ = _knots_and_slopes(crush.r_knots_um, u, du_dc, du_dz)
    rk = crush.r_knots_um
    k_last = rk.size - 1
    out = np.empty_like(r_ref)

    in_core = r_ref <= rk[0]
    out_rim = r_ref >= rk[k_last]
    mid = (~in_core) & (~out_rim)

    if bool(np.any(in_core)):
        out[in_core] = r_ref[in_core] * (g[in_core, 0] / rk[0])
    if bool(np.any(out_rim)):
        out[out_rim] = g[out_rim, k_last] + (r_ref[out_rim] - rk[k_last]) * d[out_rim, k_last]
    if bool(np.any(mid)):
        idx_m = np.nonzero(mid)[0]
        rm = r_ref[idx_m]
        j = np.clip(np.searchsorted(rk, rm, side="right") - 1, 0, k_last - 1)
        h = rk[j + 1] - rk[j]
        s = (rm - rk[j]) / h
        val, _ = _hermite_eval(s, g[idx_m, j], g[idx_m, j + 1], d[idx_m, j], d[idx_m, j + 1], h)
        out[idx_m] = val
    return out


def _o3_bracket_radial(g: NDArray[np.float64], r_world: NDArray[np.float64]) -> NDArray[np.int64]:
    """Vectorized 4-step binary search finding ``j`` with ``g[:, j] <= r_world < g[:, j+1]``."""
    lo = np.zeros(r_world.size, dtype=np.int64)
    hi = np.full(r_world.size, g.shape[1] - 2, dtype=np.int64)
    row = np.arange(r_world.size, dtype=np.int64)
    for _ in range(4):
        mid = (lo + hi + 1) >> 1
        go_right = r_world >= g[row, mid]
        lo = np.where(go_right, mid, lo)
        hi = np.where(go_right, hi, np.maximum(lo, mid - 1))
    return lo


def _o3_inverse_dual(crush: RadialCrushOp, r_w: Dual3, chi: Dual3, z: Dual3) -> Dual3:
    """Invert monotone 16-knot Hermite radial crush with exact implicit-function Dual3 gradient."""
    u, du_dc, du_dz = eval_crush_u_grid(crush, chi.val, z.val)
    g, dg_dc, dg_dz, d, dd_dc, dd_dz = _knots_and_slopes(crush.r_knots_um, u, du_dc, du_dz)
    rk = crush.r_knots_um
    k_last = rk.size - 1
    n_pts = r_w.val.size

    r_ref = np.empty(n_pts, dtype=np.float64)
    dr_dw = np.empty(n_pts, dtype=np.float64)
    dg_c_tot = np.empty(n_pts, dtype=np.float64)
    dg_z_tot = np.empty(n_pts, dtype=np.float64)

    in_core = r_w.val <= g[:, 0]
    out_rim = r_w.val >= g[:, k_last]
    mid = (~in_core) & (~out_rim)

    if bool(np.any(in_core)):
        r_ref[in_core] = r_w.val[in_core] * (rk[0] / g[in_core, 0])
        dr_dw[in_core] = g[in_core, 0] / rk[0]
        frac_c = r_ref[in_core] / rk[0]
        dg_c_tot[in_core] = frac_c * dg_dc[in_core, 0]
        dg_z_tot[in_core] = frac_c * dg_dz[in_core, 0]

    if bool(np.any(out_rim)):
        dr_val = (r_w.val[out_rim] - g[out_rim, k_last]) / d[out_rim, k_last]
        r_ref[out_rim] = rk[k_last] + dr_val
        dr_dw[out_rim] = d[out_rim, k_last]
        dg_c_tot[out_rim] = dg_dc[out_rim, k_last] + dr_val * dd_dc[out_rim, k_last]
        dg_z_tot[out_rim] = dg_dz[out_rim, k_last] + dr_val * dd_dz[out_rim, k_last]

    if bool(np.any(mid)):
        idx = np.nonzero(mid)[0]
        rw_m = r_w.val[idx]
        j = _o3_bracket_radial(g[idx], rw_m)
        g0, g1 = g[idx, j], g[idx, j + 1]
        d0, d1 = d[idx, j], d[idx, j + 1]
        h = rk[j + 1] - rk[j]
        s = np.clip((rw_m - g0) / np.maximum(g1 - g0, _EPS), 0.0, 1.0)
        for _ in range(_NEWTON_STEPS):
            val, dv_ds = _hermite_eval(s, g0, g1, d0, d1, h)
            s = np.clip(s - (val - rw_m) / np.maximum(dv_ds, _EPS), 0.0, 1.0)
        _, dv_ds = _hermite_eval(s, g0, g1, d0, d1, h)
        r_ref[idx] = rk[j] + s * h
        dr_dw[idx] = dv_ds / h
        s2 = s * s
        s3 = s2 * s
        h00 = 2.0 * s3 - 3.0 * s2 + 1.0
        h10 = (s3 - 2.0 * s2 + s) * h
        h01 = -2.0 * s3 + 3.0 * s2
        h11 = (s3 - s2) * h
        dg_c_tot[idx] = (
            h00 * dg_dc[idx, j]
            + h10 * dd_dc[idx, j]
            + h01 * dg_dc[idx, j + 1]
            + h11 * dd_dc[idx, j + 1]
        )
        dg_z_tot[idx] = (
            h00 * dg_dz[idx, j]
            + h10 * dd_dz[idx, j]
            + h01 * dg_dz[idx, j + 1]
            + h11 * dd_dz[idx, j + 1]
        )

    grad_r = (
        r_w.grad - dg_c_tot[:, None] * chi.grad - dg_z_tot[:, None] * z.grad
    ) / np.maximum(dr_dw, _EPS)[:, None]
    return Dual3(val=r_ref, grad=grad_r)


def _shear_ab_eval(
    op: ShearBandsOp,
    band: int,
    y_p: NDArray[np.float64],
    z_v: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Evaluate smooth band functions ``A(y,z), B(y,z)`` and their ``(y, z)`` partial derivs."""
    dy = (y_p - float(op.y_center[band])) / float(op.y_width[band])
    dz = (z_v - float(op.z_center[band])) / float(op.z_width[band])
    ey = np.exp(-0.5 * dy * dy)
    ez = np.exp(-0.5 * dz * dz)
    dey_dy = ey * (-dy / float(op.y_width[band]))
    dez_dz = ez * (-dz / float(op.z_width[band]))

    fr = float(op.freq_y[band])
    ph = float(op.phase_y[band])
    amp_a = float(op.amp_a[band])
    amp_b = float(op.amp_b[band])

    arg = fr * (y_p - float(op.y_center[band])) + ph
    ca = np.cos(arg)
    sa = np.sin(arg)
    a_val = amp_a * ey * ca * ez
    da_dy = amp_a * (dey_dy * ca - ey * fr * sa) * ez
    da_dz = amp_a * ey * ca * dez_dz

    b_val = amp_b * ey * ez
    db_dy = amp_b * dey_dy * ez
    db_dz = amp_b * ey * dez_dz
    return a_val, da_dy, da_dz, b_val, db_dy, db_dz


def o5_forward_val(
    op: ShearBandsOp,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    qx, qy = x.copy(), y.copy()
    for b in range(op.ex.size):
        ex, ey = float(op.ex[b]), float(op.ey[b])
        px, py = -ey, ex
        t = qx * ex + qy * ey
        yp = qx * px + qy * py
        a_v, _, _, b_v, _, _ = _shear_ab_eval(op, b, yp, z)
        tp = np.exp(b_v) * t + a_v
        qx = yp * px + tp * ex
        qy = yp * py + tp * ey
    return qx, qy


def _o5_inverse_dual(op: ShearBandsOp, x: Dual3, y: Dual3, z: Dual3) -> tuple[Dual3, Dual3]:
    qx, qy = x, y
    for b in range(op.ex.size - 1, -1, -1):
        ex, ey = float(op.ex[b]), float(op.ey[b])
        px, py = -ey, ex
        tp = _d_add(_d_scale(qx, ex), _d_scale(qy, ey))
        yp = _d_add(_d_scale(qx, px), _d_scale(qy, py))
        a_v, da_dy, da_dz, b_v, db_dy, db_dz = _shear_ab_eval(op, b, yp.val, z.val)
        a_d = Dual3(val=a_v, grad=da_dy[:, None] * yp.grad + da_dz[:, None] * z.grad)
        b_d = Dual3(val=b_v, grad=db_dy[:, None] * yp.grad + db_dz[:, None] * z.grad)
        t = _d_mul(_d_sub(tp, a_d), _d_exp(_d_scale(b_d, -1.0)))
        qx = _d_add(_d_scale(yp, px), _d_scale(t, ex))
        qy = _d_add(_d_scale(yp, py), _d_scale(t, ey))
    return qx, qy


def _o6_forward_val(
    op: CavityInclusionsOp,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    qx, qy, qz = x.copy(), y.copy(), z.copy()
    for k in range(op.strength_c.size):
        cx, cy, cz = op.centers_xyz[k]
        rx, ry, rz = op.radii_xyz[k]
        c = float(op.strength_c[k])
        ux = (qx - cx) / rx
        uy = (qy - cy) / ry
        uz = (qz - cz) / rz
        rho = np.sqrt(ux * ux + uy * uy + uz * uz)
        inside = rho < 1.0
        if not bool(np.any(inside)):
            continue
        ri = rho[inside]
        rp = ri + c * (1.0 - ri) * (1.0 - ri)
        scale = rp / np.maximum(ri, _EPS)
        qx[inside] = cx + ux[inside] * scale * rx
        qy[inside] = cy + uy[inside] * scale * ry
        qz[inside] = cz + uz[inside] * scale * rz
    return qx, qy, qz


def _o6_inverse_dual(
    op: CavityInclusionsOp,
    x: Dual3,
    y: Dual3,
    z: Dual3,
) -> tuple[Dual3, Dual3, Dual3, NDArray[np.int16], NDArray[np.int8]]:
    n_pts = x.val.size
    cav_id = np.full(n_pts, -1, dtype=np.int16)
    cav_kind = np.full(n_pts, int(PlyKind.AIR_GAP), dtype=np.int8)
    qx, qy, qz = x, y, z
    for k in range(op.strength_c.size - 1, -1, -1):
        cx = float(op.centers_xyz[k, 0])
        cy = float(op.centers_xyz[k, 1])
        cz = float(op.centers_xyz[k, 2])
        rx = float(op.radii_xyz[k, 0])
        ry = float(op.radii_xyz[k, 1])
        rz = float(op.radii_xyz[k, 2])
        c = float(op.strength_c[k])
        ux = Dual3(val=(qx.val - cx) / rx, grad=qx.grad / rx)
        uy = Dual3(val=(qy.val - cy) / ry, grad=qy.grad / ry)
        uz = Dual3(val=(qz.val - cz) / rz, grad=qz.grad / rz)
        r2 = ux.val * ux.val + uy.val * uy.val + uz.val * uz.val
        rp = np.sqrt(r2)
        in_core = rp <= c
        if bool(np.any(in_core)):
            cav_id[in_core] = np.int16(k)
            cav_kind[in_core] = np.int8(op.cavity_kinds[k])
        in_shell = (rp > c) & (rp < 1.0)
        if not bool(np.any(in_shell)):
            continue
        idx = np.nonzero(in_shell)[0]
        rpi = rp[idx]
        # Exact non-singular quadratic inverse for rho' = rho + c*(1 - rho)^2 (drho'/drho >= 1-2c)
        om2c = 1.0 - 2.0 * c
        delta_r = np.maximum(rpi - c, 0.0)
        sq = np.sqrt(om2c * om2c + 4.0 * c * delta_r)
        ri = (2.0 * delta_r) / (om2c + sq)
        scale = ri / rpi
        # dr/drp = 1 / sq => d(r/rp)/drp = (1 / (rpi * sq)) - ri / rpi^2
        dscale_drp = (1.0 / (rpi * sq)) - (ri / (rpi * rpi))
        drp_grad = (
            ux.val[idx, None] * ux.grad[idx]
            + uy.val[idx, None] * uy.grad[idx]
            + uz.val[idx, None] * uz.grad[idx]
        ) / np.maximum(rpi, _EPS)[:, None]
        sc_grad = dscale_drp[:, None] * drp_grad

        nx_v, ny_v, nz_v = qx.val.copy(), qy.val.copy(), qz.val.copy()
        nx_g, ny_g, nz_g = qx.grad.copy(), qy.grad.copy(), qz.grad.copy()
        nx_v[idx] = cx + rx * (ux.val[idx] * scale)
        ny_v[idx] = cy + ry * (uy.val[idx] * scale)
        nz_v[idx] = cz + rz * (uz.val[idx] * scale)
        nx_g[idx] = rx * (ux.grad[idx] * scale[:, None] + ux.val[idx, None] * sc_grad)
        ny_g[idx] = ry * (uy.grad[idx] * scale[:, None] + uy.val[idx, None] * sc_grad)
        nz_g[idx] = rz * (uz.grad[idx] * scale[:, None] + uz.val[idx, None] * sc_grad)
        qx, qy, qz = Dual3(nx_v, nx_g), Dual3(ny_v, ny_g), Dual3(nz_v, nz_g)
    return qx, qy, qz, cav_id, cav_kind


def _break_surface_eval(
    op: TransverseBreaksOp,
    b: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    px, py = float(op.pivot_xy_um[b, 0]), float(op.pivot_xy_um[b, 1])
    dx, dy = x - px, y - py
    tx, ty = float(op.tilt_xy[b, 0]), float(op.tilt_xy[b, 1])
    amp = float(op.ripple_amp_um[b])
    kx, ky = float(op.ripple_kxy[b, 0]), float(op.ripple_kxy[b, 1])
    ph = float(op.ripple_phase[b])
    arg = kx * dx + ky * dy + ph
    zf = float(op.z0_um[b]) + tx * dx + ty * dy + amp * np.sin(arg)
    ca = amp * np.cos(arg)
    return zf, np.full_like(x, tx) + ca * kx, np.full_like(y, ty) + ca * ky


def _break_gap_eval(
    op: TransverseBreaksOp,
    b: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    px, py = float(op.pivot_xy_um[b, 0]), float(op.pivot_xy_um[b, 1])
    raw = float(op.gap_base_um[b]) + float(op.gap_slope_xy[b, 0]) * (x - px) + float(
        op.gap_slope_xy[b, 1]
    ) * (y - py)
    # Softplus keeps gap strictly >= 0 and C-infinity smooth
    tau = 40.0
    s = raw / tau
    # Numerically stable softplus(s) = max(s, 0) + log1p(exp(-|s|))
    g = tau * (np.maximum(s, 0.0) + np.log1p(np.exp(-np.abs(s))))
    sig = 1.0 / (1.0 + np.exp(-np.clip(s, -40.0, 40.0)))
    return g, sig * float(op.gap_slope_xy[b, 0]), sig * float(op.gap_slope_xy[b, 1])


def _o8_forward_val(
    op: TransverseBreaksOp,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    qx, qy, qz = x.copy(), y.copy(), z.copy()
    for b in range(op.z0_um.size):
        zf, _, _ = _break_surface_eval(op, b, qx, qy)
        t = qz - zf
        above = t >= 0.0
        if not bool(np.any(above)):
            continue
        idx = np.nonzero(above)[0]
        px, py = float(op.pivot_xy_um[b, 0]), float(op.pivot_xy_um[b, 1])
        ang = float(op.slip_angle_rad[b])
        ca, sa = math.cos(ang), math.sin(ang)
        dx, dy = qx[idx] - px, qy[idx] - py
        xp = px + ca * dx - sa * dy + float(op.slip_shift_xy_um[b, 0])
        yp = py + sa * dx + ca * dy + float(op.slip_shift_xy_um[b, 1])
        gap, _, _ = _break_gap_eval(op, b, xp, yp)
        zf_p, _, _ = _break_surface_eval(op, b, xp, yp)
        qx[idx] = xp
        qy[idx] = yp
        qz[idx] = t[idx] + gap + zf_p
    return qx, qy, qz


def _o8_inverse_dual(
    op: TransverseBreaksOp,
    x: Dual3,
    y: Dual3,
    z: Dual3,
) -> tuple[Dual3, Dual3, Dual3, NDArray[np.int16], NDArray[np.bool_]]:
    n_pts = x.val.size
    piece = np.zeros(n_pts, dtype=np.int16)
    in_gap = np.zeros(n_pts, dtype=np.bool_)
    qx, qy, qz = x, y, z
    for b in range(op.z0_um.size - 1, -1, -1):
        zf_p, dzf_dx, dzf_dy = _break_surface_eval(op, b, qx.val, qy.val)
        tp_v = qz.val - zf_p
        gap_v, dg_dx, dg_dy = _break_gap_eval(op, b, qx.val, qy.val)
        is_gap = (tp_v >= 0.0) & (tp_v < gap_v)
        in_gap |= is_gap
        above = tp_v >= gap_v
        if not bool(np.any(above)):
            continue
        piece[above] += np.int16(1)
        idx = np.nonzero(above)[0]

        tp_g = qz.grad[idx] - dzf_dx[idx, None] * qx.grad[idx] - dzf_dy[idx, None] * qy.grad[idx]
        gap_g = dg_dx[idx, None] * qx.grad[idx] + dg_dy[idx, None] * qy.grad[idx]
        t_v = tp_v[idx] - gap_v[idx]
        t_g = tp_g - gap_g

        px, py = float(op.pivot_xy_um[b, 0]), float(op.pivot_xy_um[b, 1])
        sx, sy = float(op.slip_shift_xy_um[b, 0]), float(op.slip_shift_xy_um[b, 1])
        ang = -float(op.slip_angle_rad[b])
        ca, sa = math.cos(ang), math.sin(ang)
        ux_v = qx.val[idx] - px - sx
        uy_v = qy.val[idx] - py - sy
        ux_g, uy_g = qx.grad[idx], qy.grad[idx]

        nx_v, ny_v, nz_v = qx.val.copy(), qy.val.copy(), qz.val.copy()
        nx_g, ny_g, nz_g = qx.grad.copy(), qy.grad.copy(), qz.grad.copy()
        xi_v = px + ca * ux_v - sa * uy_v
        yi_v = py + sa * ux_v + ca * uy_v
        xi_g = ca * ux_g - sa * uy_g
        yi_g = sa * ux_g + ca * uy_g

        zf_o, dzfo_dx, dzfo_dy = _break_surface_eval(op, b, xi_v, yi_v)
        nx_v[idx] = xi_v
        ny_v[idx] = yi_v
        nz_v[idx] = t_v + zf_o
        nx_g[idx] = xi_g
        ny_g[idx] = yi_g
        nz_g[idx] = t_g + dzfo_dx[:, None] * xi_g + dzfo_dy[:, None] * yi_g
        qx, qy, qz = Dual3(nx_v, nx_g), Dual3(ny_v, ny_g), Dual3(nz_v, nz_g)
    return qx, qy, qz, piece, in_gap


def _o10_eval_removed_sdf(
    op: HullRemovalOp,
    seed: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    cx_fov: float,
    cy_fov: float,
    *,
    is_pancake: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate brittle carbonized planar cleavage cuts, end-caps, and stepped hull roughness."""
    r_coarse = smooth_3d_field_f64(
        seed,
        FieldChannel.CRACK_STRENGTH,
        x,
        y,
        z,
        cell_xy_um=3600.0,
        cell_z_um=8500.0,
        sub_salt=61,
    )
    r_fine = smooth_3d_field_f64(
        seed,
        FieldChannel.CRACK_STRENGTH,
        x,
        y,
        z,
        cell_xy_um=950.0,
        cell_z_um=3400.0,
        sub_salt=62,
    )
    rock_rough = 340.0 * r_coarse + 110.0 * r_fine

    dx0 = x - cx_fov
    dy0 = y - cy_fov
    rip_lo = op.end_ripple_um * np.sin(dx0 * 0.00018 + dy0 * 0.00013) + 0.85 * rock_rough
    rip_hi = op.end_ripple_um * np.cos(dx0 * 0.00015 - dy0 * 0.00021) - 0.85 * rock_rough
    z_lo = op.z_lo_base_um + op.end_tilt_lo[0] * dx0 + op.end_tilt_lo[1] * dy0 + rip_lo
    z_hi = op.z_hi_base_um + op.end_tilt_hi[0] * dx0 + op.end_tilt_hi[1] * dy0 + rip_hi
    d_rem = np.maximum(z_lo - z, z - z_hi)

    # Intersecting tilted brittle planar cleavage cuts (crisp angular charcoal facets & corners)
    for k in range(op.spall_centers_xyz.shape[0]):
        scx, scy, scz = op.spall_centers_xyz[k]
        srx, sry, srz = op.spall_radii_xyz[k]
        vx = float(scx - cx_fov)
        vy = float(scy - cy_fov)
        if is_pancake and k >= 2:
            # Dorsal/ventral flat charcoal shelves use strictly vertical normals (zero waist cut)
            vx = 0.0
        vn = max(math.hypot(vx, vy), 1.0)
        ex, ey = vx / vn, vy / vn
        tx, ty = -ey, ex
        dx = x - scx
        dy = y - scy
        dz = z - scz
        p_rad = dx * ex + dy * ey
        p_tan = dx * tx + dy * ty
        if is_pancake:
            nz_tilt = (0.10 if k % 2 == 0 else -0.10) if k < 2 else (0.05 if k % 2 == 0 else -0.05)
        else:
            nz_tilt = 0.20 if k % 2 == 0 else -0.20
        # Smooth axial Z-recession avoids flat horizontal Z-cap cliffs while keeping crisp XY walls
        uz = np.abs(dz) / max(float(srz), 1.0)
        z_recede = (float(srx) + 4500.0) * uz * uz
        fbm_sp = np.empty(x.size, dtype=np.float64)
        for i_sp in range(x.size):
            fbm_sp[i_sp] = eval_v3_spall_fbm_scalar(seed, k, float(p_tan[i_sp]), float(dz[i_sp]))
        d_plane = p_rad + nz_tilt * dz + float(srx) - z_recede + rock_rough + fbm_sp
        d_tan = float(sry) - np.abs(p_tan) + 0.45 * rock_rough
        d_spall = np.minimum(d_plane, d_tan)
        d_rem = np.maximum(d_rem, d_spall)
    return d_rem, r_coarse, r_fine


def forward_map_xyz(
    kin: ScrollKinematics,
    r_ref_um: NDArray[np.float64],
    phi_ref_rad: NDArray[np.float64],
    z_ref_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Forward map ``F: (r_ref, phi_ref, z_ref) -> (x_world, y_world, z_world)`` in um.

    Examples:
        >>> from vesuvius_ct_synth.scroll.builder import build_scroll_kinematics
        >>> from vesuvius_ct_synth.scroll.spec import (
        ...     MorphologyFamily, sample_scroll_recipe
        ... )
        >>> rec = sample_scroll_recipe(MorphologyFamily.CYLINDER, 1)
        >>> kin = build_scroll_kinematics(rec)
        >>> x, y, z = forward_map_xyz(kin, np.array([8000.0]), np.array([1.0]), np.array([90000.0]))
        >>> bool(np.isfinite(x[0]) and np.isfinite(y[0]) and np.isfinite(z[0]))
        True
    """
    v2 = kin.v2
    phi_m = np.mod(phi_ref_rad, _TWO_PI)
    phi_m = np.where(phi_m >= _TWO_PI, 0.0, phi_m)
    r_c = r_ref_um
    phi_h = phi_m
    z_h = z_ref_um
    v5 = kin.v5_stack
    has_v5 = v5 is not None and v5.enabled
    has_v5_pw = has_v5 and v5 is not None and v5.packet_warp.enabled
    has_sh = (
        (v2.s_block.kind.size > 0)
        or (v2.b_block.k_e.size > 0)
        or (v2.crumple.enabled and (v2.crumple.amp_b > 0.0 or v2.crumple.amp_b_c > 0.0))
        or (v2.h_block.axis.size > 0)
        or v2.t_stage.enabled
        or has_v5_pw
    )
    if has_sh:
        q_m, _ = kin.spiral.q_of_r(r_ref_um)
        lam_m = q_m - phi_m / _TWO_PI
        z_c = (
            eval_t_stage_forward_val(
                v2.t_stage, v2.s_block, lam_m, phi_m, z_ref_um, b_op=v2.b_block
            )
            if v2.t_stage.enabled
            else z_ref_um
        )
        lam_w = (
            eval_v5_packet_warp_fwd_val(v5.packet_warp, kin.recipe.seed, lam_m, phi_m, z_c)
            if (has_v5_pw and v5 is not None)
            else lam_m
        )
        lam_1 = (
            eval_s_block_forward_val(
                v2.s_block, kin.recipe.seed, lam_w, phi_m, z_c, right_limit=True, kind_filter=1
            )
            if v2.s_block.kind.size > 0
            else lam_w
        )
        lam_2 = (
            eval_b_pkt_forward_val(
                v2.b_block, v2.s_block, kin.recipe.seed, lam_1, phi_m, z_c, right_limit=True
            )
            if v2.b_block.k_e.size > 0
            else lam_1
        )
        lam_3 = (
            eval_s_block_forward_val(
                v2.s_block, kin.recipe.seed, lam_2, phi_m, z_c, right_limit=True, kind_filter=2
            )
            if v2.s_block.kind.size > 0
            else lam_2
        )
        lam_4 = (
            eval_b_macro_forward_val(v2.b_block, kin.recipe.seed, lam_3, phi_m, z_c)
            if v2.b_block.k_e.size > 0
            else lam_3
        )
        lam_c = (
            eval_crumple_forward_val(v2.crumple, kin.recipe.seed, lam_4, phi_m, z_c)
            if (v2.crumple.enabled and (v2.crumple.amp_b > 0.0 or v2.crumple.amp_b_c > 0.0))
            else lam_4
        )
        lam_h, phi_h, z_h = (
            eval_h_block_forward_val(v2.h_block, lam_c, phi_m, z_c)
            if v2.h_block.axis.size > 0
            else (lam_c, phi_m, z_c)
        )
        r_c, _ = kin.spiral.r_of_q(lam_h + phi_h / _TWO_PI)

    psi = (
        eval_o1_prime_forward_val(v2.o1_prime, phi_h, r_c, z_h)
        if v2.o1_prime.enabled
        else _o1_forward_val(kin.o1_arc, phi_h)
    )
    om, _, _ = _o2_omega(kin.o2_twist, r_c, z_h)
    chi = psi + om
    rw = _o3_forward_val(kin.o3_crush, r_c, chi, z_h)
    x3 = rw * np.cos(chi)
    y3 = rw * np.sin(chi)
    x5, y5 = o5_forward_val(kin.o5_shear, x3, y3, z_h)
    x6, y6, z6 = _o6_forward_val(kin.o6_cavities, x5, y5, z_h)
    cx, _ = eval_bspline_1d(kin.o7_axis.ctrl_x_um, z6, kin.o7_axis.dz_um, kin.o7_axis.height_um)
    cy, _ = eval_bspline_1d(kin.o7_axis.ctrl_y_um, z6, kin.o7_axis.dz_um, kin.o7_axis.height_um)
    x7, y7, z7 = x6 + cx, y6 + cy, z6
    if v2.a_block.depth_d_um.size > 0:
        x7, y7, z7 = eval_a_block_forward_val(v2.a_block, x7, y7, z7)
    if v2.k_block.slip_s_um.size > 0:
        x7, y7, z7 = eval_k_block_forward_val(v2.k_block, x7, y7, z7)
    if v2.r_block.axis.size > 0:
        x7, y7, z7 = eval_r_block_forward_val(v2.r_block, x7, y7, z7)
    if has_v5 and v5 is not None:
        x7, y7, z7 = eval_v5_kinks_forward_val(v5.kinks, kin.recipe.seed, x7, y7, z7)
        x7, y7, z7 = eval_v5_ghss_forward_val(v5.ghss, kin.recipe.seed, x7, y7, z7)
        x7, y7, z7 = eval_v5_bends_forward_val(v5.bends, x7, y7, z7)
        x7, y7, z7 = eval_v5_tears_forward_val(v5.tears, kin.recipe.seed, x7, y7, z7)
    if v2.f_block.slip_s0_um.size > 0:
        x7, y7, z7 = eval_f_block_forward_val(v2.f_block, x7, y7, z7, seed=kin.recipe.seed)
    return _o8_forward_val(kin.o8_breaks, x7, y7, z7)


def _eval_v2_hull_export_sdf(
    kin: ScrollKinematics,
    zv: NDArray[np.float64],
    d_rem_base: NDArray[np.float64],
    r_coarse: NDArray[np.float64],
    r_fine: NDArray[np.float64],
    r_ref: Dual3,
    lam_m: Dual3,
    lam_c: Dual3,
    phi_m: Dual3,
    v_m: Dual3,
    s_cav_id: NDArray[np.int32],
    q_strip: NDArray[np.float64],
    d_pocket_um: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute ``(d_removed_um, d_outside_um, export_mask_sdf_um)`` for V1 and V2."""
    is_pan = kin.recipe.family is MorphologyFamily.PANCAKE
    if kin.v2.t_stage.enabled:
        v_lo, v_hi = eval_t_stage_ends(kin.v2.t_stage, lam_m.val, phi_m.val)
        gv_n = np.maximum(np.linalg.norm(v_m.grad, axis=1), 0.5)
        d_v_end = np.maximum(v_lo - v_m.val, v_m.val - v_hi) / gv_n
        d_rem_base = np.maximum(d_rem_base, d_v_end)
    if kin.v2.stripping.enabled:
        gm = lam_m.grad
        gc = lam_c.grad
        gl_norm_m = np.sqrt(gm[:, 0] * gm[:, 0] + gm[:, 1] * gm[:, 1] + gm[:, 2] * gm[:, 2])
        gl_norm_c = np.sqrt(gc[:, 0] * gc[:, 0] + gc[:, 1] * gc[:, 1] + gc[:, 2] * gc[:, 2])
        gl_norm = np.maximum(np.where(s_cav_id >= 0, gl_norm_c, gl_norm_m), 1.0e-4)
        d_strip_out = (lam_m.val - (q_strip - 0.45)) / gl_norm
        d_rem = d_rem_base
        d_outside = np.maximum(d_strip_out, d_rem)
    else:
        grad_r_norm = np.maximum(np.linalg.norm(r_ref.grad, axis=1), 0.1)
        d_radial_out = (r_ref.val - kin.recipe.r_outer_um) / grad_r_norm
        if is_pan:
            chip_pap = 210.0 * (0.5 + 0.5 * np.tanh(3.0 * (r_coarse - 0.20))) + np.maximum(
                0.0, 75.0 * r_fine
            )
            jacket_peel = np.zeros_like(chip_pap)
        else:
            chip_pap = 420.0 * (0.5 + 0.5 * np.tanh(3.2 * (r_coarse - 0.15))) + np.maximum(
                0.0, 150.0 * r_fine
            )
            zeros_j = np.zeros_like(zv)
            f_jacket = smooth_3d_field_f64(
                kin.recipe.seed,
                FieldChannel.CRACK_STRENGTH,
                zeros_j,
                zeros_j,
                zv,
                cell_xy_um=100_000.0,
                cell_z_um=20_000.0,
                sub_salt=64,
            )
            jacket_peel = np.clip(2200.0 * (f_jacket + 0.15), 0.0, 3400.0)
        d_rem = np.maximum(d_rem_base, d_radial_out + jacket_peel + chip_pap)
        d_outside = np.maximum(d_radial_out, d_rem)

    if kin.o10_hull.enable_export_mask:
        c_lo = 22.0 if is_pan else 18.0
        c_hi = 95.0 if is_pan else 75.0
        collar_eff = np.clip(
            kin.o10_hull.air_collar_um * (0.35 + 0.25 * r_coarse + 0.15 * r_fine), c_lo, c_hi
        )
        export_sdf = np.minimum(d_outside, d_pocket_um) - collar_eff
    else:
        export_sdf = np.full(zv.size, -1000.0, dtype=np.float64)
    return d_rem, d_outside, export_sdf


_CORE_FBM_OCTAVES: Final[tuple[tuple[float, float, int], ...]] = (
    (1500.0, 0.7939619101918482, 11),
    (750.0, 0.4887408867291997, 12),
    (375.0, 0.3008553048251087, 13),
    (187.5, 0.1851981629980893, 14),
)
_CORE_FBM_RING_R_UM: Final[float] = 2500.0


def _apply_ragged_core_fbm(
    seed: int,
    r_core_base: NDArray[np.float64],
    phi_rad: NDArray[np.float64],
    z_c_um: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Modulate ``r_core(phi, z)`` by 4-octave periodic fBm to break smooth oval core beds."""
    active = r_core_base > 1.0
    if not bool(np.any(active)):
        return r_core_base
    out = r_core_base.copy()
    idx = np.nonzero(active)[0]
    xc = _CORE_FBM_RING_R_UM * np.cos(phi_rad[idx])
    yc = _CORE_FBM_RING_R_UM * np.sin(phi_rad[idx])
    zc = z_c_um[idx]
    acc = np.zeros(idx.size, dtype=np.float64)
    for cell_um, weight, salt in _CORE_FBM_OCTAVES:
        acc += weight * smooth_3d_field_f64(
            seed,
            FieldChannel.V3_CORE_FBM,
            xc,
            yc,
            zc,
            cell_xy_um=cell_um,
            cell_z_um=cell_um,
            sub_salt=salt,
        )
    out[idx] = r_core_base[idx] * (1.0 + 0.28 * np.tanh(0.85 * acc))
    return out


def inverse_decode_xyz(
    kin: ScrollKinematics,
    x_world_um: NDArray[np.float64],
    y_world_um: NDArray[np.float64],
    z_world_um: NDArray[np.float64],
) -> InverseDecodeResult:
    """Invert world coordinates ``(x, y, z)`` through ``O10..O1`` + V2 ops with exact ``Dual3``.

    Examples:
        >>> from vesuvius_ct_synth.scroll.builder import build_scroll_kinematics
        >>> from vesuvius_ct_synth.scroll.spec import (
        ...     MorphologyFamily, sample_scroll_recipe
        ... )
        >>> rec = sample_scroll_recipe(MorphologyFamily.CYLINDER, 2)
        >>> kin = build_scroll_kinematics(rec)
        >>> r0, p0, z0 = np.array([9000.0]), np.array([0.7]), np.array([85000.0])
        >>> xw, yw, zw = forward_map_xyz(kin, r0, p0, z0)
        >>> res = inverse_decode_xyz(kin, xw, yw, zw)
        >>> abs(float(res.r_ref_um[0]) - 9000.0) < 1e-6 and float(res.det_j_inv[0]) > 0.0
        True
    """
    xv = np.asarray(x_world_um, dtype=np.float64).ravel()
    yv = np.asarray(y_world_um, dtype=np.float64).ravel()
    zv = np.asarray(z_world_um, dtype=np.float64).ravel()
    n_pts = xv.size
    v2 = kin.v2

    gx = np.zeros((n_pts, 3), dtype=np.float64)
    gy = np.zeros((n_pts, 3), dtype=np.float64)
    gz = np.zeros((n_pts, 3), dtype=np.float64)
    gx[:, 0] = 1.0
    gy[:, 1] = 1.0
    gz[:, 2] = 1.0
    xd, yd, zd = Dual3(xv, gx), Dual3(yv, gy), Dual3(zv, gz)

    cx_fov, cy_fov = kin.recipe.lattice.center_xy_um()
    is_pan = kin.recipe.family is MorphologyFamily.PANCAKE
    d_rem_base, r_coarse, r_fine = _o10_eval_removed_sdf(
        kin.o10_hull, kin.recipe.seed, xv, yv, zv, cx_fov, cy_fov, is_pancake=is_pan
    )

    x8, y8, z8, piece_o8, in_gap_o8 = _o8_inverse_dual(kin.o8_breaks, xd, yd, zd)
    f_res = eval_f_block_inverse_dual(v2.f_block, x8, y8, z8, seed=kin.recipe.seed)
    qx_w, qy_w, qz_w = f_res.qx, f_res.qy, f_res.qz
    in_gap = in_gap_o8 | f_res.in_fault_gap
    piece_id = (piece_o8.astype(np.int32) + f_res.fault_side_mask.astype(np.int32)).astype(np.int32)
    v5 = kin.v5_stack
    has_v5 = v5 is not None and v5.enabled
    v5_cut_sdf: NDArray[np.float64] | None = None
    v5_cut_grad: NDArray[np.float64] | None = None
    v5_tear_dist: NDArray[np.float64] | None = None
    if has_v5 and v5 is not None:
        v5_cut_sdf, v5_cut_grad = eval_v5_cutters_sdf_vec(v5.cutters, kin.recipe.seed, xv, yv, zv)
        t_v5 = eval_v5_tears_inverse_dual(v5.tears, kin.recipe.seed, qx_w, qy_w, qz_w)
        v5_tear_dist = t_v5.tear_dist_um
        in_gap = in_gap | t_v5.in_tear_void
        piece_id = (piece_id + t_v5.tear_side_mask.astype(np.int32)).astype(np.int32)
        qx_w, qy_w, qz_w = eval_v5_bends_inverse_dual(v5.bends, t_v5.qx, t_v5.qy, t_v5.qz)
        qx_w, qy_w, qz_w = eval_v5_ghss_inverse_dual(v5.ghss, kin.recipe.seed, qx_w, qy_w, qz_w)
        qx_w, qy_w, qz_w = eval_v5_kinks_inverse_dual(v5.kinks, kin.recipe.seed, qx_w, qy_w, qz_w)
    xr, yr, zr = eval_r_block_inverse_dual(v2.r_block, qx_w, qy_w, qz_w)
    k_res = eval_k_block_inverse_dual(v2.k_block, xr, yr, zr)
    x7, y7, z7, in_anvil = eval_a_block_inverse_dual(v2.a_block, k_res.qx, k_res.qy, k_res.qz)

    cx_v, dcx_dz = eval_bspline_1d(
        kin.o7_axis.ctrl_x_um, z7.val, kin.o7_axis.dz_um, kin.o7_axis.height_um
    )
    cy_v, dcy_dz = eval_bspline_1d(
        kin.o7_axis.ctrl_y_um, z7.val, kin.o7_axis.dz_um, kin.o7_axis.height_um
    )
    x6 = Dual3(val=x7.val - cx_v, grad=x7.grad - dcx_dz[:, None] * z7.grad)
    y6 = Dual3(val=y7.val - cy_v, grad=y7.grad - dcy_dz[:, None] * z7.grad)
    z6 = z7

    x5, y5, z5, cav_id, cav_kind = _o6_inverse_dual(kin.o6_cavities, x6, y6, z6)
    x3, y3 = _o5_inverse_dual(kin.o5_shear, x5, y5, z5)

    r3 = _d_hypot(x3, y3)
    chi = _d_atan2(y3, x3)
    r_ref_c = _o3_inverse_dual(kin.o3_crush, r3, chi, z5)

    om, dom_dr, dom_dz = _o2_omega(kin.o2_twist, r_ref_c.val, z5.val)
    psi = Dual3(
        val=chi.val - om,
        grad=chi.grad - dom_dr[:, None] * r_ref_c.grad - dom_dz[:, None] * z5.grad,
    )
    phi_h = (
        eval_o1_prime_inverse_dual(v2.o1_prime, psi, r_ref_c, z5)
        if v2.o1_prime.enabled
        else _o1_inverse_dual(kin.o1_arc, psi)
    )

    q_h, dq_dr = kin.spiral.q_of_r(r_ref_c.val)
    lam_h = Dual3(
        val=q_h - phi_h.val / _TWO_PI,
        grad=dq_dr[:, None] * r_ref_c.grad - phi_h.grad / _TWO_PI,
    )
    h_res = eval_h_block_inverse_dual(v2.h_block, lam_h, phi_h, z5)
    lam_c, phi_m, z_c = h_res.lam_out, h_res.phi_out, h_res.z_out
    seed_i = kin.recipe.seed
    k_cr = eval_crumple_inverse_dual(v2.crumple, seed_i, lam_c, phi_m, z_c)
    bm = eval_b_macro_inverse_dual(v2.b_block, seed_i, k_cr.lam_out, phi_m, z_c)
    sp_res = eval_s_block_inverse_dual(
        v2.s_block, seed_i, bm.lam_out, phi_m, z_c, kind_filter=2
    )
    bp = eval_b_pkt_inverse_dual(v2.b_block, v2.s_block, seed_i, sp_res.lam_m, phi_m, z_c)
    sc_res = eval_s_block_inverse_dual(
        v2.s_block, seed_i, bp.lam_out, phi_m, z_c, kind_filter=1
    )
    in_bv = bp.b_void_id >= 0
    n_s_ops = int(v2.s_block.kind.size)
    cav_id_all = np.where(
        in_bv, np.int32(n_s_ops) + bp.b_void_id, sc_res.cavern_id
    ).astype(np.int32)
    cav_fl_all = np.where(in_bv, bp.void_floor_wrap, sc_res.cavern_floor_wrap).astype(np.int32)
    cav_rf_all = np.where(in_bv, bp.void_roof_wrap, sc_res.cavern_roof_wrap).astype(np.int32)
    cav_xi_all = np.where(in_bv, bp.void_xi, sc_res.cavern_xi)
    lam_m = (
        eval_v5_packet_warp_inverse_dual(v5.packet_warp, seed_i, sc_res.lam_m, phi_m, z_c)
        if (has_v5 and v5 is not None and v5.packet_warp.enabled)
        else sc_res.lam_m
    )
    hinge_m = merge_hinge_states((bm.hinge, bp.hinge))
    # H-block hairpins also nucleate B5 bending-strain shattering
    hp_boost = h_res.hairpin_mask & (hinge_m.strain < 0.16)
    h_strain = np.where(hp_boost, 0.16, hinge_m.strain)
    h_stau = np.where(hp_boost, 0.0, hinge_m.s_tau_um)
    h_key = np.where(hp_boost, np.int64(6_000_000), hinge_m.hinge_key)
    v_m = eval_t_stage_decode_dual(
        v2.t_stage, v2.s_block, lam_m, phi_m, z_c, b_op=v2.b_block
    )

    has_sh = (
        (v2.s_block.kind.size > 0)
        or (v2.b_block.k_e.size > 0)
        or (v2.crumple.enabled and (v2.crumple.amp_b > 0.0 or v2.crumple.amp_b_c > 0.0))
        or (v2.h_block.axis.size > 0)
        or (has_v5 and v5 is not None and v5.packet_warp.enabled)
    )
    if has_sh:
        q_m = lam_m.val + phi_m.val / _TWO_PI
        rm_v, dr_dq = kin.spiral.r_of_q(q_m)
        rm_g = dr_dq[:, None] * (lam_m.grad + phi_m.grad / _TWO_PI)
        in_c_mask = cav_id_all >= 0
        r_ref = Dual3(
            val=np.where(in_c_mask, r_ref_c.val, rm_v),
            grad=np.where(in_c_mask[:, None], r_ref_c.grad, rm_g),
        )
    else:
        r_ref = r_ref_c

    c_phi = np.cos(phi_m.val)
    s_phi = np.sin(phi_m.val)
    dxr = c_phi[:, None] * r_ref.grad - (r_ref.val * s_phi)[:, None] * phi_m.grad
    dyr = s_phi[:, None] * r_ref.grad + (r_ref.val * c_phi)[:, None] * phi_m.grad
    dzr = v_m.grad
    det_j_inv = (
        dxr[:, 0] * (dyr[:, 1] * dzr[:, 2] - dyr[:, 2] * dzr[:, 1])
        - dxr[:, 1] * (dyr[:, 0] * dzr[:, 2] - dyr[:, 2] * dzr[:, 0])
        + dxr[:, 2] * (dyr[:, 0] * dzr[:, 1] - dyr[:, 1] * dzr[:, 0])
    )

    if v2.stripping.enabled:
        q_strip, r_core_base = eval_stripping_grids(v2.stripping, phi_m.val, z_c.val)
        r_core_um = _apply_ragged_core_fbm(
            kin.recipe.seed, r_core_base, phi_m.val, z_c.val
        )
    else:
        q_strip = np.full(n_pts, float(kin.recipe.n_turns) - 0.5, dtype=np.float64)
        r_core_um = np.full(n_pts, kin.recipe.r_inner_um, dtype=np.float64)

    d_pocket, pk_id, pk_kind, pk_scale = eval_pockets_sdf_and_kind(v2.pockets, xv, yv, zv)
    d_rem, d_outside, export_sdf = _eval_v2_hull_export_sdf(
        kin,
        zv,
        d_rem_base,
        r_coarse,
        r_fine,
        r_ref,
        lam_m,
        lam_c,
        phi_m,
        v_m,
        cav_id_all,
        q_strip,
        d_pocket,
    )
    if v2.export_mask.enabled and kin.o10_hull.enable_export_mask:
        export_sdf, export_grad, d_from_mat, ext_conc, ext_up_nz = eval_export_mask_grid_vec(
            v2.export_mask, xv, yv, zv
        )
    else:
        export_grad = lam_c.grad if v2.stripping.enabled else r_ref.grad
        d_from_mat = d_outside
        ext_conc = np.zeros(n_pts, dtype=np.float64)
        ext_up_nz = np.zeros(n_pts, dtype=np.float64)

    if v5_cut_sdf is not None and v5_cut_grad is not None and kin.o10_hull.enable_export_mask:
        # Carve pure-black exterior bays ONLY within 2.6 mm of outer hull (zero interior holes!)
        e_bay = np.minimum(-v5_cut_sdf - 420.0, d_outside + 2600.0)
        use_bay = e_bay > export_sdf
        if bool(np.any(use_bay)):
            export_sdf = np.where(use_bay, e_bay, export_sdf)
            export_grad = np.where(use_bay[:, None], -v5_cut_grad, export_grad)

    return InverseDecodeResult(
        r_ref_um=r_ref.val,
        phi_ref_rad=phi_m.val,
        z_ref_um=v_m.val,
        lam=lam_m.val,
        grad_lam_xyz=lam_m.grad,
        grad_r_ref_xyz=r_ref.grad,
        grad_phi_xyz=phi_m.grad,
        grad_z_ref_xyz=v_m.grad,
        det_j_inv=det_j_inv,
        piece_id=piece_id,
        in_fracture_gap=in_gap,
        cavity_id=cav_id,
        cavity_kind=cav_kind,
        d_removed_um=d_rem,
        d_outside_um=d_outside,
        export_mask_sdf_um=export_sdf,
        lam_carrier=lam_c.val,
        grad_lam_carrier_xyz=lam_c.grad,
        s_cavern_id=cav_id_all,
        s_cavern_floor_wrap=cav_fl_all,
        s_cavern_roof_wrap=cav_rf_all,
        s_cavern_xi=cav_xi_all,
        kink_mask=sp_res.kink_mask | bm.in_b_fold,
        hairpin_mask=h_res.hairpin_mask,
        in_anvil=in_anvil,
        fault_side_mask=f_res.fault_side_mask,
        fault_cover_mask=f_res.fault_cover_mask,
        fault_dist_um=f_res.fault_dist_um,
        fault_slip_um=f_res.fault_slip_um,
        q_strip=q_strip,
        r_core_um=r_core_um,
        z_c_um=z_c.val,
        grad_z_c_xyz=z_c.grad,
        kunit_band_mask=k_res.band_mask,
        kunit_side_mask=k_res.side_mask,
        d_pocket_um=d_pocket,
        pocket_id=pk_id,
        pocket_kind=pk_kind,
        pocket_ash_scale=pk_scale,
        in_b_void=in_bv,
        b_void_conn=bp.void_conn,
        b_void_width_lam=bp.void_width_lam,
        in_b_fold=bm.in_b_fold,
        hinge_strain=h_strain,
        hinge_s_tau_um=h_stau,
        hinge_grad_s_xyz=hinge_m.grad_s_xyz,
        hinge_key=h_key,
        export_grad_xyz=export_grad,
        d_from_mat_um=d_from_mat,
        ext_conc=ext_conc,
        ext_up_nz=ext_up_nz,
        v5_cut_sdf_um=v5_cut_sdf,
        v5_tear_dist_um=v5_tear_dist,
    )


# Public aliases for V4 intact chain P (O1, O2, O3, O5, O7)
d_hypot = _d_hypot
d_atan2 = _d_atan2
o1_forward_val = _o1_forward_val
o1_inverse_dual = _o1_inverse_dual
o2_omega = _o2_omega
o3_forward_val = _o3_forward_val
o3_inverse_dual = _o3_inverse_dual
o5_inverse_dual = _o5_inverse_dual

