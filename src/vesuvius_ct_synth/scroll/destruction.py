"""Flat contiguous V2 destruction-geometry records and source-edge adjacency contracts.

Defines the immutable, C99-ABI-friendly array containers for the unified V2 whole-scroll engine:
- ``O1PrimeOp``: closed-form r-dependent angular reparameterization (18x15 tensor B-spline).
- ``SBlockOp``: piecewise-linear lambda-displacement packets, sheet-following arched caverns
  anchored on shared slot boundaries, chevrons, and a 64x128 ``(phi, z)`` bucket lookup grid.
- ``HBlockOp``: det-J=1 shear-sandwich folds along ``phi`` (nested 180 deg XY hairpins) and
  along ``z`` (local meso Z pockets <= 3 mm; whole-section folds and beaks belong to ``KBlockOp``).
- ``KBlockOp``: world-space inclined simple shear (exact ``det J == 1``, 0-Newton inverse) for
  whole-section 45-90 deg fold bands, conjucheck 10-15 mm overhanging beaks/notches, and hooks.
- ``TStageOp``: closed-form axial material length ledger ``v(z_c)`` conserving papyrus length
  across corrugated packets and producing ragged telescoped scroll ends.
- ``ABlockOp``: directional rigid-anvil pushes (X-pinch cloverleaf & re-entrant omega fjords).
- ``RBlockOp``: reversible multi-layer stereographic rotational-eddy kernel (exact ``det D == 1``).
- ``FBlockOp``: ordered curvilinear ramp-and-flat stepped faults with 3-octave surface ripple
  and closed-form ``unopen()`` across transverse, thrust, and steep fault families.
- ``StrippingOp``: asymmetric outer-wrap stripping ``Q_strip(phi, z)``, core plug ``r_core``,
  and comb-staggered jagged tears.
- ``PocketBlockOp``: exterior up-facing ledge ash crusts and enclosed ``MASKED_AIR`` cavities.
- ``OverlayBlock``: T3 exact-GT curled tongues, bridging webs, detached SO(3) flakes, granular
  volcanic breccia, and partial exterior rind strictly certified inside host voids.
- ``SourceEdgeRecord`` & ``V2DestructionStack``: unified flat bundle staying well under 4 MiB.

File map:
- Constants & enums: bucket sizes, element caps, S-op/H-op/overlay/source-edge enums.
- Carrier & stack ops: O1PrimeOp, SBlockOp, HBlockOp, StrippingOp.
- World ops & overlays: ABlockOp, FBlockOp, OverlayBlock, SourceEdgeRecord, V2DestructionStack.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray

# === Constants & enums ===

O1P_NR_CTRL: Final[int] = 18
O1P_NZ_CTRL: Final[int] = 15
S_BUCKET_NPHI: Final[int] = 64
S_BUCKET_NZ: Final[int] = 128
S_MAX_KNOTS: Final[int] = 6
STRIP_NZ: Final[int] = 51
STRIP_NPHI: Final[int] = 96
T_STAGE_NLAM: Final[int] = 51
MAX_ANVILS: Final[int] = 16
MAX_KUNITS: Final[int] = 16
MAX_FAULTS: Final[int] = 16
F_RIPPLE_OCTAVES: Final[int] = 3
MAX_HOPS: Final[int] = 64
MAX_POCKETS: Final[int] = 32
MAX_TONGUE_ARCS: Final[int] = 8
R_Z_BINS: Final[int] = 256
R_MAX_EDDIES: Final[int] = 64
B_MAX_SYSTEMS: Final[int] = 64
B_MAX_PACKETS: Final[int] = 512
CRUMPLE_CALM_MODES: Final[int] = 6
MAX_CRACK_ZONES: Final[int] = 24


class SOpKind(IntEnum):
    """Kind of piecewise-linear S-block element acting in wrap coordinate lambda."""

    PACKET_PAIR = 0
    CAVERN = 1
    CHEVRON = 2


class HOpAxis(IntEnum):
    """Shear-sandwich transverse axis: angular XY hairpin vs local meso Z pocket (<= 3 mm)."""

    PHI_XY = 0
    Z_AXIAL = 1


class FaultFamily(IntEnum):
    """Geological fault family replacing flat O8 breaks across 0814 and 0009B."""

    TRANSVERSE = 0
    THRUST = 1
    STEEP = 2


class PocketKind(IntEnum):
    """Exterior pocket fill kind on up-facing ledges or enclosed cavities."""

    ASH = 0
    MASKED_AIR = 1


class OverlayKind(IntEnum):
    """T3 exact-GT physical overlay occupying a certified host void or exterior pocket."""

    NONE = 0
    TONGUE = 1
    WEB = 2
    FLAKE = 3
    BRECCIA_GRAIN = 4
    RIND = 5
    POCKET_ASH = 6
    MASKED_AIR = 7
    FIBER_DEBRIS = 8
    FLAP = 9
    CRUST = 10


class FractureMateKind(IntEnum):
    """Origin of a paired pointwise fracture edge bank."""

    NONE = 0
    HINGE_STUB = 1
    CRACK_ZONE = 2
    MACRO_FAULT = 3


@dataclass(frozen=True, slots=True)
class FractureMateRef:
    """Exact pointwise fracture bank reference supporting strict mate involution."""

    kind: FractureMateKind
    event_id: int
    wrap_id: int
    bank: int  # 0 = lower bank, 1 = upper bank, -1 = unpaired sentinel
    edge_param_um: float


def invert_fracture_mate(ref: FractureMateRef) -> FractureMateRef:
    """Exact pointwise fracture mate involution: ``mate(mate(ref)) == ref``.

    Examples:
        >>> r = FractureMateRef(FractureMateKind.HINGE_STUB, 12, 5, 0, 140.0)
        >>> m = invert_fracture_mate(r)
        >>> m.bank == 1 and invert_fracture_mate(m) == r
        True
    """
    if ref.kind is FractureMateKind.NONE or ref.bank < 0:
        return ref
    return FractureMateRef(
        kind=ref.kind,
        event_id=ref.event_id,
        wrap_id=ref.wrap_id,
        bank=1 - ref.bank,
        edge_param_um=ref.edge_param_um,
    )


class SourceEdgeKind(IntEnum):
    """Material-atlas connectivity relation between two surviving pieces or lost edges."""

    CONTINUOUS = 0
    ATTACHED_ROOT = 1
    FRACTURE_MATE = 2
    DETACHED_FROM = 3
    CONTACT_ONLY = 4
    LOST_EDGE = 5


@dataclass(frozen=True, slots=True)
class Dual3:
    """Vectorized scalar values with exact 3D world-space gradients ``(N, 3)`` in ``(x, y, z)``."""

    val: NDArray[np.float64]
    grad: NDArray[np.float64]


# === Carrier & stack ops ===


@dataclass(frozen=True, slots=True)
class O1PrimeOp:
    """Closed-form r-dependent angular decode ``phi = psi + sum_{m=1..4} (a_m sin + b_m cos)``."""

    enabled: bool
    # shape (8, O1P_NR_CTRL, O1P_NZ_CTRL): [a1..a4, b1..b4]
    coeffs: NDArray[np.float64]
    r_max_um: float
    height_um: float


@dataclass(frozen=True, slots=True)
class SBlockOp:
    """Piecewise-linear S-block for fused/loose packets, arched caverns, and chevrons."""

    # Per-element arrays of length M (M == 0 when disabled)
    kind: NDArray[np.int32]  # (M,) SOpKind
    k_e: NDArray[np.int32]  # (M,) anchor wrap index
    phi_e: NDArray[np.float64]  # (M,) anchor angle rad in [0, 2*pi)
    z_e: NDArray[np.float64]  # (M,) anchor height um
    dphi_e: NDArray[np.float64]  # (M,) angular half-width rad
    dz_e: NDArray[np.float64]  # (M,) axial half-width um
    amp: NDArray[np.float64]  # (M,) scalar amplitude (cavern H_lam, packet delta, or chevron A)
    # PL template breakpoints per element: (M, S_MAX_KNOTS) with n_knots in [2..S_MAX_KNOTS]
    n_knots: NDArray[np.int32]  # (M,)
    kx: NDArray[np.float64]  # (M, S_MAX_KNOTS)
    dl: NDArray[np.float64]  # (M, S_MAX_KNOTS) left displacement values
    dr: NDArray[np.float64]  # (M, S_MAX_KNOTS) right displacement values (dr - dl = jump >= 0)
    # Chevron wave parameters (used only when kind == CHEVRON)
    kink_lambda_um: NDArray[np.float64]  # (M,)
    kink_angle_rad: NDArray[np.float64]  # (M,)
    kink_phase_rad: NDArray[np.float64]  # (M,)
    p_e_um: NDArray[np.float64]  # (M,) reference pitch um/turn at center
    cavern_fill_kind: NDArray[np.int32]  # (M,) 0=air, 1=breccia/ash
    # 64 x 128 (phi, z) CSR bucket index storing element IDs in ascending global order
    bucket_offsets: NDArray[np.int32]  # (S_BUCKET_NPHI * S_BUCKET_NZ + 1,)
    bucket_ids: NDArray[np.int32]  # (E_tot,)
    height_um: float


@dataclass(frozen=True, slots=True)
class HBlockOp:
    """Det-J=1 shear-sandwich folds in ``(lambda, r_h*phi)`` or ``(lambda, z)``."""

    axis: NDArray[np.int32]  # (H,) HOpAxis
    lam_h: NDArray[np.float64]  # (H,) center wrap coordinate
    phi_h: NDArray[np.float64]  # (H,) center angle rad
    z_h: NDArray[np.float64]  # (H,) center axial height um
    r_h_um: NDArray[np.float64]  # (H,) local radius scale um for PHI_XY folds
    half_lam: NDArray[np.float64]  # (H,) flat core half-width in lambda
    ramp_lam: NDArray[np.float64]  # (H,) PL ramp width in lambda
    half_y_um: NDArray[np.float64]  # (H,) transverse active half-width um
    ramp_y_um: NDArray[np.float64]  # (H,) transverse PL ramp um
    half_other: NDArray[np.float64]  # (H,) orthogonal footprint half-width (z um or phi rad)
    amp_a_lam: NDArray[np.float64]  # (H,) step-1 peak lambda displacement (|A| <= 0.85 * ramp_lam)
    gamma_b: NDArray[np.float64]  # (H,) step-2 shear factor (y2 = y + gamma * p_h * c(x1) * e(y))
    p_h_um: NDArray[np.float64]  # (H,) local pitch scale um/turn


@dataclass(frozen=True, slots=True)
class StrippingOp:
    """Asymmetric outer-wrap stripping ``Q_strip(phi, z)``, core plug ``r_core``, and tears."""

    enabled: bool
    # Regular (STRIP_NZ, STRIP_NPHI) grids covering z in [0, height_um], phi in [0, 2*pi)
    q_strip_grid: NDArray[np.float64]  # (STRIP_NZ, STRIP_NPHI)
    r_core_grid: NDArray[np.float64]  # (STRIP_NZ, STRIP_NPHI)
    height_um: float
    # Jagged comb-staggered tears (T elements)
    tear_k0: NDArray[np.int32]  # (T,)
    tear_k1: NDArray[np.int32]  # (T,)
    tear_u0_um: NDArray[np.float64]  # (T,) reference u at k0 for material-atlas records
    tear_phi0_rad: NDArray[np.float64]  # (T,) per-turn event angle phi_e in [0, 2*pi)
    tear_stagger_um: NDArray[np.float64]  # (T,)
    tear_z_lo_um: NDArray[np.float64]  # (T,)
    tear_z_hi_um: NDArray[np.float64]  # (T,)
    tear_keep_below: NDArray[np.int32]  # (T,) 1=keep u <= U_j, 0=keep u >= U_j
    tear_jitter_um: NDArray[np.float64]  # (T,)


# === World ops & overlays ===


@dataclass(frozen=True, slots=True)
class ABlockOp:
    """Directional rigid-anvil pushes (``det J = 1 + P * phi'_L > 0``, X-pinch & omega fjords)."""

    origin_xyz: NDArray[np.float64]  # (A, 3) um
    dir_xyz: NDArray[np.float64]  # (A, 3) unit push direction into scroll
    t1_xyz: NDArray[np.float64]  # (A, 3) unit transverse axis 1 (horizontal tangent)
    t2_xyz: NDArray[np.float64]  # (A, 3) unit transverse axis 2 (axial tangent)
    depth_d_um: NDArray[np.float64]  # (A,) push depth D (<= 0.55 * reach_l_um)
    reach_l_um: NDArray[np.float64]  # (A,) decay depth L
    half_w1_um: NDArray[np.float64]  # (A,) footprint half-width along t1
    half_w2_um: NDArray[np.float64]  # (A,) footprint half-width along t2
    corner_r_um: NDArray[np.float64]  # (A,) rounded turning radius w_r (300..1000 um)


@dataclass(frozen=True, slots=True)
class RBlockOp:
    """Reversible multi-layer stereographic rotational-eddy kernel (exact ``det D == 1``)."""

    axis: NDArray[np.int32]  # (E,) 0=X, 1=Y, 2=Z cyclic rotation axis (E <= 64)
    center_xyz: NDArray[np.float64]  # (E, 3) um
    inv_r2: NDArray[np.float64]  # (E,) 1 / R^2 um^-2
    inv_l2: NDArray[np.float64]  # (E,) 1 / L^2 um^-2
    inv_shell: NDArray[np.float64]  # (E,) 1 / (1 - q0)
    b0: NDArray[np.float64]  # (E,) signed tan(alpha / 2)
    z_bin_mask: NDArray[np.uint64]  # (R_Z_BINS,) bitmask of eddies active in each Z bin
    height_um: float


@dataclass(frozen=True, slots=True)
class TStageOp:
    """Closed-form axial material length ledger ``v(z_c)`` conserving papyrus length along Z."""

    enabled: bool
    z_anchor_um: float  # Anchor height z_0 (um) where v(z_0) == z_0
    v_lo_grid: NDArray[np.float64]  # (T_STAGE_NLAM, STRIP_NPHI) lower material end um
    v_hi_grid: NDArray[np.float64]  # (T_STAGE_NLAM, STRIP_NPHI) upper material end um
    n_turns: float  # Normalization turn count for radial lookup in v_lo / v_hi
    eps_tot: float  # Total axial shortening fraction recorded for labels


@dataclass(frozen=True, slots=True)
class KBlockOp:
    """World-space inclined simple shear (exact ``det J == 1``, 0-Newton closed-form inverse)."""

    origin_xyz: NDArray[np.float64]  # (K, 3) um
    n_hat: NDArray[np.float64]  # (K, 3) sin(d/2) e_hat + cos(d/2) z_hat
    d_hat: NDArray[np.float64]  # (K, 3) cos(d/2) e_hat - sin(d/2) z_hat
    t_hat: NDArray[np.float64]  # (K, 3) (-sin beta, cos beta, 0)
    slip_s_um: NDArray[np.float64]  # (K,) 2 * tan(d/2) * W * (1 - corner_c)
    band_w_um: NDArray[np.float64]  # (K,) shear band width W um
    corner_c: NDArray[np.float64]  # (K,) quadratic hinge rounding fraction c in [0.10, 0.30]
    t_center_um: NDArray[np.float64]  # (K,) lateral center t_c um
    half_t_um: NDArray[np.float64]  # (K,) <= 0 means whole-section Pi == 1
    taper_t_um: NDArray[np.float64]  # (K,) <= 0 with half_t > 0 means hard slip-only tear edge
    delta_rad: NDArray[np.float64]  # (K,) fold rotation angle delta (rad)


@dataclass(frozen=True, slots=True)
class FBlockOp:
    """Ordered curvilinear ramp-and-flat stepped faults with 3-octave ripple and ``unopen()``."""

    origin_xyz: NDArray[np.float64]  # (F, 3) um
    s_hat: NDArray[np.float64]  # (F, 3) unit slip axis
    e_hat: NDArray[np.float64]  # (F, 3) unit in-plane orthogonal axis
    n_hat: NDArray[np.float64]  # (F, 3) unit fault normal
    slip_s0_um: NDArray[np.float64]  # (F,) peak slip throw S0 (0..4000 um)
    half_as_um: NDArray[np.float64]  # (F,) slip footprint along s_hat (>= 0.91 * |S0|)
    half_ae_um: NDArray[np.float64]  # (F,) slip footprint along e_hat
    drag_ld_um: NDArray[np.float64]  # (F,) normal drag decay depth L_d
    gap_g0_um: NDArray[np.float64]  # (F,) peak opening gap g (0..400 um)
    open_h_um: NDArray[np.float64]  # (F,) opening decay depth H (> 2.2 * gap_g0)
    # 2 ramp-and-flat staircase steps per fault: (F, 2)
    step_c_um: NDArray[np.float64]  # (F, 2)
    step_w_um: NDArray[np.float64]  # (F, 2)
    step_h_um: NDArray[np.float64]  # (F, 2)
    curve_k2: NDArray[np.float64]  # (F,) gentle parabolic curvature um^-1
    family: NDArray[np.int32]  # (F,) FaultFamily (0=TRANSVERSE, 1=THRUST, 2=STEEP)
    ripple_amp_um: NDArray[np.float64]  # (F, F_RIPPLE_OCTAVES) 3-octave surface ripple um
    ripple_k_um_inv: NDArray[np.float64]  # (F, F_RIPPLE_OCTAVES) spatial frequency rad/um
    ripple_phase: NDArray[np.float64]  # (F, F_RIPPLE_OCTAVES) phase rad


@dataclass(frozen=True, slots=True)
class PocketBlockOp:
    """Exterior up-facing ledge ash crusts and enclosed ``MASKED_AIR`` cavities."""

    kind: NDArray[np.int32]  # (P,) PocketKind
    origin_xyz: NDArray[np.float64]  # (P, 3) um
    e_hat: NDArray[np.float64]  # (P, 3) horizontal outward unit axis
    t_hat: NDArray[np.float64]  # (P, 3) horizontal tangent unit axis
    s_in_um: NDArray[np.float64]  # (P,) inner horizontal limit
    s_out_um: NDArray[np.float64]  # (P,) outer horizontal limit
    half_t_um: NDArray[np.float64]  # (P,) lateral half-width
    z_lo_um: NDArray[np.float64]  # (P,) lower Z bound
    z_hi_um: NDArray[np.float64]  # (P,) upper Z bound
    z_floor_um: NDArray[np.float64]  # (P,) repose top reference height z_f
    s_wall_um: NDArray[np.float64]  # (P,) repose hinge s_w
    tan_repose: NDArray[np.float64]  # (P,) tan(theta_r) (theta_r in 25..35 deg)
    ash_mu_scale: NDArray[np.float64]  # (P,) mineral/ash brightness multiplier


@dataclass(frozen=True, slots=True)
class OverlayBlock:
    """T3 exact-GT overlays certified inside host voids (tongues, flakes, breccia, rind)."""

    # Curled tongues / bridging webs (G elements, each up to MAX_TONGUE_ARCS circular arcs)
    tongue_cav_id: NDArray[np.int32]  # (G,) host cavern S-op index
    tongue_wrap_id: NDArray[np.int32]  # (G,) donor wrap k
    tongue_is_web: NDArray[np.int32]  # (G,) 0=tongue, 1=bridging web
    tongue_n_arcs: NDArray[np.int32]  # (G,)
    tongue_u_root: NDArray[np.float64]  # (G,) um
    tongue_z_lo: NDArray[np.float64]  # (G,) um
    tongue_z_hi: NDArray[np.float64]  # (G,) um
    tongue_thick_um: NDArray[np.float64]  # (G,)
    # Arc parameters in world-aligned (x, y) local frame around host cavern: (G, MAX_TONGUE_ARCS)
    arc_cx: NDArray[np.float64]
    arc_cy: NDArray[np.float64]
    arc_r: NDArray[np.float64]
    arc_th0: NDArray[np.float64]
    arc_dth: NDArray[np.float64]
    arc_s0: NDArray[np.float64]
    # Detached tumbled SO(3) flakes (D elements)
    flake_cav_id: NDArray[np.int32]  # (D,)
    flake_src_wrap: NDArray[np.int32]  # (D,)
    flake_center_xyz: NDArray[np.float64]  # (D, 3)
    flake_rot_t: NDArray[np.float64]  # (D, 3, 3) R_f^T
    flake_half_ab_um: NDArray[np.float64]  # (D, 2)
    flake_thick_um: NDArray[np.float64]  # (D,)
    flake_curv_ab: NDArray[np.float64]  # (D, 2)
    flake_u0_v0: NDArray[np.float64]  # (D, 2)
    # Breccia & partial exterior rind scalars
    breccia_enabled: bool
    rind_enabled: bool
    rind_gap_um: float
    rind_thick_um: float
    rind_mu: float


@dataclass(frozen=True, slots=True)
class SourceEdgeRecord:
    """Material-atlas edge relation between two pieces or a lost donor interval."""

    piece_a: int
    edge_a: int
    piece_b: int
    edge_b: int
    wrap_id: int
    u_lo_um: float
    u_hi_um: float
    v_lo_um: float
    v_hi_um: float
    relation: SourceEdgeKind


@dataclass(frozen=True, slots=True)
class CrumpleOp:
    """V3 global 2-4 wrap aperiodic crumple map ``K`` in continuous ``q = lam + phi/(2*pi)``."""

    enabled: bool
    h_bar: float  # Mean crumple packet thickness in wraps (2.5-4.0)
    amp_b: float  # Peak displacement in wraps (<= 0.19 * h_bar => slope >= 0.28)
    lam_lo_um: float  # Min aperiodic hinge wavelength (um)
    lam_hi_um: float  # Max aperiodic hinge wavelength (um)
    b_ref: float  # Fillet half-width fraction (0.06 default)
    p_nom_um: float  # Nominal pitch um/turn for radius & strain scaling
    calm_theta: float  # Calm/crumpled sigmoid threshold
    calm_modes: NDArray[np.float64]  # (CRUMPLE_CALM_MODES, 5): [amp, kx, ky, kz, phase]
    eps0_strain: float  # Weibull hinge-shatter strain scale eps_0
    # Optional coarse second scale K_coarse(K_fine(lam)) for colliding multi-scale crinkling
    h_bar_c: float = 7.5
    amp_b_c: float = 0.0
    lam_lo_c_um: float = 1400.0
    lam_hi_c_um: float = 3200.0


@dataclass(frozen=True, slots=True)
class BBlockOp:
    """V3 multi-scale aperiodic fold systems, crossing internal packets, and tapering voids."""

    # Per-fold-system arrays of length M_B (disjoint in (k_lo..k_hi, phi, z) for B_pkt!)
    k_e: NDArray[np.int32]  # (M_B,) center wrap index
    phi_e: NDArray[np.float64]  # (M_B,) center angle rad in [0, 2*pi)
    z_e: NDArray[np.float64]  # (M_B,) center height um
    dphi_e: NDArray[np.float64]  # (M_B,) angular bump half-width rad (< pi)
    dz_e: NDArray[np.float64]  # (M_B,) axial bump half-width um
    half_h: NDArray[np.float64]  # (M_B,) plateau half-width H_e/2 in wraps
    ramp_r: NDArray[np.float64]  # (M_B,) trapezoid ramp width R_e in wraps
    amp_a: NDArray[np.float64]  # (M_B,) macro amplitude (|amp_a| <= 0.74 * ramp_r)
    lam_e_um: NDArray[np.float64]  # (M_B,) thickness-scaled wavelength c_lam * H_e * p_nom
    psi_e_rad: NDArray[np.float64]  # (M_B,) macro wave direction angle
    tau0_e: NDArray[np.float64]  # (M_B,) macro profile phase offset
    p_e_um: NDArray[np.float64]  # (M_B,) local nominal pitch um/turn
    r_e_um: NDArray[np.float64]  # (M_B,) local nominal radius um
    b_ref: float  # Macro fillet half-width fraction (0.14)
    pkt_b_ref: float  # Packet fillet half-width fraction (0.10)
    # CSR internal packet arrays (per system e: packets j in [pkt_off[e], pkt_off[e+1]))
    # Interfaces for system e are stored at indices [iface_off[e], iface_off[e+1]) with count np+1
    pkt_off: NDArray[np.int32]  # (M_B + 1,)
    iface_off: NDArray[np.int32]  # (M_B + 1,)
    iface_k_rel: NDArray[np.int32]  # (N_IFACE,) integer wrap offset relative to k_e
    iface_q_jump: NDArray[np.float64]  # (N_IFACE,) void jump fraction q in [0.55, 0.96]
    iface_conn: NDArray[np.int32]  # (N_IFACE,) 1 if connected to exterior/mineral fill
    pkt_amp_b: NDArray[np.float64]  # (N_PKT,) pre-certified <= 0.195 * (h_min - 0.84)
    pkt_psi: NDArray[np.float64]  # (N_PKT,) primary wave direction angle
    pkt_lam_um: NDArray[np.float64]  # (N_PKT,) primary wavelength um
    pkt_lam2_um: NDArray[np.float64]  # (N_PKT,) crossing wavelength um
    pkt_tau0: NDArray[np.float64]  # (N_PKT,) primary phase
    pkt_tau02: NDArray[np.float64]  # (N_PKT,) crossing phase
    # 64 x 128 (phi, z) CSR bucket index
    bucket_offsets: NDArray[np.int32]  # (S_BUCKET_NPHI * S_BUCKET_NZ + 1,)
    bucket_ids: NDArray[np.int32]  # (E_tot,)
    height_um: float


@dataclass(frozen=True, slots=True)
class CrackZoneOp:
    """V3 no-slip en-echelon brittle crack zones on rough 6-octave fBm surfaces."""

    origin_xyz: NDArray[np.float64]  # (C, 3) um
    n_hat: NDArray[np.float64]  # (C, 3) unit plane normal
    s_hat: NDArray[np.float64]  # (C, 3) unit in-plane axis 1
    e_hat: NDArray[np.float64]  # (C, 3) unit in-plane axis 2
    half_as_um: NDArray[np.float64]  # (C,) footprint half-length along s_hat
    half_ae_um: NDArray[np.float64]  # (C,) footprint half-width along e_hat
    band_w_um: NDArray[np.float64]  # (C,) en-echelon normal scatter half-width
    aperture_um: NDArray[np.float64]  # (C,) peak fiber-snapped opening um
    fill_prob: NDArray[np.float64]  # (C,) mineral streak fill probability in [0.3, 0.9]
    fbm_amp_um: NDArray[np.float64]  # (C,) 6-octave fBm roughness A1 um


MASK_GRID_NU_814: Final[int] = 512
MASK_GRID_NZ_814: Final[int] = 384
MASK_GRID_NU_9B: Final[int] = 512
MASK_GRID_NZ_9B: Final[int] = 256
MAX_FLAPS: Final[int] = 48


@dataclass(frozen=True, slots=True)
class ExportMaskGridOp:
    """V3 Upgrade D1 exact 3D Euclidean ball-dilated export mask and material surface grids."""

    enabled: bool
    is_pancake: bool
    n_u: int  # 512 (phi for 0814, x_rel for 0009B)
    n_z: int  # 384 (0814) or 256 (0009B)
    z_lo_um: float
    z_hi_um: float
    x_half_um: float  # 0.0 for 0814, half X width for 0009B
    r_max_um: float  # u16 scale: [0, r_max] for 0814, [-r_max, +r_max] for 0009B
    rho_bar_um: float  # Base 3D dilation ball radius (250-350 um)
    cx_z_um: NDArray[np.float64]  # (n_z,) smooth post-K centroid X um
    cy_z_um: NDArray[np.float64]  # (n_z,) smooth post-K centroid Y um
    mat_grid_u16: NDArray[np.uint16]  # (n_u, n_z) or (2, n_u, n_z)
    dil_grid_u16: NDArray[np.uint16]  # (n_u, n_z) or (2, n_u, n_z)


@dataclass(frozen=True, slots=True)
class FlapBlockOp:
    """V3 Upgrade D2 rigidly hinged torn exterior flaps (donor-carved, exact GT)."""

    origin_xyz: NDArray[np.float64]  # (F, 3) hinge world pivot um
    rot_t: NDArray[np.float64]  # (F, 3, 3) transpose SO(3) mapping flap world -> donor world
    half_ab_um: NDArray[np.float64]  # (F, 2) patch half-extents (along tangent, Z)
    thick_um: NDArray[np.float64]  # (F,) flap thickness um
    src_wrap: NDArray[np.int32]  # (F,) outermost donor wrap id
    u0_v0: NDArray[np.float64]  # (F, 2) donor (u, v) origin um


@dataclass(frozen=True, slots=True)
class V2DestructionStack:
    """Unified immutable container for all V2/V3 destruction operators, calibration, and edges."""

    c_mu_scale: float  # Per-seed mass-conservation attenuation scale (locks L4/L5 bulk mean)
    o1_prime: O1PrimeOp
    t_stage: TStageOp
    s_block: SBlockOp
    h_block: HBlockOp
    a_block: ABlockOp
    k_block: KBlockOp
    r_block: RBlockOp
    f_block: FBlockOp
    stripping: StrippingOp
    pockets: PocketBlockOp
    overlays: OverlayBlock
    source_edges: tuple[SourceEdgeRecord, ...]
    crumple: CrumpleOp
    b_block: BBlockOp
    crack_zones: CrackZoneOp
    export_mask: ExportMaskGridOp
    flaps: FlapBlockOp

    def nbytes(self) -> int:
        """Exact resident array byte count of all V2 destruction tables."""
        arrs: tuple[
            NDArray[np.float64] | NDArray[np.int32] | NDArray[np.uint64] | NDArray[np.uint16],
            ...,
        ] = (
            self.o1_prime.coeffs,
            self.t_stage.v_lo_grid,
            self.t_stage.v_hi_grid,
            self.s_block.kind,
            self.s_block.k_e,
            self.s_block.phi_e,
            self.s_block.z_e,
            self.s_block.dphi_e,
            self.s_block.dz_e,
            self.s_block.amp,
            self.s_block.n_knots,
            self.s_block.kx,
            self.s_block.dl,
            self.s_block.dr,
            self.s_block.kink_lambda_um,
            self.s_block.kink_angle_rad,
            self.s_block.kink_phase_rad,
            self.s_block.p_e_um,
            self.s_block.cavern_fill_kind,
            self.s_block.bucket_offsets,
            self.s_block.bucket_ids,
            self.h_block.axis,
            self.h_block.lam_h,
            self.h_block.phi_h,
            self.h_block.z_h,
            self.h_block.r_h_um,
            self.h_block.half_lam,
            self.h_block.ramp_lam,
            self.h_block.half_y_um,
            self.h_block.ramp_y_um,
            self.h_block.half_other,
            self.h_block.amp_a_lam,
            self.h_block.gamma_b,
            self.h_block.p_h_um,
            self.a_block.origin_xyz,
            self.a_block.dir_xyz,
            self.a_block.t1_xyz,
            self.a_block.t2_xyz,
            self.a_block.depth_d_um,
            self.a_block.reach_l_um,
            self.a_block.half_w1_um,
            self.a_block.half_w2_um,
            self.a_block.corner_r_um,
            self.k_block.origin_xyz,
            self.k_block.n_hat,
            self.k_block.d_hat,
            self.k_block.t_hat,
            self.k_block.slip_s_um,
            self.k_block.band_w_um,
            self.k_block.corner_c,
            self.k_block.t_center_um,
            self.k_block.half_t_um,
            self.k_block.taper_t_um,
            self.k_block.delta_rad,
            self.r_block.axis,
            self.r_block.center_xyz,
            self.r_block.inv_r2,
            self.r_block.inv_l2,
            self.r_block.inv_shell,
            self.r_block.b0,
            self.r_block.z_bin_mask,
            self.f_block.origin_xyz,
            self.f_block.s_hat,
            self.f_block.e_hat,
            self.f_block.n_hat,
            self.f_block.slip_s0_um,
            self.f_block.half_as_um,
            self.f_block.half_ae_um,
            self.f_block.drag_ld_um,
            self.f_block.gap_g0_um,
            self.f_block.open_h_um,
            self.f_block.step_c_um,
            self.f_block.step_w_um,
            self.f_block.step_h_um,
            self.f_block.curve_k2,
            self.f_block.family,
            self.f_block.ripple_amp_um,
            self.f_block.ripple_k_um_inv,
            self.f_block.ripple_phase,
            self.stripping.q_strip_grid,
            self.stripping.r_core_grid,
            self.stripping.tear_k0,
            self.stripping.tear_k1,
            self.stripping.tear_u0_um,
            self.stripping.tear_phi0_rad,
            self.stripping.tear_stagger_um,
            self.stripping.tear_z_lo_um,
            self.stripping.tear_z_hi_um,
            self.stripping.tear_keep_below,
            self.stripping.tear_jitter_um,
            self.pockets.kind,
            self.pockets.origin_xyz,
            self.pockets.e_hat,
            self.pockets.t_hat,
            self.pockets.s_in_um,
            self.pockets.s_out_um,
            self.pockets.half_t_um,
            self.pockets.z_lo_um,
            self.pockets.z_hi_um,
            self.pockets.z_floor_um,
            self.pockets.s_wall_um,
            self.pockets.tan_repose,
            self.pockets.ash_mu_scale,
            self.overlays.tongue_cav_id,
            self.overlays.tongue_wrap_id,
            self.overlays.tongue_is_web,
            self.overlays.tongue_n_arcs,
            self.overlays.tongue_u_root,
            self.overlays.tongue_z_lo,
            self.overlays.tongue_z_hi,
            self.overlays.tongue_thick_um,
            self.overlays.arc_cx,
            self.overlays.arc_cy,
            self.overlays.arc_r,
            self.overlays.arc_th0,
            self.overlays.arc_dth,
            self.overlays.arc_s0,
            self.overlays.flake_cav_id,
            self.overlays.flake_src_wrap,
            self.overlays.flake_center_xyz,
            self.overlays.flake_rot_t,
            self.overlays.flake_half_ab_um,
            self.overlays.flake_thick_um,
            self.overlays.flake_curv_ab,
            self.overlays.flake_u0_v0,
            self.crumple.calm_modes,
            self.b_block.k_e,
            self.b_block.phi_e,
            self.b_block.z_e,
            self.b_block.dphi_e,
            self.b_block.dz_e,
            self.b_block.half_h,
            self.b_block.ramp_r,
            self.b_block.amp_a,
            self.b_block.lam_e_um,
            self.b_block.psi_e_rad,
            self.b_block.tau0_e,
            self.b_block.p_e_um,
            self.b_block.r_e_um,
            self.b_block.pkt_off,
            self.b_block.iface_off,
            self.b_block.iface_k_rel,
            self.b_block.iface_q_jump,
            self.b_block.iface_conn,
            self.b_block.pkt_amp_b,
            self.b_block.pkt_psi,
            self.b_block.pkt_lam_um,
            self.b_block.pkt_lam2_um,
            self.b_block.pkt_tau0,
            self.b_block.pkt_tau02,
            self.b_block.bucket_offsets,
            self.b_block.bucket_ids,
            self.crack_zones.origin_xyz,
            self.crack_zones.n_hat,
            self.crack_zones.s_hat,
            self.crack_zones.e_hat,
            self.crack_zones.half_as_um,
            self.crack_zones.half_ae_um,
            self.crack_zones.band_w_um,
            self.crack_zones.aperture_um,
            self.crack_zones.fill_prob,
            self.crack_zones.fbm_amp_um,
            self.export_mask.cx_z_um,
            self.export_mask.cy_z_um,
            self.export_mask.mat_grid_u16,
            self.export_mask.dil_grid_u16,
            self.flaps.origin_xyz,
            self.flaps.rot_t,
            self.flaps.half_ab_um,
            self.flaps.thick_um,
            self.flaps.src_wrap,
            self.flaps.u0_v0,
        )
        return sum(int(a.nbytes) for a in arrs) + len(self.source_edges) * 64


def empty_v2_stack(c_mu_scale: float = 1.0, height_um: float = 180_000.0) -> V2DestructionStack:
    """Construct an identity (no-op) V2 destruction stack with zero elements.

    Examples:
        >>> st = empty_v2_stack(c_mu_scale=1.65)
        >>> st.c_mu_scale == 1.65 and st.nbytes() < 256_000
        True
    """
    z0_f = np.zeros(0, dtype=np.float64)
    z0_i = np.zeros(0, dtype=np.int32)
    z0_f2 = np.zeros((0, 2), dtype=np.float64)
    z0_f3 = np.zeros((0, 3), dtype=np.float64)
    z0_fk = np.zeros((0, S_MAX_KNOTS), dtype=np.float64)
    return V2DestructionStack(
        c_mu_scale=c_mu_scale,
        o1_prime=O1PrimeOp(
            enabled=False,
            coeffs=np.zeros((8, O1P_NR_CTRL, O1P_NZ_CTRL), dtype=np.float64),
            r_max_um=25_000.0,
            height_um=height_um,
        ),
        t_stage=TStageOp(
            enabled=False,
            z_anchor_um=0.5 * height_um,
            v_lo_grid=np.zeros((T_STAGE_NLAM, STRIP_NPHI), dtype=np.float64),
            v_hi_grid=np.full((T_STAGE_NLAM, STRIP_NPHI), height_um, dtype=np.float64),
            n_turns=90.0,
            eps_tot=0.0,
        ),
        s_block=SBlockOp(
            kind=z0_i,
            k_e=z0_i,
            phi_e=z0_f,
            z_e=z0_f,
            dphi_e=z0_f,
            dz_e=z0_f,
            amp=z0_f,
            n_knots=z0_i,
            kx=z0_fk,
            dl=z0_fk,
            dr=z0_fk,
            kink_lambda_um=z0_f,
            kink_angle_rad=z0_f,
            kink_phase_rad=z0_f,
            p_e_um=z0_f,
            cavern_fill_kind=z0_i,
            bucket_offsets=np.zeros(S_BUCKET_NPHI * S_BUCKET_NZ + 1, dtype=np.int32),
            bucket_ids=z0_i,
            height_um=height_um,
        ),
        h_block=HBlockOp(
            axis=z0_i,
            lam_h=z0_f,
            phi_h=z0_f,
            z_h=z0_f,
            r_h_um=z0_f,
            half_lam=z0_f,
            ramp_lam=z0_f,
            half_y_um=z0_f,
            ramp_y_um=z0_f,
            half_other=z0_f,
            amp_a_lam=z0_f,
            gamma_b=z0_f,
            p_h_um=z0_f,
        ),
        a_block=ABlockOp(
            origin_xyz=z0_f3,
            dir_xyz=z0_f3,
            t1_xyz=z0_f3,
            t2_xyz=z0_f3,
            depth_d_um=z0_f,
            reach_l_um=z0_f,
            half_w1_um=z0_f,
            half_w2_um=z0_f,
            corner_r_um=z0_f,
        ),
        k_block=KBlockOp(
            origin_xyz=z0_f3,
            n_hat=z0_f3,
            d_hat=z0_f3,
            t_hat=z0_f3,
            slip_s_um=z0_f,
            band_w_um=z0_f,
            corner_c=z0_f,
            t_center_um=z0_f,
            half_t_um=z0_f,
            taper_t_um=z0_f,
            delta_rad=z0_f,
        ),
        r_block=RBlockOp(
            axis=z0_i,
            center_xyz=z0_f3,
            inv_r2=z0_f,
            inv_l2=z0_f,
            inv_shell=z0_f,
            b0=z0_f,
            z_bin_mask=np.zeros(R_Z_BINS, dtype=np.uint64),
            height_um=height_um,
        ),
        f_block=FBlockOp(
            origin_xyz=z0_f3,
            s_hat=z0_f3,
            e_hat=z0_f3,
            n_hat=z0_f3,
            slip_s0_um=z0_f,
            half_as_um=z0_f,
            half_ae_um=z0_f,
            drag_ld_um=z0_f,
            gap_g0_um=z0_f,
            open_h_um=z0_f,
            step_c_um=z0_f2,
            step_w_um=z0_f2,
            step_h_um=z0_f2,
            curve_k2=z0_f,
            family=z0_i,
            ripple_amp_um=z0_f3,
            ripple_k_um_inv=z0_f3,
            ripple_phase=z0_f3,
        ),
        stripping=empty_stripping(height_um=height_um),
        pockets=empty_pockets(),
        overlays=empty_overlays(),
        source_edges=(),
        crumple=empty_crumple(),
        b_block=empty_b_block(height_um=height_um),
        crack_zones=empty_crack_zones(),
        export_mask=empty_export_mask(height_um=height_um),
        flaps=empty_flaps(),
    )


def empty_crumple() -> CrumpleOp:
    """Return a disabled ``CrumpleOp`` (identity map)."""
    return CrumpleOp(
        enabled=False,
        h_bar=3.0,
        amp_b=0.0,
        lam_lo_um=650.0,
        lam_hi_um=1450.0,
        b_ref=0.06,
        p_nom_um=225.0,
        calm_theta=0.0,
        calm_modes=np.zeros((CRUMPLE_CALM_MODES, 5), dtype=np.float64),
        eps0_strain=0.14,
    )


def empty_b_block(height_um: float = 180_000.0) -> BBlockOp:
    """Return an empty ``BBlockOp`` with zero fold systems."""
    z0_i = np.zeros(0, dtype=np.int32)
    z0_f = np.zeros(0, dtype=np.float64)
    return BBlockOp(
        k_e=z0_i,
        phi_e=z0_f,
        z_e=z0_f,
        dphi_e=z0_f,
        dz_e=z0_f,
        half_h=z0_f,
        ramp_r=z0_f,
        amp_a=z0_f,
        lam_e_um=z0_f,
        psi_e_rad=z0_f,
        tau0_e=z0_f,
        p_e_um=z0_f,
        r_e_um=z0_f,
        b_ref=0.14,
        pkt_b_ref=0.10,
        pkt_off=np.zeros(1, dtype=np.int32),
        iface_off=np.zeros(1, dtype=np.int32),
        iface_k_rel=z0_i,
        iface_q_jump=z0_f,
        iface_conn=z0_i,
        pkt_amp_b=z0_f,
        pkt_psi=z0_f,
        pkt_lam_um=z0_f,
        pkt_lam2_um=z0_f,
        pkt_tau0=z0_f,
        pkt_tau02=z0_f,
        bucket_offsets=np.zeros(S_BUCKET_NPHI * S_BUCKET_NZ + 1, dtype=np.int32),
        bucket_ids=z0_i,
        height_um=height_um,
    )


def empty_crack_zones() -> CrackZoneOp:
    """Return an empty ``CrackZoneOp`` with zero en-echelon crack zones."""
    z0_f = np.zeros(0, dtype=np.float64)
    z0_f3 = np.zeros((0, 3), dtype=np.float64)
    return CrackZoneOp(
        origin_xyz=z0_f3,
        n_hat=z0_f3,
        s_hat=z0_f3,
        e_hat=z0_f3,
        half_as_um=z0_f,
        half_ae_um=z0_f,
        band_w_um=z0_f,
        aperture_um=z0_f,
        fill_prob=z0_f,
        fbm_amp_um=z0_f,
    )


def empty_export_mask(height_um: float = 180_000.0) -> ExportMaskGridOp:
    """Return a disabled ``ExportMaskGridOp`` with zero-byte grid arrays."""
    return ExportMaskGridOp(
        enabled=False,
        is_pancake=False,
        n_u=0,
        n_z=0,
        z_lo_um=0.0,
        z_hi_um=height_um,
        x_half_um=0.0,
        r_max_um=34_000.0,
        rho_bar_um=310.0,
        cx_z_um=np.zeros(0, dtype=np.float64),
        cy_z_um=np.zeros(0, dtype=np.float64),
        mat_grid_u16=np.zeros((0, 0), dtype=np.uint16),
        dil_grid_u16=np.zeros((0, 0), dtype=np.uint16),
    )


def empty_flaps() -> FlapBlockOp:
    """Return an empty ``FlapBlockOp`` with zero hinged flaps."""
    return FlapBlockOp(
        origin_xyz=np.zeros((0, 3), dtype=np.float64),
        rot_t=np.zeros((0, 3, 3), dtype=np.float64),
        half_ab_um=np.zeros((0, 2), dtype=np.float64),
        thick_um=np.zeros(0, dtype=np.float64),
        src_wrap=np.zeros(0, dtype=np.int32),
        u0_v0=np.zeros((0, 2), dtype=np.float64),
    )


def empty_stripping(height_um: float = 100_000.0) -> StrippingOp:
    """Return a disabled ``StrippingOp`` with zero tears."""
    z0_i = np.zeros(0, dtype=np.int32)
    z0_f = np.zeros(0, dtype=np.float64)
    return StrippingOp(
        enabled=False,
        q_strip_grid=np.zeros((STRIP_NZ, STRIP_NPHI), dtype=np.float64),
        r_core_grid=np.zeros((STRIP_NZ, STRIP_NPHI), dtype=np.float64),
        height_um=height_um,
        tear_k0=z0_i, tear_k1=z0_i, tear_u0_um=z0_f, tear_phi0_rad=z0_f, tear_stagger_um=z0_f,
        tear_z_lo_um=z0_f, tear_z_hi_um=z0_f, tear_keep_below=z0_i, tear_jitter_um=z0_f,
    )


def empty_pockets() -> PocketBlockOp:
    """Return an empty ``PocketBlockOp`` with zero pockets."""
    z0_i = np.zeros(0, dtype=np.int32)
    z0_f = np.zeros(0, dtype=np.float64)
    z0_f3 = np.zeros((0, 3), dtype=np.float64)
    return PocketBlockOp(
        kind=z0_i, origin_xyz=z0_f3, e_hat=z0_f3, t_hat=z0_f3,
        s_in_um=z0_f, s_out_um=z0_f, half_t_um=z0_f, z_lo_um=z0_f, z_hi_um=z0_f,
        z_floor_um=z0_f, s_wall_um=z0_f, tan_repose=z0_f, ash_mu_scale=z0_f,
    )


def empty_overlays() -> OverlayBlock:
    """Return an empty ``OverlayBlock`` with breccia and rind disabled."""
    z0_i = np.zeros(0, dtype=np.int32)
    z0_f = np.zeros(0, dtype=np.float64)
    z0_f2 = np.zeros((0, 2), dtype=np.float64)
    z0_f3 = np.zeros((0, 3), dtype=np.float64)
    z0_fa = np.zeros((0, MAX_TONGUE_ARCS), dtype=np.float64)
    return OverlayBlock(
        tongue_cav_id=z0_i, tongue_wrap_id=z0_i, tongue_is_web=z0_i, tongue_n_arcs=z0_i,
        tongue_u_root=z0_f, tongue_z_lo=z0_f, tongue_z_hi=z0_f, tongue_thick_um=z0_f,
        arc_cx=z0_fa, arc_cy=z0_fa, arc_r=z0_fa, arc_th0=z0_fa, arc_dth=z0_fa, arc_s0=z0_fa,
        flake_cav_id=z0_i, flake_src_wrap=z0_i, flake_center_xyz=z0_f3,
        flake_rot_t=np.zeros((0, 3, 3), dtype=np.float64),
        flake_half_ab_um=z0_f2, flake_thick_um=z0_f, flake_curv_ab=z0_f2, flake_u0_v0=z0_f2,
        breccia_enabled=False, rind_enabled=False,
        rind_gap_um=120.0, rind_thick_um=80.0, rind_mu=1.55,
    )
