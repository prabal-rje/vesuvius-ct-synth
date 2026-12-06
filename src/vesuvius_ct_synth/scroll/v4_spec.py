"""V4 shattered-slab immutable data records, deterministic noise, and damage field.

Defines the compact Structure-of-Arrays (SoA) data model shared between the Python V4 reference
engine, ``KOBSCROLL03`` binary serialization, and the bit-identical C99 native kernel:
- Closed enums for fracture face kinds, void classes, block collapse modes, and ring-free folds.
- ``V4TreeNodes``, ``V4Leaves``, ``V4FoldTable``, ``V4EnvelopeTable``, ``V4BucketGrid``, and
  ``V4ShardsStack`` with exact resident byte accounting (``<= 4 MiB``).
- Exact SplitMix64 2D/3D smoothstep lattice noise (``v4_noise2_f64``, ``v4_noise3_f64``) matching
  C99 bit-for-bit, and the spatial damage field ``eval_damage_field_v4``.

File map:
- Enums & constants: face kinds, void classes, collapse modes, fold kernels, and bounds.
- Deterministic SplitMix64 lattice noise: bit-exact 2D and 3D smoothstep value noise.
- Damage & fracture length laws: spatially correlated damage field D(X) for both scroll families.
- Immutable SoA records: tree, leaves, folds, world-space polytope envelopes, buckets, and stack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Final, TypeGuard

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.spec import MorphologyFamily
from vesuvius_ct_synth.stateless_fields import FieldChannel, counter_hash_u64

# === Enums & constants ===

_INV_2P53: Final[float] = 1.0 / float(1 << 53)
_EPS: Final[float] = 1.0e-12
V4_MAX_TREE_DEPTH: Final[int] = 18
V4_MAX_LEAVES: Final[int] = 6_144
V4_MAX_STEPS_PER_FACE: Final[int] = 4
V4_MAX_ENV_PLANES: Final[int] = 18
V4_MAX_ADJ_NEIGHBORS: Final[int] = 32
V4_BUCKET_CELL_UM: Final[float] = 3_000.0
V4_STEP_WIDTH_UM: Final[float] = 25.0
V4_TRANS_STEP_LAM_W: Final[float] = 0.04


class V4FaceKind(IntEnum):
    """Four physical fracture surface families in the V4 binary fracture tree."""

    PLANE = 0  # Tier A Cartesian plane with 3-octave roughness & cavern scallops
    AXIAL = 1  # Tier A low-angle cross-axis break (angle to z_hat <= 25 deg)
    DELAM = 2  # Tier B sheet-peel surface along shared wrap boundary k + 1/2 + beta
    TRANS = 3  # Tier B radial stepped staircase crack running along wrap boundaries


class V4VoidKind(IntEnum):
    """Closed classification of every non-papyrus void region in V4 world space."""

    NONE = 0
    EXTERIOR = 1
    CAVERN = 2
    WEDGE = 3
    CRACK = 4
    CORE_BED = 5


class V4CollapseMode(IntEnum):
    """Kinematics mode assigned to each leaf cell during V4 collapse ordering."""

    EXTERIOR = 0
    INTACT = 1
    TILT = 2
    OVERTURN = 3
    PEEL = 4
    CONSUME = 5
    DETACH = 6


class V4FoldKind(IntEnum):
    """Ring-free cylindrical in-block fold kernel family."""

    NONE = 0
    CHEVRON = 1
    KINK = 2
    HOOK = 3


# === Deterministic SplitMix64 lattice noise ===


def _hash_u01_centered(
    seed: int,
    channel: FieldChannel,
    c0: NDArray[np.int64],
    c1: NDArray[np.int64],
    c2: NDArray[np.int64],
    salt: int,
) -> NDArray[np.float64]:
    """Map deterministic uint64 hashes to uniform [-1, 1] float64 values (matches C99)."""
    h = counter_hash_u64(seed, channel, c0, c1, c2, salt)
    u = (h >> np.uint64(11)).astype(np.float64) * _INV_2P53
    return 2.0 * u - 1.0


def v4_noise2_f64(
    seed: int,
    channel: FieldChannel,
    a_um: NDArray[np.float64],
    b_um: NDArray[np.float64],
    cell_um: float,
    salt: int,
) -> NDArray[np.float64]:
    """Evaluate C1 smoothstep 2D value noise in [-1, 1], bit-exact with C99.

    Examples:
        >>> x = np.array([100.0, 500.0], dtype=np.float64)
        >>> v = v4_noise2_f64(7, FieldChannel.V4_FACE_ROUGH, x, x, 800.0, 3)
        >>> bool(np.all((v >= -1.0) & (v <= 1.0)))
        True
    """
    inv_c = 1.0 / max(cell_um, _EPS)
    xa = a_um * inv_c
    xb = b_um * inv_c
    ia = np.floor(xa).astype(np.int64)
    ib = np.floor(xb).astype(np.int64)
    fa = xa - ia.astype(np.float64)
    fb = xb - ib.astype(np.float64)
    sa = fa * fa * (3.0 - 2.0 * fa)
    sb = fb * fb * (3.0 - 2.0 * fb)
    z0 = np.zeros_like(ia)
    v00 = _hash_u01_centered(seed, channel, ia, ib, z0, salt)
    v10 = _hash_u01_centered(seed, channel, ia + 1, ib, z0, salt)
    v01 = _hash_u01_centered(seed, channel, ia, ib + 1, z0, salt)
    v11 = _hash_u01_centered(seed, channel, ia + 1, ib + 1, z0, salt)
    c0 = v00 + sa * (v10 - v00)
    c1 = v01 + sa * (v11 - v01)
    return c0 + sb * (c1 - c0)


def v4_noise3_f64(
    seed: int,
    channel: FieldChannel,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    cell_um: float,
    salt: int,
) -> NDArray[np.float64]:
    """Evaluate C1 smoothstep 3D value noise in [-1, 1], bit-exact with C99.

    Examples:
        >>> x = np.array([1000.0, 4000.0], dtype=np.float64)
        >>> v = v4_noise3_f64(7, FieldChannel.V4_DAMAGE, x, x, x, 3000.0, 0)
        >>> bool(np.all((v >= -1.0) & (v <= 1.0)))
        True
    """
    inv_c = 1.0 / max(cell_um, _EPS)
    xx = x_um * inv_c
    yy = y_um * inv_c
    zz = z_um * inv_c
    ix = np.floor(xx).astype(np.int64)
    iy = np.floor(yy).astype(np.int64)
    iz = np.floor(zz).astype(np.int64)
    fx = xx - ix.astype(np.float64)
    fy = yy - iy.astype(np.float64)
    fz = zz - iz.astype(np.float64)
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    sz = fz * fz * (3.0 - 2.0 * fz)
    c000 = _hash_u01_centered(seed, channel, ix, iy, iz, salt)
    c100 = _hash_u01_centered(seed, channel, ix + 1, iy, iz, salt)
    c010 = _hash_u01_centered(seed, channel, ix, iy + 1, iz, salt)
    c110 = _hash_u01_centered(seed, channel, ix + 1, iy + 1, iz, salt)
    c001 = _hash_u01_centered(seed, channel, ix, iy, iz + 1, salt)
    c101 = _hash_u01_centered(seed, channel, ix + 1, iy, iz + 1, salt)
    c011 = _hash_u01_centered(seed, channel, ix, iy + 1, iz + 1, salt)
    c111 = _hash_u01_centered(seed, channel, ix + 1, iy + 1, iz + 1, salt)
    x00 = c000 + sx * (c100 - c000)
    x10 = c010 + sx * (c110 - c010)
    x01 = c001 + sx * (c101 - c001)
    x11 = c011 + sx * (c111 - c011)
    y0 = x00 + sy * (x10 - x00)
    y1 = x01 + sy * (x11 - x01)
    return y0 + sz * (y1 - y0)


def _sm64_mix_scalar(x: int) -> int:
    m64 = 0xFFFFFFFFFFFFFFFF
    z = (x + 0x9E3779B97F4A7C15) & m64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & m64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & m64
    return (z ^ (z >> 31)) & m64


def _hash_u01_centered_scalar(
    seed: int, ch: int, c0: int, c1: int, c2: int, salt: int
) -> float:
    m64 = 0xFFFFFFFFFFFFFFFF
    s = seed & m64
    s = _sm64_mix_scalar(s ^ (ch & m64))
    s = _sm64_mix_scalar(s ^ (c0 & m64))
    s = _sm64_mix_scalar(s ^ (c1 & m64))
    s = _sm64_mix_scalar(s ^ (c2 & m64))
    h = _sm64_mix_scalar(s ^ (salt & m64))
    return 2.0 * (float(h >> 11) * _INV_2P53) - 1.0


def v4_noise3_scalar(
    seed: int,
    channel: FieldChannel,
    x_um: float,
    y_um: float,
    z_um: float,
    cell_um: float,
    salt: int,
) -> float:
    """Scalar C1 smoothstep 3D value noise in [-1, 1], bit-exact with ``v4_noise3_pt``.

    Examples:
        >>> v = v4_noise3_scalar(7, FieldChannel.V4_DAMAGE, 1200.0, 2300.0, 3400.0, 3000.0, 0)
        >>> -1.0 <= v <= 1.0
        True
    """
    inv_c = 1.0 / max(cell_um, _EPS)
    xx, yy, zz = x_um * inv_c, y_um * inv_c, z_um * inv_c
    ix, iy, iz = int(math.floor(xx)), int(math.floor(yy)), int(math.floor(zz))
    fx, fy, fz = xx - float(ix), yy - float(iy), zz - float(iz)
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    sz = fz * fz * (3.0 - 2.0 * fz)
    ch = int(channel)
    c000 = _hash_u01_centered_scalar(seed, ch, ix, iy, iz, salt)
    c100 = _hash_u01_centered_scalar(seed, ch, ix + 1, iy, iz, salt)
    c010 = _hash_u01_centered_scalar(seed, ch, ix, iy + 1, iz, salt)
    c110 = _hash_u01_centered_scalar(seed, ch, ix + 1, iy + 1, iz, salt)
    c001 = _hash_u01_centered_scalar(seed, ch, ix, iy, iz + 1, salt)
    c101 = _hash_u01_centered_scalar(seed, ch, ix + 1, iy, iz + 1, salt)
    c011 = _hash_u01_centered_scalar(seed, ch, ix, iy + 1, iz + 1, salt)
    c111 = _hash_u01_centered_scalar(seed, ch, ix + 1, iy + 1, iz + 1, salt)
    x00 = c000 + sx * (c100 - c000)
    x10 = c010 + sx * (c110 - c010)
    x01 = c001 + sx * (c101 - c001)
    x11 = c011 + sx * (c111 - c011)
    y0 = x00 + sy * (x10 - x00)
    y1 = x01 + sy * (x11 - x01)
    return y0 + sz * (y1 - y0)


# === Damage & fracture length laws ===


@dataclass(frozen=True, slots=True)
class V4DamageConfig:
    """Family-level damage field and fracture-scale law parameters."""

    d0: float
    d1: float
    d_ext: float
    d_core: float
    d_tip: float
    l_max_um: float
    l_min_um: float
    w_pk_min: int
    w_pk_span: float


V4_DAMAGE_0814: Final[V4DamageConfig] = V4DamageConfig(
    d0=0.45,
    d1=0.14,
    d_ext=0.28,
    d_core=0.45,
    d_tip=0.0,
    l_max_um=13_500.0,
    l_min_um=3_000.0,
    w_pk_min=9,
    w_pk_span=22.0,
)

V4_DAMAGE_0009B: Final[V4DamageConfig] = V4DamageConfig(
    d0=0.22,
    d1=0.12,
    d_ext=0.20,
    d_core=0.25,
    d_tip=0.55,
    l_max_um=12_000.0,
    l_min_um=1_800.0,
    w_pk_min=4,
    w_pk_span=10.0,
)


def damage_config_for(family: MorphologyFamily) -> V4DamageConfig:
    """Return the calibrated V4 damage configuration for ``family``."""
    match family:
        case MorphologyFamily.CYLINDER:
            return V4_DAMAGE_0814
        case MorphologyFamily.PANCAKE:
            return V4_DAMAGE_0009B


def eval_damage_field_v4(
    seed: int,
    family: MorphologyFamily,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    r_ref_um: NDArray[np.float64],
    *,
    r_outer_um: float,
    x_center_um: float,
    x_half_span_um: float,
) -> NDArray[np.float64]:
    """Evaluate spatial fracture damage ``D(X) in [0, 1]`` for intact scroll points."""
    cfg = damage_config_for(family)
    n3 = v4_noise3_f64(seed, FieldChannel.V4_DAMAGE, x_um, y_um, z_um, 14_000.0, 0)
    delta_ext = np.maximum(0.0, r_outer_um - r_ref_um)
    d_val = (
        cfg.d0
        + cfg.d1 * n3
        + cfg.d_ext * np.exp(-delta_ext / 2_500.0)
        + cfg.d_core * np.exp(-np.maximum(0.0, r_ref_um) / 3_000.0)
    )
    if cfg.d_tip > 0.0:
        delta_tip = np.maximum(0.0, x_half_span_um - np.abs(x_um - x_center_um))
        d_val = d_val + cfg.d_tip * np.exp(-delta_tip / 4_000.0)
    return np.clip(d_val, 0.0, 1.0)


def target_cell_size_um(family: MorphologyFamily, damage: float) -> float:
    """Target block length scale ``L(D) = L_max*(1 - D)^1.5 + L_min`` in micrometres."""
    cfg = damage_config_for(family)
    one_m_d = max(0.0, min(1.0, 1.0 - damage))
    return cfg.l_max_um * math.pow(one_m_d, 1.5) + cfg.l_min_um


def target_packet_wraps(family: MorphologyFamily, damage: float) -> int:
    """Target wrap packet thickness ``W_pk(D)`` before a DELAM peel split."""
    cfg = damage_config_for(family)
    one_m_d = max(0.0, min(1.0, 1.0 - damage))
    return max(cfg.w_pk_min, int(round(float(cfg.w_pk_min) + cfg.w_pk_span * one_m_d * one_m_d)))


# === Immutable SoA records ===


@dataclass(frozen=True, slots=True)
class V4TreeNodes:
    """Compact SoA binary fracture tree internal nodes (``N_nodes = M - 1``)."""

    kind: NDArray[np.int8]  # (N,) V4FaceKind
    left_child: NDArray[np.int32]  # (N,) >=0 internal node, <0 leaf (~idx)
    right_child: NDArray[np.int32]  # (N,) >=0 internal node, <0 leaf (~idx)
    parent: NDArray[np.int32]  # (N,) -1 for root
    parent_side: NDArray[np.int8]  # (N,) 0=left, 1=right
    leaf_lo: NDArray[np.int32]  # (N,) inclusive DFS leaf range start
    leaf_hi: NDArray[np.int32]  # (N,) exclusive DFS leaf range end
    depth: NDArray[np.int8]  # (N,)
    has_tier_b_below: NDArray[np.int8]  # (N,) 1 if subtree contains DELAM/TRANS
    normal: NDArray[np.float64]  # (N, 3) unit normal (PLANE/AXIAL)
    offset: NDArray[np.float64]  # (N,) c_j (PLANE/AXIAL), k_j (DELAM), phi_j (TRANS)
    e1: NDArray[np.float32]  # (N, 3) face tangent 1
    e2: NDArray[np.float32]  # (N, 3) face tangent 2
    r_ref_scale: NDArray[np.float32]  # (N,) local pitch p_j (DELAM/TRANS)
    step_count: NDArray[np.int8]  # (N,) 0..4 steps on Tier B face
    step_pos: NDArray[np.float32]  # (N, 4) phi_i (DELAM) or lam_i (TRANS)
    step_amp: NDArray[np.float32]  # (N, 4) sigma_i (DELAM) or ds_i um (TRANS)
    rough_amp: NDArray[np.float32]  # (N,) A_j um
    rough_cell: NDArray[np.float32]  # (N,) c_j um
    scallop_amp: NDArray[np.float32]  # (N,) S_j um
    scallop_wl: NDArray[np.float32]  # (N,) lambda_j um
    scallop_phase: NDArray[np.float32]  # (N,) psi_j rad
    gap_g0: NDArray[np.float32]  # (N,) aperture g0_j um

    @property
    def count(self) -> int:
        return int(self.kind.size)

    def nbytes(self) -> int:
        arrs: tuple[NDArray[np.generic], ...] = (
            self.kind, self.left_child, self.right_child, self.parent, self.parent_side,
            self.leaf_lo, self.leaf_hi, self.depth, self.has_tier_b_below,
            self.normal, self.offset, self.e1, self.e2, self.r_ref_scale,
            self.step_count, self.step_pos, self.step_amp, self.rough_amp,
            self.rough_cell, self.scallop_amp, self.scallop_wl, self.scallop_phase, self.gap_g0,
        )
        return sum(int(a.nbytes) for a in arrs)


@dataclass(frozen=True, slots=True)
class V4FoldTable:
    """Ring-free cylindrical disharmonic fold records stored ONLY for folded material leaves."""

    kind0: NDArray[np.int8]  # (F,) V4FoldKind for lobe 0
    kind1: NDArray[np.int8]  # (F,) V4FoldKind for lobe 1 (0 if unused)
    origin: NDArray[np.float64]  # (F, 3) o_m in intact space P
    eta_hat: NDArray[np.float64]  # (F, 3) mean sheet normal
    xi_hat: NDArray[np.float64]  # (F, 3) in-sheet profile axis (eta x zeta)
    zeta_hat: NDArray[np.float64]  # (F, 3) cylindrical hinge axis
    a0: NDArray[np.float64]  # (F,) constant amplitude A0 (um)
    a1: NDArray[np.float64]  # (F,) disharmonic taper A1 (dimensionless, |A1|*max|f| <= 0.6)
    amp0: NDArray[np.float64]  # (F,) lobe 0 weight
    xi0: NDArray[np.float64]  # (F,) lobe 0 center (um)
    w0: NDArray[np.float64]  # (F,) lobe 0 width (um)
    amp1: NDArray[np.float64]  # (F,) lobe 1 weight
    xi1: NDArray[np.float64]  # (F,) lobe 1 center (um)
    w1: NDArray[np.float64]  # (F,) lobe 1 width (um)
    shear_b: NDArray[np.float64]  # (F,) overturn shear B (um)
    q0: NDArray[np.float64]  # (F,) shear center (um)
    wg: NDArray[np.float64]  # (F,) shear width (um)

    @property
    def count(self) -> int:
        return int(self.kind0.size)

    def nbytes(self) -> int:
        arrs: tuple[NDArray[np.generic], ...] = (
            self.kind0, self.kind1, self.origin, self.eta_hat, self.xi_hat, self.zeta_hat,
            self.a0, self.a1, self.amp0, self.xi0, self.w0,
            self.amp1, self.xi1, self.w1, self.shear_b, self.q0, self.wg,
        )
        return sum(int(a.nbytes) for a in arrs)


@dataclass(frozen=True, slots=True)
class V4Leaves:
    """Compact SoA leaf table (material blocks and free/consumed/exterior cells)."""

    mode: NDArray[np.int8]  # (M,) V4CollapseMode
    void_kind: NDArray[np.int8]  # (M,) V4VoidKind for free cells
    is_ext_conn: NDArray[np.int8]  # (M,) 1 if 3D-connected to exterior air (hole-fill switch)
    has_motion: NDArray[np.int8]  # (M,) 0 if R=I, t=0, fold=-1 (fast identity path)
    owner: NDArray[np.int32]  # (M,) m for material leaves, owner(l) or -1 for free leaves
    parent_node: NDArray[np.int32]  # (M,) immediate parent internal node
    parent_side: NDArray[np.int8]  # (M,) 0=left, 1=right
    depth: NDArray[np.int8]  # (M,) tree depth
    fault_side_mask: NDArray[np.uint32]  # (M,) bitmask of left/right decisions from root
    fold_idx: NDArray[np.int32]  # (M,) index into V4FoldTable or -1
    env_offset: NDArray[np.int32]  # (M,) start offset in V4EnvelopeTable.planes
    env_count: NDArray[np.int16]  # (M,) plane count <= 10
    adj_offset: NDArray[np.int32]  # (M,) start offset in adj_leaves CSR
    adj_count: NDArray[np.int16]  # (M,) neighbor material leaf count <= 32
    damage: NDArray[np.float32]  # (M,) mean D(X) in [0, 1]
    enclosure: NDArray[np.float32]  # (M,) fraction of neighbors that are material
    fill_frac: NDArray[np.float32]  # (M,) gravity cavity breccia fill fraction phi_c
    vis_frac: NDArray[np.float32]  # (M,) certified visible material share nu_m
    centroid: NDArray[np.float32]  # (M, 3) world centroid o_c (um)
    bbox_lo: NDArray[np.float32]  # (M, 3) conservative world AABB min (um)
    bbox_hi: NDArray[np.float32]  # (M, 3) conservative world AABB max (um)
    rot_m: NDArray[np.float64]  # (M, 3, 3) exact orthonormal forward rotation R_m
    trans_m: NDArray[np.float64]  # (M, 3) forward translation t_m (um)

    @property
    def count(self) -> int:
        return int(self.mode.size)

    def nbytes(self) -> int:
        arrs: tuple[NDArray[np.generic], ...] = (
            self.mode, self.void_kind, self.is_ext_conn, self.has_motion, self.owner,
            self.parent_node, self.parent_side, self.depth, self.fault_side_mask,
            self.fold_idx, self.env_offset, self.env_count, self.adj_offset, self.adj_count,
            self.damage, self.enclosure, self.fill_frac, self.vis_frac,
            self.centroid, self.bbox_lo, self.bbox_hi, self.rot_m, self.trans_m,
        )
        return sum(int(a.nbytes) for a in arrs)


@dataclass(frozen=True, slots=True)
class V4EnvelopeTable:
    """World-space rounded-polytope envelope planes ``(nx, ny, nz, d)`` per material block."""

    planes: NDArray[np.float32]  # (P, 4) dot(n, x) - d <= 0 inside block

    def nbytes(self) -> int:
        return int(self.planes.nbytes)


@dataclass(frozen=True, slots=True)
class V4BucketGrid:
    """Uniform 3-mm world spatial bucket entry grid into the fracture tree."""

    origin_xyz: tuple[float, float, float]
    cell_um: float
    dims_zyx: tuple[int, int, int]
    entry_node: NDArray[np.int16]  # (Nz*Ny*Nx,) >=0 internal node, <0 leaf (~idx)

    def nbytes(self) -> int:
        return int(self.entry_node.nbytes)


@dataclass(frozen=True, slots=True)
class V4ShardsStack:
    """Complete immutable V4 shattered-slab geometry, mask, and damage container."""

    enabled: bool
    seed: int
    is_pancake: bool
    gravity_dir: tuple[float, float, float]
    r_d0_um: float
    r_c0_um: float
    use_hole_fill_mask: bool
    enable_v4_damage: bool
    nodes: V4TreeNodes
    leaves: V4Leaves
    folds: V4FoldTable
    envelopes: V4EnvelopeTable
    adj_leaves: NDArray[np.int32]
    buckets: V4BucketGrid
    build_lost_frac: float = 0.0
    build_intact_area_frac: float = 1.0
    build_max_ring_cert: float = 0.0
    build_min_fold_det: float = 1.0

    def nbytes(self) -> int:
        if not self.enabled:
            return 0
        return (
            self.nodes.nbytes()
            + self.leaves.nbytes()
            + self.folds.nbytes()
            + self.envelopes.nbytes()
            + int(self.adj_leaves.nbytes)
            + self.buckets.nbytes()
        )


def empty_v4_shards_stack(seed: int = 0, is_pancake: bool = False) -> V4ShardsStack:
    """Construct a disabled zero-byte V4 stack placeholder for V3 compatibility."""
    return V4ShardsStack(
        enabled=False,
        seed=seed,
        is_pancake=is_pancake,
        gravity_dir=(0.0, 1.0, 0.0),
        r_d0_um=280.0,
        r_c0_um=900.0,
        use_hole_fill_mask=False,
        enable_v4_damage=False,
        nodes=V4TreeNodes(
            kind=np.empty(0, dtype=np.int8),
            left_child=np.empty(0, dtype=np.int32),
            right_child=np.empty(0, dtype=np.int32),
            parent=np.empty(0, dtype=np.int32),
            parent_side=np.empty(0, dtype=np.int8),
            leaf_lo=np.empty(0, dtype=np.int32),
            leaf_hi=np.empty(0, dtype=np.int32),
            depth=np.empty(0, dtype=np.int8),
            has_tier_b_below=np.empty(0, dtype=np.int8),
            normal=np.empty((0, 3), dtype=np.float64),
            offset=np.empty(0, dtype=np.float64),
            e1=np.empty((0, 3), dtype=np.float32),
            e2=np.empty((0, 3), dtype=np.float32),
            r_ref_scale=np.empty(0, dtype=np.float32),
            step_count=np.empty(0, dtype=np.int8),
            step_pos=np.empty((0, V4_MAX_STEPS_PER_FACE), dtype=np.float32),
            step_amp=np.empty((0, V4_MAX_STEPS_PER_FACE), dtype=np.float32),
            rough_amp=np.empty(0, dtype=np.float32),
            rough_cell=np.empty(0, dtype=np.float32),
            scallop_amp=np.empty(0, dtype=np.float32),
            scallop_wl=np.empty(0, dtype=np.float32),
            scallop_phase=np.empty(0, dtype=np.float32),
            gap_g0=np.empty(0, dtype=np.float32),
        ),
        leaves=V4Leaves(
            mode=np.empty(0, dtype=np.int8),
            void_kind=np.empty(0, dtype=np.int8),
            is_ext_conn=np.empty(0, dtype=np.int8),
            has_motion=np.empty(0, dtype=np.int8),
            owner=np.empty(0, dtype=np.int32),
            parent_node=np.empty(0, dtype=np.int32),
            parent_side=np.empty(0, dtype=np.int8),
            depth=np.empty(0, dtype=np.int8),
            fault_side_mask=np.empty(0, dtype=np.uint32),
            fold_idx=np.empty(0, dtype=np.int32),
            env_offset=np.empty(0, dtype=np.int32),
            env_count=np.empty(0, dtype=np.int16),
            adj_offset=np.empty(0, dtype=np.int32),
            adj_count=np.empty(0, dtype=np.int16),
            damage=np.empty(0, dtype=np.float32),
            enclosure=np.empty(0, dtype=np.float32),
            fill_frac=np.empty(0, dtype=np.float32),
            vis_frac=np.empty(0, dtype=np.float32),
            centroid=np.empty((0, 3), dtype=np.float32),
            bbox_lo=np.empty((0, 3), dtype=np.float32),
            bbox_hi=np.empty((0, 3), dtype=np.float32),
            rot_m=np.empty((0, 3, 3), dtype=np.float64),
            trans_m=np.empty((0, 3), dtype=np.float64),
        ),
        folds=V4FoldTable(
            kind0=np.empty(0, dtype=np.int8),
            kind1=np.empty(0, dtype=np.int8),
            origin=np.empty((0, 3), dtype=np.float64),
            eta_hat=np.empty((0, 3), dtype=np.float64),
            xi_hat=np.empty((0, 3), dtype=np.float64),
            zeta_hat=np.empty((0, 3), dtype=np.float64),
            a0=np.empty(0, dtype=np.float64),
            a1=np.empty(0, dtype=np.float64),
            amp0=np.empty(0, dtype=np.float64),
            xi0=np.empty(0, dtype=np.float64),
            w0=np.empty(0, dtype=np.float64),
            amp1=np.empty(0, dtype=np.float64),
            xi1=np.empty(0, dtype=np.float64),
            w1=np.empty(0, dtype=np.float64),
            shear_b=np.empty(0, dtype=np.float64),
            q0=np.empty(0, dtype=np.float64),
            wg=np.empty(0, dtype=np.float64),
        ),
        envelopes=V4EnvelopeTable(planes=np.empty((0, 4), dtype=np.float32)),
        adj_leaves=np.empty(0, dtype=np.int32),
        buckets=V4BucketGrid(
            origin_xyz=(0.0, 0.0, 0.0),
            cell_um=V4_BUCKET_CELL_UM,
            dims_zyx=(0, 0, 0),
            entry_node=np.empty(0, dtype=np.int16),
        ),
    )


# === Lossless KOBSCROLL03 serialization ===

V4ArrType = (
    NDArray[np.float64]
    | NDArray[np.float32]
    | NDArray[np.int32]
    | NDArray[np.int16]
    | NDArray[np.int8]
    | NDArray[np.uint32]
)


def v4_shards_to_meta_and_arrays(
    shards: V4ShardsStack,
) -> tuple[dict[str, object], dict[str, V4ArrType]]:
    """Serialize ``V4ShardsStack`` scalars and contiguous SoA arrays for ``KOBSCROLL03``."""
    meta: dict[str, object] = {
        "enabled": shards.enabled,
        "seed": shards.seed,
        "is_pancake": shards.is_pancake,
        "gravity_dir": list(shards.gravity_dir),
        "r_d0_um": shards.r_d0_um,
        "r_c0_um": shards.r_c0_um,
        "use_hole_fill_mask": shards.use_hole_fill_mask,
        "enable_v4_damage": shards.enable_v4_damage,
        "bkt_origin": list(shards.buckets.origin_xyz),
        "bkt_cell_um": shards.buckets.cell_um,
        "bkt_dims": list(shards.buckets.dims_zyx),
        "build_lost_frac": shards.build_lost_frac,
        "build_intact_area_frac": shards.build_intact_area_frac,
        "build_max_ring_cert": shards.build_max_ring_cert,
        "build_min_fold_det": shards.build_min_fold_det,
    }
    n, lv, fl = shards.nodes, shards.leaves, shards.folds
    arrs: dict[str, V4ArrType] = {
        "v4_nk": n.kind, "v4_nl": n.left_child, "v4_nr": n.right_child,
        "v4_np": n.parent, "v4_nps": n.parent_side, "v4_nlo": n.leaf_lo, "v4_nhi": n.leaf_hi,
        "v4_nd": n.depth, "v4_ntb": n.has_tier_b_below, "v4_nn": n.normal, "v4_no": n.offset,
        "v4_ne1": n.e1, "v4_ne2": n.e2, "v4_nrs": n.r_ref_scale, "v4_nsc": n.step_count,
        "v4_nsp": n.step_pos, "v4_nsa": n.step_amp, "v4_nra": n.rough_amp,
        "v4_nrc": n.rough_cell, "v4_nsca": n.scallop_amp, "v4_nscw": n.scallop_wl,
        "v4_nscp": n.scallop_phase, "v4_ng0": n.gap_g0,
        "v4_lm": lv.mode, "v4_lvk": lv.void_kind, "v4_lec": lv.is_ext_conn,
        "v4_lhm": lv.has_motion, "v4_low": lv.owner, "v4_lpn": lv.parent_node,
        "v4_lps": lv.parent_side, "v4_ld": lv.depth, "v4_lfm": lv.fault_side_mask,
        "v4_lfi": lv.fold_idx, "v4_leo": lv.env_offset, "v4_len": lv.env_count,
        "v4_lao": lv.adj_offset, "v4_lac": lv.adj_count, "v4_ldg": lv.damage,
        "v4_lenc": lv.enclosure, "v4_lff": lv.fill_frac, "v4_lvf": lv.vis_frac,
        "v4_lc": lv.centroid, "v4_lblo": lv.bbox_lo, "v4_lbhi": lv.bbox_hi,
        "v4_lr": lv.rot_m, "v4_lt": lv.trans_m,
        "v4_fk0": fl.kind0, "v4_fk1": fl.kind1, "v4_fo": fl.origin,
        "v4_fe": fl.eta_hat, "v4_fx": fl.xi_hat, "v4_fz": fl.zeta_hat,
        "v4_fa0": fl.a0, "v4_fa1": fl.a1, "v4_fmp0": fl.amp0, "v4_fx0": fl.xi0,
        "v4_fw0": fl.w0, "v4_fmp1": fl.amp1, "v4_fx1": fl.xi1, "v4_fw1": fl.w1,
        "v4_fsb": fl.shear_b, "v4_fq0": fl.q0, "v4_fwg": fl.wg,
        "v4_ep": shards.envelopes.planes, "v4_adj": shards.adj_leaves,
        "v4_bkt": shards.buckets.entry_node,
    }
    return meta, arrs


def _is_obj_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def v4_shards_from_meta_and_npz(
    meta: dict[str, object],
    zf: object,
) -> V4ShardsStack:
    """Restore ``V4ShardsStack`` losslessly from ``KOBSCROLL03`` JSON metadata and NPZ handle."""
    assert hasattr(zf, "__getitem__")

    def _get(key: str) -> object:
        return zf[key]  # type: ignore[index]

    def _f(k: str) -> float:
        v = meta[k]
        assert isinstance(v, (int, float))
        return float(v)

    def _i(k: str) -> int:
        v = meta[k]
        assert isinstance(v, int) and not isinstance(v, bool)
        return v

    def _b(k: str) -> bool:
        v = meta[k]
        assert isinstance(v, bool)
        return v

    def _t3f(k: str) -> tuple[float, float, float]:
        v = meta[k]
        assert _is_obj_list(v) and len(v) == 3
        a, b, c = v[0], v[1], v[2]
        assert isinstance(a, (int, float)) and isinstance(b, (int, float))
        assert isinstance(c, (int, float))
        return (float(a), float(b), float(c))

    def _t3i(k: str) -> tuple[int, int, int]:
        v = meta[k]
        assert _is_obj_list(v) and len(v) == 3
        a, b, c = v[0], v[1], v[2]
        assert isinstance(a, int) and isinstance(b, int) and isinstance(c, int)
        return (a, b, c)

    nodes = V4TreeNodes(
        kind=np.asarray(_get("v4_nk"), dtype=np.int8),
        left_child=np.asarray(_get("v4_nl"), dtype=np.int32),
        right_child=np.asarray(_get("v4_nr"), dtype=np.int32),
        parent=np.asarray(_get("v4_np"), dtype=np.int32),
        parent_side=np.asarray(_get("v4_nps"), dtype=np.int8),
        leaf_lo=np.asarray(_get("v4_nlo"), dtype=np.int32),
        leaf_hi=np.asarray(_get("v4_nhi"), dtype=np.int32),
        depth=np.asarray(_get("v4_nd"), dtype=np.int8),
        has_tier_b_below=np.asarray(_get("v4_ntb"), dtype=np.int8),
        normal=np.asarray(_get("v4_nn"), dtype=np.float64),
        offset=np.asarray(_get("v4_no"), dtype=np.float64),
        e1=np.asarray(_get("v4_ne1"), dtype=np.float32),
        e2=np.asarray(_get("v4_ne2"), dtype=np.float32),
        r_ref_scale=np.asarray(_get("v4_nrs"), dtype=np.float32),
        step_count=np.asarray(_get("v4_nsc"), dtype=np.int8),
        step_pos=np.asarray(_get("v4_nsp"), dtype=np.float32),
        step_amp=np.asarray(_get("v4_nsa"), dtype=np.float32),
        rough_amp=np.asarray(_get("v4_nra"), dtype=np.float32),
        rough_cell=np.asarray(_get("v4_nrc"), dtype=np.float32),
        scallop_amp=np.asarray(_get("v4_nsca"), dtype=np.float32),
        scallop_wl=np.asarray(_get("v4_nscw"), dtype=np.float32),
        scallop_phase=np.asarray(_get("v4_nscp"), dtype=np.float32),
        gap_g0=np.asarray(_get("v4_ng0"), dtype=np.float32),
    )
    leaves = V4Leaves(
        mode=np.asarray(_get("v4_lm"), dtype=np.int8),
        void_kind=np.asarray(_get("v4_lvk"), dtype=np.int8),
        is_ext_conn=np.asarray(_get("v4_lec"), dtype=np.int8),
        has_motion=np.asarray(_get("v4_lhm"), dtype=np.int8),
        owner=np.asarray(_get("v4_low"), dtype=np.int32),
        parent_node=np.asarray(_get("v4_lpn"), dtype=np.int32),
        parent_side=np.asarray(_get("v4_lps"), dtype=np.int8),
        depth=np.asarray(_get("v4_ld"), dtype=np.int8),
        fault_side_mask=np.asarray(_get("v4_lfm"), dtype=np.uint32),
        fold_idx=np.asarray(_get("v4_lfi"), dtype=np.int32),
        env_offset=np.asarray(_get("v4_leo"), dtype=np.int32),
        env_count=np.asarray(_get("v4_len"), dtype=np.int16),
        adj_offset=np.asarray(_get("v4_lao"), dtype=np.int32),
        adj_count=np.asarray(_get("v4_lac"), dtype=np.int16),
        damage=np.asarray(_get("v4_ldg"), dtype=np.float32),
        enclosure=np.asarray(_get("v4_lenc"), dtype=np.float32),
        fill_frac=np.asarray(_get("v4_lff"), dtype=np.float32),
        vis_frac=np.asarray(_get("v4_lvf"), dtype=np.float32),
        centroid=np.asarray(_get("v4_lc"), dtype=np.float32),
        bbox_lo=np.asarray(_get("v4_lblo"), dtype=np.float32),
        bbox_hi=np.asarray(_get("v4_lbhi"), dtype=np.float32),
        rot_m=np.asarray(_get("v4_lr"), dtype=np.float64),
        trans_m=np.asarray(_get("v4_lt"), dtype=np.float64),
    )
    folds = V4FoldTable(
        kind0=np.asarray(_get("v4_fk0"), dtype=np.int8),
        kind1=np.asarray(_get("v4_fk1"), dtype=np.int8),
        origin=np.asarray(_get("v4_fo"), dtype=np.float64),
        eta_hat=np.asarray(_get("v4_fe"), dtype=np.float64),
        xi_hat=np.asarray(_get("v4_fx"), dtype=np.float64),
        zeta_hat=np.asarray(_get("v4_fz"), dtype=np.float64),
        a0=np.asarray(_get("v4_fa0"), dtype=np.float64),
        a1=np.asarray(_get("v4_fa1"), dtype=np.float64),
        amp0=np.asarray(_get("v4_fmp0"), dtype=np.float64),
        xi0=np.asarray(_get("v4_fx0"), dtype=np.float64),
        w0=np.asarray(_get("v4_fw0"), dtype=np.float64),
        amp1=np.asarray(_get("v4_fmp1"), dtype=np.float64),
        xi1=np.asarray(_get("v4_fx1"), dtype=np.float64),
        w1=np.asarray(_get("v4_fw1"), dtype=np.float64),
        shear_b=np.asarray(_get("v4_fsb"), dtype=np.float64),
        q0=np.asarray(_get("v4_fq0"), dtype=np.float64),
        wg=np.asarray(_get("v4_fwg"), dtype=np.float64),
    )
    return V4ShardsStack(
        enabled=_b("enabled"),
        seed=_i("seed"),
        is_pancake=_b("is_pancake"),
        gravity_dir=_t3f("gravity_dir"),
        r_d0_um=_f("r_d0_um"),
        r_c0_um=_f("r_c0_um"),
        use_hole_fill_mask=_b("use_hole_fill_mask"),
        enable_v4_damage=_b("enable_v4_damage"),
        nodes=nodes,
        leaves=leaves,
        folds=folds,
        envelopes=V4EnvelopeTable(planes=np.asarray(_get("v4_ep"), dtype=np.float32)),
        adj_leaves=np.asarray(_get("v4_adj"), dtype=np.int32),
        buckets=V4BucketGrid(
            origin_xyz=_t3f("bkt_origin"),
            cell_um=_f("bkt_cell_um"),
            dims_zyx=_t3i("bkt_dims"),
            entry_node=np.asarray(_get("v4_bkt"), dtype=np.int16),
        ),
        build_lost_frac=_f("build_lost_frac"),
        build_intact_area_frac=_f("build_intact_area_frac"),
        build_max_ring_cert=_f("build_max_ring_cert"),
        build_min_fold_det=_f("build_min_fold_det"),
    )
