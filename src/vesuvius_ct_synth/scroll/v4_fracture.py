"""V4 binary fracture tree builder, 4-kind rough/scalloped faces, and 3-mm bucket grid.

Partitions the intact scroll bounding box (including exterior air around the scroll) using a
deterministic binary tree ``T`` of depth ``<= 14`` and ``M <= 6,144`` leaves:
- Four physical fracture face kinds: ``PLANE``, ``AXIAL`` (Tier A Cartesian), ``DELAM`` (Tier B
  wrap-boundary peel with step jumps), and ``TRANS`` (Tier B radial stepped staircase crack).
- Three-octave SplitMix64 roughness plus cavern-facing scallops, bit-identical to C99.
- Spatial damage-driven block length ``L(D)`` and packet thickness ``W_pk(D)`` plus the ring-free
  build certificate ``delta_theta * L_m / (8 * p) <= 1``.
- Uniform 3-mm conservative bucket entry grid (``~40 KiB``) skipping top-level Tier A tests in O(1).

File map:
- Face evaluation primitives: shared exact h_j(X) evaluator for all 4 face kinds.
- Tree builder internals: sample generation, split-rule selection, and DFS leaf renumbering.
- Public builder API: build_v4_fracture_tree and build_v4_bucket_grid.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.intact import intact_forward_xyz
from vesuvius_ct_synth.scroll.kinematics import ScrollKinematics
from vesuvius_ct_synth.scroll.spec import MorphologyFamily
from vesuvius_ct_synth.scroll.stack_ops import eval_shared_beta_grad_vec
from vesuvius_ct_synth.scroll.v4_spec import (
    V4_BUCKET_CELL_UM,
    V4_MAX_LEAVES,
    V4_MAX_STEPS_PER_FACE,
    V4_MAX_TREE_DEPTH,
    V4_STEP_WIDTH_UM,
    V4_TRANS_STEP_LAM_W,
    V4BucketGrid,
    V4FaceKind,
    V4TreeNodes,
    eval_damage_field_v4,
    target_cell_size_um,
    target_packet_wraps,
    v4_noise2_f64,
)
from vesuvius_ct_synth.stateless_fields import FieldChannel

# === Face evaluation primitives ===

_TWO_PI: Final[float] = 2.0 * math.pi
_PI: Final[float] = math.pi
_EPS: Final[float] = 1.0e-12
_ROUGH_MACRO_WEIGHT: Final[float] = 1.75
_ROUGH_MACRO_CELL_SCALE: Final[float] = 3.2
_ROUGH_WEIGHTS: Final[tuple[float, float, float]] = (
    1.0,
    math.pow(2.0, -0.7),
    math.pow(2.0, -1.4),
)
_ROUGH_BOUND_SUM: Final[float] = (
    _ROUGH_MACRO_WEIGHT + _ROUGH_WEIGHTS[0] + _ROUGH_WEIGHTS[1] + _ROUGH_WEIGHTS[2]
)
_TRANS_MAX_PHI_SPAN: Final[float] = 2.15  # rad (< 123 deg keeps wrap_pi far from +/-pi cut)


def wrap_pi_vec(angle_rad: NDArray[np.float64]) -> NDArray[np.float64]:
    """Wrap angles into ``[-pi, pi)``."""
    return np.mod(angle_rad + _PI, _TWO_PI) - _PI


def eval_face_roughness_vec(
    seed: int,
    node_idx: int,
    a_um: NDArray[np.float64],
    b_um: NDArray[np.float64],
    *,
    rough_amp: float,
    rough_cell: float,
    scallop_amp: float,
    scallop_wl: float,
    scallop_phase: float,
) -> NDArray[np.float64]:
    """Evaluate 4-octave (macro-curved + 3-octave jagged) roughness plus cavern scallops (um)."""
    rho = np.zeros_like(a_um, dtype=np.float64)
    if rough_amp > 0.0 and rough_cell > 1.0:
        n_mac = v4_noise2_f64(
            seed,
            FieldChannel.V4_FACE_ROUGH,
            a_um,
            b_um,
            rough_cell * _ROUGH_MACRO_CELL_SCALE,
            16 * node_idx + 3,
        )
        rho = rho + (rough_amp * _ROUGH_MACRO_WEIGHT) * n_mac
        for oct_i in range(3):
            cell_o = rough_cell / float(1 << oct_i)
            n2 = v4_noise2_f64(
                seed, FieldChannel.V4_FACE_ROUGH, a_um, b_um, cell_o, 16 * node_idx + oct_i
            )
            rho = rho + (rough_amp * _ROUGH_WEIGHTS[oct_i]) * n2
    if scallop_amp > 0.0 and scallop_wl > 1.0:
        s_val = np.abs(np.sin(_PI * a_um / scallop_wl + scallop_phase))
        rho = rho - scallop_amp * np.power(np.maximum(s_val, 0.0), 0.7)
    return rho


def _orthonormal_basis_from_normal(
    n_vec: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Construct deterministic unit tangent pair ``(e1, e2)`` orthogonal to unit ``n_vec``."""
    nx, ny, nz = n_vec
    ref = (0.0, 0.0, 1.0) if abs(nz) < 0.85 else (1.0, 0.0, 0.0)
    e1x = ny * ref[2] - nz * ref[1]
    e1y = nz * ref[0] - nx * ref[2]
    e1z = nx * ref[1] - ny * ref[0]
    inv1 = 1.0 / max(math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z), _EPS)
    e1 = (e1x * inv1, e1y * inv1, e1z * inv1)
    e2 = (
        ny * e1[2] - nz * e1[1],
        nz * e1[0] - nx * e1[2],
        nx * e1[1] - ny * e1[0],
    )
    return e1, e2


@dataclass(slots=True)
class _NodeSpec:
    """Mutable build-time internal node record before DFS renumbering and SoA packing."""

    node_id: int
    kind: V4FaceKind
    left_child: int  # >=0 node, <0 leaf (~idx)
    right_child: int
    depth: int
    normal: tuple[float, float, float]
    offset: float
    e1: tuple[float, float, float]
    e2: tuple[float, float, float]
    r_ref_scale: float
    step_count: int
    step_pos: tuple[float, float, float, float]
    step_amp: tuple[float, float, float, float]
    rough_amp: float
    rough_cell: float
    scallop_amp: float
    scallop_wl: float
    scallop_phase: float
    gap_g0: float


def _eval_node_spec_h(
    spec: _NodeSpec,
    seed: int,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    lam: NDArray[np.float64],
    phi: NDArray[np.float64],
    r_ref: NDArray[np.float64],
    z_ref: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate signed face function ``h_j(X)`` in micrometres on build-time sample arrays."""
    match spec.kind:
        case V4FaceKind.PLANE | V4FaceKind.AXIAL:
            a = spec.e1[0] * x_um + spec.e1[1] * y_um + spec.e1[2] * z_um
            b = spec.e2[0] * x_um + spec.e2[1] * y_um + spec.e2[2] * z_um
            rho = eval_face_roughness_vec(
                seed,
                spec.node_id,
                a,
                b,
                rough_amp=spec.rough_amp,
                rough_cell=spec.rough_cell,
                scallop_amp=spec.scallop_amp,
                scallop_wl=spec.scallop_wl,
                scallop_phase=spec.scallop_phase,
            )
            return (
                spec.normal[0] * x_um
                + spec.normal[1] * y_um
                + spec.normal[2] * z_um
                - spec.offset
                + rho
            )
        case V4FaceKind.DELAM:
            k_j = spec.offset
            th_b = _TWO_PI * (k_j + 0.5) + phi
            k_int = np.full(phi.size, int(round(k_j)) + 1, dtype=np.int64)
            beta, _, _ = eval_shared_beta_grad_vec(seed, k_int, th_b, z_ref)
            steps = np.zeros_like(lam)
            for si in range(spec.step_count):
                dp = wrap_pi_vec(phi - spec.step_pos[si])
                arg = np.clip((dp * r_ref) / V4_STEP_WIDTH_UM, -20.0, 20.0)
                steps = steps + spec.step_amp[si] * (0.5 * (1.0 + np.tanh(arg)))
            a_tan = spec.e1[0] * x_um + spec.e1[1] * y_um
            rho = eval_face_roughness_vec(
                seed,
                spec.node_id,
                a_tan,
                z_ref,
                rough_amp=spec.rough_amp,
                rough_cell=spec.rough_cell,
                scallop_amp=spec.scallop_amp,
                scallop_wl=spec.scallop_wl,
                scallop_phase=spec.scallop_phase,
            )
            p_j = max(spec.r_ref_scale, 20.0)
            # Keep exact spiral lam - (k_j + 0.5 + beta) for wrap-boundary alignment
            return (lam - (k_j + 0.5 + beta) - steps) * p_j + rho
        case V4FaceKind.TRANS:
            dphi = wrap_pi_vec(phi - spec.offset)
            q_cont = lam + phi / _TWO_PI
            steps = np.zeros_like(lam)
            for si in range(spec.step_count):
                arg = np.clip((q_cont - spec.step_pos[si]) / V4_TRANS_STEP_LAM_W, -20.0, 20.0)
                steps = steps + spec.step_amp[si] * (0.5 * (1.0 + np.tanh(arg)))
            rho = eval_face_roughness_vec(
                seed,
                spec.node_id,
                r_ref,
                z_ref,
                rough_amp=spec.rough_amp,
                rough_cell=spec.rough_cell,
                scallop_amp=spec.scallop_amp,
                scallop_wl=spec.scallop_wl,
                scallop_phase=spec.scallop_phase,
            )
            return r_ref * dphi - steps + rho


# === Tree builder internals ===


@dataclass(frozen=True, slots=True)
class BuildSamples:
    """Deterministic pushed-forward intact material and exterior-halo samples for tree build."""

    x_um: NDArray[np.float64]
    y_um: NDArray[np.float64]
    z_um: NDArray[np.float64]
    r_ref: NDArray[np.float64]
    phi_ref: NDArray[np.float64]
    z_ref: NDArray[np.float64]
    lam: NDArray[np.float64]
    normal_xyz: NDArray[np.float64]  # (N, 3) approximate unit sheet normal in P
    damage: NDArray[np.float64]
    is_material: NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class FractureTreeBuild:
    """Intermediate output of fracture tree construction consumed by ``v4_collapse``."""

    nodes: V4TreeNodes
    samples: BuildSamples
    sample_leaf: NDArray[np.int32]
    leaf_is_exterior: NDArray[np.bool_]
    leaf_parent_node: NDArray[np.int32]
    leaf_parent_side: NDArray[np.int8]
    leaf_depth: NDArray[np.int8]
    leaf_fault_mask: NDArray[np.uint32]
    leaf_ring_cert: NDArray[np.float64]


def _generate_build_samples(
    kin: ScrollKinematics,
    rng: np.random.Generator,
    n_mat: int = 60_000,
    n_ext: int = 8_000,
) -> BuildSamples:
    """Draw material + exterior halo points in reference space and push forward once to ``P``."""
    rec = kin.recipe
    r_in = rec.r_inner_um
    r_out = rec.r_outer_um
    z_lo = rec.active_z_lo_um
    z_hi = rec.active_z_hi_um

    # Area-weighted radial sampling inside [r_in, r_out] plus radial exterior collar [r_out, +4.5mm]
    u_r = rng.uniform(0.0, 1.0, size=n_mat)
    r_m = np.sqrt(r_in * r_in + u_r * (r_out * r_out - r_in * r_in))
    phi_m = rng.uniform(0.0, _TWO_PI, size=n_mat)
    z_m = rng.uniform(z_lo, z_hi, size=n_mat)

    r_e = rng.uniform(r_out + 80.0, r_out + 4_200.0, size=n_ext)
    phi_e = rng.uniform(0.0, _TWO_PI, size=n_ext)
    z_e = rng.uniform(z_lo, z_hi, size=n_ext)

    r_all = np.concatenate([r_m, r_e])
    phi_all = np.concatenate([phi_m, phi_e])
    z_all = np.concatenate([z_m, z_e])
    is_mat = np.concatenate(
        [np.ones(n_mat, dtype=np.bool_), np.zeros(n_ext, dtype=np.bool_)]
    )

    x_p, y_p, z_p = intact_forward_xyz(kin, r_all, phi_all, z_all)
    # Fast finite-difference radial tangent -> approximate sheet normal in P (zero slow inverse!)
    dr_fd = 25.0
    x_rp, y_rp, _ = intact_forward_xyz(kin, r_all + dr_fd, phi_all, z_all)
    dphi_fd = 2.0e-3
    x_pp, y_pp, _ = intact_forward_xyz(kin, r_all, phi_all + dphi_fd, z_all)
    tx = x_pp - x_p
    ty = y_pp - y_p
    # In-plane perpendicular to sheet tangent, oriented along increasing r_ref
    nx_p = -ty
    ny_p = tx
    dot_r = nx_p * (x_rp - x_p) + ny_p * (y_rp - y_p)
    flip = np.where(dot_r < 0.0, -1.0, 1.0)
    nx_p *= flip
    ny_p *= flip
    n_norm = np.maximum(np.hypot(nx_p, ny_p), _EPS)
    n_xyz = np.stack([nx_p / n_norm, ny_p / n_norm, np.zeros_like(nx_p)], axis=1)

    q_all, _ = kin.spiral.q_of_r(r_all)
    lam_all = q_all - phi_all / _TWO_PI
    mat_x = x_p[:n_mat]
    x_cen = float(np.median(mat_x))
    x_half = 0.5 * float(np.percentile(mat_x, 99.0) - np.percentile(mat_x, 1.0))
    dmg = eval_damage_field_v4(
        rec.seed,
        rec.family,
        x_p,
        y_p,
        z_p,
        r_all,
        r_outer_um=r_out,
        x_center_um=x_cen,
        x_half_span_um=max(x_half, 1_000.0),
    )
    return BuildSamples(
        x_um=x_p,
        y_um=y_p,
        z_um=z_p,
        r_ref=r_all,
        phi_ref=phi_all,
        z_ref=z_all,
        lam=lam_all,
        normal_xyz=n_xyz,
        damage=dmg,
        is_material=is_mat,
    )


def _circular_phi_stats(phi: NDArray[np.float64]) -> tuple[float, float]:
    """Return ``(circular_mean_rad, angular_span_rad)`` for sample angles ``phi``."""
    if phi.size == 0:
        return 0.0, 0.0
    mc = float(np.mean(np.cos(phi)))
    ms = float(np.mean(np.sin(phi)))
    mean_ang = math.atan2(ms, mc) % _TWO_PI
    dphi = wrap_pi_vec(phi - mean_ang)
    span = float(np.max(dphi) - np.min(dphi))
    return mean_ang, span


def _cell_ring_cert(
    samp: BuildSamples,
    idx: NDArray[np.int32],
    pitch_um: float,
) -> tuple[float, float, NDArray[np.float64]]:
    """Compute XY curvature ring-free certificate ``delta_theta * L_xy / (8 * p)``."""
    if idx.size < 4:
        return 0.0, 0.0, np.array([1.0, 0.0, 0.0], dtype=np.float64)
    n_arr = samp.normal_xyz[idx]
    n_sum = np.sum(n_arr, axis=0)
    n_len = float(np.linalg.norm(n_sum))
    n_mean = n_sum / max(n_len, _EPS)
    dots = np.clip(n_arr @ n_mean, -1.0, 1.0)
    dtheta = float(np.percentile(np.arccos(dots), 90.0))
    pts_xy = np.stack([samp.x_um[idx], samp.y_um[idx]], axis=1)
    rel_xy = pts_xy - np.mean(pts_xy, axis=0)
    # Tangent vector in XY orthogonal to mean sheet normal
    t_xy = np.array([-n_mean[1], n_mean[0]], dtype=np.float64)
    t_n = math.hypot(float(t_xy[0]), float(t_xy[1]))
    if t_n > _EPS:
        t_xy /= t_n
    proj_t = rel_xy @ t_xy
    l_tan = float(np.max(proj_t) - np.min(proj_t))
    cert = (dtheta * l_tan) / max(8.0 * pitch_um, 1.0)
    return cert, l_tan, n_mean


class _TreeBuilderState:
    """Deterministic recursive V4 binary fracture tree builder."""

    def __init__(
        self,
        kin: ScrollKinematics,
        samples: BuildSamples,
        rng: np.random.Generator,
        max_leaves: int,
    ) -> None:
        self.kin = kin
        self.samples = samples
        self.rng = rng
        self.max_leaves = max_leaves
        self.nodes: list[_NodeSpec] = []
        self.leaf_samples: list[NDArray[np.int32]] = []
        self.leaf_ext: list[bool] = []
        self.leaf_cert: list[float] = []
        self.is_pancake = kin.recipe.family is MorphologyFamily.PANCAKE
        self.pitch_nom = kin.recipe.nominal_pitch_um
        self._frontier: list[tuple[float, int, int, int, int, NDArray[np.int32]]] = []
        self._seq: int = 0

    def _add_leaf(self, idx: NDArray[np.int32], is_ext: bool, cert: float) -> int:
        lid = len(self.leaf_samples)
        self.leaf_samples.append(idx)
        self.leaf_ext.append(is_ext)
        self.leaf_cert.append(cert)
        return ~lid

    def _can_split(self, depth: int) -> bool:
        # A full binary tree with N internal nodes has exactly N + 1 leaves total.
        return depth < V4_MAX_TREE_DEPTH and (len(self.nodes) + 1) < self.max_leaves

    def _make_plane_spec(
        self,
        node_id: int,
        depth: int,
        kind: V4FaceKind,
        normal: tuple[float, float, float],
        offset: float,
        *,
        rough_scale: float = 1.0,
        scallop_prob: float = 0.65,
    ) -> _NodeSpec:
        e1, e2 = _orthonormal_basis_from_normal(normal)
        pan_sc = 0.45 if self.is_pancake else 1.0
        r_amp = float(self.rng.uniform(260.0, 560.0)) * rough_scale * pan_sc
        r_cell = float(self.rng.uniform(650.0, 1_120.0))
        has_sc = (not self.is_pancake) and (float(self.rng.random()) < scallop_prob)
        s_amp = float(self.rng.uniform(160.0, 380.0)) if has_sc else 0.0
        s_wl = float(self.rng.uniform(550.0, 1_150.0))
        s_ph = float(self.rng.uniform(0.0, _TWO_PI))
        return _NodeSpec(
            node_id=node_id,
            kind=kind,
            left_child=-1,
            right_child=-1,
            depth=depth,
            normal=normal,
            offset=offset,
            e1=e1,
            e2=e2,
            r_ref_scale=1.0,
            step_count=0,
            step_pos=(0.0, 0.0, 0.0, 0.0),
            step_amp=(0.0, 0.0, 0.0, 0.0),
            rough_amp=r_amp,
            rough_cell=r_cell,
            scallop_amp=s_amp,
            scallop_wl=s_wl,
            scallop_phase=s_ph,
            gap_g0=0.0,
        )

    def _make_delam_spec(
        self,
        node_id: int,
        depth: int,
        k_cut: int,
        phi_arr: NDArray[np.float64],
        is_outer_rim: bool,
    ) -> _NodeSpec:
        n_steps = 0 if is_outer_rim else int(self.rng.integers(0, 3))
        s_pos = [0.0, 0.0, 0.0, 0.0]
        s_amp = [0.0, 0.0, 0.0, 0.0]
        p_mean, p_span = _circular_phi_stats(phi_arr) if phi_arr.size >= 4 else (0.0, 0.0)
        if n_steps > 0 and phi_arr.size >= 4:
            half_s = max(0.08, 0.35 * p_span)
            for si in range(n_steps):
                s_pos[si] = (p_mean + float(self.rng.uniform(-half_s, half_s))) % _TWO_PI
                s_amp[si] = 1.0 if float(self.rng.random()) < 0.5 else -1.0
        r_amp = (
            float(self.rng.uniform(75.0, 150.0) if is_outer_rim else self.rng.uniform(45.0, 125.0))
            if self.is_pancake
            else float(
                self.rng.uniform(120.0, 230.0) if is_outer_rim else self.rng.uniform(180.0, 340.0)
            )
        )
        r_cell = float(
            self.rng.uniform(900.0, 2_000.0)
            if self.is_pancake
            else self.rng.uniform(520.0, 960.0)
        )
        s_amp_sc = (
            float(self.rng.uniform(80.0, 210.0))
            if is_outer_rim
            else (
                float(self.rng.uniform(110.0, 250.0))
                if (not self.is_pancake and float(self.rng.random()) < 0.75)
                else (
                    float(self.rng.uniform(35.0, 140.0))
                    if (self.is_pancake and float(self.rng.random()) < 0.35)
                    else 0.0
                )
            )
        )
        e1_tan = (-math.sin(p_mean), math.cos(p_mean), 0.0)
        return _NodeSpec(
            node_id=node_id,
            kind=V4FaceKind.DELAM,
            left_child=-1,
            right_child=-1,
            depth=depth,
            normal=(0.0, 0.0, 1.0),
            offset=float(k_cut),
            e1=e1_tan,
            e2=(0.0, 0.0, 1.0),
            r_ref_scale=self.pitch_nom,
            step_count=n_steps,
            step_pos=(s_pos[0], s_pos[1], s_pos[2], s_pos[3]),
            step_amp=(s_amp[0], s_amp[1], s_amp[2], s_amp[3]),
            rough_amp=r_amp,
            rough_cell=r_cell,
            scallop_amp=s_amp_sc,
            scallop_wl=float(self.rng.uniform(500.0, 1_400.0)),
            scallop_phase=float(self.rng.uniform(0.0, _TWO_PI)),
            gap_g0=0.0,
        )

    def _make_trans_spec(
        self,
        node_id: int,
        depth: int,
        phi_cut: float,
        lam_lo: float,
        lam_hi: float,
    ) -> _NodeSpec:
        n_steps = int(self.rng.integers(1, V4_MAX_STEPS_PER_FACE + 1))
        s_pos = [0.0, 0.0, 0.0, 0.0]
        s_amp = [0.0, 0.0, 0.0, 0.0]
        span_l = max(lam_hi - lam_lo, 2.0)
        for si in range(n_steps):
            frac = (float(si) + float(self.rng.uniform(0.25, 0.75))) / float(n_steps)
            s_pos[si] = round(lam_lo + frac * span_l) + 0.5
            sgn = 1.0 if float(self.rng.random()) < 0.5 else -1.0
            s_amp[si] = sgn * float(self.rng.uniform(120.0, 520.0))
        return _NodeSpec(
            node_id=node_id,
            kind=V4FaceKind.TRANS,
            left_child=-1,
            right_child=-1,
            depth=depth,
            normal=(0.0, 0.0, 1.0),
            offset=phi_cut,
            e1=(1.0, 0.0, 0.0),
            e2=(0.0, 1.0, 0.0),
            r_ref_scale=self.pitch_nom,
            step_count=n_steps,
            step_pos=(s_pos[0], s_pos[1], s_pos[2], s_pos[3]),
            step_amp=(s_amp[0], s_amp[1], s_amp[2], s_amp[3]),
            rough_amp=float(
                self.rng.uniform(35.0, 125.0)
                if self.is_pancake
                else self.rng.uniform(180.0, 340.0)
            ),
            rough_cell=float(
                self.rng.uniform(800.0, 1_800.0)
                if self.is_pancake
                else self.rng.uniform(520.0, 960.0)
            ),
            scallop_amp=float(self.rng.uniform(110.0, 250.0))
            if (not self.is_pancake and float(self.rng.random()) < 0.75)
            else (
                float(self.rng.uniform(30.0, 160.0))
                if (self.is_pancake and float(self.rng.random()) < 0.40)
                else 0.0
            ),
            scallop_wl=float(
                self.rng.uniform(450.0, 1_200.0)
                if self.is_pancake
                else self.rng.uniform(420.0, 960.0)
            ),
            scallop_phase=float(self.rng.uniform(0.0, _TWO_PI)),
            gap_g0=0.0,
        )

    def _partition_samples(
        self,
        spec: _NodeSpec,
        idx: NDArray[np.int32],
    ) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
        s = self.samples
        h = _eval_node_spec_h(
            spec,
            self.kin.recipe.seed,
            s.x_um[idx],
            s.y_um[idx],
            s.z_um[idx],
            s.lam[idx],
            s.phi_ref[idx],
            s.r_ref[idx],
            s.z_ref[idx],
        )
        left_mask = h < 0.0
        return idx[left_mask], idx[~left_mask]

    def _choose_material_split(
        self,
        node_id: int,
        depth: int,
        idx: NDArray[np.int32],
        n_mean: NDArray[np.float64],
        damage_mean: float,
        ring_cert: float,
    ) -> _NodeSpec | None:
        s = self.samples
        lam_c = s.lam[idx]
        phi_c = s.phi_ref[idx]
        r_c = s.r_ref[idx]
        x_c, y_c, z_c = s.x_um[idx], s.y_um[idx], s.z_um[idx]

        l_target = target_cell_size_um(self.kin.recipe.family, damage_mean)
        w_pk = target_packet_wraps(self.kin.recipe.family, damage_mean)
        lam_lo, lam_hi = float(np.min(lam_c)), float(np.max(lam_c))
        wrap_span = lam_hi - lam_lo
        z_span = float(np.max(z_c) - np.min(z_c))
        p_mean, p_span = _circular_phi_stats(phi_c)
        arc_span = float(np.mean(r_c)) * p_span
        xy_span = max(float(np.max(x_c) - np.min(x_c)), float(np.max(y_c) - np.min(y_c)))
        size_max = max(z_span, xy_span, arc_span)
        need_cert = (size_max > 3_500.0) if self.is_pancake else (float(np.mean(r_c)) > 1_800.0)
        cert_lim = 1.0 if self.is_pancake else 2.2
        eff_cert = (ring_cert / cert_lim) if need_cert else 0.0

        # Leaf termination when size <= L(D), wraps <= W_pk(D), and active ring certificate <= 1.0
        if size_max <= l_target and wrap_span <= float(w_pk) and eff_cert <= 1.0:
            return None

        # On 0009B split flat DELAM packets first; on 0814 split TRANS/AXIAL/PLANE before DELAM
        # so shattered 0814 blocks form chunky equiaxed 8..24 wrap slabs able to overturn cleanly.
        radial_span = wrap_span * self.pitch_nom
        if self.is_pancake and wrap_span > float(w_pk):
            frac = float(self.rng.uniform(0.25, 0.75))
            k_cut = int(round(lam_lo + frac * wrap_span))
            k_cut = max(int(math.floor(lam_lo)) + 1, min(int(math.ceil(lam_hi)) - 1, k_cut))
            return self._make_delam_spec(node_id, depth, k_cut, phi_c, is_outer_rim=False)

        # Priority 1/2: TRANS radial stepped crack (phi span < 123 deg keeps away from branch cut)
        arc_mult = 1.35 if self.is_pancake else 1.05
        if p_span <= _TRANS_MAX_PHI_SPAN and (arc_span > arc_mult * l_target or eff_cert > 1.0):
            dphi_arr = wrap_pi_vec(phi_c - p_mean)
            q_cut = float(np.quantile(dphi_arr, float(self.rng.uniform(0.25, 0.75))))
            phi_cut = (p_mean + q_cut) % _TWO_PI
            q_cont = lam_c + phi_c / _TWO_PI
            return self._make_trans_spec(
                node_id, depth, phi_cut, float(np.min(q_cont)), float(np.max(q_cont))
            )

        # Priority 2/3: oblique cross-axis break when Z span exceeds 1.15..1.55 * L(D)
        z_mult = 1.15 if self.is_pancake else 1.55
        if z_span > z_mult * l_target:
            tilt_lo = math.radians(10.0 if self.is_pancake else 16.0)
            tilt_hi = math.radians(30.0 if self.is_pancake else 46.0)
            theta_t = float(self.rng.uniform(tilt_lo, tilt_hi))
            az_t = float(self.rng.uniform(0.0, _TWO_PI))
            nx = math.sin(theta_t) * math.cos(az_t)
            ny = math.sin(theta_t) * math.sin(az_t)
            nz = math.cos(theta_t)
            proj = nx * x_c + ny * y_c + nz * z_c
            c_off = float(np.quantile(proj, float(self.rng.uniform(0.25, 0.75))))
            return self._make_plane_spec(
                node_id, depth, V4FaceKind.AXIAL, (nx, ny, nz), c_off,
                rough_scale=1.35, scallop_prob=0.60,
            )

        # Priority 3/4: DELAM peel when packet exceeds W_pk(D) wraps and radial span > 0.65 * L
        if wrap_span > float(w_pk) and radial_span > 0.65 * l_target:
            frac = float(self.rng.uniform(0.25, 0.75))
            k_cut = int(round(lam_lo + frac * wrap_span))
            k_cut = max(int(math.floor(lam_lo)) + 1, min(int(math.ceil(lam_hi)) - 1, k_cut))
            return self._make_delam_spec(node_id, depth, k_cut, phi_c, is_outer_rim=False)

        # Priority 4: PLANE through centroid rejecting normals within 20 deg of mean sheet normal
        n_vec = self._sample_non_parallel_normal(n_mean)
        proj = n_vec[0] * x_c + n_vec[1] * y_c + n_vec[2] * z_c
        c_off = float(np.quantile(proj, float(self.rng.uniform(0.28, 0.72))))
        return self._make_plane_spec(node_id, depth, V4FaceKind.PLANE, n_vec, c_off)

    def _sample_non_parallel_normal(
        self,
        n_mean: NDArray[np.float64],
    ) -> tuple[float, float, float]:
        cos_lim = math.cos(math.radians(20.0))
        for _ in range(12):
            v = self.rng.normal(0.0, 1.0, size=3)
            v_norm = float(np.linalg.norm(v))
            if v_norm < _EPS:
                continue
            u = v / v_norm
            if abs(float(np.dot(u, n_mean))) <= cos_lim:
                return (float(u[0]), float(u[1]), float(u[2]))
        # Deterministic fallback perpendicular to n_mean
        e1, _ = _orthonormal_basis_from_normal(
            (float(n_mean[0]), float(n_mean[1]), float(n_mean[2]))
        )
        return e1

    def _attach_child(self, parent_nid: int, parent_side: int, child: int) -> None:
        if parent_side == 0:
            self.nodes[parent_nid].left_child = child
        else:
            self.nodes[parent_nid].right_child = child

    def _cell_split_priority(
        self,
        idx: NDArray[np.int32],
    ) -> tuple[float, float]:
        """Return ``(priority, ring_cert)`` for balanced best-first material subdivision."""
        cert, _, _ = _cell_ring_cert(self.samples, idx, self.pitch_nom)
        s = self.samples
        dmg_mean = float(np.mean(s.damage[idx]))
        l_target = max(target_cell_size_um(self.kin.recipe.family, dmg_mean), 1.0)
        w_pk = max(float(target_packet_wraps(self.kin.recipe.family, dmg_mean)), 1.0)
        lam_c = s.lam[idx]
        wrap_span = float(np.max(lam_c) - np.min(lam_c))
        z_span = float(np.max(s.z_um[idx]) - np.min(s.z_um[idx]))
        _, p_span = _circular_phi_stats(s.phi_ref[idx])
        r_m = float(np.mean(s.r_ref[idx]))
        arc_span = r_m * p_span
        xy_span = max(
            float(np.max(s.x_um[idx]) - np.min(s.x_um[idx])),
            float(np.max(s.y_um[idx]) - np.min(s.y_um[idx])),
        )
        size_max = max(z_span, xy_span, arc_span)
        need_cert = (size_max > 3_500.0) if self.is_pancake else (r_m > 1_800.0)
        cert_lim = 1.0 if self.is_pancake else 2.2
        cert_scaled = cert / cert_lim
        cert_prio = min(cert_scaled, 2.5) if (need_cert and cert_scaled > 1.0) else 0.0
        prio = max(size_max / l_target, wrap_span / w_pk, cert_prio)
        return prio, cert

    def _enqueue_material(
        self,
        parent_nid: int,
        parent_side: int,
        idx: NDArray[np.int32],
        depth: int,
    ) -> None:
        if idx.size < 8 or depth >= V4_MAX_TREE_DEPTH:
            cert, _, _ = _cell_ring_cert(self.samples, idx, self.pitch_nom)
            lid = self._add_leaf(idx, is_ext=False, cert=cert)
            self._attach_child(parent_nid, parent_side, lid)
            return
        prio, cert = self._cell_split_priority(idx)
        if prio <= 1.0:
            lid = self._add_leaf(idx, is_ext=False, cert=cert)
            self._attach_child(parent_nid, parent_side, lid)
            return
        heapq.heappush(self._frontier, (-prio, self._seq, parent_nid, parent_side, depth, idx))
        self._seq += 1

    def _expand_material_frontier(self) -> None:
        """Split highest-priority oversized / high-curvature cells first for uniform shattering."""
        while self._frontier:
            _, _, p_nid, p_side, depth, idx = heapq.heappop(self._frontier)
            cert, _, n_mean = _cell_ring_cert(self.samples, idx, self.pitch_nom)
            if not self._can_split(depth):
                self._attach_child(p_nid, p_side, self._add_leaf(idx, is_ext=False, cert=cert))
                continue
            dmg_mean = float(np.mean(self.samples.damage[idx]))
            node_id = len(self.nodes)
            spec = self._choose_material_split(node_id, depth, idx, n_mean, dmg_mean, cert)
            if spec is None:
                self._attach_child(p_nid, p_side, self._add_leaf(idx, is_ext=False, cert=cert))
                continue
            left_i, right_i = self._partition_samples(spec, idx)
            if left_i.size < 4 or right_i.size < 4:
                self._attach_child(p_nid, p_side, self._add_leaf(idx, is_ext=False, cert=cert))
                continue
            self.nodes.append(spec)
            self._attach_child(p_nid, p_side, node_id)
            self._enqueue_material(node_id, 0, left_i, depth + 1)
            self._enqueue_material(node_id, 1, right_i, depth + 1)

    def _split_outer_rim_sector(self, idx: NDArray[np.int32], depth: int) -> int:
        """Separate exterior radial air from material inside one coarse (Z, sector) wedge."""
        is_m = self.samples.is_material[idx]
        n_m = int(np.sum(is_m))
        if n_m == 0:
            return self._add_leaf(idx, is_ext=True, cert=0.0)
        if not self._can_split(depth):
            cert, _, _ = _cell_ring_cert(self.samples, idx[is_m], self.pitch_nom)
            return self._add_leaf(idx[is_m], is_ext=False, cert=cert)

        node_id = len(self.nodes)
        k_outer = self.kin.recipe.n_turns - 1
        spec = self._make_delam_spec(
            node_id, depth, k_outer, self.samples.phi_ref[idx], is_outer_rim=True
        )
        left_i, right_i = self._partition_samples(spec, idx)
        self.nodes.append(spec)
        # Left = inside scroll material (queued for uniform best-first splitting); Right = exterior
        self._enqueue_material(node_id, 0, left_i, depth + 1)
        spec.right_child = self._split_exterior_pockets(right_i, depth + 1)
        return node_id

    def _split_exterior_pockets(self, idx: NDArray[np.int32], depth: int) -> int:
        """Subdivide exterior halo along Z into compact ~4 mm pockets for overhanging PEEL lips."""
        if idx.size < 16 or not self._can_split(depth):
            return self._add_leaf(idx, is_ext=True, cert=0.0)
        z_arr = self.samples.z_um[idx]
        if float(np.max(z_arr) - np.min(z_arr)) < 4_200.0:
            return self._add_leaf(idx, is_ext=True, cert=0.0)
        nid = len(self.nodes)
        c_z = float(np.median(z_arr))
        spec = self._make_plane_spec(
            nid, depth, V4FaceKind.AXIAL, (0.0, 0.0, 1.0), c_z, rough_scale=0.5, scallop_prob=0.0
        )
        left_i, right_i = self._partition_samples(spec, idx)
        if left_i.size < 4 or right_i.size < 4:
            return self._add_leaf(idx, is_ext=True, cert=0.0)
        self.nodes.append(spec)
        spec.left_child = self._split_exterior_pockets(left_i, depth + 1)
        spec.right_child = self._split_exterior_pockets(right_i, depth + 1)
        return nid

    def _build_coarse_sectors(
        self,
        idx: NDArray[np.int32],
        depth: int,
        z_cuts_left: int,
        xy_cuts_left: int,
    ) -> int:
        """Partition scroll + radial exterior halo into coarse (Z-slab, angular-sector) chunks."""
        if idx.size < 24 or not self._can_split(depth) or (z_cuts_left <= 0 and xy_cuts_left <= 0):
            return self._split_outer_rim_sector(idx, depth)

        s = self.samples
        node_id = len(self.nodes)
        # Split angular/vertical XY sectors FIRST so Z breaks stagger organically at T-junctions
        # instead of cutting straight horizontal ruler lines across the entire scroll width!
        if xy_cuts_left > 0:
            cx = float(np.median(s.x_um[idx]))
            cy = float(np.median(s.y_um[idx]))
            if self.is_pancake:
                # Oblique stepped break across pancake (never a straight vertical line in XZ!)
                sgn_a = 1.0 if float(self.rng.random()) < 0.5 else -1.0
                ang = sgn_a * float(self.rng.uniform(0.30, 0.72))
                tilt_z = sgn_a * float(self.rng.uniform(0.38, 0.78))
            else:
                ang = float(self.rng.uniform(0.0, _PI))
                tilt_z = float(self.rng.uniform(-0.42, 0.42))
            inv_n = 1.0 / math.sqrt(1.0 + tilt_z * tilt_z)
            n_vec = (math.cos(ang) * inv_n, math.sin(ang) * inv_n, tilt_z * inv_n)
            c_off = n_vec[0] * cx + n_vec[1] * cy + n_vec[2] * float(np.median(s.z_um[idx]))
            c_off += float(self.rng.uniform(-1_800.0, 1_800.0))
            spec = self._make_plane_spec(
                node_id, depth, V4FaceKind.PLANE, n_vec, c_off,
                rough_scale=1.25, scallop_prob=0.70,
            )
            left_i, right_i = self._partition_samples(spec, idx)
            if left_i.size < 12 or right_i.size < 12:
                return self._split_outer_rim_sector(idx, depth)
            self.nodes.append(spec)
            spec.left_child = self._build_coarse_sectors(
                left_i, depth + 1, z_cuts_left, xy_cuts_left - 1
            )
            spec.right_child = self._build_coarse_sectors(
                right_i, depth + 1, z_cuts_left, xy_cuts_left - 1
            )
            return node_id

        # Oblique staggered Z-slab cuts independent inside each sector (zero cross-scroll lines!)
        tilt_lo = math.radians(12.0 if self.is_pancake else 16.0)
        tilt_hi = math.radians(32.0 if self.is_pancake else 45.0)
        tilt = float(self.rng.uniform(tilt_lo, tilt_hi))
        az = float(self.rng.uniform(0.0, _TWO_PI))
        n_vec = (math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt))
        proj = n_vec[0] * s.x_um[idx] + n_vec[1] * s.y_um[idx] + n_vec[2] * s.z_um[idx]
        c_off = float(np.quantile(proj, float(self.rng.uniform(0.36, 0.64))))
        spec = self._make_plane_spec(
            node_id, depth, V4FaceKind.AXIAL, n_vec, c_off,
            rough_scale=1.50, scallop_prob=0.65,
        )
        left_i, right_i = self._partition_samples(spec, idx)
        if left_i.size < 12 or right_i.size < 12:
            return self._split_outer_rim_sector(idx, depth)
        self.nodes.append(spec)
        spec.left_child = self._build_coarse_sectors(
            left_i, depth + 1, z_cuts_left - 1, 0
        )
        spec.right_child = self._build_coarse_sectors(
            right_i, depth + 1, z_cuts_left - 1, 0
        )
        return node_id

    def build_root(self) -> int:
        """Build top axial end-cap cuts (depth 0 & 1) and recursive coarse-to-fine tree."""
        rec = self.kin.recipe
        o10 = self.kin.o10_hull
        cx, cy = rec.lattice.center_xy_um()
        all_idx = np.arange(self.samples.x_um.size, dtype=np.int32)

        # Depth 0: bottom axial end cap (left = exterior below scroll, right = scroll + above)
        tlx, tly = o10.end_tilt_lo
        inv_lo = 1.0 / math.sqrt(tlx * tlx + tly * tly + 1.0)
        n_lo = (-tlx * inv_lo, -tly * inv_lo, inv_lo)
        c_lo = n_lo[0] * cx + n_lo[1] * cy + n_lo[2] * rec.active_z_lo_um
        spec_lo = self._make_plane_spec(
            0, 0, V4FaceKind.AXIAL, n_lo, c_lo, rough_scale=1.35, scallop_prob=0.85
        )
        self.nodes.append(spec_lo)
        spec_lo.left_child = self._add_leaf(np.empty(0, dtype=np.int32), is_ext=True, cert=0.0)

        # Depth 1: top axial end cap (left = active scroll slab, right = exterior above scroll)
        thx, thy = o10.end_tilt_hi
        inv_hi = 1.0 / math.sqrt(thx * thx + thy * thy + 1.0)
        n_hi = (-thx * inv_hi, -thy * inv_hi, inv_hi)
        c_hi = n_hi[0] * cx + n_hi[1] * cy + n_hi[2] * rec.active_z_hi_um
        spec_hi = self._make_plane_spec(
            1, 1, V4FaceKind.AXIAL, n_hi, c_hi, rough_scale=1.35, scallop_prob=0.85
        )
        self.nodes.append(spec_hi)
        spec_lo.right_child = 1
        spec_hi.right_child = self._add_leaf(np.empty(0, dtype=np.int32), is_ext=True, cert=0.0)

        # Coarse sector depths: XY angular sectors first, then staggered oblique Z-slabs
        z_cuts = 2 if self.is_pancake else 3
        xy_cuts = 1 if self.is_pancake else 2
        spec_hi.left_child = self._build_coarse_sectors(all_idx, 2, z_cuts, xy_cuts)
        self._expand_material_frontier()
        return 0


def _pack_dfs_tree(
    builder: _TreeBuilderState,
    root_id: int,
) -> FractureTreeBuild:
    """Renumber leaves in DFS order (contiguous ``[leaf_lo, leaf_hi)``) and pack SoA arrays."""
    n_nodes = len(builder.nodes)
    n_leaves = len(builder.leaf_samples)

    parent_n = np.full(n_nodes, -1, dtype=np.int32)
    parent_side_n = np.zeros(n_nodes, dtype=np.int8)
    leaf_lo = np.zeros(n_nodes, dtype=np.int32)
    leaf_hi = np.zeros(n_nodes, dtype=np.int32)
    has_tb = np.zeros(n_nodes, dtype=np.int8)
    left_c = np.zeros(n_nodes, dtype=np.int32)
    right_c = np.zeros(n_nodes, dtype=np.int32)

    leaf_parent = np.full(n_leaves, -1, dtype=np.int32)
    leaf_pside = np.zeros(n_leaves, dtype=np.int8)
    leaf_depth = np.zeros(n_leaves, dtype=np.int8)
    leaf_mask = np.zeros(n_leaves, dtype=np.uint32)
    leaf_is_ext = np.zeros(n_leaves, dtype=np.bool_)
    leaf_cert = np.zeros(n_leaves, dtype=np.float64)
    sample_leaf = np.full(builder.samples.x_um.size, -1, dtype=np.int32)

    dfs_counter = [0]

    def _visit(nid: int, p_node: int, p_side: int, d: int, mask_bits: int) -> bool:
        spec = builder.nodes[nid]
        parent_n[nid] = p_node
        parent_side_n[nid] = p_side
        leaf_lo[nid] = dfs_counter[0]
        tb_here = spec.kind in (V4FaceKind.DELAM, V4FaceKind.TRANS)

        if spec.left_child < 0:
            old_l = ~spec.left_child
            new_l = dfs_counter[0]
            dfs_counter[0] += 1
            left_c[nid] = ~new_l
            leaf_parent[new_l] = nid
            leaf_pside[new_l] = 0
            leaf_depth[new_l] = d + 1
            leaf_mask[new_l] = np.uint32(mask_bits)
            leaf_is_ext[new_l] = builder.leaf_ext[old_l]
            leaf_cert[new_l] = builder.leaf_cert[old_l]
            sample_leaf[builder.leaf_samples[old_l]] = new_l
            tb_l = False
        else:
            left_c[nid] = spec.left_child
            tb_l = _visit(spec.left_child, nid, 0, d + 1, mask_bits)

        r_bits = mask_bits | (1 << min(d, 30))
        if spec.right_child < 0:
            old_r = ~spec.right_child
            new_r = dfs_counter[0]
            dfs_counter[0] += 1
            right_c[nid] = ~new_r
            leaf_parent[new_r] = nid
            leaf_pside[new_r] = 1
            leaf_depth[new_r] = d + 1
            leaf_mask[new_r] = np.uint32(r_bits)
            leaf_is_ext[new_r] = builder.leaf_ext[old_r]
            leaf_cert[new_r] = builder.leaf_cert[old_r]
            sample_leaf[builder.leaf_samples[old_r]] = new_r
            tb_r = False
        else:
            right_c[nid] = spec.right_child
            tb_r = _visit(spec.right_child, nid, 1, d + 1, r_bits)

        leaf_hi[nid] = dfs_counter[0]
        tb_any = tb_here or tb_l or tb_r
        has_tb[nid] = 1 if tb_any else 0
        return tb_any

    _visit(root_id, -1, 0, 0, 0)

    nodes_soa = V4TreeNodes(
        kind=np.array([int(n.kind) for n in builder.nodes], dtype=np.int8),
        left_child=left_c,
        right_child=right_c,
        parent=parent_n,
        parent_side=parent_side_n,
        leaf_lo=leaf_lo,
        leaf_hi=leaf_hi,
        depth=np.array([n.depth for n in builder.nodes], dtype=np.int8),
        has_tier_b_below=has_tb,
        normal=np.array([n.normal for n in builder.nodes], dtype=np.float64),
        offset=np.array([n.offset for n in builder.nodes], dtype=np.float64),
        e1=np.array([n.e1 for n in builder.nodes], dtype=np.float32),
        e2=np.array([n.e2 for n in builder.nodes], dtype=np.float32),
        r_ref_scale=np.array([n.r_ref_scale for n in builder.nodes], dtype=np.float32),
        step_count=np.array([n.step_count for n in builder.nodes], dtype=np.int8),
        step_pos=np.array([n.step_pos for n in builder.nodes], dtype=np.float32),
        step_amp=np.array([n.step_amp for n in builder.nodes], dtype=np.float32),
        rough_amp=np.array([n.rough_amp for n in builder.nodes], dtype=np.float32),
        rough_cell=np.array([n.rough_cell for n in builder.nodes], dtype=np.float32),
        scallop_amp=np.array([n.scallop_amp for n in builder.nodes], dtype=np.float32),
        scallop_wl=np.array([n.scallop_wl for n in builder.nodes], dtype=np.float32),
        scallop_phase=np.array([n.scallop_phase for n in builder.nodes], dtype=np.float32),
        gap_g0=np.array([n.gap_g0 for n in builder.nodes], dtype=np.float32),
    )
    return FractureTreeBuild(
        nodes=nodes_soa,
        samples=builder.samples,
        sample_leaf=sample_leaf,
        leaf_is_exterior=leaf_is_ext,
        leaf_parent_node=leaf_parent,
        leaf_parent_side=leaf_pside,
        leaf_depth=leaf_depth,
        leaf_fault_mask=leaf_mask,
        leaf_ring_cert=leaf_cert,
    )


# === Public builder API ===


def build_v4_fracture_tree(
    kin: ScrollKinematics,
    rng: np.random.Generator,
    *,
    max_leaves: int = 950,
) -> FractureTreeBuild:
    """Build the deterministic V4 binary fracture tree partitioning intact space ``P``."""
    is_pan = kin.recipe.family is MorphologyFamily.PANCAKE
    lim = min(1_200 if is_pan else max_leaves, V4_MAX_LEAVES)
    samples = _generate_build_samples(kin, rng)
    builder = _TreeBuilderState(kin, samples, rng, max_leaves=lim)
    root_id = builder.build_root()
    return _pack_dfs_tree(builder, root_id)


def build_v4_bucket_grid(
    kin: ScrollKinematics,
    nodes: V4TreeNodes,
    *,
    cell_um: float = V4_BUCKET_CELL_UM,
) -> V4BucketGrid:
    """Build conservative 3-mm world spatial bucket entry table (``~30-45 KiB``)."""
    lat = kin.recipe.lattice
    nx = int(math.ceil(lat.fov_x_um / cell_um))
    ny = int(math.ceil(lat.fov_y_um / cell_um))
    nz = int(math.ceil(lat.height_um / cell_um))

    # Vectorized corner coordinates of all (nz * ny * nx) buckets
    iz, iy, ix = np.meshgrid(
        np.arange(nz, dtype=np.float64),
        np.arange(ny, dtype=np.float64),
        np.arange(nx, dtype=np.float64),
        indexing="ij",
    )
    x0 = ix.ravel() * cell_um
    y0 = iy.ravel() * cell_um
    z0 = iz.ravel() * cell_um
    xc = x0 + 0.5 * cell_um
    yc = y0 + 0.5 * cell_um
    zc = z0 + 0.5 * cell_um
    half = 0.5 * cell_um

    entry = np.zeros(xc.size, dtype=np.int32)  # start all buckets at root node 0
    active = np.ones(xc.size, dtype=np.bool_)
    kind = nodes.kind
    nrm = nodes.normal
    off = nodes.offset
    lc = nodes.left_child
    rc = nodes.right_child
    r_bound = (
        _ROUGH_BOUND_SUM * nodes.rough_amp.astype(np.float64)
        + nodes.scallop_amp.astype(np.float64)
        + 15.0
    )

    for _ in range(V4_MAX_TREE_DEPTH):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        cur = entry[idx]
        is_tier_a = (cur >= 0) & (
            (kind[np.maximum(cur, 0)] == int(V4FaceKind.PLANE))
            | (kind[np.maximum(cur, 0)] == int(V4FaceKind.AXIAL))
        )
        stop_i = idx[~is_tier_a]
        active[stop_i] = False
        go_i = idx[is_tier_a]
        if go_i.size == 0:
            break
        cn = entry[go_i]
        nv = nrm[cn]
        # Exact min/max of dot(n, x) over cube [xc-h, xc+h]x[yc-h, yc+h]x[zc-h, zc+h]
        d_cen = nv[:, 0] * xc[go_i] + nv[:, 1] * yc[go_i] + nv[:, 2] * zc[go_i] - off[cn]
        d_rad = half * (np.abs(nv[:, 0]) + np.abs(nv[:, 1]) + np.abs(nv[:, 2]))
        marg = r_bound[cn]
        all_left = (d_cen + d_rad) < -marg
        all_right = (d_cen - d_rad) > marg
        entry[go_i[all_left]] = lc[cn[all_left]]
        entry[go_i[all_right]] = rc[cn[all_right]]
        neither = ~(all_left | all_right)
        active[go_i[neither]] = False
        # Stop if child became a leaf (< 0)
        now_leaf = (entry[go_i] < 0) & (~neither)
        active[go_i[now_leaf]] = False

    assert int(np.max(entry)) < 32_767 and int(np.min(entry)) > -32_768
    return V4BucketGrid(
        origin_xyz=(0.0, 0.0, 0.0),
        cell_um=cell_um,
        dims_zyx=(nz, ny, nx),
        entry_node=entry.astype(np.int16),
    )
