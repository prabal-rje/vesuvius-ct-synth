"""V4 block collapse kinematics, ring-free cylindrical folds, envelopes, and adjacency.

Takes the raw binary fracture tree from ``v4_fracture.py`` and assigns physically grounded
multi-domain collapse kinematics strictly enforcing the Structural Non-Overlap Theorem:
- Ring-free disharmonic-cylindrical in-block folds ``Phi_m`` with exact 0-Newton closed-form
  inverse and guaranteed ``det J = 1 + A1 * f(xi) >= 0.45 > 0`` everywhere.
- Damage-ordered collapse modes (``INTACT``, ``TILT``, ``OVERTURN``, ``PEEL``, ``CONSUME``,
  ``DETACH``) preserving 35% to 50% coiled spiral arcs in ``PHerc0814`` and tilted horizontal-to-
  oblique woven slabs (``|alpha| ~ 2.5 to 9.5 deg`` about X) in ``PHerc0009B``.
- Single-valued free-cell ownership ``owner(l) in {m, -1}`` guaranteeing zero block self-overlap.
- Post-fold world-space rounded-polytope envelopes (``<= 10`` planes) and CSR neighbor lists
  (``<= 32`` material blocks per leaf) for the O(1) continuous morphological closing mask.

File map:
- Ring-free fold math: forward/inverse kernels, Dual3 derivatives, and fold sampling.
- Rigid rotation & AABB helpers: Rodrigues rotations, sweep-and-prune adjacency, OBB envelopes.
- Collapse engine: mode selection, visibility certification, owner commits, and V4ShardsStack build.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import Dual3
from vesuvius_ct_synth.scroll.kinematics import ScrollKinematics
from vesuvius_ct_synth.scroll.spec import MorphologyFamily
from vesuvius_ct_synth.scroll.stack_ops import eval_shared_beta_grad_vec
from vesuvius_ct_synth.scroll.v4_fracture import (
    FractureTreeBuild,
    build_v4_bucket_grid,
    eval_face_roughness_vec,
    wrap_pi_vec,
)
from vesuvius_ct_synth.scroll.v4_spec import (
    V4_MAX_ADJ_NEIGHBORS,
    V4_MAX_ENV_PLANES,
    V4_STEP_WIDTH_UM,
    V4_TRANS_STEP_LAM_W,
    V4BucketGrid,
    V4CollapseMode,
    V4EnvelopeTable,
    V4FaceKind,
    V4FoldKind,
    V4FoldTable,
    V4Leaves,
    V4ShardsStack,
    V4TreeNodes,
    V4VoidKind,
)

# === Ring-free fold math ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12
_FOLD_A1_LIMIT: Final[float] = 0.55  # guarantees det J = 1 + A1*tanh(f) >= 0.45 > 0 globally


@dataclass(frozen=True, slots=True)
class _FoldRow:
    """Single sampled cylindrical fold parameters before packing into ``V4FoldTable``."""

    kind0: int
    kind1: int
    origin: NDArray[np.float64]
    eta_hat: NDArray[np.float64]
    xi_hat: NDArray[np.float64]
    zeta_hat: NDArray[np.float64]
    a0: float
    a1: float
    amp0: float
    xi0: float
    w0: float
    amp1: float
    xi1: float
    w1: float
    shear_b: float
    q0: float
    wg: float


def _fold_kernel_val_deriv(
    kind: int,
    s: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate single-lobe fold kernel ``kappa(s)`` and derivative ``kappa'(s)``."""
    if kind == int(V4FoldKind.CHEVRON):
        sq = np.sqrt(s * s + 1.0)
        return sq - 1.0, s / sq
    if kind == int(V4FoldKind.KINK):
        th = np.tanh(s)
        return th, 1.0 - th * th
    if kind == int(V4FoldKind.HOOK):
        em = np.exp(-0.5 * s * s)
        return s * em, (1.0 - s * s) * em
    zeros = np.zeros_like(s)
    return zeros, zeros


def _eval_fold_f_val_deriv(
    folds: V4FoldTable,
    fi: int,
    xi: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate globally bounded ``f(xi) = tanh(f_raw(xi))`` and ``df/dxi``."""
    w0 = max(float(folds.w0[fi]), 1.0)
    s0 = (xi - float(folds.xi0[fi])) / w0
    k0, dk0 = _fold_kernel_val_deriv(int(folds.kind0[fi]), s0)
    f_raw = float(folds.amp0[fi]) * k0
    df_raw = (float(folds.amp0[fi]) / w0) * dk0
    k1_id = int(folds.kind1[fi])
    if k1_id != int(V4FoldKind.NONE):
        w1 = max(float(folds.w1[fi]), 1.0)
        s1 = (xi - float(folds.xi1[fi])) / w1
        k1, dk1 = _fold_kernel_val_deriv(k1_id, s1)
        f_raw = f_raw + float(folds.amp1[fi]) * k1
        df_raw = df_raw + (float(folds.amp1[fi]) / w1) * dk1
    th = np.tanh(f_raw)
    return th, (1.0 - th * th) * df_raw


def fold_forward_points(
    folds: V4FoldTable,
    fi: int,
    pts_xyz: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Apply forward ring-free cylindrical fold ``Phi_m(X)`` to ``(N, 3)`` intact points."""
    o = folds.origin[fi]
    eh = folds.eta_hat[fi]
    xh = folds.xi_hat[fi]
    zh = folds.zeta_hat[fi]
    rel = pts_xyz - o[None, :]
    eta = rel @ eh
    xi = rel @ xh
    zeta = rel @ zh
    f_val, _ = _eval_fold_f_val_deriv(folds, fi, xi)
    q = eta + (float(folds.a0[fi]) + float(folds.a1[fi]) * eta) * f_val
    u_g = (q - float(folds.q0[fi])) / max(float(folds.wg[fi]), 1.0)
    p = xi + float(folds.shear_b[fi]) * np.tanh(u_g)
    return (
        o[None, :]
        + q[:, None] * eh[None, :]
        + p[:, None] * xh[None, :]
        + zeta[:, None] * zh[None, :]
    )


def fold_inverse_dual_single(
    folds: V4FoldTable,
    fi: int,
    yd_x: Dual3,
    yd_y: Dual3,
    yd_z: Dual3,
) -> tuple[Dual3, Dual3, Dual3]:
    """Exact 0-Newton inverse ``Phi_m^-1(Y)`` propagating world-space ``Dual3`` gradients."""
    o = folds.origin[fi]
    eh = folds.eta_hat[fi]
    xh = folds.xi_hat[fi]
    zh = folds.zeta_hat[fi]

    rx = yd_x.val - float(o[0])
    ry = yd_y.val - float(o[1])
    rz = yd_z.val - float(o[2])

    q_v = rx * eh[0] + ry * eh[1] + rz * eh[2]
    p_v = rx * xh[0] + ry * xh[1] + rz * xh[2]
    z_v = rx * zh[0] + ry * zh[1] + rz * zh[2]

    q_g = eh[0] * yd_x.grad + eh[1] * yd_y.grad + eh[2] * yd_z.grad
    p_g = xh[0] * yd_x.grad + xh[1] * yd_y.grad + xh[2] * yd_z.grad
    z_g = zh[0] * yd_x.grad + zh[1] * yd_y.grad + zh[2] * yd_z.grad

    wg = max(float(folds.wg[fi]), 1.0)
    u_g = (q_v - float(folds.q0[fi])) / wg
    th_g = np.tanh(u_g)
    dth_dq = (1.0 - th_g * th_g) / wg
    sb = float(folds.shear_b[fi])
    xi_v = p_v - sb * th_g
    xi_g = p_g - (sb * dth_dq)[:, None] * q_g

    f_v, df_dxi = _eval_fold_f_val_deriv(folds, fi, xi_v)
    a0 = float(folds.a0[fi])
    a1 = float(folds.a1[fi])
    denom = 1.0 + a1 * f_v
    eta_v = (q_v - a0 * f_v) / denom
    deta_dq = 1.0 / denom
    deta_dxi = -(a0 + a1 * eta_v) * df_dxi / denom
    eta_g = deta_dq[:, None] * q_g + deta_dxi[:, None] * xi_g

    xv = float(o[0]) + eta_v * eh[0] + xi_v * xh[0] + z_v * zh[0]
    yv = float(o[1]) + eta_v * eh[1] + xi_v * xh[1] + z_v * zh[1]
    zv = float(o[2]) + eta_v * eh[2] + xi_v * xh[2] + z_v * zh[2]
    xg = eh[0] * eta_g + xh[0] * xi_g + zh[0] * z_g
    yg = eh[1] * eta_g + xh[1] * xi_g + zh[1] * z_g
    zg = eh[2] * eta_g + xh[2] * xi_g + zh[2] * z_g
    return Dual3(xv, xg), Dual3(yv, yg), Dual3(zv, zg)


# === Rigid rotation & AABB helpers ===


def _rodrigues_matrix(axis: NDArray[np.float64], angle_rad: float) -> NDArray[np.float64]:
    """Exact orthonormal 3x3 rotation matrix about unit ``axis`` by ``angle_rad``."""
    n = float(np.linalg.norm(axis))
    if n < _EPS or abs(angle_rad) < _EPS:
        return np.eye(3, dtype=np.float64)
    ax, ay, az = float(axis[0] / n), float(axis[1] / n), float(axis[2] / n)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    om = 1.0 - c
    return np.array(
        [
            [c + ax * ax * om, ax * ay * om - az * s, ax * az * om + ay * s],
            [ay * ax * om + az * s, c + ay * ay * om, ay * az * om - ax * s],
            [az * ax * om - ay * s, az * ay * om + ax * s, c + az * az * om],
        ],
        dtype=np.float64,
    )


def _random_so3(rng: np.random.Generator) -> NDArray[np.float64]:
    """Uniform random proper rotation matrix in SO(3) via unit quaternion."""
    q = rng.normal(0.0, 1.0, size=4)
    q /= max(float(np.linalg.norm(q)), _EPS)
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _sweep_aabb_neighbors(
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
    margin_um: float,
) -> list[list[int]]:
    """Fast sweep-and-prune over Z returning all leaf pairs within ``margin_um`` AABB gap."""
    n = lo.shape[0]
    adj: list[list[int]] = [[] for _ in range(n)]
    order = np.argsort(lo[:, 2])
    lo_s = lo[order] - margin_um
    hi_s = hi[order] + margin_um
    for pos_i in range(n):
        li = int(order[pos_i])
        hi_z = float(hi_s[pos_i, 2])
        x0, y0 = float(lo_s[pos_i, 0]), float(lo_s[pos_i, 1])
        x1, y1 = float(hi_s[pos_i, 0]), float(hi_s[pos_i, 1])
        for pos_j in range(pos_i + 1, n):
            if float(lo_s[pos_j, 2]) > hi_z:
                break
            if (
                float(lo_s[pos_j, 0]) <= x1
                and float(hi_s[pos_j, 0]) >= x0
                and float(lo_s[pos_j, 1]) <= y1
                and float(hi_s[pos_j, 1]) >= y0
            ):
                lj = int(order[pos_j])
                adj[li].append(lj)
                adj[lj].append(li)
    return adj


def _fit_world_obb_planes(pts_w: NDArray[np.float64]) -> NDArray[np.float32]:
    """Fit ``18`` tight world-space k-DOP convex envelope planes ``(nx, ny, nz, d)``."""
    if pts_w.shape[0] < 4:
        return np.empty((0, 4), dtype=np.float32)
    cen = np.mean(pts_w, axis=0)
    rel = pts_w - cen[None, :]
    cov = (rel.T @ rel) / float(pts_w.shape[0])
    _, evecs = np.linalg.eigh(cov)
    v0, v1, v2 = evecs[:, 0], evecs[:, 1], evecs[:, 2]
    inv_s2 = math.sqrt(0.5)
    dirs = np.stack(
        [
            v0,
            -v0,
            v1,
            -v1,
            v2,
            -v2,
            (v0 + v1) * inv_s2,
            (v0 - v1) * inv_s2,
            (-v0 + v1) * inv_s2,
            (-v0 - v1) * inv_s2,
            (v0 + v2) * inv_s2,
            (v0 - v2) * inv_s2,
            (-v0 + v2) * inv_s2,
            (-v0 - v2) * inv_s2,
            (v1 + v2) * inv_s2,
            (v1 - v2) * inv_s2,
            (-v1 + v2) * inv_s2,
            (-v1 - v2) * inv_s2,
        ],
        axis=0,
    )
    d_vals = np.max(pts_w @ dirs.T, axis=0) + 10.0
    planes = np.empty((V4_MAX_ENV_PLANES, 4), dtype=np.float32)
    planes[:, :3] = dirs.astype(np.float32)
    planes[:, 3] = d_vals.astype(np.float32)
    return planes


def eval_packed_node_h_vec(
    nodes: V4TreeNodes,
    nid: int,
    seed: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    lam: NDArray[np.float64],
    phi: NDArray[np.float64],
    r_ref: NDArray[np.float64],
    z_ref: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Evaluate packed ``V4TreeNodes`` face ``nid`` on vectorized points (exact runtime match)."""
    fk = int(nodes.kind[nid])
    e1 = nodes.e1[nid].astype(np.float64)
    e2 = nodes.e2[nid].astype(np.float64)
    r_amp = float(nodes.rough_amp[nid])
    r_cell = float(nodes.rough_cell[nid])
    sc_a = float(nodes.scallop_amp[nid])
    sc_w = float(nodes.scallop_wl[nid])
    sc_p = float(nodes.scallop_phase[nid])
    if fk in (int(V4FaceKind.PLANE), int(V4FaceKind.AXIAL)):
        a = e1[0] * x + e1[1] * y + e1[2] * z
        b = e2[0] * x + e2[1] * y + e2[2] * z
        rho = eval_face_roughness_vec(
            seed, nid, a, b,
            rough_amp=r_amp, rough_cell=r_cell,
            scallop_amp=sc_a, scallop_wl=sc_w, scallop_phase=sc_p,
        )
        nv = nodes.normal[nid]
        return nv[0] * x + nv[1] * y + nv[2] * z - float(nodes.offset[nid]) + rho

    scnt = int(nodes.step_count[nid])
    if fk == int(V4FaceKind.DELAM):
        k_j = float(nodes.offset[nid])
        th_b = _TWO_PI * (k_j + 0.5) + phi
        k_int = np.full(phi.size, int(round(k_j)) + 1, dtype=np.int64)
        beta, _, _ = eval_shared_beta_grad_vec(seed, k_int, th_b, z_ref)
        steps = np.zeros(phi.size, dtype=np.float64)
        for si in range(scnt):
            dp = wrap_pi_vec(phi - float(nodes.step_pos[nid, si]))
            arg = np.clip((dp * r_ref) / V4_STEP_WIDTH_UM, -20.0, 20.0)
            steps += float(nodes.step_amp[nid, si]) * (0.5 * (1.0 + np.tanh(arg)))
        a_t = e1[0] * x + e1[1] * y
        rho = eval_face_roughness_vec(
            seed, nid, a_t, z_ref,
            rough_amp=r_amp, rough_cell=r_cell,
            scallop_amp=sc_a, scallop_wl=sc_w, scallop_phase=sc_p,
        )
        p_j = max(float(nodes.r_ref_scale[nid]), 20.0)
        return (lam - (k_j + 0.5 + beta) - steps) * p_j + rho

    dphi = wrap_pi_vec(phi - float(nodes.offset[nid]))
    q_c = lam + phi / _TWO_PI
    steps = np.zeros(phi.size, dtype=np.float64)
    for si in range(scnt):
        arg = np.clip((q_c - float(nodes.step_pos[nid, si])) / V4_TRANS_STEP_LAM_W, -20.0, 20.0)
        steps += float(nodes.step_amp[nid, si]) * (0.5 * (1.0 + np.tanh(arg)))
    rho = eval_face_roughness_vec(
        seed, nid, r_ref, z_ref,
        rough_amp=r_amp, rough_cell=r_cell,
        scallop_amp=sc_a, scallop_wl=sc_w, scallop_phase=sc_p,
    )
    return r_ref * dphi - steps + rho


# === Collapse engine ===


def _sample_fold_for_block(
    rng: np.random.Generator,
    cen: NDArray[np.float64],
    n_mean: NDArray[np.float64],
    span_um: float,
    damage: float,
    is_pancake: bool,
) -> _FoldRow:
    """Sample a ring-free disharmonic-cylindrical fold for one material leaf."""
    nh = n_mean / max(float(np.linalg.norm(n_mean)), _EPS)
    if is_pancake:
        base_z = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    elif float(rng.random()) < 0.72:
        # Horizontal hinge axis bends vertical sheets strongly in XZ/YZ side-cuts
        ang_h = float(rng.uniform(0.0, _TWO_PI))
        base_z = np.array(
            [math.cos(ang_h), math.sin(ang_h), 0.15 * float(rng.normal())],
            dtype=np.float64,
        )
    else:
        base_z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(base_z, nh))) > 0.85:
        base_z = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z_perp = base_z - float(np.dot(base_z, nh)) * nh
    z_perp /= max(float(np.linalg.norm(z_perp)), _EPS)
    x_perp = np.cross(nh, z_perp)
    x_perp /= max(float(np.linalg.norm(x_perp)), _EPS)
    psi_h = float(rng.uniform(-0.45, 0.45) if is_pancake else rng.uniform(-0.55, 0.55))
    zh = math.cos(psi_h) * z_perp + math.sin(psi_h) * x_perp
    xh = np.cross(nh, zh)
    xh /= max(float(np.linalg.norm(xh)), _EPS)

    u_k = float(rng.random())
    if u_k < 0.45:
        k0 = int(V4FoldKind.CHEVRON)
    elif u_k < 0.80:
        k0 = int(V4FoldKind.KINK)
    else:
        k0 = int(V4FoldKind.HOOK)
    k1 = int(V4FoldKind.KINK) if float(rng.random()) < 0.65 else int(V4FoldKind.NONE)

    w0 = max(240.0, span_um * float(rng.uniform(0.18, 0.36)))
    xi0 = span_um * float(rng.uniform(-0.24, 0.24))
    dip_deg = float(rng.uniform(4.0, 12.0) if is_pancake else rng.uniform(32.0, 64.0))
    sgn_a = 1.0 if float(rng.random()) < 0.5 else -1.0
    a0 = sgn_a * min(0.42 * span_um, w0 * math.tan(math.radians(dip_deg)) * 0.68)
    a1 = float(rng.uniform(-_FOLD_A1_LIMIT, _FOLD_A1_LIMIT))
    amp0 = float(rng.uniform(0.75, 1.05))
    amp1 = float(rng.uniform(-0.62, 0.62)) if k1 != int(V4FoldKind.NONE) else 0.0
    xi1 = span_um * float(rng.uniform(-0.28, 0.28))
    w1 = max(200.0, span_um * float(rng.uniform(0.16, 0.30)))

    overturn = (not is_pancake) and (float(rng.random()) < (0.58 * damage))
    sgn_b = 1.0 if float(rng.random()) < 0.5 else -1.0
    sb = sgn_b * min(0.40 * span_um, float(rng.uniform(320.0, 1_150.0))) if overturn else 0.0
    q0 = span_um * float(rng.uniform(-0.18, 0.18))
    wg = max(240.0, span_um * float(rng.uniform(0.20, 0.38)))
    return _FoldRow(
        kind0=k0, kind1=k1, origin=cen.copy(), eta_hat=nh, xi_hat=xh, zeta_hat=zh,
        a0=a0, a1=a1, amp0=amp0, xi0=xi0, w0=w0,
        amp1=amp1, xi1=xi1, w1=w1, shear_b=sb, q0=q0, wg=wg,
    )


def _compute_leaf_stats(
    tree: FractureTreeBuild,
    kin: ScrollKinematics,
) -> tuple[
    list[NDArray[np.int32]],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Gather per-leaf sample indices, centroids, AABBs, mean normals, damage, r_ref, wrap span."""
    s = tree.samples
    m_cnt = int(tree.leaf_is_exterior.size)
    leaf_idx: list[list[int]] = [[] for _ in range(m_cnt)]
    for si, lid in enumerate(tree.sample_leaf):
        if lid >= 0:
            leaf_idx[int(lid)].append(si)
    idx_arrs = [np.array(lst, dtype=np.int32) for lst in leaf_idx]

    lat = kin.recipe.lattice
    cen = np.zeros((m_cnt, 3), dtype=np.float64)
    lo = np.zeros((m_cnt, 3), dtype=np.float64)
    hi = np.zeros((m_cnt, 3), dtype=np.float64)
    n_mean = np.zeros((m_cnt, 3), dtype=np.float64)
    n_mean[:, 0] = 1.0
    dmg = np.zeros(m_cnt, dtype=np.float64)
    r_mean = np.zeros(m_cnt, dtype=np.float64)
    w_span = np.zeros(m_cnt, dtype=np.float64)
    phi_mean = np.zeros(m_cnt, dtype=np.float64)

    for m in range(m_cnt):
        ii = idx_arrs[m]
        if (not bool(tree.leaf_is_exterior[m])) and ii.size > 0:
            ii_m = ii[s.is_material[ii]]
            if ii_m.size > 0:
                ii = ii_m
                idx_arrs[m] = ii_m
        if ii.size == 0:
            z0 = 0.0 if m == 0 else kin.recipe.active_z_hi_um
            z1 = kin.recipe.active_z_lo_um if m == 0 else lat.height_um
            lo[m] = [0.0, 0.0, z0]
            hi[m] = [lat.fov_x_um, lat.fov_y_um, z1]
            cen[m] = 0.5 * (lo[m] + hi[m])
            dmg[m] = 1.0
            r_mean[m] = kin.recipe.r_outer_um + 2_000.0
            continue
        pts = np.stack([s.x_um[ii], s.y_um[ii], s.z_um[ii]], axis=1)
        cen[m] = np.mean(pts, axis=0)
        lo[m] = np.min(pts, axis=0)
        hi[m] = np.max(pts, axis=0)
        ns = np.sum(s.normal_xyz[ii], axis=0)
        n_mean[m] = ns / max(float(np.linalg.norm(ns)), _EPS)
        dmg[m] = float(np.mean(s.damage[ii]))
        r_mean[m] = float(np.mean(s.r_ref[ii]))
        w_span[m] = float(np.max(s.lam[ii]) - np.min(s.lam[ii]))
        phi_mean[m] = math.atan2(
            float(np.mean(np.sin(s.phi_ref[ii]))), float(np.mean(np.cos(s.phi_ref[ii])))
        ) % _TWO_PI
    return idx_arrs, cen, lo, hi, n_mean, dmg, r_mean, w_span, phi_mean


def _child_all_exterior(
    child: int,
    nodes: V4TreeNodes,
    ext_flags: NDArray[np.bool_],
) -> bool:
    if child < 0:
        return bool(ext_flags[~child])
    return bool(np.all(ext_flags[int(nodes.leaf_lo[child]) : int(nodes.leaf_hi[child])]))


def _assign_apertures_to_nodes(
    nodes: V4TreeNodes,
    modes: NDArray[np.int8],
    is_pan: bool,
    rng: np.random.Generator,
) -> V4TreeNodes:
    """Assign physically coupled crack apertures ``gap_g0`` with parent T-junction inheritance."""
    n_nodes = nodes.count
    gap = np.zeros(n_nodes, dtype=np.float32)
    moved_flags = (
        (modes == int(V4CollapseMode.TILT))
        | (modes == int(V4CollapseMode.OVERTURN))
        | (modes == int(V4CollapseMode.PEEL))
        | (modes == int(V4CollapseMode.DETACH))
        | (modes == int(V4CollapseMode.CONSUME))
    )
    ext_flags = modes == int(V4CollapseMode.EXTERIOR)
    fam_sc = 0.38 if is_pan else 1.0

    for nid_i in np.argsort(nodes.depth):
        nid = int(nid_i)
        lo, hi = int(nodes.leaf_lo[nid]), int(nodes.leaf_hi[nid])
        if hi <= lo:
            continue
        l_ext = _child_all_exterior(int(nodes.left_child[nid]), nodes, ext_flags)
        r_ext = _child_all_exterior(int(nodes.right_child[nid]), nodes, ext_flags)
        if l_ext or r_ext:
            gap[nid] = 0.0
            continue
        any_moved = bool(np.any(moved_flags[lo:hi]))
        if is_pan:
            own_g = (
                float(rng.uniform(28.0, 82.0))
                if (any_moved and float(rng.random()) < 0.25)
                else 0.0
            ) * fam_sc
            pn = int(nodes.parent[nid])
            par_g = float(gap[pn]) if pn >= 0 else 0.0
            gap[nid] = np.float32(max(own_g, 0.28 * par_g))
        else:
            own_g = (
                float(rng.uniform(28.0, 82.0))
                if (any_moved and float(rng.random()) < 0.25)
                else 0.0
            )
            pn = int(nodes.parent[nid])
            par_g = float(gap[pn]) if pn >= 0 else 0.0
            gap[nid] = np.float32(max(own_g, 0.28 * par_g))
    return replace(nodes, gap_g0=gap)


def _compute_exterior_connectivity(
    modes: NDArray[np.int8],
    owners: NDArray[np.int32],
    face_adj: list[list[int]],
) -> NDArray[np.int8]:
    """3D BFS flood-fill from ALL exterior leaves through unowned free cavern leaves."""
    m_cnt = modes.size
    conn = np.zeros(m_cnt, dtype=np.int8)
    queue: list[int] = []
    for lid in range(m_cnt):
        # Every EXTERIOR leaf extends infinitely outside the scroll and must ALWAYS use e_d,
        # even when a PEEL/TILT block claims a small protruding corner of it.
        if int(modes[lid]) == int(V4CollapseMode.EXTERIOR):
            conn[lid] = 1
            queue.append(lid)
    head = 0
    free_modes = (int(V4CollapseMode.EXTERIOR), int(V4CollapseMode.CONSUME))
    while head < len(queue):
        u = queue[head]
        head += 1
        for nb in face_adj[u]:
            if conn[nb] == 0 and int(owners[nb]) < 0 and int(modes[nb]) in free_modes:
                conn[nb] = 1
                queue.append(nb)
    return conn


def _propose_weighted_body_motion(
    dmg: float,
    r_mean_m: float,
    ext_free_nbrs: list[int],
    cav_free_nbrs: list[int],
    n_mean: NDArray[np.float64],
    cen: NDArray[np.float64],
    cen_all: NDArray[np.float64],
    rng: np.random.Generator,
) -> tuple[V4CollapseMode, NDArray[np.float64], float, NDArray[np.float64], float]:
    """Weighted draw over INTACT, TILT, and OVERTURN for interior/crushed material blocks."""
    w_int = 0.16 * (1.0 - dmg) * (1.0 - dmg)
    w_tilt = 3.4 * dmg * (1.0 - dmg)
    has_free = bool(ext_free_nbrs or cav_free_nbrs)
    # Protect tight inner-core blocks (r < 3.6 mm) from full overturns so XZ never shows rings
    w_over = 0.0 if r_mean_m < 3_600.0 else (2.10 if has_free else 1.25) * dmg * dmg
    u = float(rng.random()) * max(w_int + w_tilt + w_over, _EPS)
    sgn = 1.0 if float(rng.random()) < 0.5 else -1.0
    if u < w_int:
        return (
            V4CollapseMode.INTACT,
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            0.0,
            np.zeros(3, dtype=np.float64),
            0.96,
        )
    # True 3D sheet-tangent rotation axis biased horizontal so sheets tilt/overturn & turn en-face
    ax = np.cross(n_mean, rng.normal(0.0, 1.0, size=3))
    ax[2] *= 0.50
    if float(np.linalg.norm(ax)) < 0.1:
        ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if u < w_int + w_tilt:
        ang = sgn * math.radians(float(rng.uniform(16.0, 44.0)))
        return V4CollapseMode.TILT, ax, ang, rng.normal(0.0, 110.0, size=3), 0.25
    ang = sgn * math.radians(float(rng.uniform(44.0, 92.0)))
    target_list = cav_free_nbrs if cav_free_nbrs else ext_free_nbrs
    sh = (cen_all[target_list[0]] - cen) * 0.28 if target_list else rng.normal(0.0, 160.0, size=3)
    return V4CollapseMode.OVERTURN, ax, ang, sh, 0.20


def _propose_motion_for_leaf(
    *,
    is_pancake: bool,
    dmg: float,
    r_mean_m: float,
    span_um: float,
    w_span: float,
    in_preserved_arc: bool,
    ext_free_nbrs: list[int],
    cav_free_nbrs: list[int],
    n_mean: NDArray[np.float64],
    cen: NDArray[np.float64],
    cen_all: NDArray[np.float64],
    rng: np.random.Generator,
) -> tuple[V4CollapseMode, NDArray[np.float64], float, NDArray[np.float64], float]:
    """Sample candidate ``(mode, rot_axis, angle_rad, shift_um, nu_min)`` for one leaf."""
    if is_pancake:
        if float(rng.random()) < 0.55:
            return (
                V4CollapseMode.INTACT,
                np.array([0.0, 0.0, 1.0], dtype=np.float64),
                0.0,
                np.zeros(3, dtype=np.float64),
                0.95,
            )
        sgn = 1.0 if float(rng.random()) < 0.5 else -1.0
        alpha = sgn * math.radians(float(rng.uniform(1.5, 3.4)))
        roll = math.radians(float(rng.normal(0.0, 0.35)))
        ax = np.array([1.0, roll / max(abs(alpha), 0.05), 0.0], dtype=np.float64)
        sh = np.array([float(rng.normal(0.0, 26.0)), 0.0, float(rng.normal(0.0, 26.0))])
        return V4CollapseMode.TILT, ax, alpha, sh, 0.84

    if in_preserved_arc:
        return (
            V4CollapseMode.INTACT,
            np.array([0.0, 0.0, 1.0], dtype=np.float64),
            0.0,
            np.zeros(3, dtype=np.float64),
            0.92,
        )

    if ext_free_nbrs and w_span <= 14.0 and float(rng.random()) < (0.34 + 0.30 * dmg):
        nbr = ext_free_nbrs[int(rng.integers(0, len(ext_free_nbrs)))]
        out_dir = cen_all[nbr] - cen
        out_n = math.sqrt(float(np.dot(out_dir, out_dir)))
        out_dir = out_dir / max(out_n, _EPS)
        hinge = np.cross(out_dir, np.array([0.0, 0.0, 1.0], dtype=np.float64))
        if math.sqrt(float(np.dot(hinge, hinge))) < 0.15:
            hinge = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        sgn = 1.0 if float(rng.random()) < 0.5 else -1.0
        ang = sgn * math.radians(float(rng.uniform(14.0, 32.0)))
        return V4CollapseMode.PEEL, hinge, ang, out_dir * float(rng.uniform(160.0, 340.0)), 0.42

    if cav_free_nbrs and span_um < 5_200.0 and float(rng.random()) < 0.30:
        nbr = cav_free_nbrs[int(rng.integers(0, len(cav_free_nbrs)))]
        sh = (cen_all[nbr] - cen) * float(rng.uniform(0.35, 0.62))
        return (
            V4CollapseMode.DETACH,
            rng.normal(0.0, 1.0, size=3),
            float(rng.uniform(0.6, 2.5)),
            sh,
            0.34,
        )

    return _propose_weighted_body_motion(
        dmg, r_mean_m, ext_free_nbrs, cav_free_nbrs, n_mean, cen, cen_all, rng
    )


def _try_accept_block_motion(
    m: int,
    pts_intact: NDArray[np.float64],
    pts_folded: NDArray[np.float64],
    cen: NDArray[np.float64],
    rot_axis: NDArray[np.float64],
    angle_rad: float,
    shift_um: NDArray[np.float64],
    nu_min: float,
    *,
    cand_mode: V4CollapseMode,
    rng: np.random.Generator,
    classify_fn: Callable[
        [NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]], NDArray[np.int32]
    ],
    modes: NDArray[np.int8],
    owners: NDArray[np.int32],
    unowned_free_set: set[int],
) -> tuple[bool, NDArray[np.float64], NDArray[np.float64], float, list[int], NDArray[np.float64]]:
    """Batch-test candidate motion scales in 1 tree pass and return accepted pose + claims."""
    n_s = pts_intact.shape[0]
    if n_s == 0:
        return True, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 1.0, [], pts_folded
    if cand_mode is V4CollapseMode.INTACT and not unowned_free_set:
        rot = _rodrigues_matrix(rot_axis, angle_rad)
        trans = cen + shift_um - rot @ cen
        pts_w = (pts_folded @ rot.T) + trans[None, :]
        return True, rot, trans, 0.98, [], pts_w

    scales = (
        (1.0, 0.72, 0.48, 0.28)
        if cand_mode is V4CollapseMode.OVERTURN
        else (1.0, 0.72, 0.48, 0.26)
    )
    rots: list[NDArray[np.float64]] = []
    transs: list[NDArray[np.float64]] = []
    pts_all: list[NDArray[np.float64]] = []
    for si, sc in enumerate(scales):
        rot = (
            _random_so3(rng)
            if (cand_mode is V4CollapseMode.DETACH and si == 0)
            else _rodrigues_matrix(rot_axis, angle_rad * sc)
        )
        trans = cen + shift_um * sc - rot @ cen
        rots.append(rot)
        transs.append(trans)
        pts_all.append((pts_folded @ rot.T) + trans[None, :])

    stacked = np.concatenate(pts_all, axis=0)
    hit_all = classify_fn(stacked[:, 0], stacked[:, 1], stacked[:, 2])
    free_modes = (int(V4CollapseMode.EXTERIOR), int(V4CollapseMode.CONSUME))
    min_hits = max(2, int(0.08 * n_s))

    for si in range(len(scales)):
        hit_l = hit_all[si * n_s : (si + 1) * n_s]
        in_self = hit_l == m
        claim_counts: dict[int, int] = {}
        for lid_i in hit_l[~in_self]:
            lid = int(lid_i)
            if lid in unowned_free_set and int(owners[lid]) < 0 and int(modes[lid]) in free_modes:
                claim_counts[lid] = claim_counts.get(lid, 0) + 1
        claimed = [lid for lid, cnt in claim_counts.items() if cnt >= min_hits]
        in_claimed = np.isin(hit_l, claimed) if claimed else np.zeros(n_s, dtype=np.bool_)
        vis_mask = in_self | in_claimed
        nu_m = float(int(np.count_nonzero(vis_mask))) / float(n_s)
        if nu_m >= nu_min:
            return True, rots[si], transs[si], nu_m, claimed, pts_all[si][vis_mask]
    return False, np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64), 1.0, [], pts_intact


def _build_envelopes_and_mask_adj(
    modes: NDArray[np.int8],
    owners: NDArray[np.int32],
    rot_m: NDArray[np.float64],
    trans_m: NDArray[np.float64],
    has_motion: NDArray[np.int8],
    world_vis_pts: list[NDArray[np.float64]],
    lo_i: NDArray[np.float64],
    hi_i: NDArray[np.float64],
    cen_i: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    V4EnvelopeTable,
    NDArray[np.int32],
    NDArray[np.int16],
    NDArray[np.int32],
    NDArray[np.int32],
    NDArray[np.int16],
]:
    """Compute world-space OBB envelopes and post-collapse ``<= 32`` material neighbor CSR."""
    m_cnt = modes.size
    lo_w = lo_i.copy()
    hi_w = hi_i.copy()
    cen_w = cen_i.copy()
    env_planes_list: list[NDArray[np.float32]] = []
    env_off = np.zeros(m_cnt, dtype=np.int32)
    env_cnt = np.zeros(m_cnt, dtype=np.int16)
    is_mat_arr = (modes != int(V4CollapseMode.EXTERIOR)) & (modes != int(V4CollapseMode.CONSUME))

    p_cursor = 0
    for m in range(m_cnt):
        if not bool(is_mat_arr[m]):
            continue
        wp = world_vis_pts[m]
        if wp.shape[0] < 4:
            # Guarantee every surviving material leaf has a non-empty world envelope
            c_lo, c_hi = lo_i[m], hi_i[m]
            corners = np.array(
                [
                    [c_lo[0] if (b & 1) == 0 else c_hi[0],
                     c_lo[1] if (b & 2) == 0 else c_hi[1],
                     c_lo[2] if (b & 4) == 0 else c_hi[2]]
                    for b in range(8)
                ],
                dtype=np.float64,
            )
            wp = (
                (corners @ rot_m[m].T) + trans_m[m][None, :]
                if int(has_motion[m]) != 0
                else corners
            )
        lo_w[m] = np.min(wp, axis=0) - 80.0
        hi_w[m] = np.max(wp, axis=0) + 80.0
        cen_w[m] = np.mean(wp, axis=0)
        pl = _fit_world_obb_planes(wp)
        env_off[m] = p_cursor
        env_cnt[m] = pl.shape[0]
        env_planes_list.append(pl)
        p_cursor += pl.shape[0]

    env_table = V4EnvelopeTable(
        planes=np.concatenate(env_planes_list, axis=0)
        if env_planes_list
        else np.empty((0, 4), dtype=np.float32)
    )
    mask_adj = _sweep_aabb_neighbors(lo_w, hi_w, margin_um=3_800.0)
    adj_flat: list[int] = []
    adj_off = np.zeros(m_cnt, dtype=np.int32)
    adj_cnt = np.zeros(m_cnt, dtype=np.int16)
    for lid in range(m_cnt):
        cands = [nb for nb in mask_adj[lid] if bool(is_mat_arr[nb]) and int(env_cnt[nb]) > 0]
        ow = int(owners[lid])
        if ow >= 0 and int(env_cnt[ow]) > 0 and ow not in cands:
            cands.append(ow)
        if bool(is_mat_arr[lid]) and int(env_cnt[lid]) > 0 and lid not in cands:
            cands.append(lid)
        if len(cands) > V4_MAX_ADJ_NEIGHBORS:
            dists = [
                (
                    -1.0
                    if nb == ow
                    else math.sqrt(float(np.dot(cen_w[nb] - cen_w[lid], cen_w[nb] - cen_w[lid])))
                )
                for nb in cands
            ]
            cands = [cands[int(i)] for i in np.argsort(dists)[:V4_MAX_ADJ_NEIGHBORS]]
        adj_off[lid] = len(adj_flat)
        adj_cnt[lid] = len(cands)
        adj_flat.extend(cands)

    return (
        lo_w,
        hi_w,
        cen_w,
        env_table,
        env_off,
        env_cnt,
        np.array(adj_flat, dtype=np.int32),
        adj_off,
        adj_cnt,
    )


def _compute_enclosure_and_fill(
    modes: NDArray[np.int8],
    dmg: NDArray[np.float64],
    r_mean: NDArray[np.float64],
    is_pan: bool,
    face_adj: list[list[int]],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Compute material neighbor enclosure fraction and cavity breccia fill fraction ``phi_c``."""
    m_cnt = modes.size
    is_mat_arr = (modes != int(V4CollapseMode.EXTERIOR)) & (modes != int(V4CollapseMode.CONSUME))
    encl = np.zeros(m_cnt, dtype=np.float32)
    fill_f = np.zeros(m_cnt, dtype=np.float32)
    r_core_lim = 2_600.0 if is_pan else 5_200.0
    for lid in range(m_cnt):
        nbs = face_adj[lid]
        e_val = float(sum(1 for nb in nbs if bool(is_mat_arr[nb]))) / float(max(len(nbs), 1))
        encl[lid] = np.float32(e_val)
        # Only genuine CONSUME caverns carry cavity fill_frac (never material leaves/mandrel!)
        if int(modes[lid]) != int(V4CollapseMode.CONSUME):
            continue
        core_boost = 0.25 if float(r_mean[lid]) < r_core_lim else 0.0
        raw_fill = 0.22 + 0.52 * e_val + 0.25 * float(dmg[lid]) + core_boost
        fill_f[lid] = np.float32(np.clip(raw_fill, 0.0, 0.92))
    return encl, fill_f


def _pack_fold_rows(rows: list[_FoldRow]) -> V4FoldTable:
    """Pack sampled ``_FoldRow`` records into contiguous ``V4FoldTable`` SoA."""
    if not rows:
        return V4FoldTable(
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
        )
    return V4FoldTable(
        kind0=np.array([r.kind0 for r in rows], dtype=np.int8),
        kind1=np.array([r.kind1 for r in rows], dtype=np.int8),
        origin=np.stack([r.origin for r in rows], axis=0).astype(np.float64),
        eta_hat=np.stack([r.eta_hat for r in rows], axis=0).astype(np.float64),
        xi_hat=np.stack([r.xi_hat for r in rows], axis=0).astype(np.float64),
        zeta_hat=np.stack([r.zeta_hat for r in rows], axis=0).astype(np.float64),
        a0=np.array([r.a0 for r in rows], dtype=np.float64),
        a1=np.array([r.a1 for r in rows], dtype=np.float64),
        amp0=np.array([r.amp0 for r in rows], dtype=np.float64),
        xi0=np.array([r.xi0 for r in rows], dtype=np.float64),
        w0=np.array([r.w0 for r in rows], dtype=np.float64),
        amp1=np.array([r.amp1 for r in rows], dtype=np.float64),
        xi1=np.array([r.xi1 for r in rows], dtype=np.float64),
        w1=np.array([r.w1 for r in rows], dtype=np.float64),
        shear_b=np.array([r.shear_b for r in rows], dtype=np.float64),
        q0=np.array([r.q0 for r in rows], dtype=np.float64),
        wg=np.array([r.wg for r in rows], dtype=np.float64),
    )


def _select_consumed_caverns(
    mat_ids: list[int],
    *,
    is_pan: bool,
    ext_adj_flag: list[bool],
    in_arc_flag: NDArray[np.bool_],
    r_mean: NDArray[np.float64],
    dmg: NDArray[np.float64],
    lo_i: NDArray[np.float64],
    hi_i: NDArray[np.float64],
    modes: NDArray[np.int8],
    void_kind: NDArray[np.int8],
    owners: NDArray[np.int32],
    vis_frac: NDArray[np.float32],
    rng: np.random.Generator,
) -> None:
    """Pass 1: carve core, crushed-belt, and exterior-bay CONSUME caverns before posing blocks."""
    for m in mat_ids:
        if bool(in_arc_flag[m]):
            continue
        diag = hi_i[m] - lo_i[m]
        span_um = math.sqrt(float(np.dot(diag, diag)))
        is_core = float(r_mean[m]) < (2_600.0 if is_pan else 6_200.0)
        d_m = float(dmg[m])
        if is_core and d_m > 0.45:
            p_c = 0.015 if is_pan else 0.14
        elif ext_adj_flag[m] and d_m > 0.48 and span_um < 9_500.0:
            p_c = 0.010 if is_pan else 0.065
        elif span_um < 8_500.0 and d_m > 0.46:
            p_c = 0.0 if is_pan else 0.025
        else:
            p_c = 0.0
        if p_c > 0.0 and float(rng.random()) < p_c:
            modes[m] = int(V4CollapseMode.CONSUME)
            void_kind[m] = int(V4VoidKind.CAVERN)
            owners[m] = -1
            vis_frac[m] = 0.0


def _maybe_fold_block(
    cand_mode: V4CollapseMode,
    in_arc: bool,
    is_pan: bool,
    pts_int: NDArray[np.float64],
    cen_m: NDArray[np.float64],
    n_m: NDArray[np.float64],
    span_um: float,
    dmg_m: float,
    f_rows: list[_FoldRow],
    rng: np.random.Generator,
) -> tuple[int, NDArray[np.float64]]:
    """Optionally sample and apply a ring-free cylindrical fold for one candidate block."""
    if is_pan:
        p_fold = 0.12
    elif cand_mode is V4CollapseMode.INTACT and in_arc:
        p_fold = 0.30
    else:
        p_fold = 0.78 + 0.20 * dmg_m
    if pts_int.shape[0] < 6 or span_um < 750.0 or float(rng.random()) >= p_fold:
        return -1, pts_int
    row = _sample_fold_for_block(rng, cen_m, n_m, span_um, dmg_m, is_pan)
    fi_cand = len(f_rows)
    f_rows.append(row)
    return fi_cand, fold_forward_points(_pack_fold_rows([row]), 0, pts_int)


def _commit_block_motion(
    m: int,
    acc_mode: V4CollapseMode,
    r_acc: NDArray[np.float64],
    t_acc: NDArray[np.float64],
    nu_acc: float,
    fi_cand: int,
    claimed: list[int],
    w_pts: NDArray[np.float64],
    *,
    modes: NDArray[np.int8],
    rot_m: NDArray[np.float64],
    trans_m: NDArray[np.float64],
    vis_frac: NDArray[np.float32],
    fold_idx: NDArray[np.int32],
    has_motion: NDArray[np.int8],
    owners: NDArray[np.int32],
    world_vis_pts: list[NDArray[np.float64]],
) -> None:
    """Commit an accepted rigid/fold motion and claim its free cells."""
    modes[m] = int(acc_mode)
    rot_m[m] = r_acc
    trans_m[m] = t_acc
    vis_frac[m] = np.float32(nu_acc)
    fold_idx[m] = fi_cand
    has_motion[m] = 1
    for cl in claimed:
        assert int(owners[cl]) < 0, "Structural non-overlap violation: duplicate owner"
        owners[cl] = m
    world_vis_pts[m] = w_pts


def _commit_own_and_protruding_pts(
    pts_int: NDArray[np.float64],
    w_pts: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Combine block's own filled world cell ``C_m`` with any protruding free-cell points."""
    if pts_int.shape[0] == 0:
        return w_pts
    if w_pts.shape[0] == 0:
        return pts_int
    return np.concatenate([pts_int, w_pts], axis=0)


def _solve_all_block_poses(
    kin: ScrollKinematics,
    tree: FractureTreeBuild,
    buckets: V4BucketGrid,
    idx_arrs: list[NDArray[np.int32]],
    cen: NDArray[np.float64],
    lo_i: NDArray[np.float64],
    hi_i: NDArray[np.float64],
    n_mean: NDArray[np.float64],
    dmg: NDArray[np.float64],
    r_mean: NDArray[np.float64],
    w_span: NDArray[np.float64],
    phi_mean: NDArray[np.float64],
    face_adj: list[list[int]],
    rng: np.random.Generator,
) -> tuple[
    NDArray[np.int8],
    NDArray[np.int8],
    NDArray[np.int32],
    NDArray[np.int8],
    NDArray[np.int32],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float32],
    V4FoldTable,
    list[NDArray[np.float64]],
]:
    """Run two-pass damage-ordered collapse across all material leaves enforcing non-overlap."""
    rec = kin.recipe
    is_pan = rec.family is MorphologyFamily.PANCAKE
    s = tree.samples
    m_cnt = int(tree.leaf_is_exterior.size)

    modes = np.where(
        tree.leaf_is_exterior, int(V4CollapseMode.EXTERIOR), int(V4CollapseMode.INTACT)
    ).astype(np.int8)
    void_kind = np.where(
        tree.leaf_is_exterior, int(V4VoidKind.EXTERIOR), int(V4VoidKind.NONE)
    ).astype(np.int8)
    owners = np.where(
        tree.leaf_is_exterior, -1, np.arange(m_cnt, dtype=np.int32)
    ).astype(np.int32)
    has_motion = np.zeros(m_cnt, dtype=np.int8)
    fold_idx = np.full(m_cnt, -1, dtype=np.int32)
    rot_m = np.broadcast_to(np.eye(3, dtype=np.float64), (m_cnt, 3, 3)).copy()
    trans_m = np.zeros((m_cnt, 3), dtype=np.float64)
    vis_frac = np.ones(m_cnt, dtype=np.float32)

    arc_center_phi = float(rng.uniform(0.0, _TWO_PI))
    arc_half_rad = math.radians(48.0)
    dphi_all = np.abs(wrap_pi_vec(phi_mean - arc_center_phi))
    in_arc_flag = (
        (not is_pan) & (dphi_all <= arc_half_rad) & (r_mean >= 4_200.0) & (dmg < 0.72)
    )

    mat_ids = [m for m in range(m_cnt) if not bool(tree.leaf_is_exterior[m])]
    ext_adj_flag = [
        any(bool(tree.leaf_is_exterior[nb]) for nb in face_adj[m]) for m in range(m_cnt)
    ]
    mat_ids.sort(key=lambda m: (1 if ext_adj_flag[m] else 0, float(dmg[m])), reverse=True)

    # Pass 1: carve real open CONSUME caverns so Pass 2 blocks can overturn & detach into them
    _select_consumed_caverns(
        mat_ids,
        is_pan=is_pan,
        ext_adj_flag=ext_adj_flag,
        in_arc_flag=in_arc_flag,
        r_mean=r_mean,
        dmg=dmg,
        lo_i=lo_i,
        hi_i=hi_i,
        modes=modes,
        void_kind=void_kind,
        owners=owners,
        vis_frac=vis_frac,
        rng=rng,
    )

    from vesuvius_ct_synth.scan.native_render import V4NativeClassifier

    classifier = V4NativeClassifier(kin, tree.nodes, buckets)
    f_rows: list[_FoldRow] = []
    world_vis_pts: list[NDArray[np.float64]] = [
        np.empty((0, 3), dtype=np.float64) for _ in range(m_cnt)
    ]

    for m in mat_ids:
        if int(modes[m]) == int(V4CollapseMode.CONSUME):
            continue
        ii = idx_arrs[m]
        if ii.size > 0:
            pts_int = np.stack([s.x_um[ii], s.y_um[ii], s.z_um[ii]], axis=1)
            diag_v = hi_i[m] - lo_i[m]
            span_um = math.sqrt(float(np.dot(diag_v, diag_v)))
        else:
            pts_int = np.empty((0, 3), dtype=np.float64)
            span_um = 0.0
        ext_free = [
            nb
            for nb in face_adj[m]
            if int(modes[nb]) == int(V4CollapseMode.EXTERIOR) and int(owners[nb]) < 0
        ]
        cav_free = [
            nb
            for nb in face_adj[m]
            if int(modes[nb]) == int(V4CollapseMode.CONSUME) and int(owners[nb]) < 0
        ]
        cand_mode, rot_ax, ang_r, sh_u, nu_min = _propose_motion_for_leaf(
            is_pancake=is_pan,
            dmg=float(dmg[m]),
            r_mean_m=float(r_mean[m]),
            span_um=span_um,
            w_span=float(w_span[m]),
            in_preserved_arc=bool(in_arc_flag[m]),
            ext_free_nbrs=ext_free,
            cav_free_nbrs=cav_free,
            n_mean=n_mean[m],
            cen=cen[m],
            cen_all=cen,
            rng=rng,
        )

        fi_cand, pts_fold = _maybe_fold_block(
            cand_mode, bool(in_arc_flag[m]), is_pan, pts_int, cen[m], n_mean[m],
            span_um, float(dmg[m]), f_rows, rng,
        )
        if cand_mode is V4CollapseMode.INTACT and fi_cand < 0:
            modes[m] = int(V4CollapseMode.INTACT)
            world_vis_pts[m] = pts_int
            continue

        ok, r_acc, t_acc, nu_acc, claimed, w_pts = _try_accept_block_motion(
            m, pts_int, pts_fold, cen[m], rot_ax, ang_r, sh_u, nu_min,
            cand_mode=cand_mode,
            rng=rng, classify_fn=classifier.classify,
            modes=modes, owners=owners, unowned_free_set=set(ext_free) | set(cav_free),
        )
        if ok:
            _commit_block_motion(
                m, cand_mode, r_acc, t_acc, nu_acc, fi_cand, claimed,
                _commit_own_and_protruding_pts(pts_int, w_pts),
                modes=modes, rot_m=rot_m, trans_m=trans_m, vis_frac=vis_frac,
                fold_idx=fold_idx, has_motion=has_motion, owners=owners,
                world_vis_pts=world_vis_pts,
            )
        elif fi_cand >= 0:
            # Keep pure in-block cylindrical fold even if large rigid rotation was blocked
            ok_f, r_f, t_f, nu_f, cl_f, w_f = _try_accept_block_motion(
                m, pts_int, pts_fold, cen[m],
                np.array([0.0, 0.0, 1.0], dtype=np.float64), 0.0,
                np.zeros(3, dtype=np.float64), 0.25,
                cand_mode=V4CollapseMode.INTACT,
                rng=rng, classify_fn=classifier.classify,
                modes=modes, owners=owners, unowned_free_set=set(ext_free) | set(cav_free),
            )
            if ok_f:
                _commit_block_motion(
                    m, V4CollapseMode.INTACT, r_f, t_f, nu_f, fi_cand, cl_f,
                    _commit_own_and_protruding_pts(pts_int, w_f),
                    modes=modes, rot_m=rot_m, trans_m=trans_m, vis_frac=vis_frac,
                    fold_idx=fold_idx, has_motion=has_motion, owners=owners,
                    world_vis_pts=world_vis_pts,
                )
            else:
                f_rows.pop()
                modes[m] = int(V4CollapseMode.INTACT)
                world_vis_pts[m] = pts_int
        else:
            modes[m] = int(V4CollapseMode.INTACT)
            world_vis_pts[m] = pts_int

    return (
        modes, void_kind, owners, has_motion, fold_idx,
        rot_m, trans_m, vis_frac, _pack_fold_rows(f_rows), world_vis_pts,
    )


def build_v4_shards_stack(
    kin: ScrollKinematics,
    tree: FractureTreeBuild,
    rng: np.random.Generator,
    *,
    enable_v4_damage: bool = False,
    use_hole_fill_mask: bool = False,
) -> V4ShardsStack:
    """Assemble the complete certified ``V4ShardsStack`` from a built fracture tree."""
    rec = kin.recipe
    is_pan = rec.family is MorphologyFamily.PANCAKE
    buckets = build_v4_bucket_grid(kin, tree.nodes)
    idx_arrs, cen, lo_i, hi_i, n_mean, dmg, r_mean, w_span, phi_mean = _compute_leaf_stats(
        tree, kin
    )
    face_adj = _sweep_aabb_neighbors(lo_i, hi_i, margin_um=320.0)
    (
        modes, void_kind, owners, has_motion, fold_idx,
        rot_m, trans_m, vis_frac, folds_soa, world_vis_pts,
    ) = _solve_all_block_poses(
        kin, tree, buckets, idx_arrs, cen, lo_i, hi_i, n_mean, dmg, r_mean, w_span, phi_mean,
        face_adj, rng,
    )
    (
        lo_w, hi_w, cen_w, env_table, env_off, env_cnt, adj_flat, adj_off, adj_cnt
    ) = _build_envelopes_and_mask_adj(
        modes, owners, rot_m, trans_m, has_motion, world_vis_pts, lo_i, hi_i, cen
    )
    encl, fill_f = _compute_enclosure_and_fill(modes, dmg, r_mean, is_pan, face_adj)
    is_ext_conn = _compute_exterior_connectivity(modes, owners, face_adj)
    nodes_with_gap = _assign_apertures_to_nodes(tree.nodes, modes, is_pan, rng)

    az_g = float(rng.uniform(0.0, _TWO_PI))
    tilt_g = math.radians(float(rng.uniform(-15.0, 15.0)))
    g_dir = (
        math.cos(tilt_g) * math.cos(az_g),
        math.cos(tilt_g) * math.sin(az_g),
        math.sin(tilt_g),
    )

    is_mat_arr = (modes != int(V4CollapseMode.EXTERIOR)) & (modes != int(V4CollapseMode.CONSUME))
    n_mat_f = max(int(np.count_nonzero(is_mat_arr)), 1)
    lost_frac = 1.0 - float(np.mean(vis_frac[is_mat_arr])) if np.any(is_mat_arr) else 0.0
    cos8 = math.cos(math.radians(8.0))
    traces = rot_m[is_mat_arr, 0, 0] + rot_m[is_mat_arr, 1, 1] + rot_m[is_mat_arr, 2, 2]
    intact_frac = float(int(np.count_nonzero(traces >= (1.0 + 2.0 * cos8)))) / float(n_mat_f)
    max_cert = float(np.max(tree.leaf_ring_cert)) if tree.leaf_ring_cert.size else 0.0
    min_det = float(1.0 - np.max(np.abs(folds_soa.a1))) if folds_soa.count > 0 else 1.0

    leaves_soa = V4Leaves(
        mode=modes,
        void_kind=void_kind,
        is_ext_conn=is_ext_conn,
        has_motion=has_motion,
        owner=owners,
        parent_node=tree.leaf_parent_node,
        parent_side=tree.leaf_parent_side,
        depth=tree.leaf_depth,
        fault_side_mask=tree.leaf_fault_mask,
        fold_idx=fold_idx,
        env_offset=env_off,
        env_count=env_cnt,
        adj_offset=adj_off,
        adj_count=adj_cnt,
        damage=dmg.astype(np.float32),
        enclosure=encl,
        fill_frac=fill_f,
        vis_frac=vis_frac,
        centroid=cen_w.astype(np.float32),
        bbox_lo=lo_w.astype(np.float32),
        bbox_hi=hi_w.astype(np.float32),
        rot_m=rot_m,
        trans_m=trans_m,
    )
    return V4ShardsStack(
        enabled=True,
        seed=rec.seed,
        is_pancake=is_pan,
        gravity_dir=g_dir,
        r_d0_um=115.0 if is_pan else 175.0,
        r_c0_um=2_400.0 if is_pan else 2_900.0,
        use_hole_fill_mask=use_hole_fill_mask,
        enable_v4_damage=enable_v4_damage,
        nodes=nodes_with_gap,
        leaves=leaves_soa,
        folds=folds_soa,
        envelopes=env_table,
        adj_leaves=adj_flat,
        buckets=buckets,
        build_lost_frac=lost_frac,
        build_intact_area_frac=intact_frac,
        build_max_ring_cert=max_cert,
        build_min_fold_det=min_det,
    )
