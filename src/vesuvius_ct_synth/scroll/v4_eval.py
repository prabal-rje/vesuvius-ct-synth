"""V4 O(1) shattered-slab point evaluator, exact fracture_mate involution, and closing mask.

Python reference implementation mirrored bit-for-bit in ``native/scroll_v4_shards.h``:
- ``classify_world_v4``: O(1) 3-mm bucket entry + ``<= 14`` tree-face descent with lazy ``D(x)``.
- ``eval_v4_points``: cell-clipped rigid + ring-free cylindrical fold inverse with ``Dual3``
  gradients, exact ancestor membership + crack aperture checks, and O(1) continuous multi-valued
  morphological closing mask ``e(x) = min(d_mat - r_d, omega - R_c)`` (with 3D hole-fill switch).
- ``fracture_mate_v4``: exact bit-flip involution across any shared fracture tree node ``j*``.
- ``evaluate_stratigraphy_v4``: clean uniform-slot 5-compartment stratigraphy adapting V4 blocks
  directly to ``InverseDecodeResult`` and ``StratigraphyEval`` (full Lane I ink compatibility).

File map:
- Types & helpers: V4PointEval, bucket lookup, ancestor path walk, and aperture field.
- Core evaluation: classify_world_v4, eval_v4_points, fracture_mate_v4.
- Continuous closing mask: rounded-polytope SDF, opposing-wall opening omega(x), and mask e(x).
- Stratigraphy adapter: evaluate_stratigraphy_v4 for ProceduralScroll, pages, and ink.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import (
    Dual3,
    FractureMateKind,
    OverlayKind,
    PocketKind,
)
from vesuvius_ct_synth.scroll.intact import (
    IntactDecodeDual,
    intact_decode_dual,
    intact_decode_val,
)
from vesuvius_ct_synth.scroll.kinematics import (
    InverseDecodeResult,
    ScrollKinematics,
    eval_bspline_1d,
)
from vesuvius_ct_synth.scroll.spec import (
    MAX_SLOT_BETA,
    PlyKind,
    RegimeFlags,
)
from vesuvius_ct_synth.scroll.stack_ops import eval_shared_beta_grad_vec
from vesuvius_ct_synth.scroll.stratigraphy import (
    StratigraphyEval,
    partition_slot_compartments,
)
from vesuvius_ct_synth.scroll.v4_collapse import (
    eval_packed_node_h_vec,
    fold_inverse_dual_single,
)
from vesuvius_ct_synth.scroll.v4_fracture import wrap_pi_vec
from vesuvius_ct_synth.scroll.v4_spec import (
    V4_MAX_TREE_DEPTH,
    V4CollapseMode,
    V4FaceKind,
    V4Leaves,
    V4ShardsStack,
    V4TreeNodes,
    V4VoidKind,
    v4_noise2_f64,
    v4_noise3_f64,
)
from vesuvius_ct_synth.stateless_fields import FieldChannel, counter_hash_u64

# === Types & helpers ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12
_COS_110_DEG: Final[float] = math.cos(math.radians(98.0))  # -0.13917310096006544
_APERTURE_CELL_UM: Final[float] = 2_400.0
_MASK_RD_CELL_UM: Final[float] = 3_000.0
_MASK_RC_CELL_UM: Final[float] = 4_000.0
_FAR_DIST_UM: Final[float] = 10_000.0
_INV_2P20: Final[float] = 1.0 / 1048576.0
_LENS_BAND_WRAPS: Final[float] = 6.0
_LENS_Z_CELL_UM: Final[float] = 5_200.0
_LENS_PHI_N: Final[int] = 32
_LENS_PHI_CELL: Final[float] = _TWO_PI / float(_LENS_PHI_N)
_LENS_PROB: Final[float] = 0.240


@dataclass(frozen=True, slots=True)
class V4PointEval:
    """Exact continuous-space V4 shattered-slab evaluation at ``N`` world points."""

    leaf_w: NDArray[np.int32]
    block_m: NDArray[np.int32]  # >=0 if inside material block m, else -1
    void_kind: NDArray[np.int8]  # V4VoidKind
    is_material: NDArray[np.bool_]
    x_intact_xyz: NDArray[np.float64]  # (N, 3)
    intact: IntactDecodeDual
    wall_dist_um: NDArray[np.float64]  # positive distance inside block to nearest wall/crack
    near_face_node: NDArray[np.int32]  # nearest ancestor face node j* on m's path (-1 if void)
    near_face_side: NDArray[np.int8]  # side of m on j* (0=left, 1=right)
    fault_side_mask: NDArray[np.uint32]
    regime_bits: NDArray[np.uint32]
    export_e_um: NDArray[np.float64]  # <=0 inside export mask M(x), >0 exact black
    export_grad_xyz: NDArray[np.float64]  # (N, 3) grad e(x)
    d_mat_um: NDArray[np.float64]  # distance to nearest material block envelope
    wall_normal_xyz: NDArray[np.float64]  # (N, 3) unit normal away from nearest material block
    world_wall_dist_um: NDArray[np.float64]  # min |h_j(x_world)| to leaf_w ancestor faces
    crack_gap_um: NDArray[np.float64]  # aperture g_j when void_kind == CRACK, else 0.0
    crack_node_id: NDArray[np.int32]  # fracture face node j when void_kind == CRACK, else -1
    r_core_um: NDArray[np.float64]  # ragged 2-pod core breccia radius (um), 0 outside pods


def _bucket_entry_nodes(
    shards: V4ShardsStack,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> NDArray[np.int32]:
    """O(1) lookup of starting tree node (or direct leaf ``< 0``) from the 3-mm bucket grid."""
    bg = shards.buckets
    nz, ny, nx = bg.dims_zyx
    if nz <= 0 or ny <= 0 or nx <= 0:
        return np.zeros(x_um.size, dtype=np.int32)
    inv_c = 1.0 / bg.cell_um
    ox, oy, oz = bg.origin_xyz
    ix = np.floor((x_um - ox) * inv_c).astype(np.int64)
    iy = np.floor((y_um - oy) * inv_c).astype(np.int64)
    iz = np.floor((z_um - oz) * inv_c).astype(np.int64)
    in_b = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz)
    out = np.zeros(x_um.size, dtype=np.int32)
    if bool(np.any(in_b)):
        flat = iz[in_b] * (ny * nx) + iy[in_b] * nx + ix[in_b]
        out[in_b] = bg.entry_node[flat].astype(np.int32)
    return out


def eval_face_aperture_vec(
    nodes: V4TreeNodes,
    nid: int,
    seed: int,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    r_ref: NDArray[np.float64],
    z_ref: NDArray[np.float64],
    *,
    is_pancake: bool = False,
) -> NDArray[np.float64]:
    """Evaluate spatially varying crack aperture ``g_j(t)`` (um) along face ``nid``."""
    g0 = float(nodes.gap_g0[nid])
    if g0 <= 0.0:
        return np.zeros(x_um.size, dtype=np.float64)
    fk = int(nodes.kind[nid])
    e1 = nodes.e1[nid].astype(np.float64)
    e2 = nodes.e2[nid].astype(np.float64)
    if fk in (int(V4FaceKind.PLANE), int(V4FaceKind.AXIAL)):
        a = e1[0] * x_um + e1[1] * y_um + e1[2] * z_um
        b = e2[0] * x_um + e2[1] * y_um + e2[2] * z_um
    elif fk == int(V4FaceKind.DELAM):
        a = e1[0] * x_um + e1[1] * y_um
        b = z_ref
    else:
        a = r_ref
        b = z_ref
    cell_um = _APERTURE_CELL_UM if is_pancake else 2_800.0
    n2 = v4_noise2_f64(seed, FieldChannel.V4_APERTURE, a, b, cell_um, nid)
    if is_pancake:
        return g0 * np.maximum(0.0, 0.25 + 0.75 * n2)
    fac = np.maximum(0.0, 0.15 + 0.85 * n2)
    return g0 * fac * np.sqrt(fac)


def _leaf_ancestor_path(
    nodes: V4TreeNodes,
    leaves_parent: NDArray[np.int32],
    leaves_pside: NDArray[np.int8],
    leaf_id: int,
) -> tuple[list[int], list[int]]:
    """Return ``(ancestor_node_ids, sides)`` from leaf ``leaf_id`` up to root."""
    anc_n: list[int] = []
    anc_s: list[int] = []
    cur = int(leaves_parent[leaf_id])
    side = int(leaves_pside[leaf_id])
    while cur >= 0:
        anc_n.append(cur)
        anc_s.append(side)
        side = int(nodes.parent_side[cur])
        cur = int(nodes.parent[cur])
    return anc_n, anc_s


# === Core evaluation ===


def classify_world_v4(
    kin: ScrollKinematics,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> tuple[
    NDArray[np.int32],
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Classify world points ``(x, y, z)`` into fracture tree leaves with lazy ``D(x)`` cache."""
    shards = kin.v4_shards
    assert shards is not None and shards.enabled
    nodes = shards.nodes
    n_pts = x_um.size
    cur = _bucket_entry_nodes(shards, x_um, y_um, z_um)
    d_ready = np.zeros(n_pts, dtype=np.bool_)
    w_lam = np.zeros(n_pts, dtype=np.float64)
    w_phi = np.zeros(n_pts, dtype=np.float64)
    w_r = np.zeros(n_pts, dtype=np.float64)
    w_z = np.zeros(n_pts, dtype=np.float64)
    lc, rc = nodes.left_child, nodes.right_child
    kind = nodes.kind

    for _ in range(V4_MAX_TREE_DEPTH + 2):
        act = cur >= 0
        if not bool(np.any(act)):
            break
        idx_a = np.nonzero(act)[0]
        # Lazily decode D(x) ONLY for points that hit a Tier B node and aren't decoded yet
        need_d = idx_a[
            (~d_ready[idx_a])
            & (
                (kind[cur[idx_a]] == int(V4FaceKind.DELAM))
                | (kind[cur[idx_a]] == int(V4FaceKind.TRANS))
            )
        ]
        if need_d.size > 0:
            dl, dp, dr, dz = intact_decode_val(kin, x_um[need_d], y_um[need_d], z_um[need_d])
            w_lam[need_d] = dl
            w_phi[need_d] = dp
            w_r[need_d] = dr
            w_z[need_d] = dz
            d_ready[need_d] = True
        cur_snap = cur[idx_a].copy()
        for nid_i in np.unique(cur_snap):
            nid = int(nid_i)
            sub = idx_a[cur_snap == nid]
            h = eval_packed_node_h_vec(
                nodes, nid, shards.seed,
                x_um[sub], y_um[sub], z_um[sub],
                w_lam[sub], w_phi[sub], w_r[sub], w_z[sub],
            )
            cur[sub] = np.where(h < 0.0, lc[nid], rc[nid])
    return ~cur, d_ready, w_lam, w_phi, w_r, w_z


def fracture_mate_v4(
    kin: ScrollKinematics,
    leaf_m: int,
    x_intact_xyz: NDArray[np.float64],
    face_j: int,
) -> int:
    """Exact bit-flip involution returning the mate leaf across shared tree face ``face_j``.

    Applying ``fracture_mate_v4`` a second time to the returned leaf with the same intact
    point ``x_intact_xyz`` and ``face_j`` restores ``leaf_m`` bit-exactly.
    """
    shards = kin.v4_shards
    assert shards is not None and shards.enabled
    nodes = shards.nodes
    lc_j = int(nodes.left_child[face_j])
    rc_j = int(nodes.right_child[face_j])
    # O(1) DFS-range test for whether leaf_m lies in the left subtree of face_j
    in_left = (
        (leaf_m == ~lc_j)
        if lc_j < 0
        else (int(nodes.leaf_lo[lc_j]) <= leaf_m < int(nodes.leaf_hi[lc_j]))
    )
    cur = rc_j if in_left else lc_j
    if cur < 0:
        return ~cur

    px = np.array([float(x_intact_xyz[0])], dtype=np.float64)
    py = np.array([float(x_intact_xyz[1])], dtype=np.float64)
    pz = np.array([float(x_intact_xyz[2])], dtype=np.float64)
    d_done = False
    lam_v = np.zeros(1, dtype=np.float64)
    phi_v = np.zeros(1, dtype=np.float64)
    r_v = np.zeros(1, dtype=np.float64)
    z_v = np.zeros(1, dtype=np.float64)
    while cur >= 0:
        fk = int(nodes.kind[cur])
        if not d_done and fk in (int(V4FaceKind.DELAM), int(V4FaceKind.TRANS)):
            lam_v, phi_v, r_v, z_v = intact_decode_val(kin, px, py, pz)
            d_done = True
        h = eval_packed_node_h_vec(
            nodes, cur, shards.seed, px, py, pz, lam_v, phi_v, r_v, z_v
        )
        cur = int(nodes.left_child[cur]) if float(h[0]) < 0.0 else int(nodes.right_child[cur])
    return ~cur


# === Continuous closing mask ===


def _rounded_polytope_sdf_grad(
    planes: NDArray[np.float32],
    p_off: int,
    p_cnt: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate rounded-polytope SDF ``s_m(x)`` and outward unit normal for one block envelope."""
    n_pts = x.size
    p0 = np.zeros(n_pts, dtype=np.float64)
    p1 = np.zeros(n_pts, dtype=np.float64)
    p2 = np.zeros(n_pts, dtype=np.float64)
    g0 = np.zeros((n_pts, 3), dtype=np.float64)
    g1 = np.zeros((n_pts, 3), dtype=np.float64)
    g2 = np.zeros((n_pts, 3), dtype=np.float64)
    max_d = np.full(n_pts, -1.0e9, dtype=np.float64)
    g_max = np.zeros((n_pts, 3), dtype=np.float64)
    g_max[:, 0] = 1.0

    for pi in range(p_off, p_off + p_cnt):
        nx = float(planes[pi, 0])
        ny = float(planes[pi, 1])
        nz = float(planes[pi, 2])
        d_p = float(planes[pi, 3])
        di = nx * x + ny * y + nz * z - d_p
        better_in = di > max_d
        if bool(np.any(better_in)):
            max_d[better_in] = di[better_in]
            g_max[better_in, 0] = nx
            g_max[better_in, 1] = ny
            g_max[better_in, 2] = nz
        pos = di > 0.0
        if not bool(np.any(pos)):
            continue
        b0 = pos & (di > p0)
        b1 = pos & (~b0) & (di > p1)
        b2 = pos & (~b0) & (~b1) & (di > p2)
        if bool(np.any(b0)):
            p2[b0] = p1[b0]
            g2[b0] = g1[b0]
            p1[b0] = p0[b0]
            g1[b0] = g0[b0]
            p0[b0] = di[b0]
            g0[b0, 0], g0[b0, 1], g0[b0, 2] = nx, ny, nz
        if bool(np.any(b1)):
            p2[b1] = p1[b1]
            g2[b1] = g1[b1]
            p1[b1] = di[b1]
            g1[b1, 0], g1[b1, 1], g1[b1, 2] = nx, ny, nz
        if bool(np.any(b2)):
            p2[b2] = di[b2]
            g2[b2, 0], g2[b2, 1], g2[b2, 2] = nx, ny, nz

    out_flag = p0 > 0.0
    s_pos = np.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
    s_val = np.where(out_flag, s_pos, max_d)
    g_pos = p0[:, None] * g0 + p1[:, None] * g1 + p2[:, None] * g2
    gn = np.maximum(np.sqrt(np.sum(g_pos * g_pos, axis=1)), _EPS)
    g_out = np.where(out_flag[:, None], g_pos / gn[:, None], g_max)
    return s_val, g_out


def _max_ancestor_outside_um(
    shards: V4ShardsStack,
    nb: int,
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    lam: NDArray[np.float64],
    phi: NDArray[np.float64],
    r_ref: NDArray[np.float64],
    z_ref: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Max positive Euclidean overshoot outside block ``nb``'s intact fracture faces."""
    nodes = shards.nodes
    leaves = shards.leaves
    anc_n, anc_s = _leaf_ancestor_path(nodes, leaves.parent_node, leaves.parent_side, nb)
    out = np.zeros(x.size, dtype=np.float64)
    for nid, side in zip(anc_n, anc_s, strict=True):
        h = eval_packed_node_h_vec(nodes, nid, shards.seed, x, y, z, lam, phi, r_ref, z_ref)
        signed_h = h if side == 0 else -h
        df = signed_h / _node_face_slope_bound(nodes, nid)
        out = np.maximum(out, df)
    return out


def _clamp_block_exact_sdf(
    kin: ScrollKinematics,
    shards: V4ShardsStack,
    nb: int,
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    zs: NDArray[np.float64],
    sv_c: NDArray[np.float64],
    gv: NDArray[np.float64],
    cache: list[tuple[IntactDecodeDual, NDArray[np.float64], NDArray[np.float64]]],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Clamp convex k-DOP SDF of block ``nb`` by its exact curved outer & fracture walls."""
    near = sv_c < 650.0
    if not bool(np.any(near)):
        return sv_c, gv
    leaves = shards.leaves
    if int(leaves.has_motion[nb]) == 0:
        if not cache:
            n_s = xs.size
            gx = np.zeros((n_s, 3), dtype=np.float64)
            gy = np.zeros((n_s, 3), dtype=np.float64)
            gz = np.zeros((n_s, 3), dtype=np.float64)
            gx[:, 0], gy[:, 1], gz[:, 2] = 1.0, 1.0, 1.0
            dec_w = intact_decode_dual(kin, Dual3(xs, gx), Dual3(ys, gy), Dual3(zs, gz))
            gl = dec_w.lam.grad
            gln = np.maximum(np.sqrt(gl[:, 0] ** 2 + gl[:, 1] ** 2 + gl[:, 2] ** 2), _EPS)
            d_out = (dec_w.lam.val - (float(kin.recipe.n_turns) - 0.5)) / gln
            cache.append((dec_w, d_out, gl / gln[:, None]))
        dec_w, d_out, n_lam = cache[0]
        ni = np.nonzero(near)[0]
        d_f = _max_ancestor_outside_um(
            shards, nb, xs[ni], ys[ni], zs[ni],
            dec_w.lam.val[ni], dec_w.phi_ref.val[ni], dec_w.r_ref.val[ni], dec_w.z_ref.val[ni],
        )
        sv_new = sv_c.copy()
        gv_new = gv.copy()
        u_o = d_out[ni] > sv_new[ni]
        if bool(np.any(u_o)):
            uo_i = ni[u_o]
            sv_new[uo_i] = d_out[uo_i]
            gv_new[uo_i] = n_lam[uo_i]
        sv_new[ni] = np.maximum(sv_new[ni], d_f)
        return sv_new, gv_new

    ni = np.nonzero(near)[0]
    n_k = ni.size
    rm = leaves.rot_m[nb]
    tm = leaves.trans_m[nb]
    dx = xs[ni] - float(tm[0])
    dy = ys[ni] - float(tm[1])
    dz = zs[ni] - float(tm[2])
    yx = rm[0, 0] * dx + rm[1, 0] * dy + rm[2, 0] * dz
    yy = rm[0, 1] * dx + rm[1, 1] * dy + rm[2, 1] * dz
    yz = rm[0, 2] * dx + rm[1, 2] * dy + rm[2, 2] * dz
    gx = np.broadcast_to(rm[:, 0], (n_k, 3)).copy()
    gy = np.broadcast_to(rm[:, 1], (n_k, 3)).copy()
    gz = np.broadcast_to(rm[:, 2], (n_k, 3)).copy()
    ydx, ydy, ydz = Dual3(yx, gx), Dual3(yy, gy), Dual3(yz, gz)
    fi = int(leaves.fold_idx[nb])
    xd, yd, zd = (
        fold_inverse_dual_single(shards.folds, fi, ydx, ydy, ydz)
        if fi >= 0
        else (ydx, ydy, ydz)
    )
    dec_m = intact_decode_dual(kin, xd, yd, zd)
    gl = dec_m.lam.grad
    gln = np.maximum(np.sqrt(gl[:, 0] ** 2 + gl[:, 1] ** 2 + gl[:, 2] ** 2), _EPS)
    d_out = (dec_m.lam.val - (float(kin.recipe.n_turns) - 0.5)) / gln
    n_lam = gl / gln[:, None]
    d_f = _max_ancestor_outside_um(
        shards, nb, xd.val, yd.val, zd.val,
        dec_m.lam.val, dec_m.phi_ref.val, dec_m.r_ref.val, dec_m.z_ref.val,
    )
    sv_new = sv_c.copy()
    gv_new = gv.copy()
    u_o = d_out > sv_new[ni]
    if bool(np.any(u_o)):
        sv_new[ni[u_o]] = d_out[u_o]
        gv_new[ni[u_o]] = n_lam[u_o]
    sv_new[ni] = np.maximum(sv_new[ni], d_f)
    return sv_new, gv_new


def _eval_leaf_mask_candidates(
    shards: V4ShardsStack,
    lid: int,
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    zs: NDArray[np.float64],
    kin: ScrollKinematics | None = None,
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]
]:
    """Evaluate nearest and opposing material envelope distances ``(d1, n1, d2, n2)`` for leaf."""
    leaves = shards.leaves
    planes = shards.envelopes.planes
    adj_all = shards.adj_leaves
    a_off = int(leaves.adj_offset[lid])
    a_cnt = int(leaves.adj_count[lid])
    d1_s = np.full(xs.size, _FAR_DIST_UM, dtype=np.float64)
    n1_s = np.zeros((xs.size, 3), dtype=np.float64)
    n1_s[:, 0] = 1.0
    d2_s = np.full(xs.size, _FAR_DIST_UM, dtype=np.float64)
    n2_s = np.zeros((xs.size, 3), dtype=np.float64)
    cand_s: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    curved_cache: list[tuple[IntactDecodeDual, NDArray[np.float64], NDArray[np.float64]]] = []

    for ci in range(a_off, a_off + a_cnt):
        nb = int(adj_all[ci])
        po, pc = int(leaves.env_offset[nb]), int(leaves.env_count[nb])
        if pc <= 0:
            continue
        sv, gv = _rounded_polytope_sdf_grad(planes, po, pc, xs, ys, zs)
        sv_c = np.maximum(0.0, sv)
        if kin is not None:
            sv_c, gv = _clamp_block_exact_sdf(
                kin, shards, nb, xs, ys, zs, sv_c, gv, curved_cache
            )
        cand_s.append((sv_c, gv))
        better = sv_c < d1_s
        if bool(np.any(better)):
            d1_s[better] = sv_c[better]
            n1_s[better] = gv[better]
    for sv_c, gv in cand_s:
        dot12 = gv[:, 0] * n1_s[:, 0] + gv[:, 1] * n1_s[:, 1] + gv[:, 2] * n1_s[:, 2]
        opp = (dot12 <= _COS_110_DEG) & (sv_c < d2_s)
        if bool(np.any(opp)):
            d2_s[opp] = sv_c[opp]
            n2_s[opp] = gv[opp]
    return d1_s, n1_s, d2_s, n2_s


def eval_v4_closing_mask_void(
    shards: V4ShardsStack,
    leaf_w: NDArray[np.int32],
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    kin: ScrollKinematics | None = None,
    pt_void_kind: NDArray[np.int8] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate O(1) continuous closing mask ``(e, grad_e, d_mat, n_wall)`` on void points."""
    n_pts = x_um.size
    d1 = np.full(n_pts, _FAR_DIST_UM, dtype=np.float64)
    n1 = np.zeros((n_pts, 3), dtype=np.float64)
    n1[:, 0] = 1.0
    d2 = np.full(n_pts, _FAR_DIST_UM, dtype=np.float64)
    n2 = np.zeros((n_pts, 3), dtype=np.float64)
    leaves = shards.leaves

    for lid_i in np.unique(leaf_w):
        lid = int(lid_i)
        if int(leaves.adj_count[lid]) == 0:
            continue
        sub = np.nonzero(leaf_w == lid)[0]
        d1_s, n1_s, d2_s, n2_s = _eval_leaf_mask_candidates(
            shards, lid, x_um[sub], y_um[sub], z_um[sub], kin=kin
        )
        d1[sub], n1[sub], d2[sub], n2[sub] = d1_s, n1_s, d2_s, n2_s

    n3_d = v4_noise3_f64(
        shards.seed, FieldChannel.V4_MASK_NOISE, x_um, y_um, z_um, _MASK_RD_CELL_UM, 1
    )
    n3_c = v4_noise3_f64(
        shards.seed, FieldChannel.V4_MASK_NOISE, x_um, y_um, z_um, _MASK_RC_CELL_UM, 2
    )
    _ = pt_void_kind
    if shards.is_pancake:
        r_d_base = np.full(n_pts, shards.r_d0_um, dtype=np.float64)
        r_c_base = np.full(n_pts, shards.r_c0_um, dtype=np.float64)
    else:
        t_open = np.clip((d2 - 500.0) / 900.0, 0.0, 1.0)
        w_open = t_open * t_open * (3.0 - 2.0 * t_open)
        r_d_base = shards.r_d0_um * (0.65 + 0.35 * w_open)
        r_c_base = np.full(n_pts, shards.r_c0_um, dtype=np.float64)
    r_d = r_d_base * (1.0 + 0.30 * np.tanh(n3_d))
    r_c = r_c_base * (1.0 + 0.20 * np.tanh(n3_c))

    e_d = d1 - r_d
    if shards.use_hole_fill_mask:
        ext_c = leaves.is_ext_conn[leaf_w] != 0
        e_val = np.where(ext_c, e_d, -shards.r_d0_um)
        return e_val, n1, d1, n1

    omega = 0.5 * (d1 + d2)
    e_c = omega - r_c
    use_d = e_d <= e_c
    e_val = np.where(use_d, e_d, e_c)
    g_c = 0.5 * (n1 + n2)
    g_e = np.where(use_d[:, None], n1, g_c)
    return e_val, g_e, d1, n1


# === Full point evaluation & stratigraphy adapter ===


def _node_face_slope_bound(nodes: V4TreeNodes, nid: int) -> float:
    """Physical Euclidean scale factor for ``|grad h_j|`` on 4-octave rough faces."""
    r_amp = float(nodes.rough_amp[nid])
    r_cell = max(float(nodes.rough_cell[nid]), 200.0)
    sc_a = float(nodes.scallop_amp[nid])
    sc_w = max(float(nodes.scallop_wl[nid]), 200.0)
    base = 1.0 + 1.1 * (r_amp / r_cell) + 0.9 * (sc_a / sc_w)
    if int(nodes.kind[nid]) == int(V4FaceKind.DELAM):
        base *= 1.5
    return base


def _eval_own_cell_world_faces(
    kin: ScrollKinematics,
    shards: V4ShardsStack,
    m: int,
    sub_own: NDArray[np.int32],
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
    xd_val: NDArray[np.float64],
    yd_val: NDArray[np.float64],
    zd_val: NDArray[np.float64],
    intact_m: IntactDecodeDual,
    own_mask: NDArray[np.bool_],
    d_ready: NDArray[np.bool_],
    w_lam: NDArray[np.float64],
    w_phi: NDArray[np.float64],
    w_r: NDArray[np.float64],
    w_z: NDArray[np.float64],
    anc_n: list[int],
    anc_s: list[int],
) -> tuple[
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int8],
    NDArray[np.float64],
    NDArray[np.int32],
]:
    """Evaluate world-space crack apertures & clearance for points inside block ``m``'s own cell."""
    nodes = shards.nodes
    n_o = sub_own.size
    needs_tb = any(
        int(nodes.kind[nid]) in (int(V4FaceKind.DELAM), int(V4FaceKind.TRANS)) for nid in anc_n
    )
    if needs_tb:
        need_d = sub_own[~d_ready[sub_own]]
        if need_d.size > 0:
            nd_l = ~d_ready[sub_own]
            dl, dp, dr, dz = intact_decode_val(kin, xw[nd_l], yw[nd_l], zw[nd_l])
            w_lam[need_d], w_phi[need_d], w_r[need_d], w_z[need_d] = dl, dp, dr, dz
            d_ready[need_d] = True
    in_crack = np.zeros(n_o, dtype=np.bool_)
    min_wall = np.full(n_o, _FAR_DIST_UM, dtype=np.float64)
    crk_gap = np.zeros(n_o, dtype=np.float64)
    crk_nid = np.full(n_o, -1, dtype=np.int32)
    for nid, side in zip(anc_n, anc_s, strict=True):
        h = eval_packed_node_h_vec(
            nodes, nid, shards.seed, xw, yw, zw,
            w_lam[sub_own], w_phi[sub_own], w_r[sub_own], w_z[sub_own],
        )
        signed_h = h if side == 0 else -h
        gj = eval_face_aperture_vec(
            nodes, nid, shards.seed, xw, yw, zw, w_r[sub_own], w_z[sub_own],
            is_pancake=shards.is_pancake,
        )
        slope = _node_face_slope_bound(nodes, nid)
        half_g = (0.5 * gj * slope) if not shards.is_pancake else (0.5 * gj)
        hit_crk = (gj > 0.0) & (signed_h > -half_g)
        in_crack |= hit_crk
        upd_crk = hit_crk & (gj > crk_gap)
        if bool(np.any(upd_crk)):
            crk_gap[upd_crk] = gj[upd_crk]
            crk_nid[upd_crk] = nid
        clearance = (-signed_h - half_g) / slope
        min_wall = np.minimum(min_wall, clearance)

    # Record intact mate face metadata only where x_intact lies inside m's intact cell
    near_j = np.full(n_o, -1, dtype=np.int32)
    near_s = np.zeros(n_o, dtype=np.int8)
    in_intact = np.ones(n_o, dtype=np.bool_)
    min_int = np.full(n_o, _FAR_DIST_UM, dtype=np.float64)
    xi_o, yi_o, zi_o = xd_val[own_mask], yd_val[own_mask], zd_val[own_mask]
    lm_o, ph_o = intact_m.lam.val[own_mask], intact_m.phi_ref.val[own_mask]
    rr_o, zr_o = intact_m.r_ref.val[own_mask], intact_m.z_ref.val[own_mask]
    for nid, side in zip(anc_n, anc_s, strict=True):
        hi = eval_packed_node_h_vec(
            nodes, nid, shards.seed, xi_o, yi_o, zi_o, lm_o, ph_o, rr_o, zr_o
        )
        sh_i = hi if side == 0 else -hi
        in_intact &= sh_i <= 0.0
        cl_i = (-sh_i) / _node_face_slope_bound(nodes, nid)
        closer = cl_i < min_int
        if bool(np.any(closer)):
            min_int[closer] = cl_i[closer]
            near_j[closer] = nid
            near_s[closer] = side
    near_j[~in_intact] = -1
    return in_crack, np.maximum(0.0, min_wall), near_j, near_s, crk_gap, crk_nid


def _invert_block_and_verify_cell(
    kin: ScrollKinematics,
    shards: V4ShardsStack,
    m: int,
    sub: NDArray[np.int32],
    leaf_w_sub: NDArray[np.int32],
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
    d_ready: NDArray[np.bool_],
    w_lam: NDArray[np.float64],
    w_phi: NDArray[np.float64],
    w_r: NDArray[np.float64],
    w_z: NDArray[np.float64],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    IntactDecodeDual,
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.float64],
    NDArray[np.int32],
    NDArray[np.int8],
    NDArray[np.float64],
    NDArray[np.int32],
]:
    """Invert world points in block ``m``; fill own world cell and clip claimed free cells."""
    leaves = shards.leaves
    nodes = shards.nodes
    n_sub = sub.size
    if int(leaves.has_motion[m]) == 0:
        gx = np.zeros((n_sub, 3), dtype=np.float64)
        gy = np.zeros((n_sub, 3), dtype=np.float64)
        gz = np.zeros((n_sub, 3), dtype=np.float64)
        gx[:, 0], gy[:, 1], gz[:, 2] = 1.0, 1.0, 1.0
        xd, yd, zd = Dual3(xw, gx), Dual3(yw, gy), Dual3(zw, gz)
    else:
        rm = leaves.rot_m[m]
        tm = leaves.trans_m[m]
        dx = xw - float(tm[0])
        dy = yw - float(tm[1])
        dz = zw - float(tm[2])
        # Y = R_m^T (x - t_m), gradient dY_i/dx_j = (R_m^T)_{i,j} = rm[j, i]
        yv_x = rm[0, 0] * dx + rm[1, 0] * dy + rm[2, 0] * dz
        yv_y = rm[0, 1] * dx + rm[1, 1] * dy + rm[2, 1] * dz
        yv_z = rm[0, 2] * dx + rm[1, 2] * dy + rm[2, 2] * dz
        gx = np.broadcast_to(rm[:, 0], (n_sub, 3)).copy()
        gy = np.broadcast_to(rm[:, 1], (n_sub, 3)).copy()
        gz = np.broadcast_to(rm[:, 2], (n_sub, 3)).copy()
        yd_x, yd_y, yd_z = Dual3(yv_x, gx), Dual3(yv_y, gy), Dual3(yv_z, gz)
        fi = int(leaves.fold_idx[m])
        if fi >= 0:
            xd, yd, zd = fold_inverse_dual_single(shards.folds, fi, yd_x, yd_y, yd_z)
        else:
            xd, yd, zd = yd_x, yd_y, yd_z

    intact_m = intact_decode_dual(kin, xd, yd, zd)
    anc_n, anc_s = _leaf_ancestor_path(nodes, leaves.parent_node, leaves.parent_side, m)

    in_cell = np.ones(n_sub, dtype=np.bool_)
    in_crack = np.zeros(n_sub, dtype=np.bool_)
    min_wall = np.full(n_sub, _FAR_DIST_UM, dtype=np.float64)
    near_j = np.full(n_sub, -1, dtype=np.int32)
    near_s = np.zeros(n_sub, dtype=np.int8)
    crk_gap = np.zeros(n_sub, dtype=np.float64)
    crk_nid = np.full(n_sub, -1, dtype=np.int32)

    own_mask = leaf_w_sub == m
    if bool(np.any(own_mask)):
        ic_o, mw_o, nj_o, ns_o, cg_o, cn_o = _eval_own_cell_world_faces(
            kin, shards, m, sub[own_mask], xw[own_mask], yw[own_mask], zw[own_mask],
            xd.val, yd.val, zd.val, intact_m, own_mask,
            d_ready, w_lam, w_phi, w_r, w_z, anc_n, anc_s,
        )
        in_crack[own_mask] = ic_o
        min_wall[own_mask] = mw_o
        near_j[own_mask] = nj_o
        near_s[own_mask] = ns_o
        crk_gap[own_mask] = cg_o
        crk_nid[own_mask] = cn_o

    ext_mask = ~own_mask
    if bool(np.any(ext_mask)):
        xi_e, yi_e, zi_e = xd.val[ext_mask], yd.val[ext_mask], zd.val[ext_mask]
        lm_e, ph_e = intact_m.lam.val[ext_mask], intact_m.phi_ref.val[ext_mask]
        rr_e, zr_e = intact_m.r_ref.val[ext_mask], intact_m.z_ref.val[ext_mask]
        ic_e = np.ones(xi_e.size, dtype=np.bool_)
        ik_e = np.zeros(xi_e.size, dtype=np.bool_)
        mw_e = np.full(xi_e.size, _FAR_DIST_UM, dtype=np.float64)
        nj_e = np.full(xi_e.size, -1, dtype=np.int32)
        ns_e = np.zeros(xi_e.size, dtype=np.int8)
        cg_e = np.zeros(xi_e.size, dtype=np.float64)
        cn_e = np.full(xi_e.size, -1, dtype=np.int32)
        for nid, side in zip(anc_n, anc_s, strict=True):
            h = eval_packed_node_h_vec(
                nodes, nid, shards.seed, xi_e, yi_e, zi_e, lm_e, ph_e, rr_e, zr_e
            )
            signed_h = h if side == 0 else -h
            ic_e &= signed_h <= 0.0
            gj = eval_face_aperture_vec(
                nodes, nid, shards.seed, xi_e, yi_e, zi_e, rr_e, zr_e,
                is_pancake=shards.is_pancake,
            )
            slope = _node_face_slope_bound(nodes, nid)
            half_g = (0.5 * gj * slope) if not shards.is_pancake else (0.5 * gj)
            hit_crk = (gj > 0.0) & (signed_h > -half_g)
            ik_e |= hit_crk
            upd_crk = hit_crk & (gj > cg_e)
            if bool(np.any(upd_crk)):
                cg_e[upd_crk] = gj[upd_crk]
                cn_e[upd_crk] = nid
            clearance = (-signed_h - half_g) / slope
            closer = clearance < mw_e
            if bool(np.any(closer)):
                mw_e[closer] = clearance[closer]
                nj_e[closer] = nid
                ns_e[closer] = side
        in_cell[ext_mask] = ic_e
        in_crack[ext_mask] = ik_e
        min_wall[ext_mask] = np.maximum(0.0, mw_e)
        near_j[ext_mask] = nj_e
        near_s[ext_mask] = ns_e
        crk_gap[ext_mask] = cg_e
        crk_nid[ext_mask] = cn_e

    return (
        xd.val, yd.val, zd.val, intact_m, in_cell, in_crack,
        np.maximum(0.0, min_wall), near_j, near_s, crk_gap, crk_nid,
    )


def _compute_regime_bits_v4(
    leaves: V4Leaves,
    leaf_w: NDArray[np.int32],
    block_m: NDArray[np.int32],
    void_kind: NDArray[np.int8],
    wall_dist: NDArray[np.float64],
    d_mat: NDArray[np.float64],
    export_e: NDArray[np.float64],
) -> NDArray[np.uint32]:
    """Assemble V4 RegimeFlags bits 24 to 29 at every evaluated world point."""
    n_pts = leaf_w.size
    bits = np.zeros(n_pts, dtype=np.uint32)
    mat = block_m >= 0
    if bool(np.any(mat)):
        bm = block_m[mat]
        mm = leaves.mode[bm]
        dmg = leaves.damage[bm]
        b_m = np.zeros(bm.size, dtype=np.uint32)
        b_m |= np.where(dmg > 0.55, np.uint32(RegimeFlags.SHATTERED), np.uint32(0))
        b_m |= np.where(
            mm == int(V4CollapseMode.OVERTURN), np.uint32(RegimeFlags.OVERTURNED), np.uint32(0)
        )
        b_m |= np.where(
            mm == int(V4CollapseMode.PEEL), np.uint32(RegimeFlags.PEELED), np.uint32(0)
        )
        b_m |= np.where(
            wall_dist[mat] < 180.0, np.uint32(RegimeFlags.COLLISION_WALL), np.uint32(0)
        )
        bits[mat] = b_m
    in_mask_void = (~mat) & (export_e <= 0.0)
    if bool(np.any(in_mask_void)):
        vk = void_kind[in_mask_void]
        b_v = np.where(
            vk == int(V4VoidKind.CAVERN), np.uint32(RegimeFlags.CAVERN_MARGIN), np.uint32(0)
        )
        b_v |= np.where(
            (vk == int(V4VoidKind.EXTERIOR)) & (d_mat[in_mask_void] < 350.0),
            np.uint32(RegimeFlags.EXT_FRINGE),
            np.uint32(0),
        )
        bits[in_mask_void] = b_v
    return bits


def _compute_world_cell_clearance(
    kin: ScrollKinematics,
    shards: V4ShardsStack,
    leaf_w: NDArray[np.int32],
    xv: NDArray[np.float64],
    yv: NDArray[np.float64],
    zv: NDArray[np.float64],
    active: NDArray[np.bool_],
    d_ready: NDArray[np.bool_],
    w_lam: NDArray[np.float64],
    w_phi: NDArray[np.float64],
    w_r: NDArray[np.float64],
    w_z: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute exact world-space distance ``min |h_j(x)|`` to ``leaf_w`` ancestor faces."""
    out = np.full(xv.size, _FAR_DIST_UM, dtype=np.float64)
    if not bool(np.any(active)):
        return out
    nodes = shards.nodes
    leaves = shards.leaves
    idx_a = np.nonzero(active)[0]
    for lw_i in np.unique(leaf_w[idx_a]):
        lw = int(lw_i)
        sub = idx_a[leaf_w[idx_a] == lw]
        anc_n, _ = _leaf_ancestor_path(nodes, leaves.parent_node, leaves.parent_side, lw)
        if not anc_n:
            continue
        needs_tier_b = any(
            int(nodes.kind[nid]) in (int(V4FaceKind.DELAM), int(V4FaceKind.TRANS))
            for nid in anc_n
        )
        if needs_tier_b:
            need_d = sub[~d_ready[sub]]
            if need_d.size > 0:
                dl, dp, dr, dz = intact_decode_val(kin, xv[need_d], yv[need_d], zv[need_d])
                w_lam[need_d], w_phi[need_d], w_r[need_d], w_z[need_d] = dl, dp, dr, dz
                d_ready[need_d] = True
        min_d = np.full(sub.size, _FAR_DIST_UM, dtype=np.float64)
        for nid in anc_n:
            h = eval_packed_node_h_vec(
                nodes, nid, shards.seed,
                xv[sub], yv[sub], zv[sub],
                w_lam[sub], w_phi[sub], w_r[sub], w_z[sub],
            )
            min_d = np.minimum(min_d, np.abs(h) / _node_face_slope_bound(nodes, nid))
        out[sub] = min_d
    return out


def _eval_v4_core_z_env(z_um: NDArray[np.float64], height_um: float) -> NDArray[np.float64]:
    """2-pod compact mid- and lower-scroll core breccia axial envelope (um)."""
    zn = z_um / max(height_um, 1.0)
    z1 = (zn - 0.495) / 0.022
    z2 = (zn - 0.675) / 0.014
    return 1_760.0 * np.exp(-0.5 * z1 * z1) + 780.0 * np.exp(-0.5 * z2 * z2)


def _apply_v4_core_bed_override(
    kin: ScrollKinematics,
    shards: V4ShardsStack,
    xv: NDArray[np.float64],
    yv: NDArray[np.float64],
    zv: NDArray[np.float64],
    d_ready: NDArray[np.bool_],
    w_lam: NDArray[np.float64],
    w_phi: NDArray[np.float64],
    w_r: NDArray[np.float64],
    w_z: NDArray[np.float64],
    block_m: NDArray[np.int32],
    void_kind: NDArray[np.int8],
    is_mat: NDArray[np.bool_],
    r_val: NDArray[np.float64],
    wall_dist: NDArray[np.float64],
    world_wd: NDArray[np.float64],
    export_e: NDArray[np.float64],
    export_g: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Carve ragged 2-pod central core breccia cavity on 0814; return ``r_core_um`` array."""
    n_pts = xv.size
    r_core_out = np.zeros(n_pts, dtype=np.float64)
    if shards.is_pancake or not shards.enable_v4_damage or n_pts == 0:
        return r_core_out
    z_env = _eval_v4_core_z_env(zv, kin.recipe.lattice.height_um)
    cand = z_env >= 260.0
    if not bool(np.any(cand)):
        return r_core_out
    ci = np.nonzero(cand)[0]
    o7 = kin.o7_axis
    cx, _ = eval_bspline_1d(o7.ctrl_x_um, zv[ci], o7.dz_um, o7.height_um)
    cy, _ = eval_bspline_1d(o7.ctrl_y_um, zv[ci], o7.dz_um, o7.height_um)
    near_ax = np.hypot(xv[ci] - cx, yv[ci] - cy) < 5_000.0
    if not bool(np.any(near_ax)):
        return r_core_out
    sub = ci[near_ax]
    need_d = sub[~d_ready[sub]]
    if need_d.size > 0:
        dl, dp, dr, dz = intact_decode_val(kin, xv[need_d], yv[need_d], zv[need_d])
        w_lam[need_d], w_phi[need_d], w_r[need_d], w_z[need_d] = dl, dp, dr, dz
        d_ready[need_d] = True
    phi_s = w_phi[sub]
    z_s = w_z[sub]
    xc = 1_500.0 * np.cos(phi_s)
    yc = 1_500.0 * np.sin(phi_s)
    n_c = (
        0.45 * v4_noise3_f64(shards.seed, FieldChannel.V4_MASK_NOISE, xc, yc, z_s, 1_200.0, 31)
        + 0.35 * v4_noise3_f64(shards.seed, FieldChannel.V4_MASK_NOISE, xc, yc, z_s, 480.0, 32)
        + 0.20 * v4_noise3_f64(shards.seed, FieldChannel.V4_MASK_NOISE, xc, yc, z_s, 210.0, 33)
    )
    p_mod = (
        1.0
        + 0.24 * np.cos(2.0 * (phi_s - 0.15))
        + 0.15 * np.sin(3.0 * phi_s + 0.7)
        - 0.11 * np.cos(5.0 * phi_s - 0.4)
    )
    r_c = np.minimum(2_200.0, z_env[sub] * p_mod * (1.0 + 0.42 * np.tanh(1.15 * n_c)))
    r_core_out[sub] = r_c
    r_val[sub] = np.where(is_mat[sub], r_val[sub], w_r[sub])

    d_core = np.abs(r_c - w_r[sub])
    in_c = w_r[sub] < r_c
    if bool(np.any(in_c)):
        sc = sub[in_c]
        is_mat[sc] = False
        block_m[sc] = -1
        void_kind[sc] = int(V4VoidKind.CORE_BED)
        r_val[sc] = w_r[sc]
        export_e[sc] = -shards.r_d0_um
        export_g[sc, 0], export_g[sc, 1], export_g[sc, 2] = 1.0, 0.0, 0.0
        world_wd[sc] = np.minimum(world_wd[sc], d_core[in_c])
    out_m = (~in_c) & is_mat[sub]
    if bool(np.any(out_m)):
        sm = sub[out_m]
        wall_dist[sm] = np.minimum(wall_dist[sm], d_core[out_m])
    return r_core_out


def _u20_vec(h: NDArray[np.uint64], shift: int) -> NDArray[np.float64]:
    """Extract 20-bit uniform ``[0, 1)`` array from SplitMix64 hashes."""
    return ((h >> np.uint64(shift)) & np.uint64(0xFFFFF)).astype(np.float64) * _INV_2P20


def _accum_delam_lens_cell(
    seed: int,
    ik: NDArray[np.int64],
    ip_w: NDArray[np.int64],
    iz_c: NDArray[np.int64],
    lam: NDArray[np.float64],
    phi: NDArray[np.float64],
    z_ref: NDArray[np.float64],
    gln: NDArray[np.float64],
    w_in: NDArray[np.float64],
    in_lens: NDArray[np.bool_],
    in_d: NDArray[np.float64],
    in_sgn: NDArray[np.float64],
    out_d: NDArray[np.float64],
) -> None:
    """Accumulate one ``(ik, ip_w, iz_c)`` intra-block lenticular delamination pocket cell."""
    h0 = counter_hash_u64(seed, FieldChannel.V4_FRAY, ik, ip_w, iz_c, 701)
    act = _u20_vec(h0, 0) < _LENS_PROB
    if not bool(np.any(act)):
        return
    ai = np.nonzero(act)[0]
    h0_a = h0[ai]
    h1_a = counter_hash_u64(seed, FieldChannel.V4_FRAY, ik[ai], ip_w[ai], iz_c[ai], 702)
    h2_a = counter_hash_u64(seed, FieldChannel.V4_FRAY, ik[ai], ip_w[ai], iz_c[ai], 703)
    k_c = (ik[ai].astype(np.float64) + 0.35 + 0.30 * _u20_vec(h0_a, 20)) * _LENS_BAND_WRAPS
    z_c = (iz_c[ai].astype(np.float64) + 0.5 + 0.22 * (2.0 * _u20_vec(h0_a, 40) - 1.0)) * (
        _LENS_Z_CELL_UM
    )
    phi_c = (ip_w[ai].astype(np.float64) + 0.5 + 0.22 * (2.0 * _u20_vec(h1_a, 0) - 1.0)) * (
        _LENS_PHI_CELL
    )
    hz_l = 3_200.0 + 1_800.0 * _u20_vec(h1_a, 20)
    hp_l = _LENS_PHI_CELL * (0.42 + 0.24 * _u20_vec(h1_a, 40))
    hw_l = 48.0 + 34.0 * _u20_vec(h2_a, 0)
    ph_l = _TWO_PI * _u20_vec(h2_a, 20)
    t_sgn = np.where(((h2_a >> np.uint64(40)) & np.uint64(1)) == 0, 1.0, -1.0)
    u_z = (z_ref[ai] - z_c) / hz_l
    u_p = wrap_pi_vec(phi[ai] - phi_c) / hp_l
    abs_uz = np.abs(u_z)
    abs_up = np.abs(u_p)
    near = (abs_uz < 1.20) & (abs_up < 1.20)
    if not bool(np.any(near)):
        return
    ni = ai[near]
    uz_n = u_z[near]
    up_n = u_p[near]
    auz_n = abs_uz[near]
    aup_n = abs_up[near]
    k_eff = k_c[near] + 0.95 * np.sin(2.9 * uz_n + ph_l[near]) + 1.15 * t_sgn[near] * up_n
    diff_lam = lam[ni] - k_eff
    d_rad = np.abs(diff_lam) / gln[ni]
    in_q = (auz_n < 1.0) & (aup_n < 1.0)
    tp = np.clip((1.0 - aup_n) / 0.55, 0.0, 1.0)
    w_phi = tp * tp * (3.0 - 2.0 * tp)
    t_z = np.where(in_q, 1.0 - auz_n, 0.0)
    half_o = hw_l[near] * w_in[ni] * w_phi * t_z * np.sqrt(t_z)
    dz_out = np.maximum(0.0, auz_n - 1.0) * hz_l[near]
    dp_out = np.maximum(0.0, aup_n - 1.0) * 1_500.0
    d_tip = np.maximum(dz_out, dp_out)
    d_b = np.where(in_q, np.abs(d_rad - half_o), np.hypot(d_rad, d_tip))
    hit = in_q & (d_rad < half_o)
    if bool(np.any(hit)):
        hi = ni[hit]
        db_h = d_b[hit]
        better = (~in_lens[hi]) | (db_h < in_d[hi])
        if bool(np.any(better)):
            bi = hi[better]
            in_lens[bi] = True
            in_d[bi] = db_h[better]
            in_sgn[bi] = np.where(diff_lam[hit][better] >= 0.0, -1.0, 1.0)
    miss = ~hit
    if bool(np.any(miss)):
        mi = ni[miss]
        out_d[mi] = np.minimum(out_d[mi], d_b[miss])


def _apply_v4_delam_lenses_override(
    shards: V4ShardsStack,
    block_m: NDArray[np.int32],
    void_kind: NDArray[np.int8],
    is_mat: NDArray[np.bool_],
    r_val: NDArray[np.float64],
    p_val: NDArray[np.float64],
    z_val: NDArray[np.float64],
    l_val: NDArray[np.float64],
    l_grd: NDArray[np.float64],
    wall_dist: NDArray[np.float64],
    world_wd: NDArray[np.float64],
    d_mat: NDArray[np.float64],
    n_wall: NDArray[np.float64],
    export_e: NDArray[np.float64],
    export_g: NDArray[np.float64],
) -> None:
    """Carve stateless intra-block lenticular delamination lenses on surviving 0814 material."""
    if shards.is_pancake or not shards.enable_v4_damage:
        return
    cand = is_mat & (wall_dist > 110.0) & (r_val > 3_200.0)
    if not bool(np.any(cand)):
        return
    ci = np.nonzero(cand)[0]
    n_c = ci.size
    lam_s, phi_s, z_s = l_val[ci], p_val[ci], z_val[ci]
    gl_s = l_grd[ci]
    gln = np.maximum(np.sqrt(gl_s[:, 0] ** 2 + gl_s[:, 1] ** 2 + gl_s[:, 2] ** 2), _EPS)
    t_in = np.clip((wall_dist[ci] - 110.0) / 130.0, 0.0, 1.0)
    w_in = t_in * t_in * (3.0 - 2.0 * t_in)
    ik = np.floor(lam_s / _LENS_BAND_WRAPS).astype(np.int64)
    iz0 = np.floor(z_s / _LENS_Z_CELL_UM).astype(np.int64)
    ip0 = np.floor(phi_s / _LENS_PHI_CELL).astype(np.int64)

    in_lens = np.zeros(n_c, dtype=np.bool_)
    in_d = np.full(n_c, _FAR_DIST_UM, dtype=np.float64)
    in_sgn = np.ones(n_c, dtype=np.float64)
    out_d = np.full(n_c, _FAR_DIST_UM, dtype=np.float64)
    for dp in (-1, 0, 1):
        ip_w = (ip0 + dp) % _LENS_PHI_N
        for dz in (-1, 0, 1):
            _accum_delam_lens_cell(
                shards.seed, ik, ip_w, iz0 + dz, lam_s, phi_s, z_s, gln, w_in,
                in_lens, in_d, in_sgn, out_d,
            )

    if bool(np.any(in_lens)):
        hi = ci[in_lens]
        is_mat[hi] = False
        block_m[hi] = -1
        void_kind[hi] = int(V4VoidKind.CRACK)
        export_e[hi] = -shards.r_d0_um
        export_g[hi, 0], export_g[hi, 1], export_g[hi, 2] = 1.0, 0.0, 0.0
        d_mat[hi] = in_d[in_lens]
        world_wd[hi] = np.minimum(world_wd[hi], in_d[in_lens])
        n_wall[hi] = (in_sgn[in_lens] / gln[in_lens])[:, None] * gl_s[in_lens]
    out_m = (~in_lens) & (out_d < wall_dist[ci])
    if bool(np.any(out_m)):
        wall_dist[ci[out_m]] = out_d[out_m]


def eval_v4_points(
    kin: ScrollKinematics,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    *,
    compute_closing_mask: bool = True,
) -> V4PointEval:
    """Evaluate exact V4 shattered-slab ownership, intact coordinates, and closing mask."""
    shards = kin.v4_shards
    assert shards is not None and shards.enabled
    xv = np.asarray(x_um, dtype=np.float64).ravel()
    yv = np.asarray(y_um, dtype=np.float64).ravel()
    zv = np.asarray(z_um, dtype=np.float64).ravel()
    n_pts = xv.size
    leaves = shards.leaves

    leaf_w, d_ready, w_lam, w_phi, w_r, w_z = classify_world_v4(kin, xv, yv, zv)
    cand_m = leaves.owner[leaf_w].copy()

    block_m = np.full(n_pts, -1, dtype=np.int32)
    void_kind = np.where(cand_m < 0, leaves.void_kind[leaf_w], int(V4VoidKind.NONE)).astype(np.int8)
    x_int = np.stack([xv, yv, zv], axis=1)
    wall_dist = np.zeros(n_pts, dtype=np.float64)
    near_j = np.full(n_pts, -1, dtype=np.int32)
    near_s = np.zeros(n_pts, dtype=np.int8)
    crack_gap = np.zeros(n_pts, dtype=np.float64)
    crack_nid = np.full(n_pts, -1, dtype=np.int32)

    r_val = np.zeros(n_pts, dtype=np.float64)
    r_grd = np.zeros((n_pts, 3), dtype=np.float64)
    p_val = np.zeros(n_pts, dtype=np.float64)
    p_grd = np.zeros((n_pts, 3), dtype=np.float64)
    z_val = zv.copy()
    z_grd = np.zeros((n_pts, 3), dtype=np.float64)
    z_grd[:, 2] = 1.0
    l_val = np.full(n_pts, -10.0, dtype=np.float64)
    l_grd = np.zeros((n_pts, 3), dtype=np.float64)
    l_grd[:, 0] = 1.0 / max(kin.recipe.nominal_pitch_um, 20.0)
    det_j = np.ones(n_pts, dtype=np.float64)

    has_cand = cand_m >= 0
    if bool(np.any(has_cand)):
        idx_c = np.nonzero(has_cand)[0]
        for m_i in np.unique(cand_m[idx_c]):
            m = int(m_i)
            sub = idx_c[cand_m[idx_c] == m].astype(np.int32)
            (
                xi, yi, zi, dec_m, in_cell, in_crk, wd, nj, ns, cg, cn
            ) = _invert_block_and_verify_cell(
                kin, shards, m, sub, leaf_w[sub], xv[sub], yv[sub], zv[sub],
                d_ready, w_lam, w_phi, w_r, w_z,
            )
            ok_mat = in_cell & (~in_crk)
            # Points outside block m's intact cell -> WEDGE; inside aperture -> CRACK
            void_kind[sub[~in_cell]] = int(V4VoidKind.WEDGE)
            is_crk_sub = in_cell & in_crk
            void_kind[sub[is_crk_sub]] = int(V4VoidKind.CRACK)
            if bool(np.any(is_crk_sub)):
                s_ck = sub[is_crk_sub]
                crack_gap[s_ck] = cg[is_crk_sub]
                crack_nid[s_ck] = cn[is_crk_sub]
            if bool(np.any(ok_mat)):
                s_ok = sub[ok_mat]
                block_m[s_ok] = m
                x_int[s_ok, 0] = xi[ok_mat]
                x_int[s_ok, 1] = yi[ok_mat]
                x_int[s_ok, 2] = zi[ok_mat]
                wall_dist[s_ok] = wd[ok_mat]
                near_j[s_ok] = nj[ok_mat]
                near_s[s_ok] = ns[ok_mat]
                r_val[s_ok] = dec_m.r_ref.val[ok_mat]
                r_grd[s_ok] = dec_m.r_ref.grad[ok_mat]
                p_val[s_ok] = dec_m.phi_ref.val[ok_mat]
                p_grd[s_ok] = dec_m.phi_ref.grad[ok_mat]
                z_val[s_ok] = dec_m.z_ref.val[ok_mat]
                z_grd[s_ok] = dec_m.z_ref.grad[ok_mat]
                l_val[s_ok] = dec_m.lam.val[ok_mat]
                l_grd[s_ok] = dec_m.lam.grad[ok_mat]
                det_j[s_ok] = dec_m.det_j_inv[ok_mat]

    is_mat = (
        (block_m >= 0)
        & (l_val >= -0.5)
        & (l_val < float(kin.recipe.n_turns) - 0.5)
    )
    # Any block point falling inside core hole r < r_inner becomes CAVERN void
    in_hole = (block_m >= 0) & (~is_mat)
    if bool(np.any(in_hole)):
        block_m[in_hole] = -1
        void_kind[in_hole] = np.where(
            l_val[in_hole] < 0.0, int(V4VoidKind.CAVERN), int(V4VoidKind.EXTERIOR)
        ).astype(np.int8)

    # Evaluate O(1) continuous closing mask strictly on void points (material points always inside!)
    export_e = np.full(n_pts, -shards.r_d0_um, dtype=np.float64)
    export_g = np.zeros((n_pts, 3), dtype=np.float64)
    export_g[:, 0] = 1.0
    d_mat = np.zeros(n_pts, dtype=np.float64)
    n_wall = np.zeros((n_pts, 3), dtype=np.float64)
    n_wall[:, 0] = 1.0
    void_mask = ~is_mat
    if compute_closing_mask and bool(np.any(void_mask)):
        vi = np.nonzero(void_mask)[0]
        ev, gv, dm, nw = eval_v4_closing_mask_void(
            shards, leaf_w[vi], xv[vi], yv[vi], zv[vi], kin=kin, pt_void_kind=void_kind[vi]
        )
        export_e[vi] = ev
        export_g[vi] = gv
        d_mat[vi] = dm
        n_wall[vi] = nw

    # World-space cell boundary distance for moved blocks and near-scroll void points
    need_ww = (is_mat & (leaves.has_motion[np.maximum(block_m, 0)] != 0)) | (
        compute_closing_mask & void_mask & (export_e < 260.0)
    )
    world_wd = _compute_world_cell_clearance(
        kin, shards, leaf_w, xv, yv, zv, need_ww, d_ready, w_lam, w_phi, w_r, w_z
    )
    if bool(np.any(is_mat)):
        mi = np.nonzero(is_mat)[0]
        gln = np.maximum(
            np.sqrt(l_grd[mi, 0] ** 2 + l_grd[mi, 1] ** 2 + l_grd[mi, 2] ** 2), _EPS
        )
        d_lam_lo = (l_val[mi] + 0.5) / gln
        d_lam_hi = (float(kin.recipe.n_turns) - 0.5 - l_val[mi]) / gln
        ww_m = np.where(leaves.has_motion[block_m[mi]] != 0, world_wd[mi], wall_dist[mi])
        wall_dist[mi] = np.maximum(
            0.0, np.minimum(np.minimum(wall_dist[mi], ww_m), np.minimum(d_lam_lo, d_lam_hi))
        )
        world_wd[mi] = ww_m

    r_core_arr = _apply_v4_core_bed_override(
        kin, shards, xv, yv, zv, d_ready, w_lam, w_phi, w_r, w_z,
        block_m, void_kind, is_mat, r_val, wall_dist, world_wd, export_e, export_g,
    )
    _apply_v4_delam_lenses_override(
        shards, block_m, void_kind, is_mat, r_val, p_val, z_val, l_val, l_grd,
        wall_dist, world_wd, d_mat, n_wall, export_e, export_g,
    )

    fmask = np.where(block_m >= 0, leaves.fault_side_mask[np.maximum(block_m, 0)], np.uint32(0))
    rbits = _compute_regime_bits_v4(leaves, leaf_w, block_m, void_kind, wall_dist, d_mat, export_e)
    intact_all = IntactDecodeDual(
        r_ref=Dual3(r_val, r_grd),
        phi_ref=Dual3(p_val, p_grd),
        z_ref=Dual3(z_val, z_grd),
        lam=Dual3(l_val, l_grd),
        det_j_inv=det_j,
    )
    return V4PointEval(
        leaf_w=leaf_w,
        block_m=block_m,
        void_kind=void_kind,
        is_material=is_mat,
        x_intact_xyz=x_int,
        intact=intact_all,
        wall_dist_um=wall_dist,
        near_face_node=near_j,
        near_face_side=near_s,
        fault_side_mask=fmask,
        regime_bits=rbits,
        export_e_um=export_e,
        export_grad_xyz=export_g,
        d_mat_um=d_mat,
        wall_normal_xyz=n_wall,
        world_wall_dist_um=world_wd,
        crack_gap_um=crack_gap,
        crack_node_id=crack_nid,
        r_core_um=r_core_arr,
    )


def _resolve_v4_wrap_slots(
    kin: ScrollKinematics,
    lam: NDArray[np.float64],
    phi: NDArray[np.float64],
    z_ref: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Resolve exact uniform V4 shared wrap slot ``k`` and boundaries ``(b_lo, b_hi)``."""
    seed = kin.recipe.seed
    k0 = np.rint(lam).astype(np.int64)
    th_m = _TWO_PI * (k0.astype(np.float64) - 0.5) + phi
    th_p = _TWO_PI * (k0.astype(np.float64) + 0.5) + phi
    bm, _, _ = eval_shared_beta_grad_vec(seed, k0, th_m, z_ref)
    bp, _, _ = eval_shared_beta_grad_vec(seed, k0 + 1, th_p, z_ref)
    b_lo = (k0.astype(np.float64) - 0.5) + np.clip(bm, -MAX_SLOT_BETA, MAX_SLOT_BETA)
    b_hi = (k0.astype(np.float64) + 0.5) + np.clip(bp, -MAX_SLOT_BETA, MAX_SLOT_BETA)

    go_lo = lam < b_lo
    go_hi = lam >= b_hi
    k_out = k0.copy()
    if bool(np.any(go_lo)):
        il = np.nonzero(go_lo)[0]
        k_out[il] -= 1
        th_l = _TWO_PI * (k_out[il].astype(np.float64) - 0.5) + phi[il]
        bl, _, _ = eval_shared_beta_grad_vec(seed, k_out[il], th_l, z_ref[il])
        b_hi[il] = b_lo[il]
        b_lo[il] = (k_out[il].astype(np.float64) - 0.5) + np.clip(bl, -MAX_SLOT_BETA, MAX_SLOT_BETA)
    if bool(np.any(go_hi)):
        ih = np.nonzero(go_hi)[0]
        k_out[ih] += 1
        th_h = _TWO_PI * (k_out[ih].astype(np.float64) + 0.5) + phi[ih]
        bh, _, _ = eval_shared_beta_grad_vec(seed, k_out[ih] + 1, th_h, z_ref[ih])
        b_lo[ih] = b_hi[ih]
        b_hi[ih] = (k_out[ih].astype(np.float64) + 0.5) + np.clip(bh, -MAX_SLOT_BETA, MAX_SLOT_BETA)
    return k_out, b_lo, b_hi


def evaluate_stratigraphy_v4(
    kin: ScrollKinematics,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    *,
    compute_closing_mask: bool = True,
) -> tuple[V4PointEval, InverseDecodeResult, StratigraphyEval]:
    """Adapt V4 shattered blocks to ``InverseDecodeResult`` and ``StratigraphyEval``."""
    v4 = eval_v4_points(kin, x_um, y_um, z_um, compute_closing_mask=compute_closing_mask)
    n_pts = v4.leaf_w.size
    rec = kin.recipe
    dec_i = v4.intact
    lam = dec_i.lam.val
    gl = dec_i.lam.grad
    phi = dec_i.phi_ref.val
    z_ref = dec_i.z_ref.val
    r_ref = dec_i.r_ref.val

    k_raw, b_lo, b_hi = _resolve_v4_wrap_slots(kin, lam, phi, z_ref)
    in_wraps = v4.is_material & (k_raw >= 0) & (k_raw < rec.n_turns)
    wrap_id = np.where(in_wraps, k_raw, -1).astype(np.int16)

    gl_norm = np.maximum(np.sqrt(np.sum(gl * gl, axis=1)), 1.0e-6)
    pitch_um = 1.0 / gl_norm
    slot_w = np.maximum((b_hi - b_lo) * pitch_um, rec.min_slot_width_um)
    s_slot = np.clip((lam - b_lo) * pitch_um, 0.0, slot_w)

    theta = _TWO_PI * np.maximum(k_raw.astype(np.float64), 0.0) + phi
    u_um = kin.spiral.arc_length_u(theta)
    v_um = z_ref
    x_ref = r_ref * np.cos(phi)
    y_ref = r_ref * np.sin(phi)
    w_alo, t_ply, w_del, w_ahi, mu_ply, delam_m, kol_m, _, _ = partition_slot_compartments(
        kin,
        k_raw,
        u_um,
        v_um,
        slot_w,
        x_ref_um=x_ref,
        y_ref_um=y_ref,
        r_ref_um=r_ref,
    )

    s_mid = w_alo + t_ply + 0.5 * w_del
    n_um = s_slot - s_mid
    in_recto = in_wraps & (s_slot >= w_alo) & (s_slot < w_alo + t_ply)
    in_delam = in_wraps & (s_slot >= w_alo + t_ply) & (s_slot < w_alo + t_ply + w_del)
    in_verso = in_wraps & (s_slot >= w_alo + t_ply + w_del) & (s_slot < w_alo + 2.0 * t_ply + w_del)
    d_recto = np.abs(s_slot - (w_alo + 0.5 * t_ply)) - 0.5 * t_ply
    d_verso = np.abs(s_slot - (w_alo + 1.5 * t_ply + w_del)) - 0.5 * t_ply
    sdf_um = np.where(in_wraps, np.minimum(d_recto, d_verso), np.maximum(v4.d_mat_um, 25.0))

    hull_mask = v4.export_e_um <= 0.0
    ply_kind = np.full(n_pts, int(PlyKind.EXTERIOR_MASKED), dtype=np.int8)
    ply_kind[hull_mask & (~in_wraps)] = int(PlyKind.MASKED_AIR)
    ply_kind[hull_mask & (v4.void_kind == int(V4VoidKind.CAVERN))] = int(PlyKind.CAVERN)
    ply_kind[hull_mask & (v4.void_kind == int(V4VoidKind.CRACK))] = int(PlyKind.FRACTURE_CORRIDOR)
    ply_kind[in_wraps] = int(PlyKind.AIR_GAP)
    ply_kind[in_recto] = int(PlyKind.RECTO_PLY)
    ply_kind[in_delam] = int(PlyKind.DELAM_GAP)
    ply_kind[in_verso] = int(PlyKind.VERSO_PLY)

    # Normal in ZYX convention along increasing wrap index
    n_xyz = gl / gl_norm[:, None]
    normal_zyx = np.stack([n_xyz[:, 2], n_xyz[:, 1], n_xyz[:, 0]], axis=1)
    kol_mask = in_wraps & kol_m
    zeros_i32 = np.zeros(n_pts, dtype=np.int32)
    zeros_u16 = np.zeros(n_pts, dtype=np.uint16)
    zeros_f64 = np.zeros(n_pts, dtype=np.float64)
    false_b = np.zeros(n_pts, dtype=np.bool_)

    dec_res = InverseDecodeResult(
        r_ref_um=r_ref,
        phi_ref_rad=phi,
        z_ref_um=z_ref,
        lam=lam,
        grad_lam_xyz=gl,
        grad_r_ref_xyz=dec_i.r_ref.grad,
        grad_phi_xyz=dec_i.phi_ref.grad,
        grad_z_ref_xyz=dec_i.z_ref.grad,
        det_j_inv=dec_i.det_j_inv,
        piece_id=v4.block_m,
        in_fracture_gap=(v4.void_kind == int(V4VoidKind.CRACK)),
        cavity_id=np.full(n_pts, -1, dtype=np.int16),
        cavity_kind=np.zeros(n_pts, dtype=np.int8),
        d_removed_um=np.where(v4.is_material, -v4.wall_dist_um, v4.d_mat_um),
        d_outside_um=v4.d_mat_um,
        export_mask_sdf_um=v4.export_e_um,
        lam_carrier=lam,
        grad_lam_carrier_xyz=gl,
        s_cavern_id=np.where(
            v4.void_kind == int(V4VoidKind.CAVERN), v4.leaf_w, -1
        ).astype(np.int32),
        s_cavern_floor_wrap=zeros_i32,
        s_cavern_roof_wrap=zeros_i32,
        s_cavern_xi=zeros_f64,
        kink_mask=false_b,
        hairpin_mask=false_b,
        in_anvil=false_b,
        fault_side_mask=(v4.fault_side_mask & np.uint32(0xFFFF)).astype(np.uint16),
        fault_cover_mask=zeros_u16,
        fault_dist_um=v4.wall_dist_um,
        fault_slip_um=zeros_f64,
        q_strip=np.full(n_pts, float(rec.n_turns) - 0.5, dtype=np.float64),
        r_core_um=v4.r_core_um,
        z_c_um=z_ref,
        grad_z_c_xyz=dec_i.z_ref.grad,
        kunit_band_mask=zeros_u16,
        kunit_side_mask=zeros_u16,
        d_pocket_um=np.full(n_pts, _FAR_DIST_UM, dtype=np.float64),
        pocket_id=np.full(n_pts, -1, dtype=np.int16),
        pocket_kind=np.full(n_pts, int(PocketKind.MASKED_AIR), dtype=np.int8),
        pocket_ash_scale=zeros_f64,
        in_b_void=false_b,
        b_void_conn=zeros_i32,
        b_void_width_lam=zeros_f64,
        in_b_fold=false_b,
        hinge_strain=zeros_f64,
        hinge_s_tau_um=zeros_f64,
        hinge_grad_s_xyz=np.zeros((n_pts, 3), dtype=np.float64),
        hinge_key=np.zeros(n_pts, dtype=np.int64),
        export_grad_xyz=v4.export_grad_xyz,
        d_from_mat_um=v4.d_mat_um,
        ext_conc=zeros_f64,
        ext_up_nz=v4.wall_normal_xyz[:, 2],
    )
    strat = StratigraphyEval(
        wrap_id=wrap_id,
        piece_id=v4.block_m,
        ply_kind=ply_kind,
        u_um=u_um,
        v_um=v_um,
        theta_rad=theta,
        n_um=n_um,
        normal_zyx=normal_zyx,
        sdf_um=sdf_um,
        slot_width_um=slot_w,
        s_slot_um=s_slot,
        w_air_lo_um=w_alo,
        t_ply_um=t_ply,
        w_delam_um=w_del,
        w_air_hi_um=w_ahi,
        mu_ply=mu_ply,
        crack_atten=np.ones(n_pts, dtype=np.float64),
        crack_mask=(v4.void_kind == int(V4VoidKind.CRACK)),
        delam_mask=in_wraps & delam_m,
        hinge_mask=false_b,
        kollesis_mask=kol_mask,
        hull_mask=hull_mask,
        intact_material_mask=in_wraps,
        source_wrap_id=wrap_id,
        overlay_kind=np.full(n_pts, int(OverlayKind.NONE), dtype=np.int8),
        overlay_id=np.full(n_pts, -1, dtype=np.int16),
        free_end_dist_um=v4.wall_dist_um,
        hinge_broken_mask=false_b,
        crack_zone_mask=false_b,
        fracture_mate_kind=np.where(
            v4.near_face_node >= 0, int(FractureMateKind.MACRO_FAULT), int(FractureMateKind.NONE)
        ).astype(np.int8),
        fracture_mate_event=v4.near_face_node,
        fracture_mate_bank=v4.near_face_side,
    )
    return v4, dec_res, strat
