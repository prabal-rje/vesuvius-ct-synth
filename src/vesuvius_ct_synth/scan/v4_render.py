"""V4 Python box-integrated CT renderer mirroring ``native/scroll_v4_render.h`` bit-for-bit.

Evaluates continuous multi-scale box-integrated papyrus attenuation, O(1) morphological closing
mask coverage ``f_M``, linearized block-to-void wall transitions, and cupping/ring artifacts on
arbitrary 3D world coordinates (aligned pyramid levels L0..L5, unrolled pages, or oblique grids).

File map:
- Helpers: 3-component descending width sorter and V4 multi-wrap slab integrator.
- Public renderer: render_v4_points_linear_f64 matching C99 to <= 1e-8 linear gray.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scan.scanner import (
    KernelTables,
    ScanProfile,
    eval_cupping_and_rings_u8,
    eval_q_slab_fraction,
)
from vesuvius_ct_synth.scan.texture import eval_discrete_slot_mu_vec
from vesuvius_ct_synth.scroll.kinematics import ScrollKinematics
from vesuvius_ct_synth.scroll.spec import MorphologyFamily
from vesuvius_ct_synth.scroll.stack_ops import eval_shared_beta_grad_vec
from vesuvius_ct_synth.scroll.stratigraphy import partition_slot_compartments
from vesuvius_ct_synth.scroll.v4_damage import (
    eval_v4_fray_keeps_pt,
    eval_v4_void_minerals_pt,
    eval_v4_void_wisps_and_scraps_pt,
)
from vesuvius_ct_synth.scroll.v4_eval import V4PointEval, eval_v4_points
from vesuvius_ct_synth.stateless_fields import plane_box_cdf_f64

# === Helpers ===

_EPS: Final[float] = 1.0e-12
_TWO_PI: Final[float] = 2.0 * math.pi
_MAX_WRAP_SPAN: Final[int] = 6


def _sort3_vec_desc(
    w0: NDArray[np.float64],
    w1: NDArray[np.float64],
    w2: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized elementwise descending sort of three non-negative box-projection widths."""
    a = np.abs(w0)
    b = np.abs(w1)
    c = np.abs(w2)
    a1 = np.maximum(a, b)
    b1 = np.minimum(a, b)
    b2 = np.maximum(b1, c)
    c2 = np.minimum(b1, c)
    return np.maximum(a1, b2), np.minimum(a1, b2), c2


def _eval_v4_export_mask_frac(
    v4: V4PointEval,
    edge_xyz_um: tuple[float, float, float],
) -> NDArray[np.float64]:
    """Exact box-integrated V4 closing-mask coverage ``f_M in [0, 1]`` via ``plane_box_cdf``."""
    hx, hy, hz = edge_xyz_um
    ge = v4.export_grad_xyz
    gn = np.maximum(np.sqrt(ge[:, 0] * ge[:, 0] + ge[:, 1] * ge[:, 1] + ge[:, 2] * ge[:, 2]), _EPS)
    ma, mb, mc = _sort3_vec_desc(
        hx * np.abs(ge[:, 0]) / gn,
        hy * np.abs(ge[:, 1]) / gn,
        hz * np.abs(ge[:, 2]) / gn,
    )
    # e <= 0 inside mask M(x) => F_Q(0; center=e, widths=(ma, mb, mc))
    return plane_box_cdf_f64(
        np.zeros(v4.export_e_um.size, dtype=np.float64),
        phi_center=v4.export_e_um,
        widths=(ma, mb, mc),
    )


def _integrate_v4_material_wraps(
    kin: ScrollKinematics,
    v4: V4PointEval,
    idx_m: NDArray[np.intp],
    *,
    edge_xyz_um: tuple[float, float, float],
    kernels: KernelTables,
    use_system_marginal: bool,
    include_micro_texture: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact uniform-slot multi-wrap Q_k integration on surviving V4 material points."""
    rec = kin.recipe
    is_pan = rec.family is MorphologyFamily.PANCAKE
    hx, hy, hz = edge_xyz_um
    dec = v4.intact
    lam = dec.lam.val[idx_m]
    gl = dec.lam.grad[idx_m]
    phi = dec.phi_ref.val[idx_m]
    gp = dec.phi_ref.grad[idx_m]
    r_ref = dec.r_ref.val[idx_m]
    z_ref = dec.z_ref.val[idx_m]
    gz = dec.z_ref.grad[idx_m]
    n_m = idx_m.size

    gl_norm = np.maximum(np.sqrt(gl[:, 0] ** 2 + gl[:, 1] ** 2 + gl[:, 2] ** 2), _EPS)
    d_pitch = 1.0 / gl_norm
    wx_n = hx * np.abs(gl[:, 0]) * d_pitch
    wy_n = hy * np.abs(gl[:, 1]) * d_pitch
    wz_n = hz * np.abs(gl[:, 2]) * d_pitch
    w_tot_turns = (wx_n + wy_n + wz_n) * gl_norm
    k_span = int(
        min(
            _MAX_WRAP_SPAN,
            max(1, int(math.ceil(float(np.max(0.5 * w_tot_turns + 45.0 * gl_norm + 0.5))))),
        )
    )

    k_center = np.rint(lam).astype(np.int64)
    r_eff_u = np.maximum(r_ref, 500.0)
    x_ref = r_ref * np.cos(phi)
    y_ref = r_ref * np.sin(phi)

    n_edges = 2 * k_span + 2
    b_edges: list[NDArray[np.float64]] = []
    bp_edges: list[NDArray[np.float64]] = []
    bz_edges: list[NDArray[np.float64]] = []
    for ei in range(n_edges):
        kh = k_center - k_span + ei
        th_h = _TWO_PI * (kh.astype(np.float64) - 0.5) + phi
        bv, bp, bz = eval_shared_beta_grad_vec(rec.seed, kh, th_h, z_ref)
        b_edges.append((kh.astype(np.float64) - 0.5) + bv)
        bp_edges.append(bp)
        bz_edges.append(bz)

    mu_sum = np.zeros(n_m, dtype=np.float64)
    paper_sum = np.zeros(n_m, dtype=np.float64)
    ones_m = np.ones(n_m, dtype=np.float64)

    for wi in range(2 * k_span + 1):
        k_nb = k_center - k_span + wi
        valid = (k_nb >= 0) & (k_nb < rec.n_turns)
        if not bool(np.any(valid)):
            continue
        lam_lo = b_edges[wi]
        lam_hi = b_edges[wi + 1]
        dm_dp = 0.5 * (bp_edges[wi] + bp_edges[wi + 1])
        dm_dz = 0.5 * (bz_edges[wi] + bz_edges[wi + 1])
        g_slot = gl - dm_dp[:, None] * gp - dm_dz[:, None] * gz
        gs_norm = np.maximum(
            np.sqrt(g_slot[:, 0] ** 2 + g_slot[:, 1] ** 2 + g_slot[:, 2] ** 2), _EPS
        )
        d_p = 1.0 / gs_norm
        n_hat = g_slot * d_p[:, None]
        w_n_slot = (
            hx * np.abs(n_hat[:, 0]),
            hy * np.abs(n_hat[:, 1]),
            hz * np.abs(n_hat[:, 2]),
        )
        w_slot = np.maximum((lam_hi - lam_lo) * d_p, 5.0)
        th_nb = _TWO_PI * np.maximum(k_nb.astype(np.float64), 0.0) + phi
        u_nb = kin.spiral.arc_length_u(th_nb)
        a_lo, t_p, w_dl, _, mu_ply, _, _, _, cr_att = partition_slot_compartments(
            kin, k_nb, u_nb, z_ref, w_slot,
            x_ref_um=x_ref, y_ref_um=y_ref, r_ref_um=r_ref,
        )
        w_air_old = np.maximum(w_slot - 2.0 * t_p - w_dl, 0.0)
        frac_old = np.where(w_air_old > 1.0e-6, a_lo / np.maximum(w_air_old, 1.0e-6), 0.5)
        if not is_pan:
            t_cap_v4 = np.maximum(0.5, 0.5 * (w_slot - w_dl - np.minimum(12.0, 0.12 * w_slot)))
            t_p = np.minimum(t_cap_v4, 1.38 * t_p)
            w_air_new = np.maximum(w_slot - 2.0 * t_p - w_dl, 0.0)
            a_lo = w_air_new * (0.19 + 0.62 * frac_old)
        else:
            t_cap_pan = np.maximum(0.5, 0.5 * (w_slot - w_dl - np.minimum(6.0, 0.06 * w_slot)))
            t_p = np.minimum(t_cap_pan, 1.26 * t_p)
            w_air_new = np.maximum(w_slot - 2.0 * t_p - w_dl, 0.0)
            a_lo = w_air_new * (0.19 + 0.62 * frac_old)
        base_n = lam_lo * d_p
        center_n = lam * d_p
        f_slot = eval_q_slab_fraction(
            base_n, base_n + w_slot, center_um=center_n, widths_um=w_n_slot,
            kernels=kernels, use_system_marginal=use_system_marginal,
        )
        f_r = eval_q_slab_fraction(
            base_n + a_lo, base_n + a_lo + t_p, center_um=center_n, widths_um=w_n_slot,
            kernels=kernels, use_system_marginal=use_system_marginal,
        )
        f_v = eval_q_slab_fraction(
            base_n + a_lo + t_p + w_dl, base_n + a_lo + 2.0 * t_p + w_dl,
            center_um=center_n, widths_um=w_n_slot,
            kernels=kernels, use_system_marginal=use_system_marginal,
        )
        f_slot = np.where(valid, f_slot, 0.0)
        f_r = np.where(valid, f_r, 0.0)
        f_v = np.where(valid, f_v, 0.0)
        mu_base = np.minimum(
            (1.12 * mu_ply * cr_att) if is_pan else (1.16 * mu_ply * cr_att),
            1.10 if is_pan else 1.20,
        )
        sh = kin.v4_shards
        assert sh is not None
        if sh.enable_v4_damage:
            fmr = np.ones(n_m, dtype=np.float64)
            fbr = np.ones(n_m, dtype=np.float64)
            fmv = np.ones(n_m, dtype=np.float64)
            fbv = np.ones(n_m, dtype=np.float64)
            h_eff = (hx * hy * hz) ** (1.0 / 3.0)
            bm_sub = v4.block_m[idx_m]
            wd_sub = v4.wall_dist_um[idx_m]
            l_dmg = sh.leaves.damage
            l_enc = sh.leaves.enclosure
            for pi in range(n_m):
                if not bool(valid[pi]) or abs(float(f_slot[pi])) <= 1.0e-9:
                    continue
                bm_i = int(bm_sub[pi])
                r_m, r_b, v_m, v_b = eval_v4_fray_keeps_pt(
                    rec.seed,
                    bm_i,
                    int(k_nb[pi]),
                    float(u_nb[pi]),
                    float(z_ref[pi]),
                    float(wd_sub[pi]),
                    float(l_dmg[bm_i]),
                    float(l_enc[bm_i]),
                    h_eff,
                    is_pancake=is_pan,
                )
                fmr[pi], fbr[pi], fmv[pi], fbv[pi] = r_m, r_b, v_m, v_b
        else:
            fmr, fbr, fmv, fbv = ones_m, ones_m, ones_m, ones_m
        mu_sum += eval_discrete_slot_mu_vec(
            rec.seed,
            is_pancake=is_pan,
            u_um=u_nb,
            v_um=z_ref,
            r_eff_um=r_eff_u,
            grad_phi_xyz=gp,
            grad_z_ref_xyz=gz,
            n_hat_xyz=n_hat,
            base_n=base_n,
            center_n=center_n,
            wn_xyz=w_n_slot,
            a_lo=a_lo,
            t_p=t_p,
            w_dl=w_dl,
            w_slot=w_slot,
            f_r=f_r,
            f_v=f_v,
            f_slot=f_slot,
            f_tear=ones_m,
            mu_bar=mu_base,
            edge_xyz_um=edge_xyz_um,
            kernels=kernels,
            use_system_marginal=use_system_marginal,
            include_micro_texture=include_micro_texture,
            f_mat_r=fmr,
            f_bnd_r=fbr,
            f_mat_v=fmv,
            f_bnd_v=fbv,
            is_v4=True,
        )
        paper_sum += f_r + f_v
    return mu_sum, paper_sum


def _eval_v4_void_constituents_vec(
    kin: ScrollKinematics,
    v4: V4PointEval,
    idx_v: NDArray[np.intp],
    xv: NDArray[np.float64],
    yv: NDArray[np.float64],
    zv: NDArray[np.float64],
    *,
    edge_xyz_um: tuple[float, float, float],
    include_minerals: bool,
) -> NDArray[np.float64]:
    """Evaluate gravity-settled cavity/ledge/vein minerals + curved 3D wisps & scraps."""
    sh = kin.v4_shards
    assert sh is not None
    hx, hy, hz = edge_xyz_um
    h_eff = (hx * hy * hz) ** (1.0 / 3.0)
    seed = kin.recipe.seed
    is_pan = sh.is_pancake
    g_dir = sh.gravity_dir
    c_mu = kin.v2.c_mu_scale
    leaves = sh.leaves
    out = np.zeros(idx_v.size, dtype=np.float64)
    for k, pi in enumerate(idx_v):
        lw = int(v4.leaf_w[pi])
        vk = int(v4.void_kind[pi])
        px, py, pz = float(xv[pi]), float(yv[pi]), float(zv[pi])
        dm = float(v4.d_mat_um[pi])
        nw = (
            float(v4.wall_normal_xyz[pi, 0]),
            float(v4.wall_normal_xyz[pi, 1]),
            float(v4.wall_normal_xyz[pi, 2]),
        )
        dmg_l = float(leaves.damage[lw])
        f_min = 0.0
        mu_min = 0.0
        if include_minerals:
            blo = (
                float(leaves.bbox_lo[lw, 0]),
                float(leaves.bbox_lo[lw, 1]),
                float(leaves.bbox_lo[lw, 2]),
            )
            bhi = (
                float(leaves.bbox_hi[lw, 0]),
                float(leaves.bbox_hi[lw, 1]),
                float(leaves.bbox_hi[lw, 2]),
            )
            f_min, mu_min = eval_v4_void_minerals_pt(
                seed,
                is_pancake=is_pan,
                void_kind=vk,
                leaf_w=lw,
                xw=px,
                yw=py,
                zw=pz,
                hx=hx,
                hy=hy,
                hz=hz,
                d_mat_um=dm,
                wall_normal=nw,
                crack_gap_um=float(v4.crack_gap_um[pi]),
                crack_node_id=int(v4.crack_node_id[pi]),
                g_dir=g_dir,
                bbox_lo=blo,
                bbox_hi=bhi,
                fill_frac=float(leaves.fill_frac[lw]),
                dmg_leaf=dmg_l,
                height_um=kin.recipe.lattice.height_um,
                cy0_um=kin.recipe.lattice.rotation_axis_yx_l0[0] * kin.recipe.lattice.voxel_um_l0,
            )
        mu_wisp = eval_v4_void_wisps_and_scraps_pt(
            seed,
            is_pancake=is_pan,
            void_kind=vk,
            xw=px,
            yw=py,
            zw=pz,
            d_mat_um=dm,
            wall_normal=nw,
            dmg_leaf=dmg_l,
            h_eff=h_eff,
            c_mu_scale=c_mu,
        )
        out[k] = f_min * mu_min + (1.0 - f_min) * mu_wisp
    return out


# === Public renderer ===


def _render_v4_points_leaf_f64(
    kin: ScrollKinematics,
    profile: ScanProfile,
    kernels: KernelTables,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    include_cupping_rings: bool = True,
    include_micro_texture: bool = True,
    include_minerals: bool = True,
    use_system_marginal: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Single-level V4 point evaluation mirroring ``v4_render_one_point_leaf`` bit-for-bit."""
    xv = np.asarray(x_um, dtype=np.float64).ravel()
    yv = np.asarray(y_um, dtype=np.float64).ravel()
    zv = np.asarray(z_um, dtype=np.float64).ravel()
    n_pts = xv.size
    if n_pts == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return empty_f, empty_f, np.empty(0, dtype=np.bool_)

    v4 = eval_v4_points(kin, xv, yv, zv)
    f_mask = _eval_v4_export_mask_frac(v4, edge_xyz_um)
    live = f_mask > 1.0e-7

    mu_total = np.zeros(n_pts, dtype=np.float64)
    mat_live = live & v4.is_material
    if bool(np.any(mat_live)):
        idx_m = np.nonzero(mat_live)[0]
        mu_m, _ = _integrate_v4_material_wraps(
            kin,
            v4,
            idx_m,
            edge_xyz_um=edge_xyz_um,
            kernels=kernels,
            use_system_marginal=use_system_marginal,
            include_micro_texture=include_micro_texture,
        )
        # Never clamp negative Paganin/unsharp side-lobes (preserves cross-scale linearity!)
        # Note: partition_slot_compartments already applies kin.v2.c_mu_scale.
        mu_total[idx_m] = mu_m

    sh = kin.v4_shards
    assert sh is not None
    void_live = live & (~v4.is_material)
    if sh.enable_v4_damage and bool(np.any(void_live)):
        idx_v = np.nonzero(void_live)[0]
        mu_total[idx_v] = _eval_v4_void_constituents_vec(
            kin,
            v4,
            idx_v,
            xv,
            yv,
            zv,
            edge_xyz_um=edge_xyz_um,
            include_minerals=include_minerals,
        )

    hx, hy, hz = edge_xyz_um
    vox_diag = math.sqrt(hx * hx + hy * hy + hz * hz)
    r_trig = (1.15 if sh.is_pancake else 1.55) * vox_diag
    # Flag mask edges and wall-straddling L3 voxels for 1-level 2x2x2 ownership-attenuation integral
    void_wd = np.minimum(v4.d_mat_um, v4.world_wall_dist_um)
    need_ref = (
        (np.abs(v4.export_e_um) < r_trig)
        | (live & v4.is_material & ((v4.wall_dist_um < r_trig) | (v4.intact.r_ref.val < 7_000.0)))
        | (live & (~v4.is_material) & (void_wd < r_trig))
    )

    y_lin = np.where(
        live, profile.window_offset_w0 + profile.window_gain_wg * mu_total, 0.0
    )
    if include_cupping_rings and bool(np.any(live)):
        li = np.nonzero(live)[0]
        vox_eff = (hx * hy * hz) ** (1.0 / 3.0)
        y_lin[li] = y_lin[li] + eval_cupping_and_rings_u8(
            profile,
            kin.recipe.seed,
            x_um=xv[li],
            y_um=yv[li],
            z_um=zv[li],
            voxel_um=vox_eff,
        )
    f_out = np.where(live, f_mask, 0.0)
    return y_lin, f_out, need_ref


def _render_v4_points_rec_f64(
    kin: ScrollKinematics,
    profile: ScanProfile,
    kernels: KernelTables,
    *,
    xv: NDArray[np.float64],
    yv: NDArray[np.float64],
    zv: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    include_cupping_rings: bool,
    include_micro_texture: bool,
    include_minerals: bool,
    use_system_marginal: bool,
    depth: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Recursive adaptive 2x2x2 ownership-attenuation integral matching C99 bit-for-bit."""
    y_lin, f_out, need_ref = _render_v4_points_leaf_f64(
        kin,
        profile,
        kernels,
        x_um=xv,
        y_um=yv,
        z_um=zv,
        edge_xyz_um=edge_xyz_um,
        include_cupping_rings=include_cupping_rings,
        include_micro_texture=include_micro_texture,
        include_minerals=include_minerals,
        use_system_marginal=use_system_marginal,
    )
    hx, hy, hz = edge_xyz_um
    vox_eff = (hx * hy * hz) ** (1.0 / 3.0)
    if vox_eff >= 48.0 and depth < 1 and bool(np.any(need_ref)):
        idx = np.nonzero(need_ref)[0]
        sub_edge = (0.5 * hx, 0.5 * hy, 0.5 * hz)
        acc_ym = np.zeros(idx.size, dtype=np.float64)
        acc_m = np.zeros(idx.size, dtype=np.float64)
        for oz in (-0.25, 0.25):
            for oy in (-0.25, 0.25):
                for ox in (-0.25, 0.25):
                    sy, sm, _ = _render_v4_points_rec_f64(
                        kin,
                        profile,
                        kernels,
                        xv=xv[idx] + ox * hx,
                        yv=yv[idx] + oy * hy,
                        zv=zv[idx] + oz * hz,
                        edge_xyz_um=sub_edge,
                        include_cupping_rings=include_cupping_rings,
                        include_micro_texture=include_micro_texture,
                        include_minerals=include_minerals,
                        use_system_marginal=use_system_marginal,
                        depth=depth + 1,
                    )
                    acc_ym += sy * sm
                    acc_m += sm
        mm = acc_m / 8.0
        y_lin = y_lin.copy()
        f_out = f_out.copy()
        f_out[idx] = mm
        y_lin[idx] = np.where(mm > _EPS, (acc_ym / 8.0) / np.maximum(mm, _EPS), 0.0)
        need_ref = np.zeros_like(need_ref)
    return y_lin, f_out, need_ref


def render_v4_points_linear_f64(
    kin: ScrollKinematics,
    profile: ScanProfile,
    kernels: KernelTables,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    include_cupping_rings: bool = True,
    include_micro_texture: bool = True,
    include_minerals: bool = True,
    use_system_marginal: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Evaluate V4 linear CT signal ``(y_lin, f_mask, need_ref)`` matching C99 bit-for-bit."""
    return _render_v4_points_rec_f64(
        kin,
        profile,
        kernels,
        xv=np.asarray(x_um, dtype=np.float64).ravel(),
        yv=np.asarray(y_um, dtype=np.float64).ravel(),
        zv=np.asarray(z_um, dtype=np.float64).ravel(),
        edge_xyz_um=edge_xyz_um,
        include_cupping_rings=include_cupping_rings,
        include_micro_texture=include_micro_texture,
        include_minerals=include_minerals,
        use_system_marginal=use_system_marginal,
        depth=0,
    )
