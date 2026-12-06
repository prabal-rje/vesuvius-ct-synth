"""Cross-scale direct box-integrated CT pyramid renderer and stateless micro-attenuation adapter.

Renders any discrete pyramid level ``L0..L5``, continuous/oblique 3D grid, or 2D slice directly
from one immutable ``ProceduralScroll``:
- Exact multi-wrap box integration via ``eval_q_slab_fraction`` (3D plane-box CDF convolved with
  the 1D ESRF BM18 system marginal ``tau``) reproducing real OME-Zarr box-pooled Moire.
- Exact export-mask ``M(x)`` edge pooling reproducing the physical air-collar boundary ramp.
- Stateless zero-mean 2-ply orthogonal vascular fiber & parenchyma texture plus sparse mineral
  crusts and umbilicus ash plugs directly parameterized by ``(u_um, v_um, n_um, wrap_id)``.
- Globally keyed dyadic scanner noise, off-axis cupping, concentric rings, and exact ``2x2x2``
  cascaded IEEE round-to-even release pyramid matching published OME-Zarr volumes bit-for-bit.

File map:
- Modes & options: RenderMode, OutputMode, RenderOptions frozen records.
- Point & box attenuation evaluator: multi-wrap Q_k integration, micro-texture, cavities, and mask.
- Box, grid & whole-scroll renderers: chunked slab rendering with adaptive boundary refinement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.nd_ops import reduce_box_2x_u8
from vesuvius_ct_synth.scan.native_render import render_points_native_f64
from vesuvius_ct_synth.scan.noise_tree import scanner_noise_box_u8_f64
from vesuvius_ct_synth.scan.scanner import (
    KernelTables,
    ScanProfile,
    build_kernel_tables,
    eval_cupping_and_rings_u8,
    eval_q_slab_fraction,
    scan_profile_for,
    window_to_u8,
)
from vesuvius_ct_synth.scan.texture import (
    eval_cavern_wall_needle_mu_scalar,
    eval_discrete_slot_mu_vec,
)
from vesuvius_ct_synth.scan.v4_render import render_v4_points_linear_f64
from vesuvius_ct_synth.scroll.destruction import PocketKind
from vesuvius_ct_synth.scroll.kinematics import (
    InverseDecodeResult,
    eval_bspline_1d,
    smooth_3d_field_f64,
)
from vesuvius_ct_synth.scroll.overlays import (
    GrainHostKind,
    eval_cavern_overlays_vec,
    eval_exterior_rind_occ,
    eval_tear_keep_frac_vec,
    eval_v3_grain_host_vec,
)
from vesuvius_ct_synth.scroll.scroll import ProceduralScroll
from vesuvius_ct_synth.scroll.spec import GeometryVersion, MorphologyFamily, PlyKind
from vesuvius_ct_synth.scroll.stack_ops import (
    eval_shared_beta_grad_vec,
    eval_shared_beta_v5_grad_vec,
)
from vesuvius_ct_synth.scroll.stratigraphy import (
    StratigraphyEval,
    eval_internal_cleft_sdf_um,
    is_wrap_stripped_vec,
    partition_slot_compartments,
    smooth_sheet_field_f64,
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
)
from vesuvius_ct_synth.scroll.v5_folds import eval_v5_packet_warp_fwd_grad_vec
from vesuvius_ct_synth.scroll.v5_ribbons import (
    V5RibbonBlockOp,
    eval_ribbon_dst_mu_and_frac_box,
    eval_ribbon_src_cut_frac_box,
)
from vesuvius_ct_synth.stateless_fields import FieldChannel, plane_box_cdf_f64

# === Modes & options ===

_EPS: Final[float] = 1.0e-12
_CHUNK_VOX: Final[int] = 262_144
_MAX_WRAP_SPAN: Final[int] = 6


class RenderMode(Enum):
    """Rendering strategy controlling speed versus literal native-chain reference."""

    FAST_DIRECT = "fast_direct"
    EXACT_POOLED = "exact_pooled"


class OutputMode(Enum):
    """Unrounded float64 linear signal vs release-windowed uint8 bytes."""

    LINEAR_F64 = "linear_f64"
    RELEASE_U8 = "release_u8"


@dataclass(frozen=True, slots=True)
class RenderOptions:
    """Explicit physical toggles for ablation, consistency audits, and production rendering."""

    include_noise: bool = True
    include_cupping_rings: bool = True
    include_micro_texture: bool = True
    include_minerals: bool = True
    use_system_marginal: bool = True
    refine_boundaries: bool = True
    use_native_accel: bool = True
    ome_zarr_pool: bool = True


DEFAULT_RENDER_OPTIONS: Final[RenderOptions] = RenderOptions()


# === Point & box attenuation evaluator ===


def _umbilicus_core_mu(
    seed: int,
    r_core_arr: NDArray[np.float64],
    dec: InverseDecodeResult,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    f_not_spalled: NDArray[np.float64],
    *,
    include_micro_texture: bool,
    use_breccia: bool,
    is_v5: bool = False,
) -> NDArray[np.float64]:
    """Box-integrated dusty pyroclastic (V5) or 5-octave cuboid breccia (V3) core plug."""
    hx, hy, hz = edge_xyz_um
    gr_v = dec.grad_r_ref_xyz
    f_core = np.where(
        r_core_arr > 1.0,
        plane_box_cdf_f64(
            r_core_arr,
            phi_center=dec.r_ref_um,
            widths=(hx * np.abs(gr_v[:, 0]), hy * np.abs(gr_v[:, 1]), hz * np.abs(gr_v[:, 2])),
        ),
        0.0,
    )
    active = f_core > 1.0e-6
    if not bool(np.any(active)):
        return np.zeros(dec.lam.size, dtype=np.float64)
    if is_v5 and not use_breccia:
        return np.zeros(dec.lam.size, dtype=np.float64)
    if use_breccia:
        out = np.zeros(dec.lam.size, dtype=np.float64)
        ii = np.nonzero(active)[0]
        host_c = GrainHostKind.V5_CORE_BED if is_v5 else GrainHostKind.CORE_BED
        mu_b, _, _ = eval_v3_grain_host_vec(
            seed, host_c, x_um[ii], y_um[ii], z_um[ii], edge_xyz_um, 0.0
        )
        out[ii] = f_core[ii] * mu_b * f_not_spalled[ii]
        return out
    x_ref = dec.r_ref_um * np.cos(dec.phi_ref_rad)
    y_ref = dec.r_ref_um * np.sin(dec.phi_ref_rad)
    core_c = smooth_3d_field_f64(
        seed,
        FieldChannel.MINERAL_GRAINS,
        x_ref,
        y_ref,
        dec.z_ref_um,
        cell_xy_um=700.0,
        cell_z_um=500.0,
        sub_salt=71,
    )
    mu_core = 0.68 + 0.18 * np.tanh(0.8 * core_c)
    if include_micro_texture:
        core_f = smooth_3d_field_f64(
            seed,
            FieldChannel.MINERAL_GRAINS,
            x_ref,
            y_ref,
            dec.z_ref_um,
            cell_xy_um=240.0,
            cell_z_um=200.0,
            sub_salt=72,
        )
        mu_core = mu_core + 0.14 * np.tanh(0.8 * core_f)
    return f_core * np.maximum(0.08, mu_core) * f_not_spalled


def _blend_core_and_spindle(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    f_solid: NDArray[np.float64],
    mu_paper: NDArray[np.float64],
    paper_frac: NDArray[np.float64],
    *,
    include_micro_texture: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Add umbilicus core plug or V5 crushed inner spindle charcoal."""
    rec = scroll.recipe
    v2 = scroll.kinematics.v2
    is_v5 = rec.geometry_version is GeometryVersion.V5
    is_pan = rec.family is MorphologyFamily.PANCAKE
    r_core_arr = (
        dec.r_core_um
        if v2.stripping.enabled
        else np.full(dec.lam.size, rec.r_inner_um, dtype=np.float64)
    )
    mu_total = mu_paper
    if bool(np.any(r_core_arr > 1.0)):
        mu_total = mu_total + _umbilicus_core_mu(
            rec.seed, r_core_arr, dec, x_um, y_um, z_um, edge_xyz_um, f_solid,
            include_micro_texture=include_micro_texture,
            use_breccia=v2.overlays.breccia_enabled,
            is_v5=is_v5,
        )
    del is_pan
    return mu_total, paper_frac, r_core_arr


def _apply_fracture_gap_fill(
    seed: int,
    dec: InverseDecodeResult,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    f_not_spalled: NDArray[np.float64],
    mu_total: NDArray[np.float64],
    *,
    is_v5: bool,
) -> NDArray[np.float64]:
    """Zero V5 fold-crevice fracture gaps or fill legacy V3 faults with angular grains."""
    if not bool(np.any(dec.in_fracture_gap)):
        return mu_total
    ii = np.nonzero(dec.in_fracture_gap)[0]
    out = mu_total.copy()
    if is_v5:
        out[ii] = 0.0
        return out
    mu_f_gap, _, _ = eval_v3_grain_host_vec(
        seed, GrainHostKind.FAULT_CRACK, x_um[ii], y_um[ii], z_um[ii], edge_xyz_um, 65.0
    )
    out[ii] = mu_f_gap * f_not_spalled[ii]
    return out


def _sort3_abs_desc(x: float, y: float, z: float) -> tuple[float, float, float]:
    a, b, c = abs(x), abs(y), abs(z)
    if a < b:
        a, b = b, a
    if b < c:
        b, c = c, b
    if a < b:
        a, b = b, a
    return a, b, c


def _v5_clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _eval_v5_wrap_fray_and_cut(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    k_nb: NDArray[np.int64],
    u_nb: NDArray[np.float64],
    x_um: NDArray[np.float64],
    w_slot: NDArray[np.float64],
    t_p: NDArray[np.float64],
    gs_norm: NDArray[np.float64],
    vox_eff: float,
    valid: NDArray[np.bool_],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """V5c P0 staggered matrix erosion, rooted wispy ligaments, and P2 cliff lip stagger."""
    n = k_nb.size
    f_cut = np.ones(n, dtype=np.float64)
    fmr = np.ones(n, dtype=np.float64)
    fbr = np.ones(n, dtype=np.float64)
    fmv = np.ones(n, dtype=np.float64)
    fbv = np.ones(n, dtype=np.float64)
    rec = scroll.recipe
    seed = rec.seed
    is_pan = rec.family is MorphologyFamily.PANCAKE
    del x_um
    r_outer = max(rec.r_outer_um, 1.0)
    pitch_nom = (rec.r_outer_um - rec.r_inner_um) / float(max(rec.n_turns, 1))
    cut_arr = dec.v5_cut_sdf_um
    tear_arr = dec.v5_tear_dist_um
    w_aa = max(vox_eff, 22.0)

    e0 = smooth_sheet_field_f64(
        seed, FieldChannel.SHEET_CRINKLE_LOCAL, k_nb, u_nb, dec.z_ref_um,
        cell_u_um=600.0, cell_v_um=280.0, sub_salt=91,
    )
    e1 = smooth_sheet_field_f64(
        seed, FieldChannel.SHEET_CRINKLE_LOCAL, k_nb, u_nb, dec.z_ref_um,
        cell_u_um=420.0, cell_v_um=320.0, sub_salt=92,
    )
    e_ply = smooth_sheet_field_f64(
        seed, FieldChannel.SHEET_CRINKLE_LOCAL, k_nb, u_nb, dec.z_ref_um,
        cell_u_um=440.0, cell_v_um=440.0, sub_salt=93,
    )
    e_tail_r = smooth_sheet_field_f64(
        seed, FieldChannel.SHEET_CRINKLE_LOCAL, k_nb, u_nb, dec.z_ref_um,
        cell_u_um=680.0, cell_v_um=480.0, sub_salt=95,
    )
    e_tail_v = smooth_sheet_field_f64(
        seed, FieldChannel.SHEET_CRINKLE_LOCAL, k_nb, u_nb, dec.z_ref_um,
        cell_u_um=680.0, cell_v_um=480.0, sub_salt=96,
    )
    x_ref = dec.r_ref_um * np.cos(dec.phi_ref_rad)
    y_ref = dec.r_ref_um * np.sin(dec.phi_ref_rad)
    e_lip = smooth_3d_field_f64(
        seed, FieldChannel.SHEET_CRINKLE_LOCAL, x_ref, y_ref, dec.z_ref_um,
        cell_xy_um=850.0, cell_z_um=650.0, sub_salt=94,
    )
    for i in range(n):
        if not bool(valid[i]):
            continue
        c_sdf = float(cut_arr[i]) if cut_arr is not None else 1.0e6
        if c_sdf < 1500.0:
            d_lip = 220.0 * math.tanh(0.90 * float(e_lip[i]))
            f_cut[i] = _v5_clamp01((c_sdf + d_lip) / w_aa + 0.5)
        w_air = max(0.0, float(w_slot[i]) - 2.0 * float(t_p[i]))
        t_dist = float(tear_arr[i]) if tear_arr is not None else 1.0e6
        tear_l = 160.0 if is_pan else 480.0
        s_tear = math.exp(-t_dist / tear_l) if t_dist < 6.0 * tear_l else 0.0
        s_cut = math.exp(-max(0.0, c_sdf) / 760.0) if c_sdf < 4000.0 else 0.0
        w_open = _v5_clamp01((w_air - 42.0) / 70.0)
        s_strain = _v5_clamp01((pitch_nom * float(gs_norm[i]) - 1.55) / 1.40) * w_open
        r_norm = float(dec.r_ref_um[i]) / r_outer
        if is_pan:
            s_air = _v5_clamp01((w_air - 26.0) / 75.0)
            s_margin = 0.55 * _v5_clamp01((r_norm - 0.88) / 0.12)
            loose = max(s_air, 0.55 * s_tear, s_cut, 0.45 * s_strain, s_margin)
        else:
            s_air = _v5_clamp01((w_air - 145.0) / 115.0)
            s_margin = 0.62 * _v5_clamp01((r_norm - 0.86) / 0.14)
            loose = max(s_air, s_tear, s_cut, 0.55 * s_strain, s_margin)
        if loose > 1.0e-6:
            u_b = _v5_clamp01(loose / 0.35)
            sb = u_b * u_b * (3.0 - 2.0 * u_b)
            e_tot = 0.62 * float(e0[i]) + 0.38 * float(e1[i])
            ep_v = 0.22 * float(e_ply[i])
            e_r = e_tot + ep_v
            e_v = e_tot - ep_v
            th_mat = -0.88 + 1.80 * loose
            th_bnd = th_mat - 1.10 * loose
            f_floor = 0.22 * (1.0 - loose)
            mr_raw = max(f_floor, _v5_clamp01((e_r - th_mat) / 1.15 + 0.5))
            mv_raw = max(f_floor, _v5_clamp01((e_v - th_mat) / 1.15 + 0.5))
            br_raw = _v5_clamp01((e_r - th_bnd) / 0.95 + 0.5)
            bv_raw = _v5_clamp01((e_v - th_bnd) / 0.95 + 0.5)
            fmr[i] = 1.0 - sb * (1.0 - mr_raw)
            fmv[i] = 1.0 - sb * (1.0 - mv_raw)
            fbr[i] = 1.0 - sb * (1.0 - br_raw)
            fbv[i] = 1.0 - sb * (1.0 - bv_raw)
        if not is_pan and w_air > 165.0:
            u_t = _v5_clamp01((w_air - 165.0) / 115.0)
            s_tail = u_t * u_t * (3.0 - 2.0 * u_t)
            th_t = -0.12 + 0.68 * s_tail
            etr = float(e_tail_r[i])
            etv = float(e_tail_v[i])
            km_tr = 1.0 - s_tail * (1.0 - _v5_clamp01((etr - th_t) / 0.55 + 0.5))
            kb_tr = 1.0 - s_tail * (1.0 - _v5_clamp01((etr - (th_t - 0.28)) / 0.52 + 0.5))
            km_tv = 1.0 - s_tail * (1.0 - _v5_clamp01((etv - th_t) / 0.55 + 0.5))
            kb_tv = 1.0 - s_tail * (1.0 - _v5_clamp01((etv - (th_t - 0.28)) / 0.52 + 0.5))
            fmr[i] *= km_tr
            fbr[i] *= kb_tr
            fmv[i] *= km_tv
            fbv[i] *= kb_tv
    return f_cut, fmr, fbr, fmv, fbv


def _eval_v3_wrap_fracture_keeps(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    k_nb: NDArray[np.int64],
    u_nb: NDArray[np.float64],
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    w_u_fp: NDArray[np.float64],
    w_v_fp: NDArray[np.float64],
    half_w_s: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    half_w_n: float,
    valid: NDArray[np.bool_],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Evaluate B5 hinge shatter (comb bridge) + B6 staircase cracks & en-echelon crack zones."""
    n = k_nb.size
    fmr = np.ones(n, dtype=np.float64)
    fbr = np.ones(n, dtype=np.float64)
    fmv = np.ones(n, dtype=np.float64)
    fbv = np.ones(n, dtype=np.float64)
    cz_fill_w = np.zeros(n, dtype=np.float64)
    v2 = scroll.kinematics.v2
    seed = scroll.recipe.seed
    eps0 = v2.crumple.eps0_strain if v2.crumple.enabled else 0.0
    is_pan = scroll.recipe.family is MorphologyFamily.PANCAKE
    is_v5 = scroll.recipe.geometry_version is GeometryVersion.V5
    has_cz = v2.crack_zones.aperture_um.size > 0
    hx, hy, hz = edge_xyz_um
    gp = dec.grad_phi_xyz
    gzc = dec.grad_z_c_xyz
    for i in range(n):
        if not bool(valid[i]):
            continue
        kw = int(k_nb[i])
        hk = int(dec.hinge_key[i])
        st_i = float(dec.hinge_strain[i])
        stau = float(dec.hinge_s_tau_um[i])
        gs0 = float(dec.hinge_grad_s_xyz[i, 0])
        gs1 = float(dec.hinge_grad_s_xyz[i, 1])
        gs2 = float(dec.hinge_grad_s_xyz[i, 2])
        cr_e, cr_s, cr_dp, cr_dz, cr_hk = eval_wrap_crumple_hinge_scalar(
            v2.crumple, seed, kw, float(dec.phi_ref_rad[i]), float(dec.z_c_um[i])
        )
        if cr_e > st_i:
            st_i, stau, hk = cr_e, cr_s, cr_hk
            gs0 = cr_dp * float(gp[i, 0]) + cr_dz * float(gzc[i, 0])
            gs1 = cr_dp * float(gp[i, 1]) + cr_dz * float(gzc[i, 1])
            gs2 = cr_dp * float(gp[i, 2]) + cr_dz * float(gzc[i, 2])
        ws_d = _sort3_abs_desc(hx * gs0, hy * gs1, hz * gs2)
        hws = 0.5 * (ws_d[0] + ws_d[1] + ws_d[2])
        kr_h, _, _, _, _, _ = eval_hinge_shatter_scalar(
            seed, kw, hk, st_i, eps0, stau, hws, is_verso=False, ws_desc=ws_d
        )
        kv_h, _, _, _, _, _ = eval_hinge_shatter_scalar(
            seed, kw, hk, st_i, eps0, stau, hws, is_verso=True, ws_desc=ws_d
        )
        k_st, _, _ = eval_sheet_staircase_crack_scalar(
            seed, kw, float(u_nb[i]), float(dec.z_ref_um[i]),
            0.5 * float(w_u_fp[i]), 0.5 * float(w_v_fp[i]), is_pancake=is_pan,
        )
        k_cz = 1.0
        if has_cz:
            k_cz, _, _, _, cz_fp, _ = eval_crack_zones_scalar(
                v2.crack_zones,
                seed,
                float(x_um[i]),
                float(y_um[i]),
                float(z_um[i]),
                -1 if is_v5 else kw,
                half_w_n,
            )
            if k_cz < 0.999 and cz_fp > 0.0:
                cz_fill_w[i] = (1.0 - k_cz) * cz_fp
        fmr[i] = kr_h * k_st * k_cz
        fmv[i] = kv_h * k_st * k_cz
        cz_b = k_cz if is_v5 else (0.15 + 0.85 * k_cz)
        fbr[i] = (0.65 + 0.35 * kr_h) * k_st * cz_b
        fbv[i] = (0.65 + 0.35 * kv_h) * k_st * cz_b
    return fmr, fbr, fmv, fbv, cz_fill_w


def _precompute_v2_slot_edges(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    k_center: NDArray[np.int64],
    k_span: int,
) -> tuple[
    list[NDArray[np.float64]],
    list[NDArray[np.float64]],
    list[NDArray[np.float64]],
    list[NDArray[np.float64]],
    list[NDArray[np.float64]],
    list[NDArray[np.float64]],
]:
    """Precompute forward-mapped slot boundary ``(lam, d/dphi, d/dz)`` left/right limits."""
    kin = scroll.kinematics
    rec = scroll.recipe
    is_v5 = rec.geometry_version is GeometryVersion.V5
    v5 = kin.v5_stack
    has_v5_pw = v5 is not None and v5.enabled and v5.packet_warp.enabled
    n_edges = 2 * k_span + 2
    lam_l: list[NDArray[np.float64]] = []
    lam_r: list[NDArray[np.float64]] = []
    lp_l: list[NDArray[np.float64]] = []
    lz_l: list[NDArray[np.float64]] = []
    lp_r: list[NDArray[np.float64]] = []
    lz_r: list[NDArray[np.float64]] = []
    for i in range(n_edges):
        kh = k_center - k_span + i
        th_h = (2.0 * math.pi) * (kh.astype(np.float64) - 0.5) + dec.phi_ref_rad
        if is_v5:
            u_b = kin.spiral.arc_length_u(th_h)
            r_b, dr_dq = kin.spiral.r_of_q(th_h / (2.0 * math.pi))
            du_dth = np.hypot(r_b, dr_dq / (2.0 * math.pi))
            beta, db_dp, db_dz = eval_shared_beta_v5_grad_vec(rec.seed, u_b, du_dth, dec.z_c_um)
        else:
            beta, db_dp, db_dz = eval_shared_beta_grad_vec(rec.seed, kh, th_h, dec.z_c_um)
        b_m = (kh.astype(np.float64) - 0.5) + beta
        if has_v5_pw and v5 is not None:
            b_m, db_dp, db_dz = eval_v5_packet_warp_fwd_grad_vec(
                v5.packet_warp, rec.seed, b_m, db_dp, db_dz, dec.phi_ref_rad, dec.z_c_um
            )
        ll, llp, llz = forward_lambda_chain_val_grad(
            kin.v2, rec.seed, b_m, db_dp, db_dz, dec.phi_ref_rad, dec.z_c_um,
            right_limit=False,
        )
        lr, lrp, lrz = forward_lambda_chain_val_grad(
            kin.v2, rec.seed, b_m, db_dp, db_dz, dec.phi_ref_rad, dec.z_c_um,
            right_limit=True,
        )
        lam_l.append(ll)
        lam_r.append(lr)
        lp_l.append(llp)
        lz_l.append(llz)
        lp_r.append(lrp)
        lz_r.append(lrz)
    return lam_l, lam_r, lp_l, lz_l, lp_r, lz_r


def _subtract_v5_ribbon_src_cuts(
    ribbons: V5RibbonBlockOp | None,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    k_nb: NDArray[np.int64],
    valid: NDArray[np.bool_],
    f_r: NDArray[np.float64],
    f_v: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Subtract exact vacated donor ribbon source fractions from recto/verso ply fractions."""
    if ribbons is None or ribbons.n_segments == 0:
        return f_r, f_v
    hx, hy, hz = edge_xyz_um
    out_r = f_r.copy()
    out_v = f_v.copy()
    for idx in np.nonzero(valid)[0]:
        i = int(idx)
        kw = int(k_nb[i])
        xw, yw, zw = float(x_um[i]), float(y_um[i]), float(z_um[i])
        cr = eval_ribbon_src_cut_frac_box(
            ribbons, xw, yw, zw, hx, hy, hz, kw, int(PlyKind.RECTO_PLY)
        )
        if cr > 0.0:
            out_r[i] = max(0.0, float(out_r[i]) - cr)
        cv = eval_ribbon_src_cut_frac_box(
            ribbons, xw, yw, zw, hx, hy, hz, kw, int(PlyKind.VERSO_PLY)
        )
        if cv > 0.0:
            out_v[i] = max(0.0, float(out_v[i]) - cv)
    return out_r, out_v


def _add_v5_ribbon_dst_mu(
    ribbons: V5RibbonBlockOp,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    c_mu_scale: float,
    mu_total: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Add exact mass-conserving destination ribbon attenuation to ``mu_total``."""
    if ribbons.n_segments == 0:
        return mu_total
    hx, hy, hz = edge_xyz_um
    out = mu_total.copy()
    for i in range(x_um.size):
        mu_r, _ = eval_ribbon_dst_mu_and_frac_box(
            ribbons,
            float(x_um[i]),
            float(y_um[i]),
            float(z_um[i]),
            hx,
            hy,
            hz,
            c_mu_scale=c_mu_scale,
        )
        if mu_r > 0.0:
            out[i] += mu_r
    return out


def _active_v5_ribbons(scroll: ProceduralScroll) -> V5RibbonBlockOp | None:
    """Return active V5RibbonBlockOp if scroll is V5 and has >= 1 ribbon segment."""
    if scroll.recipe.geometry_version is not GeometryVersion.V5:
        return None
    v5 = scroll.kinematics.v5_stack
    if v5 is None or not v5.enabled or v5.ribbons.n_segments == 0:
        return None
    return v5.ribbons


def _apply_wrap_stripping_mask(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    k_nb: NDArray[np.int64],
    u_nb: NDArray[np.float64],
    valid: NDArray[np.bool_],
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Apply wrap stripping & core exclusions, smoothly feathering V5 0009B's outer boundary."""
    kin = scroll.kinematics
    rec = scroll.recipe
    f_strip = np.ones(k_nb.size, dtype=np.float64)
    if not kin.v2.stripping.enabled:
        return valid, f_strip
    is_v5_pan = (
        rec.geometry_version is GeometryVersion.V5
        and rec.family is MorphologyFamily.PANCAKE
    )
    if is_v5_pan:
        f_strip = np.clip((dec.q_strip - k_nb.astype(np.float64)) / 1.25, 0.0, 1.0)
        valid = valid & (f_strip > 1.0e-6)
    else:
        valid = valid & ~is_wrap_stripped_vec(rec.seed, k_nb, u_nb, dec.z_ref_um, dec.q_strip)
    r_nb, _ = kin.spiral.r_of_q(k_nb.astype(np.float64) + dec.phi_ref_rad / (2.0 * math.pi))
    valid = valid & ~((dec.r_core_um > 1.0) & (r_nb < dec.r_core_um))
    return valid, f_strip


def _integrate_v2_lambda_wraps(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    k_span: int,
    kernels: KernelTables,
    options: RenderOptions,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact A1-A4 + B5/B6 per-slot material-normal integration mirroring ``scroll_eval.c``."""
    kin = scroll.kinematics
    rec = scroll.recipe
    n_pts = dec.lam.size
    hx, hy, hz = edge_xyz_um
    vox_eff = (hx * hy * hz) ** (1.0 / 3.0)
    r_eff_u = np.maximum(dec.r_ref_um, 500.0)
    gp = dec.grad_phi_xyz
    gz = dec.grad_z_ref_xyz
    gs = dec.hinge_grad_s_xyz
    w_u_fp = r_eff_u * (hx * np.abs(gp[:, 0]) + hy * np.abs(gp[:, 1]) + hz * np.abs(gp[:, 2]))
    w_v_fp = hx * np.abs(gz[:, 0]) + hy * np.abs(gz[:, 1]) + hz * np.abs(gz[:, 2])
    half_w_s = 0.5 * (hx * np.abs(gs[:, 0]) + hy * np.abs(gs[:, 1]) + hz * np.abs(gs[:, 2]))
    is_pan = rec.family is MorphologyFamily.PANCAKE
    is_v5 = rec.geometry_version is GeometryVersion.V5
    v5_rib = _active_v5_ribbons(scroll)
    has_v5_ribbons = v5_rib is not None
    k_center = np.rint(dec.lam).astype(np.int64)
    x_ref = dec.r_ref_um * np.cos(dec.phi_ref_rad)
    y_ref = dec.r_ref_um * np.sin(dec.phi_ref_rad)
    u_bend_v5: NDArray[np.float64] | None = None
    if is_v5 and is_pan:
        sin_phi_b = y_ref / np.maximum(dec.r_ref_um, 1.0)
        flat_wb = (sin_phi_b * sin_phi_b) ** 3
        r_norm_b = np.clip(dec.r_ref_um / max(rec.r_outer_um, 1.0), 0.0, 1.2)
        u_bend_v5 = (1.0 - flat_wb) * np.clip((0.82 - r_norm_b) / 0.28, 0.0, 1.0)

    lam_l, lam_r, lp_l, lz_l, lp_r, lz_r = _precompute_v2_slot_edges(
        scroll, dec, k_center, k_span
    )

    mu_sum = np.zeros(n_pts, dtype=np.float64)
    paper_sum = np.zeros(n_pts, dtype=np.float64)
    for i in range(2 * k_span + 1):
        k_nb = k_center - k_span + i
        valid = (k_nb >= 0) & (k_nb < rec.n_turns)
        th_nb = (2.0 * math.pi) * k_nb.astype(np.float64) + dec.phi_ref_rad
        u_nb = kin.spiral.arc_length_u(th_nb)
        valid, f_strip = _apply_wrap_stripping_mask(scroll, dec, k_nb, u_nb, valid)
        if not bool(np.any(valid)):
            continue
        lam_lo = lam_r[i]
        lam_hi = lam_l[i + 1]
        dm_dp = 0.5 * (lp_r[i] + lp_l[i + 1])
        dm_dz = 0.5 * (lz_r[i] + lz_l[i + 1])
        g_slot = (
            dec.grad_lam_carrier_xyz
            - dm_dp[:, None] * dec.grad_phi_xyz
            - dm_dz[:, None] * dec.grad_z_c_xyz
        )
        gs_norm = np.maximum(np.linalg.norm(g_slot, axis=1), _EPS)
        d_p = 1.0 / gs_norm
        n_hat = g_slot * d_p[:, None]
        w_n_slot = (
            hx * np.abs(n_hat[:, 0]),
            hy * np.abs(n_hat[:, 1]),
            hz * np.abs(n_hat[:, 2]),
        )
        w_slot = np.maximum((lam_hi - lam_lo) * d_p, 5.0)
        a_lo, t_p, w_dl, _, mu_ply, _, _, _, cr_att = partition_slot_compartments(
            kin, k_nb, u_nb, dec.z_ref_um, w_slot,
            x_ref_um=x_ref, y_ref_um=y_ref, r_ref_um=dec.r_ref_um,
        )
        base_n = lam_lo * d_p
        center_n = dec.lam_carrier * d_p
        f_slot = eval_q_slab_fraction(
            base_n, base_n + w_slot, center_um=center_n, widths_um=w_n_slot,
            kernels=kernels, use_system_marginal=options.use_system_marginal,
        )
        f_r = eval_q_slab_fraction(
            base_n + a_lo, base_n + a_lo + t_p, center_um=center_n, widths_um=w_n_slot,
            kernels=kernels, use_system_marginal=options.use_system_marginal,
        )
        f_v = eval_q_slab_fraction(
            base_n + a_lo + t_p + w_dl, base_n + a_lo + 2.0 * t_p + w_dl,
            center_um=center_n, widths_um=w_n_slot,
            kernels=kernels, use_system_marginal=options.use_system_marginal,
        )
        f_slot = np.where(valid, f_slot, 0.0)
        f_r = np.where(valid, f_r, 0.0)
        f_v = np.where(valid, f_v, 0.0)
        f_r, f_v = _subtract_v5_ribbon_src_cuts(
            v5_rib, x_um, y_um, z_um, edge_xyz_um, k_nb, valid, f_r, f_v
        )
        f_tear = f_strip
        if kin.v2.stripping.tear_k0.size > 0:
            f_t0, _, _ = eval_tear_keep_frac_vec(
                kin.v2.stripping, kin.spiral, k_nb, dec.phi_ref_rad, dec.z_ref_um, w_u_fp
            )
            f_tear = f_tear * f_t0
        v5_fmr = v5_fbr = v5_fmv = v5_fbv = None
        if is_v5:
            f_cut, v5_fmr, v5_fbr, v5_fmv, v5_fbv = _eval_v5_wrap_fray_and_cut(
                scroll, dec, k_nb, u_nb, x_um, w_slot, t_p, gs_norm, vox_eff, valid
            )
            f_tear = f_tear * f_cut
        f_slot = f_slot * f_tear
        f_r = f_r * f_tear
        f_v = f_v * f_tear
        slot_act = valid & (np.abs(f_slot) > 1.0e-9)
        fmr, fbr, fmv, fbv, cz_w = _eval_v3_wrap_fracture_keeps(
            scroll, dec, k_nb, u_nb, x_um, y_um, z_um, w_u_fp, w_v_fp, half_w_s,
            edge_xyz_um, 0.5 * vox_eff, slot_act,
        )
        if v5_fmr is not None and v5_fbr is not None and v5_fmv is not None and v5_fbv is not None:
            fmr = fmr * v5_fmr
            fbr = fbr * v5_fbr
            fmv = fmv * v5_fmv
            fbv = fbv * v5_fbv
        mu_base = mu_ply * cr_att
        mu_sum += eval_discrete_slot_mu_vec(
            rec.seed,
            is_pancake=is_pan,
            u_um=u_nb,
            v_um=dec.z_ref_um,
            r_eff_um=r_eff_u,
            grad_phi_xyz=dec.grad_phi_xyz,
            grad_z_ref_xyz=dec.grad_z_ref_xyz,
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
            f_tear=f_tear,
            mu_bar=mu_base,
            edge_xyz_um=edge_xyz_um,
            kernels=kernels,
            use_system_marginal=options.use_system_marginal,
            include_micro_texture=options.include_micro_texture,
            f_mat_r=fmr,
            f_bnd_r=fbr,
            f_mat_v=fmv,
            f_bnd_v=fbv,
            is_v5=is_v5,
            u_bend=u_bend_v5,
            disable_gap_fibers=has_v5_ribbons,
        )
        if bool(np.any(cz_w > 1.0e-6)) and options.include_minerals:
            ii = np.nonzero(cz_w > 1.0e-6)[0]
            mu_cz, _, _ = eval_v3_grain_host_vec(
                rec.seed, GrainHostKind.FAULT_CRACK, x_um[ii], y_um[ii], z_um[ii],
                edge_xyz_um, 55.0,
            )
            mu_sum[ii] += cz_w[ii] * (f_r[ii] + f_v[ii]) * mu_cz
        paper_sum += f_r * fmr + f_v * fmv
    return mu_sum, paper_sum


def _integrate_v1_wraps(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    strat: StratigraphyEval,
    *,
    edge_xyz_um: tuple[float, float, float],
    widths_n: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    k_span: int,
    f_solid: NDArray[np.float64],
    kernels: KernelTables,
    options: RenderOptions,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """V1 uniform-slot neighbor integration for legacy scrolls with empty S-block."""
    rec = scroll.recipe
    n_pts = dec.lam.size
    is_pan = rec.family is MorphologyFamily.PANCAKE
    k_base = np.rint(dec.lam).astype(np.int64)
    k_center = np.where(strat.wrap_id >= 0, strat.wrap_id.astype(np.int64), k_base)
    w_slot, s_c = strat.slot_width_um, strat.s_slot_um
    a_lo, t_p, w_dl = strat.w_air_lo_um, strat.t_ply_um, strat.w_delam_um
    g_lam = dec.grad_lam_xyz
    g_norm = np.maximum(np.linalg.norm(g_lam, axis=1), _EPS)
    n_hat = g_lam / g_norm[:, None]
    r_eff_u = np.maximum(dec.r_ref_um, 500.0)
    ones = np.ones(n_pts, dtype=np.float64)
    mu_base = strat.mu_ply * strat.crack_atten
    mu_sum = np.zeros(n_pts, dtype=np.float64)
    paper_frac = np.zeros(n_pts, dtype=np.float64)
    for dk in range(-k_span, k_span + 1):
        k_nb = k_center + dk
        valid_turn = (k_nb >= 0) & (k_nb < rec.n_turns)
        if not bool(np.any(valid_turn)):
            continue
        off = float(dk) * w_slot
        f_slot = np.where(
            valid_turn,
            eval_q_slab_fraction(
                off, off + w_slot, center_um=s_c, widths_um=widths_n,
                kernels=kernels, use_system_marginal=options.use_system_marginal,
            ),
            0.0,
        )
        f_r = np.where(
            valid_turn,
            eval_q_slab_fraction(
                off + a_lo, off + a_lo + t_p, center_um=s_c, widths_um=widths_n,
                kernels=kernels, use_system_marginal=options.use_system_marginal,
            ),
            0.0,
        )
        f_v = np.where(
            valid_turn,
            eval_q_slab_fraction(
                off + a_lo + t_p + w_dl, off + a_lo + 2.0 * t_p + w_dl,
                center_um=s_c, widths_um=widths_n,
                kernels=kernels, use_system_marginal=options.use_system_marginal,
            ),
            0.0,
        )
        mu_sum += eval_discrete_slot_mu_vec(
            rec.seed,
            is_pancake=is_pan,
            u_um=strat.u_um,
            v_um=dec.z_ref_um,
            r_eff_um=r_eff_u,
            grad_phi_xyz=dec.grad_phi_xyz,
            grad_z_ref_xyz=dec.grad_z_ref_xyz,
            n_hat_xyz=n_hat,
            base_n=off,
            center_n=s_c,
            wn_xyz=widths_n,
            a_lo=a_lo,
            t_p=t_p,
            w_dl=w_dl,
            w_slot=w_slot,
            f_r=f_r,
            f_v=f_v,
            f_slot=f_slot,
            f_tear=ones,
            mu_bar=mu_base,
            edge_xyz_um=edge_xyz_um,
            kernels=kernels,
            use_system_marginal=options.use_system_marginal,
            include_micro_texture=options.include_micro_texture,
        )
        paper_frac += f_r + f_v
    return mu_sum * f_solid, paper_frac * f_solid


def _eval_export_mask_frac(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
) -> NDArray[np.float64]:
    """Compute exact export-mask volume fraction ``f_M`` in ``[0, 1]``."""
    n_pts = dec.lam.size
    if not scroll.recipe.enable_export_mask:
        return np.ones(n_pts, dtype=np.float64)
    hx, hy, hz = edge_xyz_um
    if scroll.kinematics.v2.export_mask.enabled:
        ge = dec.export_grad_xyz
        gn = np.maximum(np.linalg.norm(ge, axis=1), _EPS)
        wx_m = hx * np.abs(ge[:, 0] / gn)
        wy_m = hy * np.abs(ge[:, 1] / gn)
        wz_m = hz * np.abs(ge[:, 2] / gn)
        return plane_box_cdf_f64(
            np.zeros(n_pts, dtype=np.float64),
            phi_center=dec.export_mask_sdf_um,
            widths=(wx_m, wy_m, wz_m),
        )
    gr = dec.grad_lam_carrier_xyz if scroll.kinematics.v2.stripping.enabled else dec.grad_r_ref_xyz
    gnorm = np.maximum(np.linalg.norm(gr, axis=1), _EPS)
    o10 = scroll.kinematics.o10_hull
    near_end = (z_um < o10.z_lo_base_um + 4000.0) | (z_um > o10.z_hi_base_um - 4000.0)
    use_z = near_end & (dec.d_removed_um > (dec.d_outside_um - 1.0e-3))
    nx_m = np.where(use_z, 0.0, gr[:, 0] / gnorm)
    ny_m = np.where(use_z, 0.0, gr[:, 1] / gnorm)
    nz_m = np.where(use_z, 1.0, gr[:, 2] / gnorm)
    use_pk = dec.d_pocket_um < dec.d_outside_um
    wx_m = np.where(use_pk, 0.58 * hx, hx * np.abs(nx_m))
    wy_m = np.where(use_pk, 0.58 * hy, hy * np.abs(ny_m))
    wz_m = np.where(use_pk, 0.58 * hz, hz * np.abs(nz_m))
    return plane_box_cdf_f64(
        np.zeros(n_pts, dtype=np.float64),
        phi_center=dec.export_mask_sdf_um,
        widths=(wx_m, wy_m, wz_m),
    )


def _blend_cavern_wall_needles(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    edge_xyz_um: tuple[float, float, float],
    f_not_spalled: NDArray[np.float64],
    is_bc: NDArray[np.bool_],
    out: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Blend diagonal frayed Lchord needle fibers projecting from open cavern walls."""
    cand = (
        (dec.s_cavern_id >= 0)
        & (~is_bc)
        & (f_not_spalled > 1.0e-6)
        & (dec.s_cavern_xi > 0.02)
        & (dec.s_cavern_xi < 0.98)
        & (dec.s_cavern_floor_wrap >= 0)
    )
    if not bool(np.any(cand)):
        return out
    ii = np.nonzero(cand)[0]
    kin = scroll.kinematics
    seed = scroll.recipe.seed
    is_pan = scroll.recipe.family is MorphologyFamily.PANCAKE
    mu_bar = kin.v2.c_mu_scale * 0.94
    gl = dec.grad_lam_carrier_xyz[ii]
    gn = np.maximum(np.linalg.norm(gl, axis=1), _EPS)
    dp = 1.0 / gn
    n_loc = (dec.lam_carrier[ii] - dec.s_cavern_floor_wrap[ii].astype(np.float64)) * dp
    w_band = 520.0
    in_band = (n_loc > -80.0) & (n_loc < w_band + 80.0)
    if not bool(np.any(in_band)):
        return out
    out = out.copy()
    sub = np.nonzero(in_band)[0]
    for s_i in sub:
        pt = int(ii[s_i])
        kw = int(dec.s_cavern_floor_wrap[pt])
        th = 2.0 * math.pi * float(kw) + float(dec.phi_ref_rad[pt])
        u_cav = float(kin.spiral.arc_length_u(np.array([th], dtype=np.float64))[0])
        re = max(float(dec.r_ref_um[pt]), 500.0)
        gp = dec.grad_phi_xyz[pt]
        gv_p = dec.grad_z_ref_xyz[pt]
        d_i = float(dp[s_i])
        nh = (float(gl[s_i, 0]) * d_i, float(gl[s_i, 1]) * d_i, float(gl[s_i, 2]) * d_i)
        gu = (re * float(gp[0]), re * float(gp[1]), re * float(gp[2]))
        gv = (float(gv_p[0]), float(gv_p[1]), float(gv_p[2]))
        mu_n = eval_cavern_wall_needle_mu_scalar(
            seed, is_pancake=is_pan, u_c=u_cav, v_c=float(dec.z_ref_um[pt]),
            n_local=float(n_loc[s_i]), w_band=w_band, mu_bar=mu_bar,
            gu=gu, gv=gv, nh=nh, edge_xyz_um=edge_xyz_um,
        )
        out[pt] += mu_n * float(f_not_spalled[pt])
    return out


def _blend_cavern_breccia_and_overlays(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    vox_eff: float,
    paper_frac: NDArray[np.float64],
    f_not_spalled: NDArray[np.float64],
    out: NDArray[np.float64],
    *,
    include_micro_texture: bool = True,
) -> NDArray[np.float64]:
    """Blend breccia-filled caverns, certified cavern tongues/webs/flakes, and wall needles."""
    v2 = scroll.kinematics.v2
    seed = scroll.recipe.seed
    in_sc = dec.s_cavern_id >= 0
    if not bool(np.any(in_sc)):
        return out
    is_bc = np.zeros(in_sc.size, dtype=np.bool_)
    if v2.overlays.breccia_enabled:
        n_s_ops = v2.s_block.cavern_fill_kind.size
        s_only = in_sc & (~dec.in_b_void) & (dec.s_cavern_id < n_s_ops)
        s_fill = (
            s_only & (v2.s_block.cavern_fill_kind[np.clip(dec.s_cavern_id, 0, n_s_ops - 1)] == 1)
            if n_s_ops > 0
            else np.zeros(in_sc.size, dtype=np.bool_)
        )
        is_bc = (s_fill | (dec.in_b_void & (dec.b_void_conn != 0))) & (f_not_spalled > 1.0e-6)
        if bool(np.any(is_bc)):
            ii = np.nonzero(is_bc)[0]
            f_b = f_not_spalled[ii] * np.clip(1.0 - 1.4 * paper_frac[ii], 0.0, 1.0)
            mu_b, _, _ = eval_v3_grain_host_vec(
                seed, GrainHostKind.CAVERN_BRECCIA, x_um[ii], y_um[ii], z_um[ii], edge_xyz_um, 0.0
            )
            out = out.copy()
            out[ii] = out[ii] * (1.0 - f_b) + f_b * mu_b

    if v2.overlays.tongue_cav_id.size > 0 or v2.overlays.flake_cav_id.size > 0:
        hit = eval_cavern_overlays_vec(v2.overlays, dec.s_cavern_id, x_um, y_um, z_um, vox_eff)
        w_ov = hit.occ * f_not_spalled
        if bool(np.any(w_ov > 1.0e-6)):
            ii = np.nonzero(w_ov > 1.0e-6)[0]
            ov_tex = smooth_3d_field_f64(
                seed, FieldChannel.PLY_MATRIX, x_um[ii], y_um[ii], z_um[ii],
                cell_xy_um=95.0, cell_z_um=115.0, sub_salt=193,
            )
            mu_ov = v2.c_mu_scale * 0.94 * (1.0 + 0.24 * np.tanh(0.9 * ov_tex))
            out = out.copy()
            out[ii] = out[ii] * (1.0 - w_ov[ii]) + w_ov[ii] * mu_ov
    if include_micro_texture:
        out = _blend_cavern_wall_needles(scroll, dec, edge_xyz_um, f_not_spalled, is_bc, out)
    return out


def _blend_v3_exterior_crust_and_flaps(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    vox_eff: float,
    out: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Blend D1 concave/up-facing exterior granular crusts and D2 hinged torn flaps."""
    v2 = scroll.kinematics.v2
    seed = scroll.recipe.seed
    is_pan = scroll.recipe.family is MorphologyFamily.PANCAKE
    is_v5 = scroll.recipe.geometry_version is GeometryVersion.V5
    if v2.export_mask.enabled and (not is_pan) and (not is_v5):
        near_cr = (dec.export_mask_sdf_um < vox_eff) & (dec.d_from_mat_um > -vox_eff)
        if bool(np.any(near_cr)):
            ii = np.nonzero(near_cr)[0]
            w_cr = np.array(
                [
                    eval_exterior_crust_occ_scalar(
                        float(dec.d_from_mat_um[pt_i]),
                        float(dec.export_mask_sdf_um[pt_i]),
                        float(dec.ext_conc[pt_i]),
                        float(dec.ext_up_nz[pt_i]),
                        vox_eff,
                        is_pancake=False,
                    )
                    for pt_i in ii
                ],
                dtype=np.float64,
            )
            act = w_cr > 1.0e-6
            if bool(np.any(act)):
                ia = ii[act]
                wa = w_cr[act]
                mu_cr, _, _ = eval_v3_grain_host_vec(
                    seed, GrainHostKind.LEDGE_ASH, x_um[ia], y_um[ia], z_um[ia], edge_xyz_um, 0.0
                )
                out = out.copy()
                out[ia] = out[ia] * (1.0 - wa) + wa * mu_cr

    if v2.flaps.thick_um.size > 0:
        w_fl = np.array(
            [
                eval_flaps_scalar(
                    v2.flaps, float(x_um[i]), float(y_um[i]), float(z_um[i]), vox_eff
                )[0]
                for i in range(x_um.size)
            ],
            dtype=np.float64,
        )
        act_f = w_fl > 1.0e-6
        if bool(np.any(act_f)):
            ia = np.nonzero(act_f)[0]
            fl_tex = smooth_3d_field_f64(
                seed, FieldChannel.PLY_MATRIX, x_um[ia], y_um[ia], z_um[ia],
                cell_xy_um=95.0, cell_z_um=115.0, sub_salt=197,
            )
            mu_fl = v2.c_mu_scale * 0.92 * (1.0 + 0.22 * np.tanh(0.9 * fl_tex))
            out = out.copy()
            out[ia] = out[ia] * (1.0 - w_fl[ia]) + w_fl[ia] * mu_fl
    return out


def _blend_exterior_pockets_and_rind(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    vox_eff: float,
    out: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Blend exterior ASH ledge crusts, enclosed MASKED_AIR pockets, D1/D2 overlays & rind."""
    v2 = scroll.kinematics.v2
    seed = scroll.recipe.seed
    if v2.pockets.kind.size > 0:
        near_pk = (dec.d_pocket_um < 1.5 * vox_eff) & (
            (dec.d_outside_um > -vox_eff) | (dec.d_removed_um > -vox_eff)
        )
        if bool(np.any(near_pk)):
            ii = np.nonzero(near_pk)[0]
            w_pk = max(vox_eff, 12.0)
            f_pk = np.clip(-dec.d_pocket_um[ii] / w_pk + 0.5, 0.0, 1.0)
            f_ext = np.clip(
                np.maximum(dec.d_outside_um[ii], dec.d_removed_um[ii]) / w_pk + 0.5, 0.0, 1.0
            )
            w_dep = f_pk * f_ext
            if bool(np.any(w_dep > 1.0e-6)):
                mu_ash_raw, _, _ = eval_v3_grain_host_vec(
                    seed, GrainHostKind.LEDGE_ASH, x_um[ii], y_um[ii], z_um[ii], edge_xyz_um, 0.0
                )
                mu_ash = dec.pocket_ash_scale[ii] * mu_ash_raw
                mu_pk = np.where(dec.pocket_kind[ii] == int(PocketKind.ASH), mu_ash, 0.02)
                out = out.copy()
                out[ii] = out[ii] * (1.0 - w_dep) + w_dep * mu_pk

    out = _blend_v3_exterior_crust_and_flaps(
        scroll, dec, x_um, y_um, z_um, edge_xyz_um, vox_eff, out
    )

    if v2.overlays.rind_enabled:
        f_r, _ = eval_exterior_rind_occ(
            v2.overlays, seed, dec.phi_ref_rad, dec.z_ref_um,
            dec.d_outside_um, dec.d_removed_um, vox_eff,
        )
        if bool(np.any(f_r > 1.0e-6)):
            ii = np.nonzero(f_r > 1.0e-6)[0]
            r_tex = smooth_3d_field_f64(
                seed, FieldChannel.MINERAL_GRAINS, x_um[ii], y_um[ii], z_um[ii],
                cell_xy_um=280.0, cell_z_um=320.0, sub_salt=187,
            )
            mu_r = v2.overlays.rind_mu * (0.92 + 0.16 * np.tanh(0.8 * r_tex))
            out = out.copy()
            out[ii] = out[ii] * (1.0 - f_r[ii]) + f_r[ii] * mu_r
    return out


def _apply_p5_render_overlays(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    vox_eff: float,
    paper_frac: NDArray[np.float64],
    f_not_spalled: NDArray[np.float64],
    mu_total: NDArray[np.float64],
    include_micro_texture: bool = True,
) -> NDArray[np.float64]:
    """Blend P5 breccia-filled caverns, cavern tongues/webs/flakes, exterior pockets & rind."""
    out = _blend_cavern_breccia_and_overlays(
        scroll, dec, x_um, y_um, z_um, edge_xyz_um, vox_eff, paper_frac, f_not_spalled, mu_total,
        include_micro_texture=include_micro_texture,
    )
    return _blend_exterior_pockets_and_rind(
        scroll, dec, x_um, y_um, z_um, edge_xyz_um, vox_eff, out
    )


def _evaluate_multi_wrap_mu(
    scroll: ProceduralScroll,
    dec: InverseDecodeResult,
    strat: StratigraphyEval,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    kernels: KernelTables,
    options: RenderOptions,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute box-integrated papyrus/cavity/mineral ``mu`` and export mask coverage ``f_M``."""
    rec = scroll.recipe
    v2 = scroll.kinematics.v2
    v5 = scroll.kinematics.v5_stack
    has_v5_pw = v5 is not None and v5.enabled and v5.packet_warp.enabled
    hx, hy, hz = edge_xyz_um
    vox_eff = (hx * hy * hz) ** (1.0 / 3.0)
    n_pts = dec.lam.size
    use_v2_lam = (
        (v2.s_block.kind.size > 0)
        or (v2.b_block.k_e.size > 0)
        or (v2.crumple.enabled and (v2.crumple.amp_b > 0.0 or v2.crumple.amp_b_c > 0.0))
        or v2.stripping.enabled
        or has_v5_pw
    )
    f_mask = _eval_export_mask_frac(scroll, dec, z_um, edge_xyz_um)

    g_lam = dec.grad_lam_carrier_xyz if use_v2_lam else dec.grad_lam_xyz
    g_norm = np.maximum(np.linalg.norm(g_lam, axis=1), _EPS)
    d_pitch = 1.0 / g_norm
    wx_n = hx * np.abs(g_lam[:, 0]) * d_pitch
    wy_n = hy * np.abs(g_lam[:, 1]) * d_pitch
    wz_n = hz * np.abs(g_lam[:, 2]) * d_pitch
    widths_n = (wx_n, wy_n, wz_n)

    is_v5 = rec.geometry_version is GeometryVersion.V5
    tap_reach = (
        float(np.max(np.abs(kernels.tap_offsets_um)))
        if (is_v5 and options.use_system_marginal and kernels.tap_offsets_um.size > 0)
        else 0.0
    )
    den_span = np.maximum(d_pitch if use_v2_lam else strat.slot_width_um, 10.0)
    if is_v5:
        gm_norm = np.maximum(np.linalg.norm(dec.grad_lam_xyz, axis=1), _EPS)
        den_span = np.minimum(den_span, np.maximum(1.0 / gm_norm, 10.0))
    span_num = wx_n + wy_n + wz_n + 2.0 * tap_reach
    max_span_turns = float(np.max(span_num / den_span)) if n_pts > 0 else 0.0
    max_ks = 10 if is_v5 else _MAX_WRAP_SPAN
    k_span = min(max_ks, int(math.ceil(0.5 * max_span_turns)) + 1)

    spall_w = (
        np.full(n_pts, 0.58 * hx, dtype=np.float64),
        np.full(n_pts, 0.58 * hy, dtype=np.float64),
        np.full(n_pts, 0.58 * hz, dtype=np.float64),
    )
    zeros_pts = np.zeros(n_pts, dtype=np.float64)
    f_not_spalled = plane_box_cdf_f64(zeros_pts, phi_center=dec.d_removed_um, widths=spall_w)
    if v2.s_block.kind.size > 0:
        f_not_cleft = np.ones(n_pts, dtype=np.float64)
    else:
        cleft_sdf = eval_internal_cleft_sdf_um(scroll.kinematics, dec)
        f_not_cleft = plane_box_cdf_f64(zeros_pts, phi_center=-cleft_sdf, widths=spall_w)
    f_solid = f_not_spalled * f_not_cleft
    is_pan = rec.family is MorphologyFamily.PANCAKE
    if use_v2_lam:
        mu_paper, paper_frac = _integrate_v2_lambda_wraps(
            scroll, dec, x_um=x_um, y_um=y_um, z_um=z_um,
            edge_xyz_um=edge_xyz_um, k_span=k_span, kernels=kernels, options=options,
        )
        mu_paper *= f_solid
        paper_frac *= f_solid
    else:
        mu_paper, paper_frac = _integrate_v1_wraps(
            scroll, dec, strat, edge_xyz_um=edge_xyz_um,
            widths_n=widths_n, k_span=k_span, f_solid=f_solid, kernels=kernels, options=options,
        )

    mu_total, paper_frac, r_core_arr = _blend_core_and_spindle(
        scroll, dec, x_um, y_um, z_um, edge_xyz_um, f_solid, mu_paper, paper_frac,
        include_micro_texture=options.include_micro_texture,
    )

    # Sparse family-calibrated sheet/body mineral flecks (Upgrade C3, paper-hosted on V5)
    if options.include_minerals:
        out_core = (r_core_arr <= 1.0) | (dec.r_ref_um > r_core_arr + vox_eff)
        fleck_ok = (f_solid > 1.0e-6) & (dec.s_cavern_id < 0) & (~dec.in_fracture_gap) & out_core
        if bool(np.any(fleck_ok)):
            ii = np.nonzero(fleck_ok)[0]
            host_fl = (
                GrainHostKind.SHEET_FLECK_0009B if is_pan else GrainHostKind.SHEET_FLECK_0814
            )
            _, occ_fl, mu_occ_fl = eval_v3_grain_host_vec(
                rec.seed, host_fl, x_um[ii], y_um[ii], z_um[ii], edge_xyz_um, 0.0
            )
            f_host = np.clip(paper_frac[ii] * 2.5, 0.0, 1.0) if is_v5 else 1.0
            f_fl_s = f_solid[ii] * f_host
            w_fl = f_fl_s * occ_fl
            mu_total = mu_total.copy()
            mu_total[ii] = mu_total[ii] * (1.0 - w_fl) + f_fl_s * mu_occ_fl

    mu_total = _apply_fracture_gap_fill(
        rec.seed, dec, x_um, y_um, z_um, edge_xyz_um, f_not_spalled, mu_total, is_v5=is_v5
    )

    in_cav = dec.cavity_id >= 0
    if bool(np.any(in_cav)):
        is_air_cav = in_cav & (dec.cavity_kind == int(PlyKind.AIR_GAP))
        is_plug = in_cav & (dec.cavity_kind == int(PlyKind.UMBILICUS_PLUG))
        is_min = in_cav & (dec.cavity_kind == int(PlyKind.MINERAL_INCLUSION))
        plug_tex = smooth_sheet_field_f64(
            rec.seed,
            FieldChannel.MINERAL_GRAINS,
            np.maximum(dec.cavity_id.astype(np.int64), 0),
            strat.u_um,
            dec.z_ref_um,
            cell_u_um=600.0,
            cell_v_um=600.0,
            sub_salt=31,
        )
        mu_plug = (1.18 + 0.18 * np.tanh(plug_tex)) * f_not_spalled
        mu_min = (1.85 + 0.35 * np.tanh(plug_tex)) * f_not_spalled
        mu_total = np.where(is_air_cav, 0.0, mu_total)
        mu_total = np.where(is_plug, mu_plug, mu_total)
        mu_total = np.where(is_min, mu_min, mu_total)

    mu_total = _apply_p5_render_overlays(
        scroll, dec, x_um=x_um, y_um=y_um, z_um=z_um, edge_xyz_um=edge_xyz_um,
        vox_eff=vox_eff, paper_frac=paper_frac, f_not_spalled=f_not_spalled, mu_total=mu_total,
        include_micro_texture=options.include_micro_texture,
    )
    v5_rib = _active_v5_ribbons(scroll)
    if v5_rib is not None:
        mu_total = _add_v5_ribbon_dst_mu(
            v5_rib, x_um, y_um, z_um, edge_xyz_um, scroll.kinematics.v2.c_mu_scale, mu_total
        )
    return mu_total, f_mask


def _render_points_linear_f64(
    scroll: ProceduralScroll,
    profile: ScanProfile,
    kernels: KernelTables,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    options: RenderOptions,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Evaluate chunked noise-free linear CT gray ``Y_lin``, export coverage ``f_M``, & refine."""
    v4_sh = scroll.kinematics.v4_shards
    if v4_sh is not None and v4_sh.enabled:
        return render_v4_points_linear_f64(
            scroll.kinematics,
            profile,
            kernels,
            x_um=x_um,
            y_um=y_um,
            z_um=z_um,
            edge_xyz_um=edge_xyz_um,
            include_cupping_rings=options.include_cupping_rings,
            include_micro_texture=options.include_micro_texture,
            include_minerals=options.include_minerals,
            use_system_marginal=options.use_system_marginal,
        )
    n_tot = x_um.size
    y_lin = np.zeros(n_tot, dtype=np.float64)
    f_mask = np.zeros(n_tot, dtype=np.float64)
    need_ref = np.zeros(n_tot, dtype=np.bool_)
    hx, hy, hz = edge_xyz_um
    vox_eff = (hx * hy * hz) ** (1.0 / 3.0)

    for start in range(0, n_tot, _CHUNK_VOX):
        end = min(n_tot, start + _CHUNK_VOX)
        xc = x_um[start:end]
        yc = y_um[start:end]
        zc = z_um[start:end]
        dec, strat = scroll.decode_xyz(xc, yc, zc)
        mu_c, fm_c = _evaluate_multi_wrap_mu(
            scroll,
            dec,
            strat,
            x_um=xc,
            y_um=yc,
            z_um=zc,
            edge_xyz_um=edge_xyz_um,
            kernels=kernels,
            options=options,
        )
        val = profile.window_offset_w0 + profile.window_gain_wg * mu_c
        if options.include_cupping_rings:
            val += eval_cupping_and_rings_u8(
                profile,
                scroll.recipe.seed,
                x_um=xc,
                y_um=yc,
                z_um=zc,
                voxel_um=vox_eff,
            )
        y_lin[start:end] = val
        f_mask[start:end] = fm_c
        ref_c = (fm_c > 0.005) & (fm_c < 0.995)
        if 25.0 <= vox_eff <= 55.0:
            cav_wall = (dec.s_cavern_id >= 0) & (
                (dec.s_cavern_xi < 0.08) | (dec.s_cavern_xi > 0.92)
            )
            hinge_sharp = (dec.hinge_strain > 0.04) & (np.abs(dec.hinge_s_tau_um) < 2.0 * vox_eff)
            v2_sharp = cav_wall | (dec.d_pocket_um < 2.0 * vox_eff) | hinge_sharp
            ref_c |= (fm_c > 0.005) & v2_sharp
        need_ref[start:end] = ref_c
    return y_lin, f_mask, need_ref


def _refine_boundary_voxels(
    scroll: ProceduralScroll,
    profile: ScanProfile,
    kernels: KernelTables,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    y_lin: NDArray[np.float64],
    f_mask: NDArray[np.float64],
    need_ref: NDArray[np.bool_],
    options: RenderOptions,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """2x2x2 sub-box refinement on partial-mask boundaries and tight-pitch L2+ wraps."""
    if not bool(np.any(need_ref)):
        return y_lin, f_mask
    idx = np.nonzero(need_ref)[0]
    hx, hy, hz = edge_xyz_um
    sub_edge = (0.5 * hx, 0.5 * hy, 0.5 * hz)
    acc_y = np.zeros(idx.size, dtype=np.float64)
    acc_m = np.zeros(idx.size, dtype=np.float64)
    for oz in (-0.25, 0.25):
        for oy in (-0.25, 0.25):
            for ox in (-0.25, 0.25):
                sy, sm, _ = _render_points_linear_f64(
                    scroll,
                    profile,
                    kernels,
                    x_um=x_um[idx] + ox * hx,
                    y_um=y_um[idx] + oy * hy,
                    z_um=z_um[idx] + oz * hz,
                    edge_xyz_um=sub_edge,
                    options=options,
                )
                acc_y += sy * sm
                acc_m += sm
    out_y = y_lin.copy()
    out_m = f_mask.copy()
    mean_m = acc_m / 8.0
    out_m[idx] = mean_m
    out_y[idx] = np.where(mean_m > _EPS, (acc_y / 8.0) / np.maximum(mean_m, _EPS), 0.0)
    return out_y, out_m


# === Box, grid & whole-scroll renderers ===


def _active_bounding_mask(
    scroll: ProceduralScroll,
    x_grid: NDArray[np.float64],
    y_grid: NDArray[np.float64],
    z_grid: NDArray[np.float64],
    voxel_um: float,
) -> NDArray[np.bool_]:
    """Tight centerline-anchored bounding mask skipping guaranteed-zero exterior voxels."""
    rec = scroll.recipe
    if not rec.enable_export_mask:
        return np.ones(x_grid.shape, dtype=np.bool_)
    kb = scroll.kinematics.v2.k_block
    pad_xy_k = (
        float(np.sum(np.abs(kb.slip_s_um) * np.hypot(kb.d_hat[:, 0], kb.d_hat[:, 1])))
        if kb.slip_s_um.size > 0
        else 0.0
    )
    pad_z_k = (
        float(np.sum(np.abs(kb.slip_s_um * kb.d_hat[:, 2]))) if kb.slip_s_um.size > 0 else 0.0
    )
    pad_z = 5000.0 + pad_z_k + 2.0 * voxel_um
    z_ok = (z_grid >= rec.active_z_lo_um - pad_z) & (z_grid <= rec.active_z_hi_um + pad_z)
    if not bool(np.any(z_ok)):
        return z_ok
    o7 = scroll.kinematics.o7_axis
    # Evaluate smooth centerline along Z efficiently
    z_flat = z_grid.ravel()
    cx_z, _ = eval_bspline_1d(o7.ctrl_x_um, z_flat, o7.dz_um, o7.height_um)
    cy_z, _ = eval_bspline_1d(o7.ctrl_y_um, z_flat, o7.dz_um, o7.height_um)
    dx = x_grid - cx_z.reshape(x_grid.shape)
    dy = y_grid - cy_z.reshape(y_grid.shape)
    has_v4 = scroll.kinematics.v4_shards is not None and scroll.kinematics.v4_shards.enabled
    has_v5 = scroll.kinematics.v5_stack is not None and scroll.kinematics.v5_stack.enabled
    v4_pad = 3500.0 if has_v4 else (4500.0 if has_v5 else 0.0)
    if rec.family is MorphologyFamily.PANCAKE:
        rx_max = 1.75 * rec.r_outer_um + 5500.0 + pad_xy_k + v4_pad + 2.0 * voxel_um
        ry_max = 0.72 * rec.r_outer_um + 6500.0 + pad_xy_k + v4_pad + 2.0 * voxel_um
        return z_ok & (np.abs(dx) <= rx_max) & (np.abs(dy) <= ry_max)
    r_max = 1.38 * rec.r_outer_um + 5500.0 + pad_xy_k + v4_pad + 2.0 * voxel_um
    return z_ok & ((dx * dx + dy * dy) <= r_max * r_max)


def _default_profile(scroll: ProceduralScroll, profile: ScanProfile | None) -> ScanProfile:
    if profile is not None:
        return profile
    return scan_profile_for(
        scroll.recipe.lattice.scroll,
        is_v5=(scroll.recipe.geometry_version is GeometryVersion.V5),
    )


def render_arbitrary_grid(
    scroll: ProceduralScroll,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    profile: ScanProfile | None = None,
    kernels: KernelTables | None = None,
    options: RenderOptions = DEFAULT_RENDER_OPTIONS,
    output_mode: OutputMode = OutputMode.RELEASE_U8,
    noise_u8_f64: NDArray[np.float64] | None = None,
) -> NDArray[np.float64] | NDArray[np.uint8]:
    """Render CT on arbitrary 3D/2D physical coordinates (supports oblique & stretched frames).

    Examples:
        >>> from vesuvius_ct_synth.scroll import (
        ...     MorphologyFamily, ProceduralScroll, sample_scroll_recipe
        ... )
        >>> rec = sample_scroll_recipe(MorphologyFamily.CYLINDER, 9)
        >>> sc = ProceduralScroll.build(rec)
        >>> cx, cy = sc.recipe.lattice.center_xy_um()
        >>> img = render_arbitrary_grid(
        ...     sc,
        ...     x_um=np.array([cx]),
        ...     y_um=np.array([cy]),
        ...     z_um=np.array([90_000.0]),
        ...     edge_xyz_um=(150.0, 150.0, 150.0),
        ...     options=RenderOptions(include_noise=False),
        ... )
        >>> img.dtype == np.uint8 and int(img[0]) > 40
        True
    """
    prof = _default_profile(scroll, profile)
    kt = build_kernel_tables(prof) if kernels is None else kernels
    orig_shape = x_um.shape
    hx, hy, hz = edge_xyz_um
    vox_eff = (hx * hy * hz) ** (1.0 / 3.0)

    active = _active_bounding_mask(scroll, x_um, y_um, z_um, vox_eff)
    y_full = np.zeros(orig_shape, dtype=np.float64)
    m_full = np.zeros(orig_shape, dtype=np.float64)
    if bool(np.any(active)):
        xa = x_um[active].ravel()
        ya = y_um[active].ravel()
        za = z_um[active].ravel()
        if options.use_native_accel:
            yl, fm = render_points_native_f64(
                scroll,
                prof,
                kt,
                x_um=xa,
                y_um=ya,
                z_um=za,
                edge_xyz_um=edge_xyz_um,
                include_cupping_rings=options.include_cupping_rings,
                include_micro_texture=options.include_micro_texture,
                include_minerals=options.include_minerals,
                use_system_marginal=options.use_system_marginal,
                refine_boundaries=options.refine_boundaries,
            )
        else:
            yl, fm, need_ref = _render_points_linear_f64(
                scroll,
                prof,
                kt,
                x_um=xa,
                y_um=ya,
                z_um=za,
                edge_xyz_um=edge_xyz_um,
                options=options,
            )
            if options.refine_boundaries:
                yl, fm = _refine_boundary_voxels(
                    scroll,
                    prof,
                    kt,
                    x_um=xa,
                    y_um=ya,
                    z_um=za,
                    edge_xyz_um=edge_xyz_um,
                    y_lin=yl,
                    f_mask=fm,
                    need_ref=need_ref,
                    options=options,
                )
        y_full[active] = yl
        m_full[active] = fm

    if noise_u8_f64 is not None:
        y_full = y_full + noise_u8_f64
    y_masked = y_full * m_full
    match output_mode:
        case OutputMode.LINEAR_F64:
            return y_masked
        case OutputMode.RELEASE_U8:
            # Outside export mask support (f_mask == 0) is strictly 0 uint8
            return np.where(m_full > 1.0e-6, window_to_u8(y_masked), np.uint8(0))


def _render_ome_zarr_step_u8(
    scroll: ProceduralScroll,
    *,
    level: int,
    origin_zyx: tuple[int, int, int],
    shape_zyx: tuple[int, int, int],
    profile: ScanProfile,
    kernels: KernelTables,
    options: RenderOptions,
) -> NDArray[np.uint8]:
    """Literal 1-step OME-Zarr ``reduce_box_2x_u8`` from ``level - 1`` (exact 9/16 even parity)."""
    child_opts = RenderOptions(
        include_noise=options.include_noise,
        include_cupping_rings=options.include_cupping_rings,
        include_micro_texture=options.include_micro_texture,
        include_minerals=options.include_minerals,
        use_system_marginal=options.use_system_marginal,
        refine_boundaries=options.refine_boundaries,
        use_native_accel=options.use_native_accel,
        ome_zarr_pool=False,
    )
    child = render_level_box(
        scroll,
        level=level - 1,
        origin_zyx=(origin_zyx[0] * 2, origin_zyx[1] * 2, origin_zyx[2] * 2),
        shape_zyx=(shape_zyx[0] * 2, shape_zyx[1] * 2, shape_zyx[2] * 2),
        mode=RenderMode.FAST_DIRECT,
        output_mode=OutputMode.RELEASE_U8,
        profile=profile,
        kernels=kernels,
        options=child_opts,
    )
    return reduce_box_2x_u8(np.asarray(child, dtype=np.uint8))


def render_level_box(
    scroll: ProceduralScroll,
    *,
    level: int,
    origin_zyx: tuple[int, int, int],
    shape_zyx: tuple[int, int, int],
    mode: RenderMode = RenderMode.FAST_DIRECT,
    output_mode: OutputMode = OutputMode.RELEASE_U8,
    profile: ScanProfile | None = None,
    kernels: KernelTables | None = None,
    options: RenderOptions = DEFAULT_RENDER_OPTIONS,
) -> NDArray[np.float64] | NDArray[np.uint8]:
    """Render a scanner-aligned 3D box at pyramid ``level`` (``L0..L5``).

    ``RenderMode.FAST_DIRECT`` evaluates exact box-integrated ``Q_k`` + dyadic noise directly
    (with one literal ``reduce_box_2x_u8`` step from ``level - 1`` on coarse ``RELEASE_U8``
    levels matching real OME-Zarr banker's-rounding parity). ``RenderMode.EXACT_POOLED`` renders
    at ``level == 0`` and applies the full cascaded ``reduce_box_2x_u8`` release chain.

    Examples:
        >>> from vesuvius_ct_synth.scroll import (
        ...     MorphologyFamily, ProceduralScroll, sample_scroll_recipe
        ... )
        >>> rec = sample_scroll_recipe(MorphologyFamily.CYLINDER, 8)
        >>> sc = ProceduralScroll.build(rec)
        >>> blk = render_level_box(sc, level=5, origin_zyx=(250, 80, 80), shape_zyx=(4, 16, 16))
        >>> blk.shape == (4, 16, 16) and blk.dtype == np.uint8
        True
    """
    prof = _default_profile(scroll, profile)
    kt = build_kernel_tables(prof) if kernels is None else kernels

    if mode is RenderMode.EXACT_POOLED and level > 0:
        scale = 1 << level
        l0_orig = (origin_zyx[0] * scale, origin_zyx[1] * scale, origin_zyx[2] * scale)
        l0_shape = (shape_zyx[0] * scale, shape_zyx[1] * scale, shape_zyx[2] * scale)
        fine = render_level_box(
            scroll,
            level=0,
            origin_zyx=l0_orig,
            shape_zyx=l0_shape,
            mode=RenderMode.FAST_DIRECT,
            output_mode=output_mode,
            profile=prof,
            kernels=kt,
            options=options,
        )
        match output_mode:
            case OutputMode.LINEAR_F64:
                f64 = np.asarray(fine, dtype=np.float64)
                dz, dy, dx = shape_zyx
                return f64.reshape(dz, scale, dy, scale, dx, scale).mean(axis=(1, 3, 5))
            case OutputMode.RELEASE_U8:
                cur_u8 = np.asarray(fine, dtype=np.uint8)
                for _ in range(level):
                    cur_u8 = reduce_box_2x_u8(cur_u8)
                return cur_u8

    if (
        mode is RenderMode.FAST_DIRECT
        and output_mode is OutputMode.RELEASE_U8
        and level >= 1
        and options.ome_zarr_pool
    ):
        return _render_ome_zarr_step_u8(
            scroll,
            level=level,
            origin_zyx=origin_zyx,
            shape_zyx=shape_zyx,
            profile=prof,
            kernels=kt,
            options=options,
        )

    pitch = scroll.recipe.lattice.voxel_um_at_level(level)
    z0, y0, x0 = origin_zyx
    dz, dy, dx = shape_zyx
    z_1d = (np.arange(z0, z0 + dz, dtype=np.float64) + 0.5) * pitch
    y_1d = (np.arange(y0, y0 + dy, dtype=np.float64) + 0.5) * pitch
    x_1d = (np.arange(x0, x0 + dx, dtype=np.float64) + 0.5) * pitch
    zg, yg, xg = np.meshgrid(z_1d, y_1d, x_1d, indexing="ij")

    noise: NDArray[np.float64] | None = None
    if options.include_noise:
        active = _active_bounding_mask(scroll, xg, yg, zg, pitch)
        if bool(np.any(active)):
            az, ay, ax = np.nonzero(active)
            az0, az1 = int(az.min()), int(az.max()) + 1
            ay0, ay1 = int(ay.min()), int(ay.max()) + 1
            ax0, ax1 = int(ax.min()), int(ax.max()) + 1
            noise = np.zeros(shape_zyx, dtype=np.float64)
            noise[az0:az1, ay0:ay1, ax0:ax1] = scanner_noise_box_u8_f64(
                prof,
                scroll.recipe.seed,
                level=level,
                origin_zyx=(z0 + az0, y0 + ay0, x0 + ax0),
                shape_zyx=(az1 - az0, ay1 - ay0, ax1 - ax0),
            )
    return render_arbitrary_grid(
        scroll,
        x_um=xg,
        y_um=yg,
        z_um=zg,
        edge_xyz_um=(pitch, pitch, pitch),
        profile=prof,
        kernels=kt,
        options=options,
        output_mode=output_mode,
        noise_u8_f64=noise,
    )


def render_whole_scroll_level(
    scroll: ProceduralScroll,
    *,
    level: int,
    profile: ScanProfile | None = None,
    kernels: KernelTables | None = None,
    options: RenderOptions = DEFAULT_RENDER_OPTIONS,
    slab_z: int = 16,
) -> NDArray[np.uint8]:
    """Stream-render an entire scroll volume at coarse level ``L5`` or ``L4`` in bounded RAM."""
    if level < 3:
        raise ValueError(f"Whole-scroll dense render is only intended for level >= 3, got {level}")
    prof = _default_profile(scroll, profile)
    kt = build_kernel_tables(prof) if kernels is None else kernels
    z_dim, y_dim, x_dim = scroll.recipe.lattice.shape_at_level(level)
    out = np.zeros((z_dim, y_dim, x_dim), dtype=np.uint8)
    for z0 in range(0, z_dim, slab_z):
        dz = min(slab_z, z_dim - z0)
        slab = render_level_box(
            scroll,
            level=level,
            origin_zyx=(z0, 0, 0),
            shape_zyx=(dz, y_dim, x_dim),
            mode=RenderMode.FAST_DIRECT,
            output_mode=OutputMode.RELEASE_U8,
            profile=prof,
            kernels=kt,
            options=options,
        )
        out[z0 : z0 + dz] = np.asarray(slab, dtype=np.uint8)
    return out
