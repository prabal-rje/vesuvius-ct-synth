"""Typed ctypes bridge to the C99 multi-threaded (<= 2 pthreads) whole-scroll render kernel.

Compiles ``src/vesuvius_synth/native/scroll_eval.c`` on demand with ``clang -O3 -march=native``
and exposes a single strictly typed pure function ``render_points_native_f64`` that evaluates
``O10..O1`` inverse kinematics, exact multi-wrap ``Q_k`` slab integration, micro-texture,
mineral crusts, cavities, cupping/rings, and 2x2x2 boundary refinement directly on flat
contiguous ``ScrollBlob`` buffers.

File map:
- C struct & library loader: ScrollParamsCStruct mirror and clang on-demand compiler/cache.
- Typed native render entry: pack ScrollBlob pointers and invoke scroll_render_points_f64.
"""

from __future__ import annotations

import ctypes
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.native_build import load_native_kernel
from vesuvius_ct_synth.scan.scanner import KernelTables, ScanProfile
from vesuvius_ct_synth.scroll.destruction import ExportMaskGridOp
from vesuvius_ct_synth.scroll.kinematics import ScrollKinematics
from vesuvius_ct_synth.scroll.scroll import ProceduralScroll
from vesuvius_ct_synth.scroll.spec import MorphologyFamily
from vesuvius_ct_synth.scroll.v4_spec import V4BucketGrid, V4ShardsStack, V4TreeNodes
from vesuvius_ct_synth.scroll.v5_folds import V5StackOp

# === C struct & library loader ===

_LIB_CACHE: list[ctypes.CDLL | None] = [None]
_MAX_C_THREADS: Final[int] = 2

_DP = ctypes.c_void_p
_I32P = ctypes.c_void_p
_U64P = ctypes.c_void_p
_U16P = ctypes.c_void_p
_PinnedArr = NDArray[np.float64] | NDArray[np.int32] | NDArray[np.uint64] | NDArray[np.uint16]
_PinnedItem = (
    _PinnedArr
    | NDArray[np.float32]
    | NDArray[np.int16]
    | NDArray[np.int8]
    | ctypes.Structure
)


class _V4ShardsParamsCStruct(ctypes.Structure):
    """Exact ABI mirror of ``V4ShardsParamsC`` in ``src/vesuvius_synth/native/scroll_eval.c``."""

    _fields_ = [
        ("enabled", ctypes.c_int32),
        ("use_hole_fill_mask", ctypes.c_int32),
        ("enable_v4_damage", ctypes.c_int32),
        ("n_nodes", ctypes.c_int32),
        ("n_leaves", ctypes.c_int32),
        ("n_folds", ctypes.c_int32),
        ("n_env_planes", ctypes.c_int32),
        ("n_adj", ctypes.c_int32),
        ("r_d0_um", ctypes.c_double),
        ("r_c0_um", ctypes.c_double),
        ("gravity_dir", ctypes.c_double * 3),
        ("bkt_origin", ctypes.c_double * 3),
        ("bkt_cell_um", ctypes.c_double),
        ("bkt_nz", ctypes.c_int32),
        ("bkt_ny", ctypes.c_int32),
        ("bkt_nx", ctypes.c_int32),
        ("bkt_entry", _DP),
        ("n_kind", _DP),
        ("n_left", _I32P),
        ("n_right", _I32P),
        ("n_parent", _I32P),
        ("n_pside", _DP),
        ("n_leaf_lo", _I32P),
        ("n_leaf_hi", _I32P),
        ("n_normal", _DP),
        ("n_offset", _DP),
        ("n_e1", _DP),
        ("n_e2", _DP),
        ("n_r_scale", _DP),
        ("n_step_cnt", _DP),
        ("n_step_pos", _DP),
        ("n_step_amp", _DP),
        ("n_rough_amp", _DP),
        ("n_rough_cell", _DP),
        ("n_sc_amp", _DP),
        ("n_sc_wl", _DP),
        ("n_sc_phase", _DP),
        ("n_gap_g0", _DP),
        ("l_mode", _DP),
        ("l_void_kind", _DP),
        ("l_is_ext_conn", _DP),
        ("l_has_motion", _DP),
        ("l_owner", _I32P),
        ("l_parent", _I32P),
        ("l_pside", _DP),
        ("l_fold_idx", _I32P),
        ("l_env_off", _I32P),
        ("l_env_cnt", _DP),
        ("l_adj_off", _I32P),
        ("l_adj_cnt", _DP),
        ("l_damage", _DP),
        ("l_fill_frac", _DP),
        ("l_centroid", _DP),
        ("l_rot_m", _DP),
        ("l_trans_m", _DP),
        ("f_kind0", _DP),
        ("f_kind1", _DP),
        ("f_origin", _DP),
        ("f_eta_hat", _DP),
        ("f_xi_hat", _DP),
        ("f_zeta_hat", _DP),
        ("f_a0", _DP),
        ("f_a1", _DP),
        ("f_amp0", _DP),
        ("f_xi0", _DP),
        ("f_w0", _DP),
        ("f_amp1", _DP),
        ("f_xi1", _DP),
        ("f_w1", _DP),
        ("f_shear_b", _DP),
        ("f_q0", _DP),
        ("f_wg", _DP),
        ("env_planes", _DP),
        ("adj_leaves", _I32P),
        ("l_enclosure", _DP),
        ("l_bbox_lo", _DP),
        ("l_bbox_hi", _DP),
    ]


class _V5StackParamsCStruct(ctypes.Structure):
    """Exact ABI mirror of ``V5StackParamsC`` in ``src/vesuvius_synth/native/scroll_v5_folds.h``."""

    _fields_ = [
        ("enabled", ctypes.c_int32),
        ("n_bends", ctypes.c_int32),
        ("b_center", _DP),
        ("b_axis", _DP),
        ("b_angle", _DP),
        ("b_r_in", _DP),
        ("b_r_out", _DP),
        ("b_l_in", _DP),
        ("b_l_out", _DP),
        ("b_aabb_lo", _DP),
        ("b_aabb_hi", _DP),
        ("n_ghss", ctypes.c_int32),
        ("g_kind", _I32P),
        ("g_salt", _I32P),
        ("g_center", _DP),
        ("g_a", _DP),
        ("g_e1", _DP),
        ("g_e2", _DP),
        ("g_amp", _DP),
        ("g_wl", _DP),
        ("g_w2", _DP),
        ("g_ls", _DP),
        ("g_b_ref", _DP),
        ("g_aabb_lo", _DP),
        ("g_aabb_hi", _DP),
        ("n_tears", ctypes.c_int32),
        ("t_center", _DP),
        ("t_a", _DP),
        ("t_b", _DP),
        ("t_n", _DP),
        ("t_hl_a", _DP),
        ("t_hl_b", _DP),
        ("t_drag_w", _DP),
        ("t_slip_s0", _DP),
        ("t_open_peak", _DP),
        ("t_open_asym", _DP),
        ("t_rough_amp", _DP),
        ("t_salt", _I32P),
        ("t_aabb_lo", _DP),
        ("t_aabb_hi", _DP),
        ("pw_enabled", ctypes.c_int32),
        ("pw_delta0", ctypes.c_double),
        ("pw_amp0", ctypes.c_double),
        ("pw_cxy0", ctypes.c_double),
        ("pw_cz0", ctypes.c_double),
        ("pw_delta1", ctypes.c_double),
        ("pw_amp1", ctypes.c_double),
        ("pw_cxy1", ctypes.c_double),
        ("pw_cz1", ctypes.c_double),
        ("pw_r_inner", ctypes.c_double),
        ("pw_r_outer", ctypes.c_double),
        ("pw_n_turns", ctypes.c_int32),
        ("n_kinks", ctypes.c_int32),
        ("k_center", _DP),
        ("k_a", _DP),
        ("k_e1", _DP),
        ("k_e2", _DP),
        ("k_amp", _DP),
        ("k_w_hinge", _DP),
        ("k_half_t", _DP),
        ("k_half_b", _DP),
        ("k_l_plat", _DP),
        ("k_w_sh", _DP),
        ("k_wander_amp", _DP),
        ("k_salt", _I32P),
        ("k_aabb_lo", _DP),
        ("k_aabb_hi", _DP),
        ("n_cutters", ctypes.c_int32),
        ("c_origin", _DP),
        ("c_dir_in", _DP),
        ("c_lat", _DP),
        ("c_thk", _DP),
        ("c_depth", _DP),
        ("c_hw_lat", _DP),
        ("c_hw_throat", _DP),
        ("c_hw_belly", _DP),
        ("c_rough", _DP),
        ("c_salt", _I32P),
        ("c_aabb_lo", _DP),
        ("c_aabb_hi", _DP),
        ("r_n_strips", ctypes.c_int32),
        ("r_n_segs", ctypes.c_int32),
        ("r_src_wrap", _DP),
        ("r_ply_kind", _DP),
        ("r_detached", _DP),
        ("r_src_q", _I32P),
        ("r_dst_q", _I32P),
        ("r_rho_src", _DP),
        ("r_seg_strip", _I32P),
        ("r_seg_st0", _I32P),
        ("r_seg_par", _DP),
        ("r_seg_slo", _DP),
        ("r_seg_shi", _DP),
        ("r_seg_dlo", _DP),
        ("r_seg_dhi", _DP),
        ("r_sg_orig", ctypes.c_double * 3),
        ("r_sg_cell", ctypes.c_double),
        ("r_sg_nx", ctypes.c_int32),
        ("r_sg_ny", ctypes.c_int32),
        ("r_sg_nz", ctypes.c_int32),
        ("r_sg_off", _I32P),
        ("r_sg_ids", _I32P),
        ("r_dg_orig", ctypes.c_double * 3),
        ("r_dg_cell", ctypes.c_double),
        ("r_dg_nx", ctypes.c_int32),
        ("r_dg_ny", ctypes.c_int32),
        ("r_dg_nz", ctypes.c_int32),
        ("r_dg_off", _I32P),
        ("r_dg_ids", _I32P),
    ]


class _ScrollParamsCStruct(ctypes.Structure):
    """Exact ABI mirror of ``ScrollParamsC`` in ``src/vesuvius_synth/native/scroll_eval.c``."""

    _fields_ = [
        ("seed", ctypes.c_int64),
        ("n_turns", ctypes.c_int32),
        ("is_pancake", ctypes.c_int32),
        ("r_inner_um", ctypes.c_double),
        ("r_outer_um", ctypes.c_double),
        ("pitch_grad", ctypes.c_double),
        ("arc_theta_max", ctypes.c_double),
        ("arc_table_len", ctypes.c_int32),
        ("arc_u_table", _DP),
        ("o1_cos", ctypes.c_double * 4),
        ("o1_sin", ctypes.c_double * 4),
        ("o2_c_lin", ctypes.c_double),
        ("o2_c_rad_sin", ctypes.c_double),
        ("o2_c_quad", ctypes.c_double),
        ("o2_r_scale", ctypes.c_double),
        ("o2_height", ctypes.c_double),
        ("kr", ctypes.c_int32),
        ("kz_ctrl", ctypes.c_int32),
        ("nc", ctypes.c_int32),
        ("o3_dz", ctypes.c_double),
        ("o3_height", ctypes.c_double),
        ("r_knots", _DP),
        ("log_scale_ctrl", _DP),
        ("n_shears", ctypes.c_int32),
        ("o5_ex", _DP),
        ("o5_ey", _DP),
        ("o5_yc", _DP),
        ("o5_yw", _DP),
        ("o5_zc", _DP),
        ("o5_zw", _DP),
        ("o5_a", _DP),
        ("o5_b", _DP),
        ("o5_fy", _DP),
        ("o5_py", _DP),
        ("n_cavs", ctypes.c_int32),
        ("o6_c", _DP),
        ("o6_r", _DP),
        ("o6_s", _DP),
        ("o6_k", _I32P),
        ("o7_len", ctypes.c_int32),
        ("o7_dz", ctypes.c_double),
        ("o7_height", ctypes.c_double),
        ("o7_x", _DP),
        ("o7_y", _DP),
        ("n_breaks", ctypes.c_int32),
        ("o8_z0", _DP),
        ("o8_tilt", _DP),
        ("o8_ramp", _DP),
        ("o8_rk", _DP),
        ("o8_rph", _DP),
        ("o8_gb", _DP),
        ("o8_gs", _DP),
        ("o8_sa", _DP),
        ("o8_ss", _DP),
        ("o8_pv", _DP),
        ("o10_z_lo", ctypes.c_double),
        ("o10_z_hi", ctypes.c_double),
        ("o10_tilt_lo", ctypes.c_double * 2),
        ("o10_tilt_hi", ctypes.c_double * 2),
        ("o10_ripple", ctypes.c_double),
        ("n_spalls", ctypes.c_int32),
        ("o10_sc", _DP),
        ("o10_sr", _DP),
        ("o10_collar", ctypes.c_double),
        ("o10_enable_mask", ctypes.c_int32),
        ("cx_fov", ctypes.c_double),
        ("cy_fov", ctypes.c_double),
        ("ply_t0_um", ctypes.c_double),
        ("ply_t_min_um", ctypes.c_double),
        ("gap_min_um", ctypes.c_double),
        ("kollesis_period_um", ctypes.c_double),
        ("kollesis_width_um", ctypes.c_double),
        ("window_offset_w0", ctypes.c_double),
        ("window_gain_wg", ctypes.c_double),
        ("cupping_amp_u8", ctypes.c_double),
        ("ring_sd_u8", ctypes.c_double),
        ("rot_axis_x_um", ctypes.c_double),
        ("rot_axis_y_um", ctypes.c_double),
        ("fov_x_um", ctypes.c_double),
        ("height_um", ctypes.c_double),
        ("voxel_um_l0", ctypes.c_double),
        ("n_taps", ctypes.c_int32),
        ("tap_offsets_um", _DP),
        ("tap_weights", _DP),
        # V2 appended fields (zero ABI breakage to existing offsets)
        ("c_mu_scale", ctypes.c_double),
        # O1'
        ("o1p_enabled", ctypes.c_int32),
        ("o1p_r_max_um", ctypes.c_double),
        ("o1p_height_um", ctypes.c_double),
        ("o1p_coeffs", _DP),
        # S-block
        ("s_count", ctypes.c_int32),
        ("s_height_um", ctypes.c_double),
        ("s_kind", _I32P),
        ("s_k_e", _I32P),
        ("s_phi_e", _DP),
        ("s_z_e", _DP),
        ("s_dphi_e", _DP),
        ("s_dz_e", _DP),
        ("s_amp", _DP),
        ("s_n_knots", _I32P),
        ("s_kx", _DP),
        ("s_dl", _DP),
        ("s_dr", _DP),
        ("s_kink_lambda_um", _DP),
        ("s_kink_angle_rad", _DP),
        ("s_kink_phase_rad", _DP),
        ("s_p_e_um", _DP),
        ("s_cavern_fill_kind", _I32P),
        ("s_bucket_offsets", _I32P),
        ("s_bucket_ids", _I32P),
        # H-block
        ("h_count", ctypes.c_int32),
        ("h_axis", _I32P),
        ("h_lam_h", _DP),
        ("h_phi_h", _DP),
        ("h_z_h", _DP),
        ("h_r_h_um", _DP),
        ("h_half_lam", _DP),
        ("h_ramp_lam", _DP),
        ("h_half_y_um", _DP),
        ("h_ramp_y_um", _DP),
        ("h_half_other", _DP),
        ("h_amp_a_lam", _DP),
        ("h_gamma_b", _DP),
        ("h_p_h_um", _DP),
        # A-block
        ("a_count", ctypes.c_int32),
        ("a_origin_xyz", _DP),
        ("a_dir_xyz", _DP),
        ("a_t1_xyz", _DP),
        ("a_t2_xyz", _DP),
        ("a_depth_d_um", _DP),
        ("a_reach_l_um", _DP),
        ("a_half_w1_um", _DP),
        ("a_half_w2_um", _DP),
        ("a_corner_r_um", _DP),
        # K-block
        ("k_count", ctypes.c_int32),
        ("k_origin_xyz", _DP),
        ("k_n_hat", _DP),
        ("k_d_hat", _DP),
        ("k_t_hat", _DP),
        ("k_slip_s_um", _DP),
        ("k_band_w_um", _DP),
        ("k_corner_c", _DP),
        ("k_t_center_um", _DP),
        ("k_half_t_um", _DP),
        ("k_taper_t_um", _DP),
        # R-block
        ("r_count", ctypes.c_int32),
        ("r_height_um", ctypes.c_double),
        ("r_axis", _I32P),
        ("r_center_xyz", _DP),
        ("r_inv_r2", _DP),
        ("r_inv_l2", _DP),
        ("r_inv_shell", _DP),
        ("r_b0", _DP),
        ("r_z_bin_mask", _U64P),
        # F-block
        ("f_count", ctypes.c_int32),
        ("f_origin_xyz", _DP),
        ("f_s_hat", _DP),
        ("f_e_hat", _DP),
        ("f_n_hat", _DP),
        ("f_slip_s0_um", _DP),
        ("f_half_as_um", _DP),
        ("f_half_ae_um", _DP),
        ("f_drag_ld_um", _DP),
        ("f_gap_g0_um", _DP),
        ("f_open_h_um", _DP),
        ("f_step_c_um", _DP),
        ("f_step_w_um", _DP),
        ("f_step_h_um", _DP),
        ("f_curve_k2", _DP),
        ("f_ripple_amp_um", _DP),
        ("f_ripple_k_um_inv", _DP),
        ("f_ripple_phase", _DP),
        # Stripping
        ("strip_enabled", ctypes.c_int32),
        ("strip_height_um", ctypes.c_double),
        ("strip_q_grid", _DP),
        ("strip_r_core_grid", _DP),
        # T-stage
        ("t_enabled", ctypes.c_int32),
        ("t_z_anchor_um", ctypes.c_double),
        ("t_n_turns", ctypes.c_double),
        ("t_v_lo_grid", _DP),
        ("t_v_hi_grid", _DP),
        # P5 Comb-staggered tears
        ("n_tears", ctypes.c_int32),
        ("tear_k0", _I32P),
        ("tear_k1", _I32P),
        ("tear_u0", _DP),
        ("tear_phi0", _DP),
        ("tear_stagger", _DP),
        ("tear_zlo", _DP),
        ("tear_zhi", _DP),
        ("tear_keep_below", _I32P),
        ("tear_jitter", _DP),
        # P5 Exterior pockets
        ("n_pockets", ctypes.c_int32),
        ("pk_kind", _I32P),
        ("pk_origin", _DP),
        ("pk_ehat", _DP),
        ("pk_that", _DP),
        ("pk_s_in", _DP),
        ("pk_s_out", _DP),
        ("pk_half_t", _DP),
        ("pk_z_lo", _DP),
        ("pk_z_hi", _DP),
        ("pk_z_floor", _DP),
        ("pk_s_wall", _DP),
        ("pk_tan_rep", _DP),
        ("pk_ash_scale", _DP),
        # P5 Cavern overlays, breccia & rind
        ("n_tongues", ctypes.c_int32),
        ("ov_t_cav", _I32P),
        ("ov_t_narcs", _I32P),
        ("ov_t_zlo", _DP),
        ("ov_t_zhi", _DP),
        ("ov_t_thick", _DP),
        ("ov_arc_cx", _DP),
        ("ov_arc_cy", _DP),
        ("ov_arc_r", _DP),
        ("ov_arc_th0", _DP),
        ("ov_arc_dth", _DP),
        ("n_flakes", ctypes.c_int32),
        ("ov_f_cav", _I32P),
        ("ov_f_ctr", _DP),
        ("ov_f_rot", _DP),
        ("ov_f_hab", _DP),
        ("ov_f_thick", _DP),
        ("ov_f_curv", _DP),
        ("ov_breccia_enabled", ctypes.c_int32),
        ("ov_rind_enabled", ctypes.c_int32),
        ("ov_rind_gap_um", ctypes.c_double),
        ("ov_rind_thick_um", ctypes.c_double),
        ("ov_rind_mu", ctypes.c_double),
        # V3 Upgrade B: Global 2-scale crumple K
        ("cr_enabled", ctypes.c_int32),
        ("cr_h_bar", ctypes.c_double),
        ("cr_amp_b", ctypes.c_double),
        ("cr_lam_lo_um", ctypes.c_double),
        ("cr_lam_hi_um", ctypes.c_double),
        ("cr_b_ref", ctypes.c_double),
        ("cr_p_nom_um", ctypes.c_double),
        ("cr_calm_theta", ctypes.c_double),
        ("cr_eps0_strain", ctypes.c_double),
        ("cr_calm_modes", _DP),
        ("cr_h_bar_c", ctypes.c_double),
        ("cr_amp_b_c", ctypes.c_double),
        ("cr_lam_lo_c_um", ctypes.c_double),
        ("cr_lam_hi_c_um", ctypes.c_double),
        # V3 Upgrade B: Multi-scale B_macro & B_pkt fold systems
        ("b_count", ctypes.c_int32),
        ("b_ref", ctypes.c_double),
        ("b_pkt_b_ref", ctypes.c_double),
        ("b_height_um", ctypes.c_double),
        ("b_k_e", _I32P),
        ("b_phi_e", _DP),
        ("b_z_e", _DP),
        ("b_dphi_e", _DP),
        ("b_dz_e", _DP),
        ("b_half_h", _DP),
        ("b_ramp_r", _DP),
        ("b_amp_a", _DP),
        ("b_lam_e_um", _DP),
        ("b_psi_e_rad", _DP),
        ("b_tau0_e", _DP),
        ("b_p_e_um", _DP),
        ("b_r_e_um", _DP),
        ("b_pkt_off", _I32P),
        ("b_iface_off", _I32P),
        ("b_iface_k_rel", _I32P),
        ("b_iface_q_jump", _DP),
        ("b_iface_conn", _I32P),
        ("b_pkt_amp_b", _DP),
        ("b_pkt_psi", _DP),
        ("b_pkt_lam_um", _DP),
        ("b_pkt_lam2_um", _DP),
        ("b_pkt_tau0", _DP),
        ("b_pkt_tau02", _DP),
        ("b_bucket_offsets", _I32P),
        ("b_bucket_ids", _I32P),
        # V3 Upgrade B: No-slip en-echelon crack zones
        ("cz_count", ctypes.c_int32),
        ("cz_origin_xyz", _DP),
        ("cz_n_hat", _DP),
        ("cz_s_hat", _DP),
        ("cz_e_hat", _DP),
        ("cz_half_as_um", _DP),
        ("cz_half_ae_um", _DP),
        ("cz_band_w_um", _DP),
        ("cz_aperture_um", _DP),
        ("cz_fill_prob", _DP),
        ("cz_fbm_amp_um", _DP),
        # V3 Upgrade D1: Exact 3D Euclidean ball-dilated export mask grid
        ("em_enabled", ctypes.c_int32),
        ("em_is_pancake", ctypes.c_int32),
        ("em_n_u", ctypes.c_int32),
        ("em_n_z", ctypes.c_int32),
        ("em_z_lo_um", ctypes.c_double),
        ("em_z_hi_um", ctypes.c_double),
        ("em_x_half_um", ctypes.c_double),
        ("em_r_max_um", ctypes.c_double),
        ("em_rho_bar_um", ctypes.c_double),
        ("em_cx_z", _DP),
        ("em_cy_z", _DP),
        ("em_mat_u16", _U16P),
        ("em_dil_u16", _U16P),
        # V3 Upgrade D2: Rigidly hinged torn exterior flaps
        ("n_flaps", ctypes.c_int32),
        ("fl_origin", _DP),
        ("fl_rot", _DP),
        ("fl_hab", _DP),
        ("fl_thick", _DP),
        ("fl_src_wrap", _I32P),
        # V4 Shattered-Slab optional pointer (NULL on V3)
        ("v4", ctypes.c_void_p),
        # V5 Folded-Laminate Continuum optional pointer (NULL on V1..V4)
        ("v5", ctypes.c_void_p),
    ]


def _load_scroll_eval_lib() -> ctypes.CDLL:
    if _LIB_CACHE[0] is not None:
        return _LIB_CACHE[0]
    lib = load_native_kernel(
        "scroll_eval",
        "scroll_eval.c",
        header_globs=("scroll_*.h",),
        use_pthreads=True,
    )
    lib.scroll_render_points_f64.argtypes = [
        ctypes.POINTER(_ScrollParamsCStruct),
        ctypes.c_int64,
        _DP,
        _DP,
        _DP,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        _DP,
        _DP,
    ]
    lib.scroll_render_points_f64.restype = None
    lib.scroll_build_export_mask_u16.argtypes = [
        ctypes.POINTER(_ScrollParamsCStruct),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_int32,
        _DP,
        _DP,
        _U16P,
        _U16P,
    ]
    lib.scroll_build_export_mask_u16.restype = None
    lib.scroll_dilate_export_mask_u16.argtypes = [
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        _DP,
        _DP,
        _U16P,
        ctypes.c_int32,
        _U16P,
    ]
    lib.scroll_dilate_export_mask_u16.restype = None
    lib.v4_classify_points_c.argtypes = [
        ctypes.POINTER(_ScrollParamsCStruct),
        ctypes.c_int64,
        _DP,
        _DP,
        _DP,
        _I32P,
    ]
    lib.v4_classify_points_c.restype = None
    lib.scroll_probe_ribbon_pts_f64.argtypes = [
        ctypes.POINTER(_ScrollParamsCStruct),
        ctypes.c_int64,
        _DP,
        _DP,
        _DP,
        _I32P,
        _I32P,
        _DP,
        _DP,
    ]
    lib.scroll_probe_ribbon_pts_f64.restype = None
    _LIB_CACHE[0] = lib
    return lib


def _dp(arr: NDArray[np.float64]) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.ctypes.data)


def _i32p(arr: NDArray[np.int32]) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.ctypes.data)


def _u64p(arr: NDArray[np.uint64]) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.ctypes.data)


def _u16p(arr: NDArray[np.uint16]) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.ctypes.data)


def _assign_v2_params(
    st: _ScrollParamsCStruct,
    kin: ScrollKinematics,
) -> tuple[_PinnedArr, ...]:
    """Attach contiguous V2 destruction buffers to ``st`` and return pinned references."""
    v2 = kin.v2
    o1p, ts, sb, hb, ab, kb, rb, fb, sp = (
        v2.o1_prime,
        v2.t_stage,
        v2.s_block,
        v2.h_block,
        v2.a_block,
        v2.k_block,
        v2.r_block,
        v2.f_block,
        v2.stripping,
    )
    f64 = np.float64
    i32 = np.int32
    u64 = np.uint64
    o1p_c = np.ascontiguousarray(o1p.coeffs, dtype=f64)
    s_kind = np.ascontiguousarray(sb.kind, dtype=i32)
    s_ke = np.ascontiguousarray(sb.k_e, dtype=i32)
    s_pe = np.ascontiguousarray(sb.phi_e, dtype=f64)
    s_ze = np.ascontiguousarray(sb.z_e, dtype=f64)
    s_dp = np.ascontiguousarray(sb.dphi_e, dtype=f64)
    s_dz = np.ascontiguousarray(sb.dz_e, dtype=f64)
    s_am = np.ascontiguousarray(sb.amp, dtype=f64)
    s_nk = np.ascontiguousarray(sb.n_knots, dtype=i32)
    s_kx = np.ascontiguousarray(sb.kx, dtype=f64)
    s_dl = np.ascontiguousarray(sb.dl, dtype=f64)
    s_dr = np.ascontiguousarray(sb.dr, dtype=f64)
    s_kl = np.ascontiguousarray(sb.kink_lambda_um, dtype=f64)
    s_ka = np.ascontiguousarray(sb.kink_angle_rad, dtype=f64)
    s_kp = np.ascontiguousarray(sb.kink_phase_rad, dtype=f64)
    s_pm = np.ascontiguousarray(sb.p_e_um, dtype=f64)
    s_cf = np.ascontiguousarray(sb.cavern_fill_kind, dtype=i32)
    s_bo = np.ascontiguousarray(sb.bucket_offsets, dtype=i32)
    s_bi = np.ascontiguousarray(sb.bucket_ids, dtype=i32)

    h_ax = np.ascontiguousarray(hb.axis, dtype=i32)
    h_lh = np.ascontiguousarray(hb.lam_h, dtype=f64)
    h_ph = np.ascontiguousarray(hb.phi_h, dtype=f64)
    h_zh = np.ascontiguousarray(hb.z_h, dtype=f64)
    h_rh = np.ascontiguousarray(hb.r_h_um, dtype=f64)
    h_hl = np.ascontiguousarray(hb.half_lam, dtype=f64)
    h_rl = np.ascontiguousarray(hb.ramp_lam, dtype=f64)
    h_hy = np.ascontiguousarray(hb.half_y_um, dtype=f64)
    h_ry = np.ascontiguousarray(hb.ramp_y_um, dtype=f64)
    h_ho = np.ascontiguousarray(hb.half_other, dtype=f64)
    h_aa = np.ascontiguousarray(hb.amp_a_lam, dtype=f64)
    h_gb = np.ascontiguousarray(hb.gamma_b, dtype=f64)
    h_pm = np.ascontiguousarray(hb.p_h_um, dtype=f64)

    a_or = np.ascontiguousarray(ab.origin_xyz, dtype=f64)
    a_dr = np.ascontiguousarray(ab.dir_xyz, dtype=f64)
    a_t1 = np.ascontiguousarray(ab.t1_xyz, dtype=f64)
    a_t2 = np.ascontiguousarray(ab.t2_xyz, dtype=f64)
    a_dd = np.ascontiguousarray(ab.depth_d_um, dtype=f64)
    a_rl = np.ascontiguousarray(ab.reach_l_um, dtype=f64)
    a_w1 = np.ascontiguousarray(ab.half_w1_um, dtype=f64)
    a_w2 = np.ascontiguousarray(ab.half_w2_um, dtype=f64)
    a_cr = np.ascontiguousarray(ab.corner_r_um, dtype=f64)

    k_or = np.ascontiguousarray(kb.origin_xyz, dtype=f64)
    k_nh = np.ascontiguousarray(kb.n_hat, dtype=f64)
    k_dh = np.ascontiguousarray(kb.d_hat, dtype=f64)
    k_th = np.ascontiguousarray(kb.t_hat, dtype=f64)
    k_ss = np.ascontiguousarray(kb.slip_s_um, dtype=f64)
    k_bw = np.ascontiguousarray(kb.band_w_um, dtype=f64)
    k_cc = np.ascontiguousarray(kb.corner_c, dtype=f64)
    k_tc = np.ascontiguousarray(kb.t_center_um, dtype=f64)
    k_ht = np.ascontiguousarray(kb.half_t_um, dtype=f64)
    k_tt = np.ascontiguousarray(kb.taper_t_um, dtype=f64)

    r_ax = np.ascontiguousarray(rb.axis, dtype=i32)
    r_ct = np.ascontiguousarray(rb.center_xyz, dtype=f64)
    r_ir = np.ascontiguousarray(rb.inv_r2, dtype=f64)
    r_il = np.ascontiguousarray(rb.inv_l2, dtype=f64)
    r_is = np.ascontiguousarray(rb.inv_shell, dtype=f64)
    r_b0 = np.ascontiguousarray(rb.b0, dtype=f64)
    r_zm = np.ascontiguousarray(rb.z_bin_mask, dtype=u64)

    f_or = np.ascontiguousarray(fb.origin_xyz, dtype=f64)
    f_sh = np.ascontiguousarray(fb.s_hat, dtype=f64)
    f_eh = np.ascontiguousarray(fb.e_hat, dtype=f64)
    f_nh = np.ascontiguousarray(fb.n_hat, dtype=f64)
    f_s0 = np.ascontiguousarray(fb.slip_s0_um, dtype=f64)
    f_as = np.ascontiguousarray(fb.half_as_um, dtype=f64)
    f_ae = np.ascontiguousarray(fb.half_ae_um, dtype=f64)
    f_ld = np.ascontiguousarray(fb.drag_ld_um, dtype=f64)
    f_g0 = np.ascontiguousarray(fb.gap_g0_um, dtype=f64)
    f_oh = np.ascontiguousarray(fb.open_h_um, dtype=f64)
    f_sc = np.ascontiguousarray(fb.step_c_um, dtype=f64)
    f_sw = np.ascontiguousarray(fb.step_w_um, dtype=f64)
    f_st = np.ascontiguousarray(fb.step_h_um, dtype=f64)
    f_k2 = np.ascontiguousarray(fb.curve_k2, dtype=f64)
    f_ra = np.ascontiguousarray(fb.ripple_amp_um, dtype=f64)
    f_rk = np.ascontiguousarray(fb.ripple_k_um_inv, dtype=f64)
    f_rp = np.ascontiguousarray(fb.ripple_phase, dtype=f64)

    sp_q = np.ascontiguousarray(sp.q_strip_grid, dtype=f64)
    sp_r = np.ascontiguousarray(sp.r_core_grid, dtype=f64)

    t_lo = np.ascontiguousarray(ts.v_lo_grid, dtype=f64)
    t_hi = np.ascontiguousarray(ts.v_hi_grid, dtype=f64)

    st.o1p_enabled = 1 if o1p.enabled else 0
    st.o1p_r_max_um = o1p.r_max_um
    st.o1p_height_um = o1p.height_um
    st.o1p_coeffs = _dp(o1p_c)
    st.s_count = int(s_kind.size)
    st.s_height_um = sb.height_um
    st.s_kind, st.s_k_e = _i32p(s_kind), _i32p(s_ke)
    st.s_phi_e, st.s_z_e, st.s_dphi_e, st.s_dz_e = _dp(s_pe), _dp(s_ze), _dp(s_dp), _dp(s_dz)
    st.s_amp, st.s_n_knots = _dp(s_am), _i32p(s_nk)
    st.s_kx, st.s_dl, st.s_dr = _dp(s_kx), _dp(s_dl), _dp(s_dr)
    st.s_kink_lambda_um, st.s_kink_angle_rad, st.s_kink_phase_rad = _dp(s_kl), _dp(s_ka), _dp(s_kp)
    st.s_p_e_um, st.s_cavern_fill_kind = _dp(s_pm), _i32p(s_cf)
    st.s_bucket_offsets, st.s_bucket_ids = _i32p(s_bo), _i32p(s_bi)
    st.h_count = int(h_ax.size)
    st.h_axis, st.h_lam_h, st.h_phi_h, st.h_z_h = _i32p(h_ax), _dp(h_lh), _dp(h_ph), _dp(h_zh)
    st.h_r_h_um, st.h_half_lam, st.h_ramp_lam = _dp(h_rh), _dp(h_hl), _dp(h_rl)
    st.h_half_y_um, st.h_ramp_y_um, st.h_half_other = _dp(h_hy), _dp(h_ry), _dp(h_ho)
    st.h_amp_a_lam, st.h_gamma_b, st.h_p_h_um = _dp(h_aa), _dp(h_gb), _dp(h_pm)
    st.a_count = int(a_dd.size)
    st.a_origin_xyz, st.a_dir_xyz = _dp(a_or), _dp(a_dr)
    st.a_t1_xyz, st.a_t2_xyz = _dp(a_t1), _dp(a_t2)
    st.a_depth_d_um, st.a_reach_l_um = _dp(a_dd), _dp(a_rl)
    st.a_half_w1_um, st.a_half_w2_um, st.a_corner_r_um = _dp(a_w1), _dp(a_w2), _dp(a_cr)
    st.k_count = int(k_ss.size)
    st.k_origin_xyz, st.k_n_hat, st.k_d_hat, st.k_t_hat = (
        _dp(k_or), _dp(k_nh), _dp(k_dh), _dp(k_th)
    )
    st.k_slip_s_um, st.k_band_w_um, st.k_corner_c = _dp(k_ss), _dp(k_bw), _dp(k_cc)
    st.k_t_center_um, st.k_half_t_um, st.k_taper_t_um = _dp(k_tc), _dp(k_ht), _dp(k_tt)
    st.r_count = int(r_ax.size)
    st.r_height_um = rb.height_um
    st.r_axis, st.r_center_xyz = _i32p(r_ax), _dp(r_ct)
    st.r_inv_r2, st.r_inv_l2, st.r_inv_shell = _dp(r_ir), _dp(r_il), _dp(r_is)
    st.r_b0, st.r_z_bin_mask = _dp(r_b0), _u64p(r_zm)
    st.f_count = int(f_s0.size)
    st.f_origin_xyz, st.f_s_hat, st.f_e_hat, st.f_n_hat = _dp(f_or), _dp(f_sh), _dp(f_eh), _dp(f_nh)
    st.f_slip_s0_um, st.f_half_as_um, st.f_half_ae_um = _dp(f_s0), _dp(f_as), _dp(f_ae)
    st.f_drag_ld_um, st.f_gap_g0_um, st.f_open_h_um = _dp(f_ld), _dp(f_g0), _dp(f_oh)
    st.f_step_c_um, st.f_step_w_um, st.f_step_h_um, st.f_curve_k2 = (
        _dp(f_sc), _dp(f_sw), _dp(f_st), _dp(f_k2)
    )
    st.f_ripple_amp_um, st.f_ripple_k_um_inv, st.f_ripple_phase = _dp(f_ra), _dp(f_rk), _dp(f_rp)
    st.strip_enabled = 1 if sp.enabled else 0
    st.strip_height_um = sp.height_um
    st.strip_q_grid, st.strip_r_core_grid = _dp(sp_q), _dp(sp_r)
    st.t_enabled = 1 if ts.enabled else 0
    st.t_z_anchor_um = ts.z_anchor_um
    st.t_n_turns = ts.n_turns
    st.t_v_lo_grid, st.t_v_hi_grid = _dp(t_lo), _dp(t_hi)
    keep_p5 = _assign_p5_params(st, kin)
    keep_v3 = _assign_v3_params(st, kin)
    return (
        o1p_c, s_kind, s_ke, s_pe, s_ze, s_dp, s_dz, s_am, s_nk, s_kx, s_dl, s_dr,
        s_kl, s_ka, s_kp, s_pm, s_cf, s_bo, s_bi,
        h_ax, h_lh, h_ph, h_zh, h_rh, h_hl, h_rl, h_hy, h_ry, h_ho, h_aa, h_gb, h_pm,
        a_or, a_dr, a_t1, a_t2, a_dd, a_rl, a_w1, a_w2, a_cr,
        k_or, k_nh, k_dh, k_th, k_ss, k_bw, k_cc, k_tc, k_ht, k_tt,
        r_ax, r_ct, r_ir, r_il, r_is, r_b0, r_zm,
        f_or, f_sh, f_eh, f_nh, f_s0, f_as, f_ae, f_ld, f_g0, f_oh, f_sc, f_sw, f_st, f_k2,
        f_ra, f_rk, f_rp, sp_q, sp_r, t_lo, t_hi, *keep_p5, *keep_v3,
    )


def _assign_p5_params(
    st: _ScrollParamsCStruct,
    kin: ScrollKinematics,
) -> tuple[_PinnedArr, ...]:
    """Attach contiguous P5 tear, pocket, and overlay buffers to ``st``."""
    v2 = kin.v2
    sp, pk, ov = v2.stripping, v2.pockets, v2.overlays
    c64, c32 = np.float64, np.int32
    tk0 = np.ascontiguousarray(sp.tear_k0, dtype=c32)
    tk1 = np.ascontiguousarray(sp.tear_k1, dtype=c32)
    tu0 = np.ascontiguousarray(sp.tear_u0_um, dtype=c64)
    tphi0 = np.ascontiguousarray(sp.tear_phi0_rad, dtype=c64)
    tst = np.ascontiguousarray(sp.tear_stagger_um, dtype=c64)
    tzl = np.ascontiguousarray(sp.tear_z_lo_um, dtype=c64)
    tzh = np.ascontiguousarray(sp.tear_z_hi_um, dtype=c64)
    tkb = np.ascontiguousarray(sp.tear_keep_below, dtype=c32)
    tjt = np.ascontiguousarray(sp.tear_jitter_um, dtype=c64)

    pk_k = np.ascontiguousarray(pk.kind, dtype=c32)
    pk_o = np.ascontiguousarray(pk.origin_xyz, dtype=c64)
    pk_e = np.ascontiguousarray(pk.e_hat, dtype=c64)
    pk_t = np.ascontiguousarray(pk.t_hat, dtype=c64)
    pk_si = np.ascontiguousarray(pk.s_in_um, dtype=c64)
    pk_so = np.ascontiguousarray(pk.s_out_um, dtype=c64)
    pk_ht = np.ascontiguousarray(pk.half_t_um, dtype=c64)
    pk_zl = np.ascontiguousarray(pk.z_lo_um, dtype=c64)
    pk_zh = np.ascontiguousarray(pk.z_hi_um, dtype=c64)
    pk_zf = np.ascontiguousarray(pk.z_floor_um, dtype=c64)
    pk_sw = np.ascontiguousarray(pk.s_wall_um, dtype=c64)
    pk_tr = np.ascontiguousarray(pk.tan_repose, dtype=c64)
    pk_as = np.ascontiguousarray(pk.ash_mu_scale, dtype=c64)

    tc = np.ascontiguousarray(ov.tongue_cav_id, dtype=c32)
    tn = np.ascontiguousarray(ov.tongue_n_arcs, dtype=c32)
    tzlo = np.ascontiguousarray(ov.tongue_z_lo, dtype=c64)
    tzhi = np.ascontiguousarray(ov.tongue_z_hi, dtype=c64)
    tthk = np.ascontiguousarray(ov.tongue_thick_um, dtype=c64)
    acx = np.ascontiguousarray(ov.arc_cx, dtype=c64)
    acy = np.ascontiguousarray(ov.arc_cy, dtype=c64)
    ar = np.ascontiguousarray(ov.arc_r, dtype=c64)
    ath0 = np.ascontiguousarray(ov.arc_th0, dtype=c64)
    adth = np.ascontiguousarray(ov.arc_dth, dtype=c64)

    fc = np.ascontiguousarray(ov.flake_cav_id, dtype=c32)
    fctr = np.ascontiguousarray(ov.flake_center_xyz, dtype=c64)
    frot = np.ascontiguousarray(ov.flake_rot_t, dtype=c64)
    fhab = np.ascontiguousarray(ov.flake_half_ab_um, dtype=c64)
    fthk = np.ascontiguousarray(ov.flake_thick_um, dtype=c64)
    fcrv = np.ascontiguousarray(ov.flake_curv_ab, dtype=c64)

    st.n_tears = int(tk0.size)
    st.tear_k0, st.tear_k1, st.tear_u0, st.tear_phi0, st.tear_stagger = (
        _i32p(tk0), _i32p(tk1), _dp(tu0), _dp(tphi0), _dp(tst)
    )
    st.tear_zlo, st.tear_zhi, st.tear_keep_below, st.tear_jitter = (
        _dp(tzl), _dp(tzh), _i32p(tkb), _dp(tjt)
    )
    st.n_pockets = int(pk_k.size)
    st.pk_kind, st.pk_origin, st.pk_ehat, st.pk_that = _i32p(pk_k), _dp(pk_o), _dp(pk_e), _dp(pk_t)
    st.pk_s_in, st.pk_s_out, st.pk_half_t = _dp(pk_si), _dp(pk_so), _dp(pk_ht)
    st.pk_z_lo, st.pk_z_hi, st.pk_z_floor = _dp(pk_zl), _dp(pk_zh), _dp(pk_zf)
    st.pk_s_wall, st.pk_tan_rep, st.pk_ash_scale = _dp(pk_sw), _dp(pk_tr), _dp(pk_as)
    st.n_tongues = int(tc.size)
    st.ov_t_cav, st.ov_t_narcs = _i32p(tc), _i32p(tn)
    st.ov_t_zlo, st.ov_t_zhi, st.ov_t_thick = _dp(tzlo), _dp(tzhi), _dp(tthk)
    st.ov_arc_cx, st.ov_arc_cy, st.ov_arc_r = _dp(acx), _dp(acy), _dp(ar)
    st.ov_arc_th0, st.ov_arc_dth = _dp(ath0), _dp(adth)
    st.n_flakes = int(fc.size)
    st.ov_f_cav, st.ov_f_ctr, st.ov_f_rot = _i32p(fc), _dp(fctr), _dp(frot)
    st.ov_f_hab, st.ov_f_thick, st.ov_f_curv = _dp(fhab), _dp(fthk), _dp(fcrv)
    st.ov_breccia_enabled = 1 if ov.breccia_enabled else 0
    st.ov_rind_enabled = 1 if ov.rind_enabled else 0
    st.ov_rind_gap_um = ov.rind_gap_um
    st.ov_rind_thick_um = ov.rind_thick_um
    st.ov_rind_mu = ov.rind_mu
    return (
        tk0, tk1, tu0, tphi0, tst, tzl, tzh, tkb, tjt,
        pk_k, pk_o, pk_e, pk_t, pk_si, pk_so, pk_ht, pk_zl, pk_zh, pk_zf, pk_sw, pk_tr, pk_as,
        tc, tn, tzlo, tzhi, tthk, acx, acy, ar, ath0, adth,
        fc, fctr, frot, fhab, fthk, fcrv,
    )


def _assign_v3_params(
    st: _ScrollParamsCStruct,
    kin: ScrollKinematics,
) -> tuple[_PinnedArr, ...]:
    """Attach contiguous V3 crumple, B-block, crack-zone, export-mask & flap buffers."""
    v2 = kin.v2
    cr, bb, cz, em, fl = v2.crumple, v2.b_block, v2.crack_zones, v2.export_mask, v2.flaps
    f64, i32, u16 = np.float64, np.int32, np.uint16

    cr_cm = np.ascontiguousarray(cr.calm_modes, dtype=f64)
    st.cr_enabled = 1 if cr.enabled else 0
    st.cr_h_bar = cr.h_bar
    st.cr_amp_b = cr.amp_b
    st.cr_lam_lo_um = cr.lam_lo_um
    st.cr_lam_hi_um = cr.lam_hi_um
    st.cr_b_ref = cr.b_ref
    st.cr_p_nom_um = cr.p_nom_um
    st.cr_calm_theta = cr.calm_theta
    st.cr_eps0_strain = cr.eps0_strain
    st.cr_calm_modes = _dp(cr_cm)
    st.cr_h_bar_c = cr.h_bar_c
    st.cr_amp_b_c = cr.amp_b_c
    st.cr_lam_lo_c_um = cr.lam_lo_c_um
    st.cr_lam_hi_c_um = cr.lam_hi_c_um

    b_ke = np.ascontiguousarray(bb.k_e, dtype=i32)
    b_pe = np.ascontiguousarray(bb.phi_e, dtype=f64)
    b_ze = np.ascontiguousarray(bb.z_e, dtype=f64)
    b_dp = np.ascontiguousarray(bb.dphi_e, dtype=f64)
    b_dz = np.ascontiguousarray(bb.dz_e, dtype=f64)
    b_hh = np.ascontiguousarray(bb.half_h, dtype=f64)
    b_rr = np.ascontiguousarray(bb.ramp_r, dtype=f64)
    b_aa = np.ascontiguousarray(bb.amp_a, dtype=f64)
    b_le = np.ascontiguousarray(bb.lam_e_um, dtype=f64)
    b_ps = np.ascontiguousarray(bb.psi_e_rad, dtype=f64)
    b_t0 = np.ascontiguousarray(bb.tau0_e, dtype=f64)
    b_pm = np.ascontiguousarray(bb.p_e_um, dtype=f64)
    b_rm = np.ascontiguousarray(bb.r_e_um, dtype=f64)
    b_po = np.ascontiguousarray(bb.pkt_off, dtype=i32)
    b_io = np.ascontiguousarray(bb.iface_off, dtype=i32)
    b_ik = np.ascontiguousarray(bb.iface_k_rel, dtype=i32)
    b_iq = np.ascontiguousarray(bb.iface_q_jump, dtype=f64)
    b_ic = np.ascontiguousarray(bb.iface_conn, dtype=i32)
    b_pa = np.ascontiguousarray(bb.pkt_amp_b, dtype=f64)
    b_pp = np.ascontiguousarray(bb.pkt_psi, dtype=f64)
    b_pl = np.ascontiguousarray(bb.pkt_lam_um, dtype=f64)
    b_p2 = np.ascontiguousarray(bb.pkt_lam2_um, dtype=f64)
    b_pt = np.ascontiguousarray(bb.pkt_tau0, dtype=f64)
    b_p0 = np.ascontiguousarray(bb.pkt_tau02, dtype=f64)
    b_bo = np.ascontiguousarray(bb.bucket_offsets, dtype=i32)
    b_bi = np.ascontiguousarray(bb.bucket_ids, dtype=i32)

    st.b_count = int(b_ke.size)
    st.b_ref = bb.b_ref
    st.b_pkt_b_ref = bb.pkt_b_ref
    st.b_height_um = bb.height_um
    st.b_k_e, st.b_phi_e, st.b_z_e = _i32p(b_ke), _dp(b_pe), _dp(b_ze)
    st.b_dphi_e, st.b_dz_e, st.b_half_h, st.b_ramp_r = (
        _dp(b_dp), _dp(b_dz), _dp(b_hh), _dp(b_rr)
    )
    st.b_amp_a, st.b_lam_e_um, st.b_psi_e_rad, st.b_tau0_e = (
        _dp(b_aa), _dp(b_le), _dp(b_ps), _dp(b_t0)
    )
    st.b_p_e_um, st.b_r_e_um = _dp(b_pm), _dp(b_rm)
    st.b_pkt_off, st.b_iface_off, st.b_iface_k_rel = _i32p(b_po), _i32p(b_io), _i32p(b_ik)
    st.b_iface_q_jump, st.b_iface_conn = _dp(b_iq), _i32p(b_ic)
    st.b_pkt_amp_b, st.b_pkt_psi, st.b_pkt_lam_um, st.b_pkt_lam2_um = (
        _dp(b_pa), _dp(b_pp), _dp(b_pl), _dp(b_p2)
    )
    st.b_pkt_tau0, st.b_pkt_tau02 = _dp(b_pt), _dp(b_p0)
    st.b_bucket_offsets, st.b_bucket_ids = _i32p(b_bo), _i32p(b_bi)

    cz_or = np.ascontiguousarray(cz.origin_xyz, dtype=f64)
    cz_nh = np.ascontiguousarray(cz.n_hat, dtype=f64)
    cz_sh = np.ascontiguousarray(cz.s_hat, dtype=f64)
    cz_eh = np.ascontiguousarray(cz.e_hat, dtype=f64)
    cz_as = np.ascontiguousarray(cz.half_as_um, dtype=f64)
    cz_ae = np.ascontiguousarray(cz.half_ae_um, dtype=f64)
    cz_bw = np.ascontiguousarray(cz.band_w_um, dtype=f64)
    cz_ap = np.ascontiguousarray(cz.aperture_um, dtype=f64)
    cz_fp = np.ascontiguousarray(cz.fill_prob, dtype=f64)
    cz_fa = np.ascontiguousarray(cz.fbm_amp_um, dtype=f64)

    st.cz_count = int(cz_ap.size)
    st.cz_origin_xyz, st.cz_n_hat, st.cz_s_hat, st.cz_e_hat = (
        _dp(cz_or), _dp(cz_nh), _dp(cz_sh), _dp(cz_eh)
    )
    st.cz_half_as_um, st.cz_half_ae_um, st.cz_band_w_um = _dp(cz_as), _dp(cz_ae), _dp(cz_bw)
    st.cz_aperture_um, st.cz_fill_prob, st.cz_fbm_amp_um = _dp(cz_ap), _dp(cz_fp), _dp(cz_fa)

    em_cx = np.ascontiguousarray(em.cx_z_um, dtype=f64)
    em_cy = np.ascontiguousarray(em.cy_z_um, dtype=f64)
    em_mt = np.ascontiguousarray(em.mat_grid_u16, dtype=u16)
    em_dl = np.ascontiguousarray(em.dil_grid_u16, dtype=u16)
    st.em_enabled = 1 if em.enabled else 0
    st.em_is_pancake = 1 if em.is_pancake else 0
    st.em_n_u = int(em.n_u)
    st.em_n_z = int(em.n_z)
    st.em_z_lo_um = em.z_lo_um
    st.em_z_hi_um = em.z_hi_um
    st.em_x_half_um = em.x_half_um
    st.em_r_max_um = em.r_max_um
    st.em_rho_bar_um = em.rho_bar_um
    st.em_cx_z, st.em_cy_z = _dp(em_cx), _dp(em_cy)
    st.em_mat_u16, st.em_dil_u16 = _u16p(em_mt), _u16p(em_dl)

    fl_or = np.ascontiguousarray(fl.origin_xyz, dtype=f64)
    fl_rt = np.ascontiguousarray(fl.rot_t, dtype=f64)
    fl_hb = np.ascontiguousarray(fl.half_ab_um, dtype=f64)
    fl_th = np.ascontiguousarray(fl.thick_um, dtype=f64)
    fl_sw = np.ascontiguousarray(fl.src_wrap, dtype=i32)
    st.n_flaps = int(fl_th.size)
    st.fl_origin, st.fl_rot, st.fl_hab = _dp(fl_or), _dp(fl_rt), _dp(fl_hb)
    st.fl_thick, st.fl_src_wrap = _dp(fl_th), _i32p(fl_sw)

    return (
        cr_cm,
        b_ke, b_pe, b_ze, b_dp, b_dz, b_hh, b_rr, b_aa, b_le, b_ps, b_t0, b_pm, b_rm,
        b_po, b_io, b_ik, b_iq, b_ic, b_pa, b_pp, b_pl, b_p2, b_pt, b_p0, b_bo, b_bi,
        cz_or, cz_nh, cz_sh, cz_eh, cz_as, cz_ae, cz_bw, cz_ap, cz_fp, cz_fa,
        em_cx, em_cy, em_mt, em_dl, fl_or, fl_rt, fl_hb, fl_th, fl_sw,
    )


# === Typed native render entry ===


def _pack_kinematics_params(
    kin: ScrollKinematics,
    profile: ScanProfile | None,
    kernels: KernelTables | None,
) -> tuple[_ScrollParamsCStruct, tuple[_PinnedItem, ...]]:
    """Pack flat contiguous arrays into ``_ScrollParamsCStruct`` and keep buffers pinned."""
    rec = kin.recipe
    lat = profile.lattice if profile is not None else rec.lattice
    cx_fov, cy_fov = lat.center_xy_um()

    arc_u = np.ascontiguousarray(kin.spiral.arc_u_table, dtype=np.float64)
    rk = np.ascontiguousarray(kin.o3_crush.r_knots_um, dtype=np.float64)
    lsc = np.ascontiguousarray(kin.o3_crush.log_scale_ctrl, dtype=np.float64)
    o5_ex = np.ascontiguousarray(kin.o5_shear.ex, dtype=np.float64)
    o5_ey = np.ascontiguousarray(kin.o5_shear.ey, dtype=np.float64)
    o5_yc = np.ascontiguousarray(kin.o5_shear.y_center, dtype=np.float64)
    o5_yw = np.ascontiguousarray(kin.o5_shear.y_width, dtype=np.float64)
    o5_zc = np.ascontiguousarray(kin.o5_shear.z_center, dtype=np.float64)
    o5_zw = np.ascontiguousarray(kin.o5_shear.z_width, dtype=np.float64)
    o5_a = np.ascontiguousarray(kin.o5_shear.amp_a, dtype=np.float64)
    o5_b = np.ascontiguousarray(kin.o5_shear.amp_b, dtype=np.float64)
    o5_fy = np.ascontiguousarray(kin.o5_shear.freq_y, dtype=np.float64)
    o5_py = np.ascontiguousarray(kin.o5_shear.phase_y, dtype=np.float64)
    o6_c = np.ascontiguousarray(kin.o6_cavities.centers_xyz, dtype=np.float64)
    o6_r = np.ascontiguousarray(kin.o6_cavities.radii_xyz, dtype=np.float64)
    o6_s = np.ascontiguousarray(kin.o6_cavities.strength_c, dtype=np.float64)
    o6_k = np.ascontiguousarray(kin.o6_cavities.cavity_kinds, dtype=np.int32)
    o7_x = np.ascontiguousarray(kin.o7_axis.ctrl_x_um, dtype=np.float64)
    o7_y = np.ascontiguousarray(kin.o7_axis.ctrl_y_um, dtype=np.float64)
    o8_z0 = np.ascontiguousarray(kin.o8_breaks.z0_um, dtype=np.float64)
    o8_tilt = np.ascontiguousarray(kin.o8_breaks.tilt_xy, dtype=np.float64)
    o8_ramp = np.ascontiguousarray(kin.o8_breaks.ripple_amp_um, dtype=np.float64)
    o8_rk = np.ascontiguousarray(kin.o8_breaks.ripple_kxy, dtype=np.float64)
    o8_rph = np.ascontiguousarray(kin.o8_breaks.ripple_phase, dtype=np.float64)
    o8_gb = np.ascontiguousarray(kin.o8_breaks.gap_base_um, dtype=np.float64)
    o8_gs = np.ascontiguousarray(kin.o8_breaks.gap_slope_xy, dtype=np.float64)
    o8_sa = np.ascontiguousarray(kin.o8_breaks.slip_angle_rad, dtype=np.float64)
    o8_ss = np.ascontiguousarray(kin.o8_breaks.slip_shift_xy_um, dtype=np.float64)
    o8_pv = np.ascontiguousarray(kin.o8_breaks.pivot_xy_um, dtype=np.float64)
    o10_sc = np.ascontiguousarray(kin.o10_hull.spall_centers_xyz, dtype=np.float64)
    o10_sr = np.ascontiguousarray(kin.o10_hull.spall_radii_xyz, dtype=np.float64)
    t_off = (
        np.ascontiguousarray(kernels.tap_offsets_um, dtype=np.float64)
        if kernels is not None
        else np.zeros(0, dtype=np.float64)
    )
    t_wt = (
        np.ascontiguousarray(kernels.tap_weights, dtype=np.float64)
        if kernels is not None
        else np.zeros(0, dtype=np.float64)
    )

    keep: tuple[NDArray[np.float64] | NDArray[np.int32], ...] = (
        arc_u, rk, lsc, o5_ex, o5_ey, o5_yc, o5_yw, o5_zc, o5_zw, o5_a, o5_b, o5_fy, o5_py,
        o6_c, o6_r, o6_s, o6_k, o7_x, o7_y, o8_z0, o8_tilt, o8_ramp, o8_rk, o8_rph, o8_gb,
        o8_gs, o8_sa, o8_ss, o8_pv, o10_sc, o10_sr, t_off, t_wt,
    )
    c_arr4 = ctypes.c_double * 4
    c_arr2 = ctypes.c_double * 2
    st = _ScrollParamsCStruct(
        seed=rec.seed,
        n_turns=rec.n_turns,
        is_pancake=1 if rec.family is MorphologyFamily.PANCAKE else 0,
        r_inner_um=rec.r_inner_um,
        r_outer_um=rec.r_outer_um,
        pitch_grad=kin.spiral.pitch_grad,
        arc_theta_max=kin.spiral.arc_theta_max,
        arc_table_len=int(arc_u.size),
        arc_u_table=_dp(arc_u),
        o1_cos=c_arr4(*kin.o1_arc.cos_coeffs),
        o1_sin=c_arr4(*kin.o1_arc.sin_coeffs),
        o2_c_lin=kin.o2_twist.c_lin,
        o2_c_rad_sin=kin.o2_twist.c_rad_sin,
        o2_c_quad=kin.o2_twist.c_quad,
        o2_r_scale=kin.o2_twist.r_scale_um,
        o2_height=kin.o2_twist.height_um,
        kr=int(rk.size),
        kz_ctrl=int(lsc.shape[0]),
        nc=int(lsc.shape[1]),
        o3_dz=kin.o3_crush.dz_um,
        o3_height=kin.o3_crush.height_um,
        r_knots=_dp(rk),
        log_scale_ctrl=_dp(lsc),
        n_shears=int(o5_ex.size),
        o5_ex=_dp(o5_ex),
        o5_ey=_dp(o5_ey),
        o5_yc=_dp(o5_yc),
        o5_yw=_dp(o5_yw),
        o5_zc=_dp(o5_zc),
        o5_zw=_dp(o5_zw),
        o5_a=_dp(o5_a),
        o5_b=_dp(o5_b),
        o5_fy=_dp(o5_fy),
        o5_py=_dp(o5_py),
        n_cavs=int(o6_s.size),
        o6_c=_dp(o6_c),
        o6_r=_dp(o6_r),
        o6_s=_dp(o6_s),
        o6_k=_i32p(o6_k),
        o7_len=int(o7_x.size),
        o7_dz=kin.o7_axis.dz_um,
        o7_height=kin.o7_axis.height_um,
        o7_x=_dp(o7_x),
        o7_y=_dp(o7_y),
        n_breaks=int(o8_z0.size),
        o8_z0=_dp(o8_z0),
        o8_tilt=_dp(o8_tilt),
        o8_ramp=_dp(o8_ramp),
        o8_rk=_dp(o8_rk),
        o8_rph=_dp(o8_rph),
        o8_gb=_dp(o8_gb),
        o8_gs=_dp(o8_gs),
        o8_sa=_dp(o8_sa),
        o8_ss=_dp(o8_ss),
        o8_pv=_dp(o8_pv),
        o10_z_lo=kin.o10_hull.z_lo_base_um,
        o10_z_hi=kin.o10_hull.z_hi_base_um,
        o10_tilt_lo=c_arr2(*kin.o10_hull.end_tilt_lo),
        o10_tilt_hi=c_arr2(*kin.o10_hull.end_tilt_hi),
        o10_ripple=kin.o10_hull.end_ripple_um,
        n_spalls=int(o10_sc.shape[0]),
        o10_sc=_dp(o10_sc),
        o10_sr=_dp(o10_sr),
        o10_collar=kin.o10_hull.air_collar_um,
        o10_enable_mask=1 if kin.o10_hull.enable_export_mask else 0,
        cx_fov=cx_fov,
        cy_fov=cy_fov,
        ply_t0_um=rec.ply_t0_um,
        ply_t_min_um=rec.ply_t_min_um,
        gap_min_um=rec.gap_min_um,
        kollesis_period_um=rec.kollesis_period_um,
        kollesis_width_um=rec.kollesis_width_um,
        window_offset_w0=profile.window_offset_w0 if profile is not None else 0.0,
        window_gain_wg=profile.window_gain_wg if profile is not None else 1.0,
        cupping_amp_u8=profile.cupping_amp_u8 if profile is not None else 0.0,
        ring_sd_u8=profile.ring_sd_u8 if profile is not None else 0.0,
        rot_axis_x_um=lat.rotation_axis_yx_l0[1] * lat.voxel_um_l0,
        rot_axis_y_um=lat.rotation_axis_yx_l0[0] * lat.voxel_um_l0,
        fov_x_um=lat.fov_x_um,
        height_um=lat.height_um,
        voxel_um_l0=lat.voxel_um_l0,
        n_taps=int(t_off.size),
        tap_offsets_um=_dp(t_off),
        tap_weights=_dp(t_wt),
        c_mu_scale=kin.v2.c_mu_scale,
    )
    keep_v2 = _assign_v2_params(st, kin)
    extra_keep: list[_PinnedItem] = []
    if kin.v4_shards is not None and kin.v4_shards.enabled:
        v4_st, keep_v4 = _pack_v4_shards_c(kin.v4_shards)
        st.v4 = ctypes.addressof(v4_st)
        extra_keep.extend(keep_v4)
    else:
        st.v4 = 0
    if kin.v5_stack is not None and kin.v5_stack.enabled:
        v5_st, keep_v5 = _pack_v5_stack_c(kin.v5_stack)
        st.v5 = ctypes.addressof(v5_st)
        extra_keep.extend(keep_v5)
    else:
        st.v5 = 0
    return st, (*keep, *keep_v2, *extra_keep)


def _pack_v5_stack_c(
    stack: V5StackOp,
) -> tuple[_V5StackParamsCStruct, tuple[_PinnedItem, ...]]:
    """Pack ``V5StackOp`` arrays into ``_V5StackParamsCStruct`` with pinned references."""
    b, g, t, pw = stack.bends, stack.ghss, stack.tears, stack.packet_warp
    k, c = stack.kinks, stack.cutters
    pinned: list[_PinnedItem] = []

    def _p64(a: NDArray[np.float64]) -> ctypes.c_void_p:
        c = np.ascontiguousarray(a, dtype=np.float64)
        pinned.append(c)
        return _as_ptr(c)

    def _p32i(a: NDArray[np.int32]) -> ctypes.c_void_p:
        c = np.ascontiguousarray(a, dtype=np.int32)
        pinned.append(c)
        return _as_ptr(c)

    def _p16i(a: NDArray[np.int16]) -> ctypes.c_void_p:
        c = np.ascontiguousarray(a, dtype=np.int16)
        pinned.append(c)
        return _as_ptr(c)

    def _p8i(a: NDArray[np.int8]) -> ctypes.c_void_p:
        c = np.ascontiguousarray(a, dtype=np.int8)
        pinned.append(c)
        return _as_ptr(c)

    def _p32f(a: NDArray[np.float32]) -> ctypes.c_void_p:
        c = np.ascontiguousarray(a, dtype=np.float32)
        pinned.append(c)
        return _as_ptr(c)

    rb = stack.ribbons
    sg = rb.src_grid
    dg = rb.dst_grid

    st = _V5StackParamsCStruct(
        enabled=1 if stack.enabled else 0,
        n_bends=int(b.angle_rad.size),
        b_center=_p64(b.center_xyz),
        b_axis=_p64(b.axis_xyz),
        b_angle=_p64(b.angle_rad),
        b_r_in=_p64(b.r_in_um),
        b_r_out=_p64(b.r_out_um),
        b_l_in=_p64(b.l_in_um),
        b_l_out=_p64(b.l_out_um),
        b_aabb_lo=_p64(b.aabb_lo),
        b_aabb_hi=_p64(b.aabb_hi),
        n_ghss=int(g.amp_um.size),
        g_kind=_p32i(g.kind),
        g_salt=_p32i(g.salt_id),
        g_center=_p64(g.center_xyz),
        g_a=_p64(g.a_xyz),
        g_e1=_p64(g.e1_xyz),
        g_e2=_p64(g.e2_xyz),
        g_amp=_p64(g.amp_um),
        g_wl=_p64(g.wl_um),
        g_w2=_p64(g.w2_um),
        g_ls=_p64(g.ls_um),
        g_b_ref=_p64(g.b_ref),
        g_aabb_lo=_p64(g.aabb_lo),
        g_aabb_hi=_p64(g.aabb_hi),
        n_tears=int(t.open_peak.size),
        t_center=_p64(t.center_xyz),
        t_a=_p64(t.a_xyz),
        t_b=_p64(t.b_xyz),
        t_n=_p64(t.n_xyz),
        t_hl_a=_p64(t.half_len_a),
        t_hl_b=_p64(t.half_len_b),
        t_drag_w=_p64(t.drag_w),
        t_slip_s0=_p64(t.slip_s0),
        t_open_peak=_p64(t.open_peak),
        t_open_asym=_p64(t.open_asym),
        t_rough_amp=_p64(t.rough_amp),
        t_salt=_p32i(t.salt_id),
        t_aabb_lo=_p64(t.aabb_lo),
        t_aabb_hi=_p64(t.aabb_hi),
        pw_enabled=1 if pw.enabled else 0,
        pw_delta0=pw.delta0,
        pw_amp0=pw.amp0,
        pw_cxy0=pw.cell_xy0,
        pw_cz0=pw.cell_z0,
        pw_delta1=pw.delta1,
        pw_amp1=pw.amp1,
        pw_cxy1=pw.cell_xy1,
        pw_cz1=pw.cell_z1,
        pw_r_inner=pw.r_inner_um,
        pw_r_outer=pw.r_outer_um,
        pw_n_turns=int(pw.n_turns),
        n_kinks=int(k.amp_um.size),
        k_center=_p64(k.center_xyz),
        k_a=_p64(k.a_xyz),
        k_e1=_p64(k.e1_xyz),
        k_e2=_p64(k.e2_xyz),
        k_amp=_p64(k.amp_um),
        k_w_hinge=_p64(k.w_hinge_um),
        k_half_t=_p64(k.half_t_um),
        k_half_b=_p64(k.half_b_um),
        k_l_plat=_p64(k.l_plat_um),
        k_w_sh=_p64(k.w_sh_um),
        k_wander_amp=_p64(k.wander_amp_um),
        k_salt=_p32i(k.salt_id),
        k_aabb_lo=_p64(k.aabb_lo),
        k_aabb_hi=_p64(k.aabb_hi),
        n_cutters=int(c.depth_um.size),
        c_origin=_p64(c.origin_xyz),
        c_dir_in=_p64(c.dir_in_xyz),
        c_lat=_p64(c.lat_xyz),
        c_thk=_p64(c.thk_xyz),
        c_depth=_p64(c.depth_um),
        c_hw_lat=_p64(c.hw_lat_um),
        c_hw_throat=_p64(c.hw_throat_um),
        c_hw_belly=_p64(c.hw_belly_um),
        c_rough=_p64(c.rough_um),
        c_salt=_p32i(c.salt_id),
        c_aabb_lo=_p64(c.aabb_lo),
        c_aabb_hi=_p64(c.aabb_hi),
        r_n_strips=rb.n_strips,
        r_n_segs=rb.n_segments,
        r_src_wrap=_p16i(rb.src_wrap),
        r_ply_kind=_p8i(rb.ply_kind),
        r_detached=_p8i(rb.detached),
        r_src_q=_p32i(rb.src_q),
        r_dst_q=_p32i(rb.dst_q),
        r_rho_src=_p32f(rb.rho_src),
        r_seg_strip=_p32i(rb.seg_strip),
        r_seg_st0=_p32i(rb.seg_st0),
        r_seg_par=_p8i(rb.seg_par),
        r_seg_slo=_p64(rb.seg_src_lo),
        r_seg_shi=_p64(rb.seg_src_hi),
        r_seg_dlo=_p64(rb.seg_dst_lo),
        r_seg_dhi=_p64(rb.seg_dst_hi),
        r_sg_orig=(ctypes.c_double * 3)(
            float(sg.origin_xyz[0]), float(sg.origin_xyz[1]), float(sg.origin_xyz[2])
        ),
        r_sg_cell=float(sg.cell_um),
        r_sg_nx=int(sg.nx),
        r_sg_ny=int(sg.ny),
        r_sg_nz=int(sg.nz),
        r_sg_off=_p32i(sg.cell_off),
        r_sg_ids=_p32i(sg.seg_ids),
        r_dg_orig=(ctypes.c_double * 3)(
            float(dg.origin_xyz[0]), float(dg.origin_xyz[1]), float(dg.origin_xyz[2])
        ),
        r_dg_cell=float(dg.cell_um),
        r_dg_nx=int(dg.nx),
        r_dg_ny=int(dg.ny),
        r_dg_nz=int(dg.nz),
        r_dg_off=_p32i(dg.cell_off),
        r_dg_ids=_p32i(dg.seg_ids),
    )
    pinned.append(st)
    return st, tuple(pinned)


def _as_ptr(arr: NDArray[np.generic]) -> ctypes.c_void_p:
    return ctypes.c_void_p(arr.ctypes.data) if arr.size > 0 else ctypes.c_void_p(0)


def _pack_v4_shards_c(
    shards: V4ShardsStack,
) -> tuple[_V4ShardsParamsCStruct, tuple[_PinnedItem, ...]]:
    """Pack ``V4ShardsStack`` SoA arrays into ``_V4ShardsParamsCStruct`` with pinned buffers."""
    n = shards.nodes
    lv = shards.leaves
    fl = shards.folds
    bg = shards.buckets
    pinned: list[_PinnedItem] = []

    def _p64(a: NDArray[np.float64]) -> ctypes.c_void_p:
        c = np.ascontiguousarray(a, dtype=np.float64)
        pinned.append(c)
        return _as_ptr(c)

    def _p32f(a: NDArray[np.float32]) -> ctypes.c_void_p:
        c = np.ascontiguousarray(a, dtype=np.float32)
        pinned.append(c)
        return _as_ptr(c)

    def _p32i(a: NDArray[np.int32]) -> ctypes.c_void_p:
        c = np.ascontiguousarray(a, dtype=np.int32)
        pinned.append(c)
        return _as_ptr(c)

    def _p16i(a: NDArray[np.int16]) -> ctypes.c_void_p:
        c = np.ascontiguousarray(a, dtype=np.int16)
        pinned.append(c)
        return _as_ptr(c)

    def _p8i(a: NDArray[np.int8]) -> ctypes.c_void_p:
        c = np.ascontiguousarray(a, dtype=np.int8)
        pinned.append(c)
        return _as_ptr(c)

    st = _V4ShardsParamsCStruct(
        enabled=1 if shards.enabled else 0,
        use_hole_fill_mask=1 if shards.use_hole_fill_mask else 0,
        enable_v4_damage=1 if shards.enable_v4_damage else 0,
        n_nodes=n.count,
        n_leaves=lv.count,
        n_folds=fl.count,
        n_env_planes=int(shards.envelopes.planes.shape[0]),
        n_adj=int(shards.adj_leaves.size),
        r_d0_um=shards.r_d0_um,
        r_c0_um=shards.r_c0_um,
        gravity_dir=(ctypes.c_double * 3)(*shards.gravity_dir),
        bkt_origin=(ctypes.c_double * 3)(*bg.origin_xyz),
        bkt_cell_um=bg.cell_um,
        bkt_nz=bg.dims_zyx[0],
        bkt_ny=bg.dims_zyx[1],
        bkt_nx=bg.dims_zyx[2],
        bkt_entry=_p16i(bg.entry_node),
        n_kind=_p8i(n.kind),
        n_left=_p32i(n.left_child),
        n_right=_p32i(n.right_child),
        n_parent=_p32i(n.parent),
        n_pside=_p8i(n.parent_side),
        n_leaf_lo=_p32i(n.leaf_lo),
        n_leaf_hi=_p32i(n.leaf_hi),
        n_normal=_p64(n.normal),
        n_offset=_p64(n.offset),
        n_e1=_p32f(n.e1),
        n_e2=_p32f(n.e2),
        n_r_scale=_p32f(n.r_ref_scale),
        n_step_cnt=_p8i(n.step_count),
        n_step_pos=_p32f(n.step_pos),
        n_step_amp=_p32f(n.step_amp),
        n_rough_amp=_p32f(n.rough_amp),
        n_rough_cell=_p32f(n.rough_cell),
        n_sc_amp=_p32f(n.scallop_amp),
        n_sc_wl=_p32f(n.scallop_wl),
        n_sc_phase=_p32f(n.scallop_phase),
        n_gap_g0=_p32f(n.gap_g0),
        l_mode=_p8i(lv.mode),
        l_void_kind=_p8i(lv.void_kind),
        l_is_ext_conn=_p8i(lv.is_ext_conn),
        l_has_motion=_p8i(lv.has_motion),
        l_owner=_p32i(lv.owner),
        l_parent=_p32i(lv.parent_node),
        l_pside=_p8i(lv.parent_side),
        l_fold_idx=_p32i(lv.fold_idx),
        l_env_off=_p32i(lv.env_offset),
        l_env_cnt=_p16i(lv.env_count),
        l_adj_off=_p32i(lv.adj_offset),
        l_adj_cnt=_p16i(lv.adj_count),
        l_damage=_p32f(lv.damage),
        l_fill_frac=_p32f(lv.fill_frac),
        l_centroid=_p32f(lv.centroid),
        l_rot_m=_p64(lv.rot_m),
        l_trans_m=_p64(lv.trans_m),
        f_kind0=_p8i(fl.kind0),
        f_kind1=_p8i(fl.kind1),
        f_origin=_p64(fl.origin),
        f_eta_hat=_p64(fl.eta_hat),
        f_xi_hat=_p64(fl.xi_hat),
        f_zeta_hat=_p64(fl.zeta_hat),
        f_a0=_p64(fl.a0),
        f_a1=_p64(fl.a1),
        f_amp0=_p64(fl.amp0),
        f_xi0=_p64(fl.xi0),
        f_w0=_p64(fl.w0),
        f_amp1=_p64(fl.amp1),
        f_xi1=_p64(fl.xi1),
        f_w1=_p64(fl.w1),
        f_shear_b=_p64(fl.shear_b),
        f_q0=_p64(fl.q0),
        f_wg=_p64(fl.wg),
        env_planes=_p32f(shards.envelopes.planes),
        adj_leaves=_p32i(shards.adj_leaves),
        l_enclosure=_p32f(lv.enclosure),
        l_bbox_lo=_p32f(lv.bbox_lo),
        l_bbox_hi=_p32f(lv.bbox_hi),
    )
    pinned.append(st)
    return st, tuple(pinned)


class V4NativeClassifier:
    """Pre-packed C99 V4 fracture tree handle avoiding per-block ctypes packing overhead."""

    __slots__ = ("_lib", "_params", "_pinned")

    def __init__(
        self,
        kin: ScrollKinematics,
        nodes: V4TreeNodes,
        buckets: V4BucketGrid,
    ) -> None:
        from dataclasses import replace

        from vesuvius_ct_synth.scroll.v4_spec import empty_v4_shards_stack

        is_pan = kin.recipe.family is MorphologyFamily.PANCAKE
        stub_v4 = replace(
            empty_v4_shards_stack(kin.recipe.seed, is_pan),
            enabled=True,
            nodes=nodes,
            buckets=buckets,
        )
        kin_stub = replace(kin, v4_shards=stub_v4)
        self._lib = _load_scroll_eval_lib()
        self._params, self._pinned = _pack_kinematics_params(kin_stub, None, None)

    def classify(
        self,
        x_um: NDArray[np.float64],
        y_um: NDArray[np.float64],
        z_um: NDArray[np.float64],
    ) -> NDArray[np.int32]:
        """Classify arbitrary world points ``(x, y, z)`` into fracture tree leaf IDs."""
        xc = np.ascontiguousarray(x_um.ravel(), dtype=np.float64)
        yc = np.ascontiguousarray(y_um.ravel(), dtype=np.float64)
        zc = np.ascontiguousarray(z_um.ravel(), dtype=np.float64)
        n_pts = int(xc.size)
        out = np.empty(n_pts, dtype=np.int32)
        if n_pts == 0:
            return out
        self._lib.v4_classify_points_c(
            ctypes.byref(self._params),
            ctypes.c_int64(n_pts),
            _dp(xc),
            _dp(yc),
            _dp(zc),
            _i32p(out),
        )
        return out


def v4_classify_points_native(
    kin: ScrollKinematics,
    nodes: V4TreeNodes,
    buckets: V4BucketGrid,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
) -> NDArray[np.int32]:
    """One-shot C99 batch tree classifier."""
    return V4NativeClassifier(kin, nodes, buckets).classify(x_um, y_um, z_um)


def _pack_params(
    scroll: ProceduralScroll,
    profile: ScanProfile,
    kernels: KernelTables,
) -> tuple[_ScrollParamsCStruct, tuple[_PinnedItem, ...]]:
    return _pack_kinematics_params(scroll.kinematics, profile, kernels)


def dilate_export_mask_native(
    *,
    seed: int,
    is_pancake: bool,
    z_lo_um: float,
    z_hi_um: float,
    x_half_um: float,
    r_max_um: float,
    rho_bar_um: float,
    r_close_um: float,
    cx_z_um: NDArray[np.float64],
    cy_z_um: NDArray[np.float64],
    mat_grid_u16: NDArray[np.uint16],
    n_threads: int = _MAX_C_THREADS,
) -> NDArray[np.uint16]:
    """Run exact 3D Euclidean ball closing + dilation on a material surface ``u16`` grid."""
    lib = _load_scroll_eval_lib()
    cx_c = np.ascontiguousarray(cx_z_um, dtype=np.float64)
    cy_c = np.ascontiguousarray(cy_z_um, dtype=np.float64)
    mt_c = np.ascontiguousarray(mat_grid_u16, dtype=np.uint16)
    dl_c = np.zeros_like(mt_c)
    n_u = int(mt_c.shape[1]) if is_pancake else int(mt_c.shape[0])
    n_z = int(mt_c.shape[2]) if is_pancake else int(mt_c.shape[1])
    lib.scroll_dilate_export_mask_u16(
        ctypes.c_int64(seed),
        ctypes.c_int32(1 if is_pancake else 0),
        ctypes.c_int32(n_u),
        ctypes.c_int32(n_z),
        ctypes.c_double(z_lo_um),
        ctypes.c_double(z_hi_um),
        ctypes.c_double(x_half_um),
        ctypes.c_double(r_max_um),
        ctypes.c_double(rho_bar_um),
        ctypes.c_double(r_close_um),
        _dp(cx_c),
        _dp(cy_c),
        _u16p(mt_c),
        ctypes.c_int32(min(_MAX_C_THREADS, max(1, n_threads))),
        _u16p(dl_c),
    )
    return dl_c


def build_export_mask_grid_native(
    kin: ScrollKinematics,
    *,
    rho_bar_um: float = 310.0,
    r_close_um: float | None = None,
    n_threads: int = _MAX_C_THREADS,
) -> ExportMaskGridOp:
    """Build exact 3D Euclidean ball-dilated D1 export mask grid on ``<= 2`` pthreads."""
    lib = _load_scroll_eval_lib()
    rec = kin.recipe
    is_pan = rec.family is MorphologyFamily.PANCAKE
    n_u = 256
    n_z = 256
    z_lo = 0.0
    z_hi = rec.lattice.height_um
    x_half = 31_000.0 if is_pan else 0.0
    r_max = 18_000.0 if is_pan else 36_000.0
    rc_use = (450.0 if is_pan else 1150.0) if r_close_um is None else r_close_um

    cx_z = np.zeros(n_z, dtype=np.float64)
    cy_z = np.zeros(n_z, dtype=np.float64)
    shape_g = (2, n_u, n_z) if is_pan else (n_u, n_z)
    mat_u16 = np.zeros(shape_g, dtype=np.uint16)
    dil_u16 = np.zeros(shape_g, dtype=np.uint16)

    params_c, _pinned = _pack_kinematics_params(kin, None, None)
    lib.scroll_build_export_mask_u16(
        ctypes.byref(params_c),
        ctypes.c_int32(n_u),
        ctypes.c_int32(n_z),
        ctypes.c_double(z_lo),
        ctypes.c_double(z_hi),
        ctypes.c_double(x_half),
        ctypes.c_double(r_max),
        ctypes.c_double(rho_bar_um),
        ctypes.c_double(rc_use),
        ctypes.c_int32(min(_MAX_C_THREADS, max(1, n_threads))),
        _dp(cx_z),
        _dp(cy_z),
        _u16p(mat_u16),
        _u16p(dil_u16),
    )
    return ExportMaskGridOp(
        enabled=True,
        is_pancake=is_pan,
        n_u=n_u,
        n_z=n_z,
        z_lo_um=z_lo,
        z_hi_um=z_hi,
        x_half_um=x_half,
        r_max_um=r_max,
        rho_bar_um=rho_bar_um,
        cx_z_um=cx_z,
        cy_z_um=cy_z,
        mat_grid_u16=mat_u16,
        dil_grid_u16=dil_u16,
    )


class NativeRibbonProber:
    """Pre-packed C99 ribbon build-time prober (1000x faster than Python decode/stratigraphy)."""

    __slots__ = ("_lib", "_params", "_pinned")

    def __init__(self, kin: ScrollKinematics) -> None:
        self._lib = _load_scroll_eval_lib()
        self._params, self._pinned = _pack_kinematics_params(kin, None, None)

    def probe(
        self,
        x_um: NDArray[np.float64],
        y_um: NDArray[np.float64],
        z_um: NDArray[np.float64],
    ) -> tuple[
        NDArray[np.int32],
        NDArray[np.int32],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        """Return ``(state_bits, k_own, vals[N,16], grad_lam[N,3])`` for world points."""
        xc = np.ascontiguousarray(x_um.ravel(), dtype=np.float64)
        yc = np.ascontiguousarray(y_um.ravel(), dtype=np.float64)
        zc = np.ascontiguousarray(z_um.ravel(), dtype=np.float64)
        n_pts = int(xc.size)
        state = np.empty(n_pts, dtype=np.int32)
        k_own = np.empty(n_pts, dtype=np.int32)
        vals = np.empty((n_pts, 16), dtype=np.float64)
        glam = np.empty((n_pts, 3), dtype=np.float64)
        if n_pts == 0:
            return state, k_own, vals, glam
        self._lib.scroll_probe_ribbon_pts_f64(
            ctypes.byref(self._params),
            ctypes.c_int64(n_pts),
            _dp(xc),
            _dp(yc),
            _dp(zc),
            _i32p(state),
            _i32p(k_own),
            _dp(vals),
            _dp(glam),
        )
        return state, k_own, vals, glam


def render_points_native_f64(
    scroll: ProceduralScroll,
    profile: ScanProfile,
    kernels: KernelTables,
    *,
    x_um: NDArray[np.float64],
    y_um: NDArray[np.float64],
    z_um: NDArray[np.float64],
    edge_xyz_um: tuple[float, float, float],
    include_cupping_rings: bool,
    include_micro_texture: bool,
    include_minerals: bool,
    use_system_marginal: bool,
    refine_boundaries: bool,
    n_threads: int = _MAX_C_THREADS,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate exact noise-free linear CT and export mask coverage via the C99 2-thread kernel."""
    lib = _load_scroll_eval_lib()
    xc = np.ascontiguousarray(x_um.ravel(), dtype=np.float64)
    yc = np.ascontiguousarray(y_um.ravel(), dtype=np.float64)
    zc = np.ascontiguousarray(z_um.ravel(), dtype=np.float64)
    n_pts = int(xc.size)
    out_y = np.empty(n_pts, dtype=np.float64)
    out_fm = np.empty(n_pts, dtype=np.float64)
    if n_pts == 0:
        return out_y, out_fm
    params_c, _pinned = _pack_params(scroll, profile, kernels)
    hx, hy, hz = edge_xyz_um
    lib.scroll_render_points_f64(
        ctypes.byref(params_c),
        ctypes.c_int64(n_pts),
        _dp(xc),
        _dp(yc),
        _dp(zc),
        ctypes.c_double(hx),
        ctypes.c_double(hy),
        ctypes.c_double(hz),
        ctypes.c_int32(1 if include_cupping_rings else 0),
        ctypes.c_int32(1 if include_micro_texture else 0),
        ctypes.c_int32(1 if include_minerals else 0),
        ctypes.c_int32(1 if use_system_marginal else 0),
        ctypes.c_int32(1 if refine_boundaries else 0),
        ctypes.c_int32(min(_MAX_C_THREADS, max(1, n_threads))),
        _dp(out_y),
        _dp(out_fm),
    )
    return out_y, out_fm
