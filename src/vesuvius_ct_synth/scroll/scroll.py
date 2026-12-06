"""Procedural whole-scroll container, serialization, and build-time geometric verification.

Wraps ``ScrollKinematics`` and ``StratigraphyEval`` in an immutable ``ScrollBlob`` and
``ProceduralScroll`` handle that:
- Builds either ``PHerc0814``-class multi-lobed cylinders or ``PHerc0009B``-class flattened
  pancakes in ``<= 60s`` and ``<= 96 MB`` resident memory on ``<= 2`` CPU threads.
- Verifies C6 round-trip accuracy (``<= 1e-9 um``), strict orientation preservation
  (``det J > 0``), exact topological ray winding count, ``+/-2%`` perimeter conservation,
  and ``W_k >= 2 t_min + g_min`` crowding clearance at build time.
- Serializes deterministically to compact bytes for ``ScrollDiskCache`` reuse.

File map:
- Blob & serialization: immutable ScrollBlob and compact lossless byte encoding.
- Build-time verification: round-trip, Jacobian, winding, and midsection silhouette checks.
- ProceduralScroll API: unified build, forward/inverse decoding, and serialization interface.
"""

from __future__ import annotations

import io
import json
import math
import time
from dataclasses import dataclass, replace
from typing import Final, TypeGuard

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.builder import build_scroll_kinematics
from vesuvius_ct_synth.scroll.destruction import (
    ABlockOp,
    BBlockOp,
    CrackZoneOp,
    CrumpleOp,
    ExportMaskGridOp,
    FBlockOp,
    FlapBlockOp,
    HBlockOp,
    KBlockOp,
    O1PrimeOp,
    OverlayBlock,
    PocketBlockOp,
    RBlockOp,
    SBlockOp,
    SourceEdgeKind,
    SourceEdgeRecord,
    StrippingOp,
    TStageOp,
    V2DestructionStack,
    empty_b_block,
    empty_crack_zones,
    empty_crumple,
    empty_export_mask,
    empty_flaps,
    empty_v2_stack,
)
from vesuvius_ct_synth.scroll.kinematics import (
    ArcLengthOp,
    CavityInclusionsOp,
    CenterlineOp,
    HullRemovalOp,
    InverseDecodeResult,
    RadialCrushOp,
    ScrollKinematics,
    ShearBandsOp,
    SpiralRefLaw,
    TransverseBreaksOp,
    TwistOp,
    forward_map_xyz,
    inverse_decode_xyz,
)
from vesuvius_ct_synth.scroll.spec import (
    MAX_BLOB_BYTES,
    MAX_BUILD_SECONDS,
    PERIMETER_REL_TOL,
    DeformationRung,
    GeometryVersion,
    MorphologyFamily,
    ScrollBuildReport,
    ScrollRecipe,
    family_to_scroll,
    scanner_lattice_for,
)
from vesuvius_ct_synth.scroll.stratigraphy import StratigraphyEval, evaluate_stratigraphy
from vesuvius_ct_synth.scroll.v4_spec import (
    V4ArrType,
    V4CollapseMode,
    V4ShardsStack,
    v4_shards_from_meta_and_npz,
    v4_shards_to_meta_and_arrays,
)
from vesuvius_ct_synth.scroll.v5_builders import (
    V5ArrType,
    v5_stack_from_meta_and_npz,
    v5_stack_to_meta_and_arrays,
)
from vesuvius_ct_synth.scroll.v5_folds import V5StackOp, empty_v5_stack

# === Blob & serialization ===

_TWO_PI: Final[float] = 2.0 * math.pi
_DECODE_CHUNK: Final[int] = 262_144
_ROUND_TRIP_TOL_UM: Final[float] = 1.0e-9
_BLOB_MAGIC_V1: Final[bytes] = b"KOBSCROLL01\x00"
_BLOB_MAGIC: Final[bytes] = b"KOBSCROLL02\x00"
_BLOB_MAGIC_V3: Final[bytes] = b"KOBSCROLL03\x00"
_BLOB_MAGIC_V4: Final[bytes] = b"KOBSCROLL04\x00"


def _is_str_obj_dict(val: object) -> TypeGuard[dict[str, object]]:
    if not isinstance(val, dict):
        return False
    raw_keys: list[object] = list(val)  # type: ignore[arg-type]
    return all(isinstance(k, str) for k in raw_keys)


def _as_float(mapping: dict[str, object], key: str) -> float:
    val = mapping[key]
    assert isinstance(val, (int, float)), f"Expected numeric {key}"
    return float(val)


def _as_int(mapping: dict[str, object], key: str) -> int:
    val = mapping[key]
    assert isinstance(val, int) and not isinstance(val, bool), f"Expected int {key}"
    return val


def _as_bool(mapping: dict[str, object], key: str) -> bool:
    val = mapping[key]
    assert isinstance(val, bool), f"Expected bool {key}"
    return val


def _as_str(mapping: dict[str, object], key: str) -> str:
    val = mapping[key]
    assert isinstance(val, str), f"Expected str {key}"
    return val


def _is_obj_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _as_float_tuple(mapping: dict[str, object], key: str) -> tuple[float, ...]:
    val = mapping[key]
    assert _is_obj_list(val), f"Expected list for {key}"
    out: list[float] = []
    for item in val:
        assert isinstance(item, (int, float))
        out.append(float(item))
    return tuple(out)


_V2Arr = (
    NDArray[np.float64]
    | NDArray[np.int32]
    | NDArray[np.uint64]
    | NDArray[np.uint16]
    | V4ArrType
    | V5ArrType
)


def _v2_meta_and_arrays(
    v2: V2DestructionStack,
) -> tuple[dict[str, object], dict[str, _V2Arr]]:
    """Pack ``V2DestructionStack`` scalars and flat arrays for deterministic ``KOBSCROLL02``."""
    v2_meta: dict[str, object] = {
        "c_mu_scale": v2.c_mu_scale,
        "o1p_enabled": v2.o1_prime.enabled,
        "o1p_r_max_um": v2.o1_prime.r_max_um,
        "o1p_height_um": v2.o1_prime.height_um,
        "t_enabled": v2.t_stage.enabled,
        "t_z_anchor_um": v2.t_stage.z_anchor_um,
        "t_n_turns": v2.t_stage.n_turns,
        "t_eps_tot": v2.t_stage.eps_tot,
        "s_height_um": v2.s_block.height_um,
        "r_height_um": v2.r_block.height_um,
        "strip_enabled": v2.stripping.enabled,
        "strip_height_um": v2.stripping.height_um,
        "breccia_enabled": v2.overlays.breccia_enabled,
        "rind_enabled": v2.overlays.rind_enabled,
        "rind_gap_um": v2.overlays.rind_gap_um,
        "rind_thick_um": v2.overlays.rind_thick_um,
        "rind_mu": v2.overlays.rind_mu,
        "v3_cr_enabled": v2.crumple.enabled,
        "v3_cr_h_bar": v2.crumple.h_bar,
        "v3_cr_amp_b": v2.crumple.amp_b,
        "v3_cr_lam_lo": v2.crumple.lam_lo_um,
        "v3_cr_lam_hi": v2.crumple.lam_hi_um,
        "v3_cr_b_ref": v2.crumple.b_ref,
        "v3_cr_p_nom": v2.crumple.p_nom_um,
        "v3_cr_theta": v2.crumple.calm_theta,
        "v3_cr_eps0": v2.crumple.eps0_strain,
        "v3_cr_h_bar_c": v2.crumple.h_bar_c,
        "v3_cr_amp_b_c": v2.crumple.amp_b_c,
        "v3_cr_lam_lo_c": v2.crumple.lam_lo_c_um,
        "v3_cr_lam_hi_c": v2.crumple.lam_hi_c_um,
        "v3_b_ref": v2.b_block.b_ref,
        "v3_b_pkt_b_ref": v2.b_block.pkt_b_ref,
        "v3_b_height_um": v2.b_block.height_um,
        "v3_em_enabled": v2.export_mask.enabled,
        "v3_em_is_pan": v2.export_mask.is_pancake,
        "v3_em_n_u": v2.export_mask.n_u,
        "v3_em_n_z": v2.export_mask.n_z,
        "v3_em_z_lo": v2.export_mask.z_lo_um,
        "v3_em_z_hi": v2.export_mask.z_hi_um,
        "v3_em_xh": v2.export_mask.x_half_um,
        "v3_em_rmax": v2.export_mask.r_max_um,
        "v3_em_rho": v2.export_mask.rho_bar_um,
        "source_edges": [
            [
                e.piece_a, e.edge_a, e.piece_b, e.edge_b, e.wrap_id,
                e.u_lo_um, e.u_hi_um, e.v_lo_um, e.v_hi_um, int(e.relation),
            ]
            for e in v2.source_edges
        ],
    }
    arrs: dict[str, _V2Arr] = {
        "v2_o1p_c": v2.o1_prime.coeffs,
        "v2_t_vlo": v2.t_stage.v_lo_grid,
        "v2_t_vhi": v2.t_stage.v_hi_grid,
        "v2_s_kind": v2.s_block.kind,
        "v2_s_ke": v2.s_block.k_e,
        "v2_s_pe": v2.s_block.phi_e,
        "v2_s_ze": v2.s_block.z_e,
        "v2_s_dp": v2.s_block.dphi_e,
        "v2_s_dz": v2.s_block.dz_e,
        "v2_s_amp": v2.s_block.amp,
        "v2_s_nk": v2.s_block.n_knots,
        "v2_s_kx": v2.s_block.kx,
        "v2_s_dl": v2.s_block.dl,
        "v2_s_dr": v2.s_block.dr,
        "v2_s_kl": v2.s_block.kink_lambda_um,
        "v2_s_ka": v2.s_block.kink_angle_rad,
        "v2_s_kp": v2.s_block.kink_phase_rad,
        "v2_s_pm": v2.s_block.p_e_um,
        "v2_s_cf": v2.s_block.cavern_fill_kind,
        "v2_s_bo": v2.s_block.bucket_offsets,
        "v2_s_bi": v2.s_block.bucket_ids,
        "v2_h_ax": v2.h_block.axis,
        "v2_h_lh": v2.h_block.lam_h,
        "v2_h_ph": v2.h_block.phi_h,
        "v2_h_zh": v2.h_block.z_h,
        "v2_h_rh": v2.h_block.r_h_um,
        "v2_h_hl": v2.h_block.half_lam,
        "v2_h_rl": v2.h_block.ramp_lam,
        "v2_h_hy": v2.h_block.half_y_um,
        "v2_h_ry": v2.h_block.ramp_y_um,
        "v2_h_ho": v2.h_block.half_other,
        "v2_h_aa": v2.h_block.amp_a_lam,
        "v2_h_gb": v2.h_block.gamma_b,
        "v2_h_pm": v2.h_block.p_h_um,
        "v2_a_or": v2.a_block.origin_xyz,
        "v2_a_dr": v2.a_block.dir_xyz,
        "v2_a_t1": v2.a_block.t1_xyz,
        "v2_a_t2": v2.a_block.t2_xyz,
        "v2_a_dd": v2.a_block.depth_d_um,
        "v2_a_rl": v2.a_block.reach_l_um,
        "v2_a_w1": v2.a_block.half_w1_um,
        "v2_a_w2": v2.a_block.half_w2_um,
        "v2_a_cr": v2.a_block.corner_r_um,
        "v2_k_or": v2.k_block.origin_xyz,
        "v2_k_nh": v2.k_block.n_hat,
        "v2_k_dh": v2.k_block.d_hat,
        "v2_k_th": v2.k_block.t_hat,
        "v2_k_ss": v2.k_block.slip_s_um,
        "v2_k_bw": v2.k_block.band_w_um,
        "v2_k_cc": v2.k_block.corner_c,
        "v2_k_tc": v2.k_block.t_center_um,
        "v2_k_ht": v2.k_block.half_t_um,
        "v2_k_tt": v2.k_block.taper_t_um,
        "v2_k_dr": v2.k_block.delta_rad,
        "v2_r_ax": v2.r_block.axis,
        "v2_r_ct": v2.r_block.center_xyz,
        "v2_r_ir": v2.r_block.inv_r2,
        "v2_r_il": v2.r_block.inv_l2,
        "v2_r_is": v2.r_block.inv_shell,
        "v2_r_b0": v2.r_block.b0,
        "v2_r_zm": v2.r_block.z_bin_mask,
        "v2_f_or": v2.f_block.origin_xyz,
        "v2_f_sh": v2.f_block.s_hat,
        "v2_f_eh": v2.f_block.e_hat,
        "v2_f_nh": v2.f_block.n_hat,
        "v2_f_s0": v2.f_block.slip_s0_um,
        "v2_f_as": v2.f_block.half_as_um,
        "v2_f_ae": v2.f_block.half_ae_um,
        "v2_f_ld": v2.f_block.drag_ld_um,
        "v2_f_g0": v2.f_block.gap_g0_um,
        "v2_f_oh": v2.f_block.open_h_um,
        "v2_f_sc": v2.f_block.step_c_um,
        "v2_f_sw": v2.f_block.step_w_um,
        "v2_f_st": v2.f_block.step_h_um,
        "v2_f_k2": v2.f_block.curve_k2,
        "v2_f_fm": v2.f_block.family,
        "v2_f_ra": v2.f_block.ripple_amp_um,
        "v2_f_rk": v2.f_block.ripple_k_um_inv,
        "v2_f_rp": v2.f_block.ripple_phase,
        "v2_sp_q": v2.stripping.q_strip_grid,
        "v2_sp_r": v2.stripping.r_core_grid,
        "v2_sp_k0": v2.stripping.tear_k0,
        "v2_sp_k1": v2.stripping.tear_k1,
        "v2_sp_u0": v2.stripping.tear_u0_um,
        "v2_sp_p0": v2.stripping.tear_phi0_rad,
        "v2_sp_st": v2.stripping.tear_stagger_um,
        "v2_sp_zl": v2.stripping.tear_z_lo_um,
        "v2_sp_zh": v2.stripping.tear_z_hi_um,
        "v2_sp_kb": v2.stripping.tear_keep_below,
        "v2_sp_jt": v2.stripping.tear_jitter_um,
        "v2_pk_kd": v2.pockets.kind,
        "v2_pk_or": v2.pockets.origin_xyz,
        "v2_pk_eh": v2.pockets.e_hat,
        "v2_pk_th": v2.pockets.t_hat,
        "v2_pk_si": v2.pockets.s_in_um,
        "v2_pk_so": v2.pockets.s_out_um,
        "v2_pk_ht": v2.pockets.half_t_um,
        "v2_pk_zl": v2.pockets.z_lo_um,
        "v2_pk_zh": v2.pockets.z_hi_um,
        "v2_pk_zf": v2.pockets.z_floor_um,
        "v2_pk_sw": v2.pockets.s_wall_um,
        "v2_pk_tr": v2.pockets.tan_repose,
        "v2_pk_am": v2.pockets.ash_mu_scale,
        "v2_ov_tc": v2.overlays.tongue_cav_id,
        "v2_ov_tw": v2.overlays.tongue_wrap_id,
        "v2_ov_ti": v2.overlays.tongue_is_web,
        "v2_ov_tn": v2.overlays.tongue_n_arcs,
        "v2_ov_tu": v2.overlays.tongue_u_root,
        "v2_ov_zl": v2.overlays.tongue_z_lo,
        "v2_ov_zh": v2.overlays.tongue_z_hi,
        "v2_ov_tt": v2.overlays.tongue_thick_um,
        "v2_ov_ax": v2.overlays.arc_cx,
        "v2_ov_ay": v2.overlays.arc_cy,
        "v2_ov_ar": v2.overlays.arc_r,
        "v2_ov_a0": v2.overlays.arc_th0,
        "v2_ov_ad": v2.overlays.arc_dth,
        "v2_ov_as": v2.overlays.arc_s0,
        "v2_ov_fc": v2.overlays.flake_cav_id,
        "v2_ov_fw": v2.overlays.flake_src_wrap,
        "v2_ov_fx": v2.overlays.flake_center_xyz,
        "v2_ov_fr": v2.overlays.flake_rot_t,
        "v2_ov_fa": v2.overlays.flake_half_ab_um,
        "v2_ov_ft": v2.overlays.flake_thick_um,
        "v2_ov_fk": v2.overlays.flake_curv_ab,
        "v2_ov_fu": v2.overlays.flake_u0_v0,
        "v3_cr_md": v2.crumple.calm_modes,
        "v3_b_ke": v2.b_block.k_e,
        "v3_b_pe": v2.b_block.phi_e,
        "v3_b_ze": v2.b_block.z_e,
        "v3_b_dp": v2.b_block.dphi_e,
        "v3_b_dz": v2.b_block.dz_e,
        "v3_b_hh": v2.b_block.half_h,
        "v3_b_rr": v2.b_block.ramp_r,
        "v3_b_aa": v2.b_block.amp_a,
        "v3_b_le": v2.b_block.lam_e_um,
        "v3_b_ps": v2.b_block.psi_e_rad,
        "v3_b_t0": v2.b_block.tau0_e,
        "v3_b_pm": v2.b_block.p_e_um,
        "v3_b_re": v2.b_block.r_e_um,
        "v3_b_po": v2.b_block.pkt_off,
        "v3_b_io": v2.b_block.iface_off,
        "v3_b_ik": v2.b_block.iface_k_rel,
        "v3_b_iq": v2.b_block.iface_q_jump,
        "v3_b_ic": v2.b_block.iface_conn,
        "v3_b_pa": v2.b_block.pkt_amp_b,
        "v3_b_pp": v2.b_block.pkt_psi,
        "v3_b_pl": v2.b_block.pkt_lam_um,
        "v3_b_p2": v2.b_block.pkt_lam2_um,
        "v3_b_pt": v2.b_block.pkt_tau0,
        "v3_b_t2": v2.b_block.pkt_tau02,
        "v3_b_bo": v2.b_block.bucket_offsets,
        "v3_b_bi": v2.b_block.bucket_ids,
        "v3_cz_or": v2.crack_zones.origin_xyz,
        "v3_cz_nh": v2.crack_zones.n_hat,
        "v3_cz_sh": v2.crack_zones.s_hat,
        "v3_cz_eh": v2.crack_zones.e_hat,
        "v3_cz_as": v2.crack_zones.half_as_um,
        "v3_cz_ae": v2.crack_zones.half_ae_um,
        "v3_cz_bw": v2.crack_zones.band_w_um,
        "v3_cz_ap": v2.crack_zones.aperture_um,
        "v3_cz_fp": v2.crack_zones.fill_prob,
        "v3_cz_am": v2.crack_zones.fbm_amp_um,
        "v3_em_cx": v2.export_mask.cx_z_um,
        "v3_em_cy": v2.export_mask.cy_z_um,
        "v3_em_mt": v2.export_mask.mat_grid_u16,
        "v3_em_dl": v2.export_mask.dil_grid_u16,
        "v3_fl_or": v2.flaps.origin_xyz,
        "v3_fl_rt": v2.flaps.rot_t,
        "v3_fl_hb": v2.flaps.half_ab_um,
        "v3_fl_th": v2.flaps.thick_um,
        "v3_fl_sw": v2.flaps.src_wrap,
        "v3_fl_uv": v2.flaps.u0_v0,
    }
    return v2_meta, arrs


def _v2_from_meta_and_npz(
    v2_raw: dict[str, object],
    zf: np.lib.npyio.NpzFile,
) -> V2DestructionStack:
    """Reconstruct ``V2DestructionStack`` losslessly from ``KOBSCROLL02`` metadata and npz."""
    f64, i32, u64 = np.float64, np.int32, np.uint64
    edges_raw = v2_raw["source_edges"]
    assert _is_obj_list(edges_raw)
    edges: list[SourceEdgeRecord] = []
    for row in edges_raw:
        assert _is_obj_list(row) and len(row) == 10
        assert all(isinstance(x, (int, float)) for x in row)
        r_nums = [float(x) for x in row if isinstance(x, (int, float))]
        edges.append(
            SourceEdgeRecord(
                piece_a=int(r_nums[0]),
                edge_a=int(r_nums[1]),
                piece_b=int(r_nums[2]),
                edge_b=int(r_nums[3]),
                wrap_id=int(r_nums[4]),
                u_lo_um=r_nums[5],
                u_hi_um=r_nums[6],
                v_lo_um=r_nums[7],
                v_hi_um=r_nums[8],
                relation=SourceEdgeKind(int(r_nums[9])),
            )
        )
    return V2DestructionStack(
        c_mu_scale=_as_float(v2_raw, "c_mu_scale"),
        o1_prime=O1PrimeOp(
            enabled=_as_bool(v2_raw, "o1p_enabled"),
            coeffs=np.asarray(zf["v2_o1p_c"], dtype=f64),
            r_max_um=_as_float(v2_raw, "o1p_r_max_um"),
            height_um=_as_float(v2_raw, "o1p_height_um"),
        ),
        t_stage=TStageOp(
            enabled=_as_bool(v2_raw, "t_enabled"),
            z_anchor_um=_as_float(v2_raw, "t_z_anchor_um"),
            v_lo_grid=np.asarray(zf["v2_t_vlo"], dtype=f64),
            v_hi_grid=np.asarray(zf["v2_t_vhi"], dtype=f64),
            n_turns=_as_float(v2_raw, "t_n_turns"),
            eps_tot=_as_float(v2_raw, "t_eps_tot"),
        ),
        s_block=SBlockOp(
            kind=np.asarray(zf["v2_s_kind"], dtype=i32),
            k_e=np.asarray(zf["v2_s_ke"], dtype=i32),
            phi_e=np.asarray(zf["v2_s_pe"], dtype=f64),
            z_e=np.asarray(zf["v2_s_ze"], dtype=f64),
            dphi_e=np.asarray(zf["v2_s_dp"], dtype=f64),
            dz_e=np.asarray(zf["v2_s_dz"], dtype=f64),
            amp=np.asarray(zf["v2_s_amp"], dtype=f64),
            n_knots=np.asarray(zf["v2_s_nk"], dtype=i32),
            kx=np.asarray(zf["v2_s_kx"], dtype=f64),
            dl=np.asarray(zf["v2_s_dl"], dtype=f64),
            dr=np.asarray(zf["v2_s_dr"], dtype=f64),
            kink_lambda_um=np.asarray(zf["v2_s_kl"], dtype=f64),
            kink_angle_rad=np.asarray(zf["v2_s_ka"], dtype=f64),
            kink_phase_rad=np.asarray(zf["v2_s_kp"], dtype=f64),
            p_e_um=np.asarray(zf["v2_s_pm"], dtype=f64),
            cavern_fill_kind=np.asarray(zf["v2_s_cf"], dtype=i32),
            bucket_offsets=np.asarray(zf["v2_s_bo"], dtype=i32),
            bucket_ids=np.asarray(zf["v2_s_bi"], dtype=i32),
            height_um=_as_float(v2_raw, "s_height_um"),
        ),
        h_block=HBlockOp(
            axis=np.asarray(zf["v2_h_ax"], dtype=i32),
            lam_h=np.asarray(zf["v2_h_lh"], dtype=f64),
            phi_h=np.asarray(zf["v2_h_ph"], dtype=f64),
            z_h=np.asarray(zf["v2_h_zh"], dtype=f64),
            r_h_um=np.asarray(zf["v2_h_rh"], dtype=f64),
            half_lam=np.asarray(zf["v2_h_hl"], dtype=f64),
            ramp_lam=np.asarray(zf["v2_h_rl"], dtype=f64),
            half_y_um=np.asarray(zf["v2_h_hy"], dtype=f64),
            ramp_y_um=np.asarray(zf["v2_h_ry"], dtype=f64),
            half_other=np.asarray(zf["v2_h_ho"], dtype=f64),
            amp_a_lam=np.asarray(zf["v2_h_aa"], dtype=f64),
            gamma_b=np.asarray(zf["v2_h_gb"], dtype=f64),
            p_h_um=np.asarray(zf["v2_h_pm"], dtype=f64),
        ),
        a_block=ABlockOp(
            origin_xyz=np.asarray(zf["v2_a_or"], dtype=f64),
            dir_xyz=np.asarray(zf["v2_a_dr"], dtype=f64),
            t1_xyz=np.asarray(zf["v2_a_t1"], dtype=f64),
            t2_xyz=np.asarray(zf["v2_a_t2"], dtype=f64),
            depth_d_um=np.asarray(zf["v2_a_dd"], dtype=f64),
            reach_l_um=np.asarray(zf["v2_a_rl"], dtype=f64),
            half_w1_um=np.asarray(zf["v2_a_w1"], dtype=f64),
            half_w2_um=np.asarray(zf["v2_a_w2"], dtype=f64),
            corner_r_um=np.asarray(zf["v2_a_cr"], dtype=f64),
        ),
        k_block=KBlockOp(
            origin_xyz=np.asarray(zf["v2_k_or"], dtype=f64),
            n_hat=np.asarray(zf["v2_k_nh"], dtype=f64),
            d_hat=np.asarray(zf["v2_k_dh"], dtype=f64),
            t_hat=np.asarray(zf["v2_k_th"], dtype=f64),
            slip_s_um=np.asarray(zf["v2_k_ss"], dtype=f64),
            band_w_um=np.asarray(zf["v2_k_bw"], dtype=f64),
            corner_c=np.asarray(zf["v2_k_cc"], dtype=f64),
            t_center_um=np.asarray(zf["v2_k_tc"], dtype=f64),
            half_t_um=np.asarray(zf["v2_k_ht"], dtype=f64),
            taper_t_um=np.asarray(zf["v2_k_tt"], dtype=f64),
            delta_rad=np.asarray(zf["v2_k_dr"], dtype=f64),
        ),
        r_block=RBlockOp(
            axis=np.asarray(zf["v2_r_ax"], dtype=i32),
            center_xyz=np.asarray(zf["v2_r_ct"], dtype=f64),
            inv_r2=np.asarray(zf["v2_r_ir"], dtype=f64),
            inv_l2=np.asarray(zf["v2_r_il"], dtype=f64),
            inv_shell=np.asarray(zf["v2_r_is"], dtype=f64),
            b0=np.asarray(zf["v2_r_b0"], dtype=f64),
            z_bin_mask=np.asarray(zf["v2_r_zm"], dtype=u64),
            height_um=_as_float(v2_raw, "r_height_um"),
        ),
        f_block=FBlockOp(
            origin_xyz=np.asarray(zf["v2_f_or"], dtype=f64),
            s_hat=np.asarray(zf["v2_f_sh"], dtype=f64),
            e_hat=np.asarray(zf["v2_f_eh"], dtype=f64),
            n_hat=np.asarray(zf["v2_f_nh"], dtype=f64),
            slip_s0_um=np.asarray(zf["v2_f_s0"], dtype=f64),
            half_as_um=np.asarray(zf["v2_f_as"], dtype=f64),
            half_ae_um=np.asarray(zf["v2_f_ae"], dtype=f64),
            drag_ld_um=np.asarray(zf["v2_f_ld"], dtype=f64),
            gap_g0_um=np.asarray(zf["v2_f_g0"], dtype=f64),
            open_h_um=np.asarray(zf["v2_f_oh"], dtype=f64),
            step_c_um=np.asarray(zf["v2_f_sc"], dtype=f64),
            step_w_um=np.asarray(zf["v2_f_sw"], dtype=f64),
            step_h_um=np.asarray(zf["v2_f_st"], dtype=f64),
            curve_k2=np.asarray(zf["v2_f_k2"], dtype=f64),
            family=np.asarray(zf["v2_f_fm"], dtype=i32),
            ripple_amp_um=np.asarray(zf["v2_f_ra"], dtype=f64),
            ripple_k_um_inv=np.asarray(zf["v2_f_rk"], dtype=f64),
            ripple_phase=np.asarray(zf["v2_f_rp"], dtype=f64),
        ),
        stripping=StrippingOp(
            enabled=_as_bool(v2_raw, "strip_enabled"),
            q_strip_grid=np.asarray(zf["v2_sp_q"], dtype=f64),
            r_core_grid=np.asarray(zf["v2_sp_r"], dtype=f64),
            height_um=_as_float(v2_raw, "strip_height_um"),
            tear_k0=np.asarray(zf["v2_sp_k0"], dtype=i32),
            tear_k1=np.asarray(zf["v2_sp_k1"], dtype=i32),
            tear_u0_um=np.asarray(zf["v2_sp_u0"], dtype=f64),
            tear_phi0_rad=(
                np.asarray(zf["v2_sp_p0"], dtype=f64)
                if "v2_sp_p0" in zf.files
                else np.zeros_like(np.asarray(zf["v2_sp_u0"], dtype=f64))
            ),
            tear_stagger_um=np.asarray(zf["v2_sp_st"], dtype=f64),
            tear_z_lo_um=np.asarray(zf["v2_sp_zl"], dtype=f64),
            tear_z_hi_um=np.asarray(zf["v2_sp_zh"], dtype=f64),
            tear_keep_below=np.asarray(zf["v2_sp_kb"], dtype=i32),
            tear_jitter_um=np.asarray(zf["v2_sp_jt"], dtype=f64),
        ),
        pockets=PocketBlockOp(
            kind=np.asarray(zf["v2_pk_kd"], dtype=i32),
            origin_xyz=np.asarray(zf["v2_pk_or"], dtype=f64),
            e_hat=np.asarray(zf["v2_pk_eh"], dtype=f64),
            t_hat=np.asarray(zf["v2_pk_th"], dtype=f64),
            s_in_um=np.asarray(zf["v2_pk_si"], dtype=f64),
            s_out_um=np.asarray(zf["v2_pk_so"], dtype=f64),
            half_t_um=np.asarray(zf["v2_pk_ht"], dtype=f64),
            z_lo_um=np.asarray(zf["v2_pk_zl"], dtype=f64),
            z_hi_um=np.asarray(zf["v2_pk_zh"], dtype=f64),
            z_floor_um=np.asarray(zf["v2_pk_zf"], dtype=f64),
            s_wall_um=np.asarray(zf["v2_pk_sw"], dtype=f64),
            tan_repose=np.asarray(zf["v2_pk_tr"], dtype=f64),
            ash_mu_scale=np.asarray(zf["v2_pk_am"], dtype=f64),
        ),
        overlays=OverlayBlock(
            tongue_cav_id=np.asarray(zf["v2_ov_tc"], dtype=i32),
            tongue_wrap_id=np.asarray(zf["v2_ov_tw"], dtype=i32),
            tongue_is_web=np.asarray(zf["v2_ov_ti"], dtype=i32),
            tongue_n_arcs=np.asarray(zf["v2_ov_tn"], dtype=i32),
            tongue_u_root=np.asarray(zf["v2_ov_tu"], dtype=f64),
            tongue_z_lo=np.asarray(zf["v2_ov_zl"], dtype=f64),
            tongue_z_hi=np.asarray(zf["v2_ov_zh"], dtype=f64),
            tongue_thick_um=np.asarray(zf["v2_ov_tt"], dtype=f64),
            arc_cx=np.asarray(zf["v2_ov_ax"], dtype=f64),
            arc_cy=np.asarray(zf["v2_ov_ay"], dtype=f64),
            arc_r=np.asarray(zf["v2_ov_ar"], dtype=f64),
            arc_th0=np.asarray(zf["v2_ov_a0"], dtype=f64),
            arc_dth=np.asarray(zf["v2_ov_ad"], dtype=f64),
            arc_s0=np.asarray(zf["v2_ov_as"], dtype=f64),
            flake_cav_id=np.asarray(zf["v2_ov_fc"], dtype=i32),
            flake_src_wrap=np.asarray(zf["v2_ov_fw"], dtype=i32),
            flake_center_xyz=np.asarray(zf["v2_ov_fx"], dtype=f64),
            flake_rot_t=np.asarray(zf["v2_ov_fr"], dtype=f64),
            flake_half_ab_um=np.asarray(zf["v2_ov_fa"], dtype=f64),
            flake_thick_um=np.asarray(zf["v2_ov_ft"], dtype=f64),
            flake_curv_ab=np.asarray(zf["v2_ov_fk"], dtype=f64),
            flake_u0_v0=np.asarray(zf["v2_ov_fu"], dtype=f64),
            breccia_enabled=_as_bool(v2_raw, "breccia_enabled"),
            rind_enabled=_as_bool(v2_raw, "rind_enabled"),
            rind_gap_um=_as_float(v2_raw, "rind_gap_um"),
            rind_thick_um=_as_float(v2_raw, "rind_thick_um"),
            rind_mu=_as_float(v2_raw, "rind_mu"),
        ),
        source_edges=tuple(edges),
        crumple=(
            CrumpleOp(
                enabled=_as_bool(v2_raw, "v3_cr_enabled"),
                h_bar=_as_float(v2_raw, "v3_cr_h_bar"),
                amp_b=_as_float(v2_raw, "v3_cr_amp_b"),
                lam_lo_um=_as_float(v2_raw, "v3_cr_lam_lo"),
                lam_hi_um=_as_float(v2_raw, "v3_cr_lam_hi"),
                b_ref=_as_float(v2_raw, "v3_cr_b_ref"),
                p_nom_um=_as_float(v2_raw, "v3_cr_p_nom"),
                calm_theta=_as_float(v2_raw, "v3_cr_theta"),
                calm_modes=np.asarray(zf["v3_cr_md"], dtype=f64),
                eps0_strain=_as_float(v2_raw, "v3_cr_eps0"),
                h_bar_c=_as_float(v2_raw, "v3_cr_h_bar_c") if "v3_cr_h_bar_c" in v2_raw else 7.5,
                amp_b_c=_as_float(v2_raw, "v3_cr_amp_b_c") if "v3_cr_amp_b_c" in v2_raw else 0.0,
                lam_lo_c_um=(
                    _as_float(v2_raw, "v3_cr_lam_lo_c") if "v3_cr_lam_lo_c" in v2_raw else 1400.0
                ),
                lam_hi_c_um=(
                    _as_float(v2_raw, "v3_cr_lam_hi_c") if "v3_cr_lam_hi_c" in v2_raw else 3200.0
                ),
            )
            if "v3_cr_enabled" in v2_raw
            else empty_crumple()
        ),
        b_block=(
            BBlockOp(
                k_e=np.asarray(zf["v3_b_ke"], dtype=i32),
                phi_e=np.asarray(zf["v3_b_pe"], dtype=f64),
                z_e=np.asarray(zf["v3_b_ze"], dtype=f64),
                dphi_e=np.asarray(zf["v3_b_dp"], dtype=f64),
                dz_e=np.asarray(zf["v3_b_dz"], dtype=f64),
                half_h=np.asarray(zf["v3_b_hh"], dtype=f64),
                ramp_r=np.asarray(zf["v3_b_rr"], dtype=f64),
                amp_a=np.asarray(zf["v3_b_aa"], dtype=f64),
                lam_e_um=np.asarray(zf["v3_b_le"], dtype=f64),
                psi_e_rad=np.asarray(zf["v3_b_ps"], dtype=f64),
                tau0_e=np.asarray(zf["v3_b_t0"], dtype=f64),
                p_e_um=np.asarray(zf["v3_b_pm"], dtype=f64),
                r_e_um=np.asarray(zf["v3_b_re"], dtype=f64),
                b_ref=_as_float(v2_raw, "v3_b_ref"),
                pkt_b_ref=_as_float(v2_raw, "v3_b_pkt_b_ref"),
                pkt_off=np.asarray(zf["v3_b_po"], dtype=i32),
                iface_off=np.asarray(zf["v3_b_io"], dtype=i32),
                iface_k_rel=np.asarray(zf["v3_b_ik"], dtype=i32),
                iface_q_jump=np.asarray(zf["v3_b_iq"], dtype=f64),
                iface_conn=np.asarray(zf["v3_b_ic"], dtype=i32),
                pkt_amp_b=np.asarray(zf["v3_b_pa"], dtype=f64),
                pkt_psi=np.asarray(zf["v3_b_pp"], dtype=f64),
                pkt_lam_um=np.asarray(zf["v3_b_pl"], dtype=f64),
                pkt_lam2_um=np.asarray(zf["v3_b_p2"], dtype=f64),
                pkt_tau0=np.asarray(zf["v3_b_pt"], dtype=f64),
                pkt_tau02=np.asarray(zf["v3_b_t2"], dtype=f64),
                bucket_offsets=np.asarray(zf["v3_b_bo"], dtype=i32),
                bucket_ids=np.asarray(zf["v3_b_bi"], dtype=i32),
                height_um=_as_float(v2_raw, "v3_b_height_um"),
            )
            if "v3_b_ref" in v2_raw
            else empty_b_block(height_um=_as_float(v2_raw, "s_height_um"))
        ),
        crack_zones=(
            CrackZoneOp(
                origin_xyz=np.asarray(zf["v3_cz_or"], dtype=f64),
                n_hat=np.asarray(zf["v3_cz_nh"], dtype=f64),
                s_hat=np.asarray(zf["v3_cz_sh"], dtype=f64),
                e_hat=np.asarray(zf["v3_cz_eh"], dtype=f64),
                half_as_um=np.asarray(zf["v3_cz_as"], dtype=f64),
                half_ae_um=np.asarray(zf["v3_cz_ae"], dtype=f64),
                band_w_um=np.asarray(zf["v3_cz_bw"], dtype=f64),
                aperture_um=np.asarray(zf["v3_cz_ap"], dtype=f64),
                fill_prob=np.asarray(zf["v3_cz_fp"], dtype=f64),
                fbm_amp_um=np.asarray(zf["v3_cz_am"], dtype=f64),
            )
            if "v3_cz_or" in zf.files
            else empty_crack_zones()
        ),
        export_mask=(
            ExportMaskGridOp(
                enabled=_as_bool(v2_raw, "v3_em_enabled"),
                is_pancake=_as_bool(v2_raw, "v3_em_is_pan"),
                n_u=_as_int(v2_raw, "v3_em_n_u"),
                n_z=_as_int(v2_raw, "v3_em_n_z"),
                z_lo_um=_as_float(v2_raw, "v3_em_z_lo"),
                z_hi_um=_as_float(v2_raw, "v3_em_z_hi"),
                x_half_um=_as_float(v2_raw, "v3_em_xh"),
                r_max_um=_as_float(v2_raw, "v3_em_rmax"),
                rho_bar_um=_as_float(v2_raw, "v3_em_rho"),
                cx_z_um=np.asarray(zf["v3_em_cx"], dtype=f64),
                cy_z_um=np.asarray(zf["v3_em_cy"], dtype=f64),
                mat_grid_u16=np.asarray(zf["v3_em_mt"], dtype=np.uint16),
                dil_grid_u16=np.asarray(zf["v3_em_dl"], dtype=np.uint16),
            )
            if "v3_em_enabled" in v2_raw and "v3_em_mt" in zf.files
            else empty_export_mask()
        ),
        flaps=(
            FlapBlockOp(
                origin_xyz=np.asarray(zf["v3_fl_or"], dtype=f64),
                rot_t=np.asarray(zf["v3_fl_rt"], dtype=f64),
                half_ab_um=np.asarray(zf["v3_fl_hb"], dtype=f64),
                thick_um=np.asarray(zf["v3_fl_th"], dtype=f64),
                src_wrap=np.asarray(zf["v3_fl_sw"], dtype=i32),
                u0_v0=np.asarray(zf["v3_fl_uv"], dtype=f64),
            )
            if "v3_fl_or" in zf.files
            else empty_flaps()
        ),
    )


@dataclass(frozen=True, slots=True)
class ScrollBlob:
    """Immutable solved state for one procedural whole scroll (``<= 96 MB``)."""

    recipe: ScrollRecipe
    kinematics: ScrollKinematics
    report: ScrollBuildReport

    def nbytes(self) -> int:
        """Exact resident array bytes for this scroll blob."""
        return self.kinematics.nbytes()

    def to_bytes(self) -> bytes:
        """Serialize the solved ``ScrollBlob`` deterministically for disk caching."""
        kin = self.kinematics
        rec = self.recipe
        rep = self.report
        meta: dict[str, object] = {
            "recipe": {
                "seed": rec.seed,
                "family": rec.family.value,
                "n_turns": rec.n_turns,
                "r_outer_um": rec.r_outer_um,
                "crush_aspect_ratio": rec.crush_aspect_ratio,
                "lobe_amplitude": rec.lobe_amplitude,
                "axis_snake_mm": rec.axis_snake_mm,
                "shear_fold_amp_mm": rec.shear_fold_amp_mm,
                "r_inner_um": rec.r_inner_um,
                "active_z_lo_um": rec.active_z_lo_um,
                "active_z_hi_um": rec.active_z_hi_um,
                "ply_t0_um": rec.ply_t0_um,
                "ply_t_min_um": rec.ply_t_min_um,
                "gap_min_um": rec.gap_min_um,
                "air_collar_um": rec.air_collar_um,
                "kollesis_period_um": rec.kollesis_period_um,
                "kollesis_width_um": rec.kollesis_width_um,
                "enable_perimeter_rule": rec.enable_perimeter_rule,
                "enable_export_mask": rec.enable_export_mask,
                "deformation_rung": rec.deformation_rung.value,
            },
            "scalars": {
                "pitch_grad": kin.spiral.pitch_grad,
                "arc_theta_max": kin.spiral.arc_theta_max,
                "o1_cos": list(kin.o1_arc.cos_coeffs),
                "o1_sin": list(kin.o1_arc.sin_coeffs),
                "o2_c_lin": kin.o2_twist.c_lin,
                "o2_c_rad_sin": kin.o2_twist.c_rad_sin,
                "o2_c_quad": kin.o2_twist.c_quad,
                "o2_r_scale": kin.o2_twist.r_scale_um,
                "o2_height": kin.o2_twist.height_um,
                "o3_dz": kin.o3_crush.dz_um,
                "o3_height": kin.o3_crush.height_um,
                "o7_dz": kin.o7_axis.dz_um,
                "o7_height": kin.o7_axis.height_um,
                "o10_z_lo": kin.o10_hull.z_lo_base_um,
                "o10_z_hi": kin.o10_hull.z_hi_base_um,
                "o10_tilt_lo": list(kin.o10_hull.end_tilt_lo),
                "o10_tilt_hi": list(kin.o10_hull.end_tilt_hi),
                "o10_ripple": kin.o10_hull.end_ripple_um,
                "o10_collar": kin.o10_hull.air_collar_um,
                "o10_mask": kin.o10_hull.enable_export_mask,
                "max_perim_err": kin.max_perimeter_rel_error,
                "min_slot_w": kin.min_slot_width_um,
                "damped_knots": kin.crowding_damped_knots,
                "banked_um": kin.banked_fold_budget_um,
                "c_mu_scale": kin.v2.c_mu_scale,
            },
            "report": {
                "build_seconds": rep.build_seconds,
                "blob_bytes": rep.blob_bytes,
                "mid_eccentricity": rep.mid_eccentricity,
                "mid_minor_over_major": rep.mid_minor_over_major,
                "mid_reff_mm": rep.mid_reff_mm,
                "max_round_trip_um": rep.max_round_trip_um,
                "min_det_j": rep.min_det_j,
                "winding_exact": rep.winding_exact,
                "passed": rep.passed,
            },
        }
        v2_meta, v2_arrs = _v2_meta_and_arrays(kin.v2)
        meta["v2"] = v2_meta
        rec_meta = meta["recipe"]
        assert isinstance(rec_meta, dict)
        rec_meta["geometry_version"] = rec.geometry_version.value
        has_v4 = kin.v4_shards is not None and kin.v4_shards.enabled
        has_v5 = kin.v5_stack is not None and kin.v5_stack.enabled
        v4_arrs: dict[str, V4ArrType] = {}
        v5_arrs: dict[str, V5ArrType] = {}
        if has_v4 and kin.v4_shards is not None:
            v4_meta, v4_arrs = v4_shards_to_meta_and_arrays(kin.v4_shards)
            meta["v4"] = v4_meta
        if has_v5 and kin.v5_stack is not None:
            v5_meta, v5_arrs = v5_stack_to_meta_and_arrays(kin.v5_stack)
            meta["v5"] = v5_meta
        meta_bytes = json.dumps(meta, sort_keys=True).encode("utf-8")
        buf = io.BytesIO()
        magic = _BLOB_MAGIC_V4 if has_v5 else (_BLOB_MAGIC_V3 if has_v4 else _BLOB_MAGIC)
        buf.write(magic)
        buf.write(len(meta_bytes).to_bytes(4, "big"))
        buf.write(meta_bytes)
        all_arrs: dict[str, _V2Arr] = {
            "arc_u": kin.spiral.arc_u_table,
            "r_knots": kin.o3_crush.r_knots_um,
            "z_knots": kin.o3_crush.z_knots_um,
            "log_scale": kin.o3_crush.log_scale_ctrl,
            "o5_ex": kin.o5_shear.ex,
            "o5_ey": kin.o5_shear.ey,
            "o5_yc": kin.o5_shear.y_center,
            "o5_yw": kin.o5_shear.y_width,
            "o5_zc": kin.o5_shear.z_center,
            "o5_zw": kin.o5_shear.z_width,
            "o5_a": kin.o5_shear.amp_a,
            "o5_b": kin.o5_shear.amp_b,
            "o5_fy": kin.o5_shear.freq_y,
            "o5_py": kin.o5_shear.phase_y,
            "o6_c": kin.o6_cavities.centers_xyz,
            "o6_r": kin.o6_cavities.radii_xyz,
            "o6_s": kin.o6_cavities.strength_c,
            "o6_k": kin.o6_cavities.cavity_kinds,
            "o7_x": kin.o7_axis.ctrl_x_um,
            "o7_y": kin.o7_axis.ctrl_y_um,
            "o8_z0": kin.o8_breaks.z0_um,
            "o8_tilt": kin.o8_breaks.tilt_xy,
            "o8_ramp": kin.o8_breaks.ripple_amp_um,
            "o8_rk": kin.o8_breaks.ripple_kxy,
            "o8_rph": kin.o8_breaks.ripple_phase,
            "o8_gb": kin.o8_breaks.gap_base_um,
            "o8_gs": kin.o8_breaks.gap_slope_xy,
            "o8_sa": kin.o8_breaks.slip_angle_rad,
            "o8_ss": kin.o8_breaks.slip_shift_xy_um,
            "o8_pv": kin.o8_breaks.pivot_xy_um,
            "o10_sc": kin.o10_hull.spall_centers_xyz,
            "o10_sr": kin.o10_hull.spall_radii_xyz,
            **v2_arrs,
            **v4_arrs,
            **v5_arrs,
        }
        np.savez(buf, allow_pickle=False, **all_arrs)
        return buf.getvalue()

    @classmethod
    def from_bytes(cls, payload: bytes) -> ScrollBlob:
        """Deserialize a ``ScrollBlob`` produced by ``to_bytes()`` with strict validation."""
        is_v4_blob = payload.startswith(_BLOB_MAGIC_V4)
        is_v3 = payload.startswith(_BLOB_MAGIC_V3) or is_v4_blob
        is_v2 = payload.startswith(_BLOB_MAGIC) or is_v3
        if not (is_v2 or payload.startswith(_BLOB_MAGIC_V1)):
            raise ValueError("Invalid ScrollBlob header magic")
        off = len(_BLOB_MAGIC)
        meta_len = int.from_bytes(payload[off : off + 4], "big")
        off += 4
        meta_raw: object = json.loads(payload[off : off + meta_len].decode("utf-8"))
        assert _is_str_obj_dict(meta_raw)
        rec_raw = meta_raw["recipe"]
        sc_raw = meta_raw["scalars"]
        rep_raw = meta_raw["report"]
        assert _is_str_obj_dict(rec_raw) and _is_str_obj_dict(sc_raw) and _is_str_obj_dict(rep_raw)

        family = MorphologyFamily(_as_str(rec_raw, "family"))
        lat = scanner_lattice_for(family_to_scroll(family))
        recipe = ScrollRecipe(
            seed=_as_int(rec_raw, "seed"),
            family=family,
            lattice=lat,
            n_turns=_as_int(rec_raw, "n_turns"),
            r_outer_um=_as_float(rec_raw, "r_outer_um"),
            crush_aspect_ratio=_as_float(rec_raw, "crush_aspect_ratio"),
            lobe_amplitude=_as_float(rec_raw, "lobe_amplitude"),
            axis_snake_mm=_as_float(rec_raw, "axis_snake_mm"),
            shear_fold_amp_mm=_as_float(rec_raw, "shear_fold_amp_mm"),
            r_inner_um=_as_float(rec_raw, "r_inner_um"),
            active_z_lo_um=_as_float(rec_raw, "active_z_lo_um"),
            active_z_hi_um=_as_float(rec_raw, "active_z_hi_um"),
            ply_t0_um=_as_float(rec_raw, "ply_t0_um"),
            ply_t_min_um=_as_float(rec_raw, "ply_t_min_um"),
            gap_min_um=_as_float(rec_raw, "gap_min_um"),
            air_collar_um=_as_float(rec_raw, "air_collar_um"),
            kollesis_period_um=_as_float(rec_raw, "kollesis_period_um"),
            kollesis_width_um=_as_float(rec_raw, "kollesis_width_um"),
            enable_perimeter_rule=_as_bool(rec_raw, "enable_perimeter_rule"),
            enable_export_mask=_as_bool(rec_raw, "enable_export_mask"),
            deformation_rung=(
                DeformationRung(_as_str(rec_raw, "deformation_rung"))
                if "deformation_rung" in rec_raw
                else DeformationRung.REALISTIC
            ),
            geometry_version=(
                GeometryVersion(_as_str(rec_raw, "geometry_version"))
                if "geometry_version" in rec_raw
                else GeometryVersion.V3
            ),
        )
        o1_c = _as_float_tuple(sc_raw, "o1_cos")
        o1_s = _as_float_tuple(sc_raw, "o1_sin")
        t_lo = _as_float_tuple(sc_raw, "o10_tilt_lo")
        t_hi = _as_float_tuple(sc_raw, "o10_tilt_hi")

        with np.load(io.BytesIO(payload[off + meta_len :])) as zf:
            if is_v2 and "v2" in meta_raw:
                v2_raw = meta_raw["v2"]
                assert _is_str_obj_dict(v2_raw)
                v2_stack = _v2_from_meta_and_npz(v2_raw, zf)
            else:
                v2_stack = empty_v2_stack(
                    c_mu_scale=_as_float(sc_raw, "c_mu_scale") if "c_mu_scale" in sc_raw else 1.0,
                    height_um=recipe.lattice.height_um,
                )
            v4_stack: V4ShardsStack | None = None
            if is_v3 and "v4" in meta_raw:
                v4_raw = meta_raw["v4"]
                assert _is_str_obj_dict(v4_raw)
                v4_stack = v4_shards_from_meta_and_npz(v4_raw, zf)
            v5_stack: V5StackOp | None = None
            if is_v4_blob and "v5" in meta_raw:
                v5_raw = meta_raw["v5"]
                assert _is_str_obj_dict(v5_raw)
                v5_stack = v5_stack_from_meta_and_npz(v5_raw, zf)
            kin = ScrollKinematics(
                recipe=recipe,
                spiral=SpiralRefLaw(
                    n_turns=recipe.n_turns,
                    r_inner_um=recipe.r_inner_um,
                    r_outer_um=recipe.r_outer_um,
                    pitch_grad=_as_float(sc_raw, "pitch_grad"),
                    arc_theta_max=_as_float(sc_raw, "arc_theta_max"),
                    arc_u_table=np.asarray(zf["arc_u"], dtype=np.float64),
                ),
                o1_arc=ArcLengthOp(
                    cos_coeffs=(o1_c[0], o1_c[1], o1_c[2], o1_c[3]),
                    sin_coeffs=(o1_s[0], o1_s[1], o1_s[2], o1_s[3]),
                ),
                o2_twist=TwistOp(
                    c_lin=_as_float(sc_raw, "o2_c_lin"),
                    c_rad_sin=_as_float(sc_raw, "o2_c_rad_sin"),
                    c_quad=_as_float(sc_raw, "o2_c_quad"),
                    r_scale_um=_as_float(sc_raw, "o2_r_scale"),
                    height_um=_as_float(sc_raw, "o2_height"),
                ),
                o3_crush=RadialCrushOp(
                    r_knots_um=np.asarray(zf["r_knots"], dtype=np.float64),
                    z_knots_um=np.asarray(zf["z_knots"], dtype=np.float64),
                    log_scale_ctrl=np.asarray(zf["log_scale"], dtype=np.float64),
                    dz_um=_as_float(sc_raw, "o3_dz"),
                    height_um=_as_float(sc_raw, "o3_height"),
                ),
                o5_shear=ShearBandsOp(
                    ex=np.asarray(zf["o5_ex"], dtype=np.float64),
                    ey=np.asarray(zf["o5_ey"], dtype=np.float64),
                    y_center=np.asarray(zf["o5_yc"], dtype=np.float64),
                    y_width=np.asarray(zf["o5_yw"], dtype=np.float64),
                    z_center=np.asarray(zf["o5_zc"], dtype=np.float64),
                    z_width=np.asarray(zf["o5_zw"], dtype=np.float64),
                    amp_a=np.asarray(zf["o5_a"], dtype=np.float64),
                    amp_b=np.asarray(zf["o5_b"], dtype=np.float64),
                    freq_y=np.asarray(zf["o5_fy"], dtype=np.float64),
                    phase_y=np.asarray(zf["o5_py"], dtype=np.float64),
                ),
                o6_cavities=CavityInclusionsOp(
                    centers_xyz=np.asarray(zf["o6_c"], dtype=np.float64),
                    radii_xyz=np.asarray(zf["o6_r"], dtype=np.float64),
                    strength_c=np.asarray(zf["o6_s"], dtype=np.float64),
                    cavity_kinds=np.asarray(zf["o6_k"], dtype=np.int32),
                ),
                o7_axis=CenterlineOp(
                    ctrl_x_um=np.asarray(zf["o7_x"], dtype=np.float64),
                    ctrl_y_um=np.asarray(zf["o7_y"], dtype=np.float64),
                    dz_um=_as_float(sc_raw, "o7_dz"),
                    height_um=_as_float(sc_raw, "o7_height"),
                ),
                o8_breaks=TransverseBreaksOp(
                    z0_um=np.asarray(zf["o8_z0"], dtype=np.float64),
                    tilt_xy=np.asarray(zf["o8_tilt"], dtype=np.float64),
                    ripple_amp_um=np.asarray(zf["o8_ramp"], dtype=np.float64),
                    ripple_kxy=np.asarray(zf["o8_rk"], dtype=np.float64),
                    ripple_phase=np.asarray(zf["o8_rph"], dtype=np.float64),
                    gap_base_um=np.asarray(zf["o8_gb"], dtype=np.float64),
                    gap_slope_xy=np.asarray(zf["o8_gs"], dtype=np.float64),
                    slip_angle_rad=np.asarray(zf["o8_sa"], dtype=np.float64),
                    slip_shift_xy_um=np.asarray(zf["o8_ss"], dtype=np.float64),
                    pivot_xy_um=np.asarray(zf["o8_pv"], dtype=np.float64),
                ),
                o10_hull=HullRemovalOp(
                    z_lo_base_um=_as_float(sc_raw, "o10_z_lo"),
                    z_hi_base_um=_as_float(sc_raw, "o10_z_hi"),
                    end_tilt_lo=(t_lo[0], t_lo[1]),
                    end_tilt_hi=(t_hi[0], t_hi[1]),
                    end_ripple_um=_as_float(sc_raw, "o10_ripple"),
                    spall_centers_xyz=np.asarray(zf["o10_sc"], dtype=np.float64),
                    spall_radii_xyz=np.asarray(zf["o10_sr"], dtype=np.float64),
                    air_collar_um=_as_float(sc_raw, "o10_collar"),
                    enable_export_mask=_as_bool(sc_raw, "o10_mask"),
                ),
                max_perimeter_rel_error=_as_float(sc_raw, "max_perim_err"),
                min_slot_width_um=_as_float(sc_raw, "min_slot_w"),
                crowding_damped_knots=_as_int(sc_raw, "damped_knots"),
                banked_fold_budget_um=_as_float(sc_raw, "banked_um"),
                v2=v2_stack,
                v4_shards=v4_stack,
                v5_stack=v5_stack,
            )
        report = ScrollBuildReport(
            seed=recipe.seed,
            family=recipe.family,
            build_seconds=_as_float(rep_raw, "build_seconds"),
            blob_bytes=_as_int(rep_raw, "blob_bytes"),
            max_perimeter_rel_error=kin.max_perimeter_rel_error,
            min_slot_width_um=kin.min_slot_width_um,
            crowding_floor_um=recipe.min_slot_width_um,
            crowding_damped_knots=kin.crowding_damped_knots,
            banked_fold_budget_um=kin.banked_fold_budget_um,
            mid_eccentricity=_as_float(rep_raw, "mid_eccentricity"),
            mid_minor_over_major=_as_float(rep_raw, "mid_minor_over_major"),
            mid_reff_mm=_as_float(rep_raw, "mid_reff_mm"),
            max_round_trip_um=_as_float(rep_raw, "max_round_trip_um"),
            min_det_j=_as_float(rep_raw, "min_det_j"),
            winding_exact=_as_bool(rep_raw, "winding_exact"),
            passed=_as_bool(rep_raw, "passed"),
        )
        return cls(recipe=recipe, kinematics=kin, report=report)


# === Build-time verification ===


def _verify_v4_round_trip_and_jacobian(
    kin: ScrollKinematics,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Audit V4 round-trip ``<= 1e-9 um`` and ``det J > 0`` across moved & folded blocks."""
    from vesuvius_ct_synth.scroll.intact import intact_forward_xyz
    from vesuvius_ct_synth.scroll.v4_collapse import fold_forward_points
    from vesuvius_ct_synth.scroll.v4_eval import classify_world_v4, eval_v4_points

    shards = kin.v4_shards
    assert shards is not None and shards.enabled
    rec = kin.recipe
    r_s = rng.uniform(rec.r_inner_um * 1.05, rec.r_outer_um * 0.96, size=n_samples)
    phi_s = rng.uniform(0.0, _TWO_PI, size=n_samples)
    z_s = rng.uniform(rec.active_z_lo_um + 1500.0, rec.active_z_hi_um - 1500.0, size=n_samples)

    xi, yi, zi = intact_forward_xyz(kin, r_s, phi_s, z_s)
    leaf_p, _, _, _, _, _ = classify_world_v4(kin, xi, yi, zi)
    lv = shards.leaves
    alive = (lv.mode[leaf_p] != int(V4CollapseMode.EXTERIOR)) & (
        lv.mode[leaf_p] != int(V4CollapseMode.CONSUME)
    )
    assert bool(np.any(alive)), "No surviving V4 material points in round-trip audit"
    idx_a = np.nonzero(alive)[0]
    pts_w = np.stack([xi[idx_a], yi[idx_a], zi[idx_a]], axis=1)
    for m_i in np.unique(leaf_p[idx_a]):
        m = int(m_i)
        if int(lv.has_motion[m]) == 0:
            continue
        sub = np.nonzero(leaf_p[idx_a] == m)[0]
        pts_m = pts_w[sub]
        fi = int(lv.fold_idx[m])
        if fi >= 0:
            pts_m = fold_forward_points(shards.folds, fi, pts_m)
        pts_w[sub] = (pts_m @ lv.rot_m[m].T) + lv.trans_m[m][None, :]

    v4 = eval_v4_points(
        kin, pts_w[:, 0], pts_w[:, 1], pts_w[:, 2], compute_closing_mask=False
    )
    ok = v4.is_material & (v4.block_m == leaf_p[idx_a])
    assert bool(np.any(ok)), "No visible V4 points survived clipping in round-trip audit"
    s_ok = idx_a[ok]
    dec = v4.intact
    dxr = dec.r_ref.val[ok] * np.cos(dec.phi_ref.val[ok]) - r_s[s_ok] * np.cos(phi_s[s_ok])
    dyr = dec.r_ref.val[ok] * np.sin(dec.phi_ref.val[ok]) - r_s[s_ok] * np.sin(phi_s[s_ok])
    dzr = dec.z_ref.val[ok] - z_s[s_ok]
    err_gf = np.sqrt(dxr * dxr + dyr * dyr + dzr * dzr)

    # Forward-from-recovered back to world space
    xi2, yi2, zi2 = intact_forward_xyz(
        kin, dec.r_ref.val[ok], dec.phi_ref.val[ok], dec.z_ref.val[ok]
    )
    pts_w2 = np.stack([xi2, yi2, zi2], axis=1)
    blk_ok = v4.block_m[ok]
    for m_i in np.unique(blk_ok):
        m = int(m_i)
        if int(lv.has_motion[m]) == 0:
            continue
        sub = np.nonzero(blk_ok == m)[0]
        pts_m = pts_w2[sub]
        fi = int(lv.fold_idx[m])
        if fi >= 0:
            pts_m = fold_forward_points(shards.folds, fi, pts_m)
        pts_w2[sub] = (pts_m @ lv.rot_m[m].T) + lv.trans_m[m][None, :]
    err_fg = np.sqrt(np.sum((pts_w2 - pts_w[ok]) ** 2, axis=1))
    return max(float(np.max(err_fg)), float(np.max(err_gf))), float(np.min(dec.det_j_inv[ok]))


def _verify_round_trip_and_jacobian(
    kin: ScrollKinematics,
    n_samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Measure worst ``F(G(x))`` and ``G(F(X))`` round-trip error (um) and min ``det J``."""
    if kin.v4_shards is not None and kin.v4_shards.enabled:
        return _verify_v4_round_trip_and_jacobian(kin, min(n_samples, 3_000), rng)
    rec = kin.recipe
    r_s = rng.uniform(rec.r_inner_um * 1.05, rec.r_outer_um * 0.98, size=n_samples)
    phi_s = rng.uniform(0.0, _TWO_PI, size=n_samples)
    z_s = rng.uniform(rec.active_z_lo_um + 1000.0, rec.active_z_hi_um - 1000.0, size=n_samples)

    xw, yw, zw = forward_map_xyz(kin, r_s, phi_s, z_s)
    dec = inverse_decode_xyz(kin, xw, yw, zw)
    # Exclude cavity cores, S-caverns, and fracture gaps from smooth bijectivity check
    smooth = (dec.cavity_id < 0) & (dec.s_cavern_id < 0) & (~dec.in_fracture_gap)
    assert bool(np.any(smooth)), "No smooth sample points in round-trip audit"

    xw2, yw2, zw2 = forward_map_xyz(
        kin, dec.r_ref_um[smooth], dec.phi_ref_rad[smooth], dec.z_ref_um[smooth]
    )
    err_fg = np.sqrt(
        (xw2 - xw[smooth]) ** 2 + (yw2 - yw[smooth]) ** 2 + (zw2 - zw[smooth]) ** 2
    )
    dxr = (
        dec.r_ref_um[smooth] * np.cos(dec.phi_ref_rad[smooth])
        - r_s[smooth] * np.cos(phi_s[smooth])
    )
    dyr = (
        dec.r_ref_um[smooth] * np.sin(dec.phi_ref_rad[smooth])
        - r_s[smooth] * np.sin(phi_s[smooth])
    )
    dzr = dec.z_ref_um[smooth] - z_s[smooth]
    err_gf = np.sqrt(dxr * dxr + dyr * dyr + dzr * dzr)

    max_err = max(float(np.max(err_fg)), float(np.max(err_gf)))
    min_det = float(np.min(dec.det_j_inv[smooth]))
    return max_err, min_det


def _verify_winding_and_silhouette(
    kin: ScrollKinematics,
) -> tuple[bool, float, float, float]:
    """Check exact topological winding = +1 and measure midsection carrier silhouette."""
    rec = kin.recipe
    z_mid = 0.5 * (rec.active_z_lo_um + rec.active_z_hi_um)
    n_ang = 512
    phis = np.linspace(0.0, _TWO_PI, n_ang, endpoint=False, dtype=np.float64)
    zv = np.full(n_ang, z_mid, dtype=np.float64)

    # Evaluate continuous carrier silhouette (pre-3D-tilt R-block & pre-cut F-block / V5 tears)
    empty_v2 = empty_v2_stack(kin.v2.c_mu_scale, rec.lattice.height_um)
    v5_no_tears = (
        replace(kin.v5_stack, tears=empty_v5_stack().tears)
        if (kin.v5_stack is not None and kin.v5_stack.enabled)
        else kin.v5_stack
    )
    kin_carrier = replace(
        kin,
        v2=replace(
            kin.v2,
            h_block=empty_v2.h_block,
            r_block=empty_v2.r_block,
            f_block=empty_v2.f_block,
        ),
        v5_stack=v5_no_tears,
    )

    # Check winding number of outer contour around transformed core point
    cx, cy, _ = forward_map_xyz(
        kin_carrier, np.array([rec.r_inner_um * 0.2]), np.array([0.0]), np.array([z_mid])
    )
    ox, oy, _ = forward_map_xyz(kin_carrier, np.full(n_ang, rec.r_outer_um), phis, zv)
    ang = np.arctan2(oy - float(cy[0]), ox - float(cx[0]))
    dang = np.roll(ang, -1) - ang
    dang = (dang + math.pi) % _TWO_PI - math.pi
    winding = float(np.sum(dang)) / _TWO_PI
    winding_ok = abs(winding - 1.0) < 1.0e-6

    # Measure intact silhouette area & inertia tensor on a dense 2D polygon interior sample
    # Shoelace area + second moments of the closed polygon (ox, oy)
    x0 = ox - float(np.mean(ox))
    y0 = oy - float(np.mean(oy))
    x1 = np.roll(x0, -1)
    y1 = np.roll(y0, -1)
    cross = x0 * y1 - x1 * y0
    area_um2 = 0.5 * abs(float(np.sum(cross)))
    reff_mm = math.sqrt(area_um2 / math.pi) / 1000.0

    # Polygon centroid and covariance moments (exact Green's theorem)
    s_area = 0.5 * float(np.sum(cross))
    sgn = 1.0 if s_area >= 0.0 else -1.0
    a_abs = max(abs(s_area), 1.0)
    mx = sgn * float(np.sum((x0 + x1) * cross)) / (6.0 * a_abs)
    my = sgn * float(np.sum((y0 + y1) * cross)) / (6.0 * a_abs)
    px0, py0 = x0 - mx, y0 - my
    px1, py1 = np.roll(px0, -1), np.roll(py0, -1)
    cr = px0 * py1 - px1 * py0
    ixx = sgn * float(np.sum((px0 * px0 + px0 * px1 + px1 * px1) * cr)) / (12.0 * a_abs)
    iyy = sgn * float(np.sum((py0 * py0 + py0 * py1 + py1 * py1) * cr)) / (12.0 * a_abs)
    ixy = sgn * float(np.sum((px0 * py1 + 2.0 * px0 * py0 + 2.0 * px1 * py1 + px1 * py0) * cr)) / (
        24.0 * a_abs
    )
    tr = ixx + iyy
    det = max(0.0, ixx * iyy - ixy * ixy)
    disc = math.sqrt(max(0.0, 0.25 * tr * tr - det))
    lam1 = max(1.0e-9, 0.5 * tr + disc)
    lam2 = max(1.0e-9, 0.5 * tr - disc)
    minor_major = math.sqrt(lam2 / lam1)
    ecc = math.sqrt(max(0.0, 1.0 - lam2 / lam1))
    return winding_ok, ecc, minor_major, reff_mm


# === ProceduralScroll API ===


@dataclass(frozen=True, slots=True)
class ProceduralScroll:
    """Immutable whole-scroll handle supporting O(1) point decode and multi-scale rendering.

    Examples:
        >>> from vesuvius_ct_synth.scroll.spec import sample_scroll_recipe
        >>> scroll = ProceduralScroll.build(
        ...     sample_scroll_recipe(MorphologyFamily.CYLINDER, seed=11)
        ... )
        >>> scroll.report.passed and scroll.report.blob_bytes < 96_000_000
        True
    """

    blob: ScrollBlob

    @property
    def recipe(self) -> ScrollRecipe:
        """Scroll recipe specification."""
        return self.blob.recipe

    @property
    def kinematics(self) -> ScrollKinematics:
        """Underlying invertible O1..O10 operator stack."""
        return self.blob.kinematics

    @property
    def report(self) -> ScrollBuildReport:
        """Verified build-time conservation, crowding, and accuracy report."""
        return self.blob.report

    @classmethod
    def build(
        cls,
        recipe: ScrollRecipe,
        *,
        audit_points: int = 10_000,
    ) -> ProceduralScroll:
        """Construct and verify one procedural whole scroll from ``recipe``."""
        t0 = time.perf_counter()
        kin = build_scroll_kinematics(recipe)
        rng = np.random.default_rng(np.random.SeedSequence([recipe.seed, 777123]))
        max_rt, min_det = _verify_round_trip_and_jacobian(kin, audit_points, rng)
        winding_ok, ecc, min_maj, reff_mm = _verify_winding_and_silhouette(kin)
        dt = time.perf_counter() - t0
        n_bytes = kin.nbytes()

        perim_ok = (not recipe.enable_perimeter_rule) or (
            kin.max_perimeter_rel_error <= PERIMETER_REL_TOL
        )
        crowd_ok = (not recipe.enable_perimeter_rule) or (
            kin.min_slot_width_um >= recipe.min_slot_width_um * 0.99
        )
        passed = (
            (max_rt <= _ROUND_TRIP_TOL_UM)
            and (min_det > 0.0)
            and winding_ok
            and perim_ok
            and crowd_ok
            and (dt <= MAX_BUILD_SECONDS)
            and (n_bytes <= MAX_BLOB_BYTES)
        )
        report = ScrollBuildReport(
            seed=recipe.seed,
            family=recipe.family,
            build_seconds=dt,
            blob_bytes=n_bytes,
            max_perimeter_rel_error=kin.max_perimeter_rel_error,
            min_slot_width_um=kin.min_slot_width_um,
            crowding_floor_um=recipe.min_slot_width_um,
            crowding_damped_knots=kin.crowding_damped_knots,
            banked_fold_budget_um=kin.banked_fold_budget_um,
            mid_eccentricity=ecc,
            mid_minor_over_major=min_maj,
            mid_reff_mm=reff_mm,
            max_round_trip_um=max_rt,
            min_det_j=min_det,
            winding_exact=winding_ok,
            passed=passed,
        )
        return cls(blob=ScrollBlob(recipe=recipe, kinematics=kin, report=report))

    @classmethod
    def from_bytes(cls, payload: bytes) -> ProceduralScroll:
        """Restore a cached ``ProceduralScroll`` from serialized bytes."""
        return cls(blob=ScrollBlob.from_bytes(payload))

    def to_bytes(self) -> bytes:
        """Serialize this scroll's immutable ``ScrollBlob`` to bytes."""
        return self.blob.to_bytes()

    def forward_xyz(
        self,
        r_ref_um: NDArray[np.float64],
        phi_ref_rad: NDArray[np.float64],
        z_ref_um: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Forward map reference polar coordinates to world scanner ``(x, y, z)`` um."""
        kin = self.blob.kinematics
        if kin.v4_shards is not None and kin.v4_shards.enabled:
            from vesuvius_ct_synth.scroll.intact import intact_forward_xyz

            return intact_forward_xyz(kin, r_ref_um, phi_ref_rad, z_ref_um)
        return forward_map_xyz(kin, r_ref_um, phi_ref_rad, z_ref_um)

    def decode_xyz(
        self,
        x_um: NDArray[np.float64],
        y_um: NDArray[np.float64],
        z_um: NDArray[np.float64],
    ) -> tuple[InverseDecodeResult, StratigraphyEval]:
        """Decode arbitrary world ``(x, y, z)`` points in um into kinematics and stratigraphy."""
        kin = self.blob.kinematics
        if kin.v4_shards is not None and kin.v4_shards.enabled:
            from vesuvius_ct_synth.scroll.v4_eval import evaluate_stratigraphy_v4

            _, dec, strat = evaluate_stratigraphy_v4(kin, x_um, y_um, z_um)
            return dec, strat
        dec = inverse_decode_xyz(kin, x_um, y_um, z_um)
        strat = evaluate_stratigraphy(kin, dec, world_xyz=(x_um, y_um, z_um))
        return dec, strat
