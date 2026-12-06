"""V2 world-space macro-fold, length-ledger, and causal 3-family fault builders.

Implements the longitudinal side-cut architecture cleanly alongside ``v2_builders.py``:
- ``build_k_block``: world-space inclined simple-shear ``K-units`` (``det J == 1``, exact 0-Newton
  inverse) producing whole-section sub-horizontal fold bands, conjucheck 10-14 mm overhanging
  beaks/bite-notches, drooping hooks, and oblique body shears.
- ``build_t_stage``: closed-form axial material length ledger ``v(z_c)`` with shortening budget
  ``eps_tot`` and ragged telescoped scroll ends ``(v_lo, v_hi)``.
- ``build_f_block_causal``: 3-family geological faults (transverse, thrust, steep; up to 16) with
  2 ramp-and-flat steps and 3-octave jagged surface ripple, nucleated causally from peak
  post-(S+H+A+K+R) shear/hinge/cavern stress hotspots.

File map:
- K-unit macro fold & conjucheck beak builder.
- T-stage axial material length ledger builder.
- Causal 3-family stepped/rippled F-block fault builder.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import (
    F_RIPPLE_OCTAVES,
    STRIP_NPHI,
    T_STAGE_NLAM,
    BBlockOp,
    CrackZoneOp,
    FaultFamily,
    FBlockOp,
    KBlockOp,
    SBlockOp,
    SOpKind,
    TStageOp,
)
from vesuvius_ct_synth.scroll.kinematics import (
    CenterlineOp,
    ScrollKinematics,
    eval_bspline_1d,
    forward_map_xyz,
    inverse_decode_xyz,
)
from vesuvius_ct_synth.scroll.spec import (
    DeformationRung,
    GeometryVersion,
    MorphologyFamily,
    ScrollRecipe,
)
from vesuvius_ct_synth.scroll.stack_ops import eval_t_stage_decode_dual
from vesuvius_ct_synth.scroll.v3_buckling import eval_fbm_2d_6oct_scalar
from vesuvius_ct_synth.stateless_fields import FieldChannel

# === Constants ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12

_KRow = tuple[
    list[float],
    list[float],
    list[float],
    list[float],
    float,
    float,
    float,
    float,
    float,
    float,
    float,
]


# === K-unit macro fold & conjucheck beak builder ===


def _make_k_row(
    origin: list[float],
    beta_rad: float,
    delta_rad: float,
    band_w_um: float,
    corner_c: float,
    *,
    t_center_um: float = 0.0,
    half_t_um: float = 0.0,
    taper_t_um: float = 0.0,
) -> _KRow:
    """Construct one exact ``det J == 1`` K-unit row with exact ``|F z_hat| == 1`` on band."""
    cb, sb = math.cos(beta_rad), math.sin(beta_rad)
    half_d = 0.5 * delta_rad
    sd, cd = math.sin(half_d), math.cos(half_d)
    n_hat = [sd * cb, sd * sb, cd]
    d_hat = [cd * cb, cd * sb, -sd]
    t_hat = [-sb, cb, 0.0]
    slip_s = 2.0 * math.tan(half_d) * band_w_um * (1.0 - corner_c)
    return (
        origin, n_hat, d_hat, t_hat,
        slip_s, band_w_um, corner_c, t_center_um, half_t_um, taper_t_um, delta_rad,
    )


def _append_conjugate_beak_pair(
    rows: list[_KRow],
    *,
    cx: float,
    cy: float,
    z_start: float,
    beta1: float,
    delta1_rad: float,
    w1_um: float,
    delta2_rad: float,
    gap_z_um: float,
    corner_c: float = 0.22,
) -> float:
    """Append a conjucheck K-unit beak-and-notch pair returning total Z shortening (um)."""
    r1 = _make_k_row([cx, cy, z_start], beta1, delta1_rad, w1_um, corner_c)
    s1 = r1[4]
    lat_shift = s1 * math.cos(0.5 * delta1_rad)
    dz1 = s1 * math.sin(0.5 * delta1_rad)
    rows.append(r1)

    # Conjucheck partner returns upper column horizontally: S2 * cos(d2/2) == lat_shift
    w2_um = lat_shift / max(2.0 * math.sin(0.5 * delta2_rad) * (1.0 - corner_c), _EPS)
    o2 = [
        cx + lat_shift * math.cos(beta1),
        cy + lat_shift * math.sin(beta1),
        z_start - dz1 + gap_z_um,
    ]
    r2 = _make_k_row(o2, beta1 + math.pi, delta2_rad, w2_um, corner_c)
    rows.append(r2)
    dz2 = r2[4] * math.sin(0.5 * delta2_rad)
    return dz1 + dz2


def _interp_hull_dx_um(
    hull_dx_z: NDArray[np.float64] | None,
    z_um: float,
    height_um: float,
) -> float:
    """Interpolate outer-hull centroid X offset ``hull_dx(z)`` for FOV-safe beak direction."""
    if hull_dx_z is None or hull_dx_z.size == 0:
        return 0.0
    frac = max(0.0, min(1.0, z_um / max(height_um, 1.0)))
    idx = frac * float(hull_dx_z.size - 1)
    i0 = int(math.floor(idx))
    i1 = min(i0 + 1, hull_dx_z.size - 1)
    t = idx - float(i0)
    return (1.0 - t) * float(hull_dx_z[i0]) + t * float(hull_dx_z[i1])


def _append_realistic_0814_kunits(
    rows: list[_KRow],
    recipe: ScrollRecipe,
    o7: CenterlineOp,
    rng: np.random.Generator,
    hull_dx_z: NDArray[np.float64] | None = None,
) -> None:
    """Place 2 stiff angular collapse/beak pairs (solid chunky column, S4_swing ~ 9-13 mm)."""
    z_lo = recipe.active_z_lo_um
    z_span = max(recipe.active_z_hi_um - z_lo, 20_000.0)
    cx_fov, _ = recipe.lattice.center_xy_um()
    h_um = recipe.lattice.height_um
    # 1. Crisp angular mid-body S-fold band (Z ~ 32-39%, steered away from closer FOV edge)
    z1 = z_lo + float(rng.uniform(0.32, 0.39)) * z_span
    cx1, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([z1]), o7.dz_um, o7.height_um)
    cy1, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([z1]), o7.dz_um, o7.height_um)
    hx1 = float(cx1[0]) + _interp_hull_dx_um(hull_dx_z, z1, h_um)
    b1_base = 0.0 if hx1 <= cx_fov else math.pi
    beta1 = b1_base + float(rng.uniform(-0.28, 0.28))
    dz_acc = _append_conjugate_beak_pair(
        rows,
        cx=float(cx1[0]),
        cy=float(cy1[0]),
        z_start=z1,
        beta1=beta1,
        delta1_rad=math.radians(float(rng.uniform(48.0, 58.0))),
        w1_um=float(rng.uniform(5200.0, 6200.0)),
        delta2_rad=math.radians(float(rng.uniform(44.0, 54.0))),
        gap_z_um=float(rng.uniform(9500.0, 12_500.0)),
        corner_c=0.42,
    )
    # 2. Chunky angular overhanging beak & roofed bite-notch (Z ~ 62-70%, inside FOV margin!)
    z2 = z_lo + float(rng.uniform(0.62, 0.70)) * z_span - dz_acc
    cx2, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([z2]), o7.dz_um, o7.height_um)
    cy2, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([z2]), o7.dz_um, o7.height_um)
    hx2 = float(cx2[0]) + _interp_hull_dx_um(hull_dx_z, z2, h_um)
    b2_base = 0.0 if hx2 <= cx_fov else math.pi
    beta2 = b2_base + float(rng.uniform(-0.30, 0.30))
    _append_conjugate_beak_pair(
        rows,
        cx=float(cx2[0]),
        cy=float(cy2[0]),
        z_start=z2,
        beta1=beta2,
        delta1_rad=math.radians(float(rng.uniform(58.0, 68.0))),
        w1_um=float(rng.uniform(5600.0, 6600.0)),
        delta2_rad=math.radians(float(rng.uniform(50.0, 60.0))),
        gap_z_um=float(rng.uniform(10_000.0, 13_000.0)),
        corner_c=0.45,
    )


def _append_hard_0814_kunits(
    rows: list[_KRow],
    recipe: ScrollRecipe,
    o7: CenterlineOp,
    rng: np.random.Generator,
) -> None:
    """Extreme high-bend HARD stress rung (3 dramatic beak pairs + oblique lean)."""
    z_lo = recipe.active_z_lo_um
    z_span = max(recipe.active_z_hi_um - z_lo, 20_000.0)
    z0 = z_lo + 0.14 * z_span
    cx0, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([z0]), o7.dz_um, o7.height_um)
    cy0, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([z0]), o7.dz_um, o7.height_um)
    rows.append(_make_k_row(
        [float(cx0[0]), float(cy0[0]), z0],
        float(rng.uniform(0.0, _TWO_PI)),
        math.radians(float(rng.uniform(4.5, 7.5))),
        13_000.0,
        0.25,
    ))
    z1 = z_lo + float(rng.uniform(0.26, 0.32)) * z_span
    cx1, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([z1]), o7.dz_um, o7.height_um)
    cy1, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([z1]), o7.dz_um, o7.height_um)
    dz_acc = _append_conjugate_beak_pair(
        rows, cx=float(cx1[0]), cy=float(cy1[0]), z_start=z1,
        beta1=float(rng.uniform(-0.30, 0.30)),
        delta1_rad=math.radians(float(rng.uniform(54.0, 66.0))),
        w1_um=float(rng.uniform(5400.0, 6800.0)),
        delta2_rad=math.radians(float(rng.uniform(48.0, 60.0))),
        gap_z_um=float(rng.uniform(10_000.0, 13_000.0)),
    )
    z2 = z_lo + float(rng.uniform(0.54, 0.61)) * z_span - dz_acc
    cx2, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([z2]), o7.dz_um, o7.height_um)
    cy2, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([z2]), o7.dz_um, o7.height_um)
    dz_acc += _append_conjugate_beak_pair(
        rows, cx=float(cx2[0]), cy=float(cy2[0]), z_start=z2,
        beta1=math.pi + float(rng.uniform(-0.35, 0.35)),
        delta1_rad=math.radians(float(rng.uniform(66.0, 78.0))),
        w1_um=float(rng.uniform(6200.0, 7800.0)),
        delta2_rad=math.radians(float(rng.uniform(56.0, 68.0))),
        gap_z_um=float(rng.uniform(9500.0, 12_500.0)),
    )
    z3 = z_lo + float(rng.uniform(0.75, 0.81)) * z_span - dz_acc
    cx3, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([z3]), o7.dz_um, o7.height_um)
    cy3, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([z3]), o7.dz_um, o7.height_um)
    _append_conjugate_beak_pair(
        rows, cx=float(cx3[0]), cy=float(cy3[0]), z_start=z3,
        beta1=math.pi * 0.5 + float(rng.uniform(-0.35, 0.35)),
        delta1_rad=math.radians(float(rng.uniform(82.0, 96.0))),
        w1_um=float(rng.uniform(4800.0, 6200.0)),
        delta2_rad=math.radians(float(rng.uniform(64.0, 76.0))),
        gap_z_um=float(rng.uniform(9000.0, 11_500.0)),
    )


def build_k_block(
    recipe: ScrollRecipe,
    o7: CenterlineOp,
    rng: np.random.Generator,
    *,
    hull_dx_z: NDArray[np.float64] | None = None,
) -> KBlockOp:
    """Build world-space K-units (stiff solid collapse on REALISTIC, extreme on HARD)."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    z_lo = recipe.active_z_lo_um
    z_hi = recipe.active_z_hi_um
    z_span = max(z_hi - z_lo, 20_000.0)
    rows: list[_KRow] = []

    if is_pan:
        z_m = z_lo + 0.50 * z_span
        cx_m, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([z_m]), o7.dz_um, o7.height_um)
        cy_m, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([z_m]), o7.dz_um, o7.height_um)
        beta_x = float(rng.choice([0.0, math.pi])) + float(rng.uniform(-0.18, 0.18))
        rows.append(_make_k_row(
            [float(cx_m[0]), float(cy_m[0]), z_lo + 0.25 * z_span],
            beta_x,
            math.radians(float(rng.uniform(3.0, 5.5))),
            14_000.0,
            0.22,
        ))
        rows.append(_make_k_row(
            [float(cx_m[0]), float(cy_m[0]), z_lo + 0.45 * z_span],
            math.pi * 0.5 + float(rng.uniform(-0.20, 0.20)),
            math.radians(float(rng.uniform(6.0, 10.5))),
            5000.0,
            0.22,
            t_center_um=-14_000.0,
            half_t_um=6500.0,
            taper_t_um=6000.0,
        ))
    elif recipe.deformation_rung is DeformationRung.HARD:
        _append_hard_0814_kunits(rows, recipe, o7, rng)
    else:
        _append_realistic_0814_kunits(rows, recipe, o7, rng, hull_dx_z=hull_dx_z)

    return KBlockOp(
        origin_xyz=np.asarray([r[0] for r in rows], dtype=np.float64),
        n_hat=np.asarray([r[1] for r in rows], dtype=np.float64),
        d_hat=np.asarray([r[2] for r in rows], dtype=np.float64),
        t_hat=np.asarray([r[3] for r in rows], dtype=np.float64),
        slip_s_um=np.asarray([r[4] for r in rows], dtype=np.float64),
        band_w_um=np.asarray([r[5] for r in rows], dtype=np.float64),
        corner_c=np.asarray([r[6] for r in rows], dtype=np.float64),
        t_center_um=np.asarray([r[7] for r in rows], dtype=np.float64),
        half_t_um=np.asarray([r[8] for r in rows], dtype=np.float64),
        taper_t_um=np.asarray([r[9] for r in rows], dtype=np.float64),
        delta_rad=np.asarray([r[10] for r in rows], dtype=np.float64),
    )


# === T-stage axial material length ledger builder ===


def build_t_stage(
    recipe: ScrollRecipe,
    s_block: SBlockOp,
    k_block: KBlockOp,
    rng: np.random.Generator,
    *,
    b_block: BBlockOp | None = None,
) -> TStageOp:
    """Build closed-form axial length ledger ``TStageOp`` with ragged telescoped ends."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    z_lo = recipe.active_z_lo_um
    z_hi = recipe.active_z_hi_um
    z_anchor = 0.5 * (z_lo + z_hi)
    h_target = max(z_hi - z_lo, 10_000.0)

    dz_k = 0.0
    if k_block.slip_s_um.size > 0:
        whole = k_block.half_t_um <= 0.0
        k_dz = k_block.slip_s_um * np.sin(0.5 * k_block.delta_rad)
        dz_k = float(np.sum(np.where(whole, k_dz, 0.0)))

    probe_lam = np.linspace(4.0, float(recipe.n_turns) - 4.0, 24, dtype=np.float64)
    probe_phi = np.linspace(0.0, _TWO_PI, 16, endpoint=False, dtype=np.float64)
    ll, pp = np.meshgrid(probe_lam, probe_phi, indexing="ij")
    lf, pf = ll.ravel(), pp.ravel()
    zeros_g = np.zeros((lf.size, 3), dtype=np.float64)
    from vesuvius_ct_synth.scroll.destruction import Dual3

    t_probe = TStageOp(
        enabled=True,
        z_anchor_um=z_anchor,
        v_lo_grid=np.zeros((T_STAGE_NLAM, STRIP_NPHI), dtype=np.float64),
        v_hi_grid=np.full((T_STAGE_NLAM, STRIP_NPHI), recipe.lattice.height_um, dtype=np.float64),
        n_turns=float(recipe.n_turns),
        eps_tot=0.0,
    )
    v_at_lo = eval_t_stage_decode_dual(
        t_probe, s_block, Dual3(lf, zeros_g), Dual3(pf, zeros_g),
        Dual3(np.full_like(lf, z_lo), zeros_g), b_op=b_block,
    ).val
    v_at_hi = eval_t_stage_decode_dual(
        t_probe, s_block, Dual3(lf, zeros_g), Dual3(pf, zeros_g),
        Dual3(np.full_like(lf, min(recipe.lattice.height_um - 1000.0, z_hi + dz_k)), zeros_g),
        b_op=b_block,
    ).val
    d_chev_lo = float(np.mean(z_lo - v_at_lo))
    d_chev_hi = float(np.mean(v_at_hi - (z_hi + dz_k)))
    h_mat = h_target + dz_k + max(0.0, d_chev_lo) + max(0.0, d_chev_hi)
    eps_tot = float(np.clip((h_mat - h_target) / max(h_mat, 1.0), 0.0, 0.55))

    lam_u = np.linspace(0.0, float(recipe.n_turns), T_STAGE_NLAM, dtype=np.float64)
    phi_u = np.linspace(0.0, _TWO_PI, STRIP_NPHI, endpoint=False, dtype=np.float64)
    amp_end = 1500.0 if is_pan else 3200.0
    stagger_lo = np.zeros((T_STAGE_NLAM, STRIP_NPHI), dtype=np.float64)
    stagger_hi = np.zeros((T_STAGE_NLAM, STRIP_NPHI), dtype=np.float64)
    r_end = 15_000.0
    p_nom = recipe.nominal_pitch_um
    for il in range(T_STAGE_NLAM):
        rl = float(lam_u[il]) * p_nom
        for ip in range(STRIP_NPHI):
            xc = r_end * math.cos(float(phi_u[ip]))
            yc = r_end * math.sin(float(phi_u[ip]))
            v1, _, _ = eval_fbm_2d_6oct_scalar(
                recipe.seed, FieldChannel.V3_EDGE_FBM, 41, xc, rl, amp_end
            )
            v2, _, _ = eval_fbm_2d_6oct_scalar(
                recipe.seed, FieldChannel.V3_EDGE_FBM, 43, yc, rl, 0.72 * amp_end
            )
            stagger_lo[il, ip] = 0.80 * (v1 + v2)
            w1, _, _ = eval_fbm_2d_6oct_scalar(
                recipe.seed, FieldChannel.V3_EDGE_FBM, 51, xc, rl, amp_end
            )
            w2, _, _ = eval_fbm_2d_6oct_scalar(
                recipe.seed, FieldChannel.V3_EDGE_FBM, 53, yc, rl, 0.72 * amp_end
            )
            stagger_hi[il, ip] = 0.80 * (w1 + w2)

    v_lo_grid = (z_lo - max(0.0, d_chev_lo)) + stagger_lo
    v_hi_grid = (z_hi + dz_k + max(0.0, d_chev_hi)) + stagger_hi

    has_b_ax = b_block is not None and any(
        abs(math.sin(float(b_block.psi_e_rad[e]))) > 0.35 for e in range(b_block.k_e.size)
    )
    has_ax_chev = any(
        int(s_block.kind[e]) == int(SOpKind.CHEVRON)
        and abs(math.sin(float(s_block.kink_angle_rad[e]))) > 0.5
        for e in range(s_block.kind.size)
    )
    return TStageOp(
        enabled=has_b_ax or has_ax_chev or (k_block.slip_s_um.size > 0),
        z_anchor_um=z_anchor,
        v_lo_grid=v_lo_grid,
        v_hi_grid=v_hi_grid,
        n_turns=float(recipe.n_turns),
        eps_tot=eps_tot,
    )


# === Causal 3-family stepped/rippled F-block fault builder ===


def _score_causal_stress_probes(
    kin_pre_f: ScrollKinematics,
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Score post-(S+H+A+K+R) shear/hinge/cavern stress and return ``(stress, sheet_normals)``."""
    dec = inverse_decode_xyz(kin_pre_f, xw, yw, zw)
    g = dec.grad_lam_carrier_xyz
    gn = np.maximum(np.sqrt(g[:, 0] ** 2 + g[:, 1] ** 2 + g[:, 2] ** 2), _EPS)
    normals = g / gn[:, None]
    pitch_nom = kin_pre_f.recipe.nominal_pitch_um
    rb = kin_pre_f.v2.r_block
    r_strain = np.zeros(xw.size, dtype=np.float64)
    for e in range(rb.axis.size):
        ax = int(rb.axis[e])
        ia, ja = (ax + 1) % 3, (ax + 2) % 3
        pts = (xw, yw, zw)
        rx = pts[ia] - float(rb.center_xyz[e, ia])
        ry = pts[ja] - float(rb.center_xyz[e, ja])
        rz = pts[ax] - float(rb.center_xyz[e, ax])
        q = (rx * rx + ry * ry) * float(rb.inv_r2[e]) + (rz * rz) * float(rb.inv_l2[e])
        t = np.clip((1.0 - q) * float(rb.inv_shell[e]), 0.0, 1.0)
        in_taper = (q < 0.98) & (t < 0.99)
        taper_w = abs(float(rb.b0[e])) * 6.0 * t * (1.0 - t) * float(rb.inv_shell[e])
        r_strain += np.where(in_taper, taper_w, 0.0)
    pitch_strain = np.abs(pitch_nom * gn - 1.0)
    k_hinge = (dec.kunit_band_mask > 0).astype(np.float64)
    stress = (
        1.5 * r_strain
        + 1.6 * k_hinge
        + 0.9 * pitch_strain
        + 1.1 * dec.hairpin_mask.astype(np.float64)
        + 0.8 * dec.in_anvil.astype(np.float64)
        + 1.0 * (dec.s_cavern_id >= 0).astype(np.float64)
    )
    in_body = (dec.d_outside_um < -1500.0) & (dec.d_removed_um < -2500.0)
    stress = np.where(in_body, stress, -1.0)
    return stress, normals


def _select_nms_hotspots(
    stress: NDArray[np.float64],
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
    *,
    n_target: int,
    min_sep: float,
) -> list[int]:
    """Select top-stressed 3D interior hotspots separated by at least ``min_sep`` um."""
    chosen: list[int] = []
    for idx in np.argsort(-stress):
        ii = int(idx)
        if stress[ii] <= 0.0:
            break
        if all(
            math.sqrt(
                (float(xw[ii]) - float(xw[cj])) ** 2
                + (float(yw[ii]) - float(yw[cj])) ** 2
                + (float(zw[ii]) - float(zw[cj])) ** 2
            )
            >= min_sep
            for cj in chosen
        ):
            chosen.append(ii)
            if len(chosen) >= n_target:
                break
    return chosen if chosen else [0]


def _sample_fault_frame_and_params(
    fam: FaultFamily,
    rng: np.random.Generator,
    *,
    is_pan: bool,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    float,
    float,
    float,
    float,
    float,
    float,
]:
    """Sample dip-calibrated ``(n_hat, s_hat, e_hat, slip, half_as, half_ae, ld, gap, oh)``."""
    az = float(rng.uniform(0.0, _TWO_PI))
    ca, sa = math.cos(az), math.sin(az)
    match fam:
        case FaultFamily.TRANSVERSE:
            dip = math.radians(
                float(rng.uniform(18.0, 38.0)) if is_pan else float(rng.uniform(8.0, 22.0))
            )
            slip = float(rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 280.0))
            gap = float(rng.uniform(38.0, 105.0)) if is_pan else float(rng.uniform(55.0, 165.0))
            as_lo, as_hi = (4200.0, 8500.0) if is_pan else (7000.0, 14_000.0)
            ae_lo, ae_hi = (3200.0, 7200.0) if is_pan else (8000.0, 16_000.0)
            half_as = max(2.4 * abs(slip), float(rng.uniform(as_lo, as_hi)))
            half_ae = float(rng.uniform(ae_lo, ae_hi))
            ld = float(rng.uniform(420.0, 880.0))
        case FaultFamily.THRUST:
            dip = math.radians(float(rng.uniform(24.0, 44.0)))
            slip = float(rng.choice([-1.0, 1.0]) * (
                rng.uniform(140.0, 560.0) if is_pan else rng.uniform(420.0, 1900.0)
            ))
            gap = float(rng.uniform(35.0, 95.0)) if is_pan else float(rng.uniform(40.0, 130.0))
            as_lo, as_hi = (5500.0, 11_000.0) if is_pan else (11_000.0, 20_000.0)
            ae_lo, ae_hi = (4500.0, 9500.0) if is_pan else (12_000.0, 22_000.0)
            half_as = max(2.4 * abs(slip), float(rng.uniform(as_lo, as_hi)))
            half_ae = float(rng.uniform(ae_lo, ae_hi))
            ld = float(rng.uniform(450.0, 980.0))
        case FaultFamily.STEEP:
            dip = math.radians(float(rng.uniform(62.0, 86.0)))
            slip = float(rng.choice([-1.0, 1.0]) * (
                rng.uniform(160.0, 620.0) if is_pan else rng.uniform(300.0, 1450.0)
            ))
            gap = float(rng.uniform(45.0, 130.0)) if is_pan else float(rng.uniform(70.0, 200.0))
            half_as = max(2.4 * abs(slip), float(rng.uniform(9000.0, 18_000.0)))
            half_ae = float(rng.uniform(9500.0, 19_000.0))
            ld = float(rng.uniform(420.0, 950.0))
    # Dip measured from horizontal: dip=0 -> horizontal plane (n_hat = z_hat)
    n_v = np.array([math.sin(dip) * ca, math.sin(dip) * sa, math.cos(dip)], dtype=np.float64)
    s_v = np.array([math.cos(dip) * ca, math.cos(dip) * sa, -math.sin(dip)], dtype=np.float64)
    e_v = np.cross(n_v, s_v).astype(np.float64)
    e_v /= max(float(np.linalg.norm(e_v)), _EPS)
    oh = max(10.0 * gap, float(rng.uniform(2200.0, 4200.0)))
    return n_v, s_v, e_v, slip, half_as, half_ae, ld, gap, oh


def _trim_fault_half_span_inside_hull(
    kin: ScrollKinematics,
    origin: NDArray[np.float64],
    axis_vec: NDArray[np.float64],
    raw_half: float,
    min_half: float,
) -> float:
    """Trim fault half-span so slip decays strictly to zero 1.5 mm inside the hull."""
    fracs = np.array([-1.0, -0.75, -0.5, 0.5, 0.75, 1.0], dtype=np.float64)
    cur = raw_half
    for _ in range(4):
        pts = origin[None, :] + (cur * fracs)[:, None] * axis_vec[None, :]
        dec = inverse_decode_xyz(kin, pts[:, 0], pts[:, 1], pts[:, 2])
        if bool(np.all(dec.d_outside_um < -1500.0)):
            return max(cur, min_half)
        cur *= 0.72
    return max(cur, min_half)


def build_f_block_causal(
    kin_pre_f: ScrollKinematics,
    rng: np.random.Generator,
) -> FBlockOp:
    """Nucleate 1-2 V3 macro faults (6-octave fBm + hull-tapered slip) from stress hotspots."""
    rec = kin_pre_f.recipe
    is_pan = rec.family is MorphologyFamily.PANCAKE
    # V3 B6: keep only 1-2 macro faults; en-echelon CrackZoneOp handles local fracture bands!
    fams: list[FaultFamily] = (
        [FaultFamily.THRUST]
        if is_pan
        else [FaultFamily.THRUST, FaultFamily.STEEP]
    )
    n_probes = 1024
    r_p = rng.uniform(max(rec.r_inner_um * 1.3, 2500.0), 0.72 * rec.r_outer_um, size=n_probes)
    phi_p = rng.uniform(0.0, _TWO_PI, size=n_probes)
    z_lo = rec.active_z_lo_um + 14_000.0
    z_hi = rec.active_z_hi_um - 14_000.0
    z_p = rng.uniform(z_lo, z_hi, size=n_probes)
    xw, yw, zw = forward_map_xyz(kin_pre_f, r_p, phi_p, z_p)
    stress, _ = _score_causal_stress_probes(kin_pre_f, xw, yw, zw)
    chosen = _select_nms_hotspots(
        stress, xw, yw, zw, n_target=len(fams), min_sep=16_000.0
    )

    n_f = len(chosen)
    origins = np.zeros((n_f, 3), dtype=np.float64)
    s_hats = np.zeros((n_f, 3), dtype=np.float64)
    e_hats = np.zeros((n_f, 3), dtype=np.float64)
    n_hats = np.zeros((n_f, 3), dtype=np.float64)
    s0s = np.zeros(n_f, dtype=np.float64)
    h_as = np.zeros(n_f, dtype=np.float64)
    h_ae = np.zeros(n_f, dtype=np.float64)
    lds = np.zeros(n_f, dtype=np.float64)
    g0s = np.zeros(n_f, dtype=np.float64)
    ohs = np.zeros(n_f, dtype=np.float64)
    sc = np.zeros((n_f, 2), dtype=np.float64)
    sw = np.zeros((n_f, 2), dtype=np.float64)
    sh = np.zeros((n_f, 2), dtype=np.float64)
    k2s = np.zeros(n_f, dtype=np.float64)
    fam_arr = np.zeros(n_f, dtype=np.int32)
    r_amp = np.zeros((n_f, F_RIPPLE_OCTAVES), dtype=np.float64)
    r_k = np.zeros((n_f, F_RIPPLE_OCTAVES), dtype=np.float64)
    r_ph = np.zeros((n_f, F_RIPPLE_OCTAVES), dtype=np.float64)

    for f, ci in enumerate(chosen):
        fam = fams[f % len(fams)]
        fam_arr[f] = int(fam)
        orig = np.array([float(xw[ci]), float(yw[ci]), float(zw[ci])], dtype=np.float64)
        origins[f] = orig
        n_v, s_v, e_v, slip, has_v, hae_v, ld_v, gap, oh_v = _sample_fault_frame_and_params(
            fam, rng, is_pan=is_pan
        )
        # Trim fault footprint strictly inside hull so slip never steps the exterior silhouette
        has_t = _trim_fault_half_span_inside_hull(kin_pre_f, orig, s_v, has_v * 0.72, 2400.0)
        hae_t = _trim_fault_half_span_inside_hull(kin_pre_f, orig, e_v, hae_v * 0.72, 2400.0)
        slip_c = math.copysign(min(abs(slip), 0.38 * has_t), slip)
        n_hats[f], s_hats[f], e_hats[f] = n_v, s_v, e_v
        s0s[f], h_as[f], h_ae[f], lds[f], g0s[f], ohs[f] = (
            slip_c, has_t, hae_t, ld_v, gap, max(oh_v, 3.0 * (gap + 140.0))
        )
        sc[f] = [float(rng.uniform(-4500.0, -1800.0)), float(rng.uniform(1800.0, 4500.0))]
        sw[f] = [float(rng.uniform(1000.0, 1800.0)), float(rng.uniform(1000.0, 1800.0))]
        sh[f] = [
            float(rng.choice([-1.0, 1.0]) * rng.uniform(320.0, 700.0)),
            float(rng.choice([-1.0, 1.0]) * rng.uniform(280.0, 650.0)),
        ]
        k2s[f] = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.5e-6, 6.5e-6))
        # ripple_k_um_inv[f, 0] == 0.0 selects V3 6-octave Hurst-0.75 fBm (A1 = 250 um)!
        r_amp[f] = [float(rng.uniform(210.0, 275.0)), 0.0, 0.0]
        r_k[f] = [0.0, 0.0, 0.0]
        r_ph[f] = [0.0, 0.0, 0.0]

    return FBlockOp(
        origin_xyz=origins, s_hat=s_hats, e_hat=e_hats, n_hat=n_hats,
        slip_s0_um=s0s, half_as_um=h_as, half_ae_um=h_ae, drag_ld_um=lds,
        gap_g0_um=g0s, open_h_um=ohs, step_c_um=sc, step_w_um=sw, step_h_um=sh, curve_k2=k2s,
        family=fam_arr, ripple_amp_um=r_amp, ripple_k_um_inv=r_k, ripple_phase=r_ph,
    )


def _v5_pan_crack_basis(
    g_loc: NDArray[np.float64], rng: np.random.Generator, *, is_branch: bool = False
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Orient a V5t 0009B fissure strictly along local sheet lamination (zero geometric X cuts)."""
    gn = max(float(np.linalg.norm(g_loc)), _EPS)
    n_sh = g_loc / gn
    if float(n_sh[1]) < 0.0:
        n_sh = -n_sh
    tilt_z = (
        float(rng.uniform(-0.18, 0.18))
        if is_branch
        else float(rng.uniform(-0.06, 0.06))
    )
    tilt_x = (
        float(rng.uniform(-0.14, 0.14))
        if is_branch
        else float(rng.uniform(-0.05, 0.05))
    )
    nv = np.array(
        [float(n_sh[0]) + tilt_x, max(abs(float(n_sh[1])), 0.72), float(n_sh[2]) + tilt_z],
        dtype=np.float64,
    )
    nv /= max(float(np.linalg.norm(nv)), _EPS)
    sv = np.array([1.0, -float(nv[0]) / max(float(nv[1]), 0.25), 0.0], dtype=np.float64)
    sv /= max(float(np.linalg.norm(sv)), _EPS)
    ev = np.cross(nv, sv).astype(np.float64)
    ev /= max(float(np.linalg.norm(ev)), _EPS)
    return nv, sv, ev


def _sample_v5_pan_crack_dims(
    is_br: bool, rng: np.random.Generator
) -> tuple[float, float, float]:
    if is_br:
        return (
            float(rng.uniform(1800.0, 3200.0)),
            float(rng.uniform(1600.0, 3000.0)),
            float(rng.uniform(75.0, 145.0)),
        )
    return (
        float(rng.uniform(4400.0, 9200.0)),
        float(rng.uniform(3800.0, 8200.0)),
        float(rng.uniform(90.0, 235.0)),
    )


def build_crack_zones_causal(
    kin_pre_f: ScrollKinematics,
    rng: np.random.Generator,
) -> CrackZoneOp:
    """Build B6 no-slip en-echelon brittle crack zones on rough 6-octave fBm surfaces."""
    rec = kin_pre_f.recipe
    is_pan = rec.family is MorphologyFamily.PANCAKE
    is_v5 = rec.geometry_version is GeometryVersion.V5
    if is_v5 and not is_pan:
        z0 = np.zeros(0, dtype=np.float64)
        z03 = np.zeros((0, 3), dtype=np.float64)
        return CrackZoneOp(z03, z03, z03, z03, z0, z0, z0, z0, z0, z0)
    n_target = 9 if (is_v5 and is_pan) else (6 if is_pan else 22)
    n_probes = 1024
    r_p = rng.uniform(max(rec.r_inner_um * 1.2, 2200.0), 0.85 * rec.r_outer_um, size=n_probes)
    phi_p = rng.uniform(0.0, _TWO_PI, size=n_probes)
    z_lo = rec.active_z_lo_um + 7000.0
    z_hi = rec.active_z_hi_um - 7000.0
    z_p = rng.uniform(z_lo, z_hi, size=n_probes)
    xw, yw, zw = forward_map_xyz(kin_pre_f, r_p, phi_p, z_p)
    stress, _ = _score_causal_stress_probes(kin_pre_f, xw, yw, zw)
    chosen = _select_nms_hotspots(
        stress,
        xw,
        yw,
        zw,
        n_target=n_target,
        min_sep=5600.0 if (is_v5 and is_pan) else (6800.0 if is_pan else 6200.0),
    )
    nc = len(chosen)
    origins = np.zeros((nc, 3), dtype=np.float64)
    n_hats = np.zeros((nc, 3), dtype=np.float64)
    s_hats = np.zeros((nc, 3), dtype=np.float64)
    e_hats = np.zeros((nc, 3), dtype=np.float64)
    h_as = np.zeros(nc, dtype=np.float64)
    h_ae = np.zeros(nc, dtype=np.float64)
    bws = np.zeros(nc, dtype=np.float64)
    aps = np.zeros(nc, dtype=np.float64)
    fps = np.zeros(nc, dtype=np.float64)
    amps = np.zeros(nc, dtype=np.float64)
    for c, ci in enumerate(chosen):
        origins[c] = [float(xw[ci]), float(yw[ci]), float(zw[ci])]
    dec_o = (
        inverse_decode_xyz(kin_pre_f, origins[:, 0], origins[:, 1], origins[:, 2])
        if (is_v5 and is_pan and nc > 0)
        else None
    )
    for c in range(nc):
        if is_v5 and is_pan and dec_o is not None:
            is_br = c >= 7
            nv, sv, ev = _v5_pan_crack_basis(dec_o.grad_lam_carrier_xyz[c], rng, is_branch=is_br)
            n_hats[c], s_hats[c], e_hats[c] = nv, sv, ev
            h_as[c], h_ae[c], aps[c] = _sample_v5_pan_crack_dims(is_br, rng)
            bws[c] = float(rng.uniform(360.0, 680.0))
            fps[c] = 0.0
            amps[c] = float(rng.uniform(260.0, 480.0))
            continue
        az = float(rng.uniform(0.0, _TWO_PI))
        is_major = (not is_pan) and (not is_v5) and (c < 6)
        dip = math.radians(
            float(rng.uniform(12.0, 48.0)) if is_major else float(rng.uniform(18.0, 82.0))
        )
        ca, sa = math.cos(az), math.sin(az)
        nv = np.array([math.sin(dip) * ca, math.sin(dip) * sa, math.cos(dip)], dtype=np.float64)
        sv = np.array([math.cos(dip) * ca, math.cos(dip) * sa, -math.sin(dip)], dtype=np.float64)
        ev = np.cross(nv, sv).astype(np.float64)
        ev /= max(float(np.linalg.norm(ev)), _EPS)
        n_hats[c], s_hats[c], e_hats[c] = nv, sv, ev
        if is_pan:
            h_as[c] = float(rng.uniform(3500.0, 7800.0))
            h_ae[c] = float(rng.uniform(2800.0, 6200.0))
            bws[c] = float(rng.uniform(460.0, 840.0))
            aps[c] = float(rng.uniform(65.0, 170.0))
            fps[c] = float(rng.uniform(0.04, 0.14))
            amps[c] = float(rng.uniform(260.0, 440.0))
        elif is_v5:
            h_as[c] = float(rng.uniform(2400.0, 5200.0))
            h_ae[c] = float(rng.uniform(2200.0, 4600.0))
            bws[c] = float(rng.uniform(360.0, 680.0))
            aps[c] = float(rng.uniform(85.0, 180.0))
            fps[c] = 0.0
            amps[c] = float(rng.uniform(240.0, 420.0))
        elif is_major:
            # Wide propagating scalloped brittle crack across whole multi-sheet section
            h_as[c] = float(rng.uniform(7500.0, 15_000.0))
            h_ae[c] = float(rng.uniform(6500.0, 13_000.0))
            bws[c] = float(rng.uniform(700.0, 1350.0))
            aps[c] = float(rng.uniform(220.0, 580.0))
            fps[c] = float(rng.uniform(0.06, 0.28))
            amps[c] = float(rng.uniform(420.0, 760.0))
        else:
            h_as[c] = float(rng.uniform(4200.0, 10_500.0))
            h_ae[c] = float(rng.uniform(3500.0, 8800.0))
            bws[c] = float(rng.uniform(480.0, 920.0))
            aps[c] = float(rng.uniform(105.0, 250.0))
            fps[c] = float(rng.uniform(0.08, 0.38))
            amps[c] = float(rng.uniform(280.0, 500.0))
    return CrackZoneOp(
        origin_xyz=origins, n_hat=n_hats, s_hat=s_hats, e_hat=e_hats,
        half_as_um=h_as, half_ae_um=h_ae, band_w_um=bws,
        aperture_um=aps, fill_prob=fps, fbm_amp_um=amps,
    )
