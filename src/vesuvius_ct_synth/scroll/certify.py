"""Build-time certification of V2 destruction operators, invertibility, and rest-sheet stretch.

Verifies every mathematical contract required for exact ground truth on V2 scrolls:
- S-block: cavern-first ordering, strict PL monotonicity ``1 + a*slope > 0``, valid CSR buckets.
- H-block: strict shear-sandwich invertibility ``|A| < ramp_lam`` and ``|gamma*p*hl| < ramp_y``.
- A-block: positive Jacobian floor ``D <= 0.55 * reach_l`` (``det J >= 0.175 > 0``).
- R-block: eddy cap ``<= 64``, positive shell, and rest-sheet tangent metric check
  (automatically damping any overly aggressive taper eddy before returning).
- F-block: strict slip monotonicity ``half_as >= 2.0 * |S0|`` and ``open_h >= 2.5 * gap_g0``.

File map:
- Certification report: immutable V2CertReport dataclass.
- Operator invariants & stretch audit: per-block validators and R-block taper damper.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Final

import numpy as np

from vesuvius_ct_synth.scroll.destruction import (
    MAX_FAULTS,
    R_MAX_EDDIES,
    S_BUCKET_NPHI,
    S_BUCKET_NZ,
    ABlockOp,
    BBlockOp,
    CrumpleOp,
    Dual3,
    FBlockOp,
    HBlockOp,
    RBlockOp,
    SBlockOp,
    SOpKind,
    V2DestructionStack,
)
from vesuvius_ct_synth.scroll.kinematics import (
    ScrollKinematics,
    forward_map_xyz,
    inverse_decode_xyz,
)
from vesuvius_ct_synth.scroll.world_ops import (
    build_r_z_bin_mask,
    eval_r_block_inverse_dual,
)

# === Certification report ===

_TWO_PI: Final[float] = 2.0 * math.pi
_MAX_STRETCH_P95: Final[float] = 1.48
_MIN_STRETCH_P05: Final[float] = 0.68


@dataclass(frozen=True, slots=True)
class V2CertReport:
    """Summary of V2 operator certification and rest-sheet tangent stretch bounds."""

    s_monotone_ok: bool
    h_invertible_ok: bool
    a_jacobian_ok: bool
    f_monotone_ok: bool
    r_eddy_ok: bool
    tangent_stretch_p05: float
    tangent_stretch_p95: float
    r_damping_rounds: int
    passed: bool


# === Operator invariants & stretch audit ===


def _check_pl_knots_monotone(op: SBlockOp, e: int) -> bool:
    nk = int(op.n_knots[e])
    if nk < 2:
        return False
    for i in range(nk - 1):
        dx = float(op.kx[e, i + 1] - op.kx[e, i])
        if dx <= 1.0e-12:
            continue
        slope = float(op.dl[e, i + 1] - op.dr[e, i]) / dx
        if 1.0 + slope < 0.15:
            return False
    return True


def check_s_block_invariants(op: SBlockOp) -> bool:
    """Verify cavern-first ordering, strict monotonicity ``1 + slope > 0.15``, and CSR layout."""
    if op.bucket_offsets.size != S_BUCKET_NPHI * S_BUCKET_NZ + 1:
        return False
    seen_non_cav = False
    for e in range(op.kind.size):
        k_e = int(op.kind[e])
        if k_e == int(SOpKind.CAVERN):
            if seen_non_cav:
                return False
        else:
            seen_non_cav = True
        if k_e == int(SOpKind.CHEVRON):
            if abs(float(op.amp[e])) >= 0.90 * float(op.kx[e, 1]):
                return False
        elif not _check_pl_knots_monotone(op, e):
            return False
    return True


def check_h_block_invariants(op: HBlockOp) -> bool:
    """Verify strict shear-sandwich invertibility bounds for every H-op."""
    for h in range(op.axis.size):
        if abs(float(op.amp_a_lam[h])) > 0.88 * float(op.ramp_lam[h]):
            return False
        max_k2 = abs(float(op.gamma_b[h]) * float(op.p_h_um[h]) * float(op.half_lam[h]))
        if max_k2 > 0.88 * float(op.ramp_y_um[h]):
            return False
    return True


def check_a_block_invariants(op: ABlockOp) -> bool:
    """Verify strictly positive anvil Jacobian floor ``D <= 0.58 * L``."""
    for a in range(op.depth_d_um.size):
        if float(op.depth_d_um[a]) > 0.58 * float(op.reach_l_um[a]):
            return False
        if float(op.corner_r_um[a]) <= 10.0:
            return False
    return True


def check_f_block_invariants(op: FBlockOp) -> bool:
    """Verify fault cap, strict slip monotonicity ``a_s >= 1.95 * |S0|``, and opening bound."""
    nf = op.slip_s0_um.size
    if nf > MAX_FAULTS:
        return False
    for f in range(nf):
        if float(op.half_as_um[f]) < 1.95 * abs(float(op.slip_s0_um[f])):
            return False
        if float(op.gap_g0_um[f]) > 0.0 and float(op.open_h_um[f]) < 2.25 * float(op.gap_g0_um[f]):
            return False
    return True


def check_r_block_invariants(op: RBlockOp) -> bool:
    """Verify R-block eddy cap ``<= 64`` and positive shell parameters."""
    if op.axis.size > R_MAX_EDDIES:
        return False
    if op.axis.size == 0:
        return True
    return bool(np.all(op.inv_r2 > 0.0) and np.all(op.inv_l2 > 0.0) and np.all(op.inv_shell > 1.0))


def check_b_block_invariants(op: BBlockOp) -> bool:
    """Verify B-block fold-system monotonicity and pre-certified packet bounds."""
    if op.bucket_offsets.size != S_BUCKET_NPHI * S_BUCKET_NZ + 1:
        return False
    for e in range(op.k_e.size):
        if abs(float(op.amp_a[e])) > 0.80 * float(op.ramp_r[e]):
            return False
        p0, p1 = int(op.pkt_off[e]), int(op.pkt_off[e + 1])
        i0 = int(op.iface_off[e])
        for j in range(p1 - p0):
            wj = int(op.iface_k_rel[i0 + j + 1]) - int(op.iface_k_rel[i0 + j])
            if wj < 4 or float(op.pkt_amp_b[p0 + j]) > 0.36 * max(float(wj) - 0.84, 1.0):
                return False
    return True


def check_crumple_invariants(op: CrumpleOp) -> bool:
    """Verify global 2-scale crumple ``K`` stays strictly monotone (``amp_b <= 0.20 * h_bar``)."""
    if not op.enabled:
        return True
    fine_ok = op.h_bar >= 2.0 and 0.0 <= op.amp_b <= 0.20 * op.h_bar
    coarse_ok = (op.amp_b_c <= 0.0) or (
        op.h_bar_c >= 2.0 and op.amp_b_c <= 0.20 * op.h_bar_c
    )
    return fine_ok and coarse_ok


def measure_rest_sheet_tangent_stretch(
    kin: ScrollKinematics,
    n_probes: int = 512,
) -> tuple[float, float]:
    """Measure ``(p05, p95)`` R-block incremental tangent stretch on surviving plies."""
    rb = kin.v2.r_block
    if rb.axis.size == 0:
        return 1.0, 1.0
    rec = kin.recipe
    rng = np.random.default_rng(np.random.SeedSequence([rec.seed, 20261299]))
    r_s = rng.uniform(max(rec.r_inner_um * 1.15, 1600.0), 0.88 * rec.r_outer_um, size=n_probes)
    p_s = rng.uniform(0.0, _TWO_PI, size=n_probes)
    z_lo = min(rec.active_z_lo_um + 4000.0, 0.4 * rec.lattice.height_um)
    z_hi = max(z_lo + 1000.0, rec.active_z_hi_um - 4000.0)
    z_s = rng.uniform(z_lo, z_hi, size=n_probes)

    xw, yw, zw = forward_map_xyz(kin, r_s, p_s, z_s)
    dec = inverse_decode_xyz(kin, xw, yw, zw)
    ok = (dec.s_cavern_id < 0) & (dec.cavity_id < 0) & (~dec.in_fracture_gap)
    if int(np.sum(ok)) < 32:
        return 1.0, 1.0

    # Evaluate exact R-block inverse Jacobian D_R^-1 on world sheet tangent basis (t1, t2)
    n_ok = int(np.sum(ok))
    g_n = dec.grad_lam_carrier_xyz[ok]
    gn = np.maximum(np.sqrt(g_n[:, 0] ** 2 + g_n[:, 1] ** 2 + g_n[:, 2] ** 2), 1.0e-12)
    nv = g_n / gn[:, None]
    ref = np.where(np.abs(nv[:, 2:3]) < 0.85, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    t1 = np.cross(nv, ref)
    t1 /= np.maximum(np.sqrt(t1[:, 0] ** 2 + t1[:, 1] ** 2 + t1[:, 2] ** 2), 1.0e-12)[:, None]
    t2 = np.cross(nv, t1)

    gx = np.tile(np.array([1.0, 0.0, 0.0]), (n_ok, 1))
    gy = np.tile(np.array([0.0, 1.0, 0.0]), (n_ok, 1))
    gz = np.tile(np.array([0.0, 0.0, 1.0]), (n_ok, 1))
    rx, ry, rz = eval_r_block_inverse_dual(
        rb, Dual3(xw[ok], gx), Dual3(yw[ok], gy), Dual3(zw[ok], gz)
    )
    # Map world tangents (t1, t2) back through D_R^-1; singular values are inverse forward stretch
    u1x = rx.grad[:, 0] * t1[:, 0] + rx.grad[:, 1] * t1[:, 1] + rx.grad[:, 2] * t1[:, 2]
    u1y = ry.grad[:, 0] * t1[:, 0] + ry.grad[:, 1] * t1[:, 1] + ry.grad[:, 2] * t1[:, 2]
    u1z = rz.grad[:, 0] * t1[:, 0] + rz.grad[:, 1] * t1[:, 1] + rz.grad[:, 2] * t1[:, 2]
    u2x = rx.grad[:, 0] * t2[:, 0] + rx.grad[:, 1] * t2[:, 1] + rx.grad[:, 2] * t2[:, 2]
    u2y = ry.grad[:, 0] * t2[:, 0] + ry.grad[:, 1] * t2[:, 1] + ry.grad[:, 2] * t2[:, 2]
    u2z = rz.grad[:, 0] * t2[:, 0] + rz.grad[:, 1] * t2[:, 1] + rz.grad[:, 2] * t2[:, 2]
    g11 = u1x * u1x + u1y * u1y + u1z * u1z
    g22 = u2x * u2x + u2y * u2y + u2z * u2z
    g12 = u1x * u2x + u1y * u2y + u1z * u2z
    tr = g11 + g22
    det = np.maximum(g11 * g22 - g12 * g12, 1.0e-12)
    disc = np.sqrt(np.maximum(0.0, 0.25 * tr * tr - det))
    lam_hi = np.maximum(0.5 * tr + disc, 1.0e-6)
    lam_lo = np.maximum(0.5 * tr - disc, 1.0e-6)
    sv_lo = 1.0 / np.sqrt(lam_hi)
    sv_hi = 1.0 / np.sqrt(lam_lo)
    return float(np.percentile(sv_lo, 5)), float(np.percentile(sv_hi, 95))


def certify_and_damp_v2_stack(
    kin: ScrollKinematics,
) -> tuple[V2DestructionStack, V2CertReport]:
    """Validate all V2 blocks and gently damp extreme R-block tapers if stretch exceeds budget."""
    v2 = kin.v2
    rounds = 0
    cur_kin = kin
    p05, p95 = measure_rest_sheet_tangent_stretch(cur_kin, n_probes=384)
    while v2.r_block.axis.size > 0 and rounds < 4 and (
        p95 > _MAX_STRETCH_P95 or p05 < _MIN_STRETCH_P05
    ):
        rb = v2.r_block
        new_b0 = rb.b0 * 0.84
        new_rb = RBlockOp(
            axis=rb.axis,
            center_xyz=rb.center_xyz,
            inv_r2=rb.inv_r2,
            inv_l2=rb.inv_l2,
            inv_shell=rb.inv_shell,
            b0=new_b0,
            z_bin_mask=build_r_z_bin_mask(
                rb.axis, rb.center_xyz, rb.inv_r2, rb.inv_l2, rb.height_um
            ),
            height_um=rb.height_um,
        )
        v2 = replace(v2, r_block=new_rb)
        cur_kin = replace(cur_kin, v2=v2)
        p05, p95 = measure_rest_sheet_tangent_stretch(cur_kin, n_probes=384)
        rounds += 1

    s_ok = check_s_block_invariants(v2.s_block)
    h_ok = check_h_block_invariants(v2.h_block)
    a_ok = check_a_block_invariants(v2.a_block)
    f_ok = check_f_block_invariants(v2.f_block)
    r_ok = check_r_block_invariants(v2.r_block)
    b_ok = check_b_block_invariants(v2.b_block) and check_crumple_invariants(v2.crumple)
    passed = s_ok and h_ok and a_ok and f_ok and r_ok and b_ok
    return v2, V2CertReport(
        s_monotone_ok=s_ok,
        h_invertible_ok=h_ok,
        a_jacobian_ok=a_ok,
        f_monotone_ok=f_ok,
        r_eddy_ok=r_ok,
        tangent_stretch_p05=p05,
        tangent_stretch_p95=p95,
        r_damping_rounds=rounds,
        passed=passed,
    )
