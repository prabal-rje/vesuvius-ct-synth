"""V2 procedural destruction generators for P2 (S-block), P3 (M1/stripping), and P4 (H/A/R/F).

Builds physically grounded, strictly invertible destruction stacks for both ``PHerc0814``-class
crushed cylinders and ``PHerc0009B``-class open flattened stacks:
- P3: Eccentric off-center nested ellipses (3-5x pitch ratio), open slit-eye 0009B stack,
  closed-form ``O1'`` tensor B-spline, and asymmetric ``Q_strip(phi, z)`` / ``r_core(phi, z)``.
- P2: Cavern-first ``S-block`` (sheet-following arched caverns on shared ``beta`` boundaries,
  bimodal fused/loose packet pairs, XY kink chevrons, and continuous axial Z-corrugation waves)
  indexed by an exact ``64 x 128`` CSR bucket grid.
- P4: ``H-block`` (XY hairpins + macro full-width 45-90 deg axial Z-telescoping soda-can
  collapses + face-on weave pockets), ``A-block`` (4-anvil X-pinch cloverleaf + omega fjords +
  macro Z-wedge side-cut bite-notches), ``R-block`` (5-layer reversible rotational-eddy
  cascade with ``det D == 1``), and **causal** ``F-block`` stepped faults nucleated directly
  from peak post-(S+H+A+R) shear/hinge/cavern stress hotspots.

File map:
- P3 carrier & stripping: eccentric ellipses, O1' tensor B-spline fit, Q_strip & r_core grids.
- P2 S-block builder: cavern-first placement, fused/loose packets, XY & Z chevrons, CSR buckets.
- P4 world & stack folds: H-block, A-block, R-block eddies, and causal F-block stepped faults.
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import (
    B_MAX_SYSTEMS,
    CRUMPLE_CALM_MODES,
    O1P_NR_CTRL,
    O1P_NZ_CTRL,
    S_BUCKET_NPHI,
    S_BUCKET_NZ,
    STRIP_NPHI,
    STRIP_NZ,
    ABlockOp,
    BBlockOp,
    CrumpleOp,
    HBlockOp,
    HOpAxis,
    O1PrimeOp,
    RBlockOp,
    SBlockOp,
    SOpKind,
    StrippingOp,
)
from vesuvius_ct_synth.scroll.kinematics import (
    CenterlineOp,
    RadialCrushOp,
    eval_bspline_1d,
    eval_crush_u_grid,
)
from vesuvius_ct_synth.scroll.spec import (
    ANGULAR_GRID_COUNT,
    DeformationRung,
    GeometryVersion,
    MorphologyFamily,
    ScrollRecipe,
)
from vesuvius_ct_synth.scroll.v3_buckling import eval_fbm_2d_6oct_scalar
from vesuvius_ct_synth.scroll.world_ops import build_r_z_bin_mask
from vesuvius_ct_synth.stateless_fields import FieldChannel

# === Constants ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12


def _wrap_angle_diff(a: float) -> float:
    return math.remainder(a, _TWO_PI)


def _closed_perimeter_xy(x: NDArray[np.float64], y: NDArray[np.float64]) -> float:
    dx = np.roll(x, -1) - x
    dy = np.roll(y, -1) - y
    return float(np.sum(np.hypot(dx, dy)))


def _ellipse_semi_major_for_perimeter(
    target_perim: float,
    aspect_b_over_a: float,
    *,
    super_exp: float = 2.0,
) -> float:
    chi = np.linspace(0.0, _TWO_PI, ANGULAR_GRID_COUNT, endpoint=False, dtype=np.float64)
    rho = max(0.03, min(1.0, aspect_b_over_a))
    ca = np.abs(np.cos(chi))
    sa = np.abs(np.sin(chi))
    if super_exp <= 2.01:
        r_unit = rho / np.sqrt((rho * ca) ** 2 + sa**2)
    else:
        r_unit = 1.0 / np.power(
            np.power(ca, super_exp) + np.power(sa / rho, super_exp), 1.0 / super_exp
        )
    p_unit = _closed_perimeter_xy(r_unit * np.cos(chi), r_unit * np.sin(chi))
    return target_perim / max(p_unit, _EPS)


# === P3 carrier & stripping ===


def build_eccentric_nested_ellipses(
    r_knots: NDArray[np.float64],
    aspect_z: float,
    psi_z: float,
    *,
    turns_per_interval: float,
    w_floor_um: float,
    ecc_offset_frac: float,
    ecc_angle_rad: float,
    is_pancake: bool,
    super_exp_pancake: float = 5.0,
) -> tuple[NDArray[np.float64], float, float]:
    """Build nested eccentric ellipses (0814) or flat-flank superellipse stack (0009B)."""
    chi = np.linspace(0.0, _TWO_PI, ANGULAR_GRID_COUNT, endpoint=False, dtype=np.float64)
    k_r = r_knots.size
    e_knots = np.empty((k_r, ANGULAR_GRID_COUNT), dtype=np.float64)
    min_inc = 1.04 * w_floor_um * turns_per_interval

    if is_pancake:
        # Flat-flank superellipse slit-eye stack: exposes >= 60% face-on weave on XZ!
        ca = np.abs(np.cos(chi - psi_z))
        sa = np.abs(np.sin(chi - psi_z))
        p_se = super_exp_pancake
        inv_p = 1.0 / p_se
        for j in range(k_r):
            frac = float(j) / float(k_r - 1)
            rho_j = max(0.028, aspect_z * (0.16 + 0.84 * (frac**0.85)))
            p_j = 2.0 + (p_se - 2.0) * (frac**0.55)
            inv_pj = 1.0 / p_j
            a_j = _ellipse_semi_major_for_perimeter(
                _TWO_PI * float(r_knots[j]), rho_j, super_exp=p_j
            )
            b_j = a_j * rho_j
            if j > 0:
                prev_a = float(np.max(e_knots[j - 1]))
                prev_b = float(np.min(e_knots[j - 1]))
                a_j = max(a_j, prev_a + min_inc)
                b_j = max(b_j, prev_b + min_inc)
            e_knots[j] = 1.0 / np.power(
                np.power(ca / a_j, p_j) + np.power(sa / b_j, p_j), inv_pj
            )
            _ = inv_p
        return e_knots, 0.0, 0.0

    # PHerc0814: strongly off-center nested ellipses (origin = eccentric core, 3-4x pitch ratio!)
    ca = np.cos(chi - psi_z)
    sa = np.sin(chi - psi_z)
    dx_dir = math.cos(ecc_angle_rad - psi_z)
    dy_dir = math.sin(ecc_angle_rad - psi_z)
    hull_dx = 0.0
    hull_dy = 0.0
    for j in range(k_r):
        frac = float(j) / float(k_r - 1)
        rho_j = max(0.38, min(1.0, 1.0 - (1.0 - aspect_z) * (0.42 + 0.58 * frac)))
        a_j = _ellipse_semi_major_for_perimeter(_TWO_PI * float(r_knots[j]), rho_j)
        b_j = a_j * rho_j
        # Center shifts smoothly along ecc_angle_rad while guaranteeing strict containment
        d_raw = ecc_offset_frac * min(a_j, b_j) * (frac**1.05)
        if j > 0:
            # Ensure minimum clearance >= min_inc on the tight (near) side
            d_cap = max(0.0, b_j - float(np.min(e_knots[j - 1])) - min_inc * 1.15)
            d_j = min(d_raw, 0.52 * min(a_j, b_j), max(0.0, d_cap))
        else:
            d_j = 0.0
        xc_l = d_j * dx_dir
        yc_l = d_j * dy_dir
        # Polar ray intersection with ellipse ((r*ca - xc)/a)^2 + ((r*sa - yc)/b)^2 = 1
        qa = (ca / a_j) ** 2 + (sa / b_j) ** 2
        qb = -2.0 * ((ca * xc_l) / (a_j * a_j) + (sa * yc_l) / (b_j * b_j))
        qc = (xc_l / a_j) ** 2 + (yc_l / b_j) ** 2 - 1.0
        disc = np.maximum(qb * qb - 4.0 * qa * qc, 1.0e-12)
        r_j = (-qb + np.sqrt(disc)) / (2.0 * qa)
        if j > 0:
            r_j = np.maximum(r_j, e_knots[j - 1] + min_inc)
        e_knots[j] = r_j
        if j == k_r - 1:
            hull_dx = d_j * math.cos(ecc_angle_rad)
            hull_dy = d_j * math.sin(ecc_angle_rad)
    return e_knots, hull_dx, hull_dy


def build_o1_prime(
    recipe: ScrollRecipe,
    crush: RadialCrushOp,
) -> O1PrimeOp:
    """Fit closed-form ``O1'`` ``(8, 18, 15)`` tensor B-spline to equalize eccentric arc length."""
    chi = np.linspace(0.0, _TWO_PI, ANGULAR_GRID_COUNT, endpoint=False, dtype=np.float64)
    dchi = _TWO_PI / float(ANGULAR_GRID_COUNT)
    rk = crush.r_knots_um
    hr = np.empty_like(rk)
    hr[0] = rk[0]
    hr[1:] = np.diff(rk)
    r_max = recipe.r_outer_um * 1.05
    h_um = recipe.lattice.height_um
    r_grid = np.linspace(0.0, r_max, O1P_NR_CTRL, dtype=np.float64)
    z_grid = np.linspace(0.0, h_um, O1P_NZ_CTRL, dtype=np.float64)
    coeffs = np.zeros((8, O1P_NR_CTRL, O1P_NZ_CTRL), dtype=np.float64)

    for iz in range(O1P_NZ_CTRL):
        zv = np.full(ANGULAR_GRID_COUNT, float(z_grid[iz]), dtype=np.float64)
        u_z, _, _ = eval_crush_u_grid(crush, chi, zv)
        g_z = np.cumsum(np.exp(u_z) * hr[None, :], axis=1)  # (N_chi, K_r)
        for ir in range(O1P_NR_CTRL):
            r_target = float(r_grid[ir])
            k_idx = int(np.argmin(np.abs(rk - r_target)))
            rw = g_z[:, k_idx]
            xw = rw * np.cos(chi)
            yw = rw * np.sin(chi)
            ds = np.hypot(np.roll(xw, -1) - xw, np.roll(yw, -1) - yw)
            s_cum = np.concatenate([[0.0], np.cumsum(ds[:-1])])
            phi_arc = _TWO_PI * (s_cum / max(float(np.sum(ds)), _EPS))
            # Residual delta(chi) = phi_arc - chi (periodic) -> fit harmonics m = 1..4
            delta = phi_arc - chi
            delta = delta - float(np.mean(delta))
            a_m = np.zeros(4, dtype=np.float64)
            b_m = np.zeros(4, dtype=np.float64)
            for mi in range(4):
                mf = float(mi + 1)
                a_m[mi] = (2.0 / _TWO_PI) * float(np.sum(delta * np.sin(mf * chi)) * dchi)
                b_m[mi] = (2.0 / _TWO_PI) * float(np.sum(delta * np.cos(mf * chi)) * dchi)
            # Certify strict monotonicity sum_{m=1..4} m * hypot(a_m, b_m) <= 0.72
            bound = float(np.sum(np.arange(1, 5, dtype=np.float64) * np.hypot(a_m, b_m)))
            if bound > 0.72:
                sc = 0.72 / bound
                a_m *= sc
                b_m *= sc
            coeffs[0:4, ir, iz] = a_m
            coeffs[4:8, ir, iz] = b_m
    return O1PrimeOp(enabled=True, coeffs=coeffs, r_max_um=r_max, height_um=h_um)


def _periodic_fbm_strip_grid(
    seed: int,
    salt: int,
    phis: NDArray[np.float64],
    zs_um: NDArray[np.float64],
    r_ring_um: float,
    a1_val: float,
) -> NDArray[np.float64]:
    """Evaluate 2pi-periodic 6-octave C1 fBm roughness on ``(STRIP_NZ, STRIP_NPHI)``."""
    nz, nphi = zs_um.size, phis.size
    out = np.empty((nz, nphi), dtype=np.float64)
    cp = np.cos(phis) * r_ring_um
    sp = np.sin(phis) * r_ring_um
    for iz in range(nz):
        zv = float(zs_um[iz])
        for ip in range(nphi):
            v1, _, _ = eval_fbm_2d_6oct_scalar(
                seed, FieldChannel.V3_EDGE_FBM, salt, float(cp[ip]), zv, a1_val
            )
            v2, _, _ = eval_fbm_2d_6oct_scalar(
                seed, FieldChannel.V3_EDGE_FBM, salt + 13, float(sp[ip]), zv, 0.72 * a1_val
            )
            out[iz, ip] = 0.82 * (v1 + v2)
    return out


def build_stripping_op(
    recipe: ScrollRecipe,
    rng: np.random.Generator,
) -> StrippingOp:
    """Build asymmetric outer-wrap stripping ``Q_strip(phi, z)`` and localized ``r_core``."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    phis = np.linspace(0.0, _TWO_PI, STRIP_NPHI, endpoint=False, dtype=np.float64)
    zs = np.linspace(0.0, 1.0, STRIP_NZ, dtype=np.float64)
    zs_um = zs * recipe.lattice.height_um
    q_max = float(recipe.n_turns) - 1.2
    q_grid = np.full((STRIP_NZ, STRIP_NPHI), q_max, dtype=np.float64)
    r_grid = np.zeros((STRIP_NZ, STRIP_NPHI), dtype=np.float64)

    if is_pan:
        # Asymmetric right-wing break PLUS deep narrow left-tip fray wedges (no closed oval loop!)
        for s_i in range(5):
            is_left = s_i >= 3
            p0 = (
                math.pi + float(rng.uniform(-0.26, 0.26))
                if is_left
                else float(rng.uniform(-0.82, 0.82))
            )
            w_p = float(rng.uniform(0.18, 0.34)) if is_left else float(rng.uniform(0.32, 0.72))
            z0 = float(rng.uniform(0.10, 0.90))
            w_z = float(rng.uniform(0.32, 0.78))
            depth = float(rng.uniform(9.0, 16.0)) if is_left else float(rng.uniform(5.0, 11.0))
            dp = np.arctan2(np.sin(phis - p0), np.cos(phis - p0))
            ep = np.exp(-0.5 * (dp / w_p) ** 2)
            ez = np.exp(-0.5 * ((zs - z0) / w_z) ** 2)
            q_grid -= depth * ez[:, None] * ep[None, :]
        # Non-periodic 6-octave fBm organic drift (zero sinusoidal sawtooth!)
        rough_p = _periodic_fbm_strip_grid(recipe.seed, 17, phis, zs_um, 12_000.0, 0.85)
        q_grid = np.clip(q_grid + rough_p, float(recipe.n_turns) * 0.42, q_max)
    else:
        is_v5 = recipe.geometry_version is GeometryVersion.V5
        # PHerc0814: 4 broad asymmetric stripping zones + 2 concave exterior zones
        for s_i in range(6):
            p0 = float(rng.uniform(0.0, _TWO_PI))
            is_notch = s_i >= 4
            if is_v5 and is_notch:
                w_p = float(rng.uniform(0.45, 0.85))
                depth = float(rng.uniform(8.0, 15.0))
            else:
                w_p = float(rng.uniform(0.28, 0.56)) if is_notch else float(rng.uniform(0.42, 1.05))
                depth = (
                    float(rng.uniform(16.0, 26.0))
                    if is_notch
                    else (
                        float(rng.uniform(10.0, 24.0))
                        if s_i < 2
                        else float(rng.uniform(7.0, 16.0))
                    )
                )
            z0 = float(rng.uniform(0.18, 0.82)) if is_notch else float(rng.uniform(0.12, 0.88))
            if is_v5 and is_notch:
                w_z = float(rng.uniform(0.18, 0.32))
            else:
                w_z = (
                    float(rng.uniform(0.055, 0.095))
                    if is_notch
                    else float(rng.uniform(0.18, 0.46))
                )
            p_drift = (
                float(rng.uniform(-0.35, 0.35)) if is_notch else float(rng.uniform(-0.55, 0.55))
            )
            p_z = p0 + p_drift * (zs - z0)
            dp = np.arctan2(
                np.sin(phis[None, :] - p_z[:, None]),
                np.cos(phis[None, :] - p_z[:, None]),
            )
            ep = np.exp(-0.5 * (dp / w_p) ** 2)
            ez = np.exp(-0.5 * ((zs - z0) / w_z) ** 2)[:, None]
            q_grid -= depth * ez * ep
        rough_8 = _periodic_fbm_strip_grid(recipe.seed, 31, phis, zs_um, 16_000.0, 2.35)
        q_grid = np.clip(q_grid + rough_8, float(recipe.n_turns) * 0.54, q_max)

        # Organic core breccia pods along Z (V5r: wide asymmetric triangular central cleft on 0814)
        th_c = float(rng.uniform(0.0, _TWO_PI))
        z_pod1 = float(rng.uniform(0.49, 0.53))
        w_pod1 = float(rng.uniform(0.048, 0.068))
        r_pod1 = float(rng.uniform(1050.0, 1550.0) if is_v5 else rng.uniform(1160.0, 1340.0))
        z_pod2 = float(rng.uniform(0.64, 0.70))
        w_pod2 = float(rng.uniform(0.045, 0.065))
        r_pod2 = float(rng.uniform(1050.0, 1650.0) if is_v5 else rng.uniform(1180.0, 1480.0))
        z_env = r_pod1 * np.exp(-0.5 * ((zs - z_pod1) / w_pod1) ** 2) + r_pod2 * np.exp(
            -0.5 * ((zs - z_pod2) / w_pod2) ** 2
        )
        if is_v5:
            p_mod = (
                1.0
                + 0.45 * np.cos(3.0 * (phis - th_c))
                + 0.25 * np.cos(2.0 * (phis - th_c + 0.7))
            )
            r_raw = z_env[:, None] * p_mod[None, :]
            r_grid = np.where(r_raw >= 240.0, np.clip(r_raw, 240.0, 2100.0), 0.0)
        else:
            p_mod = (
                1.0
                + 0.24 * np.cos(2.0 * (phis - th_c))
                + 0.12 * np.sin(3.0 * phis + float(rng.uniform(0.0, _TWO_PI)))
            )
            r_raw = z_env[:, None] * p_mod[None, :]
            r_grid = np.where(r_raw >= 260.0, np.clip(r_raw, 260.0, 1850.0), 0.0)

    z0_i = np.zeros(0, dtype=np.int32)
    z0_f = np.zeros(0, dtype=np.float64)
    return StrippingOp(
        enabled=True,
        q_strip_grid=q_grid,
        r_core_grid=r_grid,
        height_um=recipe.lattice.height_um,
        tear_k0=z0_i,
        tear_k1=z0_i,
        tear_u0_um=z0_f,
        tear_phi0_rad=z0_f,
        tear_stagger_um=z0_f,
        tear_z_lo_um=z0_f,
        tear_z_hi_um=z0_f,
        tear_keep_below=z0_i,
        tear_jitter_um=z0_f,
    )


# === P2 S-block builder ===


def _build_s_csr_buckets(
    phi_e: NDArray[np.float64],
    z_e: NDArray[np.float64],
    dphi_e: NDArray[np.float64],
    dz_e: NDArray[np.float64],
    height_um: float,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Build exact ``64 x 128`` CSR bucket grid storing S-op indices in ascending global order."""
    n_cells = S_BUCKET_NPHI * S_BUCKET_NZ
    buckets: list[list[int]] = [[] for _ in range(n_cells)]
    dphi_bin = _TWO_PI / float(S_BUCKET_NPHI)
    dz_bin = max(height_um, 1.0) / float(S_BUCKET_NZ)
    for e in range(phi_e.size):
        pe = float(phi_e[e])
        ze = float(z_e[e])
        dp = float(dphi_e[e])
        dz = float(dz_e[e])
        iz0 = max(0, int(math.floor((ze - dz) / dz_bin)))
        iz1 = min(S_BUCKET_NZ - 1, int(math.floor((ze + dz) / dz_bin)))
        if dp >= math.pi - 1.0e-3:
            p_bins = range(S_BUCKET_NPHI)
        else:
            p_bins = [
                ip
                for ip in range(S_BUCKET_NPHI)
                if abs(_wrap_angle_diff((float(ip) + 0.5) * dphi_bin - pe)) <= dp + dphi_bin
            ]
        for ip in p_bins:
            row = ip * S_BUCKET_NZ
            for iz in range(iz0, iz1 + 1):
                buckets[row + iz].append(e)

    offsets = np.zeros(n_cells + 1, dtype=np.int32)
    flat_ids: list[int] = []
    for c in range(n_cells):
        flat_ids.extend(buckets[c])
        offsets[c + 1] = np.int32(len(flat_ids))
    return offsets, np.asarray(flat_ids, dtype=np.int32)


_SElemRow = tuple[
    int, int, float, float, float, float, float, int,
    list[float], list[float], list[float], float, float, float, float, int,
]
_HRow = tuple[
    int, float, float, float, float, float, float, float, float, float, float, float, float
]
_RLayerSpec = tuple[int, float, float, float, float, float, float, float]


def _in_breccia_infiltration_zone(z_e: float, height_um: float) -> bool:
    """Return True where pyroclastic ash infiltrated from the exposed open ends of the scroll."""
    zf = z_e / max(height_um, 1.0)
    return zf <= 0.28 or zf >= 0.56


def _append_infiltrated_breccia_caverns(
    elems: list[_SElemRow],
    placed: list[tuple[int, float, float, float, float]],
    recipe: ScrollRecipe,
    rng: np.random.Generator,
) -> None:
    """Place azimuthally broad volcanic ash infiltration pockets in exposed lower/upper zones."""
    h_um = recipe.lattice.height_um
    p_nom = recipe.nominal_pitch_um
    phi_base = float(rng.uniform(0.0, _TWO_PI))
    # Two opposite C2-smooth lower crescent rings (dphi=pi => zero seam!) + 2 upper pockets
    specs = (
        (0.65, 0.70, phi_base, 26, math.pi, math.pi, 3.2, 3.8, 4900.0, 6400.0),
        (0.65, 0.70, phi_base + math.pi, 54, math.pi, math.pi, 2.8, 3.4, 4800.0, 6200.0),
        (0.15, 0.25, phi_base + 0.45, 36, 1.05, 1.30, 3.8, 4.8, 5400.0, 7400.0),
        (0.15, 0.25, phi_base + 0.45 + math.pi, 72, 1.05, 1.30, 3.8, 4.8, 5400.0, 7400.0),
    )
    k_cap = max(18, recipe.n_turns - 16)
    for zf_lo, zf_hi, p_ctr, k_band, dp_lo, dp_hi, hl_lo, hl_hi, dz_lo, dz_hi in specs:
        k_e = min(max(14, k_band + int(rng.integers(-4, 5))), k_cap)
        h_lam = float(rng.uniform(hl_lo, hl_hi))
        dphi = float(rng.uniform(dp_lo, dp_hi))
        dz = float(rng.uniform(dz_lo, dz_hi))
        sh = max(7.0, 1.20 * h_lam)
        phi_e = (p_ctr + float(rng.uniform(-0.22, 0.22))) % _TWO_PI
        z_e = float(rng.uniform(zf_lo * h_um, zf_hi * h_um))
        if any(
            abs(_wrap_angle_diff(phi_e - pp)) < (dphi + pdp)
            and abs(z_e - pz) < (dz + pdz)
            and abs(k_e - pk) < int(math.ceil(sh)) + 2
            for pk, pp, pz, pdp, pdz in placed
        ):
            continue
        placed.append((k_e, phi_e, z_e, dphi, dz))
        kx = [-sh, 0.0, sh, 0.0, 0.0, 0.0]
        dl = [0.0, -0.5 * h_lam, 0.0, 0.0, 0.0, 0.0]
        dr = [0.0, +0.5 * h_lam, 0.0, 0.0, 0.0, 0.0]
        elems.append((
            int(SOpKind.CAVERN), k_e, phi_e, z_e, dphi, dz, h_lam, 3,
            kx, dl, dr, 0.0, 0.0, 0.0, p_nom, 1,
        ))


def _sample_cavern_candidate(
    recipe: ScrollRecipe,
    rng: np.random.Generator,
    *,
    is_pan: bool,
    is_v5: bool,
    n_placed: int,
    z_lo: float,
    z_hi: float,
) -> tuple[int, float, float, float, float, float, float]:
    """Sample one candidate sheet-following cavern (k_e, phi_e, z_e, dphi, dz, h_lam, sh)."""
    if is_pan:
        k_e = int(rng.integers(8, max(12, recipe.n_turns - 14)))
        return (
            k_e,
            float(rng.uniform(0.0, _TWO_PI)),
            float(rng.uniform(z_lo, z_hi)),
            float(rng.uniform(0.32, 0.76)),
            float(rng.uniform(7000.0, 18_000.0)),
            float(rng.uniform(0.55, 1.35)) if is_v5 else float(rng.uniform(0.40, 0.85)),
            4.5,
        )
    is_chasm = n_placed < (6 if is_v5 else 9)
    u_r = float(rng.random()) ** 1.10
    k_min = 10.0 if is_v5 else 12.0
    k_span = max(16, recipe.n_turns - (28 if is_v5 else 32))
    k_e = int(round(k_min + u_r * float(k_span)))
    if is_v5:
        h_lam = float(rng.uniform(4.8, 8.2)) if is_chasm else float(rng.uniform(2.6, 5.2))
    else:
        h_lam = float(rng.uniform(8.5, 14.5)) if is_chasm else float(rng.uniform(3.5, 8.0))
    dphi = float(rng.uniform(0.28, 0.62)) if is_chasm else float(rng.uniform(0.22, 0.50))
    dz = float(rng.uniform(6800.0, 14_500.0)) if is_chasm else float(rng.uniform(4600.0, 10_500.0))
    sh = max(7.0, 1.15 * h_lam)
    z_e = float(rng.uniform(z_lo, z_hi))
    return k_e, float(rng.uniform(0.0, _TWO_PI)), z_e, dphi, dz, h_lam, sh


def _append_s_caverns(
    elems: list[_SElemRow],
    recipe: ScrollRecipe,
    rng: np.random.Generator,
) -> None:
    """Place cavern-first disjoint sheet-following arched caverns on shared ``beta`` boundaries."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    z_lo = recipe.active_z_lo_um + 4000.0
    z_hi = recipe.active_z_hi_um - 4000.0
    placed: list[tuple[int, float, float, float, float]] = []
    p_nom = recipe.nominal_pitch_um
    is_v5 = recipe.geometry_version is GeometryVersion.V5
    if not is_pan:
        _append_infiltrated_breccia_caverns(elems, placed, recipe, rng)
    n_target = (6 if is_pan else 14) if is_v5 else (2 if is_pan else 22)

    for _ in range(n_target * 6):
        if len(placed) >= n_target:
            break
        k_e, phi_e, z_e, dphi, dz, h_lam, sh = _sample_cavern_candidate(
            recipe, rng, is_pan=is_pan, is_v5=is_v5, n_placed=len(placed), z_lo=z_lo, z_hi=z_hi
        )
        if any(
            abs(_wrap_angle_diff(phi_e - pp)) < (dphi + pdp)
            and abs(z_e - pz) < (dz + pdz)
            and abs(k_e - pk) < int(math.ceil(sh)) + 2
            for pk, pp, pz, pdp, pdz in placed
        ):
            continue
        placed.append((k_e, phi_e, z_e, dphi, dz))
        kx = [-sh, 0.0, sh, 0.0, 0.0, 0.0]
        dl = [0.0, -0.5 * h_lam, 0.0, 0.0, 0.0, 0.0]
        dr = [0.0, +0.5 * h_lam, 0.0, 0.0, 0.0, 0.0]
        elems.append((
            int(SOpKind.CAVERN), k_e, phi_e, z_e, dphi, dz, h_lam, 3,
            kx, dl, dr, 0.0, 0.0, 0.0, p_nom, 0,
        ))


def build_s_block(
    recipe: ScrollRecipe,
    rng: np.random.Generator,
) -> SBlockOp:
    """Build cavern-first S-block (arched caverns, bimodal packet pairs, XY & Z chevrons)."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    z_lo = recipe.active_z_lo_um + 3000.0
    z_hi = recipe.active_z_hi_um - 3000.0
    p_nom = recipe.nominal_pitch_um
    elems: list[_SElemRow] = []

    is_v5 = recipe.geometry_version is GeometryVersion.V5
    if not is_v5:
        _append_s_caverns(elems, recipe, rng)

    n_pkt = (1 if is_v5 else 10) if is_pan else (10 if is_v5 else 12)
    for i_p in range(n_pkt):
        k_e = int(rng.integers(14, max(18, recipe.n_turns - 18)))
        phi_e = float(rng.uniform(0.0, _TWO_PI))
        z_e = z_lo + ((float(i_p) + float(rng.uniform(0.15, 0.85))) / float(n_pkt)) * (z_hi - z_lo)
        dphi = float(rng.uniform(0.65, 1.70)) if is_pan else float(rng.uniform(0.38, 1.05))
        dz = float(rng.uniform(13_000.0, 32_000.0)) if is_pan else float(
            rng.uniform(6500.0, 16_000.0)
        )
        amp = (
            (0.0 if is_v5 else float(rng.uniform(0.50, 0.85)))
            if is_pan
            else float(rng.uniform(0.36, 0.54))
        )
        sgn = float(rng.choice([-1.0, 1.0]))
        # Bimodal woody-fused block (w_air -> 0) paired sharply with loose wispy band
        kx = [-14.0, -6.0, 1.0, 8.0, 15.0, 0.0]
        dv = [0.0, sgn * (-4.0 * amp), sgn * (-5.2 * amp), sgn * (-1.5 * amp), 0.0, 0.0]
        elems.append((
            int(SOpKind.PACKET_PAIR), k_e, phi_e, z_e, dphi, dz, amp, 5,
            kx, dv, dv, 0.0, 0.0, 0.0, p_nom, 0,
        ))

    m = len(elems)
    kind = np.array([e[0] for e in elems], dtype=np.int32)
    k_ea = np.array([e[1] for e in elems], dtype=np.int32)
    phi_ea = np.array([e[2] for e in elems], dtype=np.float64)
    z_ea = np.array([e[3] for e in elems], dtype=np.float64)
    dphi_ea = np.array([e[4] for e in elems], dtype=np.float64)
    dz_ea = np.array([e[5] for e in elems], dtype=np.float64)
    ampa = np.array([e[6] for e in elems], dtype=np.float64)
    nka = np.array([e[7] for e in elems], dtype=np.int32)
    kxa = np.array([e[8] for e in elems], dtype=np.float64)
    dla = np.array([e[9] for e in elems], dtype=np.float64)
    dra = np.array([e[10] for e in elems], dtype=np.float64)
    kla = np.array([e[11] for e in elems], dtype=np.float64)
    kaa = np.array([e[12] for e in elems], dtype=np.float64)
    kpa = np.array([e[13] for e in elems], dtype=np.float64)
    pma = np.array([e[14] for e in elems], dtype=np.float64)
    cfa = np.array([e[15] for e in elems], dtype=np.int32)
    assert m > 0
    boff, bids = _build_s_csr_buckets(phi_ea, z_ea, dphi_ea, dz_ea, recipe.lattice.height_um)
    return SBlockOp(
        kind=kind, k_e=k_ea, phi_e=phi_ea, z_e=z_ea, dphi_e=dphi_ea, dz_e=dz_ea,
        amp=ampa, n_knots=nka, kx=kxa, dl=dla, dr=dra,
        kink_lambda_um=kla, kink_angle_rad=kaa, kink_phase_rad=kpa,
        p_e_um=pma, cavern_fill_kind=cfa, bucket_offsets=boff, bucket_ids=bids,
        height_um=recipe.lattice.height_um,
    )


# === P4 world & stack folds ===


def build_h_block(recipe: ScrollRecipe, rng: np.random.Generator) -> HBlockOp:
    """Build XY 180-deg hairpins and local meso Z pockets (<= 3 mm excursion)."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    z_lo = recipe.active_z_lo_um + 5000.0
    z_hi = recipe.active_z_hi_um - 5000.0
    p_nom = recipe.nominal_pitch_um
    rows: list[_HRow] = []

    if is_pan:
        for i in range(2):
            zh = z_lo + ((float(i) + 0.5) / 2.0) * (z_hi - z_lo)
            hl, rl = 7.0, 5.5
            hy, ry = 7000.0, 5500.0
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(1.0, 2.0))
            gb = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.25, 0.55))
            gb = math.copysign(min(abs(gb), 0.72 * ry / max(p_nom * hl, 1.0)), gb)
            rows.append((
                int(HOpAxis.Z_AXIAL), float(recipe.n_turns) * 0.52,
                float(rng.uniform(0.0, _TWO_PI)), zh, 9000.0,
                hl, rl, hy, ry, 2.0, amp, gb, p_nom,
            ))
    else:
        is_hard = recipe.deformation_rung is DeformationRung.HARD
        # Compact strictly-INTERNAL XY hairpins & Z U-loop pockets (curdled interior, stiff hull!)
        n_xy_h = 8 if is_hard else 6
        n_z_h = 12 if is_hard else 10
        for _ in range(n_xy_h):
            lh = float(rng.uniform(18.0, float(recipe.n_turns) - 24.0))
            ph = float(rng.uniform(0.0, _TWO_PI))
            zh = float(rng.uniform(z_lo, z_hi))
            r_span = recipe.r_outer_um - recipe.r_inner_um
            rh = max(4500.0, recipe.r_inner_um + (lh / float(recipe.n_turns)) * r_span)
            hl = float(rng.uniform(6.0, 10.5))
            rl = float(rng.uniform(5.5, 8.5))
            hy = float(rng.uniform(1300.0, 2500.0))
            ry = float(rng.uniform(1400.0, 2400.0))
            ho = float(rng.uniform(6500.0, 13_000.0))
            amp_f = (
                rng.uniform(0.58 * rl, 0.78 * rl)
                if is_hard
                else rng.uniform(0.45 * rl, 0.68 * rl)
            )
            amp = float(rng.choice([-1.0, 1.0]) * amp_f)
            gb_cap = (0.76 if is_hard else 0.68) * ry / max(p_nom * hl, 1.0)
            gb = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.58 * gb_cap, gb_cap))
            rows.append((
                int(HOpAxis.PHI_XY), lh, ph, zh, rh, hl, rl, hy, ry, ho, amp, gb, p_nom,
            ))

        # Compact strictly-INTERNAL Z U-loop pockets creating frayed curls & high-angle flips
        for i_z in range(n_z_h):
            frac_z = (float(i_z) + float(rng.uniform(0.15, 0.85))) / float(n_z_h)
            zh = z_lo + frac_z * (z_hi - z_lo)
            lh = float(rng.uniform(18.0, float(recipe.n_turns) - 26.0))
            ph = float(rng.uniform(0.0, _TWO_PI))
            hl = float(rng.uniform(6.0, 10.5))
            rl = float(rng.uniform(5.0, 8.0))
            hy = float(rng.uniform(1400.0, 2600.0))
            ry = float(rng.uniform(1400.0, 2500.0))
            ho = float(rng.uniform(0.42, 0.82))
            cap_um = 2800.0 if is_hard else 2400.0
            amp_lim = min(0.74 * rl, cap_um / max(p_nom, 1.0))
            amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.58 * amp_lim, amp_lim))
            gb_cap = (0.76 if is_hard else 0.72) * ry / max(p_nom * hl, 1.0)
            gb = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.60 * gb_cap, gb_cap))
            rows.append((
                int(HOpAxis.Z_AXIAL), lh, ph, zh, 10_000.0, hl, rl, hy, ry, ho, amp, gb, p_nom,
            ))

    return HBlockOp(
        axis=np.array([r[0] for r in rows], dtype=np.int32),
        lam_h=np.array([r[1] for r in rows], dtype=np.float64),
        phi_h=np.array([r[2] for r in rows], dtype=np.float64),
        z_h=np.array([r[3] for r in rows], dtype=np.float64),
        r_h_um=np.array([r[4] for r in rows], dtype=np.float64),
        half_lam=np.array([r[5] for r in rows], dtype=np.float64),
        ramp_lam=np.array([r[6] for r in rows], dtype=np.float64),
        half_y_um=np.array([r[7] for r in rows], dtype=np.float64),
        ramp_y_um=np.array([r[8] for r in rows], dtype=np.float64),
        half_other=np.array([r[9] for r in rows], dtype=np.float64),
        amp_a_lam=np.array([r[10] for r in rows], dtype=np.float64),
        gamma_b=np.array([r[11] for r in rows], dtype=np.float64),
        p_h_um=np.array([r[12] for r in rows], dtype=np.float64),
    )


def _sample_cyl_anvil_params(
    k: int,
    n_anv: int,
    r_out: float,
    *,
    is_v5: bool,
    is_hard: bool,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, float]:
    """Return ``(z_frac, depth, hw1, hw2, cr_v)`` for one cylindrical crush anvil."""
    if is_v5:
        return (
            float(rng.uniform(0.28, 0.72)),
            float(rng.uniform(0.09 * r_out, 0.15 * r_out)),
            float(rng.uniform(4800.0, 7600.0)),
            float(rng.uniform(24_000.0, 40_000.0)),
            float(rng.uniform(2400.0, 3600.0)),
        )
    is_fjord = is_hard and (k in (0, 2))
    z_frac = ((float(k) + 0.5) / float(n_anv)) if is_hard else (0.28 + 0.38 * float(k))
    if is_fjord:
        depth = float(rng.uniform(0.15 * r_out, 0.23 * r_out))
        hw1 = float(rng.uniform(1900.0, 3200.0))
    else:
        depth = float(
            rng.uniform(0.10 * r_out, 0.17 * r_out)
            if is_hard
            else rng.uniform(0.05 * r_out, 0.10 * r_out)
        )
        hw1 = float(rng.uniform(4600.0, 7400.0))
    return (
        z_frac,
        depth,
        hw1,
        float(rng.uniform(18_000.0, 34_000.0)),
        float(rng.uniform(450.0, 820.0)),
    )


def build_a_block(
    recipe: ScrollRecipe,
    o7: CenterlineOp,
    rng: np.random.Generator,
) -> ABlockOp:
    """Build rigid casing-crush anvils (4-anvil X-pinch & re-entrant omega fjords)."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    r_out = recipe.r_outer_um
    z_lo = recipe.active_z_lo_um + 6000.0
    z_hi = recipe.active_z_hi_um - 6000.0
    z_mid = 0.5 * (z_lo + z_hi)

    origins: list[list[float]] = []
    dirs: list[list[float]] = []
    t1s: list[list[float]] = []
    t2s: list[list[float]] = []
    depths: list[float] = []
    reaches: list[float] = []
    w1s: list[float] = []
    w2s: list[float] = []
    crs: list[float] = []

    if is_pan:
        cx_m, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([z_mid]), o7.dz_um, o7.height_um)
        cy_m, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([z_mid]), o7.dz_um, o7.height_um)
        for side in (-1.0, 1.0):
            depth = float(rng.uniform(800.0, 1500.0))
            ox = float(cx_m[0]) + float(rng.uniform(-4000.0, 4000.0))
            oy = float(cy_m[0]) + side * 6200.0
            origins.append([ox, oy, z_mid])
            dirs.append([0.0, -side, 0.0])
            t1s.append([1.0, 0.0, 0.0])
            t2s.append([0.0, 0.0, 1.0])
            depths.append(depth)
            reaches.append(2.4 * depth)
            w1s.append(float(rng.uniform(7500.0, 12_500.0)))
            w2s.append(0.36 * (z_hi - z_lo))
            crs.append(float(rng.uniform(700.0, 1200.0)))
    else:
        is_hard = recipe.deformation_rung is DeformationRung.HARD
        is_v5 = recipe.geometry_version is GeometryVersion.V5
        ang0 = float(rng.uniform(0.0, _TWO_PI))
        n_anv = 3 if is_v5 else (4 if is_hard else 2)
        for k in range(n_anv):
            ang = ang0 + k * (_TWO_PI / float(n_anv)) + float(rng.uniform(-0.32, 0.32))
            z_frac, depth, hw1, hw2, cr_v = _sample_cyl_anvil_params(
                k, n_anv, r_out, is_v5=is_v5, is_hard=is_hard, rng=rng
            )
            zs = z_lo + z_frac * (z_hi - z_lo)
            cx_s, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([zs]), o7.dz_um, o7.height_um)
            cy_s, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([zs]), o7.dz_um, o7.height_um)
            ox = float(cx_s[0]) + 1.05 * r_out * math.cos(ang)
            oy = float(cy_s[0]) + 1.05 * r_out * math.sin(ang)
            origins.append([ox, oy, zs])
            dirs.append([-math.cos(ang), -math.sin(ang), 0.0])
            t1s.append([-math.sin(ang), math.cos(ang), 0.0])
            t2s.append([0.0, 0.0, 1.0])
            depths.append(depth)
            reaches.append(
                (2.40 * depth) if is_v5 else (float(rng.uniform(2.35, 2.65)) * depth)
            )
            w1s.append(hw1)
            w2s.append(hw2)
            crs.append(cr_v)

    return ABlockOp(
        origin_xyz=np.asarray(origins, dtype=np.float64),
        dir_xyz=np.asarray(dirs, dtype=np.float64),
        t1_xyz=np.asarray(t1s, dtype=np.float64),
        t2_xyz=np.asarray(t2s, dtype=np.float64),
        depth_d_um=np.asarray(depths, dtype=np.float64),
        reach_l_um=np.asarray(reaches, dtype=np.float64),
        half_w1_um=np.asarray(w1s, dtype=np.float64),
        half_w2_um=np.asarray(w2s, dtype=np.float64),
        corner_r_um=np.asarray(crs, dtype=np.float64),
    )


def _sample_r_specs_cylinder(
    rng: np.random.Generator,
    *,
    is_hard: bool,
) -> list[_RLayerSpec]:
    """Zero circular bullseye eddies on REALISTIC (use sharp K/B/H); full cascade on HARD."""
    specs: list[_RLayerSpec] = []
    if not is_hard:
        # REALISTIC 0814 uses angular 2-scale K + sharp-hinged B_macro/B_pkt + H-block
        # (no circular R-block bullseye swirls!).
        return specs
    # HARD rung: full 5-layer coarse-to-fine stereographic eddy ladder
    for idx, zf in enumerate((0.18, 0.52, 0.84)):
        sgn = 1.0 if (idx % 2 == 0) else -1.0
        specs.append((
            0, zf + float(rng.uniform(-0.04, 0.04)),
            float(rng.uniform(-5500.0, 5500.0)), float(rng.uniform(-5500.0, 5500.0)),
            float(rng.uniform(17_000.0, 23_000.0)), float(rng.uniform(16_000.0, 22_000.0)),
            float(rng.uniform(0.24, 0.36)), sgn * float(rng.uniform(34.0, 52.0)),
        ))
    for idx, zf in enumerate((0.34, 0.68)):
        sgn = -1.0 if (idx % 2 == 0) else 1.0
        specs.append((
            1, zf + float(rng.uniform(-0.04, 0.04)),
            float(rng.uniform(-5500.0, 5500.0)), float(rng.uniform(-5500.0, 5500.0)),
            float(rng.uniform(17_000.0, 23_000.0)), float(rng.uniform(16_000.0, 22_000.0)),
            float(rng.uniform(0.24, 0.36)), sgn * float(rng.uniform(32.0, 50.0)),
        ))
    for zf in (0.24, 0.56, 0.82):
        sgn = float(rng.choice([-1.0, 1.0]))
        specs.append((
            2, zf + float(rng.uniform(-0.04, 0.04)),
            float(rng.uniform(-6000.0, 6000.0)), float(rng.uniform(-6000.0, 6000.0)),
            float(rng.uniform(14_000.0, 19_000.0)), float(rng.uniform(16_000.0, 22_000.0)),
            float(rng.uniform(0.22, 0.34)), sgn * float(rng.uniform(20.0, 36.0)),
        ))
    # Layer 3 (medium) + Layer 4 (fine)
    for idx, zf in enumerate((0.15, 0.39, 0.63, 0.87)):
        sgn = float(rng.choice([-1.0, 1.0]))
        specs.append((
            idx % 3, zf, float(rng.uniform(-8000.0, 8000.0)), float(rng.uniform(-8000.0, 8000.0)),
            float(rng.uniform(8500.0, 13_500.0)), float(rng.uniform(9500.0, 14_500.0)),
            float(rng.uniform(0.20, 0.30)), sgn * float(rng.uniform(11.0, 22.0)),
        ))
    for idx, zf in enumerate((0.12, 0.31, 0.50, 0.69, 0.88)):
        sgn = float(rng.choice([-1.0, 1.0]))
        specs.append((
            (idx + 1) % 3, zf,
            float(rng.uniform(-9000.0, 9000.0)), float(rng.uniform(-9000.0, 9000.0)),
            float(rng.uniform(4000.0, 6800.0)), float(rng.uniform(4500.0, 7500.0)),
            float(rng.uniform(0.18, 0.28)), sgn * float(rng.uniform(5.0, 11.0)),
        ))
    return specs


def build_r_block(
    recipe: ScrollRecipe,
    o7: CenterlineOp,
    rng: np.random.Generator,
) -> RBlockOp:
    """Build 3-5 layer reversible stereographic rotational-eddy cascade (det D == 1)."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    z_lo = recipe.active_z_lo_um + 10_000.0
    z_hi = recipe.active_z_hi_um - 10_000.0
    z_span = max(z_hi - z_lo, 20_000.0)

    if is_pan:
        # REALISTIC 0009B: ZERO rotational swirls so flat woven slab stays solid & crisp
        specs: list[_RLayerSpec] = []
    else:
        specs = _sample_r_specs_cylinder(
            rng, is_hard=(recipe.deformation_rung is DeformationRung.HARD)
        )
    if not specs:
        z0_i = np.zeros(0, dtype=np.int32)
        z0_f = np.zeros(0, dtype=np.float64)
        return RBlockOp(
            axis=z0_i, center_xyz=np.zeros((0, 3), dtype=np.float64),
            inv_r2=z0_f, inv_l2=z0_f, inv_shell=z0_f, b0=z0_f,
            z_bin_mask=np.zeros(256, dtype=np.uint64), height_um=recipe.lattice.height_um,
        )

    axes: list[int] = []
    centers: list[list[float]] = []
    inv_r2s: list[float] = []
    inv_l2s: list[float] = []
    inv_shs: list[float] = []
    b0s: list[float] = []
    for ax, zf, dx, dy, r_um, l_um, q0, deg in specs:
        zs = z_lo + zf * z_span
        cx_s, _ = eval_bspline_1d(o7.ctrl_x_um, np.array([zs]), o7.dz_um, o7.height_um)
        cy_s, _ = eval_bspline_1d(o7.ctrl_y_um, np.array([zs]), o7.dz_um, o7.height_um)
        axes.append(ax)
        centers.append([float(cx_s[0]) + dx, float(cy_s[0]) + dy, zs])
        inv_r2s.append(1.0 / (r_um * r_um))
        inv_l2s.append(1.0 / (l_um * l_um))
        inv_shs.append(1.0 / max(1.0 - q0, 0.2))
        b0s.append(math.tan(0.5 * math.radians(deg)))

    ax_a = np.asarray(axes, dtype=np.int32)
    ct_a = np.asarray(centers, dtype=np.float64)
    ir_a = np.asarray(inv_r2s, dtype=np.float64)
    il_a = np.asarray(inv_l2s, dtype=np.float64)
    is_a = np.asarray(inv_shs, dtype=np.float64)
    b0_a = np.asarray(b0s, dtype=np.float64)
    z_mask = build_r_z_bin_mask(ax_a, ct_a, ir_a, il_a, recipe.lattice.height_um)
    return RBlockOp(
        axis=ax_a, center_xyz=ct_a, inv_r2=ir_a, inv_l2=il_a,
        inv_shell=is_a, b0=b0_a, z_bin_mask=z_mask, height_um=recipe.lattice.height_um,
    )


# === V3 Upgrade B: global crumple K & multi-scale fold systems B ===


def build_crumple_op(
    recipe: ScrollRecipe,
    rng: np.random.Generator,
) -> CrumpleOp:
    """Build V3 2-scale global aperiodic crumple ``K`` modulated by 10-25 mm calm domains."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    is_v5 = recipe.geometry_version is GeometryVersion.V5
    h_bar = 4.2 if is_pan else 3.0
    amp_b = 0.12 if is_pan else (0.18 if is_v5 else 0.54)
    lam_lo = 2400.0 if is_pan else (1900.0 if is_v5 else 860.0)
    lam_hi = 4800.0 if is_pan else (3100.0 if is_v5 else 1320.0)
    h_bar_c = 7.2
    amp_b_c = 0.0 if is_pan else (0.44 if is_v5 else 1.20)
    lam_lo_c = 3500.0 if is_v5 else 1900.0
    lam_hi_c = 5600.0 if is_v5 else 3600.0
    b_ref = 0.10 if is_pan else (0.28 if is_v5 else 0.14)
    calm_theta = 0.35 if is_pan else -1.15
    eps0 = 0.15 if is_pan else (0.026 if is_v5 else 0.023)

    modes = np.zeros((CRUMPLE_CALM_MODES, 5), dtype=np.float64)
    wavs = (24_000.0, 19_000.0, 15_000.0, 12_500.0, 9500.0, 8000.0)
    amps = (0.42, 0.36, 0.30, 0.24, 0.18, 0.14)
    for m in range(CRUMPLE_CALM_MODES):
        k_mag = _TWO_PI / wavs[m]
        th = float(rng.uniform(0.0, _TWO_PI))
        el = float(rng.uniform(-0.85, 0.85))
        ce, se = math.cos(el), math.sin(el)
        modes[m] = [
            amps[m],
            k_mag * ce * math.cos(th),
            k_mag * ce * math.sin(th),
            k_mag * se,
            float(rng.uniform(0.0, _TWO_PI)),
        ]
    return CrumpleOp(
        enabled=True,
        h_bar=h_bar,
        amp_b=amp_b,
        lam_lo_um=lam_lo,
        lam_hi_um=lam_hi,
        b_ref=b_ref,
        p_nom_um=recipe.nominal_pitch_um,
        calm_theta=calm_theta,
        calm_modes=modes,
        eps0_strain=eps0,
        h_bar_c=h_bar_c,
        amp_b_c=amp_b_c,
        lam_lo_c_um=lam_lo_c,
        lam_hi_c_um=lam_hi_c,
    )


def _partition_system_packets(
    half_h_int: int,
    h_bar: float,
    rng: np.random.Generator,
) -> list[int]:
    """Partition ``[-half_h_int, +half_h_int]`` into integer packet edges with width ``>= 4``."""
    edges: list[int] = [-half_h_int]
    cur = -half_h_int
    while cur < half_h_int:
        rem = half_h_int - cur
        if rem <= 7:
            edges.append(half_h_int)
            break
        w = int(round(float(rng.uniform(0.65 * h_bar, 1.35 * h_bar))))
        w = max(4, min(w, rem - 4))
        cur += w
        edges.append(cur)
    return edges


def _b_system_conflicts(
    placed: list[tuple[int, int, int, float, float, float, float]],
    k_lo: int,
    k_hi: int,
    phi_e: float,
    z_e: float,
    dphi: float,
    dz: float,
) -> bool:
    for _, pk_lo, pk_hi, pp, pz, pdp, pdz in placed:
        if (
            abs(_wrap_angle_diff(phi_e - pp)) < (dphi + pdp)
            and abs(z_e - pz) < (dz + pdz)
            and not (k_hi + 2 < pk_lo or pk_hi + 2 < k_lo)
        ):
            return True
    return False


def _append_b_system_packets(
    edges: list[int],
    k_e: int,
    n_turns: int,
    psi_e: float,
    p_nom: float,
    is_pan: bool,
    allow_breccia: bool,
    rng: np.random.Generator,
    iface_k_rel: list[int],
    iface_q_jump: list[float],
    iface_conn: list[int],
    pkt_amp_b: list[float],
    pkt_psi: list[float],
    pkt_lam_um: list[float],
    pkt_lam2_um: list[float],
    pkt_tau0: list[float],
    pkt_tau02: list[float],
) -> None:
    n_pkt = len(edges) - 1
    widths = [edges[j + 1] - edges[j] for j in range(n_pkt)]
    depth_out = max(0.0, float(n_turns - k_e) * p_nom)
    conn_p = 0.38 + 0.52 * math.exp(-depth_out / 5500.0)
    for kr in edges:
        iface_k_rel.append(kr)
        if is_pan:
            q_j = float(rng.uniform(0.58, 0.94))
        else:
            u_q = float(rng.uniform(1.95, 3.05))
            q_j = u_q if float(rng.random()) < 0.22 else 0.0
        iface_q_jump.append(q_j)
        iface_conn.append(
            1
            if ((not is_pan) and q_j > 0.0 and allow_breccia and float(rng.random()) < conn_p)
            else 0
        )
    for j in range(n_pkt):
        nb_w = [widths[j]]
        if j > 0:
            nb_w.append(widths[j - 1])
        if j + 1 < n_pkt:
            nb_w.append(widths[j + 1])
        b_cap = 0.34 * max(float(min(nb_w)) - 0.84, 1.0)
        b_lo, b_hi = (0.35, 0.65) if is_pan else (0.72, 0.98)
        pkt_amp_b.append(float(rng.uniform(b_lo * b_cap, b_hi * b_cap)))
        pkt_psi.append(psi_e + float(rng.uniform(-0.85, 0.85)))
        pkt_lam_um.append(float(rng.uniform(0.95, 1.85)) * float(widths[j]) * p_nom)
        pkt_lam2_um.append(float(rng.uniform(0.95, 1.85)) * float(widths[j]) * p_nom)
        pkt_tau0.append(float(rng.uniform(0.0, 12.0)))
        pkt_tau02.append(float(rng.uniform(0.0, 12.0)))


def build_b_block(
    recipe: ScrollRecipe,
    rng: np.random.Generator,
) -> BBlockOp:
    """Build disjoint multi-scale V3 fold systems ``B_macro`` + crossing packets ``B_pkt``."""
    is_pan = recipe.family is MorphologyFamily.PANCAKE
    n_target = 8 if is_pan else min(B_MAX_SYSTEMS, 22)
    z_lo = recipe.active_z_lo_um + 4000.0
    z_hi = recipe.active_z_hi_um - 4000.0
    p_nom = recipe.nominal_pitch_um

    placed: list[tuple[int, int, int, float, float, float, float]] = []
    k_es: list[int] = []
    phi_es: list[float] = []
    z_es: list[float] = []
    dphi_es: list[float] = []
    dz_es: list[float] = []
    half_hs: list[float] = []
    ramp_rs: list[float] = []
    amp_as: list[float] = []
    lam_es: list[float] = []
    psi_es: list[float] = []
    tau0_es: list[float] = []
    p_es: list[float] = []
    r_es: list[float] = []

    pkt_off: list[int] = [0]
    iface_off: list[int] = [0]
    iface_k_rel: list[int] = []
    iface_q_jump: list[float] = []
    iface_conn: list[int] = []
    pkt_amp_b: list[float] = []
    pkt_psi: list[float] = []
    pkt_lam_um: list[float] = []
    pkt_lam2_um: list[float] = []
    pkt_tau0: list[float] = []
    pkt_tau02: list[float] = []

    for _ in range(n_target * 14):
        if len(k_es) >= n_target:
            break
        hh_int = int(rng.integers(5, 11)) if is_pan else int(rng.integers(8, 20))
        rw = float(rng.uniform(5.5, 9.5)) if is_pan else float(rng.uniform(6.5, 12.0))
        k_min = hh_int + 4
        k_max = max(k_min + 2, recipe.n_turns - hh_int - 4)
        k_e = int(rng.integers(k_min, k_max))
        phi_e = float(rng.uniform(0.0, _TWO_PI))
        z_e = float(rng.uniform(z_lo, z_hi))
        dphi = float(rng.uniform(0.34, 0.86)) if is_pan else float(rng.uniform(0.32, 0.82))
        dz = float(rng.uniform(6500.0, 15_000.0)) if is_pan else float(
            rng.uniform(6000.0, 15_000.0)
        )
        if _b_system_conflicts(placed, k_e - hh_int, k_e + hh_int, phi_e, z_e, dphi, dz):
            continue
        placed.append((k_e, k_e - hh_int, k_e + hh_int, phi_e, z_e, dphi, dz))

        h_tot = 2.0 * float(hh_int)
        c_lam = float(rng.uniform(1.80, 2.80)) if is_pan else float(rng.uniform(0.85, 1.55))
        lam_e = max(2600.0 if is_pan else 1850.0, c_lam * h_tot * p_nom)
        if is_pan:
            psi_e = float(rng.uniform(0.0, math.pi))
            amp_a = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.18 * rw, 0.34 * rw))
        else:
            # 50% axial-tilted + 50% circumferential so BOTH XY and XZ/YZ buckle sharply
            psi_e = (
                math.pi * 0.5 + float(rng.normal(0.0, 0.55))
                if float(rng.random()) < 0.50
                else float(rng.normal(0.0, 0.45)) % math.pi
            )
            amp_a = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.58 * rw, 0.78 * rw))

        r_e = max(2500.0, p_nom * (float(k_e) + 0.5))
        edges = _partition_system_packets(hh_int, 5.5 if is_pan else 6.8, rng)
        _append_b_system_packets(
            edges, k_e, recipe.n_turns, psi_e, p_nom, is_pan,
            _in_breccia_infiltration_zone(z_e, recipe.lattice.height_um), rng,
            iface_k_rel, iface_q_jump, iface_conn,
            pkt_amp_b, pkt_psi, pkt_lam_um, pkt_lam2_um, pkt_tau0, pkt_tau02,
        )

        k_es.append(k_e)
        phi_es.append(phi_e)
        z_es.append(z_e)
        dphi_es.append(dphi)
        dz_es.append(dz)
        half_hs.append(float(hh_int))
        ramp_rs.append(rw)
        amp_as.append(amp_a)
        lam_es.append(lam_e)
        psi_es.append(psi_e)
        tau0_es.append(float(rng.uniform(0.0, 12.0)))
        p_es.append(p_nom)
        r_es.append(r_e)
        pkt_off.append(len(pkt_amp_b))
        iface_off.append(len(iface_k_rel))

    phi_a = np.asarray(phi_es, dtype=np.float64)
    z_a = np.asarray(z_es, dtype=np.float64)
    dphi_a = np.asarray(dphi_es, dtype=np.float64)
    dz_a = np.asarray(dz_es, dtype=np.float64)
    boff, bids = _build_s_csr_buckets(phi_a, z_a, dphi_a, dz_a, recipe.lattice.height_um)
    return BBlockOp(
        k_e=np.asarray(k_es, dtype=np.int32),
        phi_e=phi_a,
        z_e=z_a,
        dphi_e=dphi_a,
        dz_e=dz_a,
        half_h=np.asarray(half_hs, dtype=np.float64),
        ramp_r=np.asarray(ramp_rs, dtype=np.float64),
        amp_a=np.asarray(amp_as, dtype=np.float64),
        lam_e_um=np.asarray(lam_es, dtype=np.float64),
        psi_e_rad=np.asarray(psi_es, dtype=np.float64),
        tau0_e=np.asarray(tau0_es, dtype=np.float64),
        p_e_um=np.asarray(p_es, dtype=np.float64),
        r_e_um=np.asarray(r_es, dtype=np.float64),
        b_ref=0.14 if is_pan else 0.12,
        pkt_b_ref=0.12,
        pkt_off=np.asarray(pkt_off, dtype=np.int32),
        iface_off=np.asarray(iface_off, dtype=np.int32),
        iface_k_rel=np.asarray(iface_k_rel, dtype=np.int32),
        iface_q_jump=np.asarray(iface_q_jump, dtype=np.float64),
        iface_conn=np.asarray(iface_conn, dtype=np.int32),
        pkt_amp_b=np.asarray(pkt_amp_b, dtype=np.float64),
        pkt_psi=np.asarray(pkt_psi, dtype=np.float64),
        pkt_lam_um=np.asarray(pkt_lam_um, dtype=np.float64),
        pkt_lam2_um=np.asarray(pkt_lam2_um, dtype=np.float64),
        pkt_tau0=np.asarray(pkt_tau0, dtype=np.float64),
        pkt_tau02=np.asarray(pkt_tau02, dtype=np.float64),
        bucket_offsets=boff,
        bucket_ids=bids,
        height_um=recipe.lattice.height_um,
    )
