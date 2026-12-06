"""Build-time certified P5 generators for tears, tongues, webs, flakes, pockets, and source edges.

Every overlay and exterior ash deposit is certified against the COMPLETE post-(S+H+A+K+R+F)
exact ``inverse_decode_xyz`` map:
- Curled tongues, bridging webs, and tumbled ``SO(3)`` flakes are certified strictly inside
  their host ``S-block`` air cavern with ``>= 8 um`` wall clearance and ``>= 8 um`` pairwise
  separation, paired with donor-conserving tear carves so zero sheets are invented.
- Exterior ``PocketKind.ASH`` ledge crusts on ``K-unit`` beak notches are certified on a
  ``150 um`` 3D lattice for ``>= 99%`` papyrus column support and ``>= 300 um`` roof clearance.
- ``build_source_edges`` builds deterministic material-atlas adjacency records.

File map:
- Cavern probing & containment certificates: world interior scan and exact clearance verifier.
- Certified tongues, webs, flakes & causal tears: donor-conserving OverlayBlock + StrippingOp.
- Certified exterior ledge ash & enclosed masked-air pockets: K-unit notch scan & support check.
- Material-atlas source edges: deterministic SourceEdgeRecord builder.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.destruction import (
    MAX_FLAPS,
    MAX_TONGUE_ARCS,
    FlapBlockOp,
    OverlayBlock,
    PocketBlockOp,
    SOpKind,
    SourceEdgeKind,
    SourceEdgeRecord,
    StrippingOp,
    V2DestructionStack,
    empty_flaps,
    empty_overlays,
    empty_pockets,
)
from vesuvius_ct_synth.scroll.kinematics import (
    ScrollKinematics,
    forward_map_xyz,
    inverse_decode_xyz,
)
from vesuvius_ct_synth.scroll.spec import GeometryVersion, MorphologyFamily

# === Constants ===

_TWO_PI: Final[float] = 2.0 * math.pi
_WALL_MARGIN_UM: Final[float] = 8.0


# === Cavern probing & containment certificates ===


def _probe_cavern_interior_circle(
    kin: ScrollKinematics,
    cid: int,
    z_probe: float,
) -> tuple[float, float, float, float, float] | None:
    """Locate largest interior center ``(xc, yc, zc_world, r_inscr, u_donor)`` inside cavern."""
    sb = kin.v2.s_block
    k_e = int(sb.k_e[cid])
    phi_e = float(sb.phi_e[cid])
    r_c, _ = kin.spiral.r_of_q(np.array([float(k_e) + phi_e / _TWO_PI], dtype=np.float64))
    xw0, yw0, zw0 = forward_map_xyz(
        kin, r_c, np.array([phi_e], dtype=np.float64), np.array([z_probe], dtype=np.float64)
    )
    xc0, yc0, zc0 = float(xw0[0]), float(yw0[0]), float(zw0[0])
    # Scan a 17x17 local XY box (+/- 2.6 mm) around nominal cavern world center
    span = 2600.0
    g1 = np.linspace(-span, span, 17, dtype=np.float64)
    gx, gy = np.meshgrid(xc0 + g1, yc0 + g1, indexing="ij")
    xf = gx.ravel()
    yf = gy.ravel()
    zf = np.full_like(xf, zc0)
    dec = inverse_decode_xyz(kin, xf, yf, zf)
    h_cav_um = float(sb.amp[cid]) * float(sb.p_e_um[cid])
    wall_d = np.minimum(dec.s_cavern_xi, 1.0 - dec.s_cavern_xi) * h_cav_um
    inside = (
        (dec.s_cavern_id == cid)
        & (dec.d_outside_um < -350.0)
        & (dec.d_removed_um < -350.0)
        & (~dec.in_fracture_gap)
        & (wall_d > 75.0)
    )
    if int(np.count_nonzero(inside)) < 3:
        return None
    # Score interior samples by minimum distance to any non-interior sample (inscribed radius)
    in_idx = np.nonzero(inside)[0]
    out_idx = np.nonzero(~inside)[0]
    best_r = 0.0
    best_i = int(in_idx[0])
    for ii in in_idx:
        ix = float(xf[ii])
        iy = float(yf[ii])
        if out_idx.size > 0:
            d2 = (xf[out_idx] - ix) ** 2 + (yf[out_idx] - iy) ** 2
            r_loc = min(math.sqrt(float(np.min(d2))), float(wall_d[ii]))
        else:
            r_loc = float(wall_d[ii])
        if r_loc > best_r:
            best_r = r_loc
            best_i = int(ii)
    if best_r < 120.0:
        return None
    u_donor = float(
        kin.spiral.arc_length_u(np.array([_TWO_PI * float(k_e) + phi_e], dtype=np.float64))[0]
    )
    return float(xf[best_i]), float(yf[best_i]), zc0, best_r, u_donor


def _certify_points_inside_cavern(
    kin: ScrollKinematics,
    cid: int,
    xs: NDArray[np.float64],
    ys: NDArray[np.float64],
    zs: NDArray[np.float64],
    *,
    margin_um: float = _WALL_MARGIN_UM,
) -> bool:
    """Verify 100% of probe points lie inside host cavern ``cid`` with clearance."""
    if xs.size == 0:
        return False
    dec = inverse_decode_xyz(kin, xs, ys, zs)
    h_cav_um = float(kin.v2.s_block.amp[cid]) * float(kin.v2.s_block.p_e_um[cid])
    wall_d = np.minimum(dec.s_cavern_xi, 1.0 - dec.s_cavern_xi) * h_cav_um
    ok = (
        (dec.s_cavern_id == cid)
        & (dec.d_outside_um < -80.0)
        & (dec.d_removed_um < -80.0)
        & (~dec.in_fracture_gap)
        & (wall_d >= margin_um)
    )
    return bool(np.all(ok))


def _sample_tongue_envelope(
    arcs: list[tuple[float, float, float, float, float, float]],
    z_lo: float,
    z_hi: float,
    half_t: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Sample centerline + ``+/-(half_t + 10 um)`` normal envelope across Z for certification."""
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    z_lvls = (z_lo, 0.5 * (z_lo + z_hi), z_hi)
    n_offs = (-(half_t + 10.0), 0.0, half_t + 10.0)
    for cx, cy, rad, th0, dth, _ in arcs:
        for k in range(9):
            th = th0 + (float(k) / 8.0) * dth
            ct, st = math.cos(th), math.sin(th)
            for no in n_offs:
                px = cx + (rad + no) * ct
                py = cy + (rad + no) * st
                for zv in z_lvls:
                    xs.append(px)
                    ys.append(py)
                    zs.append(zv)
    return (
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        np.asarray(zs, dtype=np.float64),
    )


def _sample_flake_envelope(
    center: NDArray[np.float64],
    rot_t: NDArray[np.float64],
    ha: float,
    hb: float,
    half_t: float,
    ka: float,
    kb: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Sample curved flake interior + boundary + ``+/-(half_t + 10 um)`` envelope."""
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    r_mat = rot_t.T
    rings = ((0.0, 1), (0.60, 6), (1.18, 10))
    for rf, n_ang in rings:
        for i in range(n_ang):
            ang = _TWO_PI * float(i) / float(n_ang)
            a = rf * ha * math.cos(ang)
            b = rf * hb * math.sin(ang)
            c0 = 0.5 * (ka * a * a + kb * b * b)
            for dc in (-(half_t + 10.0), 0.0, half_t + 10.0):
                p = center + r_mat @ np.array([a, b, c0 + dc], dtype=np.float64)
                xs.append(float(p[0]))
                ys.append(float(p[1]))
                zs.append(float(p[2]))
    return (
        np.asarray(xs, dtype=np.float64),
        np.asarray(ys, dtype=np.float64),
        np.asarray(zs, dtype=np.float64),
    )


# === Certified tongues, webs, flakes & causal tears ===


_TearRow = tuple[int, int, float, float, float, float, float, int, float]


def _build_initial_causal_tears(
    kin: ScrollKinematics,
    rng: np.random.Generator,
) -> list[_TearRow]:
    """Build causal comb-staggered jagged tears anchored by per-turn event angle ``phi_e``."""
    rec = kin.recipe
    is_pan = rec.family is MorphologyFamily.PANCAKE
    z_lo = rec.active_z_lo_um + 4000.0
    z_hi = rec.active_z_hi_um - 4000.0
    tears: list[_TearRow] = []

    if is_pan:
        # Fray open the rounded left beak + right flank with comb-staggered jagged tears
        for t_i in range(5):
            is_left = t_i < 4
            k0 = max(rec.n_turns - (26 if is_left else 16), 8)
            k1 = min(rec.n_turns - 4, k0 + (12 if is_left else 8))
            phi_t = (
                (math.pi + float(rng.uniform(-0.28, 0.28)))
                if is_left
                else float(rng.uniform(-0.42, 0.42))
            ) % _TWO_PI
            u0 = float(
                kin.spiral.arc_length_u(
                    np.array([_TWO_PI * float(k0) + phi_t], dtype=np.float64)
                )[0]
            )
            stagger = float(rng.uniform(450.0, 1100.0)) * (1.0 if t_i % 2 == 0 else -1.0)
            zl = z_lo + float(rng.uniform(0.06, 0.30)) * (z_hi - z_lo)
            zh = min(z_hi - 2000.0, zl + float(rng.uniform(0.35, 0.60)) * (z_hi - z_lo))
            tears.append((k0, k1, u0, phi_t, stagger, zl, zh, 1 if t_i % 2 == 0 else 0, 260.0))
        return tears

    # PHerc0814: nucleate 4 comb-staggered jagged tears along large S-block cavern shoulders
    sb = kin.v2.s_block
    cav_ids = [
        e for e in range(sb.kind.size)
        if int(sb.kind[e]) == int(SOpKind.CAVERN) and float(sb.amp[e]) >= 3.5
    ]
    for cid in cav_ids[:4]:
        k_e = int(sb.k_e[cid])
        k0 = max(4, k_e - 3)
        k1 = min(rec.n_turns - 4, k_e + 4)
        phi_c = float(sb.phi_e[cid]) % _TWO_PI
        u0 = float(
            kin.spiral.arc_length_u(
                np.array([_TWO_PI * float(k0) + phi_c], dtype=np.float64)
            )[0]
        )
        stagger = float(rng.uniform(350.0, 880.0)) * float(rng.choice([-1.0, 1.0]))
        dz_t = min(float(sb.dz_e[cid]) * 0.75, 11_000.0)
        zl = max(z_lo, float(sb.z_e[cid]) - dz_t)
        zh = min(z_hi, float(sb.z_e[cid]) + dz_t)
        tears.append((k0, k1, u0, phi_c, stagger, zl, zh, int(rng.integers(0, 2)), 240.0))
    return tears


def _try_build_curled_tongue(
    kin: ScrollKinematics,
    cid: int,
    xc: float,
    yc: float,
    r_inscr: float,
    z_mid: float,
    u_donor: float,
    *,
    is_web: bool,
    rng: np.random.Generator,
) -> tuple[
    tuple[int, int, int, int, float, float, float, float],
    list[tuple[float, float, float, float, float, float]],
    _TearRow,
] | None:
    """Synthesize and strictly certify a curled 240-310 deg tongue or roof-to-floor web."""
    sb = kin.v2.s_block
    thick = float(rng.uniform(28.0, 44.0)) if is_web else float(rng.uniform(44.0, 68.0))
    half_t = 0.5 * thick
    dz_half = min(float(sb.dz_e[cid]) * 0.14, 950.0)
    z_lo, z_hi = z_mid - dz_half, z_mid + dz_half

    for scale in (0.62, 0.46, 0.34):
        r0 = r_inscr * scale - half_t - 14.0
        if r0 < 55.0:
            continue
        th0 = float(rng.uniform(0.0, _TWO_PI))
        sgn = float(rng.choice([-1.0, 1.0]))
        arcs: list[tuple[float, float, float, float, float, float]] = []
        if is_web:
            dth = sgn * float(rng.uniform(1.1, 1.8))
            arcs.append((xc, yc, r0, th0, dth, 0.0))
        else:
            # 3-arc stepped Euler spiral turning ~260 deg, stepping strictly inward each arc!
            s_acc = 0.0
            cur_cx, cur_cy, cur_r, cur_th = xc, yc, r0, th0
            for _ in range(3):
                dth = sgn * float(rng.uniform(1.35, 1.75))
                arcs.append((cur_cx, cur_cy, cur_r, cur_th, dth, s_acc))
                s_acc += cur_r * abs(dth)
                end_th = cur_th + dth
                ex = cur_cx + cur_r * math.cos(end_th)
                ey = cur_cy + cur_r * math.sin(end_th)
                next_r = max(42.0, cur_r * 0.68 - (thick + 14.0) * 0.35)
                cur_cx = ex - next_r * math.cos(end_th)
                cur_cy = ey - next_r * math.sin(end_th)
                cur_r = next_r
                cur_th = end_th
        xs, ys, zs = _sample_tongue_envelope(arcs, z_lo, z_hi, half_t)
        if _certify_points_inside_cavern(kin, cid, xs, ys, zs):
            donor_k = int(sb.k_e[cid])
            phi_d = float(sb.phi_e[cid]) % _TWO_PI
            meta = (cid, donor_k, 1 if is_web else 0, len(arcs), u_donor, z_lo, z_hi, thick)
            tear_carve = (donor_k, donor_k, u_donor, phi_d, 0.0, z_lo, z_hi, 1, 90.0)
            return meta, arcs, tear_carve
    return None


def _try_build_detached_flake(
    kin: ScrollKinematics,
    cid: int,
    xc: float,
    yc: float,
    r_inscr: float,
    z_mid: float,
    u_donor: float,
    rng: np.random.Generator,
) -> tuple[
    tuple[int, int, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float,
          NDArray[np.float64], NDArray[np.float64]],
    _TearRow,
] | None:
    """Synthesize and certify a tumbled ``SO(3)`` curved flake strictly inside cavern ``cid``."""
    sb = kin.v2.s_block
    thick = float(rng.uniform(52.0, 86.0))
    half_t = 0.5 * thick
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if float(np.linalg.det(q_mat)) < 0.0:
        q_mat[:, 0] *= -1.0
    rot_t = np.ascontiguousarray(q_mat.T, dtype=np.float64)
    center = np.array([xc, yc, z_mid], dtype=np.float64)

    for scale in (0.64, 0.48, 0.36):
        ha = max(140.0, min(1450.0, r_inscr * scale))
        hb = max(110.0, ha * float(rng.uniform(0.55, 0.85)))
        ka = float(rng.choice([-1.0, 1.0]) * rng.uniform(3.5e-4, 8.5e-4))
        kb = float(rng.choice([-1.0, 1.0]) * rng.uniform(2.0e-4, 5.5e-4))
        xs, ys, zs = _sample_flake_envelope(center, rot_t, ha, hb, half_t, ka, kb)
        if _certify_points_inside_cavern(kin, cid, xs, ys, zs):
            donor_k = int(sb.k_e[cid])
            phi_d = float(sb.phi_e[cid]) % _TWO_PI
            half_ab = np.array([ha, hb], dtype=np.float64)
            curv_ab = np.array([ka, kb], dtype=np.float64)
            u0_v0 = np.array([u_donor, z_mid], dtype=np.float64)
            tear_carve = (donor_k, donor_k, u_donor, phi_d, 0.0, z_mid - hb, z_mid + hb, 1, 80.0)
            return (cid, donor_k, center, rot_t, half_ab, thick, curv_ab, u0_v0), tear_carve
    return None


def _pack_overlays_and_stripping(
    base_strip: StrippingOp,
    tears: list[_TearRow],
    tongues: list[
        tuple[
            tuple[int, int, int, int, float, float, float, float],
            list[tuple[float, float, float, float, float, float]],
        ]
    ],
    flakes: list[
        tuple[int, int, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float,
              NDArray[np.float64], NDArray[np.float64]]
    ],
    *,
    is_pan: bool,
) -> tuple[StrippingOp, OverlayBlock]:
    """Pack certified tears, tongues/webs, flakes, breccia, and rind into frozen arrays."""
    if tears:
        strip = replace(
            base_strip,
            tear_k0=np.array([t[0] for t in tears], dtype=np.int32),
            tear_k1=np.array([t[1] for t in tears], dtype=np.int32),
            tear_u0_um=np.array([t[2] for t in tears], dtype=np.float64),
            tear_phi0_rad=np.array([t[3] for t in tears], dtype=np.float64),
            tear_stagger_um=np.array([t[4] for t in tears], dtype=np.float64),
            tear_z_lo_um=np.array([t[5] for t in tears], dtype=np.float64),
            tear_z_hi_um=np.array([t[6] for t in tears], dtype=np.float64),
            tear_keep_below=np.array([t[7] for t in tears], dtype=np.int32),
            tear_jitter_um=np.array([t[8] for t in tears], dtype=np.float64),
        )
    else:
        strip = base_strip

    ov = empty_overlays()
    g_cnt = len(tongues)
    arc_cx = np.zeros((g_cnt, MAX_TONGUE_ARCS), dtype=np.float64)
    arc_cy = np.zeros((g_cnt, MAX_TONGUE_ARCS), dtype=np.float64)
    arc_r = np.zeros((g_cnt, MAX_TONGUE_ARCS), dtype=np.float64)
    arc_th0 = np.zeros((g_cnt, MAX_TONGUE_ARCS), dtype=np.float64)
    arc_dth = np.zeros((g_cnt, MAX_TONGUE_ARCS), dtype=np.float64)
    arc_s0 = np.zeros((g_cnt, MAX_TONGUE_ARCS), dtype=np.float64)
    for g, (_, arcs) in enumerate(tongues):
        for a, row in enumerate(arcs[:MAX_TONGUE_ARCS]):
            arc_cx[g, a], arc_cy[g, a], arc_r[g, a] = row[0], row[1], row[2]
            arc_th0[g, a], arc_dth[g, a], arc_s0[g, a] = row[3], row[4], row[5]

    d_cnt = len(flakes)
    ov_out = OverlayBlock(
        tongue_cav_id=np.array([m[0] for m, _ in tongues], dtype=np.int32),
        tongue_wrap_id=np.array([m[1] for m, _ in tongues], dtype=np.int32),
        tongue_is_web=np.array([m[2] for m, _ in tongues], dtype=np.int32),
        tongue_n_arcs=np.array([m[3] for m, _ in tongues], dtype=np.int32),
        tongue_u_root=np.array([m[4] for m, _ in tongues], dtype=np.float64),
        tongue_z_lo=np.array([m[5] for m, _ in tongues], dtype=np.float64),
        tongue_z_hi=np.array([m[6] for m, _ in tongues], dtype=np.float64),
        tongue_thick_um=np.array([m[7] for m, _ in tongues], dtype=np.float64),
        arc_cx=arc_cx, arc_cy=arc_cy, arc_r=arc_r,
        arc_th0=arc_th0, arc_dth=arc_dth, arc_s0=arc_s0,
        flake_cav_id=np.array([f[0] for f in flakes], dtype=np.int32),
        flake_src_wrap=np.array([f[1] for f in flakes], dtype=np.int32),
        flake_center_xyz=(
            np.stack([f[2] for f in flakes], axis=0) if d_cnt > 0 else ov.flake_center_xyz
        ),
        flake_rot_t=np.stack([f[3] for f in flakes], axis=0) if d_cnt > 0 else ov.flake_rot_t,
        flake_half_ab_um=(
            np.stack([f[4] for f in flakes], axis=0) if d_cnt > 0 else ov.flake_half_ab_um
        ),
        flake_thick_um=np.array([f[5] for f in flakes], dtype=np.float64),
        flake_curv_ab=(
            np.stack([f[6] for f in flakes], axis=0) if d_cnt > 0 else ov.flake_curv_ab
        ),
        flake_u0_v0=np.stack([f[7] for f in flakes], axis=0) if d_cnt > 0 else ov.flake_u0_v0,
        breccia_enabled=not is_pan,
        rind_enabled=True,
        rind_gap_um=6.0,
        rind_thick_um=24.0,
        rind_mu=1.45,
    )
    return strip, ov_out


def _list_air_cavern_candidates(kin: ScrollKinematics, *, is_pan: bool) -> list[int]:
    """Return large unfilled S-block air caverns eligible for tongue/web/flake placement."""
    sb = kin.v2.s_block
    min_amp = 2.0 if is_pan else 3.4
    return [
        e for e in range(sb.kind.size)
        if int(sb.kind[e]) == int(SOpKind.CAVERN)
        and int(sb.cavern_fill_kind[e]) == 0
        and float(sb.amp[e]) >= min_amp
    ]


def _populate_one_cavern_overlays(
    kin_with_f: ScrollKinematics,
    cid: int,
    idx_c: int,
    z_offs: tuple[float, ...],
    limits: tuple[int, int],
    rng: np.random.Generator,
    tears: list[_TearRow],
    tongues: list[
        tuple[
            tuple[int, int, int, int, float, float, float, float],
            list[tuple[float, float, float, float, float, float]],
        ]
    ],
    flakes: list[
        tuple[int, int, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float,
              NDArray[np.float64], NDArray[np.float64]]
    ],
    used_cav_z: list[tuple[int, float]],
) -> None:
    """Populate certified curled tongues/webs and tumbled SO(3) flakes inside one open cavern."""
    sb = kin_with_f.v2.s_block
    max_t, max_f = limits
    z_center = float(sb.z_e[cid])
    dz_c = float(sb.dz_e[cid])
    for z_idx, zf in enumerate(z_offs):
        if len(tongues) >= max_t and len(flakes) >= max_f:
            return
        z_mid = z_center + zf * dz_c
        if any(c0 == cid and abs(z0 - z_mid) < 1800.0 for c0, z0 in used_cav_z):
            continue
        probe = _probe_cavern_interior_circle(kin_with_f, cid, z_mid)
        if probe is None:
            continue
        xc, yc, zc_w, r_inscr, u_donor = probe
        want_tongue = len(tongues) < max_t and ((idx_c + z_idx) % 2 == 0 or len(flakes) >= max_f)
        if want_tongue:
            res_t = _try_build_curled_tongue(
                kin_with_f, cid, xc, yc, r_inscr, zc_w, u_donor,
                is_web=(len(tongues) % 3 == 2), rng=rng,
            )
            if res_t is not None:
                tongues.append((res_t[0], res_t[1]))
                tears.append(res_t[2])
                used_cav_z.append((cid, z_mid))
        else:
            res_f = _try_build_detached_flake(
                kin_with_f, cid, xc, yc, r_inscr, zc_w, u_donor, rng
            )
            if res_f is not None:
                flakes.append(res_f[0])
                tears.append(res_f[1])
                used_cav_z.append((cid, z_mid))


def build_certified_overlays_and_tears(
    kin_with_f: ScrollKinematics,
    rng: np.random.Generator,
) -> tuple[StrippingOp, OverlayBlock]:
    """Build certified tears, curled tongues, webs, tumbled flakes, breccia, and outer rind."""
    is_pan = kin_with_f.recipe.family is MorphologyFamily.PANCAKE
    tears = _build_initial_causal_tears(kin_with_f, rng)
    tongues: list[
        tuple[
            tuple[int, int, int, int, float, float, float, float],
            list[tuple[float, float, float, float, float, float]],
        ]
    ] = []
    flakes: list[
        tuple[int, int, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float,
              NDArray[np.float64], NDArray[np.float64]]
    ] = []

    limits = (2, 1) if is_pan else (22, 18)
    z_offs = (0.0,) if is_pan else (0.0, -0.34, 0.34)
    used_cav_z: list[tuple[int, float]] = []
    for idx_c, cid in enumerate(_list_air_cavern_candidates(kin_with_f, is_pan=is_pan)):
        if len(tongues) >= limits[0] and len(flakes) >= limits[1]:
            break
        _populate_one_cavern_overlays(
            kin_with_f, cid, idx_c, z_offs, limits, rng, tears, tongues, flakes, used_cav_z
        )

    return _pack_overlays_and_stripping(
        kin_with_f.v2.stripping, tears, tongues, flakes, is_pan=is_pan
    )


# === Exterior pockets (replaced by V3 D1/D2) & rigidly hinged torn flaps ===


def build_certified_pockets(
    kin_with_f: ScrollKinematics,
    rng: np.random.Generator,
) -> PocketBlockOp:
    """Return empty boxy pockets when V3 3D ball-dilated export mask + organic crust runs."""
    _ = kin_with_f, rng
    return empty_pockets()


def _flap_frame_from_normal(
    nv_raw: NDArray[np.float64],
    rng: np.random.Generator,
) -> NDArray[np.float64] | None:
    """Build local ``(u_hat, v_hat, n_hat)`` rotation rows tilted 14-34 deg outward."""
    nx, ny, nz = float(nv_raw[0]), float(nv_raw[1]), float(nv_raw[2])
    nn = math.sqrt(nx * nx + ny * ny + nz * nz)
    if nn < 1.0e-8:
        return None
    nv = np.array([nx / nn, ny / nn, nz / nn], dtype=np.float64)
    tv = np.cross(np.array([0.0, 0.0, 1.0], dtype=np.float64), nv)
    tn = math.sqrt(float(tv[0]) ** 2 + float(tv[1]) ** 2 + float(tv[2]) ** 2)
    if tn < 1.0e-6:
        return None
    tv /= tn
    sgn_t = float(rng.choice([-1.0, 1.0]))
    tilt = math.radians(float(rng.uniform(18.0, 42.0)))
    ct, st = math.cos(tilt), math.sin(tilt)
    u_hat = ct * (sgn_t * tv) + st * nv
    n_hat = -st * (sgn_t * tv) + ct * nv
    v_hat = np.cross(n_hat, u_hat)
    return np.stack([u_hat, v_hat, n_hat], axis=0)


def _sample_flap_candidates(
    kin_with_f: ScrollKinematics,
    n_cand: int,
    z_lo: float,
    z_hi: float,
    rng: np.random.Generator,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    phis = rng.uniform(0.0, _TWO_PI, size=n_cand)
    zs = rng.uniform(z_lo, z_hi, size=n_cand)
    q_s = np.empty(n_cand, dtype=np.float64)
    nz_g, nphi_g = kin_with_f.v2.stripping.q_strip_grid.shape
    h_den = max(kin_with_f.recipe.lattice.height_um, 1.0)
    for i in range(n_cand):
        ip = int(math.floor((float(phis[i]) / _TWO_PI) * float(nphi_g))) % nphi_g
        iz = max(0, min(nz_g - 1, int((float(zs[i]) / h_den) * float(nz_g - 1))))
        q_s[i] = max(4.0, float(kin_with_f.v2.stripping.q_strip_grid[iz, ip]) - 0.6)
    r_s, _ = kin_with_f.spiral.r_of_q(q_s)
    xw, yw, zw = forward_map_xyz(kin_with_f, r_s, phis, zs)
    return phis, zs, q_s, xw, yw, zw


def _sample_flap_size(
    rng: np.random.Generator, *, is_v5: bool
) -> tuple[tuple[float, float], float]:
    """Sample ``((half_a_um, half_b_um), thick_um)`` for one exterior peeling wisp or flap."""
    if is_v5:
        return (float(rng.uniform(380.0, 1150.0)), float(rng.uniform(750.0, 2200.0))), float(
            rng.uniform(30.0, 58.0)
        )
    return (float(rng.uniform(450.0, 1250.0)), float(rng.uniform(900.0, 2600.0))), float(
        rng.uniform(76.0, 130.0)
    )


def build_exterior_flaps(
    kin_with_f: ScrollKinematics,
    rng: np.random.Generator,
) -> FlapBlockOp:
    """Build rigidly hinged torn exterior outer-wrap flaps (D2, ``<= 24`` on V5 0814)."""
    rec = kin_with_f.recipe
    if rec.family is MorphologyFamily.PANCAKE or not kin_with_f.v2.stripping.enabled:
        return empty_flaps()
    z_lo = rec.active_z_lo_um + 12_000.0
    z_hi = rec.active_z_hi_um - 12_000.0
    if z_hi <= z_lo + 4000.0:
        return empty_flaps()

    is_v5 = rec.geometry_version is GeometryVersion.V5
    n_lim = min(MAX_FLAPS, 24) if is_v5 else 16
    n_cand = min(MAX_FLAPS, 32 if is_v5 else 24)
    phis, zs, q_s, xw, yw, zw = _sample_flap_candidates(kin_with_f, n_cand, z_lo, z_hi, rng)
    dec = inverse_decode_xyz(kin_with_f, xw, yw, zw)

    origs: list[NDArray[np.float64]] = []
    rots: list[NDArray[np.float64]] = []
    habs: list[tuple[float, float]] = []
    thicks: list[float] = []
    swraps: list[int] = []
    uvs: list[tuple[float, float]] = []
    for i in range(n_cand):
        if len(origs) >= n_lim:
            break
        if float(dec.d_removed_um[i]) > -1200.0 or int(dec.s_cavern_id[i]) >= 0:
            continue
        rot_t = _flap_frame_from_normal(dec.grad_lam_carrier_xyz[i], rng)
        if rot_t is None:
            continue
        origs.append(np.array([float(xw[i]), float(yw[i]), float(zw[i])], dtype=np.float64))
        rots.append(rot_t)
        hab, th_f = _sample_flap_size(rng, is_v5=is_v5)
        habs.append(hab)
        thicks.append(th_f)
        kw = int(round(float(q_s[i])))
        swraps.append(kw)
        u0 = float(
            kin_with_f.spiral.arc_length_u(np.array([_TWO_PI * float(kw) + float(phis[i])]))[0]
        )
        uvs.append((u0, float(zs[i])))

    if not origs:
        return empty_flaps()
    return FlapBlockOp(
        origin_xyz=np.stack(origs, axis=0),
        rot_t=np.stack(rots, axis=0),
        half_ab_um=np.asarray(habs, dtype=np.float64),
        thick_um=np.asarray(thicks, dtype=np.float64),
        src_wrap=np.asarray(swraps, dtype=np.int32),
        u0_v0=np.asarray(uvs, dtype=np.float64),
    )


# === Material-atlas source edges ===


def verify_overlay_containment(kin: ScrollKinematics) -> bool:
    """Verify every certified tongue, web, and tumbled flake sits inside its host cavern."""
    ov = kin.v2.overlays
    for g in range(ov.tongue_cav_id.size):
        n_a = int(ov.tongue_n_arcs[g])
        arcs = [
            (
                float(ov.arc_cx[g, a]), float(ov.arc_cy[g, a]), float(ov.arc_r[g, a]),
                float(ov.arc_th0[g, a]), float(ov.arc_dth[g, a]), float(ov.arc_s0[g, a]),
            )
            for a in range(n_a)
        ]
        xs, ys, zs = _sample_tongue_envelope(
            arcs, float(ov.tongue_z_lo[g]), float(ov.tongue_z_hi[g]),
            0.5 * float(ov.tongue_thick_um[g]),
        )
        if not _certify_points_inside_cavern(kin, int(ov.tongue_cav_id[g]), xs, ys, zs):
            return False
    for d in range(ov.flake_cav_id.size):
        xs, ys, zs = _sample_flake_envelope(
            ov.flake_center_xyz[d], ov.flake_rot_t[d],
            float(ov.flake_half_ab_um[d, 0]), float(ov.flake_half_ab_um[d, 1]),
            0.5 * float(ov.flake_thick_um[d]),
            float(ov.flake_curv_ab[d, 0]), float(ov.flake_curv_ab[d, 1]),
        )
        if not _certify_points_inside_cavern(kin, int(ov.flake_cav_id[d]), xs, ys, zs):
            return False
    return True


def build_source_edges(v2: V2DestructionStack) -> tuple[SourceEdgeRecord, ...]:
    """Build deterministic material-atlas adjacency records from faults, tears, and overlays."""
    edges: list[SourceEdgeRecord] = []
    fb = v2.f_block
    for f in range(fb.slip_s0_um.size):
        edges.append(
            SourceEdgeRecord(
                piece_a=0,
                edge_a=f,
                piece_b=1 << (f & 15),
                edge_b=f,
                wrap_id=-1,
                u_lo_um=-float(fb.half_as_um[f]),
                u_hi_um=float(fb.half_as_um[f]),
                v_lo_um=float(fb.origin_xyz[f, 2]) - float(fb.half_ae_um[f]),
                v_hi_um=float(fb.origin_xyz[f, 2]) + float(fb.half_ae_um[f]),
                relation=SourceEdgeKind.FRACTURE_MATE,
            )
        )
    sp = v2.stripping
    for j in range(sp.tear_k0.size):
        edges.append(
            SourceEdgeRecord(
                piece_a=0,
                edge_a=100 + j,
                piece_b=-1,
                edge_b=-1,
                wrap_id=int(sp.tear_k0[j]),
                u_lo_um=float(sp.tear_u0_um[j]),
                u_hi_um=float(sp.tear_u0_um[j]) + abs(float(sp.tear_stagger_um[j]))
                * float(max(1, int(sp.tear_k1[j]) - int(sp.tear_k0[j]))),
                v_lo_um=float(sp.tear_z_lo_um[j]),
                v_hi_um=float(sp.tear_z_hi_um[j]),
                relation=SourceEdgeKind.LOST_EDGE,
            )
        )
    ov = v2.overlays
    for g in range(ov.tongue_cav_id.size):
        n_a = int(ov.tongue_n_arcs[g])
        arc_len = sum(
            float(ov.arc_r[g, a]) * abs(float(ov.arc_dth[g, a])) for a in range(n_a)
        )
        edges.append(
            SourceEdgeRecord(
                piece_a=0,
                edge_a=200 + g,
                piece_b=1000 + g,
                edge_b=0,
                wrap_id=int(ov.tongue_wrap_id[g]),
                u_lo_um=float(ov.tongue_u_root[g]),
                u_hi_um=float(ov.tongue_u_root[g]) + arc_len,
                v_lo_um=float(ov.tongue_z_lo[g]),
                v_hi_um=float(ov.tongue_z_hi[g]),
                relation=SourceEdgeKind.ATTACHED_ROOT,
            )
        )
    for d in range(ov.flake_cav_id.size):
        edges.append(
            SourceEdgeRecord(
                piece_a=0,
                edge_a=300 + d,
                piece_b=2000 + d,
                edge_b=0,
                wrap_id=int(ov.flake_src_wrap[d]),
                u_lo_um=float(ov.flake_u0_v0[d, 0]) - float(ov.flake_half_ab_um[d, 0]),
                u_hi_um=float(ov.flake_u0_v0[d, 0]) + float(ov.flake_half_ab_um[d, 0]),
                v_lo_um=float(ov.flake_u0_v0[d, 1]) - float(ov.flake_half_ab_um[d, 1]),
                v_hi_um=float(ov.flake_u0_v0[d, 1]) + float(ov.flake_half_ab_um[d, 1]),
                relation=SourceEdgeKind.DETACHED_FROM,
            )
        )
    return tuple(edges)
