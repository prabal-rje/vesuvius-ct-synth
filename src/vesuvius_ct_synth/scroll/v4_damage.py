"""V4 damage-clustered wall fray fronts, curved 3D wisps/scraps, and gravity-settled minerals.

Python reference implementation mirrored bit-for-bit in ``native/scroll_v4_damage.h``:
- ``eval_v4_fray_keeps_pt``: wall-distance damage-clustered comb-tooth & staggered wrap recede
  feeding ``(f_mat_r, f_bnd_r, f_mat_v, f_bnd_v)`` directly into discrete ply integration.
- ``eval_v4_void_wisps_and_scraps_pt``: curved 3D quadratic protruding wisps, bridging needles,
  and small detached paper flakes anchored near void walls (zero world-axis extrusions).
- ``eval_v4_void_minerals_pt``: gravity-settled (``g_hat``) cavity breccia, upward-facing rubble
  ledges, and wide (``>= 40 um``) inter-block veins reusing chamfered ``eval_v3_grain_host_pt``.

File map:
- Constants & hash helpers: SplitMix64 uniforms, smoothstep, and 3D tangent frame helpers.
- Wall fray fronts: damage-clustered staggered wrap + split-ply comb-tooth keep fractions.
- Curved 3D wisps & detached scraps: 3-Newton quadratic fibers and curved flakes in open void.
- Gravity-settled cavity-only minerals: breccia beds, upward ledges, and wide fracture veins.
"""

from __future__ import annotations

import math
from typing import Final

from vesuvius_ct_synth.scroll.overlays import GrainHostKind, eval_v3_grain_host_pt
from vesuvius_ct_synth.scroll.v4_spec import V4VoidKind, v4_noise3_scalar
from vesuvius_ct_synth.stateless_fields import FieldChannel

# === Constants & hash helpers ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12
_INV_2P20: Final[float] = 1.0 / 1048576.0
_SM64_C1: Final[int] = 0x9E3779B97F4A7C15
_SM64_M1: Final[int] = 0xBF58476D1CE4E5B9
_SM64_M2: Final[int] = 0x94D049BB133111EB
_MASK64: Final[int] = 0xFFFFFFFFFFFFFFFF

_WISP_CELL_UM: Final[float] = 360.0
_SCRAP_CELL_UM: Final[float] = 720.0
_MAX_WISP_DMAT_UM: Final[float] = 1_250.0


def _sm64_mix(x: int) -> int:
    z = (x + _SM64_C1) & _MASK64
    z = ((z ^ (z >> 30)) * _SM64_M1) & _MASK64
    z = ((z ^ (z >> 27)) * _SM64_M2) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _hash_u64(seed: int, ch: int, c0: int, c1: int, c2: int, c3: int) -> int:
    s = seed & _MASK64
    s = _sm64_mix(s ^ (ch & _MASK64))
    s = _sm64_mix(s ^ (c0 & _MASK64))
    s = _sm64_mix(s ^ (c1 & _MASK64))
    s = _sm64_mix(s ^ (c2 & _MASK64))
    return _sm64_mix(s ^ (c3 & _MASK64))


def _u20(h: int, shift: int) -> float:
    return float((h >> shift) & 0xFFFFF) * _INV_2P20


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def _smoothstep(lo: float, hi: float, x: float) -> float:
    t = _clamp01((x - lo) / max(hi - lo, _EPS))
    return t * t * (3.0 - 2.0 * t)


def _ortho_frame_from_dir(
    nx: float, ny: float, nz: float
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Deterministic unit tangent basis ``(t1, t2)`` perpendicular to unit vector ``n``."""
    if abs(nz) < 0.85:
        rx, ry, rz = 0.0, 0.0, 1.0
    else:
        rx, ry, rz = 1.0, 0.0, 0.0
    t1x = ny * rz - nz * ry
    t1y = nz * rx - nx * rz
    t1z = nx * ry - ny * rx
    inv1 = 1.0 / max(math.sqrt(t1x * t1x + t1y * t1y + t1z * t1z), _EPS)
    t1x *= inv1
    t1y *= inv1
    t1z *= inv1
    t2x = ny * t1z - nz * t1y
    t2y = nz * t1x - nx * t1z
    t2z = nx * t1y - ny * t1x
    return (t1x, t1y, t1z), (t2x, t2y, t2z)


# === Wall fray fronts ===


def _smooth_bin_u01(
    seed: int, ch: int, k_nb: int, block_m: int, coord_um: float, cell_um: float, salt: int
) -> float:
    """Smoothstep-interpolated 1D SplitMix64 uniform along a wall edge."""
    s = coord_um / cell_um
    i0 = int(math.floor(s))
    f = s - float(i0)
    w = f * f * (3.0 - 2.0 * f)
    u0 = _u20(_hash_u64(seed, ch, k_nb, block_m, i0, salt), 0)
    u1 = _u20(_hash_u64(seed, ch, k_nb, block_m, i0 + 1, salt), 0)
    return u0 + w * (u1 - u0)


def eval_v4_fray_keeps_pt(
    seed: int,
    block_m: int,
    k_nb: int,
    u_nb: float,
    z_ref: float,
    wall_dist_um: float,
    dmg: float,
    encl: float,
    h_eff: float,
    is_pancake: bool = False,
) -> tuple[float, float, float, float]:
    """Return ``(f_mat_r, f_bnd_r, f_mat_v, f_bnd_v)`` staggered wall-fray keep fractions.

    Destroys straight polygonal cut edges via wrap-level staggered overhang plus independent
    recto/verso comb-tooth matrix/bundle recession clustered strictly at damaged wall skins.

    Examples:
        >>> eval_v4_fray_keeps_pt(7, 3, 10, 500.0, 2000.0, 5000.0, 0.5, 0.5, 37.4)
        (1.0, 1.0, 1.0, 1.0)
    """
    l0 = 115.0 * (1.0 - 0.55 * _clamp01(encl)) + 35.0
    l_fray = l0 * (0.40 + 1.05 * _clamp01(dmg)) * (0.42 if is_pancake else 1.0)
    _ = h_eff
    trans_w = 65.0
    if wall_dist_um >= l_fray + trans_w:
        return 1.0, 1.0, 1.0, 1.0

    ch = int(FieldChannel.V4_FRAY)
    u_wrap = _smooth_bin_u01(seed, ch, k_nb, block_m, z_ref, 520.0, 1)
    d_wrap = 0.58 * l_fray * (u_wrap**1.6)

    # Independent recto (along u) and verso (along z) comb-tooth matrix/bundle recede
    u_mr = _smooth_bin_u01(seed, ch, k_nb, block_m, u_nb, 230.0, 3)
    u_br = _smooth_bin_u01(seed, ch, k_nb, block_m, u_nb, 230.0, 5)
    u_mv = _smooth_bin_u01(seed, ch, k_nb, block_m, z_ref, 230.0, 7)
    u_bv = _smooth_bin_u01(seed, ch, k_nb, block_m, z_ref, 230.0, 9)

    d_mr = d_wrap + 0.42 * l_fray * (u_mr**1.7)
    d_br = d_wrap + 0.22 * l_fray * (u_br**2.3)
    d_mv = d_wrap + 0.42 * l_fray * (u_mv**1.7)
    d_bv = d_wrap + 0.22 * l_fray * (u_bv**2.3)

    inv_w = 1.0 / trans_w
    f_mr = _clamp01((wall_dist_um - d_mr) * inv_w + 0.5)
    f_br = _clamp01((wall_dist_um - d_br) * inv_w + 0.5)
    f_mv = _clamp01((wall_dist_um - d_mv) * inv_w + 0.5)
    f_bv = _clamp01((wall_dist_um - d_bv) * inv_w + 0.5)
    return f_mr, f_br, f_mv, f_bv


# === Curved 3D wisps & detached scraps ===


def _eval_one_wisp_cell(
    seed: int,
    ix: int,
    iy: int,
    iz: int,
    p_wisp: float,
    xw: float,
    yw: float,
    zw: float,
    n_wall: tuple[float, float, float],
    t1: tuple[float, float, float],
    t2: tuple[float, float, float],
    h_eff: float,
) -> float:
    """Evaluate curved 3D quadratic wisp fiber anchored in cell ``(ix, iy, iz)``."""
    ch = int(FieldChannel.V4_WISP)
    h0 = _hash_u64(seed, ch, ix, iy, iz, 11)
    if _u20(h0, 0) >= p_wisp:
        return 0.0
    h1 = _hash_u64(seed, ch, ix, iy, iz, 12)
    h2 = _hash_u64(seed, ch, ix, iy, iz, 13)
    h3 = _hash_u64(seed, ch, ix, iy, iz, 14)

    r0x = (float(ix) + 0.5 + 0.36 * (2.0 * _u20(h0, 20) - 1.0)) * _WISP_CELL_UM
    r0y = (float(iy) + 0.5 + 0.36 * (2.0 * _u20(h0, 40) - 1.0)) * _WISP_CELL_UM
    r0z = (float(iz) + 0.5 + 0.36 * (2.0 * _u20(h1, 0) - 1.0)) * _WISP_CELL_UM

    length = 200.0 + 420.0 * (_u20(h1, 20) ** 1.3)
    px, py, pz = xw - r0x, yw - r0y, zw - r0z
    if (px * px + py * py + pz * pz) > (length + 280.0 + h_eff) ** 2:
        return 0.0

    # Departure angle psi in [25, 80] deg from wall_normal + random 3D azimuth
    psi = math.radians(25.0 + 55.0 * _u20(h1, 40))
    az = _TWO_PI * _u20(h2, 0)
    cp, sp = math.cos(psi), math.sin(psi)
    ca, sa = math.cos(az), math.sin(az)
    tx = ca * t1[0] + sa * t2[0]
    ty = ca * t1[1] + sa * t2[1]
    tz = ca * t1[2] + sa * t2[2]
    dx = cp * n_wall[0] + sp * tx
    dy = cp * n_wall[1] + sp * ty
    dz = cp * n_wall[2] + sp * tz

    b1, b2 = _ortho_frame_from_dir(dx, dy, dz)
    az_b = _TWO_PI * _u20(h2, 20)
    cb, sb = math.cos(az_b), math.sin(az_b)
    bx = cb * b1[0] + sb * b2[0]
    by = cb * b1[1] + sb * b2[1]
    bz = cb * b1[2] + sb * b2[2]

    kappa = (1.6 + 2.6 * _u20(h2, 40)) / length
    r0_f = 11.0 + 14.0 * _u20(h3, 0)

    # 3 Newton iterations for closest point on quadratic 3D curve c(t) = r0 + t*d + 0.5*k*t^2*b
    t = px * dx + py * dy + pz * dz
    t = 0.0 if t < 0.0 else (length if t > length else t)
    for _ in range(3):
        half_kt2 = 0.5 * kappa * t * t
        ex = t * dx + half_kt2 * bx - px
        ey = t * dy + half_kt2 * by - py
        ez = t * dz + half_kt2 * bz - pz
        cpx = dx + (kappa * t) * bx
        cpy = dy + (kappa * t) * by
        cpz = dz + (kappa * t) * bz
        g = ex * cpx + ey * cpy + ez * cpz
        dg = (
            cpx * cpx + cpy * cpy + cpz * cpz
            + kappa * (ex * bx + ey * by + ez * bz)
        )
        t = t - g / max(dg, 1.0e-6)
        if t < 0.0:
            t = 0.0
        elif t > length:
            t = length

    half_kt2 = 0.5 * kappa * t * t
    ex = t * dx + half_kt2 * bx - px
    ey = t * dy + half_kt2 * by - py
    ez = t * dz + half_kt2 * bz - pz
    dist = math.sqrt(ex * ex + ey * ey + ez * ez)
    rad = r0_f * (1.0 - 0.78 * (t / length))
    hw = max(h_eff, 10.0)
    if dist >= rad + 0.5 * hw:
        return 0.0
    f_tube = _clamp01((rad - dist) / hw + 0.5)
    w_scale = min(1.0, (2.2 * rad) / hw)
    return f_tube * w_scale


def _eval_one_scrap_cell(
    seed: int,
    ix: int,
    iy: int,
    iz: int,
    p_scrap: float,
    xw: float,
    yw: float,
    zw: float,
    h_eff: float,
) -> float:
    """Evaluate a small curved 3D detached papyrus flake in cavern cell ``(ix, iy, iz)``."""
    ch = int(FieldChannel.V4_WISP)
    h0 = _hash_u64(seed, ch, ix, iy, iz, 31)
    if _u20(h0, 0) >= p_scrap:
        return 0.0
    h1 = _hash_u64(seed, ch, ix, iy, iz, 32)
    h2 = _hash_u64(seed, ch, ix, iy, iz, 33)

    cx = (float(ix) + 0.5 + 0.30 * (2.0 * _u20(h0, 20) - 1.0)) * _SCRAP_CELL_UM
    cy = (float(iy) + 0.5 + 0.30 * (2.0 * _u20(h0, 40) - 1.0)) * _SCRAP_CELL_UM
    cz = (float(iz) + 0.5 + 0.30 * (2.0 * _u20(h1, 0) - 1.0)) * _SCRAP_CELL_UM
    r_sc = 140.0 + 220.0 * _u20(h1, 20)
    dx, dy, dz = xw - cx, yw - cy, zw - cz
    if (dx * dx + dy * dy + dz * dz) > (r_sc + 140.0 + h_eff) ** 2:
        return 0.0

    # Random 3D flake normal and tangent axis
    nz = 2.0 * _u20(h1, 40) - 1.0
    s_xy = math.sqrt(max(1.0 - nz * nz, 0.0))
    az = _TWO_PI * _u20(h2, 0)
    nx, ny = s_xy * math.cos(az), s_xy * math.sin(az)
    u_hat, v_hat = _ortho_frame_from_dir(nx, ny, nz)
    pu = dx * u_hat[0] + dy * u_hat[1] + dz * u_hat[2]
    pv = dx * v_hat[0] + dy * v_hat[1] + dz * v_hat[2]
    pn = dx * nx + dy * ny + dz * nz

    th_sc = 28.0 + 24.0 * _u20(h2, 20)
    k_sc = (0.35 + 1.05 * _u20(h2, 40)) / r_sc
    dn = abs(pn - 0.5 * k_sc * pu * pu) - 0.5 * th_sc
    dr = math.hypot(pu, pv) - r_sc
    hw = max(h_eff, 14.0)
    if dn >= 0.5 * hw or dr >= 0.5 * hw:
        return 0.0
    fn = _clamp01(-dn / hw + 0.5)
    fr = _clamp01(-dr / hw + 0.5)
    return fn * fr * min(1.0, th_sc / hw)


def _accum_wisp_neighborhood(
    seed: int,
    p_wisp: float,
    xw: float,
    yw: float,
    zw: float,
    wall_normal: tuple[float, float, float],
    h_eff: float,
) -> float:
    """Sum curved 3D wisp occupancy over the 3x3x3 cell neighborhood around ``(xw, yw, zw)``."""
    if p_wisp <= 1.0e-4:
        return 0.0
    t1, t2 = _ortho_frame_from_dir(wall_normal[0], wall_normal[1], wall_normal[2])
    ix0 = int(math.floor(xw / _WISP_CELL_UM))
    iy0 = int(math.floor(yw / _WISP_CELL_UM))
    iz0 = int(math.floor(zw / _WISP_CELL_UM))
    occ_sum = 0.0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                occ_sum += _eval_one_wisp_cell(
                    seed, ix0 + di, iy0 + dj, iz0 + dk, p_wisp,
                    xw, yw, zw, wall_normal, t1, t2, h_eff,
                )
                if occ_sum >= 1.0:
                    return 1.0
    return occ_sum


def _accum_scrap_neighborhood(
    seed: int,
    p_sc: float,
    xw: float,
    yw: float,
    zw: float,
    h_eff: float,
    occ_init: float,
) -> float:
    """Add curved 3D detached paper scrap occupancy over the 3x3x3 cavern neighborhood."""
    sx0 = int(math.floor(xw / _SCRAP_CELL_UM))
    sy0 = int(math.floor(yw / _SCRAP_CELL_UM))
    sz0 = int(math.floor(zw / _SCRAP_CELL_UM))
    occ_sum = occ_init
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                occ_sum += _eval_one_scrap_cell(
                    seed, sx0 + di, sy0 + dj, sz0 + dk, p_sc, xw, yw, zw, h_eff
                )
                if occ_sum >= 1.0:
                    return 1.0
    return occ_sum


_WISP_BASE_PROB: Final[dict[int, float]] = {
    int(V4VoidKind.CAVERN): 0.62,
    int(V4VoidKind.EXTERIOR): 0.50,
    int(V4VoidKind.WEDGE): 0.44,
}


def eval_v4_void_wisps_and_scraps_pt(
    seed: int,
    *,
    is_pancake: bool,
    void_kind: int,
    xw: float,
    yw: float,
    zw: float,
    d_mat_um: float,
    wall_normal: tuple[float, float, float],
    dmg_leaf: float,
    h_eff: float,
    c_mu_scale: float,
) -> float:
    """Evaluate curved 3D protruding wisps, bridging needles, and detached cavern scraps.

    Examples:
        >>> v = eval_v4_void_wisps_and_scraps_pt(
        ...     7, is_pancake=False, void_kind=int(V4VoidKind.CAVERN),
        ...     xw=1000.0, yw=1000.0, zw=5000.0, d_mat_um=250.0,
        ...     wall_normal=(1.0, 0.0, 0.0), dmg_leaf=0.7, h_eff=37.4, c_mu_scale=1.1,
        ... )
        >>> 0.0 <= v <= 2.5
        True
    """
    if d_mat_um >= _MAX_WISP_DMAT_UM:
        return 0.0
    p_base = _WISP_BASE_PROB.get(void_kind, 0.18)
    fade = _clamp01(1.0 - d_mat_um / _MAX_WISP_DMAT_UM)
    p_wisp = p_base * (0.35 + 0.65 * _clamp01(dmg_leaf)) * (0.70 if is_pancake else 1.0) * fade
    occ_sum = _accum_wisp_neighborhood(seed, p_wisp, xw, yw, zw, wall_normal, h_eff)

    if occ_sum < 1.0 and void_kind in (int(V4VoidKind.CAVERN), int(V4VoidKind.WEDGE)):
        p_sc = 0.16 * (0.30 + 0.70 * _clamp01(dmg_leaf)) * (0.55 if is_pancake else 1.0)
        occ_sum = _accum_scrap_neighborhood(seed, p_sc, xw, yw, zw, h_eff, occ_sum)

    if occ_sum <= 1.0e-9:
        return 0.0
    return min(1.0, occ_sum) * (0.78 * c_mu_scale)


# === Gravity-settled cavity-only minerals ===


def _eval_cavern_breccia_host(
    seed: int,
    leaf_w: int,
    xw: float,
    yw: float,
    zw: float,
    hx: float,
    hy: float,
    hz: float,
    g_dir: tuple[float, float, float],
    bbox_lo: tuple[float, float, float],
    bbox_hi: tuple[float, float, float],
    fill_frac: float,
    h_eff: float,
    w_grav: float,
) -> tuple[float, float]:
    """Evaluate gravity-settled cavity breccia bed inside selected consumed cavern leaves."""
    if fill_frac < 0.30 or w_grav <= 1.0e-3:
        return 0.0, 0.0
    u_sel = _u20(_hash_u64(seed, int(FieldChannel.V4_APERTURE), leaf_w, 0, 0, 91), 0)
    if u_sel >= 0.22:
        return 0.0, 0.0
    n_p = v4_noise3_scalar(seed, FieldChannel.V4_MASK_NOISE, xw, yw, zw, 1_600.0, 23)
    w_p = _smoothstep(-0.22, 0.25, n_p) * w_grav
    if w_p <= 1.0e-3:
        return 0.0, 0.0
    ux, uy, uz = -g_dir[0], -g_dir[1], -g_dir[2]
    h_lo = (
        (bbox_lo[0] if ux >= 0.0 else bbox_hi[0]) * ux
        + (bbox_lo[1] if uy >= 0.0 else bbox_hi[1]) * uy
        + (bbox_lo[2] if uz >= 0.0 else bbox_hi[2]) * uz
    )
    h_hi = (
        (bbox_hi[0] if ux >= 0.0 else bbox_lo[0]) * ux
        + (bbox_hi[1] if uy >= 0.0 else bbox_lo[1]) * uy
        + (bbox_hi[2] if uz >= 0.0 else bbox_lo[2]) * uz
    )
    if (h_hi - h_lo) < 260.0:
        return 0.0, 0.0
    h_c = h_hi - h_lo
    z_up = (xw * ux + yw * uy + zw * uz) - h_lo
    n_fill = v4_noise3_scalar(seed, FieldChannel.V4_MASK_NOISE, xw, yw, zw, 900.0, 11)
    h_fill = (0.62 * fill_frac) * h_c + 140.0 * n_fill
    trans_w = max(h_eff, 24.0)
    f_bed = w_p * _clamp01((h_fill - z_up) / trans_w + 0.5)
    if f_bed <= 1.0e-5:
        return 0.0, 0.0
    mu_f, _, _ = eval_v3_grain_host_pt(
        seed, GrainHostKind.CAVERN_BRECCIA, xw, yw, zw, hx, hy, hz, 105.0
    )
    return f_bed, mu_f


def _eval_upward_ledge_host(
    seed: int,
    xw: float,
    yw: float,
    zw: float,
    hx: float,
    hy: float,
    hz: float,
    d_mat_um: float,
    wall_normal: tuple[float, float, float],
    g_dir: tuple[float, float, float],
    h_eff: float,
    f_best: float,
    w_grav: float,
) -> tuple[float, float]:
    """Evaluate clustered upward-facing rubble ledges on visible block shelves."""
    if w_grav <= 1.0e-3:
        return 0.0, 0.0
    up_dot = -(wall_normal[0] * g_dir[0] + wall_normal[1] * g_dir[1] + wall_normal[2] * g_dir[2])
    w_up = _smoothstep(0.48, 0.76, up_dot)
    if w_up <= 1.0e-3:
        return 0.0, 0.0
    n_l = v4_noise3_scalar(seed, FieldChannel.V4_MASK_NOISE, xw, yw, zw, 640.0, 13)
    w_patch = _smoothstep(0.02, 0.40, n_l) * w_grav
    w_comb = w_up * w_patch
    if w_comb <= 0.84:
        return 0.0, 0.0
    h_ledge = 210.0 + 140.0 * w_comb
    f_l = _clamp01((h_ledge - d_mat_um) / max(h_eff, 24.0) + 0.5)
    if f_l <= f_best:
        return 0.0, 0.0
    mu_l, _, _ = eval_v3_grain_host_pt(seed, GrainHostKind.LEDGE_ASH, xw, yw, zw, hx, hy, hz, 105.0)
    return f_l, 1.18 * mu_l


_DUST_CELL_UM: Final[float] = 160.0


def _eval_one_dust_cell(
    seed: int,
    ix: int,
    iy: int,
    iz: int,
    p_dust: float,
    is_pancake: bool,
    xw: float,
    yw: float,
    zw: float,
    hx: float,
    hy: float,
    hz: float,
) -> tuple[float, float]:
    """Evaluate exact 3D box-overlap occupancy and ``occ * mu`` for one sparse void dust speck."""
    ch = int(FieldChannel.V4_WISP)
    h0 = _hash_u64(seed, ch, ix, iy, iz, 83)
    if _u20(h0, 0) >= p_dust:
        return 0.0, 0.0
    h1 = _hash_u64(seed, ch, ix, iy, iz, 84)
    h2 = _hash_u64(seed, ch, ix, iy, iz, 85)
    cx = (float(ix) + 0.5 + 0.30 * (2.0 * _u20(h0, 20) - 1.0)) * _DUST_CELL_UM
    cy = (float(iy) + 0.5 + 0.30 * (2.0 * _u20(h0, 40) - 1.0)) * _DUST_CELL_UM
    cz = (float(iz) + 0.5 + 0.30 * (2.0 * _u20(h1, 0) - 1.0)) * _DUST_CELL_UM
    a_lo = 34.0 if is_pancake else 18.2
    a_sp = 22.0 if is_pancake else 6.8
    ax = a_lo + a_sp * _u20(h1, 20)
    ay = a_lo + a_sp * _u20(h1, 40)
    az = a_lo + a_sp * _u20(h2, 0)
    ox = min(cx + ax, xw + 0.5 * hx) - max(cx - ax, xw - 0.5 * hx)
    if ox <= 0.0:
        return 0.0, 0.0
    oy = min(cy + ay, yw + 0.5 * hy) - max(cy - ay, yw - 0.5 * hy)
    if oy <= 0.0:
        return 0.0, 0.0
    oz = min(cz + az, zw + 0.5 * hz) - max(cz - az, zw - 0.5 * hz)
    if oz <= 0.0:
        return 0.0, 0.0
    occ = (ox * oy * oz) / (hx * hy * hz)
    mu_g = (3.4 + 2.0 * _u20(h2, 20)) if is_pancake else (14.8 + 6.8 * _u20(h2, 20))
    return occ, occ * mu_g


def _eval_void_dust_host(
    seed: int,
    p_dust: float,
    is_pancake: bool,
    void_kind: int,
    xw: float,
    yw: float,
    zw: float,
    hx: float,
    hy: float,
    hz: float,
    d_mat_um: float,
) -> tuple[float, float]:
    """Evaluate exact cross-scale-linear sparse volcanic dust specks strictly near cavern walls."""
    in_void = (
        void_kind in (int(V4VoidKind.CAVERN), int(V4VoidKind.WEDGE), int(V4VoidKind.CRACK))
        if is_pancake
        else void_kind in (int(V4VoidKind.CAVERN), int(V4VoidKind.WEDGE))
    )
    if (not in_void) or (d_mat_um > 220.0):
        return 0.0, 0.0
    ix0 = int(math.floor(xw / _DUST_CELL_UM))
    iy0 = int(math.floor(yw / _DUST_CELL_UM))
    iz0 = int(math.floor(zw / _DUST_CELL_UM))
    occ_sum = 0.0
    mu_occ = 0.0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                oc, mo = _eval_one_dust_cell(
                    seed, ix0 + di, iy0 + dj, iz0 + dk, p_dust, is_pancake, xw, yw, zw, hx, hy, hz
                )
                occ_sum += oc
                mu_occ += mo
    if occ_sum <= 1.0e-6:
        return 0.0, 0.0
    return min(1.0, occ_sum), mu_occ / occ_sum


def _eval_0814_void_hosts(
    seed: int,
    void_kind: int,
    leaf_w: int,
    xw: float,
    yw: float,
    zw: float,
    hx: float,
    hy: float,
    hz: float,
    d_mat_um: float,
    wall_normal: tuple[float, float, float],
    crack_gap_um: float,
    crack_node_id: int,
    g_dir: tuple[float, float, float],
    bbox_lo: tuple[float, float, float],
    bbox_hi: tuple[float, float, float],
    fill_frac: float,
    dmg_leaf: float,
    height_um: float,
    cy0_um: float,
) -> tuple[float, float]:
    """Evaluate 0814 cavern breccia, chunky upward ledges, and sparse void dust flecks."""
    _ = crack_gap_um, crack_node_id, dmg_leaf
    h_eff = (hx * hy * hz) ** (1.0 / 3.0)
    h_den = max(height_um, 1.0)
    s_burial = 0.21 * (zw - 0.562 * h_den) + 0.978 * (abs(yw - cy0_um) - 1_650.0)
    w_grav = _smoothstep(0.0, 3_000.0, s_burial)
    f_best, mu_best = (
        _eval_cavern_breccia_host(
            seed, leaf_w, xw, yw, zw, hx, hy, hz, g_dir, bbox_lo, bbox_hi, fill_frac, h_eff, w_grav
        )
        if void_kind == int(V4VoidKind.CAVERN)
        else (0.0, 0.0)
    )
    if (
        void_kind in (int(V4VoidKind.CAVERN), int(V4VoidKind.WEDGE), int(V4VoidKind.EXTERIOR))
        and d_mat_um < 720.0
    ):
        f_l, mu_l = _eval_upward_ledge_host(
            seed, xw, yw, zw, hx, hy, hz, d_mat_um, wall_normal, g_dir, h_eff, f_best, w_grav
        )
        if f_l > f_best:
            f_best, mu_best = f_l, mu_l
    if f_best <= 1.0e-5:
        return _eval_void_dust_host(
            seed, 0.022, False, void_kind, xw, yw, zw, hx, hy, hz, d_mat_um
        )
    return f_best, mu_best


def eval_v4_void_minerals_pt(
    seed: int,
    *,
    is_pancake: bool,
    void_kind: int,
    leaf_w: int,
    xw: float,
    yw: float,
    zw: float,
    hx: float,
    hy: float,
    hz: float,
    d_mat_um: float,
    wall_normal: tuple[float, float, float],
    crack_gap_um: float,
    crack_node_id: int,
    g_dir: tuple[float, float, float],
    bbox_lo: tuple[float, float, float],
    bbox_hi: tuple[float, float, float],
    fill_frac: float,
    dmg_leaf: float,
    height_um: float = 115_000.0,
    cy0_um: float = 24_000.0,
) -> tuple[float, float]:
    """Evaluate gravity-settled cavity-only volcanic deposits returning ``(f_min, mu_min)``.

    Strictly zero inside block material: deposits occur ONLY in core breccia pods, consumed
    cavity beds, upward-facing rubble ledges, and sparse void dust flecks.

    Examples:
        >>> fm, mm = eval_v4_void_minerals_pt(
        ...     7, is_pancake=False, void_kind=int(V4VoidKind.CORE_BED), leaf_w=5,
        ...     xw=1000.0, yw=1000.0, zw=5000.0, hx=75.0, hy=75.0, hz=75.0,
        ...     d_mat_um=120.0, wall_normal=(0.0, 0.0, 1.0), crack_gap_um=0.0, crack_node_id=-1,
        ...     g_dir=(0.0, 0.0, -1.0), bbox_lo=(0.0, 0.0, 4500.0),
        ...     bbox_hi=(2000.0, 2000.0, 6500.0), fill_frac=0.90, dmg_leaf=0.8,
        ... )
        >>> 0.0 <= fm <= 1.0 and mm >= 0.0
        True
    """
    if void_kind == int(V4VoidKind.CORE_BED):
        mu_c, _, _ = eval_v3_grain_host_pt(
            seed, GrainHostKind.CORE_BED, xw, yw, zw, hx, hy, hz, 110.0
        )
        return 1.0, mu_c
    if is_pancake:
        return _eval_void_dust_host(seed, 0.0045, True, void_kind, xw, yw, zw, hx, hy, hz, d_mat_um)
    return _eval_0814_void_hosts(
        seed, void_kind, leaf_w, xw, yw, zw, hx, hy, hz, d_mat_um, wall_normal,
        crack_gap_um, crack_node_id, g_dir, bbox_lo, bbox_hi, fill_frac, dmg_leaf,
        height_um, cy0_um,
    )
