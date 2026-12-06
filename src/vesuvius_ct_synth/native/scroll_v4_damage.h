/*
 * V4 Damage-Clustered Wall Fray, Curved 3D Wisps/Scraps, & Cavity-Only Minerals (C99).
 *
 * Bit-for-bit mirror of consolidated/scroll/v4_damage.py:
 *   - v4_eval_fray_keeps_pt: staggered wrap + split-ply comb-tooth recession at damaged walls.
 *   - v4_eval_void_wisps_and_scraps_pt: curved 3D quadratic wisps/needles & detached scraps.
 *   - v4_eval_void_minerals_pt: gravity-settled cavity breccia, upward rubble ledges, & veins.
 */

#ifndef VESUVIUS_SCROLL_V4_DAMAGE_H
#define VESUVIUS_SCROLL_V4_DAMAGE_H

#define V4D_INV_2P20 (1.0 / 1048576.0)
#define V4D_WISP_CELL_UM 360.0
#define V4D_SCRAP_CELL_UM 720.0
#define V4D_MAX_WISP_DMAT_UM 1250.0
#define V4D_MIN_VEIN_AP_UM 40.0

static inline double v4d_u20(uint64_t h, int shift) {
    return (double)((h >> shift) & 0xFFFFFULL) * V4D_INV_2P20;
}

static inline double v4d_clamp01(double v) {
    return (v < 0.0) ? 0.0 : ((v > 1.0) ? 1.0 : v);
}

static inline double v4d_smoothstep(double lo, double hi, double x) {
    double den = hi - lo;
    if (den < EPS) den = EPS;
    double t = v4d_clamp01((x - lo) / den);
    return t * t * (3.0 - 2.0 * t);
}

static inline void v4d_ortho_frame(
    double nx, double ny, double nz, double t1[3], double t2[3]
) {
    double rx, ry, rz;
    if (fabs(nz) < 0.85) {
        rx = 0.0; ry = 0.0; rz = 1.0;
    } else {
        rx = 1.0; ry = 0.0; rz = 0.0;
    }
    double ax = ny * rz - nz * ry;
    double ay = nz * rx - nx * rz;
    double az = nx * ry - ny * rx;
    double norm = sqrt(ax * ax + ay * ay + az * az);
    if (norm < EPS) norm = EPS;
    double inv1 = 1.0 / norm;
    t1[0] = ax * inv1; t1[1] = ay * inv1; t1[2] = az * inv1;
    t2[0] = ny * t1[2] - nz * t1[1];
    t2[1] = nz * t1[0] - nx * t1[2];
    t2[2] = nx * t1[1] - ny * t1[0];
}

/* === Wall fray fronts === */

static inline double v4d_smooth_bin_u01(
    uint64_t seed, int32_t ch, int64_t k_nb, int64_t block_m,
    double coord_um, double cell_um, int64_t salt
) {
    double s = coord_um / cell_um;
    int64_t i0 = (int64_t)floor(s);
    double f = s - (double)i0;
    double w = f * f * (3.0 - 2.0 * f);
    double u0 = v4d_u20(counter_hash_u64_pt(seed, ch, k_nb, block_m, i0, salt), 0);
    double u1 = v4d_u20(counter_hash_u64_pt(seed, ch, k_nb, block_m, i0 + 1, salt), 0);
    return u0 + w * (u1 - u0);
}

static inline void v4_eval_fray_keeps_pt(
    uint64_t seed, int32_t block_m, int64_t k_nb,
    double u_nb, double z_ref, double wall_dist_um,
    double dmg, double encl, double h_eff, int is_pancake,
    double *out_fmr, double *out_fbr, double *out_fmv, double *out_fbv
) {
    double l0 = 115.0 * (1.0 - 0.55 * v4d_clamp01(encl)) + 35.0;
    double l_fray = l0 * (0.40 + 1.05 * v4d_clamp01(dmg)) * (is_pancake ? 0.42 : 1.0);
    (void)h_eff;
    double trans_w = 65.0;
    if (wall_dist_um >= l_fray + trans_w) {
        *out_fmr = 1.0; *out_fbr = 1.0; *out_fmv = 1.0; *out_fbv = 1.0;
        return;
    }

    double u_wrap = v4d_smooth_bin_u01(seed, V4_CH_FRAY, k_nb, (int64_t)block_m, z_ref, 520.0, 1);
    double d_wrap = 0.58 * l_fray * pow(u_wrap, 1.6);

    double u_mr = v4d_smooth_bin_u01(seed, V4_CH_FRAY, k_nb, (int64_t)block_m, u_nb,  230.0, 3);
    double u_br = v4d_smooth_bin_u01(seed, V4_CH_FRAY, k_nb, (int64_t)block_m, u_nb,  230.0, 5);
    double u_mv = v4d_smooth_bin_u01(seed, V4_CH_FRAY, k_nb, (int64_t)block_m, z_ref, 230.0, 7);
    double u_bv = v4d_smooth_bin_u01(seed, V4_CH_FRAY, k_nb, (int64_t)block_m, z_ref, 230.0, 9);

    double d_mr = d_wrap + 0.42 * l_fray * pow(u_mr, 1.7);
    double d_br = d_wrap + 0.22 * l_fray * pow(u_br, 2.3);
    double d_mv = d_wrap + 0.42 * l_fray * pow(u_mv, 1.7);
    double d_bv = d_wrap + 0.22 * l_fray * pow(u_bv, 2.3);

    double inv_w = 1.0 / trans_w;
    *out_fmr = v4d_clamp01((wall_dist_um - d_mr) * inv_w + 0.5);
    *out_fbr = v4d_clamp01((wall_dist_um - d_br) * inv_w + 0.5);
    *out_fmv = v4d_clamp01((wall_dist_um - d_mv) * inv_w + 0.5);
    *out_fbv = v4d_clamp01((wall_dist_um - d_bv) * inv_w + 0.5);
}

/* === Curved 3D wisps & detached scraps === */

static inline double v4d_eval_one_wisp_cell(
    uint64_t seed, int64_t ix, int64_t iy, int64_t iz, double p_wisp,
    double xw, double yw, double zw,
    const double nw[3], const double t1[3], const double t2[3], double h_eff
) {
    uint64_t h0 = counter_hash_u64_pt(seed, V4_CH_WISP, ix, iy, iz, 11);
    if (v4d_u20(h0, 0) >= p_wisp) return 0.0;
    uint64_t h1 = counter_hash_u64_pt(seed, V4_CH_WISP, ix, iy, iz, 12);
    uint64_t h2 = counter_hash_u64_pt(seed, V4_CH_WISP, ix, iy, iz, 13);
    uint64_t h3 = counter_hash_u64_pt(seed, V4_CH_WISP, ix, iy, iz, 14);

    double r0x = ((double)ix + 0.5 + 0.36 * (2.0 * v4d_u20(h0, 20) - 1.0)) * V4D_WISP_CELL_UM;
    double r0y = ((double)iy + 0.5 + 0.36 * (2.0 * v4d_u20(h0, 40) - 1.0)) * V4D_WISP_CELL_UM;
    double r0z = ((double)iz + 0.5 + 0.36 * (2.0 * v4d_u20(h1, 0)  - 1.0)) * V4D_WISP_CELL_UM;

    double length = 200.0 + 420.0 * pow(v4d_u20(h1, 20), 1.3);
    double px = xw - r0x, py = yw - r0y, pz = zw - r0z;
    double r_lim = length + 280.0 + h_eff;
    if (px * px + py * py + pz * pz > r_lim * r_lim) return 0.0;

    double psi = (25.0 + 55.0 * v4d_u20(h1, 40)) * (M_PI / 180.0);
    double az = TWO_PI * v4d_u20(h2, 0);
    double cp = cos(psi), sp = sin(psi);
    double ca = cos(az), sa = sin(az);
    double tx = ca * t1[0] + sa * t2[0];
    double ty = ca * t1[1] + sa * t2[1];
    double tz = ca * t1[2] + sa * t2[2];
    double dx = cp * nw[0] + sp * tx;
    double dy = cp * nw[1] + sp * ty;
    double dz = cp * nw[2] + sp * tz;

    double b1[3], b2[3];
    v4d_ortho_frame(dx, dy, dz, b1, b2);
    double az_b = TWO_PI * v4d_u20(h2, 20);
    double cb = cos(az_b), sb = sin(az_b);
    double bx = cb * b1[0] + sb * b2[0];
    double by = cb * b1[1] + sb * b2[1];
    double bz = cb * b1[2] + sb * b2[2];

    double kappa = (1.6 + 2.6 * v4d_u20(h2, 40)) / length;
    double r0_f = 11.0 + 14.0 * v4d_u20(h3, 0);

    double t = px * dx + py * dy + pz * dz;
    if (t < 0.0) t = 0.0; else if (t > length) t = length;
    for (int it = 0; it < 3; ++it) {
        double hkt2 = 0.5 * kappa * t * t;
        double ex = t * dx + hkt2 * bx - px;
        double ey = t * dy + hkt2 * by - py;
        double ez = t * dz + hkt2 * bz - pz;
        double cpx = dx + (kappa * t) * bx;
        double cpy = dy + (kappa * t) * by;
        double cpz = dz + (kappa * t) * bz;
        double g = ex * cpx + ey * cpy + ez * cpz;
        double dg = cpx * cpx + cpy * cpy + cpz * cpz
                  + kappa * (ex * bx + ey * by + ez * bz);
        if (dg < 1.0e-6) dg = 1.0e-6;
        t -= g / dg;
        if (t < 0.0) t = 0.0; else if (t > length) t = length;
    }

    double hkt2 = 0.5 * kappa * t * t;
    double ex = t * dx + hkt2 * bx - px;
    double ey = t * dy + hkt2 * by - py;
    double ez = t * dz + hkt2 * bz - pz;
    double dist = sqrt(ex * ex + ey * ey + ez * ez);
    double rad = r0_f * (1.0 - 0.78 * (t / length));
    double hw = (h_eff > 10.0) ? h_eff : 10.0;
    if (dist >= rad + 0.5 * hw) return 0.0;
    double f_tube = v4d_clamp01((rad - dist) / hw + 0.5);
    double w_scale = (2.2 * rad) / hw;
    if (w_scale > 1.0) w_scale = 1.0;
    return f_tube * w_scale;
}

static inline double v4d_eval_one_scrap_cell(
    uint64_t seed, int64_t ix, int64_t iy, int64_t iz, double p_scrap,
    double xw, double yw, double zw, double h_eff
) {
    uint64_t h0 = counter_hash_u64_pt(seed, V4_CH_WISP, ix, iy, iz, 31);
    if (v4d_u20(h0, 0) >= p_scrap) return 0.0;
    uint64_t h1 = counter_hash_u64_pt(seed, V4_CH_WISP, ix, iy, iz, 32);
    uint64_t h2 = counter_hash_u64_pt(seed, V4_CH_WISP, ix, iy, iz, 33);

    double cx = ((double)ix + 0.5 + 0.30 * (2.0 * v4d_u20(h0, 20) - 1.0)) * V4D_SCRAP_CELL_UM;
    double cy = ((double)iy + 0.5 + 0.30 * (2.0 * v4d_u20(h0, 40) - 1.0)) * V4D_SCRAP_CELL_UM;
    double cz = ((double)iz + 0.5 + 0.30 * (2.0 * v4d_u20(h1, 0)  - 1.0)) * V4D_SCRAP_CELL_UM;
    double r_sc = 140.0 + 220.0 * v4d_u20(h1, 20);
    double dx = xw - cx, dy = yw - cy, dz = zw - cz;
    double r_lim = r_sc + 140.0 + h_eff;
    if (dx * dx + dy * dy + dz * dz > r_lim * r_lim) return 0.0;

    double nz = 2.0 * v4d_u20(h1, 40) - 1.0;
    double s_xy = 1.0 - nz * nz;
    if (s_xy < 0.0) s_xy = 0.0;
    s_xy = sqrt(s_xy);
    double az = TWO_PI * v4d_u20(h2, 0);
    double nx = s_xy * cos(az), ny = s_xy * sin(az);
    double uh[3], vh[3];
    v4d_ortho_frame(nx, ny, nz, uh, vh);
    double pu = dx * uh[0] + dy * uh[1] + dz * uh[2];
    double pv = dx * vh[0] + dy * vh[1] + dz * vh[2];
    double pn = dx * nx + dy * ny + dz * nz;

    double th_sc = 28.0 + 24.0 * v4d_u20(h2, 20);
    double k_sc = (0.35 + 1.05 * v4d_u20(h2, 40)) / r_sc;
    double dn = fabs(pn - 0.5 * k_sc * pu * pu) - 0.5 * th_sc;
    double dr = hypot(pu, pv) - r_sc;
    double hw = (h_eff > 14.0) ? h_eff : 14.0;
    if (dn >= 0.5 * hw || dr >= 0.5 * hw) return 0.0;
    double fn = v4d_clamp01(-dn / hw + 0.5);
    double fr = v4d_clamp01(-dr / hw + 0.5);
    double ws = th_sc / hw;
    if (ws > 1.0) ws = 1.0;
    return fn * fr * ws;
}

static inline double v4_eval_void_wisps_and_scraps_pt(
    uint64_t seed, int is_pancake, int8_t void_kind,
    double xw, double yw, double zw,
    double d_mat_um, const double wall_normal[3],
    double dmg_leaf, double h_eff, double c_mu_scale
) {
    if (d_mat_um >= V4D_MAX_WISP_DMAT_UM) return 0.0;
    double p_base;
    if (void_kind == V4_VOID_CAVERN)        p_base = 0.62;
    else if (void_kind == V4_VOID_EXTERIOR) p_base = 0.50;
    else if (void_kind == V4_VOID_WEDGE)    p_base = 0.44;
    else                                    p_base = 0.18;
    double fade = v4d_clamp01(1.0 - d_mat_um / V4D_MAX_WISP_DMAT_UM);
    double p_wisp = p_base * (0.35 + 0.65 * v4d_clamp01(dmg_leaf))
                  * (is_pancake ? 0.70 : 1.0) * fade;

    double t1[3], t2[3];
    v4d_ortho_frame(wall_normal[0], wall_normal[1], wall_normal[2], t1, t2);
    int64_t ix0 = (int64_t)floor(xw / V4D_WISP_CELL_UM);
    int64_t iy0 = (int64_t)floor(yw / V4D_WISP_CELL_UM);
    int64_t iz0 = (int64_t)floor(zw / V4D_WISP_CELL_UM);
    double occ_sum = 0.0;
    if (p_wisp > 1.0e-4) {
        for (int64_t di = -1; di <= 1 && occ_sum < 1.0; ++di) {
            for (int64_t dj = -1; dj <= 1 && occ_sum < 1.0; ++dj) {
                for (int64_t dk = -1; dk <= 1 && occ_sum < 1.0; ++dk) {
                    occ_sum += v4d_eval_one_wisp_cell(
                        seed, ix0 + di, iy0 + dj, iz0 + dk, p_wisp,
                        xw, yw, zw, wall_normal, t1, t2, h_eff
                    );
                }
            }
        }
    }

    if (occ_sum < 1.0 && (void_kind == V4_VOID_CAVERN || void_kind == V4_VOID_WEDGE)) {
        double p_sc = 0.16 * (0.30 + 0.70 * v4d_clamp01(dmg_leaf)) * (is_pancake ? 0.55 : 1.0);
        int64_t sx0 = (int64_t)floor(xw / V4D_SCRAP_CELL_UM);
        int64_t sy0 = (int64_t)floor(yw / V4D_SCRAP_CELL_UM);
        int64_t sz0 = (int64_t)floor(zw / V4D_SCRAP_CELL_UM);
        for (int64_t di = -1; di <= 1 && occ_sum < 1.0; ++di) {
            for (int64_t dj = -1; dj <= 1 && occ_sum < 1.0; ++dj) {
                for (int64_t dk = -1; dk <= 1 && occ_sum < 1.0; ++dk) {
                    occ_sum += v4d_eval_one_scrap_cell(
                        seed, sx0 + di, sy0 + dj, sz0 + dk, p_sc, xw, yw, zw, h_eff
                    );
                }
            }
        }
    }

    if (occ_sum <= 1.0e-9) return 0.0;
    if (occ_sum > 1.0) occ_sum = 1.0;
    return occ_sum * (0.78 * c_mu_scale);
}

/* === Gravity-settled cavity-only minerals === */

static inline void v4d_eval_void_dust_pt(
    uint64_t seed, double p_dust, int is_pancake, int8_t void_kind,
    double xw, double yw, double zw, double hx, double hy, double hz, double d_mat_um,
    double *out_fmin, double *out_mumin
) {
    int in_void = is_pancake
        ? (void_kind == V4_VOID_CAVERN || void_kind == V4_VOID_WEDGE || void_kind == V4_VOID_CRACK)
        : (void_kind == V4_VOID_CAVERN || void_kind == V4_VOID_WEDGE);
    if (!in_void || d_mat_um > 220.0) {
        *out_fmin = 0.0;
        *out_mumin = 0.0;
        return;
    }
    const double cell = 160.0;
    const double a_lo = is_pancake ? 34.0 : 18.2;
    const double a_sp = is_pancake ? 22.0 : 6.8;
    int64_t ix0 = (int64_t)floor(xw / cell);
    int64_t iy0 = (int64_t)floor(yw / cell);
    int64_t iz0 = (int64_t)floor(zw / cell);
    double inv_vol = 1.0 / (hx * hy * hz);
    double occ_sum = 0.0;
    double mu_occ = 0.0;
    for (int64_t di = -1; di <= 1; ++di) {
        int64_t ix = ix0 + di;
        for (int64_t dj = -1; dj <= 1; ++dj) {
            int64_t iy = iy0 + dj;
            for (int64_t dk = -1; dk <= 1; ++dk) {
                int64_t iz = iz0 + dk;
                uint64_t h0 = counter_hash_u64_pt(seed, V4_CH_WISP, ix, iy, iz, 83);
                if (v4d_u20(h0, 0) >= p_dust) continue;
                uint64_t h1 = counter_hash_u64_pt(seed, V4_CH_WISP, ix, iy, iz, 84);
                uint64_t h2 = counter_hash_u64_pt(seed, V4_CH_WISP, ix, iy, iz, 85);
                double cx = ((double)ix + 0.5 + 0.30 * (2.0 * v4d_u20(h0, 20) - 1.0)) * cell;
                double cy = ((double)iy + 0.5 + 0.30 * (2.0 * v4d_u20(h0, 40) - 1.0)) * cell;
                double cz = ((double)iz + 0.5 + 0.30 * (2.0 * v4d_u20(h1, 0)  - 1.0)) * cell;
                double ax = a_lo + a_sp * v4d_u20(h1, 20);
                double ay = a_lo + a_sp * v4d_u20(h1, 40);
                double az = a_lo + a_sp * v4d_u20(h2, 0);
                double x_lo = (cx - ax > xw - 0.5 * hx) ? (cx - ax) : (xw - 0.5 * hx);
                double x_hi = (cx + ax < xw + 0.5 * hx) ? (cx + ax) : (xw + 0.5 * hx);
                if (x_hi <= x_lo) continue;
                double y_lo = (cy - ay > yw - 0.5 * hy) ? (cy - ay) : (yw - 0.5 * hy);
                double y_hi = (cy + ay < yw + 0.5 * hy) ? (cy + ay) : (yw + 0.5 * hy);
                if (y_hi <= y_lo) continue;
                double z_lo = (cz - az > zw - 0.5 * hz) ? (cz - az) : (zw - 0.5 * hz);
                double z_hi = (cz + az < zw + 0.5 * hz) ? (cz + az) : (zw + 0.5 * hz);
                if (z_hi <= z_lo) continue;
                double occ = (x_hi - x_lo) * (y_hi - y_lo) * (z_hi - z_lo) * inv_vol;
                double mu_g = is_pancake
                    ? (3.4 + 2.0 * v4d_u20(h2, 20))
                    : (14.8 + 6.8 * v4d_u20(h2, 20));
                occ_sum += occ;
                mu_occ += occ * mu_g;
            }
        }
    }
    if (occ_sum <= 1.0e-6) {
        *out_fmin = 0.0;
        *out_mumin = 0.0;
        return;
    }
    *out_fmin = (occ_sum > 1.0) ? 1.0 : occ_sum;
    *out_mumin = mu_occ / occ_sum;
}

static inline void v4_eval_void_minerals_pt(
    uint64_t seed, int is_pancake, int8_t void_kind, int32_t leaf_w,
    double xw, double yw, double zw, double hx, double hy, double hz,
    double d_mat_um, const double wall_normal[3],
    double crack_gap_um, int32_t crack_node_id,
    const double g_dir[3], const float bbox_lo[3], const float bbox_hi[3],
    double fill_frac, double dmg_leaf, double height_um, double cy0_um,
    double *out_fmin, double *out_mumin
) {
    if (void_kind == V4_VOID_CORE_BED) {
        double mu_c, oc, mo;
        eval_v3_grain_host_pt(seed, 0, xw, yw, zw, hx, hy, hz, 110.0, &mu_c, &oc, &mo);
        *out_fmin = 1.0;
        *out_mumin = mu_c;
        return;
    }

    (void)crack_gap_um;
    (void)crack_node_id;
    (void)dmg_leaf;
    if (is_pancake) {
        v4d_eval_void_dust_pt(
            seed, 0.0045, 1, void_kind, xw, yw, zw, hx, hy, hz, d_mat_um, out_fmin, out_mumin
        );
        return;
    }

    double h_eff = cbrt(hx * hy * hz);
    double h_den = (height_um > 1.0) ? height_um : 1.0;
    double s_burial = 0.21 * (zw - 0.562 * h_den) + 0.978 * (fabs(yw - cy0_um) - 1650.0);
    double w_grav = v4d_smoothstep(0.0, 3000.0, s_burial);
    double f_best = 0.0;
    double mu_best = 0.0;

    /* Host 1: gravity-settled cavity breccia bed inside selected consumed cavern leaves */
    if (void_kind == V4_VOID_CAVERN && fill_frac >= 0.30 && w_grav > 1.0e-3) {
        double u_sel = v4d_u20(
            counter_hash_u64_pt(seed, V4_CH_APERTURE, (int64_t)leaf_w, 0, 0, 91), 0
        );
        if (u_sel < 0.22) {
            double n_p = v4_noise3_pt(seed, V4_CH_MASK_NOISE, xw, yw, zw, 1600.0, 23);
            double w_p = v4d_smoothstep(-0.22, 0.25, n_p) * w_grav;
            if (w_p > 1.0e-3) {
                double ux = -g_dir[0], uy = -g_dir[1], uz = -g_dir[2];
                double h_lo = ((ux >= 0.0) ? (double)bbox_lo[0] : (double)bbox_hi[0]) * ux
                            + ((uy >= 0.0) ? (double)bbox_lo[1] : (double)bbox_hi[1]) * uy
                            + ((uz >= 0.0) ? (double)bbox_lo[2] : (double)bbox_hi[2]) * uz;
                double h_hi = ((ux >= 0.0) ? (double)bbox_hi[0] : (double)bbox_lo[0]) * ux
                            + ((uy >= 0.0) ? (double)bbox_hi[1] : (double)bbox_lo[1]) * uy
                            + ((uz >= 0.0) ? (double)bbox_hi[2] : (double)bbox_lo[2]) * uz;
                double h_c = h_hi - h_lo;
                if (h_c >= 260.0) {
                    double z_up = (xw * ux + yw * uy + zw * uz) - h_lo;
                    double n_fill = v4_noise3_pt(seed, V4_CH_MASK_NOISE, xw, yw, zw, 900.0, 11);
                    double h_fill = (0.62 * fill_frac) * h_c + 140.0 * n_fill;
                    double tw = (h_eff > 24.0) ? h_eff : 24.0;
                    double f_bed = w_p * v4d_clamp01((h_fill - z_up) / tw + 0.5);
                    if (f_bed > 1.0e-5) {
                        double mu_f, oc, mo;
                        eval_v3_grain_host_pt(
                            seed, 1, xw, yw, zw, hx, hy, hz, 105.0, &mu_f, &oc, &mo
                        );
                        if (f_bed > f_best) {
                            f_best = f_bed;
                            mu_best = mu_f;
                        }
                    }
                }
            }
        }
    }

    /* Host 2: chunky upward-facing rubble ledges on visible block shelves */
    if ((void_kind == V4_VOID_CAVERN || void_kind == V4_VOID_WEDGE || void_kind == V4_VOID_EXTERIOR)
        && d_mat_um < 720.0 && w_grav > 1.0e-3) {
        double up_dot = -(
            wall_normal[0] * g_dir[0] + wall_normal[1] * g_dir[1] + wall_normal[2] * g_dir[2]
        );
        double w_up = v4d_smoothstep(0.48, 0.76, up_dot);
        if (w_up > 1.0e-3) {
            double n_l = v4_noise3_pt(seed, V4_CH_MASK_NOISE, xw, yw, zw, 640.0, 13);
            double w_patch = v4d_smoothstep(0.02, 0.40, n_l) * w_grav;
            double w_comb = w_up * w_patch;
            if (w_comb > 0.84) {
                double h_ledge = 210.0 + 140.0 * w_comb;
                double tw = (h_eff > 24.0) ? h_eff : 24.0;
                double f_l = v4d_clamp01((h_ledge - d_mat_um) / tw + 0.5);
                if (f_l > f_best) {
                    double mu_l, oc, mo;
                    eval_v3_grain_host_pt(seed, 2, xw, yw, zw, hx, hy, hz, 105.0, &mu_l, &oc, &mo);
                    f_best = f_l;
                    mu_best = 1.18 * mu_l;
                }
            }
        }
    }

    if (f_best <= 1.0e-5) {
        v4d_eval_void_dust_pt(
            seed, 0.022, 0, void_kind, xw, yw, zw, hx, hy, hz, d_mat_um, out_fmin, out_mumin
        );
        return;
    }

    *out_fmin = f_best;
    *out_mumin = mu_best;
}

#endif /* VESUVIUS_SCROLL_V4_DAMAGE_H */
