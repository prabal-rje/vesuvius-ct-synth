#ifndef VESUVIUS_SCROLL_V3_EXTERIOR_H
#define VESUVIUS_SCROLL_V3_EXTERIOR_H

/*
 * V3 Upgrade D C99 kernels mirroring src/vesuvius_synth/consolidated/scroll/v3_exterior.py
 * bit-for-bit:
 *  - D1: Bicubic Catmull-Rom lookup on 3D ball-dilated export mask R_dil and material R_mat.
 *  - D2: 6-octave fBm ragged strip edge, rough spall cleavage, organic exterior crust, rigid flaps.
 */

#include <math.h>
#include <stdint.h>

#define V3_CH_EDGE_FBM     610u
#define V3_CH_SPALL_FBM    614u
#define V3_INV_U16         (1.0 / 65535.0)
#define V3_EDGE_FBM_TURNS  0.72
#define V3_SPALL_FBM_A1    220.0
#define V3_CRUST_MAX_UM    220.0

static inline void v3_catmull_w(double t, double w[4], double dw[4]) {
    double t2 = t * t;
    double t3 = t2 * t;
    w[0] = -0.5 * t + t2 - 0.5 * t3;
    w[1] =  1.0 - 2.5 * t2 + 1.5 * t3;
    w[2] =  0.5 * t + 2.0 * t2 - 1.5 * t3;
    w[3] = -0.5 * t2 + 0.5 * t3;
    dw[0] = -0.5 + 2.0 * t - 1.5 * t2;
    dw[1] = -5.0 * t + 4.5 * t2;
    dw[2] =  0.5 + 4.0 * t - 4.5 * t2;
    dw[3] = -t + 1.5 * t2;
}

static inline void v3_eval_bicubic_u16_2d(
    const uint16_t *grid, int32_t n_u, int32_t n_z,
    double u_pos, double z_pos, int periodic_u, double r_max, int signed_pan,
    double *out_val, double *out_du, double *out_dz, int *out_has_zero
) {
    int32_t iu0 = (int32_t)floor(u_pos);
    int32_t iz0 = (int32_t)floor(z_pos);
    double tu = u_pos - (double)iu0;
    double tz = z_pos - (double)iz0;
    double wu[4], dwu[4], wz[4], dwz[4];
    v3_catmull_w(tu, wu, dwu);
    v3_catmull_w(tz, wz, dwz);

    double val = 0.0, du = 0.0, dz = 0.0;
    double g_min = 1.0e30, g_max = -1.0e30;
    int has_zero = 0;
    for (int a = 0; a < 4; ++a) {
        int32_t iu = iu0 - 1 + a;
        if (periodic_u) {
            iu %= n_u;
            if (iu < 0) iu += n_u;
        } else {
            if (iu < 0) iu = 0;
            if (iu >= n_u) iu = n_u - 1;
        }
        const uint16_t *row = grid + (size_t)iu * (size_t)n_z;
        double row_v = 0.0, row_dz = 0.0;
        for (int b = 0; b < 4; ++b) {
            int32_t iz = iz0 - 1 + b;
            if (iz < 0) iz = 0;
            if (iz >= n_z) iz = n_z - 1;
            uint16_t raw = row[iz];
            if (raw == 0u) has_zero = 1;
            double v = signed_pan
                ? (((double)raw * V3_INV_U16) * (2.0 * r_max) - r_max)
                : (((double)raw * V3_INV_U16) * r_max);
            if (v < g_min) g_min = v;
            if (v > g_max) g_max = v;
            row_v += wz[b] * v;
            row_dz += dwz[b] * v;
        }
        val += wu[a] * row_v;
        du  += dwu[a] * row_v;
        dz  += wu[a] * row_dz;
    }
    if (val < g_min) val = g_min;
    else if (val > g_max) val = g_max;
    *out_val = val;
    *out_du = du;
    *out_dz = dz;
    *out_has_zero = has_zero;
}

static inline void v3_interp_centroid_z(
    const ScrollParamsC *p, double z_um,
    double *cx, double *cy, double *dcx, double *dcy
) {
    int32_t n_z = p->em_n_z;
    double z_span = p->em_z_hi_um - p->em_z_lo_um;
    if (z_span < 1.0) z_span = 1.0;
    double dz_step = z_span / (double)((n_z > 1) ? (n_z - 1) : 1);
    double s = (z_um - p->em_z_lo_um) / dz_step;
    if (s <= 0.0) {
        *cx = p->em_cx_z[0]; *cy = p->em_cy_z[0]; *dcx = 0.0; *dcy = 0.0;
        return;
    }
    if (s >= (double)(n_z - 1)) {
        *cx = p->em_cx_z[n_z - 1]; *cy = p->em_cy_z[n_z - 1]; *dcx = 0.0; *dcy = 0.0;
        return;
    }
    int32_t iz = (int32_t)floor(s);
    int32_t iz1 = (iz + 1 < n_z) ? (iz + 1) : (n_z - 1);
    double f = s - (double)iz;
    double cx0 = p->em_cx_z[iz], cx1 = p->em_cx_z[iz1];
    double cy0 = p->em_cy_z[iz], cy1 = p->em_cy_z[iz1];
    *cx = cx0 + f * (cx1 - cx0);
    *cy = cy0 + f * (cy1 - cy0);
    *dcx = (cx1 - cx0) / dz_step;
    *dcy = (cy1 - cy0) / dz_step;
}

static inline void v3_eval_export_mask_grid_pt(
    const ScrollParamsC *p, double xw, double yw, double zw,
    double *out_sdf, double out_grad[3], double *out_dmat, double *out_conc, double *out_up
) {
    if (!p->em_enabled || p->em_n_u <= 0 || p->em_n_z <= 0) {
        *out_sdf = -1000.0;
        out_grad[0] = 1.0; out_grad[1] = 0.0; out_grad[2] = 0.0;
        *out_dmat = -1000.0; *out_conc = 0.0; *out_up = 0.0;
        return;
    }
    if (zw < p->em_z_lo_um || zw > p->em_z_hi_um) {
        double dz_o = (zw < p->em_z_lo_um) ? (p->em_z_lo_um - zw) : (zw - p->em_z_hi_um);
        double sgn_z = (zw < p->em_z_lo_um) ? -1.0 : 1.0;
        *out_sdf = dz_o + 100.0;
        out_grad[0] = 0.0; out_grad[1] = 0.0; out_grad[2] = sgn_z;
        *out_dmat = dz_o + 100.0; *out_conc = 0.0; *out_up = 0.0;
        return;
    }
    double cx, cy, dcx, dcy;
    v3_interp_centroid_z(p, zw, &cx, &cy, &dcx, &dcy);
    double z_span = p->em_z_hi_um - p->em_z_lo_um;
    if (z_span < 1.0) z_span = 1.0;
    double z_pos = ((zw - p->em_z_lo_um) / z_span) * (double)(p->em_n_z - 1);
    double inv_dz = (double)(p->em_n_z - 1) / z_span;

    if (!p->em_is_pancake) {
        double dx = xw - cx, dy = yw - cy;
        double rc = hypot(dx, dy);
        double phi = mod_two_pi(atan2(dy, dx));
        double u_pos = (phi / TWO_PI) * (double)p->em_n_u;
        double inv_dp = (double)p->em_n_u / TWO_PI;
        double r_dil, dd_du, dd_dz, r_mat, dm_du, dm_dz;
        int hz1, hz2;
        v3_eval_bicubic_u16_2d(
            p->em_dil_u16, p->em_n_u, p->em_n_z, u_pos, z_pos, 1, p->em_r_max_um, 0,
            &r_dil, &dd_du, &dd_dz, &hz1
        );
        if (r_dil <= 1.0) {
            *out_sdf = 1000.0;
            out_grad[0] = 1.0; out_grad[1] = 0.0; out_grad[2] = 0.0;
            *out_dmat = 1000.0; *out_conc = 0.0; *out_up = 0.0;
            return;
        }
        v3_eval_bicubic_u16_2d(
            p->em_mat_u16, p->em_n_u, p->em_n_z, u_pos, z_pos, 1, p->em_r_max_um, 0,
            &r_mat, &dm_du, &dm_dz, &hz2
        );
        double dr_dp = dd_du * inv_dp;
        double dr_dz = dd_dz * inv_dz;
        double dm_dz_um = dm_dz * inv_dz;
        double er_x = (rc > 1.0e-6) ? (dx / rc) : 1.0;
        double er_y = (rc > 1.0e-6) ? (dy / rc) : 0.0;
        double ep_x = -er_y, ep_y = er_x;
        double r_safe = (rc > 200.0) ? rc : 200.0;
        out_grad[0] = er_x - (dr_dp / r_safe) * ep_x;
        out_grad[1] = er_y - (dr_dp / r_safe) * ep_y;
        double g_rc_z = -(er_x * dcx + er_y * dcy);
        double g_ph_z = -(ep_x * dcx + ep_y * dcy) / r_safe;
        out_grad[2] = g_rc_z - dr_dp * g_ph_z - dr_dz;
        *out_sdf = rc - r_dil;
        *out_dmat = rc - r_mat;
        double rho = (p->em_rho_bar_um > 1.0) ? p->em_rho_bar_um : 1.0;
        double cc = (r_mat > 1.0) ? ((r_dil - r_mat - rho) / rho) : 0.0;
        if (cc < 0.0) cc = 0.0; else if (cc > 2.0) cc = 2.0;
        double unz = (r_mat > 1.0) ? (-dm_dz_um / hypot(1.0, dm_dz_um)) : 0.0;
        if (unz < 0.0) unz = 0.0;
        *out_conc = cc;
        *out_up = unz;
        return;
    }

    double xr = xw - cx, yr = yw - cy;
    double xh = (p->em_x_half_um > 1.0) ? p->em_x_half_um : 1.0;
    if (fabs(xr) >= xh) {
        double sx = (xr >= 0.0) ? 1.0 : -1.0;
        double d_out = fabs(xr) - xh + 10.0;
        *out_sdf = d_out;
        out_grad[0] = sx; out_grad[1] = 0.0; out_grad[2] = 0.0;
        *out_dmat = d_out; *out_conc = 0.0; *out_up = 0.0;
        return;
    }
    double u_pos = ((xr + xh) / (2.0 * xh)) * (double)(p->em_n_u - 1);
    double inv_dx = (double)(p->em_n_u - 1) / (2.0 * xh);
    size_t plane = (size_t)p->em_n_u * (size_t)p->em_n_z;
    double yt_d, dyt_u, dyt_z, yb_d, dyb_u, dyb_z;
    int zt, zb;
    v3_eval_bicubic_u16_2d(
        p->em_dil_u16, p->em_n_u, p->em_n_z, u_pos, z_pos, 0, p->em_r_max_um, 1,
        &yt_d, &dyt_u, &dyt_z, &zt
    );
    v3_eval_bicubic_u16_2d(
        p->em_dil_u16 + plane, p->em_n_u, p->em_n_z, u_pos, z_pos, 0, p->em_r_max_um, 1,
        &yb_d, &dyb_u, &dyb_z, &zb
    );
    if (zt || zb || yt_d <= yb_d + 1.0) {
        *out_sdf = 1000.0;
        out_grad[0] = 0.0; out_grad[1] = 1.0; out_grad[2] = 0.0;
        *out_dmat = 1000.0; *out_conc = 0.0; *out_up = 0.0;
        return;
    }
    double yt_m, d_u1, d_z1, yb_m, d_u2, d_z2;
    int ztm, zbm;
    v3_eval_bicubic_u16_2d(
        p->em_mat_u16, p->em_n_u, p->em_n_z, u_pos, z_pos, 0, p->em_r_max_um, 1,
        &yt_m, &d_u1, &d_z1, &ztm
    );
    v3_eval_bicubic_u16_2d(
        p->em_mat_u16 + plane, p->em_n_u, p->em_n_z, u_pos, z_pos, 0, p->em_r_max_um, 1,
        &yb_m, &d_u2, &d_z2, &zbm
    );
    double d_mat = 1000.0;
    if (!ztm && !zbm && yt_m > yb_m + 1.0) {
        double dt_m = yr - yt_m, db_m = yb_m - yr;
        d_mat = (dt_m > db_m) ? dt_m : db_m;
    }
    *out_dmat = d_mat;
    *out_conc = 0.0;
    *out_up = 0.0;
    double d_top = yr - yt_d, d_bot = yb_d - yr;
    if (d_top >= d_bot) {
        double dtx = dyt_u * inv_dx, dtz = dyt_z * inv_dz;
        *out_sdf = d_top;
        out_grad[0] = -dtx; out_grad[1] = 1.0; out_grad[2] = -dcy + dtx * dcx - dtz;
    } else {
        double dbx = dyb_u * inv_dx, dbz = dyb_z * inv_dz;
        *out_sdf = d_bot;
        out_grad[0] = dbx; out_grad[1] = -1.0; out_grad[2] = dcy - dbx * dcx + dbz;
    }
}

static inline double v3_eval_strip_edge_eps_pt(
    uint64_t seed, int64_t k_nb, double u_um, double z_um
) {
    (void)k_nb;
    double val, ds_, de_;
    v3_eval_fbm_2d_6oct(seed, V3_CH_EDGE_FBM, 71, u_um, z_um, V3_EDGE_FBM_TURNS, &val, &ds_, &de_);
    return val;
}

static inline double v3_eval_spall_fbm_pt(
    uint64_t seed, int32_t spall_idx, double p_tan_um, double dz_um
) {
    double val, ds_, de_;
    v3_eval_fbm_2d_6oct(
        seed, V3_CH_SPALL_FBM, 81 + (int64_t)spall_idx, p_tan_um, dz_um, V3_SPALL_FBM_A1,
        &val, &ds_, &de_
    );
    return val;
}

static inline double v3_eval_exterior_crust_occ_pt(
    double d_mat_um, double export_sdf_um, double conc, double up_nz, double vox_eff, int is_pancake
) {
    if (is_pancake || export_sdf_um >= vox_eff || d_mat_um <= -vox_eff) return 0.0;
    double c_deep = (conc > 0.62) ? (conc - 0.62) : 0.0;
    double cover = 1.35 * (up_nz - 0.48) + 0.28 * c_deep;
    if (cover < 0.0) cover = 0.0; else if (cover > 1.0) cover = 1.0;
    double t_crust = 950.0 * cover;
    if (t_crust <= 18.0) return 0.0;
    double w_t = (vox_eff > 16.0) ? vox_eff : 16.0;
    double f_in = (d_mat_um + 0.5 * w_t) / w_t;
    if (f_in < 0.0) f_in = 0.0; else if (f_in > 1.0) f_in = 1.0;
    double f_out = (t_crust - d_mat_um + 0.5 * w_t) / w_t;
    if (f_out < 0.0) f_out = 0.0; else if (f_out > 1.0) f_out = 1.0;
    double f_mask = (-export_sdf_um + 0.5 * w_t) / w_t;
    if (f_mask < 0.0) f_mask = 0.0; else if (f_mask > 1.0) f_mask = 1.0;
    return f_in * f_out * f_mask;
}

static inline double v3_eval_flaps_pt(
    const ScrollParamsC *p, double xw, double yw, double zw, double vox_eff,
    int32_t *out_flap_id, int32_t *out_src_wrap
) {
    if (out_flap_id) *out_flap_id = -1;
    if (out_src_wrap) *out_src_wrap = -1;
    if (p->n_flaps <= 0) return 0.0;
    double best_occ = 0.0;
    int32_t best_id = -1, best_wrap = -1;
    double w_sm = (vox_eff > 12.0) ? vox_eff : 12.0;
    for (int32_t f = 0; f < p->n_flaps; ++f) {
        double dx = xw - p->fl_origin[3*f + 0];
        double dy = yw - p->fl_origin[3*f + 1];
        double dz = zw - p->fl_origin[3*f + 2];
        double ha = p->fl_hab[2*f + 0], hb = p->fl_hab[2*f + 1];
        double ht = 0.5 * p->fl_thick[f];
        double lim = ((2.0 * ha > hb) ? (2.0 * ha) : hb) + ht + w_sm;
        if (fabs(dx) > lim || fabs(dy) > lim || fabs(dz) > lim) continue;
        const double *rt = p->fl_rot + (size_t)f * 9;
        double lu = rt[0]*dx + rt[1]*dy + rt[2]*dz;
        double lv = rt[3]*dx + rt[4]*dy + rt[5]*dz;
        double ln = rt[6]*dx + rt[7]*dy + rt[8]*dz;
        double d_u = (-lu > lu - 2.0 * ha) ? (-lu) : (lu - 2.0 * ha);
        double d_v = fabs(lv) - hb;
        double d_n = fabs(ln) - ht;
        double sd = (d_u > d_v) ? d_u : d_v;
        if (d_n > sd) sd = d_n;
        if (sd >= 0.5 * w_sm) continue;
        double occ = 0.5 - sd / w_sm;
        if (occ < 0.0) occ = 0.0; else if (occ > 1.0) occ = 1.0;
        if (occ > best_occ) {
            best_occ = occ;
            best_id = f;
            best_wrap = p->fl_src_wrap[f];
        }
    }
    if (out_flap_id) *out_flap_id = best_id;
    if (out_src_wrap) *out_src_wrap = best_wrap;
    return best_occ;
}

#endif /* VESUVIUS_SCROLL_V3_EXTERIOR_H */
