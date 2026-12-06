/* V5c analytic-inverse kink-hinge slabs (V5KinkOp) and 3D undercut canyon cutters (V5CutterOp).
 *
 * Bit-for-bit C99 mirror of ``src/vesuvius_synth/consolidated/scroll/v5_kinks.py``.
 * Included by ``scroll_eval.c`` right after ``scroll_v5_folds.h``.
 */

#ifndef VESUVIUS_SCROLL_V5_KINKS_H
#define VESUVIUS_SCROLL_V5_KINKS_H

#define V5_CH_KINK_WANDER 638
#define V5_CH_CUTTER_ROUGH 639

static inline void v5_c1_noise1_val_deriv(
    uint64_t seed, uint32_t ch, int64_t salt, double x,
    double *v_out, double *dx_out
) {
    const double inv_2p53 = 1.0 / (double)(1ULL << 53);
    int64_t ix = (int64_t)floor(x);
    double f = x - (double)ix;
    double w = f * f * (3.0 - 2.0 * f);
    double dw = 6.0 * f * (1.0 - f);
    double v0 = 2.0 * ((double)(counter_hash_u64_pt(seed, ch, ix, 0, 0, salt) >> 11) * inv_2p53) - 1.0;
    double v1 = 2.0 * ((double)(counter_hash_u64_pt(seed, ch, ix + 1, 0, 0, salt) >> 11) * inv_2p53) - 1.0;
    *v_out = v0 + w * (v1 - v0);
    *dx_out = (v1 - v0) * dw;
}

static inline void v5_c1_noise2_val_grad(
    uint64_t seed, uint32_t ch, int64_t salt, double x, double y,
    double *v_out, double *dx_out, double *dy_out
) {
    const double inv_2p53 = 1.0 / (double)(1ULL << 53);
    int64_t ix = (int64_t)floor(x);
    int64_t iy = (int64_t)floor(y);
    double fx = x - (double)ix;
    double fy = y - (double)iy;
    double wx = fx * fx * (3.0 - 2.0 * fx), dwx = 6.0 * fx * (1.0 - fx);
    double wy = fy * fy * (3.0 - 2.0 * fy), dwy = 6.0 * fy * (1.0 - fy);
    double c00 = 2.0 * ((double)(counter_hash_u64_pt(seed, ch, ix, iy, 0, salt) >> 11) * inv_2p53) - 1.0;
    double c10 = 2.0 * ((double)(counter_hash_u64_pt(seed, ch, ix + 1, iy, 0, salt) >> 11) * inv_2p53) - 1.0;
    double c01 = 2.0 * ((double)(counter_hash_u64_pt(seed, ch, ix, iy + 1, 0, salt) >> 11) * inv_2p53) - 1.0;
    double c11 = 2.0 * ((double)(counter_hash_u64_pt(seed, ch, ix + 1, iy + 1, 0, salt) >> 11) * inv_2p53) - 1.0;
    double r0 = c00 + wx * (c10 - c00);
    double r1 = c01 + wx * (c11 - c01);
    *v_out = r0 + wy * (r1 - r0);
    *dx_out = ((c10 - c00) * (1.0 - wy) + (c11 - c01) * wy) * dwx;
    *dy_out = (r1 - r0) * dwy;
}

/* === Piecewise-quadratic kink-hinge inverse Dual3 === */

static inline void v5_kink_h_val_deriv(
    double s, double lp, double w_sh, double *h_out, double *dh_out
) {
    double a = fabs(s);
    if (a <= lp) { *h_out = 1.0; *dh_out = 0.0; return; }
    if (a >= lp + w_sh) { *h_out = 0.0; *dh_out = 0.0; return; }
    double sgn = (s >= 0.0) ? 1.0 : -1.0;
    double u = (lp + w_sh - a) / w_sh;
    if (u <= 0.5) {
        *h_out = 2.0 * u * u;
        *dh_out = -sgn * (4.0 * u / w_sh);
    } else {
        double v = 1.0 - u;
        *h_out = 1.0 - 2.0 * v * v;
        *dh_out = -sgn * (4.0 * v / w_sh);
    }
}

static inline double v5_kink_invert_s_scalar(double sp, double c, double lp, double w_sh) {
    double y0 = -(lp + w_sh);
    double y5 = lp + w_sh;
    if (sp <= y0 || sp >= y5) return sp;
    double y2 = -lp + c;
    double y3 = lp + c;
    if (sp >= y2 && sp <= y3) return sp - c;
    double y1 = -(lp + 0.5 * w_sh) + 0.5 * c;
    double y4 = (lp + 0.5 * w_sh) + 0.5 * c;
    double w2 = w_sh * w_sh;
    double s_est;
    if (sp < y1) {
        double dl = sp - y0;
        double rad = w2 + 8.0 * c * dl;
        double u = (2.0 * dl) / (w_sh + sqrt(rad > 0.0 ? rad : 0.0));
        s_est = y0 + w_sh * u;
    } else if (sp < y2) {
        double dl = y2 - sp;
        double rad = w2 + 8.0 * c * dl;
        double v = (2.0 * dl) / (w_sh + sqrt(rad > 0.0 ? rad : 0.0));
        s_est = -lp - w_sh * v;
    } else if (sp <= y4) {
        double dl = sp - y3;
        double rad = w2 - 8.0 * c * dl;
        double v = (2.0 * dl) / (w_sh + sqrt(rad > 0.0 ? rad : 0.0));
        s_est = lp + w_sh * v;
    } else {
        double dl = y5 - sp;
        double rad = w2 - 8.0 * c * dl;
        double u = (2.0 * dl) / (w_sh + sqrt(rad > 0.0 ? rad : 0.0));
        s_est = y5 - w_sh * u;
    }
    for (int it = 0; it < 2; ++it) {
        double hv, dh;
        v5_kink_h_val_deriv(s_est, lp, w_sh, &hv, &dh);
        double denom = 1.0 + c * dh;
        if (fabs(denom) > EPS) s_est -= (s_est + c * hv - sp) / denom;
    }
    return s_est;
}

static inline void v5_kink_f_tb(
    const V5StackParamsC *v5, int idx, uint64_t seed, double t, double b,
    double *fv_out, double *dt_out, double *db_out
) {
    double lt = v5->k_half_t[idx];
    double lb = v5->k_half_b[idx];
    if (fabs(t) >= lt || fabs(b) >= lb) {
        *fv_out = 0.0; *dt_out = 0.0; *db_out = 0.0;
        return;
    }
    double wt, dwt, wb, dwb;
    v5_quintic_w((t / lt) * (t / lt), &wt, &dwt);
    v5_quintic_w((b / lb) * (b / lb), &wb, &dwb);
    double dwt_dt = dwt * (2.0 * t / (lt * lt));
    double dwb_db = dwb * (2.0 * b / (lb * lb));

    double wa = v5->k_wander_amp[idx];
    int64_t salt = (int64_t)v5->k_salt[idx];
    double inv_l1 = 1.0 / 3200.0;
    double inv_l2 = 1.0 / 1150.0;
    double n1, dn1, n2, dn2;
    v5_c1_noise1_val_deriv(seed, V5_CH_KINK_WANDER, salt, b * inv_l1, &n1, &dn1);
    v5_c1_noise1_val_deriv(seed, V5_CH_KINK_WANDER, salt + 37, b * inv_l2, &n2, &dn2);
    double th = wa * (0.72 * n1 + 0.28 * n2);
    double dth_db = wa * (0.72 * dn1 * inv_l1 + 0.28 * dn2 * inv_l2);

    double wh = v5->k_w_hinge[idx];
    double xi = (t - th) / wh;
    double inv_sq = 1.0 / sqrt(1.0 + xi * xi);
    double ramp = xi * inv_sq;
    double dr_dxi = inv_sq * inv_sq * inv_sq;
    double dr_dt = dr_dxi / wh;
    double dr_db = -dr_dt * dth_db;

    *fv_out = ramp * wt * wb;
    *dt_out = (dr_dt * wt + ramp * dwt_dt) * wb;
    *db_out = (dr_db * wb + ramp * dwb_db) * wt;
}

static inline void v5_kinks_inverse_dual_pt(
    const V5StackParamsC *v5, uint64_t seed, Dual3 *qx, Dual3 *qy, Dual3 *qz
) {
    if (!v5->enabled || v5->n_kinks <= 0) return;
    for (int k = v5->n_kinks - 1; k >= 0; --k) {
        double px = qx->v, py = qy->v, pz = qz->v;
        if (!v5_in_aabb(v5->k_aabb_lo, v5->k_aabb_hi, k, px, py, pz)) continue;
        const double *c = v5->k_center + 3 * k;
        const double *a = v5->k_a + 3 * k;
        const double *e1 = v5->k_e1 + 3 * k;
        const double *e2 = v5->k_e2 + 3 * k;
        double dx = px - c[0], dy = py - c[1], dz = pz - c[2];
        double sp = a[0] * dx + a[1] * dy + a[2] * dz;
        double lp = v5->k_l_plat[k], w_sh = v5->k_w_sh[k];
        if (fabs(sp) >= lp + w_sh) continue;
        double t = e1[0] * dx + e1[1] * dy + e1[2] * dz;
        double b = e2[0] * dx + e2[1] * dy + e2[2] * dz;
        double fv, df_dt, df_db;
        v5_kink_f_tb(v5, k, seed, t, b, &fv, &df_dt, &df_db);
        if (fabs(fv) < EPS && fabs(df_dt) < EPS && fabs(df_db) < EPS) continue;
        double amp = v5->k_amp[k];
        double c_val = amp * fv;
        double s = v5_kink_invert_s_scalar(sp, c_val, lp, w_sh);
        double hv, dh_ds;
        v5_kink_h_val_deriv(s, lp, w_sh, &hv, &dh_ds);
        double ds = s - sp;
        double denom = 1.0 + c_val * dh_ds;
        if (denom < EPS) denom = EPS;
        qx->v = px + ds * a[0];
        qy->v = py + ds * a[1];
        qz->v = pz + ds * a[2];
        for (int j = 0; j < 3; ++j) {
            double gsp = a[0] * qx->g[j] + a[1] * qy->g[j] + a[2] * qz->g[j];
            double gt = e1[0] * qx->g[j] + e1[1] * qy->g[j] + e1[2] * qz->g[j];
            double gb = e2[0] * qx->g[j] + e2[1] * qy->g[j] + e2[2] * qz->g[j];
            double gs = (gsp - amp * hv * (df_dt * gt + df_db * gb)) / denom;
            double dgs = gs - gsp;
            qx->g[j] += dgs * a[0];
            qy->g[j] += dgs * a[1];
            qz->g[j] += dgs * a[2];
        }
    }
}

/* === 3D exterior undercut canyon cutters === */

static inline void v5_cutters_sdf_pt(
    const V5StackParamsC *v5, uint64_t seed, double px, double py, double pz,
    double *d_out, double g_out[3]
) {
    double best_d = 1.0e6;
    double bgx = 0.0, bgy = 0.0, bgz = 1.0;
    if (v5 == NULL || !v5->enabled || v5->n_cutters <= 0) {
        *d_out = best_d;
        g_out[0] = 0.0; g_out[1] = 0.0; g_out[2] = 0.0;
        return;
    }
    for (int idx = 0; idx < v5->n_cutters; ++idx) {
        if (!v5_in_aabb(v5->c_aabb_lo, v5->c_aabb_hi, idx, px, py, pz)) continue;
        const double *o = v5->c_origin + 3 * idx;
        const double *di = v5->c_dir_in + 3 * idx;
        const double *lt = v5->c_lat + 3 * idx;
        const double *tk = v5->c_thk + 3 * idx;
        double dx = px - o[0], dy = py - o[1], dz = pz - o[2];
        double p_in = di[0] * dx + di[1] * dy + di[2] * dz;
        double p_lat = lt[0] * dx + lt[1] * dy + lt[2] * dz;
        double p_thk = tk[0] * dx + tk[1] * dy + tk[2] * dz;

        double depth = v5->c_depth[idx];
        double hw_l = v5->c_hw_lat[idx];
        double r_amp = v5->c_rough[idx];
        int64_t salt = (int64_t)v5->c_salt[idx];

        double n0, n0_i, n0_l, n1, n1_i, n1_l, n2, n2_i, n2_l;
        v5_c1_noise2_val_grad(seed, V5_CH_CUTTER_ROUGH, salt, p_in / 1400.0, p_lat / 1400.0, &n0, &n0_i, &n0_l);
        v5_c1_noise2_val_grad(seed, V5_CH_CUTTER_ROUGH, salt + 19, p_in / 460.0, p_lat / 460.0, &n1, &n1_i, &n1_l);
        v5_c1_noise2_val_grad(seed, V5_CH_CUTTER_ROUGH, salt + 41, p_in / 160.0, p_lat / 160.0, &n2, &n2_i, &n2_l);
        double hc = r_amp * (0.60 * n0 + 0.28 * n1 + 0.12 * n2);
        double dhc_di = r_amp * (0.60 * n0_i / 1400.0 + 0.28 * n1_i / 460.0 + 0.12 * n2_i / 160.0);
        double dhc_dl = r_amp * (0.60 * n0_l / 1400.0 + 0.28 * n1_l / 460.0 + 0.12 * n2_l / 160.0);

        double u_in = p_in / (depth > 1.0 ? depth : 1.0);
        if (u_in < 0.0) u_in = 0.0;
        if (u_in > 1.0) u_in = 1.0;
        double lat_r = fabs(p_lat) / (hw_l > 1.0 ? hw_l : 1.0);
        if (lat_r > 1.0) lat_r = 1.0;
        double tau_l = 1.0 - lat_r * lat_r;
        if (tau_l < 0.0) tau_l = 0.0;
        double h0 = v5->c_hw_throat[idx];
        double h1 = v5->c_hw_belly[idx];
        double bell = 4.0 * u_in * (1.0 - u_in);
        double rw, rw_i, rw_l;
        v5_c1_noise2_val_grad(seed, V5_CH_CUTTER_ROUGH, salt + 73, p_in / 650.0, p_lat / 650.0, &rw, &rw_i, &rw_l);
        double tap_in = 1.0 - u_in * u_in;
        if (tap_in < 0.0) tap_in = 0.0;
        double h_thk = (h0 + (h1 - h0) * bell) * tap_in * pow(tau_l, 0.7) * (1.0 + 0.30 * rw);

        double w_rel = p_thk - hc;
        double sgn_w = (w_rel >= 0.0) ? 1.0 : -1.0;
        double d_thk = fabs(w_rel) - h_thk;
        double depth_eff = depth * (1.0 - 0.35 * lat_r * lat_r) + 0.45 * r_amp * n0;
        double d_tip = p_in - depth_eff;
        double d_lat = fabs(p_lat) - hw_l;
        double d_mouth = -p_in - 5500.0;

        double dc, gx, gy, gz;
        if (d_thk >= d_tip && d_thk >= d_lat && d_thk >= d_mouth) {
            dc = d_thk;
            gx = sgn_w * (tk[0] - dhc_di * di[0] - dhc_dl * lt[0]);
            gy = sgn_w * (tk[1] - dhc_di * di[1] - dhc_dl * lt[1]);
            gz = sgn_w * (tk[2] - dhc_di * di[2] - dhc_dl * lt[2]);
            double gn = sqrt(gx * gx + gy * gy + gz * gz);
            if (gn < EPS) gn = EPS;
            gx /= gn; gy /= gn; gz /= gn;
        } else if (d_tip >= d_lat && d_tip >= d_mouth) {
            dc = d_tip; gx = di[0]; gy = di[1]; gz = di[2];
        } else if (d_lat >= d_mouth) {
            double sl = (p_lat >= 0.0) ? 1.0 : -1.0;
            dc = d_lat; gx = sl * lt[0]; gy = sl * lt[1]; gz = sl * lt[2];
        } else {
            dc = d_mouth; gx = -di[0]; gy = -di[1]; gz = -di[2];
        }
        if (dc < best_d) {
            best_d = dc;
            bgx = gx; bgy = gy; bgz = gz;
        }
    }
    *d_out = best_d;
    if (best_d < 1.0e5) {
        g_out[0] = bgx; g_out[1] = bgy; g_out[2] = bgz;
    } else {
        g_out[0] = 0.0; g_out[1] = 0.0; g_out[2] = 0.0;
    }
}

#endif
