/* V5 coupled 3D continuum folds, oblique GHSS trains, drag-folded tears, and packet warp.
 *
 * Bit-for-bit C99 mirror of ``src/vesuvius_synth/consolidated/scroll/v5_folds.py``.
 * Included by ``scroll_eval.c`` right after ``scroll_v3_buckling.h``.
 */

#ifndef VESUVIUS_SCROLL_V5_FOLDS_H
#define VESUVIUS_SCROLL_V5_FOLDS_H

#define V5_CH_PACKET_WARP 631
#define V5_CH_CAVERN_OPEN 635
#define V5_GHSS_KIND_SWIRL 1

struct V5StackParamsC {
    int32_t enabled;
    /* Compact 3D Rodrigues bends (det J == 1, 0-Newton) */
    int32_t n_bends;
    const double *b_center;  /* (B, 3) */
    const double *b_axis;    /* (B, 3) */
    const double *b_angle;   /* (B,) */
    const double *b_r_in;
    const double *b_r_out;
    const double *b_l_in;
    const double *b_l_out;
    const double *b_aabb_lo; /* (B, 3) */
    const double *b_aabb_hi; /* (B, 3) */
    /* Oblique GHSS fold train (1 + h_s >= 0.25) */
    int32_t n_ghss;
    const int32_t *g_kind;
    const int32_t *g_salt;
    const double *g_center;  /* (G, 3) */
    const double *g_a;       /* (G, 3) */
    const double *g_e1;      /* (G, 3) */
    const double *g_e2;      /* (G, 3) */
    const double *g_amp;
    const double *g_wl;
    const double *g_w2;
    const double *g_ls;
    const double *g_b_ref;
    const double *g_aabb_lo; /* (G, 3) */
    const double *g_aabb_hi; /* (G, 3) */
    /* Drag-folded widening tears (0-Newton rational quadratic) */
    int32_t n_tears;
    const double *t_center;  /* (F, 3) */
    const double *t_a;       /* (F, 3) */
    const double *t_b;       /* (F, 3) */
    const double *t_n;       /* (F, 3) */
    const double *t_hl_a;
    const double *t_hl_b;
    const double *t_drag_w;
    const double *t_slip_s0;
    const double *t_open_peak;
    const double *t_open_asym;
    const double *t_rough_amp;
    const int32_t *t_salt;
    const double *t_aabb_lo; /* (F, 3) */
    const double *t_aabb_hi; /* (F, 3) */
    /* Seam-free 2-octave monotone slot packet warp W_p */
    int32_t pw_enabled;
    double pw_delta0, pw_amp0, pw_cxy0, pw_cz0;
    double pw_delta1, pw_amp1, pw_cxy1, pw_cz1;
    double pw_r_inner, pw_r_outer;
    int32_t pw_n_turns;
    /* V5c analytic-inverse kink-hinge slabs (0-Newton, det J >= 0.44) */
    int32_t n_kinks;
    const double *k_center;     /* (K, 3) */
    const double *k_a;          /* (K, 3) */
    const double *k_e1;         /* (K, 3) */
    const double *k_e2;         /* (K, 3) */
    const double *k_amp;
    const double *k_w_hinge;
    const double *k_half_t;
    const double *k_half_b;
    const double *k_l_plat;
    const double *k_w_sh;
    const double *k_wander_amp;
    const int32_t *k_salt;
    const double *k_aabb_lo;    /* (K, 3) */
    const double *k_aabb_hi;    /* (K, 3) */
    /* V5c sparse 3D exterior undercut canyon cutters */
    int32_t n_cutters;
    const double *c_origin;     /* (C, 3) */
    const double *c_dir_in;     /* (C, 3) */
    const double *c_lat;        /* (C, 3) */
    const double *c_thk;        /* (C, 3) */
    const double *c_depth;
    const double *c_hw_lat;
    const double *c_hw_throat;
    const double *c_hw_belly;
    const double *c_rough;
    const int32_t *c_salt;
    const double *c_aabb_lo;    /* (C, 3) */
    const double *c_aabb_hi;    /* (C, 3) */
    /* V5s exact donor-backed 3D tetrahedral ribbons */
    int32_t r_n_strips;
    int32_t r_n_segs;
    const int16_t *r_src_wrap;  /* (R,) */
    const int8_t *r_ply_kind;   /* (R,) */
    const int8_t *r_detached;   /* (R,) */
    const int32_t *r_src_q;     /* (S, 4, 3) */
    const int32_t *r_dst_q;     /* (S, 4, 3) */
    const float *r_rho_src;     /* (S,) */
    const int32_t *r_seg_strip; /* (M,) */
    const int32_t *r_seg_st0;   /* (M,) */
    const int8_t *r_seg_par;    /* (M,) */
    const double *r_seg_slo;    /* (M, 3) */
    const double *r_seg_shi;    /* (M, 3) */
    const double *r_seg_dlo;    /* (M, 3) */
    const double *r_seg_dhi;    /* (M, 3) */
    double r_sg_orig[3];
    double r_sg_cell;
    int32_t r_sg_nx, r_sg_ny, r_sg_nz;
    const int32_t *r_sg_off;
    const int32_t *r_sg_ids;
    double r_dg_orig[3];
    double r_dg_cell;
    int32_t r_dg_nx, r_dg_ny, r_dg_nz;
    const int32_t *r_dg_off;
    const int32_t *r_dg_ids;
};

static inline void v5_quintic_w(double t, double *w_out, double *dw_out) {
    if (t <= 0.0) { *w_out = 1.0; *dw_out = 0.0; return; }
    if (t >= 1.0) { *w_out = 0.0; *dw_out = 0.0; return; }
    double t2 = t * t;
    double t3 = t2 * t;
    double om = 1.0 - t;
    *w_out = 1.0 - t3 * (10.0 + t * (-15.0 + 6.0 * t));
    *dw_out = -30.0 * t2 * om * om;
}

static inline void v5_rq_fwd(
    double x, double x0, double x1, double y0, double y1,
    double *y_out, double *dy_dx_out, double *dy_dy1_out
) {
    double h = x1 - x0;
    double dy = y1 - y0;
    double delta = dy / h;
    double t = (x - x0) / h;
    double om = 1.0 - t;
    double p = t * om;
    double dq = delta + (2.0 - 2.0 * delta) * p;
    double nq = delta * t * t + p;
    double rat = nq / dq;
    *y_out = y0 + dy * rat;
    *dy_dx_out = (delta * delta * (t * t + 2.0 * delta * p + om * om)) / (dq * dq);
    double d_rat_dd = (t * t * dq - nq * (1.0 - 2.0 * p)) / (dq * dq);
    *dy_dy1_out = rat + delta * d_rat_dd;
}

static inline void v5_rq_inv(
    double y, double x0, double x1, double y0, double y1,
    double *x_out, double *dy_dx_out, double *dy_dy1_out
) {
    double h = x1 - x0;
    double dy = y1 - y0;
    double delta = dy / h;
    double u = (y - y0) / dy;
    if (u <= 0.0) { *x_out = x0; *dy_dx_out = 1.0; *dy_dy1_out = 0.0; return; }
    if (u >= 1.0) { *x_out = x1; *dy_dx_out = 1.0; *dy_dy1_out = 1.0; return; }
    double k = 2.0 * (1.0 - delta);
    double qa = (delta - 1.0) + u * k;
    double qb = 1.0 - u * k;
    double qc = -u * delta;
    double disc = qb * qb - 4.0 * qa * qc;
    double sq = sqrt(disc > 0.0 ? disc : 0.0);
    double t;
    if (qb >= 0.0) {
        double den = qb + sq;
        t = (2.0 * (-qc)) / (den > EPS ? den : EPS);
    } else if (fabs(qa) > 1.0e-30) {
        t = (-qb + sq) / (2.0 * qa);
    } else {
        t = u;
    }
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    double x = x0 + h * t;
    double y_dummy;
    v5_rq_fwd(x, x0, x1, y0, y1, &y_dummy, dy_dx_out, dy_dy1_out);
    *x_out = x;
}

static inline int v5_in_aabb(const double *lo, const double *hi, int i, double x, double y, double z) {
    const double *a = lo + 3 * i;
    const double *b = hi + 3 * i;
    return (x >= a[0] && x <= b[0] && y >= a[1] && y <= b[1] && z >= a[2] && z <= b[2]);
}

/* === Compact 3D Bends inverse Dual3 === */

static inline void v5_bends_inverse_dual_pt(
    const V5StackParamsC *v5, Dual3 *qx, Dual3 *qy, Dual3 *qz
) {
    if (!v5->enabled || v5->n_bends <= 0) return;
    for (int b = v5->n_bends - 1; b >= 0; --b) {
        double px = qx->v, py = qy->v, pz = qz->v;
        if (!v5_in_aabb(v5->b_aabb_lo, v5->b_aabb_hi, b, px, py, pz)) continue;
        const double *c = v5->b_center + 3 * b;
        const double *a = v5->b_axis + 3 * b;
        double dx = px - c[0], dy = py - c[1], dz = pz - c[2];
        double za = a[0] * dx + a[1] * dy + a[2] * dz;
        double lo = v5->b_l_out[b];
        if (fabs(za) >= lo) continue;
        double rx = dx - a[0] * za, ry = dy - a[1] * za, rz = dz - a[2] * za;
        double r2 = rx * rx + ry * ry + rz * rz;
        double ro = v5->b_r_out[b];
        if (r2 >= ro * ro) continue;
        double ri = v5->b_r_in[b], li = v5->b_l_in[b];
        double inv_dr = 1.0 / fmax(ro * ro - ri * ri, EPS);
        double inv_dz = 1.0 / fmax(lo * lo - li * li, EPS);
        double wr, dwr, wz, dwz;
        v5_quintic_w((r2 - ri * ri) * inv_dr, &wr, &dwr);
        v5_quintic_w((za * za - li * li) * inv_dz, &wz, &dwz);
        double ang = -v5->b_angle[b];
        double th = ang * wr * wz;
        if (fabs(th) < EPS) continue;
        double cs = cos(th), sn = sin(th);
        double kx = a[1] * rz - a[2] * ry;
        double ky = a[2] * rx - a[0] * rz;
        double kz = a[0] * ry - a[1] * rx;
        double qrx = cs * rx + sn * kx;
        double qry = cs * ry + sn * ky;
        double qrz = cs * rz + sn * kz;
        qx->v = c[0] + a[0] * za + qrx;
        qy->v = c[1] + a[1] * za + qry;
        qz->v = c[2] + a[2] * za + qrz;

        double wx = a[1] * qrz - a[2] * qry;
        double wy = a[2] * qrx - a[0] * qrz;
        double wz_v = a[0] * qry - a[1] * qrx;
        double cr_s = ang * wz * dwr * inv_dr * 2.0;
        double cz_s = ang * wr * dwz * inv_dz * 2.0 * za;
        double gth_x = cr_s * rx + cz_s * a[0];
        double gth_y = cr_s * ry + cz_s * a[1];
        double gth_z = cr_s * rz + cz_s * a[2];
        double om_c = 1.0 - cs;
        for (int k = 0; k < 3; ++k) {
            double gx = qx->g[k], gy = qy->g[k], gz = qz->g[k];
            double dot_a = a[0] * gx + a[1] * gy + a[2] * gz;
            double cr_x = a[1] * gz - a[2] * gy;
            double cr_y = a[2] * gx - a[0] * gz;
            double cr_z = a[0] * gy - a[1] * gx;
            double gth_d = gth_x * gx + gth_y * gy + gth_z * gz;
            qx->g[k] = cs * gx + sn * cr_x + om_c * a[0] * dot_a + wx * gth_d;
            qy->g[k] = cs * gy + sn * cr_y + om_c * a[1] * dot_a + wy * gth_d;
            qz->g[k] = cs * gz + sn * cr_z + om_c * a[2] * dot_a + wz_v * gth_d;
        }
    }
}

/* === Oblique GHSS Fold Train inverse Dual3 === */

static inline void v5_ghss_profile_p(
    const V5StackParamsC *v5, int g, uint64_t seed, double p1, double p2,
    double *val_out, double *dp1_out, double *dp2_out
) {
    double wl = v5->g_wl[g], w2 = v5->g_w2[g];
    if (v5->g_kind[g] == V5_GHSS_KIND_SWIRL) {
        double u1 = p1 / wl, u2 = p2 / w2;
        double r2 = u1 * u1 + u2 * u2;
        if (r2 >= 1.0) { *val_out = 0.0; *dp1_out = 0.0; *dp2_out = 0.0; return; }
        double w, dw;
        v5_quintic_w(r2, &w, &dw);
        *val_out = w;
        *dp1_out = dw * (2.0 * u1 / wl);
        *dp2_out = dw * (2.0 * u2 / w2);
        return;
    }
    double u2 = p2 / w2;
    if (fabs(u2) >= 1.0) { *val_out = 0.0; *dp1_out = 0.0; *dp2_out = 0.0; return; }
    double u1 = p1 / (2.6 * wl);
    if (fabs(u1) >= 1.0) { *val_out = 0.0; *dp1_out = 0.0; *dp2_out = 0.0; return; }
    double env2, denv2, env1, denv1;
    v5_quintic_w(u2 * u2, &env2, &denv2);
    v5_quintic_w(u1 * u1, &env1, &denv1);
    double de2_dp2 = denv2 * (2.0 * u2 / w2);
    double de1_dp1 = denv1 * (2.0 * u1 / (2.6 * wl));
    double tau = p1 / wl + 0.14 * sin(1.8 * u2);
    double dtau_dp2 = 0.14 * 1.8 * cos(1.8 * u2) / w2;
    double zv, dz, zpp_d, dt_d, mb_d;
    int64_t hi_d;
    v3_eval_z_hinge_profile(seed, v5->g_salt[g], tau, v5->g_b_ref[g], &zv, &dz, &zpp_d, &hi_d, &dt_d, &mb_d);
    *val_out = zv * env1 * env2;
    *dp1_out = ((dz / wl) * env1 + zv * de1_dp1) * env2;
    *dp2_out = (dz * dtau_dp2 * env2 + zv * de2_dp2) * env1;
}

static inline void v5_ghss_inverse_dual_pt(
    const V5StackParamsC *v5, uint64_t seed, Dual3 *qx, Dual3 *qy, Dual3 *qz
) {
    if (!v5->enabled || v5->n_ghss <= 0) return;
    for (int g = v5->n_ghss - 1; g >= 0; --g) {
        double px = qx->v, py = qy->v, pz = qz->v;
        if (!v5_in_aabb(v5->g_aabb_lo, v5->g_aabb_hi, g, px, py, pz)) continue;
        const double *c = v5->g_center + 3 * g;
        const double *a = v5->g_a + 3 * g;
        double dx = px - c[0], dy = py - c[1], dz = pz - c[2];
        double s_p = a[0] * dx + a[1] * dy + a[2] * dz;
        double ls = v5->g_ls[g];
        if (fabs(s_p) >= ls) continue;
        const double *e1 = v5->g_e1 + 3 * g;
        const double *e2 = v5->g_e2 + 3 * g;
        double p1 = e1[0] * dx + e1[1] * dy + e1[2] * dz;
        double p2 = e2[0] * dx + e2[1] * dy + e2[2] * dz;
        double prof, dp1, dp2;
        v5_ghss_profile_p(v5, g, seed, p1, p2, &prof, &dp1, &dp2);
        double amp = v5->g_amp[g];
        double ap = amp * prof;
        if (fabs(ap) < EPS) continue;

        double lo = fmax(-ls, s_p - fabs(ap));
        double hi = fmin(ls, s_p + fabs(ap));
        double w0, dw0;
        v5_quintic_w((s_p / ls) * (s_p / ls), &w0, &dw0);
        double s = fmax(lo, fmin(hi, s_p - ap * w0));
        double inv_ls2 = 1.0 / (ls * ls);
        double es = 0.0, dw = 0.0, des_ds = 0.0;
        for (int it = 0; it < 12; ++it) {
            v5_quintic_w(s * s * inv_ls2, &es, &dw);
            des_ds = dw * (2.0 * s * inv_ls2);
            double gv = s + ap * es - s_p;
            if (fabs(gv) < 1.0e-13) break;
            if (gv < 0.0) lo = s; else hi = s;
            double dg = 1.0 + ap * des_ds;
            double step = gv / fmax(dg, 0.1);
            if (fabs(step) < 1.0e-13) { s -= step; break; }
            double sn = s - step;
            s = (sn < lo || sn > hi) ? (0.5 * (lo + hi)) : sn;
        }
        v5_quintic_w(s * s * inv_ls2, &es, &dw);
        des_ds = dw * (2.0 * s * inv_ls2);
        double h = ap * es;
        double h_s = ap * des_ds;
        double h_p1 = amp * dp1 * es;
        double h_p2 = amp * dp2 * es;
        qx->v -= a[0] * h;
        qy->v -= a[1] * h;
        qz->v -= a[2] * h;
        double inv_den = 1.0 / (1.0 + h_s);
        for (int k = 0; k < 3; ++k) {
            double gx = qx->g[k], gy = qy->g[k], gz = qz->g[k];
            double gp1 = e1[0] * gx + e1[1] * gy + e1[2] * gz;
            double gp2 = e2[0] * gx + e2[1] * gy + e2[2] * gz;
            double gsp = a[0] * gx + a[1] * gy + a[2] * gz;
            double gs = (gsp - h_p1 * gp1 - h_p2 * gp2) * inv_den;
            double dgs = gs - gsp;
            qx->g[k] = gx + a[0] * dgs;
            qy->g[k] = gy + a[1] * dgs;
            qz->g[k] = gz + a[2] * dgs;
        }
    }
}

/* === Drag-Folded Widening Tears inverse Dual3 === */

static inline void v5_tear_open_ab(
    const V5StackParamsC *v5, int f, uint64_t seed, double a_v, double b_v,
    double *op_v, double *on_v, double *op_da, double *op_db, double *on_da, double *on_db
) {
    double hl_a = v5->t_hl_a[f], hl_b = v5->t_hl_b[f];
    double ua = a_v / hl_a, ub = b_v / hl_b;
    if (fabs(ua) >= 1.0 || fabs(ub) >= 1.0) {
        *op_v = *on_v = *op_da = *op_db = *on_da = *on_db = 0.0;
        return;
    }
    double wa, dwa, wb, dwb;
    v5_quintic_w(ua * ua, &wa, &dwa);
    v5_quintic_w(ub * ub, &wb, &dwb);
    double dwa_da = dwa * (2.0 * ua / hl_a);
    double dwb_db = dwb * (2.0 * ub / hl_b);
    double a0 = v5->t_open_peak[f], alpha = v5->t_open_asym[f], ra = v5->t_rough_amp[f];
    double base = a0 * wa * wb;
    double db_da = a0 * dwa_da * wb;
    double db_db = a0 * wa * dwb_db;
    if (ra <= 0.0) {
        *op_v = alpha * base; *on_v = (1.0 - alpha) * base;
        *op_da = alpha * db_da; *op_db = alpha * db_db;
        *on_da = (1.0 - alpha) * db_da; *on_db = (1.0 - alpha) * db_db;
        return;
    }
    int sid = v5->t_salt[f];
    double np_v, np_a, np_b, nn_v, nn_a, nn_b;
    v3_eval_fbm_2d_6oct(seed, V5_CH_CAVERN_OPEN, sid * 2, a_v, b_v, 1.0, &np_v, &np_a, &np_b);
    v3_eval_fbm_2d_6oct(seed, V5_CH_CAVERN_OPEN, sid * 2 + 1, a_v, b_v, 1.0, &nn_v, &nn_a, &nn_b);
    double tp = tanh(np_v);
    double tn = tanh(nn_v);
    double mp_raw = 0.88 + 1.15 * ra * tp;
    double mn_raw = 0.88 + 1.15 * ra * tn;
    double mp = (mp_raw > 0.0) ? mp_raw : 0.0;
    double mn = (mn_raw > 0.0) ? mn_raw : 0.0;
    double dmp = (mp_raw > 0.0) ? (1.15 * ra * (1.0 - tp * tp)) : 0.0;
    double dmn = (mn_raw > 0.0) ? (1.15 * ra * (1.0 - tn * tn)) : 0.0;
    *op_v = alpha * base * mp;
    *on_v = (1.0 - alpha) * base * mn;
    *op_da = alpha * (db_da * mp + base * dmp * np_a);
    *op_db = alpha * (db_db * mp + base * dmp * np_b);
    *on_da = (1.0 - alpha) * (db_da * mn + base * dmn * nn_a);
    *on_db = (1.0 - alpha) * (db_db * mn + base * dmn * nn_b);
}

static inline void v5_tear_center_w(
    const V5StackParamsC *v5, int f, uint64_t seed, double a_v, double b_v,
    double *cw_out, double *dc_da_out, double *dc_db_out
) {
    double ra = v5->t_rough_amp[f];
    if (ra <= 0.0) { *cw_out = 0.0; *dc_da_out = 0.0; *dc_db_out = 0.0; return; }
    double hl_a = v5->t_hl_a[f], hl_b = v5->t_hl_b[f];
    double ua = a_v / hl_a, ub = b_v / hl_b;
    if (fabs(ua) >= 1.0 || fabs(ub) >= 1.0) {
        *cw_out = 0.0; *dc_da_out = 0.0; *dc_db_out = 0.0; return;
    }
    double wa, dwa, wb, dwb;
    v5_quintic_w(ua * ua, &wa, &dwa);
    v5_quintic_w(ub * ub, &wb, &dwb);
    double dwa_da = dwa * (2.0 * ua / hl_a);
    double dwb_db = dwb * (2.0 * ub / hl_b);
    double c_raw = fmax(2.6 * v5->t_open_peak[f] * ra, 2200.0 * ra);
    double c_amp = fmin(0.28 * hl_a, c_raw);
    double n0, n0a, n0b, n1, n1a, n1b;
    v3_eval_fbm_2d_6oct(
        seed, V5_CH_CAVERN_OPEN, v5->t_salt[f] * 2 + 100, 0.36 * a_v, 0.36 * b_v, 1.0, &n0, &n0a, &n0b
    );
    v3_eval_fbm_2d_6oct(
        seed, V5_CH_CAVERN_OPEN, v5->t_salt[f] * 2 + 101, 1.35 * a_v, 1.35 * b_v, 1.0, &n1, &n1a, &n1b
    );
    double nv = 0.72 * n0 + 0.28 * n1;
    double na = 0.72 * 0.36 * n0a + 0.28 * 1.35 * n1a;
    double nb = 0.72 * 0.36 * n0b + 0.28 * 1.35 * n1b;
    double tv = tanh(0.90 * nv);
    double dtv = 0.90 * (1.0 - tv * tv);
    *cw_out = c_amp * wa * wb * tv;
    *dc_da_out = c_amp * wb * (dwa_da * tv + wa * dtv * na);
    *dc_db_out = c_amp * wa * (dwb_db * tv + wb * dtv * nb);
}

static inline int v5_tears_inverse_dual_pt(
    const V5StackParamsC *v5, uint64_t seed, Dual3 *qx, Dual3 *qy, Dual3 *qz,
    uint32_t *side_mask_out, double *min_dist_out
) {
    *side_mask_out = 0U;
    *min_dist_out = 1.0e6;
    if (!v5->enabled || v5->n_tears <= 0) return 0;
    for (int f = v5->n_tears - 1; f >= 0; --f) {
        double px = qx->v, py = qy->v, pz = qz->v;
        if (!v5_in_aabb(v5->t_aabb_lo, v5->t_aabb_hi, f, px, py, pz)) continue;
        const double *c = v5->t_center + 3 * f;
        const double *a = v5->t_a + 3 * f;
        const double *b = v5->t_b + 3 * f;
        const double *n = v5->t_n + 3 * f;
        double dx = px - c[0], dy = py - c[1], dz = pz - c[2];
        double a_p = a[0] * dx + a[1] * dy + a[2] * dz;
        double b_v = b[0] * dx + b[1] * dy + b[2] * dz;
        double w_raw = n[0] * dx + n[1] * dy + n[2] * dz;
        double hl_a = v5->t_hl_a[f], hl_b = v5->t_hl_b[f], hd = v5->t_drag_w[f];
        if (fabs(a_p) >= hl_a || fabs(b_v) >= hl_b) continue;
        double cw1, dc1_da, dc1_db;
        v5_tear_center_w(v5, f, seed, a_p, b_v, &cw1, &dc1_da, &dc1_db);
        double w_p = w_raw - cw1;
        double op_v, on_v, op_da, op_db, on_da, on_db;
        v5_tear_open_ab(v5, f, seed, a_p, b_v, &op_v, &on_v, &op_da, &op_db, &on_da, &on_db);
        if (w_p > -on_v && w_p < op_v) {
            double dw = fmin(op_v - w_p, w_p + on_v);
            if (dw < *min_dist_out) *min_dist_out = dw;
            return 1;
        }
        int side = (w_p >= op_v) ? 1 : 0;
        double dw_edge = side ? (w_p - op_v) : (-on_v - w_p);
        if (dw_edge < *min_dist_out) *min_dist_out = dw_edge;
        if (side) *side_mask_out |= (1U << (f & 31));

        double l_rec = fmax(2.6 * v5->t_open_peak[f], hd);
        double w_v = w_p, dwp_dw = 1.0, dwp_dop = 0.0, dwp_don = 0.0;
        if (side && w_p < l_rec && op_v > EPS) {
            double dy1;
            v5_rq_inv(w_p, 0.0, l_rec, op_v, l_rec, &w_v, &dwp_dw, &dy1);
            dwp_dop = 1.0 - dy1;
        } else if (!side && w_p > -l_rec && on_v > EPS) {
            double dy1;
            v5_rq_inv(w_p, -l_rec, 0.0, -l_rec, -on_v, &w_v, &dwp_dw, &dy1);
            dwp_don = dy1;
        }
        double a_v = a_p, dap_da = 1.0, dap_dd = 0.0, dd_db = 0.0, dd_dw = 0.0;
        double s0 = v5->t_slip_s0[f];
        if (fabs(w_v) < hd && fabs(s0) > EPS) {
            double sgn = side ? 1.0 : -1.0;
            double wb, dwb, ww, dww;
            v5_quintic_w((b_v / hl_b) * (b_v / hl_b), &wb, &dwb);
            v5_quintic_w((w_v / hd) * (w_v / hd), &ww, &dww);
            double d_sig = sgn * 0.5 * s0 * wb * ww;
            dd_db = sgn * 0.5 * s0 * (dwb * 2.0 * b_v / (hl_b * hl_b)) * ww;
            dd_dw = sgn * 0.5 * s0 * wb * (dww * 2.0 * w_v / (hd * hd));
            if (a_p <= d_sig) {
                v5_rq_inv(a_p, -hl_a, 0.0, -hl_a, d_sig, &a_v, &dap_da, &dap_dd);
            } else {
                double dy1;
                v5_rq_inv(a_p, 0.0, hl_a, d_sig, hl_a, &a_v, &dap_da, &dy1);
                dap_dd = 1.0 - dy1;
            }
        }
        double cw0, dc0_da, dc0_db;
        v5_tear_center_w(v5, f, seed, a_v, b_v, &cw0, &dc0_da, &dc0_db);
        double w_orig = w_v + cw0;
        qx->v = c[0] + a_v * a[0] + b_v * b[0] + w_orig * n[0];
        qy->v = c[1] + a_v * a[1] + b_v * b[1] + w_orig * n[1];
        qz->v = c[2] + a_v * a[2] + b_v * b[2] + w_orig * n[2];
        double inv_dw = 1.0 / fmax(dwp_dw, EPS);
        double inv_da = 1.0 / fmax(dap_da, EPS);
        for (int k = 0; k < 3; ++k) {
            double gx = qx->g[k], gy = qy->g[k], gz = qz->g[k];
            double ga_p = a[0] * gx + a[1] * gy + a[2] * gz;
            double gb = b[0] * gx + b[1] * gy + b[2] * gz;
            double gw_p = (n[0] * gx + n[1] * gy + n[2] * gz) - dc1_da * ga_p - dc1_db * gb;
            double gw = gw_p;
            if (dwp_dop != 0.0) gw = (gw_p - dwp_dop * (op_da * ga_p + op_db * gb)) * inv_dw;
            else if (dwp_don != 0.0) gw = (gw_p + dwp_don * (on_da * ga_p + on_db * gb)) * inv_dw;
            double ga = (dap_dd != 0.0)
                ? ((ga_p - dap_dd * (dd_db * gb + dd_dw * gw)) * inv_da)
                : ga_p;
            double gw_orig = gw + dc0_da * ga + dc0_db * gb;
            qx->g[k] = a[0] * ga + b[0] * gb + n[0] * gw_orig;
            qy->g[k] = a[1] * ga + b[1] * gb + n[1] * gw_orig;
            qz->g[k] = a[2] * ga + b[2] * gb + n[2] * gw_orig;
        }
    }
    return 0;
}

/* === Seam-free 2-octave monotone slot packet warp W_p === */

static inline void v5_bspline3_val_deriv(double t, double *bv, double *dbv) {
    double at = fabs(t);
    if (at >= 2.0) { *bv = 0.0; *dbv = 0.0; return; }
    double sgn = (t >= 0.0) ? 1.0 : -1.0;
    if (at < 1.0) {
        *bv = (4.0 - 6.0 * at * at + 3.0 * at * at * at) / 6.0;
        *dbv = sgn * (-2.0 * at + 1.5 * at * at);
        return;
    }
    double om = 2.0 - at;
    *bv = (om * om * om) / 6.0;
    *dbv = sgn * (-0.5 * om * om);
}

static inline void v5_c1_noise3_vg(
    uint64_t seed, int32_t ch, int64_t salt, double x, double y, double z,
    double *val_out, double *dx_out, double *dy_out, double *dz_out
) {
    int64_t ix = (int64_t)floor(x), iy = (int64_t)floor(y), iz = (int64_t)floor(z);
    double fx = x - (double)ix, fy = y - (double)iy, fz = z - (double)iz;
    double wx = fx * fx * (3.0 - 2.0 * fx), dwx = 6.0 * fx * (1.0 - fx);
    double wy = fy * fy * (3.0 - 2.0 * fy), dwy = 6.0 * fy * (1.0 - fy);
    double wz = fz * fz * (3.0 - 2.0 * fz), dwz = 6.0 * fz * (1.0 - fz);
    const double inv_2p53 = 1.0 / (double)(1ULL << 53);
    double c[8];
    int idx = 0;
    for (int oz = 0; oz < 2; ++oz) {
        for (int oy = 0; oy < 2; ++oy) {
            for (int ox = 0; ox < 2; ++ox) {
                uint64_t h = counter_hash_u64_pt(seed, ch, ix + ox, iy + oy, iz + oz, salt);
                c[idx++] = 2.0 * ((double)(h >> 11) * inv_2p53) - 1.0;
            }
        }
    }
    double x00 = c[0] + wx * (c[1] - c[0]);
    double x10 = c[2] + wx * (c[3] - c[2]);
    double x01 = c[4] + wx * (c[5] - c[4]);
    double x11 = c[6] + wx * (c[7] - c[6]);
    double y0 = x00 + wy * (x10 - x00);
    double y1 = x01 + wy * (x11 - x01);
    *val_out = y0 + wz * (y1 - y0);
    double dx00 = (c[1] - c[0]) * dwx, dx10 = (c[3] - c[2]) * dwx;
    double dx01 = (c[5] - c[4]) * dwx, dx11 = (c[7] - c[6]) * dwx;
    *dx_out = (dx00 + wy * (dx10 - dx00)) * (1.0 - wz) + (dx01 + wy * (dx11 - dx01)) * wz;
    *dy_out = ((x10 - x00) * (1.0 - wz) + (x11 - x01) * wz) * dwy;
    *dz_out = (y1 - y0) * dwz;
}

typedef struct {
    int64_t j_base;
    uint32_t valid_mask;
    double c_val[32];
    double dc_dp[32];
    double dc_dz[32];
} V5OctCache;

static inline void v5_eval_warp_oct_cached(
    const V5StackParamsC *v5, uint64_t seed, double q, double cp, double sp, double z_um,
    double delta, double amp, double cxy, double cz, int64_t oct_salt,
    V5OctCache *cache,
    double *disp_o, double *dk_o, double *dp_o, double *dz_o
) {
    if (amp <= EPS) { *disp_o = *dk_o = *dp_o = *dz_o = 0.0; return; }
    double u_q = q / delta;
    int64_t j0 = (int64_t)floor(u_q);
    double r_span = fmax(v5->pw_r_outer - v5->pw_r_inner, 1.0);
    double inv_nt = 1.0 / (double)(v5->pw_n_turns > 1 ? v5->pw_n_turns : 1);
    double inv_xy = 1.0 / cxy, inv_z = 1.0 / cz;
    const double inv_2pi = 1.0 / TWO_PI;
    double disp = 0.0, dk = 0.0, dp = 0.0, dz = 0.0;
    for (int64_t dj = -1; dj <= 2; ++dj) {
        int64_t j = j0 + dj;
        double bv, dbv;
        v5_bspline3_val_deriv(u_q - (double)j, &bv, &dbv);
        if (bv <= 0.0 && fabs(dbv) <= 0.0) continue;
        double c_val, dc_dp, dc_dz;
        int64_t off = j - cache->j_base;
        if (off >= 0 && off < 32 && (cache->valid_mask & (1U << (uint32_t)off))) {
            c_val = cache->c_val[off];
            dc_dp = cache->dc_dp[off];
            dc_dz = cache->dc_dz[off];
        } else {
            double qk = (double)j * delta;
            if (qk < 0.0) qk = 0.0;
            if (qk > (double)v5->pw_n_turns) qk = (double)v5->pw_n_turns;
            double r_j = v5->pw_r_inner + r_span * (qk * inv_nt);
            double nv, nx, ny, nz;
            v5_c1_noise3_vg(seed, V5_CH_PACKET_WARP, oct_salt * 997 + j,
                            r_j * cp * inv_xy, r_j * sp * inv_xy, z_um * inv_z,
                            &nv, &nx, &ny, &nz);
            c_val = tanh(1.15 * nv);
            double dc_dn = 1.15 * (1.0 - c_val * c_val);
            dc_dp = dc_dn * r_j * inv_xy * (-sp * nx + cp * ny);
            dc_dz = dc_dn * inv_z * nz;
            if (off >= 0 && off < 32) {
                cache->c_val[off] = c_val;
                cache->dc_dp[off] = dc_dp;
                cache->dc_dz[off] = dc_dz;
                cache->valid_mask |= (1U << (uint32_t)off);
            }
        }
        disp += amp * c_val * bv;
        double db_dk = dbv / delta;
        dk += amp * c_val * db_dk;
        dp += amp * (dc_dp * bv + c_val * db_dk * inv_2pi);
        dz += amp * dc_dz * bv;
    }
    *disp_o = disp; *dk_o = dk; *dp_o = dp; *dz_o = dz;
}

static inline void v5_packet_warp_fwd_cached_pt(
    const V5StackParamsC *v5, uint64_t seed, double kappa, double phi, double cp, double sp, double z_um,
    V5OctCache *c0, V5OctCache *c1,
    double *lam_o, double *dk_o, double *dp_o, double *dz_o
) {
    if (!v5->enabled || !v5->pw_enabled) {
        *lam_o = kappa; *dk_o = 1.0; *dp_o = 0.0; *dz_o = 0.0; return;
    }
    double q = kappa + phi / TWO_PI;
    double d0, dk0, dp0, dz0, d1, dk1, dp1, dz1;
    v5_eval_warp_oct_cached(v5, seed, q, cp, sp, z_um, v5->pw_delta0, v5->pw_amp0, v5->pw_cxy0, v5->pw_cz0, 1,
                            c0, &d0, &dk0, &dp0, &dz0);
    v5_eval_warp_oct_cached(v5, seed, q, cp, sp, z_um, v5->pw_delta1, v5->pw_amp1, v5->pw_cxy1, v5->pw_cz1, 2,
                            c1, &d1, &dk1, &dp1, &dz1);
    *lam_o = kappa + d0 + d1;
    *dk_o = 1.0 + dk0 + dk1;
    *dp_o = dp0 + dp1;
    *dz_o = dz0 + dz1;
}

static inline double v5_packet_warp_inv_pt(
    const V5StackParamsC *v5, uint64_t seed, double lam, double phi, double z_um,
    double *dk_o, double *dp_o, double *dz_o
) {
    if (!v5->enabled || !v5->pw_enabled) {
        *dk_o = 1.0; *dp_o = 0.0; *dz_o = 0.0; return lam;
    }
    double cp = cos(phi), sp = sin(phi);
    double q_init = lam + phi / TWO_PI;
    V5OctCache c0, c1;
    c0.j_base = (int64_t)floor(q_init / v5->pw_delta0) - 14;
    c0.valid_mask = 0U;
    c1.j_base = (int64_t)floor(q_init / v5->pw_delta1) - 14;
    c1.valid_mask = 0U;
    double bound = v5->pw_amp0 + v5->pw_amp1 + 0.05;
    double lo = lam - bound, hi = lam + bound;
    double k = lam;
    double lv, dk = 1.0, dp = 0.0, dz = 0.0;
    for (int it = 0; it < 12; ++it) {
        v5_packet_warp_fwd_cached_pt(v5, seed, k, phi, cp, sp, z_um, &c0, &c1, &lv, &dk, &dp, &dz);
        double err = lv - lam;
        if (fabs(err) < 1.0e-13) break;
        if (err < 0.0) lo = k; else hi = k;
        double step = err / fmax(dk, 0.15);
        if (fabs(step) < 1.0e-13) { k -= step; break; }
        double kn = k - step;
        k = (kn < lo || kn > hi) ? (0.5 * (lo + hi)) : kn;
    }
    v5_packet_warp_fwd_cached_pt(v5, seed, k, phi, cp, sp, z_um, &c0, &c1, &lv, dk_o, dp_o, dz_o);
    return k;
}

#endif /* VESUVIUS_SCROLL_V5_FOLDS_H */
