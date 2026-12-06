/* Exact C99 mirror of src/vesuvius_synth/consolidated/scroll/{stack_ops,world_ops}.py.
 *
 * Included by scroll_eval.c AFTER ScrollParamsC, Dual3, bspline3_w, and SplitMix64 helpers.
 * Zero dynamic allocation; bit-for-bit float64 parity with Python Dual3 reference paths.
 */

#ifndef VESUVIUS_SCROLL_OPS_H
#define VESUVIUS_SCROLL_OPS_H

#define O1P_NR_CTRL 18
#define O1P_NZ_CTRL 15
#define S_BUCKET_NPHI 64
#define S_BUCKET_NZ 128
#define S_MAX_KNOTS 6
#define STRIP_NZ 51
#define STRIP_NPHI 96
#define T_STAGE_NLAM 51
#define R_Z_BINS 256
#define F_RIPPLE_OCTAVES 3

#define SOP_PACKET_PAIR 0
#define SOP_CAVERN 1
#define SOP_CHEVRON 2

#define HOP_PHI_XY 0
#define HOP_Z_AXIAL 1

#define V2_NEWTON_ITERS 12
#define V2_CHEVRON_EPS 0.08

/* === Basis, bump & PL helpers === */

static inline double v2_wrap_angle_diff(double a) {
    double d = remainder(a, TWO_PI);
    return d;
}

static inline double v2_wrap_2pi_strict(double a) {
    double v = fmod(a, TWO_PI);
    if (v < 0.0) v += TWO_PI;
    if (v >= TWO_PI) v = 0.0;
    return v;
}

static inline void v2_canon_spiral_lam_phi(
    double lam_cont, double phi_cont, double *out_lam, double *out_phi
) {
    int64_t n_out = (int64_t)floor(phi_cont / TWO_PI);
    double pv = phi_cont - TWO_PI * (double)n_out;
    if (pv < 0.0) { pv += TWO_PI; n_out -= 1; }
    else if (pv >= TWO_PI) { pv -= TWO_PI; n_out += 1; }
    *out_lam = lam_cont + (double)n_out;
    *out_phi = pv;
}

static inline void v2_bump_c2(double t, double *val, double *deriv) {
    if (fabs(t) >= 1.0) {
        *val = 0.0;
        *deriv = 0.0;
        return;
    }
    double om = 1.0 - t * t;
    *val = om * om * om;
    *deriv = -6.0 * t * om * om;
}

static inline void v2_sstep(double sig, double *val, double *deriv) {
    if (sig <= 0.0) { *val = 0.0; *deriv = 0.0; return; }
    if (sig >= 1.0) { *val = 1.0; *deriv = 0.0; return; }
    *val = sig * sig * (3.0 - 2.0 * sig);
    *deriv = 6.0 * sig * (1.0 - sig);
}

static inline void v2_t_bump(double u, double *val, double *deriv) {
    if (fabs(u) >= 1.0) { *val = 0.0; *deriv = 0.0; return; }
    double om = 1.0 - u * u;
    *val = om * om;
    *deriv = -4.0 * u * om;
}

static inline void v2_phi_l(double s, double reach_l, double *val, double *deriv) {
    if (s <= 0.0) { *val = 1.0; *deriv = 0.0; return; }
    if (s >= reach_l) { *val = 0.0; *deriv = 0.0; return; }
    double ss, dss;
    v2_sstep(s / reach_l, &ss, &dss);
    *val = 1.0 - ss;
    *deriv = -dss / reach_l;
}

static inline void v2_pl_trap(double x, double half_w, double ramp_w, double *val, double *slope) {
    double ax = fabs(x);
    if (ax <= half_w) { *val = 1.0; *slope = 0.0; return; }
    double outer = half_w + ramp_w;
    if (ax >= outer) { *val = 0.0; *slope = 0.0; return; }
    *val = (outer - ax) / ramp_w;
    *slope = (x >= 0.0) ? (-1.0 / ramp_w) : (1.0 / ramp_w);
}

static inline void v2_pl_trap_inv(
    double y, double k_amp, double half_w, double ramp_w, double *out_x, double *out_dydx
) {
    double outer = half_w + ramp_w;
    if (y <= -outer || y >= outer) {
        *out_x = y;
        *out_dydx = 1.0;
        return;
    }
    double y_lo = -half_w + k_amp;
    double y_hi = half_w + k_amp;
    if (y >= y_lo && y <= y_hi) {
        *out_x = y - k_amp;
        *out_dydx = 1.0;
        return;
    }
    if (y < y_lo) {
        double sl = 1.0 + k_amp / ramp_w;
        *out_x = -outer + (y + outer) / sl;
        *out_dydx = sl;
        return;
    }
    double sl = 1.0 - k_amp / ramp_w;
    *out_x = outer - (outer - y) / sl;
    *out_dydx = sl;
}

static inline void v2_chevron_wave(double t, double *val, double *deriv) {
    double inv_asin = 1.0 / asin(1.0 - V2_CHEVRON_EPS);
    double s = (1.0 - V2_CHEVRON_EPS) * sin(TWO_PI * t);
    double c = (1.0 - V2_CHEVRON_EPS) * TWO_PI * cos(TWO_PI * t);
    double d = 1.0 - s * s;
    if (d < 1.0e-12) d = 1.0e-12;
    *val = asin(s) * inv_asin;
    *deriv = (c / sqrt(d)) * inv_asin;
}

/* === Exact shared beta value + analytical gradient === */

static inline void v2_eval_v_col_val_dv(
    uint64_t seed, int32_t channel, int64_t iu, int64_t wrap_idx,
    double sv_base, double cell_v, int64_t sub_salt,
    double *out_val, double *out_dv
) {
    const double inv_2p53 = 1.0 / (double)(1ULL << 53);
    uint64_t h_ph = counter_hash_u64_pt(seed, channel, iu, 0, wrap_idx, sub_salt + 7919);
    double phase = (double)(h_ph >> 11) * inv_2p53;
    double sv = sv_base + phase;
    int64_t iv = (int64_t)floor(sv);
    double f = sv - (double)iv;
    double b[4], db[4];
    bspline3_w(f, b, db);
    double c0 = counter_normal_f64_pt(seed, channel, iu, iv - 1, wrap_idx, sub_salt);
    double c1 = counter_normal_f64_pt(seed, channel, iu, iv,     wrap_idx, sub_salt);
    double c2 = counter_normal_f64_pt(seed, channel, iu, iv + 1, wrap_idx, sub_salt);
    double c3 = counter_normal_f64_pt(seed, channel, iu, iv + 2, wrap_idx, sub_salt);
    double num = b[0]*c0 + b[1]*c1 + b[2]*c2 + b[3]*c3;
    double dnum = db[0]*c0 + db[1]*c1 + db[2]*c2 + db[3]*c3;
    double n2 = b[0]*b[0] + b[1]*b[1] + b[2]*b[2] + b[3]*b[3];
    double dn2 = 2.0 * (b[0]*db[0] + b[1]*db[1] + b[2]*db[2] + b[3]*db[3]);
    double inv_n = 1.0 / sqrt(n2);
    *out_val = num * inv_n;
    *out_dv = ((dnum - 0.5 * num * dn2 / n2) * inv_n) / cell_v;
}

static inline void v2_eval_sheet_field_grad_pt(
    uint64_t seed, int32_t channel, int64_t k_half,
    double u_um, double z_um, double cell_u, double cell_v, int64_t sub_salt,
    double *out_val, double *out_du, double *out_dz
) {
    double su = u_um / cell_u;
    double sv_base = z_um / cell_v;
    int64_t iu = (int64_t)floor(su);
    double fu = su - (double)iu;
    double wu = fu * fu * (3.0 - 2.0 * fu);
    double dwu = 6.0 * fu * (1.0 - fu);
    double c0, dv0, c1, dv1;
    v2_eval_v_col_val_dv(seed, channel, iu,     k_half, sv_base, cell_v, sub_salt, &c0, &dv0);
    v2_eval_v_col_val_dv(seed, channel, iu + 1, k_half, sv_base, cell_v, sub_salt, &c1, &dv1);
    double nu = (1.0 - wu) * (1.0 - wu) + wu * wu;
    double dnu_dwu = 4.0 * wu - 2.0;
    double inv_n = 1.0 / sqrt(nu);
    double num = c0 + wu * (c1 - c0);
    double draw_dwu = ((c1 - c0) - 0.5 * num * dnu_dwu / nu) * inv_n;
    *out_val = num * inv_n;
    *out_du = (draw_dwu * dwu) / cell_u;
    *out_dz = (dv0 + wu * (dv1 - dv0)) * inv_n;
}

static inline void eval_shared_beta_grad_pt(
    uint64_t seed, int64_t k_half, double theta_ref, double z_um,
    double *out_beta, double *out_dth, double *out_dz
) {
    (void)k_half;
    double u_um = theta_ref * 1200.0;
    double raw_c, drc_du, drc_dz;
    double raw_f, drf_du, drf_dz;
    v2_eval_sheet_field_grad_pt(
        seed, 203, 0, u_um, z_um, 2400.0, 2800.0, 1, &raw_c, &drc_du, &drc_dz
    );
    v2_eval_sheet_field_grad_pt(
        seed, 203, 0, u_um, z_um, 950.0, 1150.0, 2, &raw_f, &drf_du, &drf_dz
    );
    double t_val = tanh(0.68 * raw_c + 0.38 * raw_f);
    double d_scale = 0.42 * (1.0 - t_val * t_val);
    *out_beta = 0.42 * t_val;
    *out_dth = d_scale * 1200.0 * (0.68 * drc_du + 0.38 * drf_du);
    *out_dz = d_scale * (0.68 * drc_dz + 0.38 * drf_dz);
}

static inline void eval_shared_beta_v5_grad_pt(
    uint64_t seed, double u_um, double du_dth, double z_um,
    double *out_beta, double *out_dth, double *out_dz
) {
    double raw_c, drc_du, drc_dz;
    double raw_f, drf_du, drf_dz;
    double raw_u, dru_du, dru_dz;
    v2_eval_sheet_field_grad_pt(
        seed, 203, 0, u_um, z_um, 1250.0, 760.0, 11, &raw_c, &drc_du, &drc_dz
    );
    v2_eval_sheet_field_grad_pt(
        seed, 203, 0, u_um, z_um, 640.0, 460.0, 12, &raw_f, &drf_du, &drf_dz
    );
    v2_eval_sheet_field_grad_pt(
        seed, 203, 0, u_um, z_um, 380.0, 360.0, 13, &raw_u, &dru_du, &dru_dz
    );
    double t_val = tanh(0.52 * raw_c + 0.44 * raw_f + 0.22 * raw_u);
    double d_scale = 0.42 * (1.0 - t_val * t_val);
    *out_beta = 0.42 * t_val;
    *out_dth = d_scale * du_dth * (0.52 * drc_du + 0.44 * drf_du + 0.22 * dru_du);
    *out_dz = d_scale * (0.52 * drc_dz + 0.44 * drf_dz + 0.22 * dru_dz);
}

/* === O1' closed-form angular decode === */

static inline Dual3 eval_o1p_inverse_pt(
    const ScrollParamsC *p, Dual3 psi, Dual3 r_ref, Dual3 z_ref
) {
    const int nr_int = O1P_NR_CTRL - 3;
    const int nz_int = O1P_NZ_CTRL - 3;
    double r_den = (p->o1p_r_max_um > 1.0) ? p->o1p_r_max_um : 1.0;
    double z_den = (p->o1p_height_um > 1.0) ? p->o1p_height_um : 1.0;
    double sr = (r_ref.v / r_den) * (double)nr_int;
    if (sr < 0.0) sr = 0.0;
    if (sr > (double)nr_int - 1.0e-12) sr = (double)nr_int - 1.0e-12;
    double sz = (z_ref.v / z_den) * (double)nz_int;
    if (sz < 0.0) sz = 0.0;
    if (sz > (double)nz_int - 1.0e-12) sz = (double)nz_int - 1.0e-12;
    int ir = (int)floor(sr);
    int iz = (int)floor(sz);
    double wr[4], dwr[4], wz[4], dwz[4];
    bspline3_w(sr - (double)ir, wr, dwr);
    bspline3_w(sz - (double)iz, wz, dwz);
    double dr_sc = (double)nr_int / r_den;
    double dz_sc = (double)nz_int / z_den;
    double vals[8] = {0}, dr[8] = {0}, dz[8] = {0};
    for (int m = 0; m < 8; ++m) {
        const double *plane = p->o1p_coeffs + m * (O1P_NR_CTRL * O1P_NZ_CTRL);
        double vm = 0.0, drm = 0.0, dzm = 0.0;
        for (int ar = 0; ar < 4; ++ar) {
            const double *row = plane + (ir + ar) * O1P_NZ_CTRL + iz;
            double wra = wr[ar], dwra = dwr[ar] * dr_sc;
            for (int az = 0; az < 4; ++az) {
                double cv = row[az];
                vm  += (wra * wz[az]) * cv;
                drm += (dwra * wz[az]) * cv;
                dzm += (wra * dwz[az] * dz_sc) * cv;
            }
        }
        vals[m] = vm; dr[m] = drm; dz[m] = dzm;
    }
    double phi_v = psi.v;
    double d_dpsi = 1.0, d_dr = 0.0, d_dz = 0.0;
    for (int mi = 0; mi < 4; ++mi) {
        double mf = (double)(mi + 1);
        double sm = sin(mf * psi.v);
        double cm = cos(mf * psi.v);
        phi_v += vals[mi] * sm + vals[mi + 4] * cm;
        d_dpsi += mf * (vals[mi] * cm - vals[mi + 4] * sm);
        d_dr += dr[mi] * sm + dr[mi + 4] * cm;
        d_dz += dz[mi] * sm + dz[mi + 4] * cm;
    }
    Dual3 out;
    out.v = v2_wrap_2pi_strict(phi_v);
    for (int d = 0; d < 3; ++d) {
        out.g[d] = d_dpsi * psi.g[d] + d_dr * r_ref.g[d] + d_dz * z_ref.g[d];
    }
    return out;
}

/* === S-block packets, caverns & chevrons === */

static inline void v2_s_bucket_slice(
    const ScrollParamsC *p, double phi_rad, double z_um, int32_t *lo, int32_t *hi
) {
    if (p->s_count <= 0) { *lo = 0; *hi = 0; return; }
    double phi_m = mod_two_pi(phi_rad);
    int ip = (int)(phi_m / TWO_PI * (double)S_BUCKET_NPHI);
    if (ip < 0) ip = 0;
    if (ip >= S_BUCKET_NPHI) ip = S_BUCKET_NPHI - 1;
    double h_den = (p->s_height_um > 1.0) ? p->s_height_um : 1.0;
    int iz = (int)((z_um / h_den) * (double)S_BUCKET_NZ);
    if (iz < 0) iz = 0;
    if (iz >= S_BUCKET_NZ) iz = S_BUCKET_NZ - 1;
    int cell = ip * S_BUCKET_NZ + iz;
    *lo = p->s_bucket_offsets[cell];
    *hi = p->s_bucket_offsets[cell + 1];
}

static inline int v2_s_elem_anchor_amp(
    const ScrollParamsC *p, int32_t e, double phi_rad, double z_um,
    double lam_lo_p, double lam_hi_p, int need_grad,
    double *a_env, double *da_dphi, double *da_dz,
    double *lam_e, double *dl_dphi, double *dl_dz, int32_t *n_shift
) {
    double dphi = v2_wrap_angle_diff(phi_rad - p->s_phi_e[e]);
    double dz = z_um - p->s_z_e[e];
    double dp_den = (p->s_dphi_e[e] > EPS) ? p->s_dphi_e[e] : EPS;
    double dz_den = (p->s_dz_e[e] > EPS) ? p->s_dz_e[e] : EPS;
    double bp, dbp, bz, dbz;
    v2_bump_c2(dphi / dp_den, &bp, &dbp);
    v2_bump_c2(dz / dz_den, &bz, &dbz);
    double ae = bp * bz;
    if (ae <= 0.0) return 0;
    int32_t ns = (int32_t)llround((p->s_phi_e[e] + dphi - phi_rad) / TWO_PI);
    int64_t kh = (int64_t)p->s_k_e[e] + (int64_t)ns;
    const double *kx = p->s_kx + (size_t)e * S_MAX_KNOTS;
    int32_t kind = p->s_kind[e];
    if (kind == SOP_CAVERN) {
        int nk = p->s_n_knots[e];
        if (lam_hi_p <= (double)kh + 0.04 + kx[0] || lam_lo_p >= (double)kh + 0.96 + kx[nk - 1]) {
            return 0;
        }
    } else if (kind == SOP_CHEVRON) {
        double htot = kx[0] + kx[1];
        double lc = (double)kh + 0.5;
        if (lam_hi_p <= lc - htot || lam_lo_p >= lc + htot) {
            return 0;
        }
    } else {
        int nk = p->s_n_knots[e];
        double lc = (double)kh + 0.5;
        if (lam_hi_p <= lc + kx[0] || lam_lo_p >= lc + kx[nk - 1]) {
            return 0;
        }
    }
    *a_env = ae;
    *da_dphi = (dbp / p->s_dphi_e[e]) * bz;
    *da_dz = bp * (dbz / p->s_dz_e[e]);
    *n_shift = ns;
    if (kind == SOP_CAVERN) {
        double th_b = TWO_PI * ((double)kh + 0.5) + phi_rad;
        if (need_grad) {
            double beta, db_dth, db_dz;
            eval_shared_beta_grad_pt((uint64_t)p->seed, kh + 1, th_b, z_um, &beta, &db_dth, &db_dz);
            *lam_e = (double)kh + 0.5 + beta;
            *dl_dphi = db_dth;
            *dl_dz = db_dz;
        } else {
            double raw_c = smooth_sheet_field_pt(
                (uint64_t)p->seed, 203, 0, th_b * 1200.0, z_um, 2400.0, 2800.0, 1
            );
            double raw_f = smooth_sheet_field_pt(
                (uint64_t)p->seed, 203, 0, th_b * 1200.0, z_um, 950.0, 1150.0, 2
            );
            *lam_e = (double)kh + 0.5 + 0.42 * tanh(0.68 * raw_c + 0.38 * raw_f);
            *dl_dphi = 0.0;
            *dl_dz = 0.0;
        }
    } else {
        *lam_e = (double)kh + 0.5;
        *dl_dphi = 0.0;
        *dl_dz = 0.0;
    }
    return 1;
}

static inline double v2_s_pl_forward_1d(
    const ScrollParamsC *p, int32_t e, double x, double a_val, int right_limit
) {
    int nk = p->s_n_knots[e];
    const double *kx = p->s_kx + (size_t)e * S_MAX_KNOTS;
    const double *dl = p->s_dl + (size_t)e * S_MAX_KNOTS;
    const double *dr = p->s_dr + (size_t)e * S_MAX_KNOTS;
    if (x < kx[0] - 1.0e-12 || x > kx[nk - 1] + 1.0e-12) return 0.0;
    for (int i = 0; i < nk; ++i) {
        if (fabs(x - kx[i]) <= 1.0e-12) {
            return a_val * (right_limit ? dr[i] : dl[i]);
        }
    }
    for (int i = 0; i < nk - 1; ++i) {
        double x0 = kx[i], x1 = kx[i + 1];
        if (x1 - x0 <= 1.0e-12) continue;
        if (x > x0 && x < x1) {
            double t = (x - x0) / (x1 - x0);
            return a_val * (dr[i] + t * (dl[i + 1] - dr[i]));
        }
    }
    return 0.0;
}

static inline void v2_s_pl_forward_1d_grad(
    const ScrollParamsC *p, int32_t e, double x, int right_limit,
    double *out_val, double *out_sl
) {
    int nk = p->s_n_knots[e];
    const double *kx = p->s_kx + (size_t)e * S_MAX_KNOTS;
    const double *dl = p->s_dl + (size_t)e * S_MAX_KNOTS;
    const double *dr = p->s_dr + (size_t)e * S_MAX_KNOTS;
    if (x < kx[0] - 1.0e-12 || x > kx[nk - 1] + 1.0e-12) {
        *out_val = 0.0;
        *out_sl = 0.0;
        return;
    }
    for (int i = 0; i < nk; ++i) {
        if (fabs(x - kx[i]) <= 1.0e-12) {
            *out_val = right_limit ? dr[i] : dl[i];
            if (right_limit && i + 1 < nk && (kx[i + 1] - kx[i]) > 1.0e-12) {
                *out_sl = (dl[i + 1] - dr[i]) / (kx[i + 1] - kx[i]);
            } else if (!right_limit && i > 0 && (kx[i] - kx[i - 1]) > 1.0e-12) {
                *out_sl = (dl[i] - dr[i - 1]) / (kx[i] - kx[i - 1]);
            } else {
                *out_sl = 0.0;
            }
            return;
        }
    }
    for (int i = 0; i < nk - 1; ++i) {
        double x0 = kx[i], x1 = kx[i + 1];
        if (x1 - x0 <= 1.0e-12) continue;
        if (x > x0 && x < x1) {
            double sl = (dl[i + 1] - dr[i]) / (x1 - x0);
            *out_val = dr[i] + sl * (x - x0);
            *out_sl = sl;
            return;
        }
    }
    *out_val = 0.0;
    *out_sl = 0.0;
}

static inline int v2_s_kind_matches(int32_t kind_e, int kind_filter) {
    if (kind_filter == 0) return 1;
    if (kind_filter == 1) return (kind_e == SOP_CAVERN);
    return (kind_e != SOP_CAVERN);
}

static inline void eval_s_block_forward_batch_lr_grad_filtered_pt(
    const ScrollParamsC *p, int n_edges,
    const double *lam_m_arr, const double *d_phi_arr, const double *d_z_arr,
    double phi_rad, double z_um, int kind_filter,
    double *out_l, double *out_r,
    double *out_lp, double *out_lz,
    double *out_rp, double *out_rz
) {
    for (int i = 0; i < n_edges; ++i) {
        out_l[i] = lam_m_arr[i];
        out_r[i] = lam_m_arr[i];
        out_lp[i] = d_phi_arr[i];
        out_lz[i] = d_z_arr[i];
        out_rp[i] = d_phi_arr[i];
        out_rz[i] = d_z_arr[i];
    }
    if (p->s_count <= 0 || n_edges <= 0) return;
    int32_t lo, hi;
    v2_s_bucket_slice(p, phi_rad, z_um, &lo, &hi);
    for (int32_t idx = lo; idx < hi; ++idx) {
        int32_t e = p->s_bucket_ids[idx];
        if (!v2_s_kind_matches(p->s_kind[e], kind_filter)) continue;
        double lam_lo_p = out_l[0];
        double lam_hi_p = out_r[n_edges - 1];
        double a_env, dap, daz, lam_e, dlp, dlz;
        int32_t ns;
        if (!v2_s_elem_anchor_amp(
                p, e, phi_rad, z_um, lam_lo_p, lam_hi_p, 1,
                &a_env, &dap, &daz, &lam_e, &dlp, &dlz, &ns)) {
            continue;
        }
        if (p->s_kind[e] == SOP_CHEVRON) {
            double dphi = v2_wrap_angle_diff(phi_rad - p->s_phi_e[e]);
            double k_cl = ((double)p->s_k_e[e] + 0.5 > 1.0) ? ((double)p->s_k_e[e] + 0.5) : 1.0;
            double r_elem = p->s_p_e_um[e] * k_cl;
            double ang = p->s_kink_angle_rad[e];
            double inv_l = 1.0 / p->s_kink_lambda_um[e];
            double ca = cos(ang), sa = sin(ang);
            double tw = (r_elem * dphi * ca + (z_um - p->s_z_e[e]) * sa) * inv_l + p->s_kink_phase_rad[e];
            double zw, dzw;
            v2_chevron_wave(tw, &zw, &dzw);
            const double *kx = p->s_kx + (size_t)e * S_MAX_KNOTS;
            double amp_e = p->s_amp[e];
            double k_amp = a_env * amp_e * zw;
            double dk_dp = amp_e * (dap * zw + a_env * dzw * (r_elem * ca * inv_l));
            double dk_dz = amp_e * (daz * zw + a_env * dzw * (sa * inv_l));
            for (int i = 0; i < n_edges; ++i) {
                double wl, sl, wr_v, sr_v;
                double ll = out_l[i], lr = out_r[i];
                v2_pl_trap(ll - lam_e, kx[0], kx[1], &wl, &sl);
                double nll = ll + k_amp * wl;
                double n_lp = out_lp[i] + dk_dp * wl + k_amp * sl * (out_lp[i] - dlp);
                double n_lz = out_lz[i] + dk_dz * wl + k_amp * sl * (out_lz[i] - dlz);
                if (fabs(lr - ll) <= 1.0e-15 && fabs(out_rp[i] - out_lp[i]) <= 1.0e-15
                    && fabs(out_rz[i] - out_lz[i]) <= 1.0e-15) {
                    out_l[i] = nll; out_r[i] = nll;
                    out_lp[i] = n_lp; out_rp[i] = n_lp;
                    out_lz[i] = n_lz; out_rz[i] = n_lz;
                } else {
                    v2_pl_trap(lr - lam_e, kx[0], kx[1], &wr_v, &sr_v);
                    out_l[i] = nll;
                    out_lp[i] = n_lp;
                    out_lz[i] = n_lz;
                    out_r[i] = lr + k_amp * wr_v;
                    out_rp[i] = out_rp[i] + dk_dp * wr_v + k_amp * sr_v * (out_rp[i] - dlp);
                    out_rz[i] = out_rz[i] + dk_dz * wr_v + k_amp * sr_v * (out_rz[i] - dlz);
                }
            }
        } else {
            for (int i = 0; i < n_edges; ++i) {
                double xl = out_l[i] - lam_e;
                double xr = out_r[i] - lam_e;
                double vl, sl, vr, sr;
                v2_s_pl_forward_1d_grad(p, e, xl, 0, &vl, &sl);
                v2_s_pl_forward_1d_grad(p, e, xr, 1, &vr, &sr);
                out_l[i] += a_env * vl;
                out_lp[i] += dap * vl + a_env * sl * (out_lp[i] - dlp);
                out_lz[i] += daz * vl + a_env * sl * (out_lz[i] - dlz);
                out_r[i] += a_env * vr;
                out_rp[i] += dap * vr + a_env * sr * (out_rp[i] - dlp);
                out_rz[i] += daz * vr + a_env * sr * (out_rz[i] - dlz);
            }
        }
    }
}

static inline void eval_s_block_forward_batch_lr_grad_pt(
    const ScrollParamsC *p, int n_edges,
    const double *lam_m_arr, const double *d_phi_arr, const double *d_z_arr,
    double phi_rad, double z_um,
    double *out_l, double *out_r,
    double *out_lp, double *out_lz,
    double *out_rp, double *out_rz
) {
    eval_s_block_forward_batch_lr_grad_filtered_pt(
        p, n_edges, lam_m_arr, d_phi_arr, d_z_arr, phi_rad, z_um, 0,
        out_l, out_r, out_lp, out_lz, out_rp, out_rz
    );
}

static inline void eval_s_block_forward_batch_lr_pt(
    const ScrollParamsC *p, int n_edges, const double *lam_m_arr,
    double phi_rad, double z_um, double *out_l, double *out_r
) {
    for (int i = 0; i < n_edges; ++i) {
        out_l[i] = lam_m_arr[i];
        out_r[i] = lam_m_arr[i];
    }
    if (p->s_count <= 0 || n_edges <= 0) return;
    int32_t lo, hi;
    v2_s_bucket_slice(p, phi_rad, z_um, &lo, &hi);
    for (int32_t idx = lo; idx < hi; ++idx) {
        int32_t e = p->s_bucket_ids[idx];
        double lam_lo_p = out_l[0];
        double lam_hi_p = out_r[n_edges - 1];
        double a_env, dap, daz, lam_e, dlp, dlz;
        int32_t ns;
        if (!v2_s_elem_anchor_amp(
                p, e, phi_rad, z_um, lam_lo_p, lam_hi_p, 0,
                &a_env, &dap, &daz, &lam_e, &dlp, &dlz, &ns)) {
            continue;
        }
        if (p->s_kind[e] == SOP_CHEVRON) {
            double dphi = v2_wrap_angle_diff(phi_rad - p->s_phi_e[e]);
            double k_cl = ((double)p->s_k_e[e] + 0.5 > 1.0) ? ((double)p->s_k_e[e] + 0.5) : 1.0;
            double r_elem = p->s_p_e_um[e] * k_cl;
            double du = r_elem * dphi;
            double dv = z_um - p->s_z_e[e];
            double ang = p->s_kink_angle_rad[e];
            double tw = (du * cos(ang) + dv * sin(ang)) / p->s_kink_lambda_um[e] + p->s_kink_phase_rad[e];
            double zw, dzw;
            v2_chevron_wave(tw, &zw, &dzw);
            const double *kx = p->s_kx + (size_t)e * S_MAX_KNOTS;
            double k_amp = a_env * p->s_amp[e] * zw;
            for (int i = 0; i < n_edges; ++i) {
                double wl, sl, wr_v, sr_v;
                double ll = out_l[i], lr = out_r[i];
                v2_pl_trap(ll - lam_e, kx[0], kx[1], &wl, &sl);
                double nll = ll + k_amp * wl;
                if (fabs(lr - ll) <= 1.0e-15) {
                    out_l[i] = nll;
                    out_r[i] = nll;
                } else {
                    v2_pl_trap(lr - lam_e, kx[0], kx[1], &wr_v, &sr_v);
                    out_l[i] = nll;
                    out_r[i] = lr + k_amp * wr_v;
                }
            }
        } else {
            for (int i = 0; i < n_edges; ++i) {
                double xl = out_l[i] - lam_e;
                double xr = out_r[i] - lam_e;
                out_l[i] += v2_s_pl_forward_1d(p, e, xl, a_env, 0);
                out_r[i] += v2_s_pl_forward_1d(p, e, xr, a_env, 1);
            }
        }
    }
}

static inline void eval_s_block_forward_lr_pt(
    const ScrollParamsC *p, double lam_m, double phi_rad, double z_um,
    double *out_lam_l, double *out_lam_r
) {
    eval_s_block_forward_batch_lr_pt(p, 1, &lam_m, phi_rad, z_um, out_lam_l, out_lam_r);
}

static inline int v2_s_invert_pl_elem(
    const ScrollParamsC *p, int32_t e, double y, double a_env,
    double *out_x, double *out_dval, double *out_slope, double *out_xi
) {
    int nk = p->s_n_knots[e];
    const double *kx = p->s_kx + (size_t)e * S_MAX_KNOTS;
    const double *dl = p->s_dl + (size_t)e * S_MAX_KNOTS;
    const double *dr = p->s_dr + (size_t)e * S_MAX_KNOTS;
    if (y <= kx[0] || y >= kx[nk - 1]) {
        *out_x = y; *out_dval = 0.0; *out_slope = 0.0; *out_xi = 0.0;
        return 0;
    }
    for (int i = 0; i < nk; ++i) {
        double xk = kx[i];
        double yl = xk + a_env * dl[i];
        double yr = xk + a_env * dr[i];
        if (yr > yl + 1.0e-12 && y >= yl && y <= yr) {
            double xif = (y - yl) / (yr - yl);
            *out_x = xk;
            *out_dval = dl[i] + xif * (dr[i] - dl[i]);
            *out_slope = 0.0;
            *out_xi = xif;
            return 1;
        }
        if (i + 1 < nk) {
            double xn = kx[i + 1];
            if (xn - xk <= 1.0e-12) continue;
            double ynl = xn + a_env * dl[i + 1];
            if (y >= yr && y <= ynl) {
                double sl = (dl[i + 1] - dr[i]) / (xn - xk);
                double x = xk + (y - yr) / (1.0 + a_env * sl);
                *out_x = x;
                *out_dval = dr[i] + sl * (x - xk);
                *out_slope = sl;
                *out_xi = 0.0;
                return 0;
            }
        }
    }
    *out_x = y; *out_dval = 0.0; *out_slope = 0.0; *out_xi = 0.0;
    return 0;
}

static inline void eval_s_block_inverse_filtered_pt(
    const ScrollParamsC *p, Dual3 lam_in, Dual3 phi_ref, Dual3 z_ref, int kind_filter,
    Dual3 *lam_out, int32_t *cav_id, int32_t *cav_fl, int32_t *cav_rf,
    double *cav_xi, uint8_t *is_kink
) {
    *lam_out = lam_in;
    *cav_id = -1;
    *cav_fl = -1;
    *cav_rf = -1;
    *cav_xi = 0.0;
    *is_kink = 0;
    if (p->s_count <= 0) return;

    int32_t lo, hi;
    v2_s_bucket_slice(p, phi_ref.v, z_ref.v, &lo, &hi);
    Dual3 lv = lam_in;
    for (int32_t idx = hi - 1; idx >= lo; --idx) {
        int32_t e = p->s_bucket_ids[idx];
        if (!v2_s_kind_matches(p->s_kind[e], kind_filter)) continue;
        double a_env, da_dp, da_dz, lam_e, dl_dp, dl_dz;
        int32_t n_sh;
        if (!v2_s_elem_anchor_amp(
                p, e, phi_ref.v, z_ref.v, lv.v, lv.v, 1,
                &a_env, &da_dp, &da_dz, &lam_e, &dl_dp, &dl_dz, &n_sh)) {
            continue;
        }
        if (p->s_kind[e] == SOP_CHEVRON) {
            double dphi = v2_wrap_angle_diff(phi_ref.v - p->s_phi_e[e]);
            double k_cl = ((double)p->s_k_e[e] + 0.5 > 1.0) ? ((double)p->s_k_e[e] + 0.5) : 1.0;
            double r_elem = p->s_p_e_um[e] * k_cl;
            double du = r_elem * dphi;
            double dv = z_ref.v - p->s_z_e[e];
            double ang = p->s_kink_angle_rad[e];
            double ca = cos(ang), sa = sin(ang);
            double inv_lk = 1.0 / p->s_kink_lambda_um[e];
            double tw = (du * ca + dv * sa) * inv_lk + p->s_kink_phase_rad[e];
            double zw, dzw;
            v2_chevron_wave(tw, &zw, &dzw);
            double amp_e = p->s_amp[e];
            double k_amp = a_env * amp_e * zw;
            const double *kx = p->s_kx + (size_t)e * S_MAX_KNOTS;
            double x, dydx, w_val, w_sl;
            v2_pl_trap_inv(lv.v - lam_e, k_amp, kx[0], kx[1], &x, &dydx);
            v2_pl_trap(x, kx[0], kx[1], &w_val, &w_sl);
            double dt_dphi = r_elem * ca * inv_lk;
            double dt_dz = sa * inv_lk;
            double dk_dphi = amp_e * (da_dp * zw + a_env * dzw * dt_dphi);
            double dk_dz = amp_e * (da_dz * zw + a_env * dzw * dt_dz);
            double inv_s = 1.0 / dydx;
            lv.v = lam_e + x;
            for (int d = 0; d < 3; ++d) {
                lv.g[d] = (lv.g[d] - w_val * (dk_dphi * phi_ref.g[d] + dk_dz * z_ref.g[d])) * inv_s;
            }
            if (w_val >= 0.5 && a_env >= 0.25) *is_kink = 1;
            continue;
        }
        double x, d_val, slope, xi_f;
        int in_c = v2_s_invert_pl_elem(p, e, lv.v - lam_e, a_env, &x, &d_val, &slope, &xi_f);
        if (in_c) {
            *cav_id = e;
            *cav_fl = p->s_k_e[e] + n_sh;
            *cav_rf = p->s_k_e[e] + n_sh + 1;
            *cav_xi = xi_f;
            lv.v = lam_e + x;
            break;
        }
        double inv_d = 1.0 / (1.0 + a_env * slope);
        for (int d = 0; d < 3; ++d) {
            double ga = da_dp * phi_ref.g[d] + da_dz * z_ref.g[d];
            double gle = dl_dp * phi_ref.g[d] + dl_dz * z_ref.g[d];
            lv.g[d] = (lv.g[d] - d_val * ga + (a_env * slope) * gle) * inv_d;
        }
        lv.v = lam_e + x;
    }
    *lam_out = lv;
}

static inline void eval_s_block_inverse_pt(
    const ScrollParamsC *p, Dual3 lam_in, Dual3 phi_ref, Dual3 z_ref,
    Dual3 *lam_out, int32_t *cav_id, int32_t *cav_fl, int32_t *cav_rf,
    double *cav_xi, uint8_t *is_kink
) {
    eval_s_block_inverse_filtered_pt(
        p, lam_in, phi_ref, z_ref, 0, lam_out, cav_id, cav_fl, cav_rf, cav_xi, is_kink
    );
}

#include "scroll_v3_buckling.h"
#include "scroll_v3_exterior.h"

/* === H-block det-J=1 shear-sandwich folds === */

static inline void v2_h_step1_amp(
    double y, double half_y, double ramp_y, double amp_a, double *val, double *deriv
) {
    double span = half_y + ramp_y;
    if (fabs(y) >= span) { *val = 0.0; *deriv = 0.0; return; }
    double bv, db_du;
    v2_bump_c2(y / span, &bv, &db_du);
    double hy_c = (half_y > 1.0) ? half_y : 1.0;
    double sarg = M_PI * (y / hy_c);
    double sv = sin(sarg), cv = cos(sarg);
    *val = amp_a * sv * bv;
    *deriv = amp_a * ((M_PI / hy_c) * cv * bv + sv * (db_du / span));
}

static inline void v2_h_step2_c(double x1, double half_lam, double *val, double *deriv) {
    double hl = (half_lam > 0.25) ? half_lam : 0.25;
    double th = tanh(x1 / hl);
    *val = hl * th;
    *deriv = 1.0 - th * th;
}

static inline void eval_h_block_inverse_pt(
    const ScrollParamsC *p, Dual3 *lam, Dual3 *phi, Dual3 *z_ref, uint8_t *is_hairpin
) {
    *is_hairpin = 0;
    if (p->h_count <= 0) return;
    for (int32_t h = p->h_count - 1; h >= 0; --h) {
        int is_z = (p->h_axis[h] == HOP_Z_AXIAL);
        double ho = p->h_half_other[h];
        double ph0 = p->h_phi_h[h];
        double dphi = v2_wrap_angle_diff(phi->v - ph0);
        double other_d = is_z ? dphi : (z_ref->v - p->h_z_h[h]);
        double env_o, denv_dt;
        v2_bump_c2(other_d / ho, &env_o, &denv_dt);
        if (env_o <= 0.0) continue;

        double phi_cont = ph0 + dphi;
        int64_t n_in = llround((phi_cont - phi->v) / TWO_PI);
        double lv_cont = lam->v - (double)n_in;
        double rh = p->h_r_h_um[h];
        double x1 = lv_cont - p->h_lam_h[h];
        double y2 = is_z ? (z_ref->v - p->h_z_h[h]) : (rh * dphi);
        double g_other[3], g_env[3], g_y2[3];
        for (int d = 0; d < 3; ++d) {
            g_other[d] = is_z ? phi->g[d] : z_ref->g[d];
            g_env[d] = (denv_dt / ho) * g_other[d];
            g_y2[d] = is_z ? z_ref->g[d] : (rh * phi->g[d]);
        }
        double hl = p->h_half_lam[h], rl = p->h_ramp_lam[h];
        double hy = p->h_half_y_um[h], ry = p->h_ramp_y_um[h];

        /* Inverse Step 2 */
        double gp_sc = p->h_gamma_b[h] * p->h_p_h_um[h];
        double cv, dc_dx1;
        v2_h_step2_c(x1, hl, &cv, &dc_dx1);
        double k2 = gp_sc * cv * env_o;
        double y, dy2_dy, ey, ey_sl;
        v2_pl_trap_inv(y2, k2, hy, ry, &y, &dy2_dy);
        v2_pl_trap(y, hy, ry, &ey, &ey_sl);
        double g_y[3];
        for (int d = 0; d < 3; ++d) {
            double gk2 = gp_sc * (dc_dx1 * env_o * lam->g[d] + cv * g_env[d]);
            g_y[d] = (g_y2[d] - ey * gk2) / dy2_dy;
        }

        /* Inverse Step 1 */
        double av, da_dy;
        v2_h_step1_amp(y, hy, ry, p->h_amp_a_lam[h], &av, &da_dy);
        double k1 = av * env_o;
        double x, dx1_dx, wx, wx_sl;
        v2_pl_trap_inv(x1, k1, hl, rl, &x, &dx1_dx);
        v2_pl_trap(x, hl, rl, &wx, &wx_sl);
        double g_x[3];
        for (int d = 0; d < 3; ++d) {
            double gk1 = da_dy * env_o * g_y[d] + av * g_env[d];
            g_x[d] = (lam->g[d] - wx * gk1) / dx1_dx;
        }

        double turn = 1.0 + gp_sc * da_dy * env_o * env_o;
        if (wx >= 0.5 && ey >= 0.5 && fabs(turn) < 0.35) *is_hairpin = 1;

        double nlv_cont = p->h_lam_h[h] + x;
        for (int d = 0; d < 3; ++d) lam->g[d] = g_x[d];
        if (is_z) {
            lam->v = nlv_cont + (double)n_in;
            z_ref->v = p->h_z_h[h] + y;
            for (int d = 0; d < 3; ++d) z_ref->g[d] = g_y[d];
        } else {
            double nlv, npv;
            v2_canon_spiral_lam_phi(nlv_cont, ph0 + y / rh, &nlv, &npv);
            lam->v = nlv;
            phi->v = npv;
            for (int d = 0; d < 3; ++d) phi->g[d] = g_y[d] / rh;
        }
    }
}

/* === A-block directional rigid anvils === */

static inline void v2_anvil_profile_p(
    const ScrollParamsC *p, int32_t a, double u1, double u2,
    double *p_val, double *dp1, double *dp2
) {
    double cr = p->a_corner_r_um[a];
    double bx = p->a_half_w1_um[a] - cr; if (bx < 1.0) bx = 1.0;
    double by = p->a_half_w2_um[a] - cr; if (by < 1.0) by = 1.0;
    double qx = fabs(u1) - bx;
    double qy = fabs(u2) - by;
    double sx = (u1 >= 0.0) ? 1.0 : -1.0;
    double sy = (u2 >= 0.0) ? 1.0 : -1.0;
    double rho, dr1, dr2;
    if (qx > 0.0 && qy > 0.0) {
        double dd = hypot(qx, qy);
        rho = dd - cr;
        dr1 = sx * (qx / dd);
        dr2 = sy * (qy / dd);
    } else if (qx >= qy) {
        rho = qx - cr; dr1 = sx; dr2 = 0.0;
    } else {
        rho = qy - cr; dr1 = 0.0; dr2 = sy;
    }
    double sig = (rho + cr) / (2.0 * cr);
    if (sig >= 1.0) { *p_val = 0.0; *dp1 = 0.0; *dp2 = 0.0; return; }
    double d_max = p->a_depth_d_um[a];
    if (sig <= 0.0) { *p_val = d_max; *dp1 = 0.0; *dp2 = 0.0; return; }
    double ss, dss;
    v2_sstep(sig, &ss, &dss);
    double dp_drho = -d_max * dss / (2.0 * cr);
    *p_val = d_max * (1.0 - ss);
    *dp1 = dp_drho * dr1;
    *dp2 = dp_drho * dr2;
}

static inline void eval_a_block_inverse_pt(
    const ScrollParamsC *p, Dual3 *qx, Dual3 *qy, Dual3 *qz, uint8_t *in_anvil
) {
    *in_anvil = 0;
    if (p->a_count <= 0) return;
    for (int32_t a = p->a_count - 1; a >= 0; --a) {
        double dx = qx->v - p->a_origin_xyz[3*a + 0];
        double dy = qy->v - p->a_origin_xyz[3*a + 1];
        double dz = qz->v - p->a_origin_xyz[3*a + 2];
        double t1x = p->a_t1_xyz[3*a + 0], t1y = p->a_t1_xyz[3*a + 1], t1z = p->a_t1_xyz[3*a + 2];
        double t2x = p->a_t2_xyz[3*a + 0], t2y = p->a_t2_xyz[3*a + 1], t2z = p->a_t2_xyz[3*a + 2];
        double u1 = dx*t1x + dy*t1y + dz*t1z;
        double u2 = dx*t2x + dy*t2y + dz*t2z;
        double p_val, dp1, dp2;
        v2_anvil_profile_p(p, a, u1, u2, &p_val, &dp1, &dp2);
        if (p_val <= 0.0) continue;
        double d0 = p->a_dir_xyz[3*a + 0], d1 = p->a_dir_xyz[3*a + 1], d2 = p->a_dir_xyz[3*a + 2];
        double sp = dx*d0 + dy*d1 + dz*d2;
        double reach = p->a_reach_l_um[a];
        if (sp >= reach) continue;
        *in_anvil = 1;
        double s, ph, dph;
        if (sp <= p_val) {
            s = sp - p_val;
            ph = 1.0; dph = 0.0;
        } else {
            double denom = reach - p_val;
            if (denom < EPS) denom = EPS;
            s = reach * (sp - p_val) / denom;
            for (int it = 0; it < V2_NEWTON_ITERS; ++it) {
                v2_phi_l(s, reach, &ph, &dph);
                double f = s + p_val * ph - sp;
                double df = 1.0 + p_val * dph;
                if (df < 0.05) df = 0.05;
                s -= f / df;
                if (s < 0.0) s = 0.0; else if (s > reach) s = reach;
            }
            v2_phi_l(s, reach, &ph, &dph);
        }
        double ds = s - sp;
        qx->v += ds * d0;
        qy->v += ds * d1;
        qz->v += ds * d2;
        double inv_h = 1.0 / (1.0 + p_val * dph);
        for (int d = 0; d < 3; ++d) {
            double g_sp = d0*qx->g[d] + d1*qy->g[d] + d2*qz->g[d];
            double g_u1 = t1x*qx->g[d] + t1y*qy->g[d] + t1z*qz->g[d];
            double g_u2 = t2x*qx->g[d] + t2y*qy->g[d] + t2z*qz->g[d];
            double g_p = dp1 * g_u1 + dp2 * g_u2;
            double g_ds = (g_sp - ph * g_p) * inv_h - g_sp;
            qx->g[d] += g_ds * d0;
            qy->g[d] += g_ds * d1;
            qz->g[d] += g_ds * d2;
        }
    }
}

/* === R-block reversible stereographic rotational eddies (det D == 1) === */

static inline int v2_r_z_bin(double z_um, double height_um) {
    double h_den = (height_um > 1.0) ? height_um : 1.0;
    int iz = (int)floor((z_um / h_den) * (double)R_Z_BINS);
    if (iz < 0) return 0;
    if (iz >= R_Z_BINS) return R_Z_BINS - 1;
    return iz;
}

static inline void eval_r_block_inverse_pt(
    const ScrollParamsC *p, Dual3 *qx, Dual3 *qy, Dual3 *qz
) {
    if (p->r_count <= 0) return;
    double p0[3] = {qx->v, qy->v, qz->v};
    double delta[3] = {0.0, 0.0, 0.0};
    double g[3][3];
    for (int d = 0; d < 3; ++d) {
        g[0][d] = qx->g[d];
        g[1][d] = qy->g[d];
        g[2][d] = qz->g[d];
    }
    uint64_t mask = p->r_z_bin_mask[v2_r_z_bin(p0[2], p->r_height_um)];
    for (int32_t e = p->r_count - 1; e >= 0; --e) {
        if (!((mask >> (uint32_t)e) & 1ULL)) continue;
        int ax = p->r_axis[e];
        int ia = (ax + 1) % 3;
        int ja = (ax + 2) % 3;
        double rx = (p0[ia] + delta[ia]) - p->r_center_xyz[3*e + ia];
        double ry = (p0[ja] + delta[ja]) - p->r_center_xyz[3*e + ja];
        double rz = (p0[ax] + delta[ax]) - p->r_center_xyz[3*e + ax];
        double ir2 = p->r_inv_r2[e];
        double il2 = p->r_inv_l2[e];
        double q = (rx * rx + ry * ry) * ir2 + (rz * rz) * il2;
        if (q >= 1.0) continue;
        double ish = p->r_inv_shell[e];
        double t = (1.0 - q) * ish;
        if (t > 1.0) t = 1.0;
        double u = (t < 1.0 - t) ? t : (1.0 - t);
        double m = u * u * (3.0 - 2.0 * u);
        double sb = -p->r_b0[e];
        double b = sb * ((t <= 0.5) ? m : (1.0 - m));
        double inv_d = 1.0 / (1.0 + b * b);
        double sn = (2.0 * b) * inv_d;
        double cs = (1.0 - b * b) * inv_d;
        double di = -sn * (ry + b * rx);
        double dj = sn * (rx - b * ry);
        delta[ia] += di;
        delta[ja] += dj;
        double rn_i = rx + di;
        double rn_j = ry + dj;
        double dth_dq = (t < 1.0) ? ((2.0 * inv_d) * (-sb * 6.0 * t * (1.0 - t) * ish)) : 0.0;
        for (int d = 0; d < 3; ++d) {
            double gi = g[ia][d], gj = g[ja][d], gk = g[ax][d];
            double ng_i, ng_j;
            if (t < 1.0) {
                double g_th = dth_dq * (2.0 * (rx * gi + ry * gj) * ir2 + 2.0 * rz * gk * il2);
                ng_i = cs * gi - sn * gj - rn_j * g_th;
                ng_j = sn * gi + cs * gj + rn_i * g_th;
            } else {
                ng_i = cs * gi - sn * gj;
                ng_j = sn * gi + cs * gj;
            }
            g[ia][d] = ng_i;
            g[ja][d] = ng_j;
        }
        if (ax != 2) {
            mask = p->r_z_bin_mask[v2_r_z_bin(p0[2] + delta[2], p->r_height_um)];
        }
    }
    qx->v = p0[0] + delta[0];
    qy->v = p0[1] + delta[1];
    qz->v = p0[2] + delta[2];
    for (int d = 0; d < 3; ++d) {
        qx->g[d] = g[0][d];
        qy->g[d] = g[1][d];
        qz->g[d] = g[2][d];
    }
}

/* === K-block world-space inclined simple shear (det J == 1, 0-Newton inverse) === */

static inline void v2_k_rho_deriv(double xi, double corner_c, double *rho, double *drho) {
    if (xi <= 0.0) { *rho = 0.0; *drho = 0.0; return; }
    if (xi >= 1.0) { *rho = 1.0; *drho = 0.0; return; }
    double c = corner_c;
    if (c < 0.02) c = 0.02;
    if (c > 0.45) c = 0.45;
    double m = 1.0 / (1.0 - c);
    if (xi < c) {
        *rho = 0.5 * m * xi * xi / c;
        *drho = m * xi / c;
        return;
    }
    if (xi <= 1.0 - c) {
        *rho = m * (xi - 0.5 * c);
        *drho = m;
        return;
    }
    double om = 1.0 - xi;
    *rho = 1.0 - 0.5 * m * om * om / c;
    *drho = m * om / c;
}

static inline void v2_k_pi_deriv(
    double t_off, double half_t, double taper_t, double *pi_v, double *dpi_dt
) {
    if (half_t <= 0.0) { *pi_v = 1.0; *dpi_dt = 0.0; return; }
    double at = fabs(t_off);
    if (at <= half_t) { *pi_v = 1.0; *dpi_dt = 0.0; return; }
    if (taper_t <= 0.0 || at >= half_t + taper_t) { *pi_v = 0.0; *dpi_dt = 0.0; return; }
    double sig = (half_t + taper_t - at) / taper_t;
    double sv, dsv;
    v2_sstep(sig, &sv, &dsv);
    double sgn = (t_off >= 0.0) ? -1.0 : 1.0;
    *pi_v = sv;
    *dpi_dt = sgn * dsv / taper_t;
}

static inline void eval_k_block_inverse_pt(
    const ScrollParamsC *p, Dual3 *qx, Dual3 *qy, Dual3 *qz,
    uint16_t *band_mask, uint16_t *side_mask
) {
    *band_mask = 0;
    *side_mask = 0;
    if (p->k_count <= 0) return;
    uint16_t bm = 0, sm = 0;
    for (int32_t k = p->k_count - 1; k >= 0; --k) {
        double dx = qx->v - p->k_origin_xyz[3*k + 0];
        double dy = qy->v - p->k_origin_xyz[3*k + 1];
        double dz = qz->v - p->k_origin_xyz[3*k + 2];
        double nx = p->k_n_hat[3*k + 0], ny = p->k_n_hat[3*k + 1], nz = p->k_n_hat[3*k + 2];
        double u = nx * dx + ny * dy + nz * dz;
        double w = p->k_band_w_um[k];
        if (w < 1.0) w = 1.0;
        double xi = u / w;
        double rho, drho;
        v2_k_rho_deriv(xi, p->k_corner_c[k], &rho, &drho);
        if (rho <= 0.0) continue;
        double tx = p->k_t_hat[3*k + 0], ty = p->k_t_hat[3*k + 1], tz = p->k_t_hat[3*k + 2];
        double t_v = tx * dx + ty * dy + tz * dz - p->k_t_center_um[k];
        double pi_v, dpi_dt;
        v2_k_pi_deriv(t_v, p->k_half_t_um[k], p->k_taper_t_um[k], &pi_v, &dpi_dt);
        if (pi_v <= 0.0) continue;
        uint16_t bit = (uint16_t)(1u << (k & 15));
        if (xi < 1.0) bm |= bit;
        if (xi >= 0.5) sm |= bit;
        double s_val = p->k_slip_s_um[k];
        double f_v = s_val * pi_v * rho;
        double df_du = s_val * pi_v * (drho / w);
        double df_dt = s_val * dpi_dt * rho;
        double dxh = p->k_d_hat[3*k + 0], dyh = p->k_d_hat[3*k + 1], dzh = p->k_d_hat[3*k + 2];
        qx->v -= f_v * dxh;
        qy->v -= f_v * dyh;
        qz->v -= f_v * dzh;
        for (int d = 0; d < 3; ++d) {
            double g_u = nx * qx->g[d] + ny * qy->g[d] + nz * qz->g[d];
            double g_t = tx * qx->g[d] + ty * qy->g[d] + tz * qz->g[d];
            double g_f = df_du * g_u + df_dt * g_t;
            qx->g[d] -= dxh * g_f;
            qy->g[d] -= dyh * g_f;
            qz->g[d] -= dzh * g_f;
        }
    }
    *band_mask = bm;
    *side_mask = sm;
}

/* === F-block curvilinear ramp-and-flat stepped faults === */

static inline int v2_unopen_fault(double hp, double g, double oh, double *h, double *dh_dhp) {
    if (hp < 0.0) { *h = hp; *dh_dhp = 1.0; return 0; }
    if (hp < g) { *h = 0.0; *dh_dhp = 0.0; return 1; }
    if (hp >= oh || g <= 0.0) { *h = hp; *dh_dhp = 1.0; return 2; }
    double b = 1.0 - 2.0 * g / oh;
    double d = hp - g;
    double sq = sqrt(b * b + 4.0 * (g / oh) * (d / oh));
    *h = 2.0 * d / (b + sq);
    *dh_dhp = 1.0 / sq;
    return 2;
}

static inline void v2_fault_surface_r(
    const ScrollParamsC *p, int32_t f, double xi_s, double xi_e,
    double *val, double *ds, double *de
) {
    static const double rcos[3] = {1.0, 0.5, -0.5};
    static const double rsin[3] = {0.0, 0.8660254037844386, 0.8660254037844386};
    double k2 = p->f_curve_k2[f];
    double v = k2 * xi_e * xi_e;
    double d_s = 0.0;
    double d_e = 2.0 * k2 * xi_e;
    for (int j = 0; j < 2; ++j) {
        double hj = p->f_step_h_um[2*f + j];
        if (fabs(hj) <= 1.0e-12) continue;
        double wj = p->f_step_w_um[2*f + j];
        if (wj < 1.0) wj = 1.0;
        double sig = (xi_s - p->f_step_c_um[2*f + j]) / wj + 0.5;
        double ss, dss;
        v2_sstep(sig, &ss, &dss);
        v += hj * ss;
        d_s += hj * dss / wj;
    }
    if (p->f_ripple_k_um_inv[3*f + 0] <= 0.0) {
        double a1 = p->f_ripple_amp_um[3*f + 0];
        if (fabs(a1) > 1.0e-12) {
            double rv, rds, rde;
            v3_eval_fbm_2d_6oct((uint64_t)p->seed, V3_CH_FAULT_FBM, 700 + f, xi_s, xi_e, a1, &rv, &rds, &rde);
            v += rv;
            d_s += rds;
            d_e += rde;
        }
        *val = v; *ds = d_s; *de = d_e;
        return;
    }
    for (int m = 0; m < F_RIPPLE_OCTAVES; ++m) {
        double amp = p->f_ripple_amp_um[3*f + m];
        if (fabs(amp) <= 1.0e-12) continue;
        double km = p->f_ripple_k_um_inv[3*f + m];
        double arg = km * (xi_s * rcos[m] + xi_e * rsin[m]) + p->f_ripple_phase[3*f + m];
        v += amp * sin(arg);
        double dc = amp * km * cos(arg);
        d_s += dc * rcos[m];
        d_e += dc * rsin[m];
    }
    *val = v; *ds = d_s; *de = d_e;
}

static inline void v2_fault_field(
    double s0_or_g0, double as_f, double ae_f, double xi_s, double xi_e,
    double *val, double *ds, double *de
) {
    double ts, dts, te, dte;
    v2_t_bump(xi_s / as_f, &ts, &dts);
    v2_t_bump(xi_e / ae_f, &te, &dte);
    *val = s0_or_g0 * ts * te;
    *ds = s0_or_g0 * (dts / as_f) * te;
    *de = s0_or_g0 * ts * (dte / ae_f);
}

static inline void v2_fault_gap_field(
    const ScrollParamsC *p, int32_t f, double g0, double as_f, double ae_f, double xi_s, double xi_e,
    double *val, double *ds, double *de
) {
    double ts, dts, te, dte;
    v2_t_bump(xi_s / as_f, &ts, &dts);
    v2_t_bump(xi_e / ae_f, &te, &dte);
    double env = ts * te;
    double denv_ds = (dts / as_f) * te;
    double denv_de = ts * (dte / ae_f);
    double a1 = xi_s * 0.0029 + xi_e * 0.0017 + 1.3 * (double)f;
    double a2 = xi_s * 0.0063 - xi_e * 0.0041 + 2.1 * (double)f;
    double p_mod = 0.58 + 0.32 * sin(a1) + 0.22 * cos(a2);
    double dp_ds = 0.32 * 0.0029 * cos(a1) - 0.22 * 0.0063 * sin(a2);
    double dp_de = 0.32 * 0.0017 * cos(a1) + 0.22 * 0.0041 * sin(a2);
    double core = g0 * p_mod;
    double dcore_ds = g0 * dp_ds;
    double dcore_de = g0 * dp_de;
    if (p->f_ripple_k_um_inv[3*f + 0] <= 0.0 && p->f_ripple_amp_um[3*f + 0] > 1.0e-12) {
        double a_fbm = p->f_ripple_amp_um[3*f + 0];
        double s_sh = 0.6 * p->f_slip_s0_um[f];
        double r0, dr0_s, dr0_e, r1, dr1_s, dr1_e;
        v3_eval_fbm_2d_6oct((uint64_t)p->seed, V3_CH_FAULT_FBM, 700 + f, xi_s, xi_e, a_fbm, &r0, &dr0_s, &dr0_e);
        v3_eval_fbm_2d_6oct((uint64_t)p->seed, V3_CH_FAULT_FBM, 700 + f, xi_s - s_sh, xi_e, a_fbm, &r1, &dr1_s, &dr1_e);
        double diff = r1 - r0;
        double sq = sqrt(diff * diff + 625.0);
        double sp_v = 0.5 * (diff + sq);
        double dsp = 0.5 * (1.0 + diff / sq);
        core += 0.45 * sp_v;
        dcore_ds += 0.45 * dsp * (dr1_s - dr0_s);
        dcore_de += 0.45 * dsp * (dr1_e - dr0_e);
        double g_cap = p->f_open_h_um[f] / 2.6;
        if (core > g_cap) { core = g_cap; dcore_ds = 0.0; dcore_de = 0.0; }
    }
    *val = env * core;
    *ds = denv_ds * core + env * dcore_ds;
    *de = denv_de * core + env * dcore_de;
}

static inline void eval_f_block_inverse_pt(
    const ScrollParamsC *p, Dual3 *qx, Dual3 *qy, Dual3 *qz,
    uint8_t *in_gap, uint16_t *side_m, uint16_t *cov_m,
    double *best_dist, double *best_slip
) {
    *in_gap = 0;
    *side_m = 0;
    *cov_m = 0;
    *best_dist = 1.0e9;
    *best_slip = 0.0;
    if (p->f_count <= 0) return;

    uint16_t sm = 0, cm = 0;
    double bd = 1.0e9, bsl = 0.0;
    for (int32_t f = p->f_count - 1; f >= 0; --f) {
        double ox = p->f_origin_xyz[3*f + 0];
        double oy = p->f_origin_xyz[3*f + 1];
        double oz = p->f_origin_xyz[3*f + 2];
        double dx = qx->v - ox, dy = qy->v - oy, dz = qz->v - oz;
        double s0 = p->f_s_hat[3*f + 0], s1 = p->f_s_hat[3*f + 1], s2 = p->f_s_hat[3*f + 2];
        double e0 = p->f_e_hat[3*f + 0], e1 = p->f_e_hat[3*f + 1], e2 = p->f_e_hat[3*f + 2];
        double n0 = p->f_n_hat[3*f + 0], n1 = p->f_n_hat[3*f + 1], n2 = p->f_n_hat[3*f + 2];
        double xi_sp = dx*s0 + dy*s1 + dz*s2;
        double xi_e  = dx*e0 + dy*e1 + dz*e2;
        double as_f = p->f_half_as_um[f], ae_f = p->f_half_ae_um[f];
        if (fabs(xi_sp) >= as_f || fabs(xi_e) >= ae_f) continue;

        double tp = dx*n0 + dy*n1 + dz*n2;
        double rp, drp_ds, drp_de;
        v2_fault_surface_r(p, f, xi_sp, xi_e, &rp, &drp_ds, &drp_de);
        double hp = tp - rp;
        double ld = p->f_drag_ld_um[f];
        double oh = p->f_open_h_um[f];
        double cov_lim = (ld > oh) ? ld : oh;
        int in_c = (fabs(hp) < cov_lim);

        double g_v, dg_ds, dg_de;
        v2_fault_gap_field(p, f, p->f_gap_g0_um[f], as_f, ae_f, xi_sp, xi_e, &g_v, &dg_ds, &dg_de);
        double h, dh_dhp;
        int bank = v2_unopen_fault(hp, g_v, oh, &h, &dh_dhp);
        if (bank == 0) {
            if (in_c) {
                cm |= (uint16_t)(1u << (f & 15));
                if (fabs(hp) < fabs(bd)) { bd = hp; bsl = 0.0; }
            }
            continue;
        }
        if (bank == 1) {
            cm |= (uint16_t)(1u << (f & 15));
            *in_gap = 1;
            bd = hp - 0.5 * g_v;
            bsl = p->f_slip_s0_um[f];
            break;
        }

        /* UPPER bank */
        sm |= (uint16_t)(1u << (f & 15));
        double psi_d, dpsi_dh;
        v2_phi_l(h, ld, &psi_d, &dpsi_dh);
        double xi_s = xi_sp;
        if (psi_d > 0.0) {
            double s_init, d1_, d2_;
            v2_fault_field(p->f_slip_s0_um[f], as_f, ae_f, xi_sp, xi_e, &s_init, &d1_, &d2_);
            xi_s = xi_sp - s_init * psi_d;
            for (int it = 0; it < V2_NEWTON_ITERS; ++it) {
                double sv_, dsv_, dse_;
                v2_fault_field(p->f_slip_s0_um[f], as_f, ae_f, xi_s, xi_e, &sv_, &dsv_, &dse_);
                double fv = xi_s + sv_ * psi_d - xi_sp;
                double dfv = 1.0 + dsv_ * psi_d;
                if (dfv < 0.1) dfv = 0.1;
                xi_s -= fv / dfv;
            }
        }
        double sv, dsv_ds, dsv_de;
        v2_fault_field(p->f_slip_s0_um[f], as_f, ae_f, xi_s, xi_e, &sv, &dsv_ds, &dsv_de);
        if (in_c) {
            cm |= (uint16_t)(1u << (f & 15));
            if (fabs(h) < fabs(bd)) { bd = h; bsl = sv; }
        }
        double r_o, dro_ds, dro_de;
        v2_fault_surface_r(p, f, xi_s, xi_e, &r_o, &dro_ds, &dro_de);
        double t_o = r_o + h;
        double inv_df = 1.0 / (1.0 + dsv_ds * psi_d);
        double om_h = 1.0 - h / oh;

        double nxg[3], nyg[3], nzg[3];
        for (int d = 0; d < 3; ++d) {
            double g_xisp = s0*qx->g[d] + s1*qy->g[d] + s2*qz->g[d];
            double g_xie  = e0*qx->g[d] + e1*qy->g[d] + e2*qz->g[d];
            double g_tp   = n0*qx->g[d] + n1*qy->g[d] + n2*qz->g[d];
            double g_hp   = g_tp - (drp_ds * g_xisp + drp_de * g_xie);
            double g_h;
            if (hp < oh && g_v > 0.0) {
                double g_gv = dg_ds * g_xisp + dg_de * g_xie;
                g_h = dh_dhp * (g_hp - (om_h * om_h) * g_gv);
            } else {
                g_h = g_hp;
            }
            double g_xis = (g_xisp - (dsv_de * psi_d) * g_xie - (sv * dpsi_dh) * g_h) * inv_df;
            double g_to = dro_ds * g_xis + dro_de * g_xie + g_h;
            nxg[d] = s0*g_xis + e0*g_xie + n0*g_to;
            nyg[d] = s1*g_xis + e1*g_xie + n1*g_to;
            nzg[d] = s2*g_xis + e2*g_xie + n2*g_to;
        }
        qx->v = ox + xi_s*s0 + xi_e*e0 + t_o*n0;
        qy->v = oy + xi_s*s1 + xi_e*e1 + t_o*n1;
        qz->v = oz + xi_s*s2 + xi_e*e2 + t_o*n2;
        for (int d = 0; d < 3; ++d) {
            qx->g[d] = nxg[d]; qy->g[d] = nyg[d]; qz->g[d] = nzg[d];
        }
    }
    *side_m = sm;
    *cov_m = cm;
    *best_dist = bd;
    *best_slip = bsl;
}

/* === Stripping Q_strip(phi, z) & r_core(phi, z) === */

static inline void eval_stripping_grids_pt(
    const ScrollParamsC *p, double phi_rad, double z_um, double *q_strip, double *r_core
) {
    if (!p->strip_enabled) {
        *q_strip = (double)p->n_turns - 0.5;
        *r_core = p->r_inner_um;
        return;
    }
    double phi_m = mod_two_pi(phi_rad);
    double sp = (phi_m / TWO_PI) * (double)STRIP_NPHI;
    int ip0 = ((int)floor(sp)) % STRIP_NPHI;
    if (ip0 < 0) ip0 += STRIP_NPHI;
    int ip1 = (ip0 + 1) % STRIP_NPHI;
    double fp = sp - floor(sp);

    double h_den = (p->strip_height_um > 1.0) ? p->strip_height_um : 1.0;
    double sz = (z_um / h_den) * (double)(STRIP_NZ - 1);
    if (sz < 0.0) sz = 0.0;
    if (sz > (double)(STRIP_NZ - 1) - 1.0e-12) sz = (double)(STRIP_NZ - 1) - 1.0e-12;
    int iz0 = (int)floor(sz);
    int iz1 = (iz0 + 1 < STRIP_NZ) ? (iz0 + 1) : (STRIP_NZ - 1);
    double fz = sz - (double)iz0;

    int i00 = iz0 * STRIP_NPHI + ip0;
    int i01 = iz0 * STRIP_NPHI + ip1;
    int i10 = iz1 * STRIP_NPHI + ip0;
    int i11 = iz1 * STRIP_NPHI + ip1;

    double q0 = p->strip_q_grid[i00] + fp * (p->strip_q_grid[i01] - p->strip_q_grid[i00]);
    double q1 = p->strip_q_grid[i10] + fp * (p->strip_q_grid[i11] - p->strip_q_grid[i10]);
    *q_strip = q0 + fz * (q1 - q0);

    double r0 = p->strip_r_core_grid[i00] + fp * (p->strip_r_core_grid[i01] - p->strip_r_core_grid[i00]);
    double r1 = p->strip_r_core_grid[i10] + fp * (p->strip_r_core_grid[i11] - p->strip_r_core_grid[i10]);
    *r_core = r0 + fz * (r1 - r0);
}

static inline int is_wrap_stripped_pt(
    uint64_t seed, int64_t k_nb, double u_nb, double z_um, double q_strip
) {
    /* Deterministic D2 6-octave fBm ragged outer edge threshold shared by renderer & GT */
    double eps_k = v3_eval_strip_edge_eps_pt(seed, k_nb, u_nb, z_um);
    return ((double)k_nb > q_strip + eps_k) ? 1 : 0;
}

/* === T-stage axial material length ledger === */

static inline void v2_t_g_and_dg(double beta, double k, double *g_val, double *dg_dk) {
    double kb = k * beta;
    if (kb < 1.0e-4) {
        double b3 = beta * beta * beta;
        double k2 = k * k;
        double b5 = b3 * beta * beta;
        *g_val = (k2 * b3) / 6.0 - (k2 * k2 * b5) / 40.0;
        *dg_dk = (k * b3) / 3.0 - (k * k2 * b5) / 10.0;
        return;
    }
    double rt = sqrt(1.0 + kb * kb);
    double ash = asinh(kb) / k;
    *g_val = 0.5 * (beta * rt + ash) - beta;
    *dg_dk = (0.5 / k) * (beta * rt - ash);
}

static inline void v2_t_trap_integral(
    double z, double z_e, double h_e, double r_e, double k,
    double *out_d, double *out_dz, double *out_dk
) {
    if (k <= 0.0) { *out_d = 0.0; *out_dz = 0.0; *out_dk = 0.0; return; }
    double z1 = z_e - h_e - r_e;
    if (z <= z1) { *out_d = 0.0; *out_dz = 0.0; *out_dk = 0.0; return; }
    double z2 = z_e - h_e;
    double z3 = z_e + h_e;
    double z4 = z_e + h_e + r_e;
    if (z < z2) {
        double beta = (z - z1) / r_e;
        double gv, dgk;
        v2_t_g_and_dg(beta, k, &gv, &dgk);
        double kb = k * beta;
        *out_d = r_e * gv;
        *out_dz = sqrt(1.0 + kb * kb) - 1.0;
        *out_dk = r_e * dgk;
        return;
    }
    double g1, dg1;
    v2_t_g_and_dg(1.0, k, &g1, &dg1);
    double rt1 = sqrt(1.0 + k * k);
    double s1 = rt1 - 1.0;
    double ds1 = k / rt1;
    if (z <= z3) {
        double dzp = z - z2;
        *out_d = r_e * g1 + dzp * s1;
        *out_dz = s1;
        *out_dk = r_e * dg1 + dzp * ds1;
        return;
    }
    double d_tot = 2.0 * r_e * g1 + 2.0 * h_e * s1;
    double dd_tot = 2.0 * r_e * dg1 + 2.0 * h_e * ds1;
    if (z < z4) {
        double bp = (z4 - z) / r_e;
        double gp, dgp;
        v2_t_g_and_dg(bp, k, &gp, &dgp);
        double kb = k * bp;
        *out_d = d_tot - r_e * gp;
        *out_dz = sqrt(1.0 + kb * kb) - 1.0;
        *out_dk = dd_tot - r_e * dgp;
        return;
    }
    *out_d = d_tot;
    *out_dz = 0.0;
    *out_dk = dd_tot;
}

static inline Dual3 eval_t_stage_decode_pt(
    const ScrollParamsC *p, Dual3 lam_m, Dual3 phi_m, Dual3 z_c
) {
    if (!p->t_enabled || (p->b_count <= 0 && p->s_count <= 0)) return z_c;
    double v_val = z_c.v;
    double dv_dz = 1.0, dv_dl = 0.0, dv_dp = 0.0;
    double z0 = p->t_z_anchor_um;
    if (p->b_count > 0) {
        double slope_fac = 1.85 * (1.0 - p->b_ref / 3.0);
        for (int32_t e = 0; e < p->b_count; ++e) {
            double sa = fabs(sin(p->b_psi_e_rad[e]));
            if (sa <= 0.35) continue;
            double dphi = v2_wrap_angle_diff(phi_m.v - p->b_phi_e[e]);
            double dp_den = (p->b_dphi_e[e] > EPS) ? p->b_dphi_e[e] : EPS;
            double inv_dp = 1.0 / dp_den;
            double bp, dbt;
            v2_bump_c2(dphi * inv_dp, &bp, &dbt);
            if (bp <= 0.0) continue;
            int64_t n_sh = llround((p->b_phi_e[e] + dphi - phi_m.v) / TWO_PI);
            double lam_e = (double)((int64_t)p->b_k_e[e] + n_sh) + 0.5;
            double wl, dwl;
            v2_pl_trap(lam_m.v - lam_e, p->b_half_h[e], p->b_ramp_r[e], &wl, &dwl);
            if (wl <= 0.0) continue;
            double lk = (p->b_lam_e_um[e] > 1.0) ? p->b_lam_e_um[e] : 1.0;
            double c_e = slope_fac * p->b_p_e_um[e] * fabs(p->b_amp_a[e]) * sa / lk;
            double k_e = c_e * wl * bp;
            double dz_e = p->b_dz_e[e];
            double h_e = 0.60 * dz_e, r_e = 0.40 * dz_e;
            double d_z, dd_dz, dd_dk_z, d_0, dd_dz0, dd_dk_0;
            v2_t_trap_integral(z_c.v, p->b_z_e[e], h_e, r_e, k_e, &d_z, &dd_dz, &dd_dk_z);
            v2_t_trap_integral(z0,    p->b_z_e[e], h_e, r_e, k_e, &d_0, &dd_dz0, &dd_dk_0);
            v_val += d_z - d_0;
            dv_dz += dd_dz;
            double ddk = dd_dk_z - dd_dk_0;
            dv_dl += ddk * (c_e * dwl * bp);
            dv_dp += ddk * (c_e * wl * dbt * inv_dp);
        }
        Dual3 out;
        out.v = v_val;
        for (int d = 0; d < 3; ++d) {
            out.g[d] = dv_dz * z_c.g[d] + dv_dl * lam_m.g[d] + dv_dp * phi_m.g[d];
        }
        return out;
    }
    for (int32_t e = 0; e < p->s_count; ++e) {
        if (p->s_kind[e] != SOP_CHEVRON) continue;
        double sa = fabs(sin(p->s_kink_angle_rad[e]));
        if (sa <= 0.5) continue;
        double dphi = v2_wrap_angle_diff(phi_m.v - p->s_phi_e[e]);
        double dp_den = (p->s_dphi_e[e] > EPS) ? p->s_dphi_e[e] : EPS;
        double inv_dp = 1.0 / dp_den;
        double bp, dbt;
        v2_bump_c2(dphi * inv_dp, &bp, &dbt);
        if (bp <= 0.0) continue;
        int64_t n_sh = llround((p->s_phi_e[e] + dphi - phi_m.v) / TWO_PI);
        double lam_e = (double)((int64_t)p->s_k_e[e] + n_sh) + 0.5;
        const double *kx = p->s_kx + (size_t)e * S_MAX_KNOTS;
        double wl, dwl;
        v2_pl_trap(lam_m.v - lam_e, kx[0], kx[1], &wl, &dwl);
        if (wl <= 0.0) continue;
        double lk = (p->s_kink_lambda_um[e] > 1.0) ? p->s_kink_lambda_um[e] : 1.0;
        double c_e = 4.0 * p->s_p_e_um[e] * fabs(p->s_amp[e]) * sa / lk;
        double k_e = c_e * wl * bp;
        double dz_e = p->s_dz_e[e];
        double h_e = 0.60 * dz_e, r_e = 0.40 * dz_e;
        double d_z, dd_dz, dd_dk_z, d_0, dd_dz0, dd_dk_0;
        v2_t_trap_integral(z_c.v, p->s_z_e[e], h_e, r_e, k_e, &d_z, &dd_dz, &dd_dk_z);
        v2_t_trap_integral(z0,    p->s_z_e[e], h_e, r_e, k_e, &d_0, &dd_dz0, &dd_dk_0);
        v_val += d_z - d_0;
        dv_dz += dd_dz;
        double ddk = dd_dk_z - dd_dk_0;
        dv_dl += ddk * (c_e * dwl * bp);
        dv_dp += ddk * (c_e * wl * dbt * inv_dp);
    }
    Dual3 out;
    out.v = v_val;
    for (int d = 0; d < 3; ++d) {
        out.g[d] = dv_dz * z_c.g[d] + dv_dl * lam_m.g[d] + dv_dp * phi_m.g[d];
    }
    return out;
}

static inline void eval_t_stage_ends_pt(
    const ScrollParamsC *p, double lam_m, double phi_m, double *v_lo, double *v_hi
) {
    double phi_w = v2_wrap_2pi_strict(phi_m);
    double sp = (phi_w / TWO_PI) * (double)STRIP_NPHI;
    int ip0 = ((int)floor(sp)) % STRIP_NPHI;
    if (ip0 < 0) ip0 += STRIP_NPHI;
    int ip1 = (ip0 + 1) % STRIP_NPHI;
    double fp = sp - floor(sp);

    double nt_den = (p->t_n_turns > 1.0) ? p->t_n_turns : 1.0;
    double sl = (lam_m / nt_den) * (double)(T_STAGE_NLAM - 1);
    if (sl < 0.0) sl = 0.0;
    if (sl > (double)(T_STAGE_NLAM - 1) - 1.0e-12) sl = (double)(T_STAGE_NLAM - 1) - 1.0e-12;
    int il0 = (int)floor(sl);
    int il1 = (il0 + 1 < T_STAGE_NLAM) ? (il0 + 1) : (T_STAGE_NLAM - 1);
    double fl = sl - (double)il0;

    int i00 = il0 * STRIP_NPHI + ip0;
    int i01 = il0 * STRIP_NPHI + ip1;
    int i10 = il1 * STRIP_NPHI + ip0;
    int i11 = il1 * STRIP_NPHI + ip1;

    double lo0 = p->t_v_lo_grid[i00] + fp * (p->t_v_lo_grid[i01] - p->t_v_lo_grid[i00]);
    double lo1 = p->t_v_lo_grid[i10] + fp * (p->t_v_lo_grid[i11] - p->t_v_lo_grid[i10]);
    *v_lo = lo0 + fl * (lo1 - lo0);

    double hi0 = p->t_v_hi_grid[i00] + fp * (p->t_v_hi_grid[i01] - p->t_v_hi_grid[i00]);
    double hi1 = p->t_v_hi_grid[i10] + fp * (p->t_v_hi_grid[i11] - p->t_v_hi_grid[i10]);
    *v_hi = hi0 + fl * (hi1 - hi0);
}

#endif /* VESUVIUS_SCROLL_OPS_H */
