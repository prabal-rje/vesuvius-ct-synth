#ifndef VESUVIUS_SCROLL_V3_BUCKLING_H
#define VESUVIUS_SCROLL_V3_BUCKLING_H

/*
 * V3 Upgrade B C99 kernels mirroring src/vesuvius_synth/consolidated/scroll/v3_buckling.py
 * bit-for-bit:
 *  - B1: Aperiodic C1 quadratic-filleted hinge profile Z(tau) with analytical Z''.
 *  - B2/B4: Disjoint multi-scale B_macro fold systems & B_pkt crossing packets/wedge voids.
 *  - B3: Global 2-4 wrap aperiodic crumple K in continuous q = lam + phi/(2*pi).
 *  - B5: Weibull bending-strain hinge shattering (stub cracks, comb fray, mate banks).
 *  - B6: 6-octave C1 fBm roughness, per-wrap staircase cracks, no-slip en-echelon crack zones.
 */

#include <math.h>
#include <stdint.h>

#define V3_CH_CRUMPLE     607u
#define V3_CH_FOLD_B      608u
#define V3_CH_HINGE_BREAK 609u
#define V3_CH_SHEET_CRACK 611u
#define V3_CH_CRACK_ZONE  612u
#define V3_CH_FAULT_FBM   613u

#define V3_CALM_MODES     6
#define V3_CALM_RING_R    12000.0
#define V3_CRUMPLE_JITTER 0.22
#define V3_T_SHEET_NOM    112.0
#define V3_STAIR_CELL_UM  3000.0
#define V3_STAIR_PROB_814 0.25
#define V3_STAIR_PROB_9B  0.16
#define V3_MAX_SYS_PKTS   24
#define V3_INV_2P53       (1.0 / 9007199254740992.0)

typedef struct {
    double strain;
    double s_tau_um;
    double grad_s[3];
    int64_t hinge_key;
} V3HingePt;

static inline double v3_h_u01(
    uint64_t seed, uint64_t ch, int64_t c0, int64_t c1, int64_t c2, int64_t c3
) {
    uint64_t h = counter_hash_u64_pt(seed, ch, c0, c1, c2, c3);
    return (double)(h >> 11) * V3_INV_2P53;
}

static inline double v3_slab_cdf_1d(double delta, double half_w) {
    if (half_w <= 1.0e-9) return (delta <= 0.0) ? 1.0 : 0.0;
    double t = 0.5 - delta / (2.0 * half_w);
    if (t <= 0.0) return 0.0;
    if (t >= 1.0) return 1.0;
    return t;
}

static inline double v3_slab_occ_1d(double center_val, double a, double b, double half_w) {
    double v = v3_slab_cdf_1d(center_val - b, half_w) - v3_slab_cdf_1d(center_val - a, half_w);
    return (v > 0.0) ? v : 0.0;
}

/* === B1: Aperiodic C1 quadratic-filleted hinge profile Z(tau) === */

static inline void v3_z_knot(
    uint64_t seed, int64_t salt_id, int64_t idx, double b_ref,
    double *tau_i, double *y_i, double *b_raw
) {
    double h1 = v3_h_u01(seed, V3_CH_FOLD_B, salt_id, idx, 1, 0);
    double h2 = v3_h_u01(seed, V3_CH_FOLD_B, salt_id, idx, 2, 0);
    double h3 = v3_h_u01(seed, V3_CH_FOLD_B, salt_id, idx, 3, 0);
    *tau_i = (double)idx + 0.30 * (2.0 * h1 - 1.0);
    double sgn = ((idx & 1LL) == 0LL) ? 1.0 : -1.0;
    *y_i = sgn * (0.45 + 0.55 * h2);
    *b_raw = b_ref * (0.5 + h3);
}

static inline void v3_eval_z_hinge_profile(
    uint64_t seed, int64_t salt_id, double tau, double b_ref,
    double *out_z, double *out_dz, double *out_zpp,
    int64_t *out_hi, double *out_dt, double *out_mb
) {
    int64_t i0 = (int64_t)floor(tau);
    double t0, y0_, b0_;
    v3_z_knot(seed, salt_id, i0, b_ref, &t0, &y0_, &b0_);
    int64_t i;
    if (tau < t0) {
        i = i0 - 1;
    } else {
        double t1_chk, y1_, b1_;
        v3_z_knot(seed, salt_id, i0 + 1, b_ref, &t1_chk, &y1_, &b1_);
        i = (tau >= t1_chk) ? (i0 + 1) : i0;
    }

    double tm1, ym1, bm1_, ti, yi, bi_raw, tp1, yp1, bp1_raw, tp2, yp2, bp2_;
    v3_z_knot(seed, salt_id, i - 1, b_ref, &tm1, &ym1, &bm1_);
    v3_z_knot(seed, salt_id, i,     b_ref, &ti,  &yi,  &bi_raw);
    v3_z_knot(seed, salt_id, i + 1, b_ref, &tp1, &yp1, &bp1_raw);
    v3_z_knot(seed, salt_id, i + 2, b_ref, &tp2, &yp2, &bp2_);

    double d_prev = ti - tm1;
    double d_cur  = tp1 - ti;
    double d_next = tp2 - tp1;
    double s_prev = (yi - ym1) / d_prev;
    double s_cur  = (yp1 - yi) / d_cur;
    double s_next = (yp2 - yp1) / d_next;

    double m_lo = (d_prev < d_cur) ? d_prev : d_cur;
    double m_hi = (d_cur < d_next) ? d_cur : d_next;
    double bi  = (bi_raw  < 0.42 * m_lo) ? bi_raw  : (0.42 * m_lo);
    double bp1 = (bp1_raw < 0.42 * m_hi) ? bp1_raw : (0.42 * m_hi);

    double d_lo = tau - ti;
    double d_hi = tp1 - tau;
    if (d_lo <= d_hi) {
        *out_hi = i;
        *out_dt = d_lo;
        double den = (bi > 1.0e-6) ? bi : 1.0e-6;
        *out_zpp = (s_cur - s_prev) / (2.0 * den);
        *out_mb = 0.5 * (s_cur + s_prev);
    } else {
        *out_hi = i + 1;
        *out_dt = -d_hi;
        double den = (bp1 > 1.0e-6) ? bp1 : 1.0e-6;
        *out_zpp = (s_next - s_cur) / (2.0 * den);
        *out_mb = 0.5 * (s_next + s_cur);
    }

    if (d_lo < bi) {
        double u = d_lo + bi;
        double coef = (s_cur - s_prev) / (4.0 * bi);
        *out_z = yi + s_prev * d_lo + coef * u * u;
        *out_dz = s_prev + 2.0 * coef * u;
        return;
    }
    if (d_hi < bp1) {
        double d = tau - tp1;
        double u = d + bp1;
        double coef = (s_next - s_cur) / (4.0 * bp1);
        *out_z = yp1 + s_cur * d + coef * u * u;
        *out_dz = s_cur + 2.0 * coef * u;
        return;
    }
    *out_z = yi + s_cur * d_lo;
    *out_dz = s_cur;
}

/* === 6-octave C1 2D fBm (Hurst 0.75, 6.0 mm -> 0.1875 mm) === */

static inline void v3_value_noise_2d_c1(
    uint64_t seed, uint64_t ch, int64_t salt, double x, double y,
    double *val, double *dx, double *dy
) {
    int64_t ix = (int64_t)floor(x);
    int64_t iy = (int64_t)floor(y);
    double fx = x - (double)ix;
    double fy = y - (double)iy;
    double wx = fx * fx * (3.0 - 2.0 * fx);
    double dwx = 6.0 * fx * (1.0 - fx);
    double wy = fy * fy * (3.0 - 2.0 * fy);
    double dwy = 6.0 * fy * (1.0 - fy);
    double v00 = 2.0 * v3_h_u01(seed, ch, salt, ix,     iy,     0) - 1.0;
    double v10 = 2.0 * v3_h_u01(seed, ch, salt, ix + 1, iy,     0) - 1.0;
    double v01 = 2.0 * v3_h_u01(seed, ch, salt, ix,     iy + 1, 0) - 1.0;
    double v11 = 2.0 * v3_h_u01(seed, ch, salt, ix + 1, iy + 1, 0) - 1.0;
    double a = v00 + wx * (v10 - v00);
    double b = v01 + wx * (v11 - v01);
    *val = a + wy * (b - a);
    *dx = ((v10 - v00) + wy * ((v11 - v01) - (v10 - v00))) * dwx;
    *dy = (b - a) * dwy;
}

static inline void v3_eval_fbm_2d_6oct(
    uint64_t seed, uint64_t ch, int64_t salt, double xi_s, double xi_e, double a1_um,
    double *out_val, double *out_ds, double *out_de
) {
    static const double FBM_W[6] = {
        0.7200000000000000,
        0.4281148421006640,
        0.2545584412271571,
        0.1513614536851486,
        0.0900000000000000,
        0.0535143552625830
    };
    double val = 0.0, ds = 0.0, de = 0.0;
    double cell = 6000.0;
    for (int o = 0; o < 6; ++o) {
        double inv_c = 1.0 / cell;
        double nv, ns, ne;
        v3_value_noise_2d_c1(seed, ch, salt * 17 + o, xi_s * inv_c, xi_e * inv_c, &nv, &ns, &ne);
        double w = a1_um * FBM_W[o];
        val += w * nv;
        ds += w * ns * inv_c;
        de += w * ne * inv_c;
        cell *= 0.5;
    }
    *out_val = val;
    *out_ds = ds;
    *out_de = de;
}

/* === B3: Global crumple K in continuous q = lam + phi/(2*pi) === */

static inline void v3_eval_calm_ic(
    const ScrollParamsC *p, double phi_rad, double z_um,
    double *ic_out, double *dic_dp_out, double *dic_dz_out
) {
    double cp = cos(phi_rad), sp = sin(phi_rad);
    double xc = V3_CALM_RING_R * cp, yc = V3_CALM_RING_R * sp;
    double dxc_dp = -V3_CALM_RING_R * sp, dyc_dp = V3_CALM_RING_R * cp;
    double fv = 0.0, df_dp = 0.0, df_dz = 0.0;
    for (int m = 0; m < V3_CALM_MODES; ++m) {
        const double *row = p->cr_calm_modes + (size_t)m * 5;
        double amp = row[0];
        if (amp == 0.0) continue;
        double kx = row[1], ky = row[2], kz = row[3], ph = row[4];
        double arg = kx * xc + ky * yc + kz * z_um + ph;
        double sa = sin(arg);
        fv += amp * cos(arg);
        df_dp += -amp * sa * (kx * dxc_dp + ky * dyc_dp);
        df_dz += -amp * sa * kz;
    }
    double u = (fv - p->cr_calm_theta) / 0.35;
    if (u < -24.0) u = -24.0;
    if (u > 24.0) u = 24.0;
    double ic = 1.0 / (1.0 + exp(-u));
    double dic = ic * (1.0 - ic) / 0.35;
    *ic_out = ic;
    *dic_dp_out = dic * df_dp;
    *dic_dz_out = dic * df_dz;
}

static inline double v3_crumple_q_knot(
    uint64_t seed, double h_bar, int64_t j, int64_t salt_off
) {
    double hj = v3_h_u01(seed, V3_CH_CRUMPLE, 1 + salt_off, j, 0, 0);
    return ((double)j + 0.5 + V3_CRUMPLE_JITTER * (2.0 * hj - 1.0)) * h_bar;
}

static inline double v3_crumple_mid_q(
    uint64_t seed, double h_bar, int64_t j, int64_t salt_off
) {
    return 0.5 * (
        v3_crumple_q_knot(seed, h_bar, j, salt_off)
        + v3_crumple_q_knot(seed, h_bar, j + 1, salt_off)
    );
}

static inline void v3_crumple_pkt_disp(
    const ScrollParamsC *p, int64_t j, double phi_rad, double z_um,
    double ic, double dic_dp, double dic_dz, int is_coarse,
    double *pv, double *dp_dp, double *dp_dz,
    double *eps_out, double *stau_out, double *ds_dp_out, double *ds_dz_out, int64_t *hkey_out
) {
    double h_bar  = is_coarse ? p->cr_h_bar_c    : p->cr_h_bar;
    double amp_b  = is_coarse ? p->cr_amp_b_c    : p->cr_amp_b;
    double lam_lo = is_coarse ? p->cr_lam_lo_c_um : p->cr_lam_lo_um;
    double lam_hi = is_coarse ? p->cr_lam_hi_c_um : p->cr_lam_hi_um;
    int64_t salt_off = is_coarse ? 100LL : 0LL;
    int64_t z_salt   = is_coarse ? 120000LL : 20000LL;
    int64_t hk_base  = is_coarse ? 3000000LL : 1000000LL;

    double mj = v3_crumple_mid_q(p->seed, h_bar, j, salt_off);
    double amj = fabs(mj);
    double rj = p->cr_p_nom_um * ((amj > 2.5) ? amj : 2.5);
    double lspan = lam_hi - lam_lo;
    double lam1 = lam_lo + lspan * v3_h_u01(p->seed, V3_CH_CRUMPLE, 2 + salt_off, j, 0, 0);
    double lam2 = lam_lo + lspan * v3_h_u01(p->seed, V3_CH_CRUMPLE, 3 + salt_off, j, 0, 0);
    double psi = 3.14159265358979323846 * v3_h_u01(p->seed, V3_CH_CRUMPLE, 4 + salt_off, j, 0, 0);
    double alpha = TWO_PI * v3_h_u01(p->seed, V3_CH_CRUMPLE, 5 + salt_off, j, 0, 0);
    double tau0_1 = 8.0 * v3_h_u01(p->seed, V3_CH_CRUMPLE, 6 + salt_off, j, 0, 0);
    double tau0_2 = 8.0 * v3_h_u01(p->seed, V3_CH_CRUMPLE, 7 + salt_off, j, 0, 0);

    double cpsi = cos(psi), spsi = sin(psi);
    double ca = cos(alpha), sa = sin(alpha);
    double ux = cpsi * ca, uy = cpsi * sa, uz = spsi;
    double vx = -sa, vy = ca;
    double cp = cos(phi_rad), sp = sin(phi_rad);
    double inv_l1 = 1.0 / ((lam1 > 1.0) ? lam1 : 1.0);
    double inv_l2 = 1.0 / ((lam2 > 1.0) ? lam2 : 1.0);

    double t1 = (rj * (cp * ux + sp * uy) + z_um * uz) * inv_l1 + tau0_1;
    double dt1_dp = rj * (-sp * ux + cp * uy) * inv_l1;
    double dt1_dz = uz * inv_l1;
    double t2 = (rj * (cp * vx + sp * vy)) * inv_l2 + tau0_2;
    double dt2_dp = rj * (-sp * vx + cp * vy) * inv_l2;

    double z1, dz1, zpp1, dt1_h, mb1;
    int64_t hi1;
    v3_eval_z_hinge_profile(p->seed, z_salt + j * 2, t1, p->cr_b_ref, &z1, &dz1, &zpp1, &hi1, &dt1_h, &mb1);
    double z2, dz2, zpp2, dt2_h, mb2;
    int64_t hi2;
    v3_eval_z_hinge_profile(p->seed, z_salt + 1 + j * 2, t2, p->cr_b_ref, &z2, &dz2, &zpp2, &hi2, &dt2_h, &mb2);

    double norm = 1.0 / 1.65;
    double wave = (z1 + 0.65 * z2) * norm;
    double dw_dp = (dz1 * dt1_dp + 0.65 * dz2 * dt2_dp) * norm;
    double dw_dz = (dz1 * dt1_dz) * norm;
    *pv = amp_b * ic * wave;
    *dp_dp = amp_b * (dic_dp * wave + ic * dw_dp);
    *dp_dz = amp_b * (dic_dz * wave + ic * dw_dz);

    if (eps_out) {
        double a1 = p->cr_p_nom_um * amp_b * ic * norm;
        double m1 = a1 * mb1 * inv_l1;
        double e1 = 0.5 * V3_T_SHEET_NOM * a1 * fabs(zpp1) * inv_l1 * inv_l1 / pow(1.0 + m1 * m1, 1.5);
        double a2 = a1 * 0.65;
        double m2 = a2 * mb2 * inv_l2;
        double e2 = 0.5 * V3_T_SHEET_NOM * a2 * fabs(zpp2) * inv_l2 * inv_l2 / pow(1.0 + m2 * m2, 1.5);
        if (e1 >= e2) {
            *eps_out = e1;
            *stau_out = dt1_h * lam1;
            *ds_dp_out = dt1_dp * lam1;
            *ds_dz_out = dt1_dz * lam1;
            *hkey_out = hk_base + (j & 1023LL) * 1024LL + (hi1 & 1023LL);
        } else {
            *eps_out = e2;
            *stau_out = dt2_h * lam2;
            *ds_dp_out = dt2_dp * lam2;
            *ds_dz_out = 0.0;
            *hkey_out = hk_base + 1000000LL + (j & 1023LL) * 1024LL + (hi2 & 1023LL);
        }
    }
}

static inline void v3_crumple_forward_one_scale(
    const ScrollParamsC *p, double q_in, double dq_dp, double dq_dz,
    double phi_rad, double z_um, double ic, double dic_dp, double dic_dz, int is_coarse,
    double *out_q, double *out_dp, double *out_dz
) {
    double h_bar = is_coarse ? p->cr_h_bar_c : p->cr_h_bar;
    int64_t salt_off = is_coarse ? 100LL : 0LL;
    int64_t j0 = (int64_t)floor(q_in / h_bar);
    int64_t j_br = j0;
    for (int64_t j = j0 - 2; j <= j0 + 1; ++j) {
        double ma = v3_crumple_mid_q(p->seed, h_bar, j, salt_off);
        double mb = v3_crumple_mid_q(p->seed, h_bar, j + 1, salt_off);
        if (q_in >= ma && q_in <= mb) { j_br = j; break; }
    }
    double ma = v3_crumple_mid_q(p->seed, h_bar, j_br, salt_off);
    double mb = v3_crumple_mid_q(p->seed, h_bar, j_br + 1, salt_off);
    double pa, dpa_dp, dpa_dz, pb, dpb_dp, dpb_dz;
    v3_crumple_pkt_disp(p, j_br,     phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse, &pa, &dpa_dp, &dpa_dz, NULL, NULL, NULL, NULL, NULL);
    v3_crumple_pkt_disp(p, j_br + 1, phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse, &pb, &dpb_dp, &dpb_dz, NULL, NULL, NULL, NULL, NULL);
    double dx = (mb - ma > EPS) ? (mb - ma) : EPS;
    double t = (q_in - ma) / dx;
    double slope = 1.0 + (pb - pa) / dx;
    *out_q = q_in + (1.0 - t) * pa + t * pb;
    *out_dp = (1.0 - t) * dpa_dp + t * dpb_dp + slope * dq_dp;
    *out_dz = (1.0 - t) * dpa_dz + t * dpb_dz + slope * dq_dz;
}

static inline void v3_eval_crumple_forward_scalar_grad(
    const ScrollParamsC *p, double lam_in, double dlam_dp, double dlam_dz,
    double phi_rad, double z_um,
    double *out_lam, double *out_dp, double *out_dz
) {
    if (!p->cr_enabled || (p->cr_amp_b <= 0.0 && p->cr_amp_b_c <= 0.0)) {
        *out_lam = lam_in; *out_dp = dlam_dp; *out_dz = dlam_dz;
        return;
    }
    double inv_2pi = 1.0 / TWO_PI;
    double ic, dic_dp, dic_dz;
    v3_eval_calm_ic(p, phi_rad, z_um, &ic, &dic_dp, &dic_dz);
    double q_v = lam_in + phi_rad * inv_2pi;
    double dq_dp = dlam_dp + inv_2pi;
    double dq_dz = dlam_dz;
    if (p->cr_amp_b > 0.0) {
        double nq, ndp, ndz;
        v3_crumple_forward_one_scale(p, q_v, dq_dp, dq_dz, phi_rad, z_um, ic, dic_dp, dic_dz, 0, &nq, &ndp, &ndz);
        q_v = nq; dq_dp = ndp; dq_dz = ndz;
    }
    if (p->cr_amp_b_c > 0.0) {
        double nq, ndp, ndz;
        v3_crumple_forward_one_scale(p, q_v, dq_dp, dq_dz, phi_rad, z_um, ic, dic_dp, dic_dz, 1, &nq, &ndp, &ndz);
        q_v = nq; dq_dp = ndp; dq_dz = ndz;
    }
    *out_lam = q_v - phi_rad * inv_2pi;
    *out_dp = dq_dp - inv_2pi;
    *out_dz = dq_dz;
}

typedef struct {
    double m, y, dp_dp, dp_dz, eps, stau, ds_dp, ds_dz;
    int64_t hkey;
} V3CrumpleKnotY;

static inline void v3_crumple_eval_knot_y(
    const ScrollParamsC *p, int64_t j, double phi_rad, double z_um,
    double ic, double dic_dp, double dic_dz, int is_coarse, V3CrumpleKnotY *out
) {
    double h_bar = is_coarse ? p->cr_h_bar_c : p->cr_h_bar;
    int64_t salt_off = is_coarse ? 100LL : 0LL;
    double pv;
    out->m = v3_crumple_mid_q(p->seed, h_bar, j, salt_off);
    v3_crumple_pkt_disp(
        p, j, phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse,
        &pv, &out->dp_dp, &out->dp_dz, &out->eps, &out->stau, &out->ds_dp, &out->ds_dz, &out->hkey
    );
    out->y = out->m + pv;
}

static inline void v3_crumple_invert_one_scale(
    const ScrollParamsC *p, double *qy_io, double g_qy_io[3],
    Dual3 phi_ref, Dual3 z_ref, double ic, double dic_dp, double dic_dz, int is_coarse,
    V3HingePt *hinge_best
) {
    double h_bar = is_coarse ? p->cr_h_bar_c : p->cr_h_bar;
    double qy = *qy_io;
    int64_t j0 = (int64_t)floor(qy / h_bar);
    V3CrumpleKnotY ka, kb;
    v3_crumple_eval_knot_y(p, j0 - 1, phi_ref.v, z_ref.v, ic, dic_dp, dic_dz, is_coarse, &ka);
    v3_crumple_eval_knot_y(p, j0,     phi_ref.v, z_ref.v, ic, dic_dp, dic_dz, is_coarse, &kb);
    if (qy < ka.y) {
        kb = ka;
        v3_crumple_eval_knot_y(p, j0 - 2, phi_ref.v, z_ref.v, ic, dic_dp, dic_dz, is_coarse, &ka);
    } else if (qy > kb.y) {
        ka = kb;
        v3_crumple_eval_knot_y(p, j0 + 1, phi_ref.v, z_ref.v, ic, dic_dp, dic_dz, is_coarse, &kb);
        if (qy > kb.y) {
            ka = kb;
            v3_crumple_eval_knot_y(p, j0 + 2, phi_ref.v, z_ref.v, ic, dic_dp, dic_dz, is_coarse, &kb);
        }
    }
    double dy = (kb.y - ka.y > EPS) ? (kb.y - ka.y) : EPS;
    double t = (qy - ka.y) / dy;
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    double dx = (kb.m - ka.m > EPS) ? (kb.m - ka.m) : EPS;
    double slope = dy / dx;
    *qy_io = ka.m + t * dx;
    double dp_dp = (1.0 - t) * ka.dp_dp + t * kb.dp_dp;
    double dp_dz = (1.0 - t) * ka.dp_dz + t * kb.dp_dz;
    for (int d = 0; d < 3; ++d) {
        g_qy_io[d] = (g_qy_io[d] - dp_dp * phi_ref.g[d] - dp_dz * z_ref.g[d]) / slope;
    }
    const V3CrumpleKnotY *kh = (t <= 0.5) ? &ka : &kb;
    if (kh->eps > hinge_best->strain) {
        hinge_best->strain = kh->eps;
        hinge_best->s_tau_um = kh->stau;
        hinge_best->hinge_key = kh->hkey;
        for (int d = 0; d < 3; ++d) {
            hinge_best->grad_s[d] = kh->ds_dp * phi_ref.g[d] + kh->ds_dz * z_ref.g[d];
        }
    }
}

static inline void v3_best_crumple_knot_hinge(
    const ScrollParamsC *p, double q_wrap, double phi_rad, double z_um,
    double ic, double dic_dp, double dic_dz, int is_coarse,
    double *eps_out, double *stau_out, double *ds_dp_out, double *ds_dz_out, int64_t *hkey_out
) {
    double h_bar = is_coarse ? p->cr_h_bar_c : p->cr_h_bar;
    int64_t salt_off = is_coarse ? 100LL : 0LL;
    int64_t j0 = (int64_t)floor(q_wrap / h_bar);
    int64_t best_j = j0;
    double best_d = fabs(q_wrap - v3_crumple_mid_q(p->seed, h_bar, j0, salt_off));
    for (int64_t dj = -1; dj <= 1; dj += 2) {
        int64_t jc = j0 + dj;
        double d = fabs(q_wrap - v3_crumple_mid_q(p->seed, h_bar, jc, salt_off));
        if (d < best_d) { best_d = d; best_j = jc; }
    }
    double pv, dpp, dpz;
    v3_crumple_pkt_disp(
        p, best_j, phi_rad, z_um, ic, dic_dp, dic_dz, is_coarse,
        &pv, &dpp, &dpz, eps_out, stau_out, ds_dp_out, ds_dz_out, hkey_out
    );
}

static inline void v3_eval_wrap_crumple_hinge_pt(
    const ScrollParamsC *p, int64_t k_wrap, double phi_rad, double z_um,
    const double g_phi[3], const double g_z[3],
    const V3HingePt *base_h, V3HingePt *out_h
) {
    *out_h = *base_h;
    if (!p->cr_enabled || (p->cr_amp_b <= 0.0 && p->cr_amp_b_c <= 0.0)) return;
    double ic, dic_dp, dic_dz;
    v3_eval_calm_ic(p, phi_rad, z_um, &ic, &dic_dp, &dic_dz);
    double q_wrap = (double)k_wrap + 0.5 + phi_rad / TWO_PI;
    if (p->cr_amp_b > 0.0) {
        double eps, stau, ds_dp, ds_dz;
        int64_t hkey;
        v3_best_crumple_knot_hinge(p, q_wrap, phi_rad, z_um, ic, dic_dp, dic_dz, 0,
                                   &eps, &stau, &ds_dp, &ds_dz, &hkey);
        if (eps > out_h->strain) {
            out_h->strain = eps;
            out_h->s_tau_um = stau;
            out_h->hinge_key = hkey;
            for (int d = 0; d < 3; ++d) out_h->grad_s[d] = ds_dp * g_phi[d] + ds_dz * g_z[d];
        }
    }
    if (p->cr_amp_b_c > 0.0) {
        double eps, stau, ds_dp, ds_dz;
        int64_t hkey;
        v3_best_crumple_knot_hinge(p, q_wrap, phi_rad, z_um, ic, dic_dp, dic_dz, 1,
                                   &eps, &stau, &ds_dp, &ds_dz, &hkey);
        if (eps > out_h->strain) {
            out_h->strain = eps;
            out_h->s_tau_um = stau;
            out_h->hinge_key = hkey;
            for (int d = 0; d < 3; ++d) out_h->grad_s[d] = ds_dp * g_phi[d] + ds_dz * g_z[d];
        }
    }
}

static inline void v3_eval_crumple_inverse_pt(
    const ScrollParamsC *p, Dual3 lam_in, Dual3 phi_ref, Dual3 z_ref,
    Dual3 *lam_out, V3HingePt *hinge_out
) {
    *lam_out = lam_in;
    hinge_out->strain = 0.0;
    hinge_out->s_tau_um = 1.0e6;
    hinge_out->grad_s[0] = hinge_out->grad_s[1] = hinge_out->grad_s[2] = 0.0;
    hinge_out->hinge_key = -1;
    if (!p->cr_enabled || (p->cr_amp_b <= 0.0 && p->cr_amp_b_c <= 0.0)) return;

    double inv_2pi = 1.0 / TWO_PI;
    double ic, dic_dp, dic_dz;
    v3_eval_calm_ic(p, phi_ref.v, z_ref.v, &ic, &dic_dp, &dic_dz);
    double qv = lam_in.v + phi_ref.v * inv_2pi;
    double gq[3];
    for (int d = 0; d < 3; ++d) gq[d] = lam_in.g[d] + inv_2pi * phi_ref.g[d];

    if (p->cr_amp_b_c > 0.0) {
        v3_crumple_invert_one_scale(p, &qv, gq, phi_ref, z_ref, ic, dic_dp, dic_dz, 1, hinge_out);
    }
    if (p->cr_amp_b > 0.0) {
        v3_crumple_invert_one_scale(p, &qv, gq, phi_ref, z_ref, ic, dic_dp, dic_dz, 0, hinge_out);
    }
    lam_out->v = qv - phi_ref.v * inv_2pi;
    for (int d = 0; d < 3; ++d) {
        lam_out->g[d] = gq[d] - inv_2pi * phi_ref.g[d];
    }
}

/* === B2/B4: B_macro fold systems & B_pkt crossing packets/wedge voids === */

static inline void v3_b_bucket_slice(
    const ScrollParamsC *p, double phi_rad, double z_um, int32_t *lo, int32_t *hi
) {
    if (p->b_count <= 0) { *lo = 0; *hi = 0; return; }
    double phi_m = mod_two_pi(phi_rad);
    int ip = (int)(phi_m / TWO_PI * (double)S_BUCKET_NPHI);
    if (ip < 0) ip = 0;
    if (ip >= S_BUCKET_NPHI) ip = S_BUCKET_NPHI - 1;
    double bh = (p->b_height_um > 1.0) ? p->b_height_um : 1.0;
    int iz = (int)((z_um / bh) * (double)S_BUCKET_NZ);
    if (iz < 0) iz = 0;
    if (iz >= S_BUCKET_NZ) iz = S_BUCKET_NZ - 1;
    int cell = ip * S_BUCKET_NZ + iz;
    *lo = p->b_bucket_offsets[cell];
    *hi = p->b_bucket_offsets[cell + 1];
}

static inline int v3_b_env_and_shift(
    const ScrollParamsC *p, int32_t e, double phi_rad, double z_um,
    double *env, double *de_dp, double *de_dz, double *dphi_out, double *dz_out, int32_t *n_sh
) {
    double dphi = v2_wrap_angle_diff(phi_rad - p->b_phi_e[e]);
    double dz = z_um - p->b_z_e[e];
    double inv_dp = 1.0 / ((p->b_dphi_e[e] > EPS) ? p->b_dphi_e[e] : EPS);
    double inv_dz = 1.0 / ((p->b_dz_e[e] > EPS) ? p->b_dz_e[e] : EPS);
    double bp, dbp, bz, dbz;
    v2_bump_c2(dphi * inv_dp, &bp, &dbp);
    v2_bump_c2(dz * inv_dz, &bz, &dbz);
    double ev = bp * bz;
    if (ev <= 0.0) return 0;
    *env = ev;
    *de_dp = dbp * inv_dp * bz;
    *de_dz = bp * dbz * inv_dz;
    *dphi_out = dphi;
    *dz_out = dz;
    *n_sh = (int32_t)llround((p->b_phi_e[e] + dphi - phi_rad) / TWO_PI);
    return 1;
}

static inline void v3_eval_b_macro_forward_scalar_grad(
    const ScrollParamsC *p, double lam_in, double dlam_dp, double dlam_dz,
    double phi_rad, double z_um,
    double *out_lam, double *out_dp, double *out_dz
) {
    double lam = lam_in, lp = dlam_dp, lz = dlam_dz;
    if (p->b_count <= 0) { *out_lam = lam; *out_dp = lp; *out_dz = lz; return; }
    int32_t lo, hi;
    v3_b_bucket_slice(p, phi_rad, z_um, &lo, &hi);
    for (int32_t idx = lo; idx < hi; ++idx) {
        int32_t e = p->b_bucket_ids[idx];
        double env, de_dp, de_dz, dphi, dz;
        int32_t n_sh;
        if (!v3_b_env_and_shift(p, e, phi_rad, z_um, &env, &de_dp, &de_dz, &dphi, &dz, &n_sh)) {
            continue;
        }
        double lam_e = (double)(p->b_k_e[e] + n_sh) + 0.5;
        double hw = p->b_half_h[e], rw = p->b_ramp_r[e];
        double x = lam - lam_e;
        if (fabs(x) >= hw + rw) continue;
        double r_e = p->b_r_e_um[e];
        double psi = p->b_psi_e_rad[e];
        double inv_l = 1.0 / ((p->b_lam_e_um[e] > 1.0) ? p->b_lam_e_um[e] : 1.0);
        double cp = cos(psi), sp = sin(psi);
        double tau = (r_e * dphi * cp + dz * sp) * inv_l + p->b_tau0_e[e];
        double zw, dzw, zpp_, dt_, mb_;
        int64_t hi_;
        v3_eval_z_hinge_profile(p->seed, 5000 + e, tau, p->b_ref, &zw, &dzw, &zpp_, &hi_, &dt_, &mb_);
        double amp = p->b_amp_a[e];
        double k_amp = env * amp * zw;
        double dk_dp = amp * (de_dp * zw + env * dzw * (r_e * cp * inv_l));
        double dk_dz = amp * (de_dz * zw + env * dzw * (sp * inv_l));
        double w_val, w_sl;
        v2_pl_trap(x, hw, rw, &w_val, &w_sl);
        lam += k_amp * w_val;
        lp += dk_dp * w_val + k_amp * w_sl * lp;
        lz += dk_dz * w_val + k_amp * w_sl * lz;
    }
    *out_lam = lam; *out_dp = lp; *out_dz = lz;
}

static inline void v3_eval_b_macro_inverse_pt(
    const ScrollParamsC *p, Dual3 lam_in, Dual3 phi_ref, Dual3 z_ref,
    Dual3 *lam_out, uint8_t *in_b_fold, V3HingePt *hinge_out
) {
    *lam_out = lam_in;
    *in_b_fold = 0;
    hinge_out->strain = 0.0;
    hinge_out->s_tau_um = 1.0e6;
    hinge_out->grad_s[0] = hinge_out->grad_s[1] = hinge_out->grad_s[2] = 0.0;
    hinge_out->hinge_key = -1;
    if (p->b_count <= 0) return;

    int32_t lo, hi;
    v3_b_bucket_slice(p, phi_ref.v, z_ref.v, &lo, &hi);
    Dual3 lv = lam_in;
    for (int32_t idx = hi - 1; idx >= lo; --idx) {
        int32_t e = p->b_bucket_ids[idx];
        double env, de_dp, de_dz, dphi, dz;
        int32_t n_sh;
        if (!v3_b_env_and_shift(p, e, phi_ref.v, z_ref.v, &env, &de_dp, &de_dz, &dphi, &dz, &n_sh)) {
            continue;
        }
        double lam_e = (double)(p->b_k_e[e] + n_sh) + 0.5;
        double hw = p->b_half_h[e], rw = p->b_ramp_r[e];
        if (fabs(lv.v - lam_e) >= hw + rw) continue;
        double r_e = p->b_r_e_um[e];
        double psi = p->b_psi_e_rad[e];
        double lam_eu = (p->b_lam_e_um[e] > 1.0) ? p->b_lam_e_um[e] : 1.0;
        double inv_l = 1.0 / lam_eu;
        double cp = cos(psi), sp = sin(psi);
        double tau = (r_e * dphi * cp + dz * sp) * inv_l + p->b_tau0_e[e];
        double zw, dzw, zpp, dth, m_bar;
        int64_t hi_k;
        v3_eval_z_hinge_profile(p->seed, 5000 + e, tau, p->b_ref, &zw, &dzw, &zpp, &hi_k, &dth, &m_bar);
        double amp = p->b_amp_a[e];
        double k_amp = env * amp * zw;
        double x, dy_dx, w_val, w_sl;
        v2_pl_trap_inv(lv.v - lam_e, k_amp, hw, rw, &x, &dy_dx);
        v2_pl_trap(x, hw, rw, &w_val, &w_sl);
        double dt_dp = r_e * cp * inv_l;
        double dt_dz = sp * inv_l;
        double dk_dp = amp * (de_dp * zw + env * dzw * dt_dp);
        double dk_dz = amp * (de_dz * zw + env * dzw * dt_dz);
        lv.v = lam_e + x;
        for (int d = 0; d < 3; ++d) {
            lv.g[d] = (lv.g[d] - w_val * (dk_dp * phi_ref.g[d] + dk_dz * z_ref.g[d])) / dy_dx;
        }
        if (w_val >= 0.4 && env >= 0.25) *in_b_fold = 1;
        double a_eff = p->b_p_e_um[e] * fabs(amp) * env * w_val;
        double m_geom = a_eff * m_bar * inv_l;
        double kap = a_eff * fabs(zpp) * inv_l * inv_l / pow(1.0 + m_geom * m_geom, 1.5);
        double eps = 0.5 * V3_T_SHEET_NOM * kap;
        if (eps > hinge_out->strain) {
            hinge_out->strain = eps;
            hinge_out->s_tau_um = dth * lam_eu;
            hinge_out->hinge_key = 3000000LL + ((int64_t)(e & 255)) * 1024LL + (hi_k & 1023LL);
            for (int d = 0; d < 3; ++d) {
                hinge_out->grad_s[d] = (r_e * cp) * phi_ref.g[d] + sp * z_ref.g[d];
            }
        }
    }
    *lam_out = lv;
}

typedef struct {
    double lm, dl_dp, dl_dz;
    int32_t km;
} V3IfaceKnot;

typedef struct {
    double pv, dp_dp, dp_dz;
    double eps, stau, ds_p, ds_z;
    int64_t hkey;
} V3PktVal;

static inline void v3_b_pkt_eval_one_iface(
    const ScrollParamsC *p, int32_t km, double phi_rad, double z_um, V3IfaceKnot *out
) {
    double th = TWO_PI * ((double)km + 0.5) + phi_rad;
    double beta, db_dp, db_dz;
    eval_shared_beta_grad_pt(p->seed, (int64_t)km + 1, th, z_um, &beta, &db_dp, &db_dz);
    double lm_in = (double)km + 0.5 + beta;
    double ol, or_, olp, olz, orp, orz;
    eval_s_block_forward_batch_lr_grad_filtered_pt(
        p, 1, &lm_in, &db_dp, &db_dz, phi_rad, z_um, 1,
        &ol, &or_, &olp, &olz, &orp, &orz
    );
    out->lm = or_;
    out->dl_dp = orp;
    out->dl_dz = orz;
    out->km = km;
}

static inline int v3_b_pkt_eval_knots(
    const ScrollParamsC *p, int32_t e, double phi_rad, double z_um,
    double env, double de_dp, double de_dz, double dphi, double dz, int32_t n_sh,
    double lam_query, double tol,
    int32_t *out_n_pkt, V3IfaceKnot *ifaces, V3PktVal *pkts
) {
    int32_t p0 = p->b_pkt_off[e], p1 = p->b_pkt_off[e + 1];
    int32_t i0 = p->b_iface_off[e], i1 = p->b_iface_off[e + 1];
    int32_t n_pkt = p1 - p0;
    if (n_pkt > V3_MAX_SYS_PKTS) n_pkt = V3_MAX_SYS_PKTS;
    *out_n_pkt = n_pkt;
    int32_t k_base = p->b_k_e[e] + n_sh;
    int32_t k_first = k_base + p->b_iface_k_rel[i0];
    int32_t k_last = k_base + p->b_iface_k_rel[i0 + n_pkt];
    if (lam_query < (double)k_first - 24.0 || lam_query > (double)k_last + 24.0) return 0;
    v3_b_pkt_eval_one_iface(p, k_first, phi_rad, z_um, &ifaces[0]);
    if (lam_query < ifaces[0].lm - tol) return 0;
    v3_b_pkt_eval_one_iface(p, k_last, phi_rad, z_um, &ifaces[n_pkt]);
    if (lam_query > ifaces[n_pkt].lm + tol) return 0;
    for (int32_t m = 1; m < n_pkt && (i0 + m) < i1; ++m) {
        v3_b_pkt_eval_one_iface(p, k_base + p->b_iface_k_rel[i0 + m], phi_rad, z_um, &ifaces[m]);
    }

    double r_e = p->b_r_e_um[e];
    double p_e = p->b_p_e_um[e];
    for (int32_t j = 0; j < n_pkt; ++j) {
        int32_t jp = p0 + j;
        double psi = p->b_pkt_psi[jp];
        double cp = cos(psi), sp = sin(psi);
        double l1 = (p->b_pkt_lam_um[jp] > 1.0) ? p->b_pkt_lam_um[jp] : 1.0;
        double l2 = (p->b_pkt_lam2_um[jp] > 1.0) ? p->b_pkt_lam2_um[jp] : 1.0;
        double inv_l1 = 1.0 / l1, inv_l2 = 1.0 / l2;
        double t1 = (r_e * dphi * cp + dz * sp) * inv_l1 + p->b_pkt_tau0[jp];
        double t2 = (-r_e * dphi * sp + dz * cp) * inv_l2 + p->b_pkt_tau02[jp];
        double z1, dz1, zpp1, dth1, mb1;
        int64_t hi1;
        v3_eval_z_hinge_profile(p->seed, 10000 + (int64_t)jp * 2, t1, p->b_pkt_b_ref, &z1, &dz1, &zpp1, &hi1, &dth1, &mb1);
        double z2, dz2, zpp2, dth2, mb2;
        int64_t hi2;
        v3_eval_z_hinge_profile(p->seed, 10001 + (int64_t)jp * 2, t2, p->b_pkt_b_ref, &z2, &dz2, &zpp2, &hi2, &dth2, &mb2);
        double norm = 1.0 / 1.35;
        double wave = (z1 + 0.35 * z2) * norm;
        double dt1_dp = r_e * cp * inv_l1, dt1_dz = sp * inv_l1;
        double dt2_dp = -r_e * sp * inv_l2, dt2_dz = cp * inv_l2;
        double dw_dp = (dz1 * dt1_dp + 0.35 * dz2 * dt2_dp) * norm;
        double dw_dz = (dz1 * dt1_dz + 0.35 * dz2 * dt2_dz) * norm;
        double bj = p->b_pkt_amp_b[jp];
        pkts[j].pv = bj * env * wave;
        pkts[j].dp_dp = bj * (de_dp * wave + env * dw_dp);
        pkts[j].dp_dz = bj * (de_dz * wave + env * dw_dz);

        double a1 = p_e * bj * env * norm;
        double m1 = a1 * mb1 * inv_l1;
        double e1 = 0.5 * V3_T_SHEET_NOM * a1 * fabs(zpp1) * inv_l1 * inv_l1 / pow(1.0 + m1 * m1, 1.5);
        double a2 = a1 * 0.35;
        double m2 = a2 * mb2 * inv_l2;
        double e2 = 0.5 * V3_T_SHEET_NOM * a2 * fabs(zpp2) * inv_l2 * inv_l2 / pow(1.0 + m2 * m2, 1.5);
        if (e1 >= e2) {
            pkts[j].eps = e1;
            pkts[j].stau = dth1 * l1;
            pkts[j].ds_p = r_e * cp;
            pkts[j].ds_z = sp;
            pkts[j].hkey = 4000000LL + ((int64_t)(jp & 511)) * 1024LL + (hi1 & 1023LL);
        } else {
            pkts[j].eps = e2;
            pkts[j].stau = dth2 * l2;
            pkts[j].ds_p = -r_e * sp;
            pkts[j].ds_z = cp;
            pkts[j].hkey = 5000000LL + ((int64_t)(jp & 511)) * 1024LL + (hi2 & 1023LL);
        }
    }
    return 1;
}

static inline void v3_iface_disp_lr(
    int32_t m, int32_t n_pkt, double q_m, const V3PktVal *pkts,
    double *dl, double *ddl_p, double *ddl_z,
    double *dr, double *ddr_p, double *ddr_z
) {
    if (m == 0) {
        if (pkts[0].pv > 0.0) {
            *dl = 0.0; *ddl_p = 0.0; *ddl_z = 0.0;
            *dr = q_m * pkts[0].pv; *ddr_p = q_m * pkts[0].dp_dp; *ddr_z = q_m * pkts[0].dp_dz;
        } else {
            *dl = *ddl_p = *ddl_z = *dr = *ddr_p = *ddr_z = 0.0;
        }
        return;
    }
    if (m == n_pkt) {
        if (pkts[n_pkt - 1].pv < 0.0) {
            *dl = q_m * pkts[n_pkt - 1].pv;
            *ddl_p = q_m * pkts[n_pkt - 1].dp_dp;
            *ddl_z = q_m * pkts[n_pkt - 1].dp_dz;
            *dr = *ddr_p = *ddr_z = 0.0;
        } else {
            *dl = *ddl_p = *ddl_z = *dr = *ddr_p = *ddr_z = 0.0;
        }
        return;
    }
    double pl = pkts[m - 1].pv, dpl_p = pkts[m - 1].dp_dp, dpl_z = pkts[m - 1].dp_dz;
    double pr = pkts[m].pv,     dpr_p = pkts[m].dp_dp,     dpr_z = pkts[m].dp_dz;
    double delta = pr - pl;
    if (delta >= 0.0) {
        double c = 0.5 * (1.0 - q_m);
        *dl = pl + c * delta;
        *dr = pr - c * delta;
        *ddl_p = (1.0 - c) * dpl_p + c * dpr_p;
        *ddl_z = (1.0 - c) * dpl_z + c * dpr_z;
        *ddr_p = c * dpl_p + (1.0 - c) * dpr_p;
        *ddr_z = c * dpl_z + (1.0 - c) * dpr_z;
    } else {
        *dl = *dr = 0.5 * (pl + pr);
        *ddl_p = *ddr_p = 0.5 * (dpl_p + dpr_p);
        *ddl_z = *ddr_z = 0.5 * (dpl_z + dpr_z);
    }
}

static inline void v3_seg_fwd(
    double x, double dx_p, double dx_z,
    double xa, double dxa_p, double dxa_z, double ya, double dya_p, double dya_z,
    double xb, double dxb_p, double dxb_z, double yb, double dyb_p, double dyb_z,
    double *oy, double *oyp, double *oyz
) {
    double span = (xb - xa > EPS) ? (xb - xa) : EPS;
    double t = (x - xa) / span;
    double s = (yb - ya) / span;
    *oy = (1.0 - t) * ya + t * yb;
    *oyp = (1.0 - t) * dya_p + t * dyb_p + s * (dx_p - (1.0 - t) * dxa_p - t * dxb_p);
    *oyz = (1.0 - t) * dya_z + t * dyb_z + s * (dx_z - (1.0 - t) * dxa_z - t * dxb_z);
}

static inline void v3_seg_inv(
    double y, const double gy[3], const double pg[3], const double zg[3],
    double xa, double dxa_p, double dxa_z, double ya, double dya_p, double dya_z,
    double xb, double dxb_p, double dxb_z, double yb, double dyb_p, double dyb_z,
    double *ox, double gx[3]
) {
    double dy = (yb - ya > EPS) ? (yb - ya) : EPS;
    double dx = (xb - xa > EPS) ? (xb - xa) : EPS;
    double t = (y - ya) / dy;
    if (t < 0.0) t = 0.0;
    if (t > 1.0) t = 1.0;
    double s = dy / dx;
    *ox = (1.0 - t) * xa + t * xb;
    for (int d = 0; d < 3; ++d) {
        double g_xa = dxa_p * pg[d] + dxa_z * zg[d];
        double g_xb = dxb_p * pg[d] + dxb_z * zg[d];
        double g_ya = dya_p * pg[d] + dya_z * zg[d];
        double g_yb = dyb_p * pg[d] + dyb_z * zg[d];
        gx[d] = (1.0 - t) * g_xa + t * g_xb + (gy[d] - (1.0 - t) * g_ya - t * g_yb) / s;
    }
}

static inline void v3_eval_b_pkt_forward_scalar_grad(
    const ScrollParamsC *p, double lam_in, double dlam_dp, double dlam_dz,
    double phi_rad, double z_um, int right_limit,
    double *out_lam, double *out_dp, double *out_dz
) {
    double lam = lam_in, lp = dlam_dp, lz = dlam_dz;
    if (p->b_count <= 0) { *out_lam = lam; *out_dp = lp; *out_dz = lz; return; }
    int32_t lo, hi;
    v3_b_bucket_slice(p, phi_rad, z_um, &lo, &hi);
    for (int32_t idx = lo; idx < hi; ++idx) {
        int32_t e = p->b_bucket_ids[idx];
        int32_t n_pkt = p->b_pkt_off[e + 1] - p->b_pkt_off[e];
        if (n_pkt <= 0) continue;
        double env, de_dp, de_dz, dphi, dz;
        int32_t n_sh;
        if (!v3_b_env_and_shift(p, e, phi_rad, z_um, &env, &de_dp, &de_dz, &dphi, &dz, &n_sh)) {
            continue;
        }
        V3IfaceKnot ifaces[V3_MAX_SYS_PKTS + 1];
        V3PktVal pkts[V3_MAX_SYS_PKTS];
        if (!v3_b_pkt_eval_knots(
                p, e, phi_rad, z_um, env, de_dp, de_dz, dphi, dz, n_sh, lam, 1.0e-12,
                &n_pkt, ifaces, pkts)) {
            continue;
        }
        int32_t i0 = p->b_iface_off[e];
        int done = 0;
        for (int32_t m = 0; m <= n_pkt; ++m) {
            if (fabs(lam - ifaces[m].lm) <= 1.0e-12) {
                double dl, ddlp, ddlz, dr, ddrp, ddrz;
                v3_iface_disp_lr(m, n_pkt, p->b_iface_q_jump[i0 + m], pkts, &dl, &ddlp, &ddlz, &dr, &ddrp, &ddrz);
                if (right_limit) {
                    lam = ifaces[m].lm + dr; lp = ifaces[m].dl_dp + ddrp; lz = ifaces[m].dl_dz + ddrz;
                } else {
                    lam = ifaces[m].lm + dl; lp = ifaces[m].dl_dp + ddlp; lz = ifaces[m].dl_dz + ddlz;
                }
                done = 1;
                break;
            }
        }
        if (done) continue;
        for (int32_t j = 0; j < n_pkt; ++j) {
            double xa = ifaces[j].lm, xb = ifaces[j + 1].lm;
            if (lam < xa || lam > xb) continue;
            double dl_, ddlp_, ddlz_, dra, ddrap, ddraz;
            v3_iface_disp_lr(j, n_pkt, p->b_iface_q_jump[i0 + j], pkts, &dl_, &ddlp_, &ddlz_, &dra, &ddrap, &ddraz);
            double dlb, ddlbp, ddlbz, dr_, ddrp_, ddrz_;
            v3_iface_disp_lr(j + 1, n_pkt, p->b_iface_q_jump[i0 + j + 1], pkts, &dlb, &ddlbp, &ddlbz, &dr_, &ddrp_, &ddrz_);
            double xm = 0.5 * (xa + xb);
            double dxmp = 0.5 * (ifaces[j].dl_dp + ifaces[j + 1].dl_dp);
            double dxmz = 0.5 * (ifaces[j].dl_dz + ifaces[j + 1].dl_dz);
            double nl, nlp, nlz;
            if (lam <= xm) {
                v3_seg_fwd(lam, lp, lz,
                           xa, ifaces[j].dl_dp, ifaces[j].dl_dz, xa + dra, ifaces[j].dl_dp + ddrap, ifaces[j].dl_dz + ddraz,
                           xm, dxmp, dxmz, xm + pkts[j].pv, dxmp + pkts[j].dp_dp, dxmz + pkts[j].dp_dz,
                           &nl, &nlp, &nlz);
            } else {
                v3_seg_fwd(lam, lp, lz,
                           xm, dxmp, dxmz, xm + pkts[j].pv, dxmp + pkts[j].dp_dp, dxmz + pkts[j].dp_dz,
                           xb, ifaces[j + 1].dl_dp, ifaces[j + 1].dl_dz, xb + dlb, ifaces[j + 1].dl_dp + ddlbp, ifaces[j + 1].dl_dz + ddlbz,
                           &nl, &nlp, &nlz);
            }
            lam = nl; lp = nlp; lz = nlz;
            break;
        }
    }
    *out_lam = lam; *out_dp = lp; *out_dz = lz;
}

static inline void v3_eval_b_pkt_inverse_pt(
    const ScrollParamsC *p, Dual3 lam_in, Dual3 phi_ref, Dual3 z_ref,
    Dual3 *lam_out, int32_t *b_void_id, int32_t *void_fl, int32_t *void_rf,
    double *void_xi, int32_t *void_conn, double *void_wlam, V3HingePt *hinge_out
) {
    *lam_out = lam_in;
    *b_void_id = -1; *void_fl = -1; *void_rf = -1;
    *void_xi = 0.0; *void_conn = 0; *void_wlam = 0.0;
    hinge_out->strain = 0.0; hinge_out->s_tau_um = 1.0e6;
    hinge_out->grad_s[0] = hinge_out->grad_s[1] = hinge_out->grad_s[2] = 0.0;
    hinge_out->hinge_key = -1;
    if (p->b_count <= 0) return;

    int32_t lo, hi;
    v3_b_bucket_slice(p, phi_ref.v, z_ref.v, &lo, &hi);
    Dual3 lv = lam_in;
    for (int32_t idx = hi - 1; idx >= lo; --idx) {
        int32_t e = p->b_bucket_ids[idx];
        int32_t n_pkt = p->b_pkt_off[e + 1] - p->b_pkt_off[e];
        if (n_pkt <= 0) continue;
        double env, de_dp, de_dz, dphi, dz;
        int32_t n_sh;
        if (!v3_b_env_and_shift(p, e, phi_ref.v, z_ref.v, &env, &de_dp, &de_dz, &dphi, &dz, &n_sh)) {
            continue;
        }
        V3IfaceKnot ifaces[V3_MAX_SYS_PKTS + 1];
        V3PktVal pkts[V3_MAX_SYS_PKTS];
        if (!v3_b_pkt_eval_knots(
                p, e, phi_ref.v, z_ref.v, env, de_dp, de_dz, dphi, dz, n_sh, lv.v, 0.0,
                &n_pkt, ifaces, pkts)) {
            continue;
        }
        int32_t i0 = p->b_iface_off[e];
        int hit_void = 0;
        for (int32_t m = 0; m <= n_pkt; ++m) {
            double dl, ddlp, ddlz, dr, ddrp, ddrz;
            v3_iface_disp_lr(m, n_pkt, p->b_iface_q_jump[i0 + m], pkts, &dl, &ddlp, &ddlz, &dr, &ddrp, &ddrz);
            double yl = ifaces[m].lm + dl, yr = ifaces[m].lm + dr;
            if (yr > yl + 1.0e-12 && lv.v >= yl && lv.v <= yr) {
                double lv_prev = lv.v;
                lv.v = ifaces[m].lm;
                *b_void_id = i0 + m;
                *void_fl = ifaces[m].km;
                *void_rf = ifaces[m].km + 1;
                *void_xi = (lv_prev - yl) / (yr - yl);
                *void_conn = p->b_iface_conn[i0 + m];
                *void_wlam = yr - yl;
                hit_void = 1;
                break;
            }
        }
        if (hit_void) { *lam_out = lv; return; }
        for (int32_t j = 0; j < n_pkt; ++j) {
            double xa = ifaces[j].lm, xb = ifaces[j + 1].lm;
            double dl_, ddlp_, ddlz_, dra, ddrap, ddraz;
            v3_iface_disp_lr(j, n_pkt, p->b_iface_q_jump[i0 + j], pkts, &dl_, &ddlp_, &ddlz_, &dra, &ddrap, &ddraz);
            double dlb, ddlbp, ddlbz, dr_, ddrp_, ddrz_;
            v3_iface_disp_lr(j + 1, n_pkt, p->b_iface_q_jump[i0 + j + 1], pkts, &dlb, &ddlbp, &ddlbz, &dr_, &ddrp_, &ddrz_);
            double ya = xa + dra, yb = xb + dlb;
            if (lv.v < ya || lv.v > yb) continue;
            double xm = 0.5 * (xa + xb);
            double dxmp = 0.5 * (ifaces[j].dl_dp + ifaces[j + 1].dl_dp);
            double dxmz = 0.5 * (ifaces[j].dl_dz + ifaces[j + 1].dl_dz);
            double ym = xm + pkts[j].pv;
            double nx, ngx[3];
            if (lv.v <= ym) {
                v3_seg_inv(lv.v, lv.g, phi_ref.g, z_ref.g,
                           xa, ifaces[j].dl_dp, ifaces[j].dl_dz, ya, ifaces[j].dl_dp + ddrap, ifaces[j].dl_dz + ddraz,
                           xm, dxmp, dxmz, ym, dxmp + pkts[j].dp_dp, dxmz + pkts[j].dp_dz,
                           &nx, ngx);
            } else {
                v3_seg_inv(lv.v, lv.g, phi_ref.g, z_ref.g,
                           xm, dxmp, dxmz, ym, dxmp + pkts[j].dp_dp, dxmz + pkts[j].dp_dz,
                           xb, ifaces[j + 1].dl_dp, ifaces[j + 1].dl_dz, yb, ifaces[j + 1].dl_dp + ddlbp, ifaces[j + 1].dl_dz + ddlbz,
                           &nx, ngx);
            }
            lv.v = nx;
            lv.g[0] = ngx[0]; lv.g[1] = ngx[1]; lv.g[2] = ngx[2];
            if (pkts[j].eps > hinge_out->strain) {
                hinge_out->strain = pkts[j].eps;
                hinge_out->s_tau_um = pkts[j].stau;
                hinge_out->hinge_key = pkts[j].hkey;
                for (int d = 0; d < 3; ++d) {
                    hinge_out->grad_s[d] = pkts[j].ds_p * phi_ref.g[d] + pkts[j].ds_z * z_ref.g[d];
                }
            }
            break;
        }
    }
    *lam_out = lv;
}

/* === B5: Weibull hinge shattering === */

static inline double v3_eval_hinge_shatter_pt(
    uint64_t seed, int64_t k_wrap, int64_t hinge_key, double strain, double eps0,
    double s_tau_um, double wsa, double wsb, double wsc, int is_verso, double bundle_shift_um,
    int *out_broken, int *out_in_crack
) {
    if (out_broken) *out_broken = 0;
    if (out_in_crack) *out_in_crack = 0;
    if (hinge_key < 0 || strain <= 0.0 || eps0 <= 0.0) return 1.0;
    double hw = v3_h_u01(seed, V3_CH_HINGE_BREAK, k_wrap, hinge_key, 1, 0);
    if (hw < 1.0e-9) hw = 1.0e-9;
    if (hw > 1.0 - 1.0e-9) hw = 1.0 - 1.0e-9;
    double eps_c = eps0 * pow(-log(1.0 - hw), 0.25);
    if (strain <= eps_c) return 1.0;

    double ratio = strain / ((eps_c > 1.0e-6) ? eps_c : 1.0e-6);
    if (ratio > 6.0) ratio = 6.0;
    double h_wz = v3_h_u01(seed, V3_CH_HINGE_BREAK, k_wrap, hinge_key, 2, 0);
    double half_wz = 0.5 * (180.0 + 440.0 * h_wz) * sqrt(ratio);
    double s_eff = s_tau_um + bundle_shift_um;
    if (is_verso) {
        double h_off = v3_h_u01(seed, V3_CH_HINGE_BREAK, k_wrap, hinge_key, 3, 0);
        s_eff += (2.0 * h_off - 1.0) * 110.0;
    }
    double half_w_s_um = 0.5 * (wsa + wsb + wsc);
    if (fabs(s_eff) > half_wz + half_w_s_um + 120.0) return 1.0;

    if (out_broken) *out_broken = 1;
    double h_sp = v3_h_u01(seed, V3_CH_HINGE_BREAK, k_wrap, hinge_key, 4, 0);
    double cell_stub = 170.0 + 360.0 * h_sp;
    int64_t ic0 = (int64_t)floor(s_eff / cell_stub);
    double crack_occ = 0.0;
    int in_c = 0;
    for (int64_t ic = ic0 - 1; ic <= ic0 + 1; ++ic) {
        double hj = v3_h_u01(seed, V3_CH_HINGE_BREAK, k_wrap, hinge_key, ic, 11);
        double c_pos = ((double)ic + 0.5 + 0.30 * (2.0 * hj - 1.0)) * cell_stub;
        if (fabs(c_pos) > half_wz) continue;
        double hg = v3_h_u01(seed, V3_CH_HINGE_BREAK, k_wrap, hinge_key, ic, 12);
        double g_half = 0.5 * (28.0 + 92.0 * hg);
        double occ_i = plane_box_cdf_sorted(c_pos + g_half, s_eff, wsa, wsb, wsc)
                     - plane_box_cdf_sorted(c_pos - g_half, s_eff, wsa, wsb, wsc);
        if (occ_i > 0.0) crack_occ += occ_i;
        if (crack_occ > 1.0) crack_occ = 1.0;
        if (fabs(s_eff - c_pos) < g_half) in_c = 1;
    }
    if (out_in_crack) *out_in_crack = in_c;
    double denom = 0.15 * eps_c;
    if (denom < 1.0e-6) denom = 1.0e-6;
    double s_blend = (strain - eps_c) / denom;
    if (s_blend > 1.0) s_blend = 1.0;
    double c_eff = crack_occ * s_blend;
    return (1.0 > c_eff) ? (1.0 - c_eff) : 0.0;
}

/* === B6: Per-wrap staircase cracks & no-slip en-echelon crack zones === */

static inline double v3_stair_seg_occ(
    double u, double v, double wu, double wv,
    double u0, double v0, double slen, int along_u, double half_open, int *hit
) {
    if (along_u) {
        double lo = (slen >= 0.0) ? u0 : (u0 + slen);
        double hi = (slen >= 0.0) ? (u0 + slen) : u0;
        if (u < lo - wu || u > hi + wu) return 0.0;
        double span = (hi - lo > 1.0) ? (hi - lo) : 1.0;
        double tp = (u - lo) / span;
        if (tp < 0.0) tp = 0.0;
        if (tp > 1.0) tp = 1.0;
        double taper = sqrt(4.0 * tp * (1.0 - tp));
        if (taper < 0.25) taper = 0.25;
        double gh = half_open * taper;
        if (u >= lo && u <= hi && fabs(v - v0) < gh) *hit = 1;
        return v3_slab_occ_1d(u, lo, hi, wu) * v3_slab_occ_1d(v, v0 - gh, v0 + gh, wv);
    } else {
        double lo = (slen >= 0.0) ? v0 : (v0 + slen);
        double hi = (slen >= 0.0) ? (v0 + slen) : v0;
        if (v < lo - wv || v > hi + wv) return 0.0;
        double span = (hi - lo > 1.0) ? (hi - lo) : 1.0;
        double tp = (v - lo) / span;
        if (tp < 0.0) tp = 0.0;
        if (tp > 1.0) tp = 1.0;
        double taper = sqrt(4.0 * tp * (1.0 - tp));
        if (taper < 0.25) taper = 0.25;
        double gh = half_open * taper;
        if (v >= lo && v <= hi && fabs(u - u0) < gh) *hit = 1;
        return v3_slab_occ_1d(v, lo, hi, wv) * v3_slab_occ_1d(u, u0 - gh, u0 + gh, wu);
    }
}

static inline double v3_eval_sheet_staircase_crack_pt(
    uint64_t seed, int64_t k_wrap, double u_um, double v_um,
    double half_w_u, double half_w_v, int is_pancake, int *out_hit, double *out_open
) {
    double prob = is_pancake ? V3_STAIR_PROB_9B : V3_STAIR_PROB_814;
    int64_t iu0 = (int64_t)floor(u_um / V3_STAIR_CELL_UM);
    int64_t iv0 = (int64_t)floor(v_um / V3_STAIR_CELL_UM);
    double occ_tot = 0.0, open_max = 0.0;
    int hit_any = 0;
    for (int du = -1; du <= 1; ++du) {
        int64_t iu = iu0 + du;
        for (int dv = -1; dv <= 1; ++dv) {
            int64_t iv = iv0 + dv;
            if (v3_h_u01(seed, V3_CH_SHEET_CRACK, k_wrap, iu, iv, 0) >= prob) continue;
            double cu = ((double)iu + 0.25 + 0.5 * v3_h_u01(seed, V3_CH_SHEET_CRACK, k_wrap, iu, iv, 1)) * V3_STAIR_CELL_UM;
            double cv = ((double)iv + 0.25 + 0.5 * v3_h_u01(seed, V3_CH_SHEET_CRACK, k_wrap, iu, iv, 2)) * V3_STAIR_CELL_UM;
            double g_peak = 22.0 + 95.0 * v3_h_u01(seed, V3_CH_SHEET_CRACK, k_wrap, iu, iv, 3);
            int along_u = ((counter_hash_u64_pt(seed, V3_CH_SHEET_CRACK, k_wrap, iu, iv, 4) & 1ULL) == 0ULL);
            double cur_u = cu, cur_v = cv;
            for (int seg = 0; seg < 4; ++seg) {
                double hl = v3_h_u01(seed, V3_CH_SHEET_CRACK, k_wrap, iu, iv, 10 + seg);
                double hs = v3_h_u01(seed, V3_CH_SHEET_CRACK, k_wrap, iu, iv, 20 + seg);
                double slen = (260.0 + 880.0 * hl) * ((hs >= 0.5) ? 1.0 : -1.0);
                double t_seg = 1.0 - 0.18 * fabs((double)seg - 1.5);
                int hit_s = 0;
                double occ = v3_stair_seg_occ(
                    u_um, v_um, half_w_u, half_w_v, cur_u, cur_v, slen, along_u, 0.5 * g_peak * t_seg, &hit_s
                );
                occ_tot += occ;
                if (occ_tot > 1.0) occ_tot = 1.0;
                if (hit_s) {
                    hit_any = 1;
                    double op = g_peak * t_seg;
                    if (op > open_max) open_max = op;
                }
                if (along_u) cur_u += slen; else cur_v += slen;
                along_u = !along_u;
            }
        }
    }
    if (out_hit) *out_hit = hit_any;
    if (out_open) *out_open = open_max;
    return (1.0 > occ_tot) ? (1.0 - occ_tot) : 0.0;
}

static inline double v3_eval_crack_zones_pt(
    const ScrollParamsC *p, double xw, double yw, double zw,
    int64_t k_wrap, double half_w_n,
    int *out_in_zone, double *out_ap, double *out_fill_prob
) {
    if (out_in_zone) *out_in_zone = 0;
    if (out_ap) *out_ap = 0.0;
    if (out_fill_prob) *out_fill_prob = 0.0;
    if (p->cz_count <= 0) return 1.0;
    double occ_tot = 0.0, best_ap = 0.0, best_fp = 0.0;
    int in_any = 0;
    for (int32_t c = 0; c < p->cz_count; ++c) {
        double dx = xw - p->cz_origin_xyz[3*c + 0];
        double dy = yw - p->cz_origin_xyz[3*c + 1];
        double dz = zw - p->cz_origin_xyz[3*c + 2];
        double xi_s = dx*p->cz_s_hat[3*c + 0] + dy*p->cz_s_hat[3*c + 1] + dz*p->cz_s_hat[3*c + 2];
        double xi_e = dx*p->cz_e_hat[3*c + 0] + dy*p->cz_e_hat[3*c + 1] + dz*p->cz_e_hat[3*c + 2];
        double as_c = p->cz_half_as_um[c], ae_c = p->cz_half_ae_um[c];
        if (fabs(xi_s) >= as_c || fabs(xi_e) >= ae_c) continue;
        double tn = dx*p->cz_n_hat[3*c + 0] + dy*p->cz_n_hat[3*c + 1] + dz*p->cz_n_hat[3*c + 2];
        double bw = p->cz_band_w_um[c];
        if (fabs(tn) > bw + p->cz_fbm_amp_um[c] * 2.2 + half_w_n) continue;
        double r_fbm, ds_, de_;
        double amp_c = p->cz_fbm_amp_um[c];
        v3_eval_fbm_2d_6oct(p->seed, V3_CH_CRACK_ZONE, 300 + c, xi_s, xi_e, amp_c, &r_fbm, &ds_, &de_);
        double e2 = (1.0 - (xi_s / as_c) * (xi_s / as_c)) * (1.0 - (xi_e / ae_c) * (xi_e / ae_c));
        double env_raw = (e2 > 0.0) ? sqrt(e2) : 0.0;
        double ap, sd;
        if (k_wrap < 0) {
            double step_s = 0.55 * amp_c * (
                tanh((xi_s - 0.18 * xi_e) / 420.0)
                - 0.65 * tanh((xi_s + 0.22 * xi_e - 1800.0) / 380.0)
            );
            double env = env_raw * 2.2;
            if (env > 1.0) env = 1.0;
            double amp_d = (amp_c > 1.0) ? amp_c : 1.0;
            double w_mod = -0.15 + 1.45 * (0.5 + 0.5 * tanh(2.0 * r_fbm / amp_d));
            if (w_mod < 0.0) w_mod = 0.0;
            ap = p->cz_aperture_um[c] * env * w_mod;
            sd = tn - (r_fbm + step_s);
        } else {
            double h_off = v3_h_u01(p->seed, V3_CH_CRACK_ZONE, c, k_wrap, 7, 0);
            double off_k = (2.0 * h_off - 1.0) * 85.0;
            ap = p->cz_aperture_um[c] * env_raw;
            sd = tn - (r_fbm + off_k);
        }
        double occ = v3_slab_occ_1d(sd, -0.5 * ap, 0.5 * ap, half_w_n);
        occ_tot += occ;
        if (occ_tot > 1.0) occ_tot = 1.0;
        if (fabs(sd) < 0.5 * ap) {
            in_any = 1;
            best_ap = ap;
            best_fp = p->cz_fill_prob[c];
        }
    }
    if (out_in_zone) *out_in_zone = in_any;
    if (out_ap) *out_ap = best_ap;
    if (out_fill_prob) *out_fill_prob = best_fp;
    return (1.0 > occ_tot) ? (1.0 - occ_tot) : 0.0;
}

#endif /* VESUVIUS_SCROLL_V3_BUCKLING_H */
