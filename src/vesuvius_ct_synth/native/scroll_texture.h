/* Zero-blur discrete 2-ply vascular bundles, fine fibers, ply cracks, and Lchord gap fibers.
 *
 * Bit-for-bit C99 mirror of ``src/vesuvius_synth/consolidated/scan/texture.py``.
 * Included by scroll_eval.c right after ``eval_q_slab_sorted``.
 */

#ifndef VESUVIUS_SCROLL_TEXTURE_H
#define VESUVIUS_SCROLL_TEXTURE_H

#define V3_CH_BUNDLE 601
#define V3_CH_PLY_CRACK 602
#define V3_CH_LENS_DELAM 603
#define V3_CH_GAP_FIBER 604
#define V4_CH_RENEWAL_TEX 622

static inline double v3_u20(uint64_t h, int shift) {
    const double inv_2p20 = 1.0 / (double)(1ULL << 20);
    return (double)((h >> shift) & 0xFFFFFULL) * inv_2p20;
}

static inline double v3_slab_frac_1d(
    double lo, double hi, double c, double wa, double wb, double wc
) {
    if (hi <= lo) return 0.0;
    return plane_box_cdf_sorted(hi, c, wa, wb, wc) - plane_box_cdf_sorted(lo, c, wa, wb, wc);
}

static inline int v3_clip_poly_hp(
    const double *ix, const double *iy, int n,
    double a, double b, double rhs,
    double *ox, double *oy
) {
    if (n <= 0) return 0;
    int m = 0;
    double px = ix[n - 1], py = iy[n - 1];
    double pd = a * px + b * py - rhs;
    for (int k = 0; k < n; ++k) {
        double cx = ix[k], cy = iy[k];
        double cd = a * cx + b * cy - rhs;
        if (cd <= 0.0) {
            if (pd > 0.0) {
                double t = pd / (pd - cd);
                ox[m] = px + t * (cx - px);
                oy[m] = py + t * (cy - py);
                ++m;
            }
            ox[m] = cx;
            oy[m] = cy;
            ++m;
        } else if (pd <= 0.0) {
            double t = pd / (pd - cd);
            ox[m] = px + t * (cx - px);
            oy[m] = py + t * (cy - py);
            ++m;
        }
        px = cx; py = cy; pd = cd;
    }
    return m;
}

static inline double v3_exact_2slab_box(
    const double u[3], double ls, double rs,
    const double v[3], double ln, double rn
) {
    double c0 = fabs(u[0]) + fabs(v[0]);
    double c1 = fabs(u[1]) + fabs(v[1]);
    double c2 = fabs(u[2]) + fabs(v[2]);
    int i, j, k;
    if (c0 <= c1 && c0 <= c2) { i = 1; j = 2; k = 0; }
    else if (c1 <= c2)        { i = 0; j = 2; k = 1; }
    else                      { i = 0; j = 1; k = 2; }
    double ui = u[i], uj = u[j], uk = u[k];
    double vi = v[i], vj = v[j], vk = v[k];
    double qks[3], wks[3];
    int nq;
    if (fabs(uk) + fabs(vk) < 1.0e-9) {
        qks[0] = 0.0; wks[0] = 1.0; nq = 1;
    } else {
        const double g = 0.3872983346207417; /* 0.5 * sqrt(3 / 5) */
        qks[0] = -g;  wks[0] = 5.0 / 18.0;
        qks[1] = 0.0; wks[1] = 8.0 / 18.0;
        qks[2] = g;   wks[2] = 5.0 / 18.0;
        nq = 3;
    }
    double area = 0.0;
    for (int qi = 0; qi < nq; ++qi) {
        double qk = qks[qi];
        double ax[10] = {-0.5, 0.5, 0.5, -0.5};
        double ay[10] = {-0.5, -0.5, 0.5, 0.5};
        double bx[10], by[10];
        int n = 4;
        n = v3_clip_poly_hp(ax, ay, n,  ui,  uj,  rs - uk * qk, bx, by);
        n = v3_clip_poly_hp(bx, by, n, -ui, -uj, -ls + uk * qk, ax, ay);
        n = v3_clip_poly_hp(ax, ay, n,  vi,  vj,  rn - vk * qk, bx, by);
        n = v3_clip_poly_hp(bx, by, n, -vi, -vj, -ln + vk * qk, ax, ay);
        if (n >= 3) {
            double s = 0.0;
            double px = ax[n - 1], py = ay[n - 1];
            for (int p_i = 0; p_i < n; ++p_i) {
                s += px * ay[p_i] - ax[p_i] * py;
                px = ax[p_i]; py = ay[p_i];
            }
            area += wks[qi] * (0.5 * fabs(s));
        }
    }
    return area;
}

static inline double v5_exact_3slab_box(
    const double u[3], double ls, double rs,
    const double t[3], double lt, double rt,
    const double v[3], double ln, double rn
) {
    double c0 = fabs(u[0]) + fabs(t[0]) + fabs(v[0]);
    double c1 = fabs(u[1]) + fabs(t[1]) + fabs(v[1]);
    double c2 = fabs(u[2]) + fabs(t[2]) + fabs(v[2]);
    int i, j, k;
    if (c0 <= c1 && c0 <= c2) { i = 1; j = 2; k = 0; }
    else if (c1 <= c2)        { i = 0; j = 2; k = 1; }
    else                      { i = 0; j = 1; k = 2; }
    double ui = u[i], uj = u[j], uk = u[k];
    double ti = t[i], tj = t[j], tk = t[k];
    double vi = v[i], vj = v[j], vk = v[k];
    double qks[3], wks[3];
    int nq;
    if (fabs(uk) + fabs(tk) + fabs(vk) < 1.0e-9) {
        qks[0] = 0.0; wks[0] = 1.0; nq = 1;
    } else {
        const double g = 0.3872983346207417; /* 0.5 * sqrt(3 / 5) */
        qks[0] = -g;  wks[0] = 5.0 / 18.0;
        qks[1] = 0.0; wks[1] = 8.0 / 18.0;
        qks[2] = g;   wks[2] = 5.0 / 18.0;
        nq = 3;
    }
    double area = 0.0;
    for (int qi = 0; qi < nq; ++qi) {
        double qk = qks[qi];
        double ax[12] = {-0.5, 0.5, 0.5, -0.5};
        double ay[12] = {-0.5, -0.5, 0.5, 0.5};
        double bx[12], by[12];
        int n = 4;
        n = v3_clip_poly_hp(ax, ay, n,  ui,  uj,  rs - uk * qk, bx, by);
        n = v3_clip_poly_hp(bx, by, n, -ui, -uj, -ls + uk * qk, ax, ay);
        n = v3_clip_poly_hp(ax, ay, n,  ti,  tj,  rt - tk * qk, bx, by);
        n = v3_clip_poly_hp(bx, by, n, -ti, -tj, -lt + tk * qk, ax, ay);
        n = v3_clip_poly_hp(ax, ay, n,  vi,  vj,  rn - vk * qk, bx, by);
        n = v3_clip_poly_hp(bx, by, n, -vi, -vj, -ln + vk * qk, ax, ay);
        if (n >= 3) {
            double s = 0.0;
            double px = ax[n - 1], py = ay[n - 1];
            for (int p_i = 0; p_i < n; ++p_i) {
                s += px * ay[p_i] - ax[p_i] * py;
                px = ax[p_i]; py = ay[p_i];
            }
            area += wks[qi] * (0.5 * fabs(s));
        }
    }
    return area;
}

static inline double v3_eval_2slab_q_box(
    double a_s, double b_s, double s_c,
    const double vs[3], double wsa, double wsb, double wsc,
    double n_lo, double n_hi, double center_n,
    const double vn[3], double wna, double wnb, double wnc,
    const ScrollParamsC *p, int use_marginal
) {
    double ss = v3_slab_frac_1d(a_s, b_s, s_c, wsa, wsb, wsc);
    if (ss <= 1.0e-9) return 0.0;
    if (ss >= 1.0 - 1.0e-12) {
        return eval_q_slab_sorted(n_lo, n_hi, center_n, wna, wnb, wnc, p, use_marginal);
    }
    double shared = fabs(vs[0]*vn[0]) + fabs(vs[1]*vn[1]) + fabs(vs[2]*vn[2]);
    double scale = (wsa + wsb + wsc) * (wna + wnb + wnc);
    if (scale < 1.0e-12) scale = 1.0e-12;
    if (shared <= 1.0e-9 * scale) {
        double sn = eval_q_slab_sorted(n_lo, n_hi, center_n, wna, wnb, wnc, p, use_marginal);
        return ss * sn;
    }
    double ls = a_s - s_c, rs = b_s - s_c;
    if (!use_marginal) {
        return v3_exact_2slab_box(vs, ls, rs, vn, n_lo - center_n, n_hi - center_n);
    }
    double acc = 0.0;
    for (int t = 0; t < p->n_taps; ++t) {
        double wt = p->tap_weights[t];
        if (fabs(wt) < EPS) continue;
        double cn_t = center_n - p->tap_offsets_um[t];
        acc += wt * v3_exact_2slab_box(vs, ls, rs, vn, n_lo - cn_t, n_hi - cn_t);
    }
    return acc;
}

static inline double v5_eval_3slab_q_box(
    double a_s, double b_s, double s_c,
    const double vs[3], double wsa, double wsb, double wsc,
    double a_t, double b_t, double t_c,
    const double vt[3], double wta, double wtb, double wtc,
    double n_lo, double n_hi, double center_n,
    const double vn[3], double wna, double wnb, double wnc,
    const ScrollParamsC *p, int use_marginal
) {
    double fs = v3_slab_frac_1d(a_s, b_s, s_c, wsa, wsb, wsc);
    if (fs <= 1.0e-9) return 0.0;
    double ft = v3_slab_frac_1d(a_t, b_t, t_c, wta, wtb, wtc);
    if (ft <= 1.0e-9) return 0.0;
    if (ft >= 1.0 - 1.0e-12) {
        return v3_eval_2slab_q_box(
            a_s, b_s, s_c, vs, wsa, wsb, wsc,
            n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
        );
    }
    if (fs >= 1.0 - 1.0e-12) {
        return v3_eval_2slab_q_box(
            a_t, b_t, t_c, vt, wta, wtb, wtc,
            n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
        );
    }
    double shared_t =
        fabs(vt[0]*vs[0]) + fabs(vt[1]*vs[1]) + fabs(vt[2]*vs[2])
        + fabs(vt[0]*vn[0]) + fabs(vt[1]*vn[1]) + fabs(vt[2]*vn[2]);
    double wt_tot = wta + wtb + wtc;
    double scale_t = wt_tot * ((wsa + wsb + wsc) + (wna + wnb + wnc));
    if (scale_t < 1.0e-12) scale_t = 1.0e-12;
    if (shared_t <= 1.0e-9 * scale_t) {
        return ft * v3_eval_2slab_q_box(
            a_s, b_s, s_c, vs, wsa, wsb, wsc,
            n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
        );
    }
    double ls = a_s - s_c, rs = b_s - s_c;
    double lt = a_t - t_c, rt = b_t - t_c;
    if (!use_marginal) {
        return v5_exact_3slab_box(vs, ls, rs, vt, lt, rt, vn, n_lo - center_n, n_hi - center_n);
    }
    double r_n = 0.5 * (wna + wnb + wnc);
    double acc = 0.0;
    double st_area = -1.0;
    for (int t_i = 0; t_i < p->n_taps; ++t_i) {
        double wt = p->tap_weights[t_i];
        if (fabs(wt) < EPS) continue;
        double cn_t = center_n - p->tap_offsets_um[t_i];
        if (n_hi <= cn_t - r_n || n_lo >= cn_t + r_n) continue;
        if (n_lo <= cn_t - r_n && n_hi >= cn_t + r_n) {
            if (st_area < 0.0) st_area = v3_exact_2slab_box(vs, ls, rs, vt, lt, rt);
            acc += wt * st_area;
        } else {
            acc += wt * v5_exact_3slab_box(vs, ls, rs, vt, lt, rt, vn, n_lo - cn_t, n_hi - cn_t);
        }
    }
    return acc;
}

static inline double v3_strip_bound_pt(uint64_t seed, int64_t ply_tag, int64_t sigma) {
    uint64_t h = counter_hash_u64_pt(seed, V3_CH_BUNDLE, sigma, ply_tag, 0, 11);
    return ((double)sigma + 0.35 * (2.0 * v3_u20(h, 0) - 1.0)) * 12000.0;
}

static inline double v3_crack_band_bound_pt(
    uint64_t seed, int64_t ply_tag, int64_t bs, double s_band
) {
    uint64_t h = counter_hash_u64_pt(seed, V3_CH_PLY_CRACK, bs, ply_tag, 0, 41);
    return ((double)bs + 0.25 * (2.0 * v3_u20(h, 0) - 1.0)) * s_band;
}

static inline double v3_eval_seg_gap_frac_pt(
    uint64_t seed, int32_t ch, int64_t c0, int64_t c2, int64_t c3,
    double t_c, double wta, double wtb, double wtc,
    double l_seg, double j_seg, double p_gap, double g_lo, double g_hi
) {
    double r_t = 0.5 * (wta + wtb + wtc);
    if (2.0 * r_t > 6.0 * l_seg) {
        double mean_g = p_gap * 0.5 * (g_lo + g_hi) / l_seg;
        return (mean_g > 1.0) ? 1.0 : mean_g;
    }
    int64_t m_lo = (int64_t)floor((t_c - r_t) / l_seg) - 1;
    int64_t m_hi = (int64_t)floor((t_c + r_t) / l_seg) + 1;
    double gap = 0.0;
    for (int64_t m = m_lo; m <= m_hi; ++m) {
        uint64_t h = counter_hash_u64_pt(seed, ch, c0, m, c2, c3);
        if (v3_u20(h, 0) >= p_gap) continue;
        double t_m = ((double)m + 0.5 + j_seg * (2.0 * v3_u20(h, 20) - 1.0)) * l_seg;
        double hw = 0.5 * (g_lo + (g_hi - g_lo) * v3_u20(h, 40));
        if ((t_m + hw) <= (t_c - r_t) || (t_m - hw) >= (t_c + r_t)) continue;
        gap += v3_slab_frac_1d(t_m - hw, t_m + hw, t_c, wta, wtb, wtc);
    }
    return (gap > 1.0) ? 1.0 : gap;
}

static inline double v3_eval_ply_crack_frac_pt(
    uint64_t seed, int64_t ply_tag, double s_c, double t_c,
    double wsa, double wsb, double wsc, double wta, double wtb, double wtc,
    double s_band, double l_ct, double p_crack, double w_lo, double w_hi
) {
    double r_s = 0.5 * (wsa + wsb + wsc);
    int64_t b0 = (int64_t)floor(s_c / s_band);
    double acc = 0.0;
    for (int64_t bs = b0 - 1; bs <= b0 + 1; ++bs) {
        double s_lo = v3_crack_band_bound_pt(seed, ply_tag, bs, s_band);
        double s_hi = v3_crack_band_bound_pt(seed, ply_tag, bs + 1, s_band);
        if (s_hi <= s_c - r_s || s_lo >= s_c + r_s) continue;
        double fs = v3_slab_frac_1d(s_lo, s_hi, s_c, wsa, wsb, wsc);
        if (fs <= 1.0e-9) continue;
        double ft = v3_eval_seg_gap_frac_pt(
            seed, V3_CH_PLY_CRACK, bs, ply_tag, 43,
            t_c, wta, wtb, wtc, l_ct, 0.35, p_crack, w_lo, w_hi
        );
        acc += fs * ft;
    }
    return (acc > 1.0) ? 1.0 : acc;
}

static inline double v3_eval_seg_gap_on_ply_pt(
    const ScrollParamsC *p, uint64_t seed, int64_t bs, int64_t ply_tag,
    double t_c, const double vt[3], double wta, double wtb, double wtc,
    double n_lo, double n_hi, double center_n,
    const double vn[3], double wna, double wnb, double wnc,
    double f_ply, int use_marginal, double l_ct, double p_crack, double w_lo, double w_hi
) {
    double r_t = 0.5 * (wta + wtb + wtc);
    if (2.0 * r_t > 6.0 * l_ct) {
        double mean_g = p_crack * 0.5 * (w_lo + w_hi) / l_ct;
        if (mean_g > 1.0) mean_g = 1.0;
        return mean_g * f_ply;
    }
    int64_t m_lo = (int64_t)floor((t_c - r_t) / l_ct) - 1;
    int64_t m_hi = (int64_t)floor((t_c + r_t) / l_ct) + 1;
    double gap = 0.0;
    for (int64_t m = m_lo; m <= m_hi; ++m) {
        uint64_t h = counter_hash_u64_pt(seed, V3_CH_PLY_CRACK, bs, m, ply_tag, 43);
        if (v3_u20(h, 0) >= p_crack) continue;
        double t_m = ((double)m + 0.5 + 0.35 * (2.0 * v3_u20(h, 20) - 1.0)) * l_ct;
        double hw = 0.5 * (w_lo + (w_hi - w_lo) * v3_u20(h, 40));
        if ((t_m + hw) <= (t_c - r_t) || (t_m - hw) >= (t_c + r_t)) continue;
        gap += v3_eval_2slab_q_box(
            t_m - hw, t_m + hw, t_c, vt, wta, wtb, wtc,
            n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
        );
    }
    return (gap > f_ply) ? f_ply : gap;
}

static inline double v3_eval_ply_crack_keep_pt(
    const ScrollParamsC *p, uint64_t seed, int64_t ply_tag, double s_c, double t_c,
    const double vs[3], double wsa, double wsb, double wsc,
    const double vt[3], double wta, double wtb, double wtc,
    double n_lo, double n_hi, double center_n,
    const double vn[3], double wna, double wnb, double wnc,
    double f_ply, int use_marginal, double s_band, double l_ct,
    double p_crack, double w_lo, double w_hi
) {
    if (f_ply <= 1.0e-4) {
        return 1.0 - v3_eval_ply_crack_frac_pt(
            seed, ply_tag, s_c, t_c, wsa, wsb, wsc, wta, wtb, wtc,
            s_band, l_ct, p_crack, w_lo, w_hi
        );
    }
    double r_s = 0.5 * (wsa + wsb + wsc);
    int64_t b0 = (int64_t)floor(s_c / s_band);
    double acc = 0.0;
    for (int64_t bs = b0 - 1; bs <= b0 + 1; ++bs) {
        double s_lo = v3_crack_band_bound_pt(seed, ply_tag, bs, s_band);
        double s_hi = v3_crack_band_bound_pt(seed, ply_tag, bs + 1, s_band);
        if (s_hi <= s_c - r_s || s_lo >= s_c + r_s) continue;
        double fs_ply = v3_eval_2slab_q_box(
            s_lo, s_hi, s_c, vs, wsa, wsb, wsc,
            n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
        );
        double fs = fs_ply / f_ply;
        if (fs < 0.0) fs = 0.0;
        if (fs > 1.0) fs = 1.0;
        if (fs <= 1.0e-9) continue;
        acc += fs * v3_eval_seg_gap_on_ply_pt(
            p, seed, bs, ply_tag, t_c, vt, wta, wtb, wtc,
            n_lo, n_hi, center_n, vn, wna, wnb, wnc,
            f_ply, use_marginal, l_ct, p_crack, w_lo, w_hi
        );
    }
    if (acc > f_ply) acc = f_ply;
    double keep = (f_ply - acc) / f_ply;
    return (keep < 0.0) ? 0.0 : ((keep > 1.0) ? 1.0 : keep);
}

static inline double v3_eval_one_ply_discrete_mu_pt(
    const ScrollParamsC *p, uint64_t seed, int is_pancake, int64_t ply_tag,
    double s_c, double t_c,
    const double vs[3], double wsa, double wsb, double wsc,
    const double vt[3], double wta, double wtb, double wtc,
    double n_lo, double n_hi, double center_n,
    const double vn[3], double wna, double wnb, double wnc,
    double f_ply, double mu_bar, int use_marginal,
    double f_mat_keep, double f_bnd_keep
) {
    if (fabs(f_ply) <= 1.0e-9 || mu_bar <= 0.0) return 0.0;
    const double inv_pitch_f = log(1.14 / 0.86) / 0.28;
    double l_seg = is_pancake ? 820.0 : 720.0;
    double p_sg = is_pancake ? 0.60 : 0.66;
    double seg_keep_mean = 1.0 - p_sg * (0.5 * (35.0 + 145.0)) / l_seg;
    const double f_fine_mean = (12.0 / 34.0) * (1.0 - 0.45 * 40.0 / 650.0);
    double p_b = is_pancake ? 172.0 : 185.0;
    double j_bnd = is_pancake ? 0.14 : 0.24;
    double w_bnd = is_pancake ? 60.0 : 64.0;
    double f_b = (w_bnd / p_b) * inv_pitch_f * 0.84 * seg_keep_mean;
    double d_bnd = is_pancake ? 0.86 : 0.63;
    double d_fib = is_pancake ? 0.20 : 0.16;
    double m_par = 1.0 - d_bnd * f_b - d_fib * f_fine_mean;
    double s_band = is_pancake ? 440.0 : 410.0;
    double l_ct = is_pancake ? 320.0 : 290.0;
    double p_cr = is_pancake ? 0.66 : 0.78;
    double w_cr_lo = is_pancake ? 16.0 : 24.0;
    double w_cr_hi = is_pancake ? 44.0 : 58.0;

    double keep_c = v3_eval_ply_crack_keep_pt(
        p, seed, ply_tag, s_c, t_c, vs, wsa, wsb, wsc, vt, wta, wtb, wtc,
        n_lo, n_hi, center_n, vn, wna, wnb, wnc, f_ply, use_marginal,
        s_band, l_ct, p_cr, w_cr_lo, w_cr_hi
    );
    if (keep_c <= 1.0e-9) return 0.0;

    double w_s_tot = wsa + wsb + wsc;
    double bnd = 0.0;
    if (w_s_tot > 8.0 * p_b) {
        bnd = f_b * f_ply;
    } else {
        double r_s = 0.5 * w_s_tot;
        int64_t s0 = (int64_t)floor(s_c / 12000.0);
        double t_ply = n_hi - n_lo;
        if (t_ply < 1.0e-6) t_ply = 1.0e-6;
        double n_mid = 0.5 * (n_lo + n_hi);
        for (int64_t sig = s0 - 1; sig <= s0 + 1; ++sig) {
            double s_lo_st = v3_strip_bound_pt(seed, ply_tag, sig);
            double s_hi_st = v3_strip_bound_pt(seed, ply_tag, sig + 1);
            if (s_hi_st <= s_c - r_s || s_lo_st >= s_c + r_s) continue;
            uint64_t h_st = counter_hash_u64_pt(seed, V3_CH_BUNDLE, sig, ply_tag, 0, 13);
            double p_sig = p_b * (1.0 + 0.14 * (2.0 * v3_u20(h_st, 0) - 1.0));
            double phase = v3_u20(h_st, 20) * p_sig;
            double s_min = ((s_lo_st > s_c - r_s) ? s_lo_st : (s_c - r_s)) - p_sig;
            double s_max = ((s_hi_st < s_c + r_s) ? s_hi_st : (s_c + r_s)) + p_sig;
            int64_t i_lo = (int64_t)floor((s_min - phase) / p_sig) - 1;
            int64_t i_hi = (int64_t)floor((s_max - phase) / p_sig) + 1;
            int64_t kw = (int64_t)floor(t_c / 900.0);
            double fw = t_c / 900.0 - (double)kw;
            for (int64_t i = i_lo; i <= i_hi; ++i) {
                uint64_t h0 = counter_hash_u64_pt(seed, V3_CH_BUNDLE, sig, i, ply_tag, 17);
                double ew0 = 2.0 * v3_u20(counter_hash_u64_pt(seed, V3_CH_BUNDLE, sig, i, kw, 29 + ply_tag), 0) - 1.0;
                double ew1 = 2.0 * v3_u20(counter_hash_u64_pt(seed, V3_CH_BUNDLE, sig, i, kw + 1, 29 + ply_tag), 0) - 1.0;
                double eta = 0.16 * p_sig * (ew0 + fw * (ew1 - ew0));
                double s_i = phase + ((double)i + 0.5 + j_bnd * (2.0 * v3_u20(h0, 0) - 1.0)) * p_sig + eta;
                double w_i = w_bnd * (0.65 + 0.70 * v3_u20(h0, 20));
                double a_s = s_i - 0.5 * w_i;
                double b_s = s_i + 0.5 * w_i;
                if (a_s < s_lo_st) a_s = s_lo_st;
                if (b_s > s_hi_st) b_s = s_hi_st;
                if (b_s <= a_s || b_s <= s_c - r_s || a_s >= s_c + r_s) continue;
                uint64_t h1 = counter_hash_u64_pt(seed, V3_CH_BUNDLE, sig, i, ply_tag, 19);
                double d_i = t_ply * (0.68 + 0.32 * v3_u20(h0, 40));
                double n_i = n_mid + 0.5 * (t_ply - d_i) * (2.0 * v3_u20(h1, 0) - 1.0);
                double sn_s = v3_eval_2slab_q_box(
                    a_s, b_s, s_c, vs, wsa, wsb, wsc,
                    n_i - 0.5 * d_i, n_i + 0.5 * d_i, center_n,
                    vn, wna, wnb, wnc, p, use_marginal
                );
                if (fabs(sn_s) <= 1.0e-9) continue;
                double gt = v3_eval_seg_gap_frac_pt(
                    seed, V3_CH_BUNDLE, i, sig, 23 + ply_tag,
                    t_c, wta, wtb, wtc, l_seg, 0.30, p_sg, 35.0, 145.0
                );
                bnd += sn_s * (1.0 - gt);
            }
        }
    }

    double fine = 0.0;
    if (w_s_tot > 15.0 * 34.0) {
        fine = f_fine_mean * f_ply;
    } else {
        double r_s = 0.5 * w_s_tot;
        int64_t i_lo = (int64_t)floor((s_c - r_s) / 34.0) - 1;
        int64_t i_hi = (int64_t)floor((s_c + r_s) / 34.0) + 1;
        for (int64_t i = i_lo; i <= i_hi; ++i) {
            uint64_t h0 = counter_hash_u64_pt(seed, V3_CH_BUNDLE, i, ply_tag, 0, 31);
            double s_i = ((double)i + 0.5 + 0.25 * (2.0 * v3_u20(h0, 0) - 1.0)) * 34.0;
            double hw = 6.0 * (0.70 + 0.60 * v3_u20(h0, 20));
            if (s_i + hw <= s_c - r_s || s_i - hw >= s_c + r_s) continue;
            double sn_s = v3_eval_2slab_q_box(
                s_i - hw, s_i + hw, s_c, vs, wsa, wsb, wsc,
                n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
            );
            if (fabs(sn_s) <= 1.0e-9) continue;
            double gt = v3_eval_seg_gap_frac_pt(
                seed, V3_CH_BUNDLE, i, ply_tag, 37,
                t_c, wta, wtb, wtc, 650.0, 0.30, 0.45, 15.0, 65.0
            );
            fine += sn_s * (1.0 - gt);
        }
    }
    return mu_bar * keep_c * (f_mat_keep * m_par * f_ply + f_bnd_keep * (d_bnd * bnd + d_fib * fine));
}

static inline double v4_eval_renewal_seg_gap_frac_pt(
    uint64_t seed, int64_t c0, int64_t c2, int64_t ply_tag,
    double t_c, double wta, double wtb, double wtc,
    double l_seg, double p_gap, double gap_lo, double gap_span
) {
    double r_t = 0.5 * (wta + wtb + wtc);
    if (2.0 * r_t > 6.0 * l_seg) {
        double mean_g = p_gap * (gap_lo + gap_span / 2.7) / l_seg;
        return (mean_g > 1.0) ? 1.0 : mean_g;
    }
    double blk_len = 4.0 * l_seg;
    int64_t gb_lo = (int64_t)floor((t_c - r_t) / blk_len) - 1;
    int64_t gb_hi = (int64_t)floor((t_c + r_t) / blk_len) + 1;
    double gap = 0.0;
    int64_t salt_g = 201 + ply_tag;
    for (int64_t gb = gb_lo; gb <= gb_hi; ++gb) {
        double ws[4];
        uint64_t hs[4];
        double w_sum = 0.0;
        for (int k = 0; k < 4; ++k) {
            uint64_t hk = counter_hash_u64_pt(seed, V4_CH_RENEWAL_TEX, c0, gb * 4 + k, c2, salt_g);
            hs[k] = hk;
            double wk = -log(0.04 + 0.92 * v3_u20(hk, 0));
            ws[k] = wk;
            w_sum += wk;
        }
        double inv_s = 1.0 / ((w_sum > 1.0e-12) ? w_sum : 1.0e-12);
        double acc_w = 0.0;
        for (int k = 0; k < 4; ++k) {
            double ck = (acc_w + 0.5 * ws[k]) * inv_s;
            acc_w += ws[k];
            uint64_t hk = hs[k];
            if (v3_u20(hk, 20) >= p_gap) continue;
            double t_m = ((double)gb + ck) * blk_len;
            double hw = 0.5 * (gap_lo + gap_span * pow(v3_u20(hk, 40), 1.7));
            if ((t_m + hw) <= (t_c - r_t) || (t_m - hw) >= (t_c + r_t)) continue;
            gap += v3_slab_frac_1d(t_m - hw, t_m + hw, t_c, wta, wtb, wtc);
        }
    }
    return (gap > 1.0) ? 1.0 : gap;
}

static inline double v4_eval_one_ply_discrete_mu_pt(
    const ScrollParamsC *p, uint64_t seed, int is_pancake, int64_t ply_tag,
    double s_c, double t_c,
    const double vs[3], double wsa, double wsb, double wsc,
    const double vt[3], double wta, double wtb, double wtc,
    double n_lo, double n_hi, double center_n,
    const double vn[3], double wna, double wnb, double wnc,
    double f_ply, double mu_bar, int use_marginal,
    double f_mat_keep, double f_bnd_keep
) {
    (void)vt;
    if (fabs(f_ply) <= 1.0e-9 || mu_bar <= 0.0) return 0.0;
    const double inv_pitch_f = log(1.14 / 0.86) / 0.28;
    double l_seg = is_pancake ? 420.0 : 375.0;
    double p_sg = is_pancake ? 0.50 : 0.76;
    double seg_keep_v4 = 1.0 - p_sg * (22.0 + 130.0 / 2.7) / l_seg;
    const double f_fine_mean = (12.0 / 34.0) * (1.0 - 0.45 * 40.0 / 650.0);
    double p_b = is_pancake ? 165.0 : 140.0;
    double w_bnd = is_pancake ? 58.0 : 64.0;
    double f_b = (w_bnd / p_b) * inv_pitch_f * 0.84 * seg_keep_v4;
    double d_bnd = is_pancake ? 0.46 : 0.86;
    double d_fib = is_pancake ? 0.14 : 0.12;
    double l_split = is_pancake ? 180.0 : 160.0;
    double p_split = is_pancake ? 0.88 : 0.90;
    double c_split = is_pancake ? 0.32 : 0.78;
    double s_band = is_pancake ? 210.0 : 265.0;
    double gap_lo_s = is_pancake ? 22.0 : 24.0;
    double gap_sp_s = is_pancake ? 95.0 : 90.0;
    double g_mean = p_split * (gap_lo_s + gap_sp_s / 2.7) / l_split;
    double m_par = 1.0 - d_bnd * f_b + c_split * g_mean - d_fib * f_fine_mean;
    double eta_amp = is_pancake ? 0.12 : 0.18;

    double w_s_tot = wsa + wsb + wsc;
    double bnd = 0.0;
    if (w_s_tot > 8.0 * p_b) {
        bnd = f_b * f_ply;
    } else {
        double r_s = 0.5 * w_s_tot;
        int64_t s0 = (int64_t)floor(s_c / 12000.0);
        double t_ply = n_hi - n_lo;
        if (t_ply < 1.0e-6) t_ply = 1.0e-6;
        double n_mid = 0.5 * (n_lo + n_hi);
        for (int64_t sig = s0 - 1; sig <= s0 + 1; ++sig) {
            double s_lo_st = v3_strip_bound_pt(seed, ply_tag, sig);
            double s_hi_st = v3_strip_bound_pt(seed, ply_tag, sig + 1);
            if (s_hi_st <= s_c - r_s || s_lo_st >= s_c + r_s) continue;
            uint64_t h_st = counter_hash_u64_pt(seed, V3_CH_BUNDLE, sig, ply_tag, 0, 13);
            double p_sig = p_b * (1.0 + 0.14 * (2.0 * v3_u20(h_st, 0) - 1.0));
            double phase = v3_u20(h_st, 20) * p_sig;
            double s_min = ((s_lo_st > s_c - r_s) ? s_lo_st : (s_c - r_s)) - p_sig;
            double s_max = ((s_hi_st < s_c + r_s) ? s_hi_st : (s_c + r_s)) + p_sig;
            double blk_len = 8.0 * p_sig;
            int64_t blk_lo = (int64_t)floor((s_min - phase) / blk_len);
            int64_t blk_hi = (int64_t)floor((s_max - phase) / blk_len);
            for (int64_t blk = blk_lo; blk <= blk_hi; ++blk) {
                double w_arr[8];
                double w_sum = 0.0;
                for (int k = 0; k < 8; ++k) {
                    uint64_t hr = counter_hash_u64_pt(
                        seed, V4_CH_RENEWAL_TEX, sig, blk * 8 + k, ply_tag, 101
                    );
                    double g2 = -log(0.05 + 0.90 * v3_u20(hr, 0))
                              - log(0.05 + 0.90 * v3_u20(hr, 20));
                    double wk = is_pancake ? (0.30 + 0.35 * g2) : g2;
                    w_arr[k] = wk;
                    w_sum += wk;
                }
                double inv_s = 1.0 / ((w_sum > 1.0e-12) ? w_sum : 1.0e-12);
                double acc_w = 0.0;
                for (int k = 0; k < 8; ++k) {
                    double ck = (acc_w + 0.5 * w_arr[k]) * inv_s;
                    acc_w += w_arr[k];
                    int64_t i_idx = blk * 8 + k;
                    uint64_t h0 = counter_hash_u64_pt(seed, V3_CH_BUNDLE, sig, i_idx, ply_tag, 17);
                    uint64_t h1 = counter_hash_u64_pt(seed, V3_CH_BUNDLE, sig, i_idx, ply_tag, 19);
                    double w_len = 520.0 + 780.0 * v3_u20(h1, 20);
                    int64_t kw = (int64_t)floor(t_c / w_len);
                    double fw = t_c / w_len - (double)kw;
                    double ew0 = 2.0 * v3_u20(counter_hash_u64_pt(seed, V3_CH_BUNDLE, sig, i_idx, kw, 29 + ply_tag), 0) - 1.0;
                    double ew1 = 2.0 * v3_u20(counter_hash_u64_pt(seed, V3_CH_BUNDLE, sig, i_idx, kw + 1, 29 + ply_tag), 0) - 1.0;
                    double eta = eta_amp * p_sig * (ew0 + fw * (ew1 - ew0));
                    double s_i = phase + ((double)blk + ck) * blk_len + eta;
                    double w_i = w_bnd * (0.65 + 0.70 * v3_u20(h0, 20));
                    double a_s = s_i - 0.5 * w_i;
                    double b_s = s_i + 0.5 * w_i;
                    if (a_s < s_lo_st) a_s = s_lo_st;
                    if (b_s > s_hi_st) b_s = s_hi_st;
                    if (b_s <= a_s || b_s <= s_c - r_s || a_s >= s_c + r_s) continue;
                    double d_i = t_ply * (0.68 + 0.32 * v3_u20(h0, 40));
                    double n_i = n_mid + 0.5 * (t_ply - d_i) * (2.0 * v3_u20(h1, 0) - 1.0);
                    double sn_s = v3_eval_2slab_q_box(
                        a_s, b_s, s_c, vs, wsa, wsb, wsc,
                        n_i - 0.5 * d_i, n_i + 0.5 * d_i, center_n,
                        vn, wna, wnb, wnc, p, use_marginal
                    );
                    if (fabs(sn_s) <= 1.0e-9) continue;
                    double gt = v4_eval_renewal_seg_gap_frac_pt(
                        seed, i_idx, sig, ply_tag, t_c, wta, wtb, wtc, l_seg, p_sg, 22.0, 130.0
                    );
                    bnd += sn_s * (1.0 - gt);
                }
            }
        }
    }

    double split_occ = 0.0;
    if (w_s_tot > 8.0 * s_band) {
        split_occ = g_mean * f_ply;
    } else {
        double r_s = 0.5 * w_s_tot;
        double blk_len = 8.0 * s_band;
        int64_t blk_lo = (int64_t)floor((s_c - r_s) / blk_len);
        int64_t blk_hi = (int64_t)floor((s_c + r_s) / blk_len);
        for (int64_t blk = blk_lo; blk <= blk_hi; ++blk) {
            double w_arr[8];
            double w_sum = 0.0;
            for (int k = 0; k < 8; ++k) {
                uint64_t hr = counter_hash_u64_pt(
                    seed, V4_CH_RENEWAL_TEX, 97, blk * 8 + k, ply_tag, 301
                );
                double wk = -log(0.05 + 0.90 * v3_u20(hr, 0))
                          - log(0.05 + 0.90 * v3_u20(hr, 20));
                w_arr[k] = wk;
                w_sum += wk;
            }
            double inv_s = 1.0 / ((w_sum > 1.0e-12) ? w_sum : 1.0e-12);
            double acc_w = 0.0;
            for (int k = 0; k < 8; ++k) {
                double a_b = ((double)blk + acc_w * inv_s) * blk_len;
                acc_w += w_arr[k];
                double b_b = ((double)blk + acc_w * inv_s) * blk_len;
                if (b_b <= s_c - r_s || a_b >= s_c + r_s) continue;
                double sn_b = v3_eval_2slab_q_box(
                    a_b, b_b, s_c, vs, wsa, wsb, wsc,
                    n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
                );
                if (fabs(sn_b) <= 1.0e-9) continue;
                double gt_b = v4_eval_renewal_seg_gap_frac_pt(
                    seed, blk * 8 + k, 97, ply_tag + 4, t_c, wta, wtb, wtc,
                    l_split, p_split, gap_lo_s, gap_sp_s
                );
                split_occ += sn_b * gt_b;
            }
        }
    }

    double fine = 0.0;
    if (w_s_tot > 15.0 * 34.0) {
        fine = f_fine_mean * f_ply;
    } else {
        double r_s = 0.5 * w_s_tot;
        int64_t i_lo = (int64_t)floor((s_c - r_s) / 34.0) - 1;
        int64_t i_hi = (int64_t)floor((s_c + r_s) / 34.0) + 1;
        for (int64_t i = i_lo; i <= i_hi; ++i) {
            uint64_t h0 = counter_hash_u64_pt(seed, V3_CH_BUNDLE, i, ply_tag, 0, 31);
            double s_i = ((double)i + 0.5 + 0.25 * (2.0 * v3_u20(h0, 0) - 1.0)) * 34.0;
            double hw = 6.0 * (0.70 + 0.60 * v3_u20(h0, 20));
            if (s_i + hw <= s_c - r_s || s_i - hw >= s_c + r_s) continue;
            double sn_s = v3_eval_2slab_q_box(
                s_i - hw, s_i + hw, s_c, vs, wsa, wsb, wsc,
                n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
            );
            if (fabs(sn_s) <= 1.0e-9) continue;
            double gt = v3_eval_seg_gap_frac_pt(
                seed, V3_CH_BUNDLE, i, ply_tag, 37,
                t_c, wta, wtb, wtc, 650.0, 0.30, 0.45, 15.0, 65.0
            );
            fine += sn_s * (1.0 - gt);
        }
    }
    return mu_bar * (
        f_mat_keep * (m_par * f_ply - c_split * split_occ)
        + f_bnd_keep * (d_bnd * bnd + d_fib * fine)
    );
}

static inline double v5_eval_pith_pores_pt(
    const ScrollParamsC *p, uint64_t seed, int64_t ply_tag,
    double s_c, double t_c,
    const double vs[3], double wsa, double wsb, double wsc,
    const double vt[3], double wta, double wtb, double wtc,
    double n_lo, double n_hi, double center_n,
    const double vn[3], double wna, double wnb, double wnc,
    double f_ply, int use_marginal, double f_pore_mean
) {
    const double p_cell = 148.0;
    double w_s_tot = wsa + wsb + wsc;
    double w_t_tot = wta + wtb + wtc;
    if (w_s_tot > 18.0 * p_cell || w_t_tot > 18.0 * p_cell) {
        return f_pore_mean * f_ply;
    }
    double r_s = 0.5 * w_s_tot;
    double r_t = 0.5 * w_t_tot;
    int64_t i_lo = (int64_t)floor((s_c - r_s) / p_cell);
    int64_t i_hi = (int64_t)floor((s_c + r_s) / p_cell);
    int64_t j_lo = (int64_t)floor((t_c - r_t) / p_cell);
    int64_t j_hi = (int64_t)floor((t_c + r_t) / p_cell);
    double acc = 0.0;
    for (int64_t i = i_lo; i <= i_hi; ++i) {
        for (int64_t j = j_lo; j <= j_hi; ++j) {
            uint64_t h0 = counter_hash_u64_pt(seed, V4_CH_RENEWAL_TEX, i, j, ply_tag, 317);
            if (v3_u20(h0, 0) >= 0.68) continue;
            double sc_p = ((double)i + 0.5 + 0.29 * (2.0 * v3_u20(h0, 20) - 1.0)) * p_cell;
            double tc_p = ((double)j + 0.5 + 0.29 * (2.0 * v3_u20(h0, 40) - 1.0)) * p_cell;
            uint64_t h1 = counter_hash_u64_pt(seed, V4_CH_RENEWAL_TEX, i, j, ply_tag, 319);
            double hs_p = 18.0 + 26.0 * v3_u20(h1, 0);
            double ht_p = 18.0 + 26.0 * v3_u20(h1, 20);
            if ((tc_p + ht_p) <= (t_c - r_t) || (tc_p - ht_p) >= (t_c + r_t)) continue;
            if ((sc_p + hs_p) <= (s_c - r_s) || (sc_p - hs_p) >= (s_c + r_s)) continue;
            acc += v5_eval_3slab_q_box(
                sc_p - hs_p, sc_p + hs_p, s_c, vs, wsa, wsb, wsc,
                tc_p - ht_p, tc_p + ht_p, t_c, vt, wta, wtb, wtc,
                n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
            );
        }
    }
    return acc;
}

static inline double v5_eval_one_ply_discrete_mu_pt(
    const ScrollParamsC *p, uint64_t seed, int is_pancake, int64_t ply_tag,
    double s_c, double t_c,
    const double vs[3], double wsa, double wsb, double wsc,
    const double vt[3], double wta, double wtb, double wtc,
    double n_lo, double n_hi, double center_n,
    const double vn[3], double wna, double wnb, double wnc,
    double f_ply, double mu_bar, int use_marginal,
    double f_mat_keep, double f_bnd_keep, double u_bend
) {
    if (fabs(f_ply) <= 1.0e-9 || mu_bar <= 0.0) return 0.0;
    double p_b = is_pancake ? 156.0 : 152.0;
    double w_bnd = 56.0;
    double l_seg = is_pancake ? 360.0 : 340.0;
    double p_sg = is_pancake ? 0.64 : 0.66;
    double seg_keep_v5 = 1.0 - p_sg * (32.0 + 110.0 / 2.7) / l_seg;
    const double f_fine_mean = (12.0 / 34.0) * (1.0 - 0.45 * 40.0 / 650.0);
    double f_b = (w_bnd / p_b) * 0.84 * seg_keep_v5;
    double d_bnd = is_pancake ? ((ply_tag == 1) ? (0.64 * 0.72) : 0.64) : 0.56;
    double d_fib = 0.22;
    double c_pore = is_pancake ? 0.92 : 0.78;
    double l_split = is_pancake ? 210.0 : 195.0;
    double p_split = is_pancake ? 0.84 : 0.85;
    double c_split = is_pancake ? 0.44 : 0.54;
    double s_band = is_pancake ? 235.0 : 230.0;
    double gap_lo_s = is_pancake ? 22.0 : 25.0;
    double gap_sp_s = is_pancake ? 105.0 : 110.0;
    double g_mean = p_split * (gap_lo_s + gap_sp_s / 2.7) / l_split;
    const double f_pore_mean = 0.68 * (62.0 / 148.0) * (62.0 / 148.0);
    double m_par = 1.0 - d_bnd * f_b - d_fib * f_fine_mean + c_pore * f_pore_mean + c_split * g_mean;
    double fray_boost = is_pancake ? 0.35 : 0.28;
    double d_bnd_eff = d_bnd + (1.0 - f_mat_keep) * fray_boost;
    double eta_amp = (is_pancake ? 0.14 : 0.16) + 0.18 * (1.0 - f_mat_keep);

    double w_s_tot = wsa + wsb + wsc;
    double bnd = 0.0;
    if (w_s_tot > 24.0 * p_b) {
        bnd = f_b * f_ply;
    } else {
        double r_s = 0.5 * w_s_tot;
        double t_ply = n_hi - n_lo;
        if (t_ply < 1.0e-6) t_ply = 1.0e-6;
        double n_mid = 0.5 * (n_lo + n_hi);
        uint64_t h_st = counter_hash_u64_pt(seed, V3_CH_BUNDLE, 0, ply_tag, 0, 13);
        double phase = v3_u20(h_st, 20) * p_b;
        double s_min = (s_c - r_s) - 2.4 * p_b;
        double s_max = (s_c + r_s) + 2.4 * p_b;
        double blk_len = 8.0 * p_b;
        int64_t blk_lo = (int64_t)floor((s_min - phase) / blk_len);
        int64_t blk_hi = (int64_t)floor((s_max - phase) / blk_len);
        for (int64_t blk = blk_lo; blk <= blk_hi; ++blk) {
            double w_arr[8];
            double w_sum = 0.0;
            for (int k = 0; k < 8; ++k) {
                uint64_t hr = counter_hash_u64_pt(
                    seed, V4_CH_RENEWAL_TEX, 0, blk * 8 + k, ply_tag, 101
                );
                double g2 = -log(0.05 + 0.90 * v3_u20(hr, 0))
                          - log(0.05 + 0.90 * v3_u20(hr, 20));
                double wk = 0.14 + g2;
                w_arr[k] = wk;
                w_sum += wk;
            }
            double inv_s = 1.0 / ((w_sum > 1.0e-12) ? w_sum : 1.0e-12);
            double acc_w = 0.0;
            for (int k = 0; k < 8; ++k) {
                double ck = (acc_w + 0.5 * w_arr[k]) * inv_s;
                acc_w += w_arr[k];
                int64_t i_idx = blk * 8 + k;
                uint64_t h0 = counter_hash_u64_pt(seed, V3_CH_BUNDLE, 0, i_idx, ply_tag, 17);
                uint64_t h1 = counter_hash_u64_pt(seed, V3_CH_BUNDLE, 0, i_idx, ply_tag, 19);
                double w_len = 920.0 + 720.0 * v3_u20(h1, 20);
                int64_t kw = (int64_t)floor(t_c / w_len);
                double fw = t_c / w_len - (double)kw;
                double ew0 = 2.0 * v3_u20(counter_hash_u64_pt(seed, V3_CH_BUNDLE, 0, i_idx, kw, 29 + ply_tag), 0) - 1.0;
                double ew1 = 2.0 * v3_u20(counter_hash_u64_pt(seed, V3_CH_BUNDLE, 0, i_idx, kw + 1, 29 + ply_tag), 0) - 1.0;
                double eta = eta_amp * p_b * (ew0 + fw * (ew1 - ew0));
                int64_t kw2 = (int64_t)floor(t_c / 4200.0);
                double fw2 = t_c / 4200.0 - (double)kw2;
                double e20 = 2.0 * v3_u20(counter_hash_u64_pt(seed, V3_CH_BUNDLE, 1, i_idx, kw2, 41 + ply_tag), 0) - 1.0;
                double e21 = 2.0 * v3_u20(counter_hash_u64_pt(seed, V3_CH_BUNDLE, 1, i_idx, kw2 + 1, 41 + ply_tag), 0) - 1.0;
                double eta2 = 0.65 * p_b * (e20 + fw2 * (e21 - e20));
                double s_i = phase + ((double)blk + ck) * blk_len + eta + eta2;
                double w_scale = is_pancake
                    ? (0.45 + 1.10 * v3_u20(h0, 20))
                    : (0.55 + 0.90 * v3_u20(h0, 20));
                double w_i = w_bnd * w_scale;
                double a_s = s_i - 0.5 * w_i;
                double b_s = s_i + 0.5 * w_i;
                if (b_s <= s_c - r_s || a_s >= s_c + r_s) continue;
                double d_i = t_ply * (0.68 + 0.32 * v3_u20(h0, 40));
                double n_i = n_mid + 0.5 * (t_ply - d_i) * (2.0 * v3_u20(h1, 0) - 1.0);
                double sn_s = v3_eval_2slab_q_box(
                    a_s, b_s, s_c, vs, wsa, wsb, wsc,
                    n_i - 0.5 * d_i, n_i + 0.5 * d_i, center_n,
                    vn, wna, wnb, wnc, p, use_marginal
                );
                if (fabs(sn_s) <= 1.0e-9) continue;
                double gt = v4_eval_renewal_seg_gap_frac_pt(
                    seed, i_idx, 0, ply_tag, t_c, wta, wtb, wtc, l_seg, p_sg, 32.0, 110.0
                );
                double amp_k = 0.78 + 0.44 * v3_u20(h1, 40);
                bnd += amp_k * sn_s * (1.0 - gt);
            }
        }
    }

    double fine = 0.0;
    if (w_s_tot > 48.0 * 34.0) {
        fine = f_fine_mean * f_ply;
    } else {
        double r_s = 0.5 * w_s_tot;
        int64_t i_lo = (int64_t)floor((s_c - r_s) / 34.0) - 1;
        int64_t i_hi = (int64_t)floor((s_c + r_s) / 34.0) + 1;
        for (int64_t i = i_lo; i <= i_hi; ++i) {
            uint64_t h0 = counter_hash_u64_pt(seed, V3_CH_BUNDLE, i, ply_tag, 0, 31);
            double s_i = ((double)i + 0.5 + 0.25 * (2.0 * v3_u20(h0, 0) - 1.0)) * 34.0;
            double hw = 6.0 * (0.70 + 0.60 * v3_u20(h0, 20));
            if (s_i + hw <= s_c - r_s || s_i - hw >= s_c + r_s) continue;
            double sn_s = v3_eval_2slab_q_box(
                s_i - hw, s_i + hw, s_c, vs, wsa, wsb, wsc,
                n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
            );
            if (fabs(sn_s) <= 1.0e-9) continue;
            double gt = v3_eval_seg_gap_frac_pt(
                seed, V3_CH_BUNDLE, i, ply_tag, 37,
                t_c, wta, wtb, wtc, 650.0, 0.30, 0.45, 15.0, 65.0
            );
            fine += sn_s * (1.0 - gt);
        }
    }
    double split_occ = 0.0;
    if (w_s_tot > 8.0 * s_band) {
        split_occ = g_mean * f_ply;
    } else {
        double r_s = 0.5 * w_s_tot;
        double blk_len = 8.0 * s_band;
        int64_t blk_lo = (int64_t)floor((s_c - r_s) / blk_len);
        int64_t blk_hi = (int64_t)floor((s_c + r_s) / blk_len);
        for (int64_t blk = blk_lo; blk <= blk_hi; ++blk) {
            double w_arr[8];
            double w_sum = 0.0;
            for (int k = 0; k < 8; ++k) {
                uint64_t hr = counter_hash_u64_pt(
                    seed, V4_CH_RENEWAL_TEX, 97, blk * 8 + k, ply_tag, 301
                );
                double wk = -log(0.05 + 0.90 * v3_u20(hr, 0))
                          - log(0.05 + 0.90 * v3_u20(hr, 20));
                w_arr[k] = wk;
                w_sum += wk;
            }
            double inv_s = 1.0 / ((w_sum > 1.0e-12) ? w_sum : 1.0e-12);
            double acc_w = 0.0;
            for (int k = 0; k < 8; ++k) {
                double a_b = ((double)blk + acc_w * inv_s) * blk_len;
                acc_w += w_arr[k];
                double b_b = ((double)blk + acc_w * inv_s) * blk_len;
                if (b_b <= s_c - r_s || a_b >= s_c + r_s) continue;
                double sn_b = v3_eval_2slab_q_box(
                    a_b, b_b, s_c, vs, wsa, wsb, wsc,
                    n_lo, n_hi, center_n, vn, wna, wnb, wnc, p, use_marginal
                );
                if (fabs(sn_b) <= 1.0e-9) continue;
                double gt_b = v4_eval_renewal_seg_gap_frac_pt(
                    seed, blk * 8 + k, 97, ply_tag + 4, t_c, wta, wtb, wtc,
                    l_split, p_split, gap_lo_s, gap_sp_s
                );
                split_occ += sn_b * gt_b;
            }
        }
    }

    double pith_occ = v5_eval_pith_pores_pt(
        p, seed, ply_tag, s_c, t_c, vs, wsa, wsb, wsc, vt, wta, wtb, wtc,
        n_lo, n_hi, center_n, vn, wna, wnb, wnc, f_ply, use_marginal, f_pore_mean
    );
    double t_ply_s = n_hi - n_lo;
    if (t_ply_s < 1.0e-6) t_ply_s = 1.0e-6;
    double st_s = 1.0;
    if (is_pancake && t_ply_s > 78.0) {
        st_s = 78.0 / t_ply_s;
        if (st_s < 0.45) st_s = 0.45;
    }
    if (is_pancake && u_bend > 0.0) {
        st_s *= (1.0 - 0.12 * u_bend);
    }
    double m_par_eff = 1.0 + st_s * (m_par - 1.0);
    return mu_bar * (
        f_mat_keep * (m_par_eff * f_ply - (c_pore * st_s) * pith_occ - (c_split * st_s) * split_occ)
        + f_bnd_keep * ((d_bnd_eff * st_s) * bnd + (d_fib * st_s) * fine)
    );
}

static inline void v3_ply_twist_sincos_pt(
    uint64_t seed, double *cr, double *sr, double *cv, double *sv
) {
    uint64_t h = counter_hash_u64_pt(seed, V3_CH_BUNDLE, 0, 0, 0, 901);
    double dr = (2.0 * v3_u20(h, 0) - 1.0) * (5.5 * M_PI / 180.0);
    double dv = dr + (2.0 * v3_u20(h, 20) - 1.0) * (4.5 * M_PI / 180.0);
    *cr = cos(dr);
    *sr = sin(dr);
    *cv = cos(dv);
    *sv = sin(dv);
}

static inline int v3_invert_3x3(
    const double r0[3], const double r1[3], const double r2[3], double inv[3][3]
) {
    double c00 = r1[1] * r2[2] - r1[2] * r2[1];
    double c01 = -(r1[0] * r2[2] - r1[2] * r2[0]);
    double c02 = r1[0] * r2[1] - r1[1] * r2[0];
    double det = r0[0] * c00 + r0[1] * c01 + r0[2] * c02;
    if (fabs(det) < 1.0e-12) return 0;
    double inv_d = 1.0 / det;
    double c10 = -(r0[1] * r2[2] - r0[2] * r2[1]);
    double c11 = r0[0] * r2[2] - r0[2] * r2[0];
    double c12 = -(r0[0] * r2[1] - r0[1] * r2[0]);
    double c20 = r0[1] * r1[2] - r0[2] * r1[1];
    double c21 = -(r0[0] * r1[2] - r0[2] * r1[0]);
    double c22 = r0[0] * r1[1] - r0[1] * r1[0];
    inv[0][0] = c00 * inv_d; inv[0][1] = c10 * inv_d; inv[0][2] = c20 * inv_d;
    inv[1][0] = c01 * inv_d; inv[1][1] = c11 * inv_d; inv[1][2] = c21 * inv_d;
    inv[2][0] = c02 * inv_d; inv[2][1] = c12 * inv_d; inv[2][2] = c22 * inv_d;
    return 1;
}

static inline double v3_segment_unit_cube_chord_len(
    const double dp0[3], const double dp1[3], double hx, double hy, double hz
) {
    double hs[3] = {hx, hy, hz};
    double t_in = 0.0, t_out = 1.0;
    for (int d = 0; d < 3; ++d) {
        double q0 = dp0[d] / hs[d];
        double dq = (dp1[d] - dp0[d]) / hs[d];
        if (fabs(dq) < 1.0e-12) {
            if (fabs(q0) > 0.5) return 0.0;
        } else {
            double ta = (-0.5 - q0) / dq;
            double tb = (0.5 - q0) / dq;
            if (ta > tb) { double tmp = ta; ta = tb; tb = tmp; }
            if (ta > t_in) t_in = ta;
            if (tb < t_out) t_out = tb;
            if (t_out <= t_in) return 0.0;
        }
    }
    double dx = dp1[0] - dp0[0], dy = dp1[1] - dp0[1], dz = dp1[2] - dp0[2];
    return sqrt(dx * dx + dy * dy + dz * dz) * (t_out - t_in);
}

static inline double v3_eval_gap_fibers_mu_pt(
    uint64_t seed, int is_pancake, double u_c, double v_c, double n_local, double w_air,
    double mu_bar, const double j_inv[3][3], double hx, double hy, double hz, int64_t salt_gap
) {
    if (w_air <= 8.0 || mu_bar <= 0.0) return 0.0;
    double w_ratio = w_air / 150.0;
    if (w_ratio < 0.0) w_ratio = 0.0; else if (w_ratio > 1.0) w_ratio = 1.0;
    double prob = 0.28 + 0.55 * w_ratio;
    if (is_pancake) prob *= 0.60;
    int64_t iu0 = (int64_t)floor(u_c / 450.0);
    int64_t iv0 = (int64_t)floor(v_c / 450.0);
    double h_min = hx;
    if (hy < h_min) h_min = hy;
    if (hz < h_min) h_min = hz;
    double inv_vol = 1.0 / (hx * hy * hz);
    double occ_sum = 0.0;
    for (int64_t di = -1; di <= 1; ++di) {
        int64_t iu = iu0 + di;
        for (int64_t dj = -1; dj <= 1; ++dj) {
            int64_t iv = iv0 + dj;
            uint64_t h0 = counter_hash_u64_pt(seed, V3_CH_GAP_FIBER, iu, iv, salt_gap, 51);
            if (v3_u20(h0, 0) >= prob) continue;
            uint64_t h1 = counter_hash_u64_pt(seed, V3_CH_GAP_FIBER, iu, iv, salt_gap, 52);
            uint64_t h2 = counter_hash_u64_pt(seed, V3_CH_GAP_FIBER, iu, iv, salt_gap, 53);
            uint64_t h3 = counter_hash_u64_pt(seed, V3_CH_GAP_FIBER, iu, iv, salt_gap, 54);
            double uc_f = ((double)iu + 0.5 + 0.22 * (2.0 * v3_u20(h0, 20) - 1.0)) * 450.0;
            double vc_f = ((double)iv + 0.5 + 0.22 * (2.0 * v3_u20(h0, 40) - 1.0)) * 450.0;
            double hlen = 0.5 * (150.0 + 490.0 * v3_u20(h1, 0));
            double ang = TWO_PI * v3_u20(h1, 20);
            double du_f = hlen * cos(ang);
            double dv_f = hlen * sin(ang);
            double r_f = (v3_u20(h1, 40) < 0.70)
                ? (5.0 + 9.0 * v3_u20(h2, 0))
                : (14.0 + 4.0 * v3_u20(h2, 0));
            double n0, n1;
            if (v3_u20(h2, 20) < 0.30) {
                n0 = 0.0; n1 = w_air;
            } else {
                n0 = w_air * v3_u20(h2, 40);
                n1 = w_air * v3_u20(h3, 0);
            }
            double dq0[3] = {uc_f - du_f - u_c, vc_f - dv_f - v_c, n0 - n_local};
            double dq1[3] = {uc_f + du_f - u_c, vc_f + dv_f - v_c, n1 - n_local};
            double dp0[3], dp1[3];
            for (int r = 0; r < 3; ++r) {
                dp0[r] = j_inv[r][0]*dq0[0] + j_inv[r][1]*dq0[1] + j_inv[r][2]*dq0[2];
                dp1[r] = j_inv[r][0]*dq1[0] + j_inv[r][1]*dq1[1] + j_inv[r][2]*dq1[2];
            }
            double l_ch = v3_segment_unit_cube_chord_len(dp0, dp1, hx, hy, hz);
            double t_thin = (M_PI * r_f * r_f * l_ch) * inv_vol;
            if (t_thin > 1.0) t_thin = 1.0;
            double blend = (2.0 * r_f / h_min) - 1.0;
            if (blend <= 0.0) {
                occ_sum += t_thin;
            } else {
                if (blend > 1.0) blend = 1.0;
                double dx = dp1[0] - dp0[0], dy = dp1[1] - dp0[1], dz = dp1[2] - dp0[2];
                double d2 = dx*dx + dy*dy + dz*dz;
                double u_p = -(dp0[0]*dx + dp0[1]*dy + dp0[2]*dz) / ((d2 > 1.0e-12) ? d2 : 1.0e-12);
                if (u_p < 0.0) u_p = 0.0; else if (u_p > 1.0) u_p = 1.0;
                double px = dp0[0] + u_p * dx, py = dp0[1] + u_p * dy, pz = dp0[2] + u_p * dz;
                double dist = sqrt(px*px + py*py + pz*pz);
                double t_thick = (r_f - dist) / h_min + 0.5;
                if (t_thick < 0.0) t_thick = 0.0; else if (t_thick > 1.0) t_thick = 1.0;
                occ_sum += (1.0 - blend) * t_thin + blend * t_thick;
            }
        }
    }
    if (occ_sum > 1.0) occ_sum = 1.0;
    const double inv_pitch_f = log(1.14 / 0.86) / 0.28;
    double l_seg = is_pancake ? 820.0 : 720.0;
    double p_sg = is_pancake ? 0.60 : 0.66;
    double seg_keep_mean = 1.0 - p_sg * (0.5 * (35.0 + 145.0)) / l_seg;
    const double f_fine_mean = (12.0 / 34.0) * (1.0 - 0.45 * 40.0 / 650.0);
    double p_b = is_pancake ? 172.0 : 185.0;
    double w_bnd = is_pancake ? 60.0 : 64.0;
    double f_b = (w_bnd / p_b) * inv_pitch_f * 0.84 * seg_keep_mean;
    double d_bnd = is_pancake ? 0.86 : 0.63;
    double d_fib = is_pancake ? 0.20 : 0.16;
    double m_par = 1.0 - d_bnd * f_b - d_fib * f_fine_mean;
    return occ_sum * mu_bar * (m_par + d_bnd);
}

static inline double v5_eval_cavity_wisps_mu_pt(
    uint64_t seed, double u_c, double v_c, double n_local, double w_air,
    double mu_bar, const double gu[3], const double gv[3], const double nh[3],
    double hx, double hy, double hz, int64_t salt_gap
) {
    if (w_air <= 36.0 || mu_bar <= 0.0) return 0.0;
    const double prob = 0.74;
    int64_t iu0 = (int64_t)floor(u_c / 380.0);
    int64_t iv0 = (int64_t)floor(v_c / 380.0);
    double occ_sum = 0.0;
    double mu_acc = 0.0;
    for (uint32_t ly = 0; ly < 2; ++ly) {
        uint32_t ch = 647U + ly;
        for (int64_t di = -1; di <= 1; ++di) {
            int64_t iu = iu0 + di;
            for (int64_t dj = -1; dj <= 1; ++dj) {
                int64_t iv = iv0 + dj;
                uint64_t h0 = counter_hash_u64_pt(seed, ch, iu, iv, salt_gap, 1);
                if (v3_u20(h0, 0) >= prob) continue;
                uint64_t h3 = counter_hash_u64_pt(seed, ch, iu, iv, salt_gap, 4);
                double w_fade = (w_air - 36.0 - 55.0 * v3_u20(h3, 40)) / 52.0;
                if (w_fade <= 1.0e-9) continue;
                if (w_fade > 1.0) w_fade = 1.0;
                double uc_r = ((double)iu + 0.5 + 0.34 * (2.0 * v3_u20(h0, 20) - 1.0)) * 380.0;
                double vc_r = ((double)iv + 0.5 + 0.34 * (2.0 * v3_u20(h0, 40) - 1.0)) * 380.0;
                uint64_t h1 = counter_hash_u64_pt(seed, ch, iu, iv, salt_gap, 2);
                double lu = 110.0 + 125.0 * v3_u20(h1, 0);
                double lv = 140.0 + 145.0 * v3_u20(h1, 20);
                double ang = (2.0 * v3_u20(h1, 40) - 1.0) * 1.15;
                double ca = cos(ang), sa = sin(ang);
                double du =  ca * (u_c - uc_r) + sa * (v_c - vc_r);
                double dv = -sa * (u_c - uc_r) + ca * (v_c - vc_r);
                if (fabs(du) > lu + 220.0 || fabs(dv) > lv + 220.0) continue;
                double uux = ca * gu[0] + sa * gv[0];
                double uuy = ca * gu[1] + sa * gv[1];
                double uuz = ca * gu[2] + sa * gv[2];
                double wua, wub, wuc;
                sort3_desc(hx * uux, hy * uuy, hz * uuz, &wua, &wub, &wuc);
                double mu_u = v3_slab_frac_1d(-lu, lu, du, wua, wub, wuc);
                if (mu_u <= 1.0e-9) continue;
                double vvx = -sa * gu[0] + ca * gv[0];
                double vvy = -sa * gu[1] + ca * gv[1];
                double vvz = -sa * gu[2] + ca * gv[2];
                double wva, wvb, wvc;
                sort3_desc(hx * vvx, hy * vvy, hz * vvz, &wva, &wvb, &wvc);
                double mu_v = v3_slab_frac_1d(-lv, lv, dv, wva, wvb, wvc);
                if (mu_v <= 1.0e-9) continue;
                uint64_t h2 = counter_hash_u64_pt(seed, ch, iu, iv, salt_gap, 3);
                double sgn_u = (((h2 >> 60) & 1ULL) != 0ULL) ? -1.0 : 1.0;
                double n_mid = (0.30 + 0.40 * v3_u20(h2, 0)) * w_air;
                double half_u = sgn_u * (0.28 + 0.20 * v3_u20(h2, 20)) * w_air;
                double half_v = (2.0 * v3_u20(h2, 40) - 1.0) * 0.24 * w_air;
                double dn_du = half_u / lu;
                double dn_dv = half_v / lv;
                double n_arc = n_mid + dn_du * du + dn_dv * dv;
                double ht_w = 8.5 + 8.0 * v3_u20(h3, 0);
                double amp_w = 0.80 + 0.34 * v3_u20(h3, 20);
                double d_w = n_local - n_arc;
                double ku = -dn_du * ca + dn_dv * sa;
                double kv = -dn_du * sa - dn_dv * ca;
                double wx = ku * gu[0] + kv * gv[0] + nh[0];
                double wy = ku * gu[1] + kv * gv[1] + nh[1];
                double wz = ku * gu[2] + kv * gv[2] + nh[2];
                double wn_norm = sqrt(wx * wx + wy * wy + wz * wz);
                double inv_n = 1.0 / ((wn_norm > 1.0e-12) ? wn_norm : 1.0e-12);
                double d_perp = d_w * inv_n;
                double wa, wb, wc;
                sort3_desc(hx * wx * inv_n, hy * wy * inv_n, hz * wz * inv_n, &wa, &wb, &wc);
                double occ_n = v3_slab_frac_1d(-ht_w, ht_w, d_perp, wa, wb, wc);
                if (occ_n <= 1.0e-9) continue;
                double occ_i = occ_n * mu_u * mu_v * w_fade;
                if (occ_i > 1.0e-9) {
                    double rem = 1.0 - occ_sum;
                    if (rem < 0.0) rem = 0.0;
                    double add = (occ_i < rem) ? occ_i : rem;
                    occ_sum += add;
                    mu_acc += add * amp_w;
                }
            }
        }
    }
    return mu_acc * mu_bar * 0.94;
}

#endif /* VESUVIUS_SCROLL_TEXTURE_H */
