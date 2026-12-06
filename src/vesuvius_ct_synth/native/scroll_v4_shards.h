/*
 * V4 Shattered-Slab O(1) Geometry, Intact Chain, Ring-Free Folds, & Closing Mask (C99).
 *
 * Bit-for-bit mirror of:
 *   - scroll/v4_spec.py (SplitMix64 2D/3D smoothstep noise)
 *   - scroll/intact.py (clean O7..O1 intact inverse with Dual3 gradients)
 *   - scroll/v4_fracture.py & scroll/v4_collapse.py (4-kind faces & 0-Newton fold inverse)
 *   - scroll/v4_eval.py (bucket classify, cell/aperture verification, closing mask e(x))
 *
 * Included inside scroll_eval.c after ScrollParamsC, Dual3, and basic helpers.
 */

#ifndef VESUVIUS_SCROLL_V4_SHARDS_H
#define VESUVIUS_SCROLL_V4_SHARDS_H

#define V4_FACE_PLANE 0
#define V4_FACE_AXIAL 1
#define V4_FACE_DELAM 2
#define V4_FACE_TRANS 3

#define V4_VOID_NONE 0
#define V4_VOID_EXTERIOR 1
#define V4_VOID_CAVERN 2
#define V4_VOID_WEDGE 3
#define V4_VOID_CRACK 4
#define V4_VOID_CORE_BED 5

#define V4_FOLD_NONE 0
#define V4_FOLD_CHEVRON 1
#define V4_FOLD_KINK 2
#define V4_FOLD_HOOK 3

#define V4_CH_DAMAGE 616
#define V4_CH_FACE_ROUGH 617
#define V4_CH_APERTURE 618
#define V4_CH_MASK_NOISE 619
#define V4_CH_FRAY 620
#define V4_CH_WISP 621
#define V4_CH_RENEWAL 622

#define V4_COS_110 (-0.13917310096006544)
#define V4_FAR_DIST_UM 10000.0
#define V4_ROUGH_W_MACRO 1.75
#define V4_ROUGH_MACRO_CELL 3.2
#define V4_ROUGH_W1 0.6155722066724582 /* 2^(-0.7) */
#define V4_ROUGH_W2 0.3789291416275996 /* 2^(-1.4) */
#define V4_INV_2P53 (1.0 / 9007199254740992.0)

/* === SplitMix64 2D/3D smoothstep value noise (bit-identical to v4_spec.py) === */

static inline double v4_hash_u01_centered(
    uint64_t seed, int32_t channel, int64_t c0, int64_t c1, int64_t c2, int64_t salt
) {
    uint64_t h = counter_hash_u64_pt(seed, (uint64_t)channel, c0, c1, c2, salt);
    double u = (double)(h >> 11) * V4_INV_2P53;
    return 2.0 * u - 1.0;
}

static inline double v4_noise2_pt(
    uint64_t seed, int32_t channel, double a_um, double b_um, double cell_um, int64_t salt
) {
    double inv_c = 1.0 / ((cell_um > EPS) ? cell_um : EPS);
    double xa = a_um * inv_c;
    double xb = b_um * inv_c;
    int64_t ia = (int64_t)floor(xa);
    int64_t ib = (int64_t)floor(xb);
    double fa = xa - (double)ia;
    double fb = xb - (double)ib;
    double sa = fa * fa * (3.0 - 2.0 * fa);
    double sb = fb * fb * (3.0 - 2.0 * fb);
    double v00 = v4_hash_u01_centered(seed, channel, ia, ib, 0, salt);
    double v10 = v4_hash_u01_centered(seed, channel, ia + 1, ib, 0, salt);
    double v01 = v4_hash_u01_centered(seed, channel, ia, ib + 1, 0, salt);
    double v11 = v4_hash_u01_centered(seed, channel, ia + 1, ib + 1, 0, salt);
    double c0 = v00 + sa * (v10 - v00);
    double c1 = v01 + sa * (v11 - v01);
    return c0 + sb * (c1 - c0);
}

static inline double v4_noise3_pt(
    uint64_t seed, int32_t channel, double x_um, double y_um, double z_um,
    double cell_um, int64_t salt
) {
    double inv_c = 1.0 / ((cell_um > EPS) ? cell_um : EPS);
    double xx = x_um * inv_c;
    double yy = y_um * inv_c;
    double zz = z_um * inv_c;
    int64_t ix = (int64_t)floor(xx);
    int64_t iy = (int64_t)floor(yy);
    int64_t iz = (int64_t)floor(zz);
    double fx = xx - (double)ix;
    double fy = yy - (double)iy;
    double fz = zz - (double)iz;
    double sx = fx * fx * (3.0 - 2.0 * fx);
    double sy = fy * fy * (3.0 - 2.0 * fy);
    double sz = fz * fz * (3.0 - 2.0 * fz);
    double c000 = v4_hash_u01_centered(seed, channel, ix, iy, iz, salt);
    double c100 = v4_hash_u01_centered(seed, channel, ix + 1, iy, iz, salt);
    double c010 = v4_hash_u01_centered(seed, channel, ix, iy + 1, iz, salt);
    double c110 = v4_hash_u01_centered(seed, channel, ix + 1, iy + 1, iz, salt);
    double c001 = v4_hash_u01_centered(seed, channel, ix, iy, iz + 1, salt);
    double c101 = v4_hash_u01_centered(seed, channel, ix + 1, iy, iz + 1, salt);
    double c011 = v4_hash_u01_centered(seed, channel, ix, iy + 1, iz + 1, salt);
    double c111 = v4_hash_u01_centered(seed, channel, ix + 1, iy + 1, iz + 1, salt);
    double x00 = c000 + sx * (c100 - c000);
    double x10 = c010 + sx * (c110 - c010);
    double x01 = c001 + sx * (c101 - c001);
    double x11 = c011 + sx * (c111 - c011);
    double y0 = x00 + sy * (x10 - x00);
    double y1 = x01 + sy * (x11 - x01);
    return y0 + sz * (y1 - y0);
}

static inline double v4_wrap_pi(double ang) {
    double r = fmod(ang + M_PI, TWO_PI);
    if (r < 0.0) r += TWO_PI;
    return r - M_PI;
}

/* === Clean V4 intact chain D: P -> (lam, phi, r_ref, z_ref) with Dual3 === */

typedef struct {
    Dual3 r_ref;
    Dual3 phi_ref;
    Dual3 z_ref;
    Dual3 lam;
} V4IntactDual;

static inline void v4_intact_decode_dual(
    const ScrollParamsC *p, Dual3 xd, Dual3 yd, Dual3 zd, V4IntactDual *out
) {
    /* O7 inverse centerline */
    double cxv, dcx_dz, cyv, dcy_dz;
    eval_bspline_1d_pt(p->o7_x, p->o7_len, p->o7_dz, p->o7_height, zd.v, &cxv, &dcx_dz);
    eval_bspline_1d_pt(p->o7_y, p->o7_len, p->o7_dz, p->o7_height, zd.v, &cyv, &dcy_dz);
    Dual3 qx = xd, qy = yd, qz = zd;
    qx.v -= cxv;
    qy.v -= cyv;
    for (int d = 0; d < 3; ++d) {
        qx.g[d] -= dcx_dz * qz.g[d];
        qy.g[d] -= dcy_dz * qz.g[d];
    }

    /* O5 inverse shears (O6 skipped on V4!) */
    for (int32_t b = p->n_shears - 1; b >= 0; --b) {
        double ex = p->o5_ex[b], ey = p->o5_ey[b];
        double px = -ey, py = ex;
        Dual3 tp = d_add(d_scale(qx, ex), d_scale(qy, ey));
        Dual3 yp = d_add(d_scale(qx, px), d_scale(qy, py));
        double dy = (yp.v - p->o5_yc[b]) / p->o5_yw[b];
        double dz = (qz.v - p->o5_zc[b]) / p->o5_zw[b];
        double e_y = exp(-0.5 * dy * dy);
        double e_z = exp(-0.5 * dz * dz);
        double dey = e_y * (-dy / p->o5_yw[b]);
        double dez = e_z * (-dz / p->o5_zw[b]);
        double fr = p->o5_fy[b], ph = p->o5_py[b];
        double aa = p->o5_a[b], ab = p->o5_b[b];
        double arg = fr * (yp.v - p->o5_yc[b]) + ph;
        double ca = cos(arg), sa = sin(arg);
        double av = aa * e_y * ca * e_z;
        double da_dy = aa * (dey * ca - e_y * fr * sa) * e_z;
        double da_dz = aa * e_y * ca * dez;
        double bv = ab * e_y * e_z;
        double db_dy = ab * dey * e_z;
        double db_dz = ab * e_y * dez;
        Dual3 ad, bd;
        ad.v = av;
        bd.v = bv;
        for (int d = 0; d < 3; ++d) {
            ad.g[d] = da_dy * yp.g[d] + da_dz * qz.g[d];
            bd.g[d] = db_dy * yp.g[d] + db_dz * qz.g[d];
        }
        Dual3 t_d = d_mul(d_sub(tp, ad), d_exp(d_scale(bd, -1.0)));
        qx = d_add(d_scale(yp, px), d_scale(t_d, ex));
        qy = d_add(d_scale(yp, py), d_scale(t_d, ey));
    }

    /* Polar (r3, chi) */
    Dual3 r3, chi;
    r3.v = hypot(qx.v, qy.v);
    double inv_r3 = 1.0 / ((r3.v > EPS) ? r3.v : EPS);
    double r3_sq = qx.v * qx.v + qy.v * qy.v;
    if (r3_sq < EPS * EPS) r3_sq = EPS * EPS;
    chi.v = mod_two_pi(atan2(qy.v, qx.v));
    for (int d = 0; d < 3; ++d) {
        r3.g[d] = (qx.v * qx.g[d] + qy.v * qy.g[d]) * inv_r3;
        chi.g[d] = (qx.v * qy.g[d] - qy.v * qx.g[d]) / r3_sq;
    }

    /* O3 inverse monotone radial crush */
    int32_t kr = p->kr;
    int32_t nc = p->nc;
    int32_t nz_int = p->kz_ctrl - 3;
    double sz = qz.v / p->o3_dz;
    if (sz < 0.0) sz = 0.0;
    if (sz > (double)nz_int - 1.0e-12) sz = (double)nz_int - 1.0e-12;
    int32_t iz = (int32_t)floor(sz);
    double tz = sz - (double)iz;
    double wz[4], dwz[4];
    bspline3_w(tz, wz, dwz);

    double sc = (mod_two_pi(chi.v) / TWO_PI) * (double)nc;
    int32_t ic = (int32_t)floor(sc);
    double tc = sc - (double)ic;
    double wc[4], dwc[4];
    bspline3_w(tc, wc, dwc);
    int32_t ic_idx[4];
    for (int a = 0; a < 4; ++a) {
        int32_t idx = (ic + a - 1) % nc;
        ic_idx[a] = (idx < 0) ? (idx + nc) : idx;
    }

    double u[MAX_KR], du_dc[MAX_KR], du_dz[MAX_KR];
    for (int j = 0; j < kr; ++j) { u[j] = 0.0; du_dc[j] = 0.0; du_dz[j] = 0.0; }
    for (int az = 0; az < 4; ++az) {
        int32_t row_off = (iz + az) * nc * kr;
        double rv[MAX_KR], rdc[MAX_KR];
        for (int j = 0; j < kr; ++j) { rv[j] = 0.0; rdc[j] = 0.0; }
        for (int ac = 0; ac < 4; ++ac) {
            const double *cp = p->log_scale_ctrl + row_off + ic_idx[ac] * kr;
            double wca = wc[ac], dwca = dwc[ac];
            for (int j = 0; j < kr; ++j) {
                rv[j] += wca * cp[j];
                rdc[j] += dwca * cp[j];
            }
        }
        double wza = wz[az], dwza = dwz[az];
        for (int j = 0; j < kr; ++j) {
            u[j] += wza * rv[j];
            du_dc[j] += wza * rdc[j];
            du_dz[j] += dwza * rv[j];
        }
    }
    double scale_c = (double)nc / TWO_PI;
    int in_z = (qz.v >= 0.0 && qz.v <= p->o3_height);
    for (int j = 0; j < kr; ++j) {
        du_dc[j] *= scale_c;
        du_dz[j] = in_z ? (du_dz[j] / p->o3_dz) : 0.0;
    }

    double g[MAX_KR], dg_dc[MAX_KR], dg_dz[MAX_KR];
    double m[MAX_KR], dm_dc[MAX_KR], dm_dz[MAX_KR];
    double d_s[MAX_KR], dd_dc[MAX_KR], dd_dz[MAX_KR];
    double acc_g = 0.0, acc_c = 0.0, acc_z = 0.0;
    for (int j = 0; j < kr; ++j) {
        double hr = (j == 0) ? p->r_knots[0] : (p->r_knots[j] - p->r_knots[j - 1]);
        double eu = exp(u[j]);
        double inc = eu * hr;
        acc_g += inc;
        acc_c += inc * du_dc[j];
        acc_z += inc * du_dz[j];
        g[j] = acc_g;
        dg_dc[j] = acc_c;
        dg_dz[j] = acc_z;
        if (j > 0) {
            m[j - 1] = eu;
            dm_dc[j - 1] = eu * du_dc[j];
            dm_dz[j - 1] = eu * du_dz[j];
        }
    }
    d_s[0] = m[0]; dd_dc[0] = dm_dc[0]; dd_dz[0] = dm_dz[0];
    d_s[kr - 1] = m[kr - 2]; dd_dc[kr - 1] = dm_dc[kr - 2]; dd_dz[kr - 1] = dm_dz[kr - 2];
    for (int j = 1; j < kr - 1; ++j) {
        double ml = m[j - 1], mr = m[j], slr = ml + mr;
        double inv_s2 = 2.0 / (slr * slr);
        d_s[j] = (2.0 * ml * mr) / slr;
        dd_dc[j] = inv_s2 * (mr * mr * dm_dc[j - 1] + ml * ml * dm_dc[j]);
        dd_dz[j] = inv_s2 * (mr * mr * dm_dz[j - 1] + ml * ml * dm_dz[j]);
    }

    double r_ref_v, dr_dw, dg_ct, dg_zt;
    if (r3.v <= g[0]) {
        r_ref_v = r3.v * (p->r_knots[0] / g[0]);
        dr_dw = g[0] / p->r_knots[0];
        double fc = r_ref_v / p->r_knots[0];
        dg_ct = fc * dg_dc[0];
        dg_zt = fc * dg_dz[0];
    } else if (r3.v >= g[kr - 1]) {
        double dr_val = (r3.v - g[kr - 1]) / d_s[kr - 1];
        r_ref_v = p->r_knots[kr - 1] + dr_val;
        dr_dw = d_s[kr - 1];
        dg_ct = dg_dc[kr - 1] + dr_val * dd_dc[kr - 1];
        dg_zt = dg_dz[kr - 1] + dr_val * dd_dz[kr - 1];
    } else {
        int lo = 0, hi = kr - 2;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (r3.v >= g[mid]) lo = mid; else hi = mid - 1;
        }
        int j = lo;
        double g0 = g[j], g1 = g[j + 1], d0 = d_s[j], d1 = d_s[j + 1];
        double h = p->r_knots[j + 1] - p->r_knots[j];
        double s = (r3.v - g0) / ((g1 - g0 > EPS) ? (g1 - g0) : EPS);
        if (s < 0.0) s = 0.0; else if (s > 1.0) s = 1.0;
        double dv_ds = 1.0;
        for (int it = 0; it < NEWTON_STEPS; ++it) {
            double s2 = s * s, s3 = s2 * s;
            double val = (2.0*s3 - 3.0*s2 + 1.0)*g0 + (s3 - 2.0*s2 + s)*h*d0
                       + (-2.0*s3 + 3.0*s2)*g1 + (s3 - s2)*h*d1;
            dv_ds = (6.0*s2 - 6.0*s)*g0 + (3.0*s2 - 4.0*s + 1.0)*h*d0
                  + (-6.0*s2 + 6.0*s)*g1 + (3.0*s2 - 2.0*s)*h*d1;
            s -= (val - r3.v) / ((dv_ds > EPS) ? dv_ds : EPS);
            if (s < 0.0) s = 0.0; else if (s > 1.0) s = 1.0;
        }
        double s2 = s * s, s3 = s2 * s;
        dv_ds = (6.0*s2 - 6.0*s)*g0 + (3.0*s2 - 4.0*s + 1.0)*h*d0
              + (-6.0*s2 + 6.0*s)*g1 + (3.0*s2 - 2.0*s)*h*d1;
        r_ref_v = p->r_knots[j] + s * h;
        dr_dw = dv_ds / h;
        double h00 = 2.0*s3 - 3.0*s2 + 1.0;
        double h10 = (s3 - 2.0*s2 + s) * h;
        double h01 = -2.0*s3 + 3.0*s2;
        double h11 = (s3 - s2) * h;
        dg_ct = h00*dg_dc[j] + h10*dd_dc[j] + h01*dg_dc[j + 1] + h11*dd_dc[j + 1];
        dg_zt = h00*dg_dz[j] + h10*dd_dz[j] + h01*dg_dz[j + 1] + h11*dd_dz[j + 1];
    }
    Dual3 r_ref;
    r_ref.v = r_ref_v;
    double inv_drdw = 1.0 / ((dr_dw > EPS) ? dr_dw : EPS);
    for (int d = 0; d < 3; ++d) {
        r_ref.g[d] = (r3.g[d] - dg_ct * chi.g[d] - dg_zt * qz.g[d]) * inv_drdw;
    }

    /* O2 inverse twist */
    double rn = r_ref.v / p->o2_r_scale;
    double zn = qz.v / p->o2_height;
    double sin_pz = sin(M_PI * zn);
    double cos_pz = cos(M_PI * zn);
    double om = p->o2_c_lin * (zn - 0.5)
              + p->o2_c_rad_sin * rn * sin_pz
              + p->o2_c_quad * rn * rn * (zn - 0.5);
    double dom_dr = (p->o2_c_rad_sin * sin_pz + 2.0 * p->o2_c_quad * rn * (zn - 0.5)) / p->o2_r_scale;
    double dom_dz = (p->o2_c_lin + p->o2_c_rad_sin * rn * M_PI * cos_pz + p->o2_c_quad * rn * rn)
                  / p->o2_height;
    Dual3 psi;
    psi.v = chi.v - om;
    for (int d = 0; d < 3; ++d) {
        psi.g[d] = chi.g[d] - dom_dr * r_ref.g[d] - dom_dz * qz.g[d];
    }

    /* O1 inverse arc length (no O1' on V4!) */
    double phi = psi.v;
    for (int it = 0; it < NEWTON_STEPS; ++it) {
        double fv = phi - psi.v;
        double df = 1.0;
        for (int mi = 0; mi < 4; ++mi) {
            double mf = (double)(mi + 1);
            double a = p->o1_sin[mi], b = p->o1_cos[mi];
            fv += a * sin(mf * phi) + b * cos(mf * phi);
            df += mf * (a * cos(mf * phi) - b * sin(mf * phi));
        }
        phi -= fv / df;
    }
    double df_f = 1.0;
    for (int mi = 0; mi < 4; ++mi) {
        double mf = (double)(mi + 1);
        double a = p->o1_sin[mi], b = p->o1_cos[mi];
        df_f += mf * (a * cos(mf * phi) - b * sin(mf * phi));
    }
    Dual3 phi_d;
    phi_d.v = mod_two_pi(phi);
    for (int d = 0; d < 3; ++d) {
        phi_d.g[d] = psi.g[d] / df_f;
    }

    /* Spiral q_of_r -> lam */
    double span = p->r_outer_um - p->r_inner_um;
    double yq = (r_ref.v - p->r_inner_um) / span;
    double alpha = p->pitch_grad;
    double bq = 1.0 - 0.5 * alpha;
    double disc = bq * bq + 2.0 * alpha * yq;
    if (disc < 1.0e-12) disc = 1.0e-12;
    double sq = sqrt(disc);
    double tq = (2.0 * yq) / (bq + sq);
    double nf = (double)p->n_turns;
    double qv = tq * nf;
    double dq_dr = (nf / span) * (1.0 / sq);
    Dual3 lam_d;
    lam_d.v = qv - phi_d.v / TWO_PI;
    for (int d = 0; d < 3; ++d) {
        lam_d.g[d] = dq_dr * r_ref.g[d] - phi_d.g[d] / TWO_PI;
    }

    out->r_ref = r_ref;
    out->phi_ref = phi_d;
    out->z_ref = qz;
    out->lam = lam_d;
}

static inline void v4_intact_decode_val_pt(
    const ScrollParamsC *p, double xw, double yw, double zw,
    double *out_lam, double *out_phi, double *out_r, double *out_z
) {
    Dual3 xd = {xw, {1.0, 0.0, 0.0}};
    Dual3 yd = {yw, {0.0, 1.0, 0.0}};
    Dual3 zd = {zw, {0.0, 0.0, 1.0}};
    V4IntactDual res;
    v4_intact_decode_dual(p, xd, yd, zd, &res);
    *out_lam = res.lam.v;
    *out_phi = res.phi_ref.v;
    *out_r = res.r_ref.v;
    *out_z = res.z_ref.v;
}

/* === Face roughness, 4-kind h_j(X), and aperture g_j(X) === */

static inline double v4_eval_face_roughness_pt(
    uint64_t seed, int32_t nid, double a_um, double b_um,
    double r_amp, double r_cell, double sc_amp, double sc_wl, double sc_ph
) {
    double rho = 0.0;
    if (r_amp > 0.0 && r_cell > 1.0) {
        double nm = v4_noise2_pt(seed, V4_CH_FACE_ROUGH, a_um, b_um, r_cell * V4_ROUGH_MACRO_CELL, 16 * (int64_t)nid + 3);
        double n0 = v4_noise2_pt(seed, V4_CH_FACE_ROUGH, a_um, b_um, r_cell, 16 * (int64_t)nid + 0);
        double n1 = v4_noise2_pt(seed, V4_CH_FACE_ROUGH, a_um, b_um, r_cell * 0.5, 16 * (int64_t)nid + 1);
        double n2 = v4_noise2_pt(seed, V4_CH_FACE_ROUGH, a_um, b_um, r_cell * 0.25, 16 * (int64_t)nid + 2);
        rho = (r_amp * V4_ROUGH_W_MACRO) * nm
            + r_amp * n0
            + (r_amp * V4_ROUGH_W1) * n1
            + (r_amp * V4_ROUGH_W2) * n2;
    }
    if (sc_amp > 0.0 && sc_wl > 1.0) {
        double sv = fabs(sin(M_PI * a_um / sc_wl + sc_ph));
        rho -= sc_amp * pow(sv, 0.7);
    }
    return rho;
}

static inline double v4_eval_node_h_pt(
    const V4ShardsParamsC *v4, uint64_t seed, int32_t nid,
    double x, double y, double z,
    double lam, double phi, double r_ref, double z_ref
) {
    int8_t fk = v4->n_kind[nid];
    double e1x = (double)v4->n_e1[3 * nid + 0];
    double e1y = (double)v4->n_e1[3 * nid + 1];
    double e1z = (double)v4->n_e1[3 * nid + 2];
    double e2x = (double)v4->n_e2[3 * nid + 0];
    double e2y = (double)v4->n_e2[3 * nid + 1];
    double e2z = (double)v4->n_e2[3 * nid + 2];
    double r_amp = (double)v4->n_rough_amp[nid];
    double r_cell = (double)v4->n_rough_cell[nid];
    double sc_amp = (double)v4->n_sc_amp[nid];
    double sc_wl = (double)v4->n_sc_wl[nid];
    double sc_ph = (double)v4->n_sc_phase[nid];

    if (fk == V4_FACE_PLANE || fk == V4_FACE_AXIAL) {
        double a = e1x * x + e1y * y + e1z * z;
        double b = e2x * x + e2y * y + e2z * z;
        double rho = v4_eval_face_roughness_pt(seed, nid, a, b, r_amp, r_cell, sc_amp, sc_wl, sc_ph);
        double nx = v4->n_normal[3 * nid + 0];
        double ny = v4->n_normal[3 * nid + 1];
        double nz = v4->n_normal[3 * nid + 2];
        return nx * x + ny * y + nz * z - v4->n_offset[nid] + rho;
    }

    int8_t scnt = v4->n_step_cnt[nid];
    if (fk == V4_FACE_DELAM) {
        double k_j = v4->n_offset[nid];
        double th_b = TWO_PI * (k_j + 0.5) + phi;
        int64_t k_int = (int64_t)llround(k_j) + 1;
        double beta, bp_d, bz_d;
        eval_shared_beta_grad_pt(seed, k_int, th_b, z_ref, &beta, &bp_d, &bz_d);
        double steps = 0.0;
        for (int8_t si = 0; si < scnt; ++si) {
            double dp = v4_wrap_pi(phi - (double)v4->n_step_pos[4 * nid + si]);
            double arg = (dp * r_ref) / 25.0;
            if (arg < -20.0) arg = -20.0; else if (arg > 20.0) arg = 20.0;
            steps += (double)v4->n_step_amp[4 * nid + si] * (0.5 * (1.0 + tanh(arg)));
        }
        double a_t = e1x * x + e1y * y;
        double rho = v4_eval_face_roughness_pt(seed, nid, a_t, z_ref, r_amp, r_cell, sc_amp, sc_wl, sc_ph);
        double p_j = (double)v4->n_r_scale[nid];
        if (p_j < 20.0) p_j = 20.0;
        return (lam - (k_j + 0.5 + beta) - steps) * p_j + rho;
    }

    double dphi = v4_wrap_pi(phi - v4->n_offset[nid]);
    double q_c = lam + phi / TWO_PI;
    double steps = 0.0;
    for (int8_t si = 0; si < scnt; ++si) {
        double arg = (q_c - (double)v4->n_step_pos[4 * nid + si]) / 0.04;
        if (arg < -20.0) arg = -20.0; else if (arg > 20.0) arg = 20.0;
        steps += (double)v4->n_step_amp[4 * nid + si] * (0.5 * (1.0 + tanh(arg)));
    }
    double rho = v4_eval_face_roughness_pt(seed, nid, r_ref, z_ref, r_amp, r_cell, sc_amp, sc_wl, sc_ph);
    return r_ref * dphi - steps + rho;
}

static inline double v4_eval_aperture_pt(
    const V4ShardsParamsC *v4, uint64_t seed, int32_t nid,
    double x, double y, double z, double r_ref, double z_ref, int is_pancake
) {
    double g0 = (double)v4->n_gap_g0[nid];
    if (g0 <= 0.0) return 0.0;
    int8_t fk = v4->n_kind[nid];
    double e1x = (double)v4->n_e1[3 * nid + 0];
    double e1y = (double)v4->n_e1[3 * nid + 1];
    double e1z = (double)v4->n_e1[3 * nid + 2];
    double e2x = (double)v4->n_e2[3 * nid + 0];
    double e2y = (double)v4->n_e2[3 * nid + 1];
    double e2z = (double)v4->n_e2[3 * nid + 2];
    double a, b;
    if (fk == V4_FACE_PLANE || fk == V4_FACE_AXIAL) {
        a = e1x * x + e1y * y + e1z * z;
        b = e2x * x + e2y * y + e2z * z;
    } else if (fk == V4_FACE_DELAM) {
        a = e1x * x + e1y * y;
        b = z_ref;
    } else {
        a = r_ref;
        b = z_ref;
    }
    double cell_um = is_pancake ? 2400.0 : 2800.0;
    double n2 = v4_noise2_pt(seed, V4_CH_APERTURE, a, b, cell_um, (int64_t)nid);
    if (is_pancake) {
        double fac = 0.25 + 0.75 * n2;
        return (fac > 0.0) ? (g0 * fac) : 0.0;
    }
    double fac = 0.15 + 0.85 * n2;
    return (fac > 0.0) ? (g0 * fac * sqrt(fac)) : 0.0;
}

/* === Ring-free cylindrical fold 0-Newton inverse with Dual3 === */

static inline void v4_fold_kernel_val_deriv(int8_t kind, double s, double *kv, double *dk) {
    if (kind == V4_FOLD_CHEVRON) {
        double sq = sqrt(s * s + 1.0);
        *kv = sq - 1.0;
        *dk = s / sq;
    } else if (kind == V4_FOLD_KINK) {
        double th = tanh(s);
        *kv = th;
        *dk = 1.0 - th * th;
    } else if (kind == V4_FOLD_HOOK) {
        double em = exp(-0.5 * s * s);
        *kv = s * em;
        *dk = (1.0 - s * s) * em;
    } else {
        *kv = 0.0;
        *dk = 0.0;
    }
}

static inline void v4_fold_inverse_dual_pt(
    const V4ShardsParamsC *v4, int32_t fi,
    Dual3 yd_x, Dual3 yd_y, Dual3 yd_z,
    Dual3 *out_x, Dual3 *out_y, Dual3 *out_z
) {
    const double *o = v4->f_origin + 3 * fi;
    const double *eh = v4->f_eta_hat + 3 * fi;
    const double *xh = v4->f_xi_hat + 3 * fi;
    const double *zh = v4->f_zeta_hat + 3 * fi;

    double rx = yd_x.v - o[0];
    double ry = yd_y.v - o[1];
    double rz = yd_z.v - o[2];
    double qv = rx * eh[0] + ry * eh[1] + rz * eh[2];
    double pv = rx * xh[0] + ry * xh[1] + rz * xh[2];
    double zv = rx * zh[0] + ry * zh[1] + rz * zh[2];

    double qg[3], pg[3], zg[3];
    for (int d = 0; d < 3; ++d) {
        qg[d] = eh[0] * yd_x.g[d] + eh[1] * yd_y.g[d] + eh[2] * yd_z.g[d];
        pg[d] = xh[0] * yd_x.g[d] + xh[1] * yd_y.g[d] + xh[2] * yd_z.g[d];
        zg[d] = zh[0] * yd_x.g[d] + zh[1] * yd_y.g[d] + zh[2] * yd_z.g[d];
    }

    double wg = v4->f_wg[fi];
    if (wg < 1.0) wg = 1.0;
    double u_g = (qv - v4->f_q0[fi]) / wg;
    double th_g = tanh(u_g);
    double dth_dq = (1.0 - th_g * th_g) / wg;
    double sb = v4->f_shear_b[fi];
    double xi_v = pv - sb * th_g;
    double xi_g[3];
    for (int d = 0; d < 3; ++d) {
        xi_g[d] = pg[d] - (sb * dth_dq) * qg[d];
    }

    double w0 = v4->f_w0[fi];
    if (w0 < 1.0) w0 = 1.0;
    double k0, dk0;
    v4_fold_kernel_val_deriv(v4->f_kind0[fi], (xi_v - v4->f_xi0[fi]) / w0, &k0, &dk0);
    double f_raw = v4->f_amp0[fi] * k0;
    double df_raw = (v4->f_amp0[fi] / w0) * dk0;
    if (v4->f_kind1[fi] != V4_FOLD_NONE) {
        double w1 = v4->f_w1[fi];
        if (w1 < 1.0) w1 = 1.0;
        double k1, dk1;
        v4_fold_kernel_val_deriv(v4->f_kind1[fi], (xi_v - v4->f_xi1[fi]) / w1, &k1, &dk1);
        f_raw += v4->f_amp1[fi] * k1;
        df_raw += (v4->f_amp1[fi] / w1) * dk1;
    }
    double f_v = tanh(f_raw);
    double df_dxi = (1.0 - f_v * f_v) * df_raw;

    double a0 = v4->f_a0[fi];
    double a1 = v4->f_a1[fi];
    double denom = 1.0 + a1 * f_v;
    double eta_v = (qv - a0 * f_v) / denom;
    double deta_dq = 1.0 / denom;
    double deta_dxi = -(a0 + a1 * eta_v) * df_dxi / denom;
    double eta_g[3];
    for (int d = 0; d < 3; ++d) {
        eta_g[d] = deta_dq * qg[d] + deta_dxi * xi_g[d];
    }

    out_x->v = o[0] + eta_v * eh[0] + xi_v * xh[0] + zv * zh[0];
    out_y->v = o[1] + eta_v * eh[1] + xi_v * xh[1] + zv * zh[1];
    out_z->v = o[2] + eta_v * eh[2] + xi_v * xh[2] + zv * zh[2];
    for (int d = 0; d < 3; ++d) {
        out_x->g[d] = eh[0] * eta_g[d] + xh[0] * xi_g[d] + zh[0] * zg[d];
        out_y->g[d] = eh[1] * eta_g[d] + xh[1] * xi_g[d] + zh[1] * zg[d];
        out_z->g[d] = eh[2] * eta_g[d] + xh[2] * xi_g[d] + zh[2] * zg[d];
    }
}

/* === O(1) Bucket Tree Classifier & Closing Mask === */

static inline int32_t v4_classify_world_cached_pt(
    const ScrollParamsC *p, const V4ShardsParamsC *v4, double x, double y, double z,
    int *io_d_ready, double *io_wl, double *io_wp, double *io_wr, double *io_wz
) {
    int32_t cur = 0;
    if (v4->bkt_nz > 0 && v4->bkt_ny > 0 && v4->bkt_nx > 0) {
        double inv_c = 1.0 / v4->bkt_cell_um;
        int64_t ix = (int64_t)floor((x - v4->bkt_origin[0]) * inv_c);
        int64_t iy = (int64_t)floor((y - v4->bkt_origin[1]) * inv_c);
        int64_t iz = (int64_t)floor((z - v4->bkt_origin[2]) * inv_c);
        if (ix >= 0 && ix < v4->bkt_nx && iy >= 0 && iy < v4->bkt_ny && iz >= 0 && iz < v4->bkt_nz) {
            int64_t flat = iz * (int64_t)(v4->bkt_ny * v4->bkt_nx) + iy * (int64_t)v4->bkt_nx + ix;
            cur = (int32_t)v4->bkt_entry[flat];
        }
    }
    int d_ready = 0;
    double wl = 0.0, wp = 0.0, wr = 0.0, wz = 0.0;
    uint64_t seed = (uint64_t)p->seed;
    while (cur >= 0) {
        int8_t fk = v4->n_kind[cur];
        if (!d_ready && (fk == V4_FACE_DELAM || fk == V4_FACE_TRANS)) {
            v4_intact_decode_val_pt(p, x, y, z, &wl, &wp, &wr, &wz);
            d_ready = 1;
        }
        double h = v4_eval_node_h_pt(v4, seed, cur, x, y, z, wl, wp, wr, wz);
        cur = (h < 0.0) ? v4->n_left[cur] : v4->n_right[cur];
    }
    *io_d_ready = d_ready;
    *io_wl = wl; *io_wp = wp; *io_wr = wr; *io_wz = wz;
    return ~cur;
}

static inline int32_t v4_classify_world_pt(
    const ScrollParamsC *p, const V4ShardsParamsC *v4, double x, double y, double z
) {
    int dr = 0;
    double wl = 0.0, wp = 0.0, wr = 0.0, wz = 0.0;
    return v4_classify_world_cached_pt(p, v4, x, y, z, &dr, &wl, &wp, &wr, &wz);
}

static inline double v4_node_slope_bound_pt(const V4ShardsParamsC *v4, int32_t nid) {
    double r_amp = (double)v4->n_rough_amp[nid];
    double r_cell = (double)v4->n_rough_cell[nid];
    if (r_cell < 200.0) r_cell = 200.0;
    double sc_a = (double)v4->n_sc_amp[nid];
    double sc_w = (double)v4->n_sc_wl[nid];
    if (sc_w < 200.0) sc_w = 200.0;
    double base = 1.0 + 1.1 * (r_amp / r_cell) + 0.9 * (sc_a / sc_w);
    if (v4->n_kind[nid] == V4_FACE_DELAM) base *= 1.5;
    return base;
}

static inline double v4_world_cell_clearance_pt(
    const ScrollParamsC *p, const V4ShardsParamsC *v4, int32_t lw,
    double x, double y, double z,
    int d_ready, double wl, double wp, double wr, double wz
) {
    double min_d = V4_FAR_DIST_UM;
    uint64_t seed = (uint64_t)p->seed;
    int32_t cur = v4->l_parent[lw];
    while (cur >= 0) {
        int8_t fk = v4->n_kind[cur];
        if (!d_ready && (fk == V4_FACE_DELAM || fk == V4_FACE_TRANS)) {
            v4_intact_decode_val_pt(p, x, y, z, &wl, &wp, &wr, &wz);
            d_ready = 1;
        }
        double ah = fabs(v4_eval_node_h_pt(v4, seed, cur, x, y, z, wl, wp, wr, wz))
                  / v4_node_slope_bound_pt(v4, cur);
        if (ah < min_d) min_d = ah;
        cur = v4->n_parent[cur];
    }
    return min_d;
}

static inline void v4_rounded_polytope_sdf_pt(
    const float *planes, int32_t p_off, int32_t p_cnt,
    double x, double y, double z,
    double *out_s, double out_g[3]
) {
    double p0 = 0.0, p1 = 0.0, p2 = 0.0;
    double g0[3] = {0.0, 0.0, 0.0}, g1[3] = {0.0, 0.0, 0.0}, g2[3] = {0.0, 0.0, 0.0};
    double max_d = -1.0e9;
    double gm[3] = {1.0, 0.0, 0.0};
    for (int32_t pi = p_off; pi < p_off + p_cnt; ++pi) {
        double nx = (double)planes[4 * pi + 0];
        double ny = (double)planes[4 * pi + 1];
        double nz = (double)planes[4 * pi + 2];
        double dp = (double)planes[4 * pi + 3];
        double di = nx * x + ny * y + nz * z - dp;
        if (di > max_d) {
            max_d = di;
            gm[0] = nx; gm[1] = ny; gm[2] = nz;
        }
        if (di > 0.0) {
            if (di > p0) {
                p2 = p1; g2[0] = g1[0]; g2[1] = g1[1]; g2[2] = g1[2];
                p1 = p0; g1[0] = g0[0]; g1[1] = g0[1]; g1[2] = g0[2];
                p0 = di; g0[0] = nx; g0[1] = ny; g0[2] = nz;
            } else if (di > p1) {
                p2 = p1; g2[0] = g1[0]; g2[1] = g1[1]; g2[2] = g1[2];
                p1 = di; g1[0] = nx; g1[1] = ny; g1[2] = nz;
            } else if (di > p2) {
                p2 = di; g2[0] = nx; g2[1] = ny; g2[2] = nz;
            }
        }
    }
    if (p0 > 0.0) {
        double sv = sqrt(p0 * p0 + p1 * p1 + p2 * p2);
        double gx = p0 * g0[0] + p1 * g1[0] + p2 * g2[0];
        double gy = p0 * g0[1] + p1 * g1[1] + p2 * g2[1];
        double gz = p0 * g0[2] + p1 * g1[2] + p2 * g2[2];
        double gn = sqrt(gx * gx + gy * gy + gz * gz);
        if (gn < EPS) gn = EPS;
        *out_s = sv;
        out_g[0] = gx / gn; out_g[1] = gy / gn; out_g[2] = gz / gn;
    } else {
        *out_s = max_d;
        out_g[0] = gm[0]; out_g[1] = gm[1]; out_g[2] = gm[2];
    }
}

static inline double v4_max_ancestor_outside_pt(
    const V4ShardsParamsC *v4, uint64_t seed, int32_t nb,
    double x, double y, double z, double lam, double phi, double r_ref, double z_ref
) {
    double max_o = 0.0;
    int32_t cur = v4->l_parent[nb];
    int8_t side = v4->l_pside[nb];
    while (cur >= 0) {
        double h = v4_eval_node_h_pt(v4, seed, cur, x, y, z, lam, phi, r_ref, z_ref);
        double sh = (side == 0) ? h : -h;
        double df = sh / v4_node_slope_bound_pt(v4, cur);
        if (df > max_o) max_o = df;
        side = v4->n_pside[cur];
        cur = v4->n_parent[cur];
    }
    return max_o;
}

static inline void v4_eval_closing_mask_void_pt(
    const ScrollParamsC *p, const V4ShardsParamsC *v4, uint64_t seed, int32_t leaf_w,
    int8_t pt_void_kind, double x, double y, double z,
    double *out_e, double out_ge[3], double *out_dmat, double out_nw[3]
) {
    int32_t a_off = v4->l_adj_off[leaf_w];
    int32_t a_cnt = (int32_t)v4->l_adj_cnt[leaf_w];
    double d1 = V4_FAR_DIST_UM;
    double n1[3] = {1.0, 0.0, 0.0};
    double d2 = V4_FAR_DIST_UM;
    double n2[3] = {0.0, 0.0, 0.0};

    int curved_ready = 0;
    V4IntactDual dec_w;
    double d_out = -V4_FAR_DIST_UM;
    double n_lam[3] = {1.0, 0.0, 0.0};

    double cand_s[32];
    double cand_g[32][3];
    int n_cand = 0;
    for (int32_t ci = 0; ci < a_cnt && n_cand < 32; ++ci) {
        int32_t nb = v4->adj_leaves[a_off + ci];
        int32_t po = v4->l_env_off[nb];
        int32_t pc = (int32_t)v4->l_env_cnt[nb];
        if (pc <= 0) continue;
        double sv, gv[3];
        v4_rounded_polytope_sdf_pt(v4->env_planes, po, pc, x, y, z, &sv, gv);
        if (sv < 0.0) sv = 0.0;
        if (sv < 650.0) {
            if (v4->l_has_motion[nb] == 0) {
                if (!curved_ready) {
                    Dual3 xd = {x, {1.0, 0.0, 0.0}};
                    Dual3 yd = {y, {0.0, 1.0, 0.0}};
                    Dual3 zd = {z, {0.0, 0.0, 1.0}};
                    v4_intact_decode_dual(p, xd, yd, zd, &dec_w);
                    const double *gl = dec_w.lam.g;
                    double gln = sqrt(gl[0] * gl[0] + gl[1] * gl[1] + gl[2] * gl[2]);
                    if (gln < EPS) gln = EPS;
                    n_lam[0] = gl[0] / gln; n_lam[1] = gl[1] / gln; n_lam[2] = gl[2] / gln;
                    d_out = (dec_w.lam.v - ((double)p->n_turns - 0.5)) / gln;
                    curved_ready = 1;
                }
                if (d_out > sv) {
                    sv = d_out;
                    gv[0] = n_lam[0]; gv[1] = n_lam[1]; gv[2] = n_lam[2];
                }
                double df = v4_max_ancestor_outside_pt(
                    v4, seed, nb, x, y, z,
                    dec_w.lam.v, dec_w.phi_ref.v, dec_w.r_ref.v, dec_w.z_ref.v
                );
                if (df > sv) sv = df;
            } else {
                const double *rm = v4->l_rot_m + 9 * nb;
                const double *tm = v4->l_trans_m + 3 * nb;
                double dx = x - tm[0], dy = y - tm[1], dz = z - tm[2];
                Dual3 ydx, ydy, ydz, xd, yd, zd;
                ydx.v = rm[0] * dx + rm[3] * dy + rm[6] * dz;
                ydy.v = rm[1] * dx + rm[4] * dy + rm[7] * dz;
                ydz.v = rm[2] * dx + rm[5] * dy + rm[8] * dz;
                ydx.g[0] = rm[0]; ydx.g[1] = rm[3]; ydx.g[2] = rm[6];
                ydy.g[0] = rm[1]; ydy.g[1] = rm[4]; ydy.g[2] = rm[7];
                ydz.g[0] = rm[2]; ydz.g[1] = rm[5]; ydz.g[2] = rm[8];
                int32_t fi = v4->l_fold_idx[nb];
                if (fi >= 0) {
                    v4_fold_inverse_dual_pt(v4, fi, ydx, ydy, ydz, &xd, &yd, &zd);
                } else {
                    xd = ydx; yd = ydy; zd = ydz;
                }
                V4IntactDual dec_m;
                v4_intact_decode_dual(p, xd, yd, zd, &dec_m);
                const double *gl = dec_m.lam.g;
                double gln = sqrt(gl[0] * gl[0] + gl[1] * gl[1] + gl[2] * gl[2]);
                if (gln < EPS) gln = EPS;
                double d_om = (dec_m.lam.v - ((double)p->n_turns - 0.5)) / gln;
                if (d_om > sv) {
                    sv = d_om;
                    gv[0] = gl[0] / gln; gv[1] = gl[1] / gln; gv[2] = gl[2] / gln;
                }
                double df = v4_max_ancestor_outside_pt(
                    v4, seed, nb, xd.v, yd.v, zd.v,
                    dec_m.lam.v, dec_m.phi_ref.v, dec_m.r_ref.v, dec_m.z_ref.v
                );
                if (df > sv) sv = df;
            }
        }
        cand_s[n_cand] = sv;
        cand_g[n_cand][0] = gv[0];
        cand_g[n_cand][1] = gv[1];
        cand_g[n_cand][2] = gv[2];
        if (sv < d1) {
            d1 = sv;
            n1[0] = gv[0]; n1[1] = gv[1]; n1[2] = gv[2];
        }
        ++n_cand;
    }
    for (int ci = 0; ci < n_cand; ++ci) {
        double dot12 = cand_g[ci][0] * n1[0] + cand_g[ci][1] * n1[1] + cand_g[ci][2] * n1[2];
        if (dot12 <= V4_COS_110 && cand_s[ci] < d2) {
            d2 = cand_s[ci];
            n2[0] = cand_g[ci][0]; n2[1] = cand_g[ci][1]; n2[2] = cand_g[ci][2];
        }
    }

    (void)pt_void_kind;
    double n3_d = v4_noise3_pt(seed, V4_CH_MASK_NOISE, x, y, z, 3000.0, 1);
    double n3_c = v4_noise3_pt(seed, V4_CH_MASK_NOISE, x, y, z, 4000.0, 2);
    double r_d_base = v4->r_d0_um;
    double r_c_base = v4->r_c0_um;
    if (!p->is_pancake) {
        double t_open = (d2 - 500.0) / 900.0;
        if (t_open < 0.0) t_open = 0.0;
        if (t_open > 1.0) t_open = 1.0;
        double w_open = t_open * t_open * (3.0 - 2.0 * t_open);
        r_d_base = v4->r_d0_um * (0.65 + 0.35 * w_open);
    }
    double r_d = r_d_base * (1.0 + 0.30 * tanh(n3_d));
    double r_c = r_c_base * (1.0 + 0.20 * tanh(n3_c));
    double e_d = d1 - r_d;

    *out_dmat = d1;
    out_nw[0] = n1[0]; out_nw[1] = n1[1]; out_nw[2] = n1[2];
    if (v4->use_hole_fill_mask) {
        *out_e = (v4->l_is_ext_conn[leaf_w] != 0) ? e_d : -v4->r_d0_um;
        out_ge[0] = n1[0]; out_ge[1] = n1[1]; out_ge[2] = n1[2];
        return;
    }
    double omega = 0.5 * (d1 + d2);
    double e_c = omega - r_c;
    if (e_d <= e_c) {
        *out_e = e_d;
        out_ge[0] = n1[0]; out_ge[1] = n1[1]; out_ge[2] = n1[2];
    } else {
        *out_e = e_c;
        out_ge[0] = 0.5 * (n1[0] + n2[0]);
        out_ge[1] = 0.5 * (n1[1] + n2[1]);
        out_ge[2] = 0.5 * (n1[2] + n2[2]);
    }
}

/* === Full V4 point evaluation === */

typedef struct {
    int32_t leaf_w;
    int32_t block_m;
    int8_t void_kind;
    int is_material;
    V4IntactDual intact;
    double wall_dist_um;
    double export_e_um;
    double export_grad[3];
    double d_mat_um;
    double wall_normal[3];
    double world_wall_dist_um;
    double crack_gap_um;
    int32_t crack_node_id;
} V4PointEvalC;

static inline void v4_eval_one_point(
    const ScrollParamsC *p, double xw, double yw, double zw, V4PointEvalC *out
) {
    const V4ShardsParamsC *v4 = p->v4;
    uint64_t seed = (uint64_t)p->seed;
    int d_ready = 0;
    double wl = 0.0, wp = 0.0, wr = 0.0, wz = 0.0;
    int32_t lw = v4_classify_world_cached_pt(
        p, v4, xw, yw, zw, &d_ready, &wl, &wp, &wr, &wz
    );
    int32_t cm = v4->l_owner[lw];

    out->leaf_w = lw;
    out->block_m = -1;
    out->void_kind = (cm < 0) ? v4->l_void_kind[lw] : V4_VOID_NONE;
    out->is_material = 0;
    out->wall_dist_um = 0.0;
    out->d_mat_um = 0.0;
    out->wall_normal[0] = 1.0; out->wall_normal[1] = 0.0; out->wall_normal[2] = 0.0;
    out->world_wall_dist_um = V4_FAR_DIST_UM;
    out->crack_gap_um = 0.0;
    out->crack_node_id = -1;

    if (cm >= 0) {
        Dual3 xd, yd, zd;
        if (v4->l_has_motion[cm] == 0) {
            xd.v = xw; xd.g[0] = 1.0; xd.g[1] = 0.0; xd.g[2] = 0.0;
            yd.v = yw; yd.g[0] = 0.0; yd.g[1] = 1.0; yd.g[2] = 0.0;
            zd.v = zw; zd.g[0] = 0.0; zd.g[1] = 0.0; zd.g[2] = 1.0;
        } else {
            const double *rm = v4->l_rot_m + 9 * cm;
            const double *tm = v4->l_trans_m + 3 * cm;
            double dx = xw - tm[0], dy = yw - tm[1], dz = zw - tm[2];
            Dual3 ydx, ydy, ydz;
            ydx.v = rm[0] * dx + rm[3] * dy + rm[6] * dz;
            ydy.v = rm[1] * dx + rm[4] * dy + rm[7] * dz;
            ydz.v = rm[2] * dx + rm[5] * dy + rm[8] * dz;
            ydx.g[0] = rm[0]; ydx.g[1] = rm[3]; ydx.g[2] = rm[6];
            ydy.g[0] = rm[1]; ydy.g[1] = rm[4]; ydy.g[2] = rm[7];
            ydz.g[0] = rm[2]; ydz.g[1] = rm[5]; ydz.g[2] = rm[8];
            int32_t fi = v4->l_fold_idx[cm];
            if (fi >= 0) {
                v4_fold_inverse_dual_pt(v4, fi, ydx, ydy, ydz, &xd, &yd, &zd);
            } else {
                xd = ydx; yd = ydy; zd = ydz;
            }
        }
        v4_intact_decode_dual(p, xd, yd, zd, &out->intact);

        int in_cell = 1;
        int in_crack = 0;
        double min_w = V4_FAR_DIST_UM;
        double crk_g = 0.0;
        int32_t crk_n = -1;
        int32_t cur = v4->l_parent[cm];
        int8_t side = v4->l_pside[cm];
        if (lw == cm) {
            if (!d_ready) {
                int32_t tc = cur;
                int need_tb = 0;
                while (tc >= 0) {
                    int8_t tk = v4->n_kind[tc];
                    if (tk == V4_FACE_DELAM || tk == V4_FACE_TRANS) {
                        need_tb = 1;
                        break;
                    }
                    tc = v4->n_parent[tc];
                }
                if (need_tb) {
                    v4_intact_decode_val_pt(p, xw, yw, zw, &wl, &wp, &wr, &wz);
                    d_ready = 1;
                }
            }
            while (cur >= 0) {
                double h = v4_eval_node_h_pt(v4, seed, cur, xw, yw, zw, wl, wp, wr, wz);
                double sh = (side == 0) ? h : -h;
                double gj = v4_eval_aperture_pt(v4, seed, cur, xw, yw, zw, wr, wz, p->is_pancake);
                double slope = v4_node_slope_bound_pt(v4, cur);
                double half_g = p->is_pancake ? (0.5 * gj) : (0.5 * gj * slope);
                if (gj > 0.0 && sh > -half_g) {
                    in_crack = 1;
                    if (gj > crk_g) {
                        crk_g = gj;
                        crk_n = cur;
                    }
                }
                double clr = (-sh - half_g) / slope;
                if (clr < min_w) min_w = clr;
                side = v4->n_pside[cur];
                cur = v4->n_parent[cur];
            }
        } else {
            while (cur >= 0) {
                double h = v4_eval_node_h_pt(
                    v4, seed, cur, xd.v, yd.v, zd.v,
                    out->intact.lam.v, out->intact.phi_ref.v,
                    out->intact.r_ref.v, out->intact.z_ref.v
                );
                double sh = (side == 0) ? h : -h;
                if (sh > 0.0) in_cell = 0;
                double gj = v4_eval_aperture_pt(
                    v4, seed, cur, xd.v, yd.v, zd.v,
                    out->intact.r_ref.v, out->intact.z_ref.v, p->is_pancake
                );
                double slope = v4_node_slope_bound_pt(v4, cur);
                double half_g = p->is_pancake ? (0.5 * gj) : (0.5 * gj * slope);
                if (gj > 0.0 && sh > -half_g) {
                    in_crack = 1;
                    if (gj > crk_g) {
                        crk_g = gj;
                        crk_n = cur;
                    }
                }
                double clr = (-sh - half_g) / slope;
                if (clr < min_w) min_w = clr;
                side = v4->n_pside[cur];
                cur = v4->n_parent[cur];
            }
        }

        if (!in_cell) {
            out->void_kind = V4_VOID_WEDGE;
        } else if (in_crack) {
            out->void_kind = V4_VOID_CRACK;
            out->crack_gap_um = crk_g;
            out->crack_node_id = crk_n;
        } else if (out->intact.lam.v >= -0.5 && out->intact.lam.v < (double)p->n_turns - 0.5) {
            out->block_m = cm;
            out->is_material = 1;
            out->wall_dist_um = (min_w > 0.0) ? min_w : 0.0;
        } else {
            out->void_kind = (out->intact.lam.v < 0.0) ? V4_VOID_CAVERN : V4_VOID_EXTERIOR;
        }
    }

    if (out->is_material) {
        out->export_e_um = -v4->r_d0_um;
        out->export_grad[0] = 1.0; out->export_grad[1] = 0.0; out->export_grad[2] = 0.0;
        double ww = (v4->l_has_motion[out->block_m] != 0)
            ? v4_world_cell_clearance_pt(p, v4, lw, xw, yw, zw, d_ready, wl, wp, wr, wz)
            : out->wall_dist_um;
        out->world_wall_dist_um = ww;
        const double *gl = out->intact.lam.g;
        double gln = sqrt(gl[0] * gl[0] + gl[1] * gl[1] + gl[2] * gl[2]);
        if (gln < EPS) gln = EPS;
        double d_lo = (out->intact.lam.v + 0.5) / gln;
        double d_hi = ((double)p->n_turns - 0.5 - out->intact.lam.v) / gln;
        double mw = out->wall_dist_um;
        if (ww < mw) mw = ww;
        if (d_lo < mw) mw = d_lo;
        if (d_hi < mw) mw = d_hi;
        out->wall_dist_um = (mw > 0.0) ? mw : 0.0;
    } else {
        v4_eval_closing_mask_void_pt(
            p, v4, seed, lw, out->void_kind, xw, yw, zw,
            &out->export_e_um, out->export_grad, &out->d_mat_um, out->wall_normal
        );
        if (out->export_e_um < 260.0) {
            out->world_wall_dist_um = v4_world_cell_clearance_pt(
                p, v4, lw, xw, yw, zw, d_ready, wl, wp, wr, wz
            );
        }
    }

    /* Localized 2-pod ragged central core breccia cavity on PHerc0814 */
    if (!p->is_pancake && v4->enable_v4_damage) {
        double h_tot = (p->height_um > 1.0) ? p->height_um : 1.0;
        double zn = zw / h_tot;
        double z1 = (zn - 0.495) / 0.022;
        double z2 = (zn - 0.675) / 0.014;
        double z_env = 1760.0 * exp(-0.5 * z1 * z1) + 780.0 * exp(-0.5 * z2 * z2);
        if (z_env >= 260.0) {
            double cxv, dcx_d, cyv, dcy_d;
            eval_bspline_1d_pt(p->o7_x, p->o7_len, p->o7_dz, p->o7_height, zw, &cxv, &dcx_d);
            eval_bspline_1d_pt(p->o7_y, p->o7_len, p->o7_dz, p->o7_height, zw, &cyv, &dcy_d);
            if (hypot(xw - cxv, yw - cyv) < 5000.0) {
                if (!d_ready) {
                    v4_intact_decode_val_pt(p, xw, yw, zw, &wl, &wp, &wr, &wz);
                    d_ready = 1;
                }
                double xc = 1500.0 * cos(wp);
                double yc = 1500.0 * sin(wp);
                double nc = 0.45 * v4_noise3_pt(seed, V4_CH_MASK_NOISE, xc, yc, wz, 1200.0, 31)
                          + 0.35 * v4_noise3_pt(seed, V4_CH_MASK_NOISE, xc, yc, wz, 480.0, 32)
                          + 0.20 * v4_noise3_pt(seed, V4_CH_MASK_NOISE, xc, yc, wz, 210.0, 33);
                double p_mod = 1.0
                             + 0.24 * cos(2.0 * (wp - 0.15))
                             + 0.15 * sin(3.0 * wp + 0.7)
                             - 0.11 * cos(5.0 * wp - 0.4);
                double r_c = z_env * p_mod * (1.0 + 0.42 * tanh(1.15 * nc));
                if (r_c > 2200.0) r_c = 2200.0;
                double d_core = fabs(r_c - wr);
                if (wr < r_c) {
                    out->is_material = 0;
                    out->block_m = -1;
                    out->void_kind = V4_VOID_CORE_BED;
                    out->export_e_um = -v4->r_d0_um;
                    out->export_grad[0] = 1.0; out->export_grad[1] = 0.0; out->export_grad[2] = 0.0;
                    if (d_core < out->world_wall_dist_um) out->world_wall_dist_um = d_core;
                } else if (out->is_material && d_core < out->wall_dist_um) {
                    out->wall_dist_um = d_core;
                }
            }
        }
    }

    /* Intra-block lenticular delamination pockets on surviving PHerc0814 material */
    if (!p->is_pancake && v4->enable_v4_damage
        && out->is_material && out->wall_dist_um > 110.0 && out->intact.r_ref.v > 3200.0) {
        const double inv_2p20 = 1.0 / 1048576.0;
        const double phi_cell = TWO_PI / 32.0;
        const double *gl = out->intact.lam.g;
        double gln = sqrt(gl[0] * gl[0] + gl[1] * gl[1] + gl[2] * gl[2]);
        if (gln < EPS) gln = EPS;
        double t_in = (out->wall_dist_um - 110.0) / 130.0;
        if (t_in < 0.0) t_in = 0.0; else if (t_in > 1.0) t_in = 1.0;
        double w_in = t_in * t_in * (3.0 - 2.0 * t_in);
        double lam_s = out->intact.lam.v;
        double phi_s = out->intact.phi_ref.v;
        double z_s = out->intact.z_ref.v;
        int64_t ik = (int64_t)floor(lam_s / 6.0);
        int64_t iz0 = (int64_t)floor(z_s / 5200.0);
        int64_t ip0 = (int64_t)floor(phi_s / phi_cell);
        int in_lens = 0;
        double in_d = V4_FAR_DIST_UM;
        double in_sgn = 1.0;
        double out_d = V4_FAR_DIST_UM;
        for (int64_t dp = -1; dp <= 1; ++dp) {
            int64_t ip_w = (ip0 + dp) & 31;
            for (int64_t dz = -1; dz <= 1; ++dz) {
                int64_t iz_c = iz0 + dz;
                uint64_t h0 = counter_hash_u64_pt(seed, V4_CH_FRAY, ik, ip_w, iz_c, 701);
                if ((double)(h0 & 0xFFFFFULL) * inv_2p20 >= 0.240) continue;
                uint64_t h1 = counter_hash_u64_pt(seed, V4_CH_FRAY, ik, ip_w, iz_c, 702);
                uint64_t h2 = counter_hash_u64_pt(seed, V4_CH_FRAY, ik, ip_w, iz_c, 703);
                double k_c = ((double)ik + 0.35 + 0.30 * ((double)((h0 >> 20) & 0xFFFFFULL) * inv_2p20)) * 6.0;
                double z_c = ((double)iz_c + 0.5 + 0.22 * (2.0 * ((double)((h0 >> 40) & 0xFFFFFULL) * inv_2p20) - 1.0)) * 5200.0;
                double phi_c = ((double)ip_w + 0.5 + 0.22 * (2.0 * ((double)(h1 & 0xFFFFFULL) * inv_2p20) - 1.0)) * phi_cell;
                double hz_l = 3200.0 + 1800.0 * ((double)((h1 >> 20) & 0xFFFFFULL) * inv_2p20);
                double hp_l = phi_cell * (0.42 + 0.24 * ((double)((h1 >> 40) & 0xFFFFFULL) * inv_2p20));
                double hw_l = 48.0 + 34.0 * ((double)(h2 & 0xFFFFFULL) * inv_2p20);
                double ph_l = TWO_PI * ((double)((h2 >> 20) & 0xFFFFFULL) * inv_2p20);
                double t_sgn = (((h2 >> 40) & 1ULL) == 0ULL) ? 1.0 : -1.0;
                double u_z = (z_s - z_c) / hz_l;
                double u_p = v4_wrap_pi(phi_s - phi_c) / hp_l;
                double abs_uz = fabs(u_z);
                double abs_up = fabs(u_p);
                if (abs_uz >= 1.20 || abs_up >= 1.20) continue;
                double k_eff = k_c + 0.95 * sin(2.9 * u_z + ph_l) + 1.15 * t_sgn * u_p;
                double diff_lam = lam_s - k_eff;
                double d_rad = fabs(diff_lam) / gln;
                if (abs_uz < 1.0 && abs_up < 1.0) {
                    double tp = (1.0 - abs_up) / 0.55;
                    if (tp < 0.0) tp = 0.0; else if (tp > 1.0) tp = 1.0;
                    double w_phi = tp * tp * (3.0 - 2.0 * tp);
                    double t_z = 1.0 - abs_uz;
                    double half_o = hw_l * w_in * w_phi * t_z * sqrt(t_z);
                    double d_b = fabs(d_rad - half_o);
                    if (d_rad < half_o) {
                        if (!in_lens || d_b < in_d) {
                            in_lens = 1;
                            in_d = d_b;
                            in_sgn = (diff_lam >= 0.0) ? -1.0 : 1.0;
                        }
                    } else if (d_b < out_d) {
                        out_d = d_b;
                    }
                } else {
                    double dz_out = (abs_uz > 1.0) ? ((abs_uz - 1.0) * hz_l) : 0.0;
                    double dp_out = (abs_up > 1.0) ? ((abs_up - 1.0) * 1500.0) : 0.0;
                    double d_tip = (dz_out > dp_out) ? dz_out : dp_out;
                    double d_b = hypot(d_rad, d_tip);
                    if (d_b < out_d) out_d = d_b;
                }
            }
        }
        if (in_lens) {
            out->is_material = 0;
            out->block_m = -1;
            out->void_kind = V4_VOID_CRACK;
            out->export_e_um = -v4->r_d0_um;
            out->export_grad[0] = 1.0; out->export_grad[1] = 0.0; out->export_grad[2] = 0.0;
            out->d_mat_um = in_d;
            if (in_d < out->world_wall_dist_um) out->world_wall_dist_um = in_d;
            double sc = in_sgn / gln;
            out->wall_normal[0] = sc * gl[0];
            out->wall_normal[1] = sc * gl[1];
            out->wall_normal[2] = sc * gl[2];
        } else if (out_d < out->wall_dist_um) {
            out->wall_dist_um = out_d;
        }
    }
}

#endif /* VESUVIUS_SCROLL_V4_SHARDS_H */
