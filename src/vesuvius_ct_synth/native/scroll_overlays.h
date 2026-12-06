/*
 * Bit-for-bit C99 mirror of ``src/vesuvius_synth/consolidated/scroll/overlays.py``.
 *
 * Implements all P5 exact-GT evaluators:
 *   1. Comb-staggered jagged tear lines (``eval_tear_keep_frac_pt``)
 *   2. Dual-scale single-hash granular volcanic breccia & ledge ash (``eval_breccia_grains_mu_pt``)
 *   3. Exterior up-facing ash & enclosed MASKED_AIR pockets (``eval_pockets_sdf_pt``)
 *   4. Cavern-certified curled tongues, bridging webs, and tumbled SO(3) flakes
 *   5. Sparse partial exterior bright mineral rind (``eval_exterior_rind_occ_pt``)
 */
#ifndef VESUVIUS_SCROLL_OVERLAYS_H
#define VESUVIUS_SCROLL_OVERLAYS_H

#include <math.h>
#include <stdint.h>

static inline double ov_clamp(double x, double lo, double hi) {
    return (x < lo) ? lo : ((x > hi) ? hi : x);
}

static inline double eval_tear_keep_frac_pt(
    const ScrollParamsC *p, int64_t k_wrap, double phi_rad, double v_um, double w_u_um
) {
    if (!p->strip_enabled || p->n_tears <= 0) return 1.0;
    double wu_eff = (w_u_um > 18.0) ? w_u_um : 18.0;
    double kf = (double)k_wrap;
    double keep = 1.0;
    for (int32_t j = 0; j < p->n_tears; ++j) {
        int32_t k0 = p->tear_k0[j];
        int32_t k1 = p->tear_k1[j];
        if (k_wrap < (int64_t)k0 || k_wrap > (int64_t)k1) continue;
        double zlo = p->tear_zlo[j];
        double zhi = p->tear_zhi[j];
        if (v_um < zlo - 950.0 || v_um > zhi + 950.0) continue;
        double phi0 = p->tear_phi0[j];
        double dphi = fmod(phi_rad - phi0 + M_PI, TWO_PI);
        if (dphi < 0.0) dphi += TWO_PI;
        dphi -= M_PI;
        double th_base = TWO_PI * kf + phi0;
        if (th_base < 0.0) th_base = 0.0;
        double th_pt = th_base + dphi;
        if (th_pt < 0.0) th_pt = 0.0;
        double s_local = arc_length_u_pt(p, th_pt) - arc_length_u_pt(p, th_base);
        double z_st = 900.0 * sin(2.13 * kf + 0.7 * (double)j);
        double z_lo_k = zlo + z_st;
        double z_hi_k = zhi - 0.85 * z_st;
        double span_z = z_hi_k - z_lo_k;
        if (span_z < 400.0) span_z = 400.0;
        double tz = ov_clamp((v_um - z_lo_k) / span_z, 0.0, 1.0);
        double tz4 = 4.0 * tz * (1.0 - tz);
        double w_gap = (tz4 > 0.0) ? (2200.0 * pow(tz4, 0.85)) : 0.0;
        if (w_gap <= 0.0) continue;
        double fray = p->tear_jitter[j] * sin(v_um * (1.0 / 1400.0) + 1.37 * kf)
                    + 160.0 * sin(v_um * (1.0 / 480.0) + 2.91 * kf + (double)j);
        double s_line = p->tear_stagger[j] * (kf - (double)k0) + fray;
        double s_mid = (p->tear_keep_below[j] != 0) ? (s_line + 1100.0) : (s_line - 1100.0);
        double half_g = 0.5 * w_gap;
        double half_w = 0.5 * wu_eff;
        double ov_lo = (s_local - half_w > s_mid - half_g) ? (s_local - half_w) : (s_mid - half_g);
        double ov_hi = (s_local + half_w < s_mid + half_g) ? (s_local + half_w) : (s_mid + half_g);
        double tear_occ = (ov_hi > ov_lo) ? ((ov_hi - ov_lo) / wu_eff) : 0.0;
        keep *= 1.0 - tear_occ;
    }
    return keep;
}

#define V3_CH_CUBOID 605
#define V3_HOST_CORE_BED 0
#define V3_HOST_CAVERN_BRECCIA 1
#define V3_HOST_LEDGE_ASH 2
#define V3_HOST_FAULT_CRACK 3
#define V3_HOST_FLECK_0814 4
#define V3_HOST_FLECK_0009B 5
#define V3_HOST_V5_CORE_BED 6

typedef struct {
    int oct_lo;
    int oct_hi;
    double f_density;
    double mu_matrix;
    double p_dark;
    double p_ash;
    double p_lithic;
    double mu_mean_species;
} V3GrainHostSpec;

static inline V3GrainHostSpec ov_host_spec(int host) {
    static const V3GrainHostSpec specs[7] = {
        {0, 4, 0.96,    0.56, 0.14, 0.42, 0.625, 2.180},
        {0, 4, 0.94,    0.58, 0.14, 0.42, 0.64,  2.150},
        {0, 4, 0.90,    0.54, 0.15, 0.48, 0.72,  1.940},
        {0, 2, 0.45,    0.00, 0.15, 0.60, 0.92,  1.578},
        {0, 2, 0.0012,  0.00, 0.00, 0.00, 0.44,  3.100},
        {0, 2, 0.0020,  0.00, 0.00, 0.00, 0.35,  3.240},
        {0, 2, 0.84,    0.66, 0.16, 0.52, 0.82,  1.560}
    };
    if (host < 0 || host > 6) host = 0;
    return specs[host];
}

static inline double ov_u20(uint64_t h, int shift) {
    const double inv_2p20 = 1.0 / (double)(1ULL << 20);
    return (double)((h >> shift) & 0xFFFFFULL) * inv_2p20;
}

static inline double ov_slab(double lo, double hi, double c, double wa, double wb, double wc) {
    if (hi <= lo) return 0.0;
    return plane_box_cdf_sorted(hi, c, wa, wb, wc) - plane_box_cdf_sorted(lo, c, wa, wb, wc);
}

static inline double ov_clump_600_pt(uint64_t seed, double cx, double cy, double cz) {
    double sx = cx / 600.0, sy = cy / 600.0, sz = cz / 600.0;
    int64_t ix = (int64_t)floor(sx), iy = (int64_t)floor(sy), iz = (int64_t)floor(sz);
    double fx = sx - (double)ix, fy = sy - (double)iy, fz = sz - (double)iz;
    double ux = fx * fx * (3.0 - 2.0 * fx);
    double uy = fy * fy * (3.0 - 2.0 * fy);
    double uz = fz * fz * (3.0 - 2.0 * fz);
    double c000 = 2.0 * ov_u20(counter_hash_u64_pt(seed, V3_CH_CUBOID, ix,     iy,     iz,     9), 0) - 1.0;
    double c100 = 2.0 * ov_u20(counter_hash_u64_pt(seed, V3_CH_CUBOID, ix + 1, iy,     iz,     9), 0) - 1.0;
    double c010 = 2.0 * ov_u20(counter_hash_u64_pt(seed, V3_CH_CUBOID, ix,     iy + 1, iz,     9), 0) - 1.0;
    double c110 = 2.0 * ov_u20(counter_hash_u64_pt(seed, V3_CH_CUBOID, ix + 1, iy + 1, iz,     9), 0) - 1.0;
    double c001 = 2.0 * ov_u20(counter_hash_u64_pt(seed, V3_CH_CUBOID, ix,     iy,     iz + 1, 9), 0) - 1.0;
    double c101 = 2.0 * ov_u20(counter_hash_u64_pt(seed, V3_CH_CUBOID, ix + 1, iy,     iz + 1, 9), 0) - 1.0;
    double c011 = 2.0 * ov_u20(counter_hash_u64_pt(seed, V3_CH_CUBOID, ix,     iy + 1, iz + 1, 9), 0) - 1.0;
    double c111 = 2.0 * ov_u20(counter_hash_u64_pt(seed, V3_CH_CUBOID, ix + 1, iy + 1, iz + 1, 9), 0) - 1.0;
    double x00 = c000 + ux * (c100 - c000);
    double x10 = c010 + ux * (c110 - c010);
    double x01 = c001 + ux * (c101 - c001);
    double x11 = c011 + ux * (c111 - c011);
    double val = (x00 + uy * (x10 - x00)) * (1.0 - uz) + (x01 + uy * (x11 - x01)) * uz;
    return 1.0 + 0.75 * val;
}

static inline double ov_chamfer_slab_occ(
    double p0, double p1, double p2, double a0, double a1, double a2,
    double r00, double r01, double r02,
    double r10, double r11, double r12,
    double r20, double r21, double r22,
    double hx, double hy, double hz, double s0, double s1, double s2
) {
    double ia0 = s0 / a0, ia1 = s1 / a1, ia2 = s2 / a2;
    double nx = ia0 * r00 + ia1 * r10 + ia2 * r20;
    double ny = ia0 * r01 + ia1 * r11 + ia2 * r21;
    double nz = ia0 * r02 + ia1 * r12 + ia2 * r22;
    double nrm = sqrt(nx * nx + ny * ny + nz * nz);
    double inv_n = 1.0 / ((nrm > 1.0e-12) ? nrm : 1.0e-12);
    double pc = (ia0 * p0 + ia1 * p1 + ia2 * p2) * inv_n;
    double lim = 2.08 * inv_n;
    double wa, wb, wc;
    sort3_desc(hx * nx * inv_n, hy * ny * inv_n, hz * nz * inv_n, &wa, &wb, &wc);
    return ov_slab(-lim, lim, pc, wa, wb, wc);
}

static inline double ov_cuboid_twin_occ_pt(
    double dx, double dy, double dz,
    double a0, double a1, double a2,
    double u_q1, double u_q2, double u_q3,
    int is_twin, uint64_t h4,
    double hx, double hy, double hz, double h_eff
) {
    double b0 = 0.55 * a1, b1 = 0.88 * a0, b2 = 0.82 * a2;
    double sgn0 = ((h4 >> 60) & 1ULL) ? 1.0 : -1.0;
    double sgn1 = ((h4 >> 61) & 1ULL) ? 1.0 : -1.0;
    double d0 = sgn0 * a0 * (0.55 + 0.35 * ov_u20(h4, 20));
    double d1 = ((h4 >> 62) & 1ULL) ? (sgn1 * a1 * (0.35 + 0.30 * ov_u20(h4, 40))) : 0.0;
    double v1 = 8.0 * a0 * a1 * a2 * 0.9351;
    double v_ov = 0.0, lo0 = 0.0, hi0 = 0.0, lo1 = 0.0, hi1 = 0.0, lo2 = 0.0, hi2 = 0.0;
    double vol = v1;
    if (is_twin) {
        lo0 = (-a0 > d0 - b0) ? -a0 : (d0 - b0);
        hi0 = (a0 < d0 + b0) ? a0 : (d0 + b0);
        lo1 = (-a1 > d1 - b1) ? -a1 : (d1 - b1);
        hi1 = (a1 < d1 + b1) ? a1 : (d1 + b1);
        lo2 = (-a2 > -b2) ? -a2 : -b2;
        hi2 = (a2 < b2) ? a2 : b2;
        if (hi0 > lo0 && hi1 > lo1 && hi2 > lo2) {
            v_ov = (hi0 - lo0) * (hi1 - lo1) * (hi2 - lo2);
        }
        vol = v1 + 8.0 * b0 * b1 * b2 - v_ov;
    }
    double a_eq = 0.5 * cbrt(vol);
    double a_min = (a0 < a1) ? a0 : a1; if (a2 < a_min) a_min = a2;
    double a_max = (a0 > a1) ? a0 : a1; if (a2 > a_max) a_max = a2;

    double occ_q = 0.0;
    if (a_min < 0.60 * h_eff) {
        double lo_x = (dx - a_eq > -0.5 * hx) ? (dx - a_eq) : (-0.5 * hx);
        double hi_x = (dx + a_eq <  0.5 * hx) ? (dx + a_eq) : ( 0.5 * hx);
        double lo_y = (dy - a_eq > -0.5 * hy) ? (dy - a_eq) : (-0.5 * hy);
        double hi_y = (dy + a_eq <  0.5 * hy) ? (dy + a_eq) : ( 0.5 * hy);
        double lo_z = (dz - a_eq > -0.5 * hz) ? (dz - a_eq) : (-0.5 * hz);
        double hi_z = (dz + a_eq <  0.5 * hz) ? (dz + a_eq) : ( 0.5 * hz);
        double qx = (hi_x > lo_x) ? ((hi_x - lo_x) / hx) : 0.0;
        double qy = (hi_y > lo_y) ? ((hi_y - lo_y) / hy) : 0.0;
        double qz = (hi_z > lo_z) ? ((hi_z - lo_z) / hz) : 0.0;
        occ_q = qx * qy * qz;
        if (a_max <= 0.35 * h_eff) return occ_q;
    }

    double s1 = sqrt((1.0 - u_q1 > 0.0) ? (1.0 - u_q1) : 0.0);
    double s2 = sqrt((u_q1 > 0.0) ? u_q1 : 0.0);
    double t1 = TWO_PI * u_q2, t2 = TWO_PI * u_q3;
    double qx = s1 * sin(t1), qy = s1 * cos(t1);
    double qz = s2 * sin(t2), qw = s2 * cos(t2);
    double r00 = 1.0 - 2.0*(qy*qy + qz*qz), r01 = 2.0*(qx*qy - qz*qw), r02 = 2.0*(qx*qz + qy*qw);
    double r10 = 2.0*(qx*qy + qz*qw), r11 = 1.0 - 2.0*(qx*qx + qz*qz), r12 = 2.0*(qy*qz - qx*qw);
    double r20 = 2.0*(qx*qz - qy*qw), r21 = 2.0*(qy*qz + qx*qw), r22 = 1.0 - 2.0*(qx*qx + qy*qy);

    double px = -dx, py = -dy, pz = -dz;
    double p0 = r00 * px + r01 * py + r02 * pz;
    double p1 = r10 * px + r11 * py + r12 * pz;
    double p2 = r20 * px + r21 * py + r22 * pz;
    double w0a, w0b, w0c, w1a, w1b, w1c, w2a, w2b, w2c;
    sort3_desc(hx * r00, hy * r01, hz * r02, &w0a, &w0b, &w0c);
    sort3_desc(hx * r10, hy * r11, hz * r12, &w1a, &w1b, &w1c);
    sort3_desc(hx * r20, hy * r21, hz * r22, &w2a, &w2b, &w2c);
    double occ_s = ov_slab(-a0, a0, p0, w0a, w0b, w0c)
                 * ov_slab(-a1, a1, p1, w1a, w1b, w1c)
                 * ov_slab(-a2, a2, p2, w2a, w2b, w2c)
                 * ov_chamfer_slab_occ(p0, p1, p2, a0, a1, a2,
                                       r00, r01, r02, r10, r11, r12, r20, r21, r22,
                                       hx, hy, hz, 1.0,  1.0, 1.0)
                 * ov_chamfer_slab_occ(p0, p1, p2, a0, a1, a2,
                                       r00, r01, r02, r10, r11, r12, r20, r21, r22,
                                       hx, hy, hz, 1.0, -1.0, 1.0);
    if (is_twin) {
        double o2 = ov_slab(d0 - b0, d0 + b0, p0, w0a, w0b, w0c)
                  * ov_slab(d1 - b1, d1 + b1, p1, w1a, w1b, w1c)
                  * ov_slab(-b2, b2, p2, w2a, w2b, w2c);
        double ov = (v_ov > 0.0)
            ? (ov_slab(lo0, hi0, p0, w0a, w0b, w0c)
             * ov_slab(lo1, hi1, p1, w1a, w1b, w1c)
             * ov_slab(lo2, hi2, p2, w2a, w2b, w2c))
            : 0.0;
        occ_s = ov_clamp(occ_s + o2 - ov, 0.0, 1.0);
    }
    if (a_min >= 0.60 * h_eff) return occ_s;
    double t = ov_clamp((a_eq / h_eff - 0.35) / 0.25, 0.0, 1.0);
    return (1.0 - t) * occ_q + t * occ_s;
}

static inline void eval_v3_grain_host_pt(
    uint64_t seed, int host, double xw, double yw, double zw,
    double hx, double hy, double hz, double max_half_um,
    double *out_mu_filled, double *out_occ_eff, double *out_mu_occ_eff
) {
    static const double oct_cells[5] = {40.0, 80.0, 160.0, 320.0, 480.0};
    static const double oct_probs[5] = {
        0.36, 0.4750245815235425, 0.6268018312312714, 0.8270727125166087, 0.90
    };
    V3GrainHostSpec sp = ov_host_spec(host);
    double h_eff = cbrt(hx * hy * hz);
    double h_max = (hx > hy) ? hx : hy; if (hz > h_max) h_max = hz;
    double h_diag = 0.5 * sqrt(hx * hx + hy * hy + hz * hz);
    double occ_tot = 0.0, mu_occ = 0.0;

    for (int o = sp.oct_hi; o >= sp.oct_lo; --o) {
        double rem = 1.0 - occ_tot;
        if (rem <= 1.0e-9) break;
        double c_o = oct_cells[o];
        double p_base = oct_probs[o] * sp.f_density;
        if (p_base <= 1.0e-12) continue;
        double oc_oct = 0.0, mo_oct = 0.0;
        if (c_o < h_eff / 3.0) {
            if (max_half_um > 0.0 && 0.32 * c_o >= max_half_um) continue;
            oc_oct = p_base * 0.2936;
            if (oc_oct > 1.0) oc_oct = 1.0;
            mo_oct = oc_oct * sp.mu_mean_species;
        } else {
            uint64_t h_off = counter_hash_u64_pt(seed, V3_CH_CUBOID, o, 0, 0, 7);
            double ox = ov_u20(h_off, 0) * c_o;
            double oy = ov_u20(h_off, 20) * c_o;
            double oz = ov_u20(h_off, 40) * c_o;
            int64_t ix0 = (int64_t)floor((xw + ox) / c_o);
            int64_t iy0 = (int64_t)floor((yw + oy) / c_o);
            int64_t iz0 = (int64_t)floor((zw + oz) / c_o);
            int r_c = (int)ceil(0.62 + 0.5 * h_max / c_o);
            if (r_c < 1) r_c = 1; else if (r_c > 2) r_c = 2;
            int64_t salt = (int64_t)(100 + o * 10);
            double p_hi = (p_base * 1.75 < 1.0) ? (p_base * 1.75) : 1.0;
            double p_lo = (p_base * 0.25 < 1.0) ? (p_base * 0.25) : 1.0;

            for (int dx_i = -r_c; dx_i <= r_c; ++dx_i) {
                int64_t ix = ix0 + dx_i;
                for (int dy_i = -r_c; dy_i <= r_c; ++dy_i) {
                    int64_t iy = iy0 + dy_i;
                    for (int dz_i = -r_c; dz_i <= r_c; ++dz_i) {
                        int64_t iz = iz0 + dz_i;
                        uint64_t h0 = counter_hash_u64_pt(seed, V3_CH_CUBOID, ix, iy, iz, salt);
                        double u_ex = ov_u20(h0, 0);
                        if (u_ex >= p_hi) continue;
                        uint64_t h1 = counter_hash_u64_pt(seed, V3_CH_CUBOID, ix, iy, iz, salt + 1);
                        double cx = ((double)ix + 0.5 + 0.20 * (2.0 * ov_u20(h0, 20) - 1.0)) * c_o - ox;
                        double cy = ((double)iy + 0.5 + 0.20 * (2.0 * ov_u20(h0, 40) - 1.0)) * c_o - oy;
                        double cz = ((double)iz + 0.5 + 0.20 * (2.0 * ov_u20(h1, 0)  - 1.0)) * c_o - oz;
                        if (u_ex >= p_lo) {
                            double pc = p_base * ov_clump_600_pt(seed, cx, cy, cz);
                            if (pc > 1.0) pc = 1.0;
                            if (u_ex >= pc) continue;
                        }
                        uint64_t h2 = counter_hash_u64_pt(seed, V3_CH_CUBOID, ix, iy, iz, salt + 2);
                        double a0 = c_o * (0.20 + 0.24 * ov_u20(h1, 20));
                        double a1 = c_o * (0.20 + 0.24 * ov_u20(h1, 40));
                        double a2 = c_o * (0.20 + 0.24 * ov_u20(h2, 0));
                        double amax = (a0 > a1) ? a0 : a1; if (a2 > amax) amax = a2;
                        if (max_half_um > 0.0 && amax >= max_half_um) continue;
                        uint64_t h3 = counter_hash_u64_pt(seed, V3_CH_CUBOID, ix, iy, iz, salt + 3);
                        int is_tw = (ov_u20(h3, 20) < 0.20) ? 1 : 0;
                        double r_bnd = sqrt(a0*a0 + a1*a1 + a2*a2) * (is_tw ? 1.85 : 1.0) + h_diag;
                        double dx_w = cx - xw, dy_w = cy - yw, dz_w = cz - zw;
                        if (fabs(dx_w) > r_bnd || fabs(dy_w) > r_bnd || fabs(dz_w) > r_bnd) continue;
                        uint64_t h4 = counter_hash_u64_pt(seed, V3_CH_CUBOID, ix, iy, iz, salt + 4);
                        double occ = ov_cuboid_twin_occ_pt(
                            dx_w, dy_w, dz_w, a0, a1, a2,
                            ov_u20(h2, 20), ov_u20(h2, 40), ov_u20(h3, 0),
                            is_tw, h4, hx, hy, hz, h_eff
                        );
                        if (occ <= 1.0e-9) continue;
                        double u_sp = ov_u20(h3, 40);
                        double u_mu = ov_u20(h4, 0);
                        double mu_g;
                        if (u_sp < sp.p_dark) {
                            mu_g = 0.14 + 0.22 * u_mu;
                        } else if (u_sp < sp.p_ash) {
                            mu_g = 0.95 + 0.75 * u_mu;
                        } else if (u_sp < sp.p_lithic) {
                            mu_g = 1.75 + 1.10 * u_mu;
                        } else {
                            double zn = counter_normal_f64_pt(seed, V3_CH_CUBOID, ix, iy, iz, salt + 5);
                            mu_g = ov_clamp(exp(log(3.6) + 0.30 * zn), 2.75, 5.80);
                        }
                        oc_oct += occ;
                        mo_oct += occ * mu_g;
                    }
                }
            }
        }
        if (oc_oct <= 1.0e-9) continue;
        if (oc_oct > rem) {
            occ_tot = 1.0;
            mu_occ += mo_oct * (rem / oc_oct);
            break;
        }
        occ_tot += oc_oct;
        mu_occ += mo_oct;
    }
    *out_occ_eff = occ_tot;
    *out_mu_occ_eff = mu_occ;
    *out_mu_filled = mu_occ + (1.0 - occ_tot) * sp.mu_matrix;
}

static inline double eval_breccia_grains_mu_pt(
    uint64_t seed, double xw, double yw, double zw, double hx, double hy, double hz, int host
) {
    double mf, oc, mo;
    eval_v3_grain_host_pt(seed, host, xw, yw, zw, hx, hy, hz, 0.0, &mf, &oc, &mo);
    return mf;
}

static inline void eval_pockets_sdf_pt(
    const ScrollParamsC *p, double xw, double yw, double zw,
    double *out_min_d, int16_t *out_idx, int8_t *out_kind, double *out_scale
) {
    double min_d = 1.0e9;
    int16_t best_idx = -1;
    int8_t best_kind = -1;
    double best_sc = 1.0;
    for (int32_t j = 0; j < p->n_pockets; ++j) {
        double dx = xw - p->pk_origin[3*j + 0];
        double dy = yw - p->pk_origin[3*j + 1];
        double dz = zw - p->pk_origin[3*j + 2];
        double s = p->pk_ehat[3*j + 0] * dx + p->pk_ehat[3*j + 1] * dy + p->pk_ehat[3*j + 2] * dz;
        double t = p->pk_that[3*j + 0] * dx + p->pk_that[3*j + 1] * dy + p->pk_that[3*j + 2] * dz;
        double eta = 160.0 * sin(s * 0.0019 + t * 0.0014 + (double)j)
                   + 75.0 * cos(t * 0.0031 - s * 0.0011);
        double ds_w = s - p->pk_s_wall[j];
        if (ds_w < 0.0) ds_w = 0.0;
        double half_t = p->pk_half_t[j];
        double dt_edge = fabs(t) - 0.55 * half_t;
        if (dt_edge < 0.0) dt_edge = 0.0;
        double tan_r = p->pk_tan_rep[j];
        double z_top = p->pk_z_floor[j] - tan_r * ds_w - 0.55 * tan_r * dt_edge + eta;
        double d_s1 = p->pk_s_in[j] - s;
        double d_s2 = s - p->pk_s_out[j];
        double d_s = (d_s1 > d_s2) ? d_s1 : d_s2;
        double d_t = fabs(t) - half_t;
        double d_z1 = p->pk_z_lo[j] - zw;
        double d_z2 = zw - p->pk_z_hi[j];
        double d_z = (d_z1 > d_z2) ? d_z1 : d_z2;
        double d_top = zw - z_top;
        double m1 = (d_s > d_t) ? d_s : d_t;
        double m2 = (d_z > d_top) ? d_z : d_top;
        double d_j = (m1 > m2) ? m1 : m2;
        if (d_j < min_d) {
            min_d = d_j;
            best_idx = (int16_t)j;
            best_kind = (int8_t)p->pk_kind[j];
            best_sc = p->pk_ash_scale[j];
        }
    }
    *out_min_d = min_d;
    *out_idx = best_idx;
    *out_kind = best_kind;
    *out_scale = best_sc;
}

static inline double eval_cavern_overlays_occ_pt(
    const ScrollParamsC *p, int32_t s_cav_id, double xw, double yw, double zw, double vox_eff
) {
    if (s_cav_id < 0) return 0.0;
    double w_aa = (vox_eff > 10.0) ? vox_eff : 10.0;
    double occ = 0.0;

    for (int32_t g = 0; g < p->n_tongues; ++g) {
        if (p->ov_t_cav[g] != s_cav_id) continue;
        double zlo = p->ov_t_zlo[g], zhi = p->ov_t_zhi[g];
        if (zw < zlo - w_aa || zw > zhi + w_aa) continue;
        int32_t n_arcs = p->ov_t_narcs[g];
        double half_t = 0.5 * p->ov_t_thick[g];
        double best_abs = 1.0e9;
        for (int32_t a = 0; a < n_arcs; ++a) {
            int32_t idx = g * 8 + a;
            double cx = p->ov_arc_cx[idx], cy = p->ov_arc_cy[idx];
            double rad = p->ov_arc_r[idx];
            if (rad < 20.0) rad = 20.0;
            double th0 = p->ov_arc_th0[idx], dth = p->ov_arc_dth[idx];
            double th = atan2(yw - cy, xw - cx);
            double mid = th0 + 0.5 * dth;
            double d_ang = atan2(sin(th - mid), cos(th - mid));
            double t_arc = d_ang + 0.5 * dth;
            double lo_a = (dth < 0.0) ? dth : 0.0;
            double hi_a = (dth > 0.0) ? dth : 0.0;
            double t_cl = ov_clamp(t_arc, lo_a, hi_a);
            double th_c = th0 + t_cl;
            double px = cx + rad * cos(th_c);
            double py = cy + rad * sin(th_c);
            double dist = hypot(xw - px, yw - py);
            if (dist < best_abs) best_abs = dist;
        }
        double fz_lo = ov_clamp((zw - zlo) / w_aa + 0.5, 0.0, 1.0);
        double fz_hi = ov_clamp((zhi - zw) / w_aa + 0.5, 0.0, 1.0);
        double fz = (fz_lo < fz_hi) ? fz_lo : fz_hi;
        double occ_g = ov_clamp((half_t - best_abs) / w_aa + 0.5, 0.0, 1.0) * fz;
        if (occ_g > occ) occ = occ_g;
    }

    for (int32_t d = 0; d < p->n_flakes; ++d) {
        if (p->ov_f_cav[d] != s_cav_id) continue;
        double dx = xw - p->ov_f_ctr[3*d + 0];
        double dy = yw - p->ov_f_ctr[3*d + 1];
        double dz = zw - p->ov_f_ctr[3*d + 2];
        const double *rt = &p->ov_f_rot[9*d];
        double a = rt[0]*dx + rt[1]*dy + rt[2]*dz;
        double b = rt[3]*dx + rt[4]*dy + rt[5]*dz;
        double c = rt[6]*dx + rt[7]*dy + rt[8]*dz;
        double ha = p->ov_f_hab[2*d + 0];
        double hb = p->ov_f_hab[2*d + 1];
        if (ha < 50.0) ha = 50.0;
        if (hb < 50.0) hb = 50.0;
        double ang = atan2(b, a);
        double r_jag = 1.0
                     + 0.16 * sin(3.0 * ang + (double)d)
                     + 0.11 * cos(5.0 * ang - 1.3 * (double)d)
                     + 0.06 * sin(7.0 * ang + 2.1 * (double)d);
        double r_el = hypot(a / ha, b / hb);
        double min_h = (ha < hb) ? ha : hb;
        double d_edge = (r_jag - r_el) * min_h;
        double ka = p->ov_f_curv[2*d + 0], kb = p->ov_f_curv[2*d + 1];
        double nd = c - 0.5 * (ka * a * a + kb * b * b);
        double edge_taper = ov_clamp((r_jag - r_el) / 0.35, 0.0, 1.0);
        double half_t = 0.5 * p->ov_f_thick[d] * (0.42 + 0.58 * edge_taper);
        double f_lat = ov_clamp(d_edge / w_aa + 0.5, 0.0, 1.0);
        double f_thk = ov_clamp((half_t - fabs(nd)) / w_aa + 0.5, 0.0, 1.0);
        double occ_d = f_lat * f_thk;
        if (occ_d > occ) occ = occ_d;
    }
    return occ;
}

static inline double eval_exterior_rind_occ_pt(
    const ScrollParamsC *p, uint64_t seed, double phi_ref, double z_ref,
    double d_outside, double d_removed, double vox_eff
) {
    if (!p->ov_rind_enabled) return 0.0;
    double g_lo = p->ov_rind_gap_um;
    double g_hi = g_lo + p->ov_rind_thick_um;
    if (d_outside <= g_lo - 1.5 * vox_eff || d_outside >= g_hi + 1.5 * vox_eff
        || d_removed >= -800.0) {
        return 0.0;
    }
    double xc = 15000.0 * cos(phi_ref);
    double yc = 15000.0 * sin(phi_ref);
    double cov = smooth_3d_field_pt(seed, 501, xc, yc, z_ref, 5500.0, 11000.0, 181);
    double w_cov = ov_clamp((cov - 0.52) / 0.22, 0.0, 1.0);
    if (w_cov <= 0.0) return 0.0;
    double w_aa = (vox_eff > 12.0) ? vox_eff : 12.0;
    double f_lo = ov_clamp((d_outside - g_lo) / w_aa + 0.5, 0.0, 1.0);
    double f_hi = ov_clamp((g_hi - d_outside) / w_aa + 0.5, 0.0, 1.0);
    double f_sh = (f_lo < f_hi) ? f_lo : f_hi;
    return f_sh * w_cov;
}

#endif /* VESUVIUS_SCROLL_OVERLAYS_H */
