/* Exact donor-backed 3D tetrahedral ribbon primitive (V5s).
 *
 * Bit-for-bit C99 mirror of ``src/vesuvius_synth/consolidated/scroll/v5_ribbons.py``.
 * Included by ``scroll_eval.c`` right after ``scroll_v5_kinks.h``.
 */

#ifndef VESUVIUS_SCROLL_V5_RIBBONS_H
#define VESUVIUS_SCROLL_V5_RIBBONS_H

#define V5_RIBBON_INV_SCALE (1.0 / 1024.0)
#define V5_RIBBON_CLIP_EPS 1.0e-11
#define V5_RIBBON_MAX_FACES 12
#define V5_RIBBON_MAX_FVERTS 12
#define V5_RIBBON_MAX_CANDS 64

static const int V5_HEX_TETS[2][5][4] = {
    { {0, 1, 3, 4}, {1, 2, 3, 6}, {1, 5, 6, 4}, {3, 6, 7, 4}, {1, 6, 3, 4} },
    { {0, 1, 2, 5}, {0, 2, 3, 7}, {0, 5, 7, 4}, {2, 6, 7, 5}, {0, 5, 2, 7} },
};

static inline double v5_r_vol6(
    const double a[3], const double b[3], const double c[3], const double d[3]
) {
    double ba[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    double ca[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    double da[3] = {d[0] - a[0], d[1] - a[1], d[2] - a[2]};
    double cx = ba[1] * ca[2] - ba[2] * ca[1];
    double cy = ba[2] * ca[0] - ba[0] * ca[2];
    double cz = ba[0] * ca[1] - ba[1] * ca[0];
    return cx * da[0] + cy * da[1] + cz * da[2];
}

static inline void v5_r_unpack_hex(const int32_t *q_arr, int32_t st0, double v[8][3]) {
    const int32_t *p0 = q_arr + (size_t)st0 * 12;
    const int32_t *p1 = q_arr + (size_t)(st0 + 1) * 12;
    for (int c = 0; c < 4; ++c) {
        v[c][0]     = (double)p0[3 * c + 0] * V5_RIBBON_INV_SCALE;
        v[c][1]     = (double)p0[3 * c + 1] * V5_RIBBON_INV_SCALE;
        v[c][2]     = (double)p0[3 * c + 2] * V5_RIBBON_INV_SCALE;
        v[c + 4][0] = (double)p1[3 * c + 0] * V5_RIBBON_INV_SCALE;
        v[c + 4][1] = (double)p1[3 * c + 1] * V5_RIBBON_INV_SCALE;
        v[c + 4][2] = (double)p1[3 * c + 2] * V5_RIBBON_INV_SCALE;
    }
}

typedef struct {
    int n_faces;
    int nv[V5_RIBBON_MAX_FACES];
    double v[V5_RIBBON_MAX_FACES][V5_RIBBON_MAX_FVERTS][3];
} V5ClipPoly;

static inline int v5_r_clip_poly_axis(
    V5ClipPoly *poly, int axis, double bound, double sign
) {
    int all_in = 1, any_in = 0;
    for (int f = 0; f < poly->n_faces; ++f) {
        for (int i = 0; i < poly->nv[f]; ++i) {
            double d = sign * (poly->v[f][i][axis] - bound);
            if (d < -V5_RIBBON_CLIP_EPS) all_in = 0;
            if (d > V5_RIBBON_CLIP_EPS) any_in = 1;
        }
    }
    if (!any_in) { poly->n_faces = 0; return 0; }
    if (all_in) return 1;

    V5ClipPoly out;
    out.n_faces = 0;
    double cap_raw[32][3];
    int n_cap_raw = 0;

    for (int f = 0; f < poly->n_faces; ++f) {
        int n = poly->nv[f];
        if (n < 3) continue;
        double f_out[V5_RIBBON_MAX_FVERTS][3];
        int no = 0;
        const double *prev = poly->v[f][n - 1];
        double d_prev = sign * (prev[axis] - bound);
        for (int i = 0; i < n; ++i) {
            const double *cur = poly->v[f][i];
            double d_cur = sign * (cur[axis] - bound);
            int in_p = (d_prev >= -V5_RIBBON_CLIP_EPS);
            int in_c = (d_cur >= -V5_RIBBON_CLIP_EPS);
            if (in_p && in_c) {
                if (no < V5_RIBBON_MAX_FVERTS) {
                    f_out[no][0] = cur[0]; f_out[no][1] = cur[1]; f_out[no][2] = cur[2];
                    no++;
                }
            } else if (in_p && !in_c) {
                double t = d_prev / (d_prev - d_cur);
                double hx = prev[0] + t * (cur[0] - prev[0]);
                double hy = prev[1] + t * (cur[1] - prev[1]);
                double hz = prev[2] + t * (cur[2] - prev[2]);
                if (no < V5_RIBBON_MAX_FVERTS) {
                    f_out[no][0] = hx; f_out[no][1] = hy; f_out[no][2] = hz; no++;
                }
                if (n_cap_raw < 32) {
                    cap_raw[n_cap_raw][0] = hx; cap_raw[n_cap_raw][1] = hy;
                    cap_raw[n_cap_raw][2] = hz; n_cap_raw++;
                }
            } else if (!in_p && in_c) {
                double t = d_prev / (d_prev - d_cur);
                double hx = prev[0] + t * (cur[0] - prev[0]);
                double hy = prev[1] + t * (cur[1] - prev[1]);
                double hz = prev[2] + t * (cur[2] - prev[2]);
                if (no < V5_RIBBON_MAX_FVERTS) {
                    f_out[no][0] = hx; f_out[no][1] = hy; f_out[no][2] = hz; no++;
                }
                if (no < V5_RIBBON_MAX_FVERTS) {
                    f_out[no][0] = cur[0]; f_out[no][1] = cur[1]; f_out[no][2] = cur[2]; no++;
                }
                if (n_cap_raw < 32) {
                    cap_raw[n_cap_raw][0] = hx; cap_raw[n_cap_raw][1] = hy;
                    cap_raw[n_cap_raw][2] = hz; n_cap_raw++;
                }
            }
            prev = cur;
            d_prev = d_cur;
        }
        if (no >= 3 && out.n_faces < V5_RIBBON_MAX_FACES) {
            int dst_f = out.n_faces++;
            out.nv[dst_f] = no;
            for (int k = 0; k < no; ++k) {
                out.v[dst_f][k][0] = f_out[k][0];
                out.v[dst_f][k][1] = f_out[k][1];
                out.v[dst_f][k][2] = f_out[k][2];
            }
        }
    }

    /* Deduplicate and CCW-order cap face on clipping plane */
    double cap_u[V5_RIBBON_MAX_FVERTS][3];
    int nu = 0;
    for (int i = 0; i < n_cap_raw; ++i) {
        int dup = 0;
        for (int j = 0; j < nu; ++j) {
            double dx = cap_raw[i][0] - cap_u[j][0];
            double dy = cap_raw[i][1] - cap_u[j][1];
            double dz = cap_raw[i][2] - cap_u[j][2];
            if (dx * dx + dy * dy + dz * dz <= 1.0e-14) { dup = 1; break; }
        }
        if (!dup && nu < V5_RIBBON_MAX_FVERTS) {
            cap_u[nu][0] = cap_raw[i][0];
            cap_u[nu][1] = cap_raw[i][1];
            cap_u[nu][2] = cap_raw[i][2];
            nu++;
        }
    }
    if (nu >= 3 && out.n_faces < V5_RIBBON_MAX_FACES) {
        double cen[3] = {0.0, 0.0, 0.0};
        for (int i = 0; i < nu; ++i) {
            cen[0] += cap_u[i][0]; cen[1] += cap_u[i][1]; cen[2] += cap_u[i][2];
        }
        double inv_n = 1.0 / (double)nu;
        cen[0] *= inv_n; cen[1] *= inv_n; cen[2] *= inv_n;
        int a1 = (axis + 1) % 3;
        int a2 = (axis + 2) % 3;
        if (sign > 0.0) { int tmp = a1; a1 = a2; a2 = tmp; }
        double ang[V5_RIBBON_MAX_FVERTS];
        int ord[V5_RIBBON_MAX_FVERTS];
        for (int i = 0; i < nu; ++i) {
            ang[i] = atan2(cap_u[i][a2] - cen[a2], cap_u[i][a1] - cen[a1]);
            ord[i] = i;
        }
        for (int i = 1; i < nu; ++i) {
            int ki = ord[i];
            double ka = ang[ki];
            int j = i - 1;
            while (j >= 0 && ang[ord[j]] > ka) {
                ord[j + 1] = ord[j];
                j--;
            }
            ord[j + 1] = ki;
        }
        int dst_f = out.n_faces++;
        out.nv[dst_f] = nu;
        for (int i = 0; i < nu; ++i) {
            int idx = ord[i];
            out.v[dst_f][i][0] = cap_u[idx][0];
            out.v[dst_f][i][1] = cap_u[idx][1];
            out.v[dst_f][i][2] = cap_u[idx][2];
        }
    }
    *poly = out;
    return (poly->n_faces >= 4) ? 1 : 0;
}

static inline double v5_r_clip_tet_aabb_vol(
    const double a[3], const double b[3], const double c[3], const double d[3],
    const double b_lo[3], const double b_hi[3]
) {
    double vol6 = v5_r_vol6(a, b, c, d);
    if (vol6 <= EPS) return 0.0;
    int all_inside = 1;
    for (int ax = 0; ax < 3; ++ax) {
        double lo = a[ax], hi = a[ax];
        if (b[ax] < lo) lo = b[ax]; else if (b[ax] > hi) hi = b[ax];
        if (c[ax] < lo) lo = c[ax]; else if (c[ax] > hi) hi = c[ax];
        if (d[ax] < lo) lo = d[ax]; else if (d[ax] > hi) hi = d[ax];
        if (hi <= b_lo[ax] || lo >= b_hi[ax]) return 0.0;
        if (lo < b_lo[ax] || hi > b_hi[ax]) all_inside = 0;
    }
    if (all_inside) return vol6 / 6.0;

    V5ClipPoly poly;
    poly.n_faces = 4;
    poly.nv[0] = 3; poly.nv[1] = 3; poly.nv[2] = 3; poly.nv[3] = 3;
    for (int j = 0; j < 3; ++j) {
        poly.v[0][0][j] = a[j]; poly.v[0][1][j] = c[j]; poly.v[0][2][j] = b[j];
        poly.v[1][0][j] = a[j]; poly.v[1][1][j] = b[j]; poly.v[1][2][j] = d[j];
        poly.v[2][0][j] = b[j]; poly.v[2][1][j] = c[j]; poly.v[2][2][j] = d[j];
        poly.v[3][0][j] = c[j]; poly.v[3][1][j] = a[j]; poly.v[3][2][j] = d[j];
    }
    if (!v5_r_clip_poly_axis(&poly, 0, b_lo[0],  1.0)) return 0.0;
    if (!v5_r_clip_poly_axis(&poly, 0, b_hi[0], -1.0)) return 0.0;
    if (!v5_r_clip_poly_axis(&poly, 1, b_lo[1],  1.0)) return 0.0;
    if (!v5_r_clip_poly_axis(&poly, 1, b_hi[1], -1.0)) return 0.0;
    if (!v5_r_clip_poly_axis(&poly, 2, b_lo[2],  1.0)) return 0.0;
    if (!v5_r_clip_poly_axis(&poly, 2, b_hi[2], -1.0)) return 0.0;

    const double *ref = poly.v[0][0];
    double v6_sum = 0.0;
    for (int f = 0; f < poly.n_faces; ++f) {
        const double *v0 = poly.v[f][0];
        double p0[3] = {v0[0] - ref[0], v0[1] - ref[1], v0[2] - ref[2]};
        for (int i = 1; i < poly.nv[f] - 1; ++i) {
            const double *v1 = poly.v[f][i];
            const double *v2 = poly.v[f][i + 1];
            double p1[3] = {v1[0] - ref[0], v1[1] - ref[1], v1[2] - ref[2]};
            double p2[3] = {v2[0] - ref[0], v2[1] - ref[1], v2[2] - ref[2]};
            double cx = p0[1] * p1[2] - p0[2] * p1[1];
            double cy = p0[2] * p1[0] - p0[0] * p1[2];
            double cz = p0[0] * p1[1] - p0[1] * p1[0];
            v6_sum += cx * p2[0] + cy * p2[1] + cz * p2[2];
        }
    }
    return (v6_sum > EPS) ? (v6_sum / 6.0) : 0.0;
}

static inline int v5_r_collect_cands(
    const double origin[3], double cell_um, int32_t nx, int32_t ny, int32_t nz,
    const int32_t *cell_off, const int32_t *seg_ids,
    const double b_lo[3], const double b_hi[3],
    int32_t out_cands[V5_RIBBON_MAX_CANDS]
) {
    if (nx <= 0 || ny <= 0 || nz <= 0) return 0;
    double inv = 1.0 / cell_um;
    int32_t ix0 = (int32_t)floor((b_lo[0] - origin[0]) * inv);
    int32_t iy0 = (int32_t)floor((b_lo[1] - origin[1]) * inv);
    int32_t iz0 = (int32_t)floor((b_lo[2] - origin[2]) * inv);
    int32_t ix1 = (int32_t)floor((b_hi[0] - origin[0]) * inv);
    int32_t iy1 = (int32_t)floor((b_hi[1] - origin[1]) * inv);
    int32_t iz1 = (int32_t)floor((b_hi[2] - origin[2]) * inv);
    if (ix0 < 0) ix0 = 0;
    if (iy0 < 0) iy0 = 0;
    if (iz0 < 0) iz0 = 0;
    if (ix1 >= nx) ix1 = nx - 1;
    if (iy1 >= ny) iy1 = ny - 1;
    if (iz1 >= nz) iz1 = nz - 1;
    if (ix1 < ix0 || iy1 < iy0 || iz1 < iz0) return 0;

    int nc = 0;
    for (int32_t iz = iz0; iz <= iz1; ++iz) {
        int32_t bz = iz * ny * nx;
        for (int32_t iy = iy0; iy <= iy1; ++iy) {
            int32_t by = bz + iy * nx;
            for (int32_t ix = ix0; ix <= ix1; ++ix) {
                int32_t cid = by + ix;
                int32_t s0 = cell_off[cid];
                int32_t s1 = cell_off[cid + 1];
                for (int32_t k = s0; k < s1; ++k) {
                    int32_t seg = seg_ids[k];
                    int dup = 0;
                    for (int j = 0; j < nc; ++j) {
                        if (out_cands[j] == seg) { dup = 1; break; }
                    }
                    if (!dup && nc < V5_RIBBON_MAX_CANDS) {
                        out_cands[nc++] = seg;
                    }
                }
            }
        }
    }
    return nc;
}

static inline double v5_r_src_cut_frac_box(
    const V5StackParamsC *v5,
    double xw, double yw, double zw, double hx, double hy, double hz,
    int64_t k_wrap, int ply_kind
) {
    if (v5 == NULL || !v5->enabled || v5->r_n_segs <= 0) return 0.0;
    double b_lo[3] = {xw - 0.5 * hx, yw - 0.5 * hy, zw - 0.5 * hz};
    double b_hi[3] = {xw + 0.5 * hx, yw + 0.5 * hy, zw + 0.5 * hz};
    int32_t cands[V5_RIBBON_MAX_CANDS];
    int nc = v5_r_collect_cands(
        v5->r_sg_orig, v5->r_sg_cell, v5->r_sg_nx, v5->r_sg_ny, v5->r_sg_nz,
        v5->r_sg_off, v5->r_sg_ids, b_lo, b_hi, cands
    );
    if (nc == 0) return 0.0;
    double vol_sum = 0.0;
    for (int ic = 0; ic < nc; ++ic) {
        int32_t seg = cands[ic];
        int32_t sid = v5->r_seg_strip[seg];
        if ((int64_t)v5->r_src_wrap[sid] != k_wrap || (int)v5->r_ply_kind[sid] != ply_kind) {
            continue;
        }
        const double *slo = v5->r_seg_slo + 3 * seg;
        const double *shi = v5->r_seg_shi + 3 * seg;
        if (b_hi[0] <= slo[0] || b_lo[0] >= shi[0]
            || b_hi[1] <= slo[1] || b_lo[1] >= shi[1]
            || b_hi[2] <= slo[2] || b_lo[2] >= shi[2]) {
            continue;
        }
        double sv[8][3];
        v5_r_unpack_hex(v5->r_src_q, v5->r_seg_st0[seg], sv);
        int par = (int)(v5->r_seg_par[seg] & 1);
        for (int t = 0; t < 5; ++t) {
            const int *ti = V5_HEX_TETS[par][t];
            vol_sum += v5_r_clip_tet_aabb_vol(
                sv[ti[0]], sv[ti[1]], sv[ti[2]], sv[ti[3]], b_lo, b_hi
            );
        }
    }
    double f = vol_sum / ((hx * hy * hz > EPS) ? (hx * hy * hz) : EPS);
    return (f > 1.0) ? 1.0 : f;
}

static inline void v5_r_dst_mu_and_frac_box(
    const V5StackParamsC *v5,
    double xw, double yw, double zw, double hx, double hy, double hz,
    double c_mu_scale,
    double *out_mu, double *out_frac
) {
    *out_mu = 0.0;
    *out_frac = 0.0;
    if (v5 == NULL || !v5->enabled || v5->r_n_segs <= 0) return;
    double b_lo[3] = {xw - 0.5 * hx, yw - 0.5 * hy, zw - 0.5 * hz};
    double b_hi[3] = {xw + 0.5 * hx, yw + 0.5 * hy, zw + 0.5 * hz};
    int32_t cands[V5_RIBBON_MAX_CANDS];
    int nc = v5_r_collect_cands(
        v5->r_dg_orig, v5->r_dg_cell, v5->r_dg_nx, v5->r_dg_ny, v5->r_dg_nz,
        v5->r_dg_off, v5->r_dg_ids, b_lo, b_hi, cands
    );
    if (nc == 0) return;
    double inv_vol = 1.0 / ((hx * hy * hz > EPS) ? (hx * hy * hz) : EPS);
    double mu_acc = 0.0;
    double frac_acc = 0.0;
    for (int ic = 0; ic < nc; ++ic) {
        int32_t seg = cands[ic];
        const double *dlo = v5->r_seg_dlo + 3 * seg;
        const double *dhi = v5->r_seg_dhi + 3 * seg;
        if (b_hi[0] <= dlo[0] || b_lo[0] >= dhi[0]
            || b_hi[1] <= dlo[1] || b_lo[1] >= dhi[1]
            || b_hi[2] <= dlo[2] || b_lo[2] >= dhi[2]) {
            continue;
        }
        int32_t st0 = v5->r_seg_st0[seg];
        int par = (int)(v5->r_seg_par[seg] & 1);
        double sv[8][3], dv[8][3];
        v5_r_unpack_hex(v5->r_src_q, st0, sv);
        v5_r_unpack_hex(v5->r_dst_q, st0, dv);
        double rho_seg = 0.5 * ((double)v5->r_rho_src[st0] + (double)v5->r_rho_src[st0 + 1]) * c_mu_scale;
        for (int t = 0; t < 5; ++t) {
            const int *ti = V5_HEX_TETS[par][t];
            double v_clip = v5_r_clip_tet_aabb_vol(
                dv[ti[0]], dv[ti[1]], dv[ti[2]], dv[ti[3]], b_lo, b_hi
            );
            if (v_clip <= EPS) continue;
            double v6_dst = v5_r_vol6(dv[ti[0]], dv[ti[1]], dv[ti[2]], dv[ti[3]]);
            double v6_src = v5_r_vol6(sv[ti[0]], sv[ti[1]], sv[ti[2]], sv[ti[3]]);
            if (v6_dst <= EPS || v6_src <= EPS) continue;
            double f_i = v_clip * inv_vol;
            double rho_dst = rho_seg * (v6_src / v6_dst);
            mu_acc += f_i * rho_dst;
            frac_acc += f_i;
        }
    }
    *out_mu = mu_acc;
    *out_frac = (frac_acc > 1.0) ? 1.0 : frac_acc;
}

static inline int v5_r_dst_has_overlap_pt(
    const V5StackParamsC *v5, double xw, double yw, double zw, double pad_um
) {
    if (v5 == NULL || !v5->enabled || v5->r_n_segs <= 0) return 0;
    double mu_t = 0.0, frac_t = 0.0;
    double edge = 2.0 * pad_um;
    v5_r_dst_mu_and_frac_box(v5, xw, yw, zw, edge, edge, edge, 1.0, &mu_t, &frac_t);
    return (frac_t > 1.0e-5) ? 1 : 0;
}

#endif /* VESUVIUS_SCROLL_V5_RIBBONS_H */
