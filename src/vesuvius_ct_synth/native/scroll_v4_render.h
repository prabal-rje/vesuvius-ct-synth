/*
 * V4 Shattered-Slab Box-Integrated CT Renderer (C99).
 *
 * Bit-for-bit mirror of consolidated/scan/v4_render.py:
 *   - Evaluates continuous V4 closing-mask fraction f_M via plane_box_cdf_sorted.
 *   - Integrates uniform shared-beta wrap slots (ZERO V3 S/B/crumple/hinge/staircase/tongues!).
 *   - Reuses v3_eval_one_ply_discrete_mu_pt, v3_eval_gap_fibers_mu_pt, and cupping/rings.
 */

#ifndef VESUVIUS_SCROLL_V4_RENDER_H
#define VESUVIUS_SCROLL_V4_RENDER_H

static inline void v4_render_one_point_leaf(
    const ScrollParamsC *p, double xw, double yw, double zw,
    double hx, double hy, double hz,
    int inc_cupping, int inc_micro, int inc_minerals, int use_marginal,
    double *out_y, double *out_fm, int *out_need_ref
) {
    *out_need_ref = 0;

    V4PointEvalC v4;
    v4_eval_one_point(p, xw, yw, zw, &v4);

    /* Export mask box coverage f_M */
    double gen = sqrt(
        v4.export_grad[0] * v4.export_grad[0]
        + v4.export_grad[1] * v4.export_grad[1]
        + v4.export_grad[2] * v4.export_grad[2]
    );
    if (gen < EPS) gen = EPS;
    double ma, mb, mc;
    sort3_desc(
        hx * fabs(v4.export_grad[0]) / gen,
        hy * fabs(v4.export_grad[1]) / gen,
        hz * fabs(v4.export_grad[2]) / gen,
        &ma, &mb, &mc
    );
    double fm = plane_box_cdf_sorted(0.0, v4.export_e_um, ma, mb, mc);
    double vox_diag = sqrt(hx * hx + hy * hy + hz * hz);
    double r_trig = (p->is_pancake ? 1.15 : 1.55) * vox_diag;
    double void_wd = (v4.d_mat_um < v4.world_wall_dist_um) ? v4.d_mat_um : v4.world_wall_dist_um;
    if (fabs(v4.export_e_um) < r_trig) {
        *out_need_ref = 1;
    }
    if (fm <= 1.0e-7) {
        *out_y = 0.0;
        *out_fm = 0.0;
        return;
    }
    if ((v4.is_material && (v4.wall_dist_um < r_trig || v4.intact.r_ref.v < 7000.0))
        || (!v4.is_material && void_wd < r_trig)) {
        *out_need_ref = 1;
    }

    double mu_total = 0.0;
    uint64_t seed = (uint64_t)p->seed;
    const V4ShardsParamsC *v4s = p->v4;
    double h_eff = cbrt(hx * hy * hz);
    if (v4.is_material) {
        const double *gl = v4.intact.lam.g;
        const double *gp = v4.intact.phi_ref.g;
        const double *gz = v4.intact.z_ref.g;
        double lam = v4.intact.lam.v;
        double phi = v4.intact.phi_ref.v;
        double r_ref = v4.intact.r_ref.v;
        double z_ref = v4.intact.z_ref.v;

        double gln = sqrt(gl[0] * gl[0] + gl[1] * gl[1] + gl[2] * gl[2]);
        if (gln < EPS) gln = EPS;
        double d_pitch = 1.0 / gln;
        double w_tot_turns = (hx * fabs(gl[0]) + hy * fabs(gl[1]) + hz * fabs(gl[2]));
        int k_span = (int)ceil(0.5 * w_tot_turns + 45.0 * gln + 0.5);
        if (k_span < 1) k_span = 1;
        if (k_span > 6) k_span = 6;

        int64_t k_center = (int64_t)llround(lam);
        double r_eff_u = (r_ref > 500.0) ? r_ref : 500.0;
        double gu[3] = {r_eff_u * gp[0], r_eff_u * gp[1], r_eff_u * gp[2]};
        double gv[3] = {gz[0], gz[1], gz[2]};
        double x_ref = r_ref * cos(phi);
        double y_ref = r_ref * sin(phi);
        double f_comp = smooth_3d_field_pt(seed, 301, x_ref, y_ref, z_ref, 3600.0, 4800.0, 41);

        double cr_tw, sr_tw, cv_tw, sv_tw;
        v3_ply_twist_sincos_pt(seed, &cr_tw, &sr_tw, &cv_tw, &sv_tw);
        double vs_r[3] = {
            hx * (-sr_tw * gu[0] + cr_tw * gv[0]),
            hy * (-sr_tw * gu[1] + cr_tw * gv[1]),
            hz * (-sr_tw * gu[2] + cr_tw * gv[2])
        };
        double vt_r[3] = {
            hx * (cr_tw * gu[0] + sr_tw * gv[0]),
            hy * (cr_tw * gu[1] + sr_tw * gv[1]),
            hz * (cr_tw * gu[2] + sr_tw * gv[2])
        };
        double vs_v[3] = {
            hx * (cv_tw * gu[0] + sv_tw * gv[0]),
            hy * (cv_tw * gu[1] + sv_tw * gv[1]),
            hz * (cv_tw * gu[2] + sv_tw * gv[2])
        };
        double vt_v[3] = {
            hx * (-sv_tw * gu[0] + cv_tw * gv[0]),
            hy * (-sv_tw * gu[1] + cv_tw * gv[1]),
            hz * (-sv_tw * gu[2] + cv_tw * gv[2])
        };
        double wsr_a, wsr_b, wsr_c, wtr_a, wtr_b, wtr_c;
        double wsv_a, wsv_b, wsv_c, wtv_a, wtv_b, wtv_c;
        sort3_desc(vs_r[0], vs_r[1], vs_r[2], &wsr_a, &wsr_b, &wsr_c);
        sort3_desc(vt_r[0], vt_r[1], vt_r[2], &wtr_a, &wtr_b, &wtr_c);
        sort3_desc(vs_v[0], vs_v[1], vs_v[2], &wsv_a, &wsv_b, &wsv_c);
        sort3_desc(vt_v[0], vt_v[1], vt_v[2], &wtv_a, &wtv_b, &wtv_c);

        double b_arr[14], bp_arr[14], bz_arr[14];
        int n_edges = 2 * k_span + 2;
        for (int i = 0; i < n_edges; ++i) {
            int64_t kh = k_center - k_span + i;
            double th_h = TWO_PI * ((double)kh - 0.5) + phi;
            double bv, bp, bz;
            eval_shared_beta_grad_pt(seed, kh, th_h, z_ref, &bv, &bp, &bz);
            b_arr[i] = ((double)kh - 0.5) + bv;
            bp_arr[i] = bp;
            bz_arr[i] = bz;
        }

        double mu_sum = 0.0;
        for (int i = 0; i < 2 * k_span + 1; ++i) {
            int64_t k_nb = k_center - k_span + i;
            if (k_nb < 0 || k_nb >= p->n_turns) continue;
            double lam_lo = b_arr[i];
            double lam_hi = b_arr[i + 1];
            double dm_dp = 0.5 * (bp_arr[i] + bp_arr[i + 1]);
            double dm_dz = 0.5 * (bz_arr[i] + bz_arr[i + 1]);
            double gs[3] = {
                gl[0] - dm_dp * gp[0] - dm_dz * gz[0],
                gl[1] - dm_dp * gp[1] - dm_dz * gz[1],
                gl[2] - dm_dp * gp[2] - dm_dz * gz[2]
            };
            double gsn = sqrt(gs[0] * gs[0] + gs[1] * gs[1] + gs[2] * gs[2]);
            if (gsn < EPS) gsn = EPS;
            double d_p = 1.0 / gsn;
            double nh[3] = {gs[0] * d_p, gs[1] * d_p, gs[2] * d_p};
            double vn[3] = {hx * nh[0], hy * nh[1], hz * nh[2]};
            double wna, wnb, wnc;
            sort3_desc(vn[0], vn[1], vn[2], &wna, &wnb, &wnc);
            double w_slot = (lam_hi - lam_lo) * d_p;
            if (w_slot < 5.0) w_slot = 5.0;

            double th_nb = TWO_PI * (double)k_nb + phi;
            double u_nb = arc_length_u_pt(p, th_nb);
            double a_lo, t_p, w_dl, mu_ply, cr_att;
            eval_wrap_compartments_pt(
                p, k_nb, u_nb, z_ref, w_slot, 0.0, 0.0, r_ref, f_comp,
                &a_lo, &t_p, &w_dl, &mu_ply, &cr_att
            );
            {
                double w_air_old = w_slot - 2.0 * t_p - w_dl;
                if (w_air_old < 0.0) w_air_old = 0.0;
                double frac_old = (w_air_old > 1.0e-6) ? (a_lo / w_air_old) : 0.5;
                if (!p->is_pancake) {
                    double gap_min_v4 = (12.0 < 0.12 * w_slot) ? 12.0 : (0.12 * w_slot);
                    double t_cap_v4 = 0.5 * (w_slot - w_dl - gap_min_v4);
                    if (t_cap_v4 < 0.5) t_cap_v4 = 0.5;
                    double t_p_sc = 1.38 * t_p;
                    t_p = (t_p_sc < t_cap_v4) ? t_p_sc : t_cap_v4;
                } else {
                    double gap_min_p = (6.0 < 0.06 * w_slot) ? 6.0 : (0.06 * w_slot);
                    double t_cap_p = 0.5 * (w_slot - w_dl - gap_min_p);
                    if (t_cap_p < 0.5) t_cap_p = 0.5;
                    double t_p_sc = 1.26 * t_p;
                    t_p = (t_p_sc < t_cap_p) ? t_p_sc : t_cap_p;
                }
                double w_air_new = w_slot - 2.0 * t_p - w_dl;
                if (w_air_new < 0.0) w_air_new = 0.0;
                a_lo = w_air_new * (0.19 + 0.62 * frac_old);
            }
            double base_n = lam_lo * d_p;
            double center_n = lam * d_p;
            double f_slot = eval_q_slab_sorted(
                base_n, base_n + w_slot, center_n, wna, wnb, wnc, p, use_marginal
            );
            if (fabs(f_slot) <= 1.0e-9) continue;
            double f_r = eval_q_slab_sorted(
                base_n + a_lo, base_n + a_lo + t_p, center_n, wna, wnb, wnc, p, use_marginal
            );
            double f_v = eval_q_slab_sorted(
                base_n + a_lo + t_p + w_dl, base_n + a_lo + 2.0 * t_p + w_dl,
                center_n, wna, wnb, wnc, p, use_marginal
            );
            double fmr = 1.0, fbr = 1.0, fmv = 1.0, fbv = 1.0;
            if (v4s->enable_v4_damage) {
                v4_eval_fray_keeps_pt(
                    seed, v4.block_m, k_nb, u_nb, z_ref, v4.wall_dist_um,
                    (double)v4s->l_damage[v4.block_m], (double)v4s->l_enclosure[v4.block_m],
                    h_eff, p->is_pancake, &fmr, &fbr, &fmv, &fbv
                );
            }
            double mu_base = p->is_pancake ? (1.12 * mu_ply * cr_att) : (1.16 * mu_ply * cr_att);
            double mu_cap = p->is_pancake ? 1.10 : 1.20;
            if (mu_base > mu_cap) mu_base = mu_cap;
            if (inc_micro) {
                double sr_c = -u_nb * sr_tw + z_ref * cr_tw;
                double tr_c =  u_nb * cr_tw + z_ref * sr_tw;
                double sv_c =  u_nb * cv_tw + z_ref * sv_tw;
                double tv_c = -u_nb * sv_tw + z_ref * cv_tw;
                double mu_r = v4_eval_one_ply_discrete_mu_pt(
                    p, seed, p->is_pancake, 0, sr_c, tr_c,
                    vs_r, wsr_a, wsr_b, wsr_c, vt_r, wtr_a, wtr_b, wtr_c,
                    base_n + a_lo, base_n + a_lo + t_p, center_n,
                    vn, wna, wnb, wnc, f_r, mu_base, use_marginal, fmr, fbr
                );
                double mu_v = v4_eval_one_ply_discrete_mu_pt(
                    p, seed, p->is_pancake, 1, sv_c, tv_c,
                    vs_v, wsv_a, wsv_b, wsv_c, vt_v, wtv_a, wtv_b, wtv_c,
                    base_n + a_lo + t_p + w_dl, base_n + a_lo + 2.0 * t_p + w_dl, center_n,
                    vn, wna, wnb, wnc, f_v, mu_base, use_marginal, fmv, fbv
                );
                double mu_gap = 0.0;
                double f_gap = f_slot - (f_r + f_v);
                if (f_gap > 1.0e-5) {
                    double j_inv[3][3];
                    if (v3_invert_3x3(gu, gv, nh, j_inv)) {
                        double a_hi = w_slot - a_lo - 2.0 * t_p - w_dl;
                        if (a_hi < 0.0) a_hi = 0.0;
                        if (a_lo > 8.0 && v3_slab_frac_1d(base_n, base_n + a_lo, center_n, wna, wnb, wnc) > 1.0e-6) {
                            mu_gap += v3_eval_gap_fibers_mu_pt(
                                seed, p->is_pancake, u_nb, z_ref, center_n - base_n,
                                a_lo, mu_base, j_inv, hx, hy, hz, 0
                            );
                        }
                        if (a_hi > 8.0 && v3_slab_frac_1d(base_n + w_slot - a_hi, base_n + w_slot, center_n, wna, wnb, wnc) > 1.0e-6) {
                            mu_gap += v3_eval_gap_fibers_mu_pt(
                                seed, p->is_pancake, u_nb, z_ref, center_n - (base_n + w_slot - a_hi),
                                a_hi, mu_base, j_inv, hx, hy, hz, 1
                            );
                        }
                        if (w_dl > 8.0 && v3_slab_frac_1d(base_n + a_lo + t_p, base_n + a_lo + t_p + w_dl, center_n, wna, wnb, wnc) > 1.0e-6) {
                            mu_gap += v3_eval_gap_fibers_mu_pt(
                                seed, p->is_pancake, u_nb, z_ref, center_n - (base_n + a_lo + t_p),
                                w_dl, mu_base, j_inv, hx, hy, hz, 2
                            );
                        }
                    }
                }
                mu_sum += mu_r + mu_v + mu_gap;
            } else {
                mu_sum += (f_r * fmr + f_v * fmv) * mu_base;
            }
        }
        (void)d_pitch;
        mu_total = mu_sum;
    } else if (v4s->enable_v4_damage) {
        int32_t lw = v4.leaf_w;
        double dmg_l = (double)v4s->l_damage[lw];
        double f_min = 0.0, mu_min = 0.0;
        if (inc_minerals) {
            v4_eval_void_minerals_pt(
                seed, p->is_pancake, v4.void_kind, lw,
                xw, yw, zw, hx, hy, hz,
                v4.d_mat_um, v4.wall_normal, v4.crack_gap_um, v4.crack_node_id,
                v4s->gravity_dir, v4s->l_bbox_lo + 3 * lw, v4s->l_bbox_hi + 3 * lw,
                (double)v4s->l_fill_frac[lw], dmg_l, p->height_um, p->rot_axis_y_um,
                &f_min, &mu_min
            );
        }
        double mu_wisp = v4_eval_void_wisps_and_scraps_pt(
            seed, p->is_pancake, v4.void_kind,
            xw, yw, zw, v4.d_mat_um, v4.wall_normal, dmg_l, h_eff, p->c_mu_scale
        );
        mu_total = f_min * mu_min + (1.0 - f_min) * mu_wisp;
    }

    double y_val = p->window_offset_w0 + p->window_gain_wg * mu_total;
    if (inc_cupping) {
        double vox_eff = cbrt(hx * hy * hz);
        double dxr = xw - p->rot_axis_x_um;
        double dyr = yw - p->rot_axis_y_um;
        double rum = hypot(dxr, dyr);
        double rn = rum / ((0.5 * p->fov_x_um > 1.0) ? (0.5 * p->fov_x_um) : 1.0);
        if (rn > 1.5) rn = 1.5;
        double zn = zw / ((p->height_um > 1.0) ? p->height_um : 1.0);
        if (zn < 0.0) zn = 0.0; else if (zn > 1.0) zn = 1.0;
        double sgn = ((p->seed & 1) == 0) ? 1.0 : -1.0;
        y_val += p->cupping_amp_u8 * (0.55 * (rn * rn - 0.35) + 0.35 * sgn * sin(M_PI * (zn - 0.3)));

        double rpitch = p->voxel_um_l0 * 2.0;
        int n_sub = (int)llround(vox_eff / rpitch);
        if (n_sub < 1) n_sub = 1; else if (n_sub > 16) n_sub = 16;
        double acc_r = 0.0;
        for (int j = 0; j < n_sub; ++j) {
            double off = (((double)j + 0.5) / (double)n_sub - 0.5) * vox_eff;
            double rb = (rum + off) / rpitch;
            int64_t ir = (int64_t)floor(rb);
            double fr = rb - (double)ir;
            double wr = fr * fr * (3.0 - 2.0 * fr);
            double v0 = counter_normal_f64_pt(seed, 102, ir, 0, 0, 0);
            double v1 = counter_normal_f64_pt(seed, 102, ir + 1, 0, 0, 0);
            acc_r += v0 + wr * (v1 - v0);
        }
        y_val += (acc_r / (double)n_sub) * p->ring_sd_u8;
    }

    *out_y = y_val;
    *out_fm = fm;
}

static inline void v4_render_one_point_rec(
    const ScrollParamsC *p, double xw, double yw, double zw,
    double hx, double hy, double hz,
    int inc_cupping, int inc_micro, int inc_minerals, int use_marginal,
    int depth, double *out_y, double *out_fm, int *out_need_ref
) {
    double y0, fm0;
    int nr = 0;
    v4_render_one_point_leaf(
        p, xw, yw, zw, hx, hy, hz,
        inc_cupping, inc_micro, inc_minerals, use_marginal,
        &y0, &fm0, &nr
    );
    double vox_eff = cbrt(hx * hy * hz);
    if (nr && vox_eff >= 48.0 && depth < 1) {
        double acc_ym = 0.0, acc_m = 0.0;
        for (int oz = -1; oz <= 1; oz += 2) {
            for (int oy = -1; oy <= 1; oy += 2) {
                for (int ox = -1; ox <= 1; ox += 2) {
                    double sy, sm;
                    int dummy = 0;
                    v4_render_one_point_rec(
                        p,
                        xw + 0.25 * (double)ox * hx,
                        yw + 0.25 * (double)oy * hy,
                        zw + 0.25 * (double)oz * hz,
                        0.5 * hx, 0.5 * hy, 0.5 * hz,
                        inc_cupping, inc_micro, inc_minerals, use_marginal,
                        depth + 1, &sy, &sm, &dummy
                    );
                    acc_ym += sy * sm;
                    acc_m += sm;
                }
            }
        }
        double mm = acc_m / 8.0;
        *out_fm = mm;
        *out_y = (mm > EPS) ? ((acc_ym / 8.0) / mm) : 0.0;
        *out_need_ref = 0;
        return;
    }
    *out_y = y0;
    *out_fm = fm0;
    *out_need_ref = nr;
}

static inline void v4_render_one_point(
    const ScrollParamsC *p, double xw, double yw, double zw,
    double hx, double hy, double hz,
    int inc_cupping, int inc_micro, int inc_minerals, int use_marginal,
    double *out_y, double *out_fm, int *out_need_ref
) {
    v4_render_one_point_rec(
        p, xw, yw, zw, hx, hy, hz,
        inc_cupping, inc_micro, inc_minerals, use_marginal,
        0, out_y, out_fm, out_need_ref
    );
}

#endif /* VESUVIUS_SCROLL_V4_RENDER_H */
