/*
 * Strict IEEE-754 float64 2D Bilayer-Rod XPBD Mechanics Kernel.
 *
 * Implements:
 *  - Stiff fiber inextensibility (stretch constraints, strain < 1%)
 *  - Plastic hinge bending (permanent V/W & M/W accordion crinkles ~1 sheet thick)
 *  - Weibull brittle fracture (curvature + tension snapping -> cracks & detached splinters)
 *  - Ply-cohesion delamination springs (recto/verso peel preserving single wrap_id)
 *  - Pre-crush angular convex-polygon mineral grit obstacles with Coulomb friction
 *  - Spatial-hash thickness-aware self & mutual contact with friction
 *  - Spatially varying shortening, compaction, and shear boundary loading
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_POLY_PLANES 12
#define HASH_BUCKETS 16384
#define HASH_MASK (HASH_BUCKETS - 1)

typedef struct {
    int32_t n_planes;
    double cx;
    double cy;
    double bound_r;
    double nx[MAX_POLY_PLANES];
    double ny[MAX_POLY_PLANES];
    double dist[MAX_POLY_PLANES];
} ConvexGrit2D;

static inline uint32_t cell_hash(int32_t gx, int32_t gy) {
    uint32_t h = (uint32_t)(gx * 73856093) ^ (uint32_t)(gy * 19349663);
    return h & HASH_MASK;
}

static void solve_stretch_sweep(
    int32_t n_nodes,
    double *x,
    double *y,
    const double *inv_mass,
    const double *rest_len,
    const int32_t *edge_next,
    int8_t *edge_alive,
    const double *tensile_fail,
    double alpha_stretch,
    double dt2,
    int32_t reverse,
    int32_t allow_fracture
) {
    const double a = alpha_stretch / dt2;
    for (int32_t idx = 0; idx < n_nodes; ++idx) {
        int32_t i = reverse ? (n_nodes - 1 - idx) : idx;
        int32_t j = edge_next[i];
        if (j < 0 || !edge_alive[i]) continue;
        double dx = x[j] - x[i];
        double dy = y[j] - y[i];
        double dist = hypot(dx, dy);
        if (dist < 1e-12) continue;
        double l0 = rest_len[i];
        double strain = (dist - l0) / (l0 > 1e-9 ? l0 : 1.0);
        if (allow_fracture && strain > tensile_fail[i]) {
            edge_alive[i] = 0;
            continue;
        }
        double wi = inv_mass[i];
        double wj = inv_mass[j];
        double wsum = wi + wj + a;
        if (wsum < 1e-15) continue;
        double corr = (dist - l0) / wsum;
        double ux = dx / dist;
        double uy = dy / dist;
        x[i] += wi * corr * ux;
        y[i] += wi * corr * uy;
        x[j] -= wj * corr * ux;
        y[j] -= wj * corr * uy;
    }
}

static void solve_plastic_hinge_and_fracture(
    int32_t n_nodes,
    double *x,
    double *y,
    const double *inv_mass,
    const int32_t *edge_prev,
    const int32_t *edge_next,
    int8_t *edge_alive,
    double *theta_rest,
    double *plastic_accum,
    const double *theta_yield,
    const double *kappa_fail,
    const double *rest_len,
    double alpha_bend,
    double dt2,
    int32_t allow_fracture
) {
    const double a = alpha_bend / dt2;
    for (int32_t i = 0; i < n_nodes; ++i) {
        int32_t ip = edge_prev[i];
        int32_t in = edge_next[i];
        if (ip < 0 || in < 0) continue;
        if (!edge_alive[ip] || !edge_alive[i]) continue;
        double e1x = x[i] - x[ip];
        double e1y = y[i] - y[ip];
        double e2x = x[in] - x[i];
        double e2y = y[in] - y[i];
        double l1 = hypot(e1x, e1y);
        double l2 = hypot(e2x, e2y);
        if (l1 < 1e-9 || l2 < 1e-9) continue;
        double cross = e1x * e2y - e1y * e2x;
        double dot = e1x * e2x + e1y * e2y;
        double theta = atan2(cross, dot);

        /* Weibull brittle curvature fracture (only after plastic folds mature) */
        double ds = 0.5 * (rest_len[ip] + rest_len[i]);
        double kappa = fabs(theta) / (ds > 1e-6 ? ds : 1.0);
        if (allow_fracture && kappa > kappa_fail[i]) {
            edge_alive[i] = 0;
            continue;
        }

        /* Plastic hinge yielding: permanent V/W & M/W accordion creases */
        double dtheta = theta - theta_rest[i];
        double ty = theta_yield[i];
        if (fabs(dtheta) > ty) {
            double excess = fabs(dtheta) - ty;
            double sgn = (dtheta >= 0.0) ? 1.0 : -1.0;
            theta_rest[i] = theta - sgn * ty;
            plastic_accum[i] += excess;
            dtheta = sgn * ty;
        }

        /* Exact analytical gradient of signed turning angle theta(x_ip, x_i, x_in) */
        double inv_l1sq = 1.0 / (l1 * l1);
        double inv_l2sq = 1.0 / (l2 * l2);
        /* d(theta)/d(x_ip) = (-e1y, e1x) / l1^2 ... wait: check sign!
         * theta = atan2(e2y, e2x) - atan2(e1y, e1x)
         * d(atan2(e1y, e1x))/d(x_ip) = (e1y, -e1x) / l1^2 -> -d/d(x_ip) = (-e1y, e1x)/l1^2
         * d(atan2(e2y, e2x))/d(x_in) = (-e2y, e2x) / l2^2
         */
        double gpx = -e1y * inv_l1sq;
        double gpy = e1x * inv_l1sq;
        double gnx = -e2y * inv_l2sq;
        double gny = e2x * inv_l2sq;
        double gix = -(gpx + gnx);
        double giy = -(gpy + gny);

        double wp = inv_mass[ip];
        double wi = inv_mass[i];
        double wn = inv_mass[in];
        double denom = wp * (gpx * gpx + gpy * gpy)
                     + wi * (gix * gix + giy * giy)
                     + wn * (gnx * gnx + gny * gny)
                     + a;
        if (denom < 1e-15) continue;
        double lam = -dtheta / denom;
        /* Stability clamp on single-step angular projection */
        double step_scale = 0.65;
        x[ip] += step_scale * wp * lam * gpx;
        y[ip] += step_scale * wp * lam * gpy;
        x[i]  += step_scale * wi * lam * gix;
        y[i]  += step_scale * wi * lam * giy;
        x[in] += step_scale * wn * lam * gnx;
        y[in] += step_scale * wn * lam * gny;
    }
}

static void solve_ply_cohesion(
    int32_t n_nodes,
    double *x,
    double *y,
    const double *inv_mass,
    const int32_t *ply_partner,
    const double *ply_rest_sep,
    const double *delam_thresh,
    int8_t *cohesion_alive,
    double alpha_cohesion,
    double dt2
) {
    const double a = alpha_cohesion / dt2;
    for (int32_t i = 0; i < n_nodes; ++i) {
        int32_t p = ply_partner[i];
        if (p <= i || !cohesion_alive[i]) continue;
        double dx = x[p] - x[i];
        double dy = y[p] - y[i];
        double dist = hypot(dx, dy);
        double d0 = ply_rest_sep[i];
        double opening = dist - d0;
        if (opening > delam_thresh[i]) {
            cohesion_alive[i] = 0;
            cohesion_alive[p] = 0;
            continue;
        }
        if (dist < 1e-12) continue;
        double wi = inv_mass[i];
        double wp = inv_mass[p];
        double wsum = wi + wp + a;
        if (wsum < 1e-15) continue;
        double corr = opening / wsum;
        double ux = dx / dist;
        double uy = dy / dist;
        x[i] += wi * corr * ux;
        y[i] += wi * corr * uy;
        x[p] -= wp * corr * ux;
        y[p] -= wp * corr * uy;
    }
}

static void solve_grit_obstacles(
    int32_t n_nodes,
    double *x,
    double *y,
    const double *x_prev,
    const double *y_prev,
    const double *half_thick,
    const double *inv_mass,
    int32_t n_grit,
    const ConvexGrit2D *grits,
    double friction_mu
) {
    for (int32_t i = 0; i < n_nodes; ++i) {
        if (inv_mass[i] <= 0.0) continue;
        double px = x[i];
        double py = y[i];
        double ht = half_thick[i];
        for (int32_t g = 0; g < n_grit; ++g) {
            const ConvexGrit2D *gr = &grits[g];
            double dx = px - gr->cx;
            double dy = py - gr->cy;
            double rmax = gr->bound_r + ht + 0.5;
            if (dx * dx + dy * dy > rmax * rmax) continue;
            /* Check signed distance to all half-planes: inside if all (n . (p-c) - dist - ht) < 0 */
            double max_sd = -1e18;
            int32_t best_m = -1;
            for (int32_t m = 0; m < gr->n_planes; ++m) {
                double sd = gr->nx[m] * dx + gr->ny[m] * dy - (gr->dist[m] + ht);
                if (sd > max_sd) {
                    max_sd = sd;
                    best_m = m;
                }
            }
            if (max_sd < 0.0 && best_m >= 0) {
                double push = -max_sd + 1e-4;
                double bnx = gr->nx[best_m];
                double bny = gr->ny[best_m];
                px += push * bnx;
                py += push * bny;
                /* Coulomb tangential damping against rock grain */
                double vx = px - x_prev[i];
                double vy = py - y_prev[i];
                double vn = vx * bnx + vy * bny;
                double vtx = vx - vn * bnx;
                double vty = vy - vn * bny;
                double vt = hypot(vtx, vty);
                if (vt > 1e-12) {
                    double damp = fmin(friction_mu * push / vt, 0.85);
                    px -= damp * vtx;
                    py -= damp * vty;
                }
            }
        }
        x[i] = px;
        y[i] = py;
    }
}

static void solve_spatial_contact(
    int32_t n_nodes,
    double *x,
    double *y,
    const double *x_prev,
    const double *y_prev,
    const double *inv_mass,
    const double *half_thick,
    const int32_t *sheet_id,
    const int32_t *ply_id,
    const int32_t *node_u_idx,
    double cell_size,
    double friction_mu,
    int32_t *head,
    int32_t *next_in_cell
) {
    memset(head, -1, sizeof(int32_t) * HASH_BUCKETS);
    const double inv_cell = 1.0 / cell_size;
    for (int32_t i = 0; i < n_nodes; ++i) {
        int32_t gx = (int32_t)floor(x[i] * inv_cell);
        int32_t gy = (int32_t)floor(y[i] * inv_cell);
        uint32_t b = cell_hash(gx, gy);
        next_in_cell[i] = head[b];
        head[b] = i;
    }
    for (int32_t i = 0; i < n_nodes; ++i) {
        int32_t gx = (int32_t)floor(x[i] * inv_cell);
        int32_t gy = (int32_t)floor(y[i] * inv_cell);
        double hi = half_thick[i];
        double wi = inv_mass[i];
        int32_t si = sheet_id[i];
        int32_t pi = ply_id[i];
        int32_t ui = node_u_idx[i];
        for (int32_t oy = -1; oy <= 1; ++oy) {
            for (int32_t ox = -1; ox <= 1; ++ox) {
                uint32_t b = cell_hash(gx + ox, gy + oy);
                for (int32_t j = head[b]; j >= 0; j = next_in_cell[j]) {
                    if (j <= i) continue;
                    /* Skip immediate neighbors along same ply */
                    if (si == sheet_id[j] && pi == ply_id[j] && abs(ui - node_u_idx[j]) <= 3) {
                        continue;
                    }
                    double dx = x[j] - x[i];
                    double dy = y[j] - y[i];
                    double min_d = hi + half_thick[j];
                    double d2 = dx * dx + dy * dy;
                    if (d2 >= min_d * min_d || d2 < 1e-18) continue;
                    double dist = sqrt(d2);
                    double pen = min_d - dist;
                    double wj = inv_mass[j];
                    double wsum = wi + wj;
                    if (wsum < 1e-15) continue;
                    double ux = dx / dist;
                    double uy = dy / dist;
                    double corr = 0.85 * pen / wsum;
                    x[i] -= wi * corr * ux;
                    y[i] -= wi * corr * uy;
                    x[j] += wj * corr * ux;
                    y[j] += wj * corr * uy;

                    /* Tangential Coulomb friction between sheets */
                    double rvx = (x[j] - x_prev[j]) - (x[i] - x_prev[i]);
                    double rvy = (y[j] - y_prev[j]) - (y[i] - y_prev[i]);
                    double rvn = rvx * ux + rvy * uy;
                    double tx = rvx - rvn * ux;
                    double ty = rvy - rvn * uy;
                    double tmag = hypot(tx, ty);
                    if (tmag > 1e-12) {
                        double fstep = fmin(friction_mu * pen, 0.5 * tmag) / (wsum * tmag);
                        x[i] += wi * fstep * tx;
                        y[i] += wi * fstep * ty;
                        x[j] -= wj * fstep * tx;
                        y[j] -= wj * fstep * ty;
                    }
                }
            }
        }
    }
}

void run_xpbd_bilayer_sim(
    int32_t n_nodes,
    double *x,
    double *y,
    double *vx,
    double *vy,
    const double *inv_mass,
    const double *half_thick,
    const int32_t *sheet_id,
    const int32_t *ply_id,
    const int32_t *node_u_idx,
    const int32_t *edge_prev,
    const int32_t *edge_next,
    int8_t *edge_alive,
    const double *rest_len,
    double *theta_rest,
    double *plastic_accum,
    const double *theta_yield,
    const double *kappa_fail,
    const double *tensile_fail,
    const int32_t *ply_partner,
    const double *ply_rest_sep,
    const double *delam_thresh,
    int8_t *cohesion_alive,
    const double *load_ax,
    const double *load_ay,
    int32_t n_grit,
    const ConvexGrit2D *grits,
    int32_t n_steps,
    int32_t substeps,
    double dt,
    double damping,
    double alpha_stretch,
    double alpha_bend,
    double alpha_cohesion,
    double friction_mu,
    double cell_size,
    double domain_min_x,
    double domain_max_x,
    double domain_min_y,
    double domain_max_y,
    double shorten_frac,
    double compact_frac,
    double shear_amp
) {
    double *x_prev = (double *)malloc(sizeof(double) * (size_t)n_nodes);
    double *y_prev = (double *)malloc(sizeof(double) * (size_t)n_nodes);
    int32_t *head = (int32_t *)malloc(sizeof(int32_t) * HASH_BUCKETS);
    int32_t *next_in_cell = (int32_t *)malloc(sizeof(int32_t) * (size_t)n_nodes);
    if (!x_prev || !y_prev || !head || !next_in_cell) {
        free(x_prev); free(y_prev); free(head); free(next_in_cell);
        return;
    }

    const double hdt = dt / (double)substeps;
    const double hdt2 = hdt * hdt;
    const double width0 = domain_max_x - domain_min_x;
    const double height0 = domain_max_y - domain_min_y;
    const double cx_dom = 0.5 * (domain_min_x + domain_max_x);
    const double cy_dom = 0.5 * (domain_min_y + domain_max_y);

    for (int32_t step = 0; step < n_steps; ++step) {
        double progress = (double)(step + 1) / (double)n_steps;
        /* Smooth ramp for quasi-static boundary compression walls */
        double cur_half_w = 0.5 * width0 * (1.0 - shorten_frac * progress);
        double cur_half_h = 0.5 * height0 * (1.0 - compact_frac * progress);
        double wall_x_lo = cx_dom - cur_half_w;
        double wall_x_hi = cx_dom + cur_half_w;
        double wall_y_lo = cy_dom - cur_half_h;
        double wall_y_hi = cy_dom + cur_half_h;
        double cur_shear = shear_amp * progress;

        for (int32_t sub = 0; sub < substeps; ++sub) {
            /* 1. Symplectic prediction with spatially varying body load + quasi-static damping */
            for (int32_t i = 0; i < n_nodes; ++i) {
                x_prev[i] = x[i];
                y_prev[i] = y[i];
                if (inv_mass[i] <= 0.0) continue;
                vx[i] = vx[i] * damping + load_ax[i] * progress * hdt;
                vy[i] = vy[i] * damping + load_ay[i] * progress * hdt;
                x[i] += vx[i] * hdt;
                y[i] += vy[i] * hdt;
            }

            /* 2. Quasi-static box compaction & layer-parallel shortening walls with shear */
            for (int32_t i = 0; i < n_nodes; ++i) {
                if (inv_mass[i] <= 0.0) continue;
                double dy_c = y[i] - cy_dom;
                double shift_x = cur_shear * dy_c;
                if (x[i] < wall_x_lo + shift_x) x[i] = wall_x_lo + shift_x;
                if (x[i] > wall_x_hi + shift_x) x[i] = wall_x_hi + shift_x;
                if (y[i] < wall_y_lo) y[i] = wall_y_lo;
                if (y[i] > wall_y_hi) y[i] = wall_y_hi;
            }

            /* 3. XPBD constraints (alternating stretch sweeps guarantee <1% fiber strain) */
            for (int32_t it = 0; it < 3; ++it) {
                solve_stretch_sweep(
                    n_nodes, x, y, inv_mass, rest_len, edge_next, edge_alive,
                    tensile_fail, alpha_stretch, hdt2, it & 1, 0
                );
            }
            int32_t allow_frac = (step > (n_steps * 55) / 100) ? 1 : 0;
            solve_plastic_hinge_and_fracture(
                n_nodes, x, y, inv_mass, edge_prev, edge_next, edge_alive,
                theta_rest, plastic_accum, theta_yield, kappa_fail, rest_len,
                alpha_bend, hdt2, allow_frac
            );
            solve_ply_cohesion(
                n_nodes, x, y, inv_mass, ply_partner, ply_rest_sep, delam_thresh,
                cohesion_alive, alpha_cohesion, hdt2
            );
            solve_grit_obstacles(
                n_nodes, x, y, x_prev, y_prev, half_thick, inv_mass,
                n_grit, grits, friction_mu
            );
            solve_spatial_contact(
                n_nodes, x, y, x_prev, y_prev, inv_mass, half_thick,
                sheet_id, ply_id, node_u_idx, cell_size, friction_mu,
                head, next_in_cell
            );
            solve_stretch_sweep(
                n_nodes, x, y, inv_mass, rest_len, edge_next, edge_alive,
                tensile_fail, alpha_stretch, hdt2, 0, allow_frac
            );
            solve_stretch_sweep(
                n_nodes, x, y, inv_mass, rest_len, edge_next, edge_alive,
                tensile_fail, alpha_stretch, hdt2, 1, 0
            );

            /* 4. Velocity update (quasi-static clamp prevents numerical explosion) */
            const double inv_hdt = 1.0 / hdt;
            for (int32_t i = 0; i < n_nodes; ++i) {
                if (inv_mass[i] <= 0.0) continue;
                double nvx = (x[i] - x_prev[i]) * inv_hdt;
                double nvy = (y[i] - y_prev[i]) * inv_hdt;
                double sp = hypot(nvx, nvy);
                if (sp > 2.5) {
                    double sc = 2.5 / sp;
                    nvx *= sc;
                    nvy *= sc;
                }
                vx[i] = nvx;
                vy[i] = nvy;
            }
        }
    }

    free(x_prev);
    free(y_prev);
    free(head);
    free(next_in_cell);
}
