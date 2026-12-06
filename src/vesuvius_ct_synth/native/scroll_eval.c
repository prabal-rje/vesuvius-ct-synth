/* Fast C99 multi-threaded (<= 2 pthreads) kernel for whole-scroll inverse kinematics,
 * Dual3 analytical Jacobians, and exact multi-wrap Q_k box integration.
 *
 * Mirrors src/vesuvius_synth/consolidated/scroll/{kinematics,stratigraphy}.py and
 * src/vesuvius_synth/consolidated/scan/{scanner,pyramid}.py in strict float64.
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TWO_PI (2.0 * M_PI)
#define EPS 1.0e-12
#define DEGEN_W_EPS 1.0e-12
#define REL_DEGEN_TOL 1.0e-3
#define GL2_OFFSET 0.28867513459481287
#define MAX_KR 16
#define MAX_SHEARS 12
#define MAX_CAVS 8
#define MAX_BREAKS 8
#define MAX_SPALLS 16
#define MAX_TAPS 8
#define NEWTON_STEPS 10
#define MAX_THREADS 2

typedef struct {
    double v;
    double g[3];
} Dual3;

static inline Dual3 d_add(Dual3 a, Dual3 b) {
    Dual3 r;
    r.v = a.v + b.v;
    r.g[0] = a.g[0] + b.g[0];
    r.g[1] = a.g[1] + b.g[1];
    r.g[2] = a.g[2] + b.g[2];
    return r;
}

static inline Dual3 d_sub(Dual3 a, Dual3 b) {
    Dual3 r;
    r.v = a.v - b.v;
    r.g[0] = a.g[0] - b.g[0];
    r.g[1] = a.g[1] - b.g[1];
    r.g[2] = a.g[2] - b.g[2];
    return r;
}

static inline Dual3 d_mul(Dual3 a, Dual3 b) {
    Dual3 r;
    r.v = a.v * b.v;
    r.g[0] = a.g[0] * b.v + b.g[0] * a.v;
    r.g[1] = a.g[1] * b.v + b.g[1] * a.v;
    r.g[2] = a.g[2] * b.v + b.g[2] * a.v;
    return r;
}

static inline Dual3 d_scale(Dual3 a, double s) {
    Dual3 r;
    r.v = a.v * s;
    r.g[0] = a.g[0] * s;
    r.g[1] = a.g[1] * s;
    r.g[2] = a.g[2] * s;
    return r;
}

static inline Dual3 d_exp(Dual3 a) {
    Dual3 r;
    double ev = exp(a.v);
    r.v = ev;
    r.g[0] = a.g[0] * ev;
    r.g[1] = a.g[1] * ev;
    r.g[2] = a.g[2] * ev;
    return r;
}

static inline double mod_two_pi(double x) {
    double r = fmod(x, TWO_PI);
    return (r < 0.0) ? (r + TWO_PI) : r;
}

/* === Stateless SplitMix64 counter-based normal === */

static inline uint64_t splitmix64_mix(uint64_t x) {
    uint64_t z = x + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static inline uint64_t counter_hash_u64_pt(
    uint64_t seed, int32_t channel, int64_t c0, int64_t c1, int64_t c2, int64_t c3
) {
    uint64_t st = seed;
    st = splitmix64_mix(st ^ (uint64_t)(uint32_t)channel);
    st = splitmix64_mix(st ^ (uint64_t)c0);
    st = splitmix64_mix(st ^ (uint64_t)c1);
    st = splitmix64_mix(st ^ (uint64_t)c2);
    st = splitmix64_mix(st ^ (uint64_t)c3);
    return st;
}

static inline double counter_normal_f64_pt(
    uint64_t seed, int32_t channel, int64_t c0, int64_t c1, int64_t c2, int64_t c3
) {
    uint64_t h1 = counter_hash_u64_pt(seed, channel, c0, c1, c2, c3);
    uint64_t h2 = splitmix64_mix(h1 ^ 0xD1B54A32D192ED03ULL);
    const double inv_2p53 = 1.0 / (double)(1ULL << 53);
    const uint64_t mask53 = (1ULL << 53) - 1ULL;
    double u1 = ((double)(h1 & mask53) + 0.5) * inv_2p53;
    double u2 = ((double)(h2 & mask53) + 0.5) * inv_2p53;
    return sqrt(-2.0 * log(u1)) * cos(TWO_PI * u2);
}

static inline double eval_bspline4_v_col_pt(
    uint64_t seed, int32_t channel, int64_t iu, int64_t wrap_idx, double sv_base, int64_t sub_salt
) {
    const double inv_2p53 = 1.0 / (double)(1ULL << 53);
    uint64_t h_ph = counter_hash_u64_pt(seed, channel, iu, 0, wrap_idx, sub_salt + 7919);
    double phase = (double)(h_ph >> 11) * inv_2p53;
    double sv = sv_base + phase;
    int64_t iv = (int64_t)floor(sv);
    double f = sv - (double)iv;
    double om = 1.0 - f;
    double b0 = (om * om * om) / 6.0;
    double b1 = (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0;
    double b2 = (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0;
    double b3 = (f * f * f) / 6.0;
    double norm = sqrt(b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3);
    double c0 = counter_normal_f64_pt(seed, channel, iu, iv - 1, wrap_idx, sub_salt);
    double c1 = counter_normal_f64_pt(seed, channel, iu, iv,     wrap_idx, sub_salt);
    double c2 = counter_normal_f64_pt(seed, channel, iu, iv + 1, wrap_idx, sub_salt);
    double c3 = counter_normal_f64_pt(seed, channel, iu, iv + 2, wrap_idx, sub_salt);
    return (b0 * c0 + b1 * c1 + b2 * c2 + b3 * c3) / norm;
}

static inline double smooth_sheet_field_pt(
    uint64_t seed, int32_t channel, int64_t wrap_idx,
    double u_um, double v_um, double cell_u, double cell_v, int64_t sub_salt
) {
    double su = u_um / cell_u;
    double sv_base = v_um / cell_v;
    int64_t iu = (int64_t)floor(su);
    double fu = su - (double)iu;
    double wu = fu * fu * (3.0 - 2.0 * fu);
    double c0 = eval_bspline4_v_col_pt(seed, channel, iu,     wrap_idx, sv_base, sub_salt);
    double c1 = eval_bspline4_v_col_pt(seed, channel, iu + 1, wrap_idx, sv_base, sub_salt);
    double nu = (1.0 - wu) * (1.0 - wu) + wu * wu;
    return (c0 + wu * (c1 - c0)) / sqrt(nu);
}

static inline double eval_bspline4_z_col_pt(
    uint64_t seed, int32_t channel, int64_t ix, int64_t iy, double sz_base, int64_t sub_salt
) {
    const double inv_2p53 = 1.0 / (double)(1ULL << 53);
    uint64_t h_ph = counter_hash_u64_pt(seed, channel, ix, iy, 0, sub_salt + 7919);
    double phase = (double)(h_ph >> 11) * inv_2p53;
    double sz = sz_base + phase;
    int64_t iz = (int64_t)floor(sz);
    double f = sz - (double)iz;
    double om = 1.0 - f;
    double b0 = (om * om * om) / 6.0;
    double b1 = (3.0 * f * f * f - 6.0 * f * f + 4.0) / 6.0;
    double b2 = (-3.0 * f * f * f + 3.0 * f * f + 3.0 * f + 1.0) / 6.0;
    double b3 = (f * f * f) / 6.0;
    double norm = sqrt(b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3);
    double c0 = counter_normal_f64_pt(seed, channel, ix, iy, iz - 1, sub_salt);
    double c1 = counter_normal_f64_pt(seed, channel, ix, iy, iz,     sub_salt);
    double c2 = counter_normal_f64_pt(seed, channel, ix, iy, iz + 1, sub_salt);
    double c3 = counter_normal_f64_pt(seed, channel, ix, iy, iz + 2, sub_salt);
    return (b0 * c0 + b1 * c1 + b2 * c2 + b3 * c3) / norm;
}

static inline double smooth_3d_field_pt(
    uint64_t seed, int32_t channel,
    double x_um, double y_um, double z_um,
    double cell_xy, double cell_z, int64_t sub_salt
) {
    double sx = x_um / cell_xy;
    double sy = y_um / cell_xy;
    double sz_base = z_um / cell_z;
    int64_t ix = (int64_t)floor(sx);
    int64_t iy = (int64_t)floor(sy);
    double fx = sx - (double)ix;
    double fy = sy - (double)iy;
    double wx = fx * fx * (3.0 - 2.0 * fx);
    double wy = fy * fy * (3.0 - 2.0 * fy);
    double c00 = eval_bspline4_z_col_pt(seed, channel, ix,     iy,     sz_base, sub_salt);
    double c10 = eval_bspline4_z_col_pt(seed, channel, ix + 1, iy,     sz_base, sub_salt);
    double c01 = eval_bspline4_z_col_pt(seed, channel, ix,     iy + 1, sz_base, sub_salt);
    double c11 = eval_bspline4_z_col_pt(seed, channel, ix + 1, iy + 1, sz_base, sub_salt);
    double x0 = c00 + wx * (c10 - c00);
    double x1 = c01 + wx * (c11 - c01);
    double nx = (1.0 - wx) * (1.0 - wx) + wx * wx;
    double ny = (1.0 - wy) * (1.0 - wy) + wy * wy;
    return (x0 + wy * (x1 - x0)) / sqrt(nx * ny);
}

/* === Exact cancellation-free 3D plane-box CDF === */

static inline double cdf_2d_pt(double u, double a, double b) {
    if (u <= 0.0) return 0.0;
    if (u >= a + b) return 1.0;
    if (b > REL_DEGEN_TOL * a) {
        double p0 = (u > 0.0) ? u : 0.0;
        double pa = (u > a) ? (u - a) : 0.0;
        double pb = (u > b) ? (u - b) : 0.0;
        double pab = (u > a + b) ? (u - a - b) : 0.0;
        double res = (p0 * p0 - pa * pa - pb * pb + pab * pab) / (2.0 * a * b);
        if (res < 0.0) return 0.0;
        if (res > 1.0) return 1.0;
        return res;
    }
    double s1 = (u - b * (0.5 - GL2_OFFSET)) / a;
    double s2 = (u - b * (0.5 + GL2_OFFSET)) / a;
    if (s1 < 0.0) s1 = 0.0; else if (s1 > 1.0) s1 = 1.0;
    if (s2 < 0.0) s2 = 0.0; else if (s2 > 1.0) s2 = 1.0;
    return 0.5 * (s1 + s2);
}

static inline void sort3_desc(double w0, double w1, double w2, double *a, double *b, double *c) {
    double x = fabs(w0), y = fabs(w1), z = fabs(w2), t;
    if (x < y) { t = x; x = y; y = t; }
    if (y < z) { t = y; y = z; z = t; }
    if (x < y) { t = x; x = y; y = t; }
    *a = x; *b = y; *c = z;
}

static inline double plane_box_cdf_sorted(double t, double pc, double a, double b, double c) {
    double tot = a + b + c;
    double u = t - (pc - 0.5 * tot);
    if (a <= DEGEN_W_EPS) return (t >= pc) ? 1.0 : 0.0;
    if (u <= 0.0) return 0.0;
    if (u >= tot) return 1.0;
    if (c > REL_DEGEN_TOL * a) {
        double p0 = u;
        double pa = (u > a) ? (u - a) : 0.0;
        double pb = (u > b) ? (u - b) : 0.0;
        double pc_ = (u > c) ? (u - c) : 0.0;
        double pab = (u > a + b) ? (u - a - b) : 0.0;
        double pac = (u > a + c) ? (u - a - c) : 0.0;
        double pbc = (u > b + c) ? (u - b - c) : 0.0;
        double pabc = (u > tot) ? (u - tot) : 0.0;
        double p = p0*p0*p0 - pa*pa*pa - pb*pb*pb - pc_*pc_*pc_
                 + pab*pab*pab + pac*pac*pac + pbc*pbc*pbc - pabc*pabc*pabc;
        double res = p / (6.0 * a * b * c);
        if (res < 0.0) return 0.0;
        if (res > 1.0) return 1.0;
        return res;
    }
    double f1 = cdf_2d_pt(u - c * (0.5 - GL2_OFFSET), a, b);
    double f2 = cdf_2d_pt(u - c * (0.5 + GL2_OFFSET), a, b);
    return 0.5 * (f1 + f2);
}

/* === V4 Shattered-Slab C struct (flat pointers to contiguous numpy SoA buffers) === */

typedef struct {
    int32_t enabled;
    int32_t use_hole_fill_mask;
    int32_t enable_v4_damage;
    int32_t n_nodes;
    int32_t n_leaves;
    int32_t n_folds;
    int32_t n_env_planes;
    int32_t n_adj;
    double r_d0_um;
    double r_c0_um;
    double gravity_dir[3];

    double bkt_origin[3];
    double bkt_cell_um;
    int32_t bkt_nz;
    int32_t bkt_ny;
    int32_t bkt_nx;
    const int16_t *bkt_entry;

    const int8_t *n_kind;
    const int32_t *n_left;
    const int32_t *n_right;
    const int32_t *n_parent;
    const int8_t *n_pside;
    const int32_t *n_leaf_lo;
    const int32_t *n_leaf_hi;
    const double *n_normal;
    const double *n_offset;
    const float *n_e1;
    const float *n_e2;
    const float *n_r_scale;
    const int8_t *n_step_cnt;
    const float *n_step_pos;
    const float *n_step_amp;
    const float *n_rough_amp;
    const float *n_rough_cell;
    const float *n_sc_amp;
    const float *n_sc_wl;
    const float *n_sc_phase;
    const float *n_gap_g0;

    const int8_t *l_mode;
    const int8_t *l_void_kind;
    const int8_t *l_is_ext_conn;
    const int8_t *l_has_motion;
    const int32_t *l_owner;
    const int32_t *l_parent;
    const int8_t *l_pside;
    const int32_t *l_fold_idx;
    const int32_t *l_env_off;
    const int16_t *l_env_cnt;
    const int32_t *l_adj_off;
    const int16_t *l_adj_cnt;
    const float *l_damage;
    const float *l_fill_frac;
    const float *l_centroid;
    const double *l_rot_m;
    const double *l_trans_m;

    const int8_t *f_kind0;
    const int8_t *f_kind1;
    const double *f_origin;
    const double *f_eta_hat;
    const double *f_xi_hat;
    const double *f_zeta_hat;
    const double *f_a0;
    const double *f_a1;
    const double *f_amp0;
    const double *f_xi0;
    const double *f_w0;
    const double *f_amp1;
    const double *f_xi1;
    const double *f_w1;
    const double *f_shear_b;
    const double *f_q0;
    const double *f_wg;

    const float *env_planes;
    const int32_t *adj_leaves;
    const float *l_enclosure;
    const float *l_bbox_lo;
    const float *l_bbox_hi;
} V4ShardsParamsC;

/* === V5 Folded-Laminate Continuum forward declaration === */
typedef struct V5StackParamsC V5StackParamsC;

/* === ScrollBlob C struct (flat pointers to contiguous numpy float64 buffers) === */

typedef struct {
    int64_t seed;
    int32_t n_turns;
    int32_t is_pancake;
    double r_inner_um;
    double r_outer_um;
    double pitch_grad;
    double arc_theta_max;
    int32_t arc_table_len;
    const double *arc_u_table;

    double o1_cos[4];
    double o1_sin[4];

    double o2_c_lin;
    double o2_c_rad_sin;
    double o2_c_quad;
    double o2_r_scale;
    double o2_height;

    int32_t kr;
    int32_t kz_ctrl;
    int32_t nc;
    double o3_dz;
    double o3_height;
    const double *r_knots;
    const double *log_scale_ctrl; /* (kz_ctrl, nc, kr) */

    int32_t n_shears;
    const double *o5_ex;
    const double *o5_ey;
    const double *o5_yc;
    const double *o5_yw;
    const double *o5_zc;
    const double *o5_zw;
    const double *o5_a;
    const double *o5_b;
    const double *o5_fy;
    const double *o5_py;

    int32_t n_cavs;
    const double *o6_c; /* (K, 3) */
    const double *o6_r; /* (K, 3) */
    const double *o6_s; /* (K,) */
    const int32_t *o6_k; /* (K,) */

    int32_t o7_len;
    double o7_dz;
    double o7_height;
    const double *o7_x;
    const double *o7_y;

    int32_t n_breaks;
    const double *o8_z0;
    const double *o8_tilt;   /* (B, 2) */
    const double *o8_ramp;
    const double *o8_rk;     /* (B, 2) */
    const double *o8_rph;
    const double *o8_gb;
    const double *o8_gs;     /* (B, 2) */
    const double *o8_sa;
    const double *o8_ss;     /* (B, 2) */
    const double *o8_pv;     /* (B, 2) */

    double o10_z_lo;
    double o10_z_hi;
    double o10_tilt_lo[2];
    double o10_tilt_hi[2];
    double o10_ripple;
    int32_t n_spalls;
    const double *o10_sc;    /* (S, 3) */
    const double *o10_sr;    /* (S, 3) */
    double o10_collar;
    int32_t o10_enable_mask;
    double cx_fov;
    double cy_fov;

    /* Stratigraphy + Scanner constants */
    double ply_t0_um;
    double ply_t_min_um;
    double gap_min_um;
    double kollesis_period_um;
    double kollesis_width_um;
    double window_offset_w0;
    double window_gain_wg;
    double cupping_amp_u8;
    double ring_sd_u8;
    double rot_axis_x_um;
    double rot_axis_y_um;
    double fov_x_um;
    double height_um;
    double voxel_um_l0;

    int32_t n_taps;
    const double *tap_offsets_um;
    const double *tap_weights;

    /* V2 appended fields */
    double c_mu_scale;

    /* O1' */
    int32_t o1p_enabled;
    double o1p_r_max_um;
    double o1p_height_um;
    const double *o1p_coeffs;

    /* S-block */
    int32_t s_count;
    double s_height_um;
    const int32_t *s_kind;
    const int32_t *s_k_e;
    const double *s_phi_e;
    const double *s_z_e;
    const double *s_dphi_e;
    const double *s_dz_e;
    const double *s_amp;
    const int32_t *s_n_knots;
    const double *s_kx;
    const double *s_dl;
    const double *s_dr;
    const double *s_kink_lambda_um;
    const double *s_kink_angle_rad;
    const double *s_kink_phase_rad;
    const double *s_p_e_um;
    const int32_t *s_cavern_fill_kind;
    const int32_t *s_bucket_offsets;
    const int32_t *s_bucket_ids;

    /* H-block */
    int32_t h_count;
    const int32_t *h_axis;
    const double *h_lam_h;
    const double *h_phi_h;
    const double *h_z_h;
    const double *h_r_h_um;
    const double *h_half_lam;
    const double *h_ramp_lam;
    const double *h_half_y_um;
    const double *h_ramp_y_um;
    const double *h_half_other;
    const double *h_amp_a_lam;
    const double *h_gamma_b;
    const double *h_p_h_um;

    /* A-block */
    int32_t a_count;
    const double *a_origin_xyz;
    const double *a_dir_xyz;
    const double *a_t1_xyz;
    const double *a_t2_xyz;
    const double *a_depth_d_um;
    const double *a_reach_l_um;
    const double *a_half_w1_um;
    const double *a_half_w2_um;
    const double *a_corner_r_um;

    /* K-block (world-space inclined simple shear, det J == 1) */
    int32_t k_count;
    const double *k_origin_xyz;
    const double *k_n_hat;
    const double *k_d_hat;
    const double *k_t_hat;
    const double *k_slip_s_um;
    const double *k_band_w_um;
    const double *k_corner_c;
    const double *k_t_center_um;
    const double *k_half_t_um;
    const double *k_taper_t_um;

    /* R-block (reversible stereographic rotational eddies) */
    int32_t r_count;
    double r_height_um;
    const int32_t *r_axis;
    const double *r_center_xyz;
    const double *r_inv_r2;
    const double *r_inv_l2;
    const double *r_inv_shell;
    const double *r_b0;
    const uint64_t *r_z_bin_mask;

    /* F-block */
    int32_t f_count;
    const double *f_origin_xyz;
    const double *f_s_hat;
    const double *f_e_hat;
    const double *f_n_hat;
    const double *f_slip_s0_um;
    const double *f_half_as_um;
    const double *f_half_ae_um;
    const double *f_drag_ld_um;
    const double *f_gap_g0_um;
    const double *f_open_h_um;
    const double *f_step_c_um;
    const double *f_step_w_um;
    const double *f_step_h_um;
    const double *f_curve_k2;
    const double *f_ripple_amp_um;
    const double *f_ripple_k_um_inv;
    const double *f_ripple_phase;

    /* Stripping */
    int32_t strip_enabled;
    double strip_height_um;
    const double *strip_q_grid;
    const double *strip_r_core_grid;

    /* T-stage axial material length ledger */
    int32_t t_enabled;
    double t_z_anchor_um;
    double t_n_turns;
    const double *t_v_lo_grid;
    const double *t_v_hi_grid;

    /* P5 Comb-staggered tears */
    int32_t n_tears;
    const int32_t *tear_k0;
    const int32_t *tear_k1;
    const double *tear_u0;
    const double *tear_phi0;
    const double *tear_stagger;
    const double *tear_zlo;
    const double *tear_zhi;
    const int32_t *tear_keep_below;
    const double *tear_jitter;

    /* P5 Exterior pockets */
    int32_t n_pockets;
    const int32_t *pk_kind;
    const double *pk_origin;
    const double *pk_ehat;
    const double *pk_that;
    const double *pk_s_in;
    const double *pk_s_out;
    const double *pk_half_t;
    const double *pk_z_lo;
    const double *pk_z_hi;
    const double *pk_z_floor;
    const double *pk_s_wall;
    const double *pk_tan_rep;
    const double *pk_ash_scale;

    /* P5 Cavern overlays, breccia & rind */
    int32_t n_tongues;
    const int32_t *ov_t_cav;
    const int32_t *ov_t_narcs;
    const double *ov_t_zlo;
    const double *ov_t_zhi;
    const double *ov_t_thick;
    const double *ov_arc_cx;
    const double *ov_arc_cy;
    const double *ov_arc_r;
    const double *ov_arc_th0;
    const double *ov_arc_dth;

    int32_t n_flakes;
    const int32_t *ov_f_cav;
    const double *ov_f_ctr;
    const double *ov_f_rot;
    const double *ov_f_hab;
    const double *ov_f_thick;
    const double *ov_f_curv;

    int32_t ov_breccia_enabled;
    int32_t ov_rind_enabled;
    double ov_rind_gap_um;
    double ov_rind_thick_um;
    double ov_rind_mu;

    /* V3 Upgrade B: Global 2-scale crumple K */
    int32_t cr_enabled;
    double cr_h_bar;
    double cr_amp_b;
    double cr_lam_lo_um;
    double cr_lam_hi_um;
    double cr_b_ref;
    double cr_p_nom_um;
    double cr_calm_theta;
    double cr_eps0_strain;
    const double *cr_calm_modes;
    double cr_h_bar_c;
    double cr_amp_b_c;
    double cr_lam_lo_c_um;
    double cr_lam_hi_c_um;

    /* V3 Upgrade B: Multi-scale B_macro & B_pkt fold systems */
    int32_t b_count;
    double b_ref;
    double b_pkt_b_ref;
    double b_height_um;
    const int32_t *b_k_e;
    const double *b_phi_e;
    const double *b_z_e;
    const double *b_dphi_e;
    const double *b_dz_e;
    const double *b_half_h;
    const double *b_ramp_r;
    const double *b_amp_a;
    const double *b_lam_e_um;
    const double *b_psi_e_rad;
    const double *b_tau0_e;
    const double *b_p_e_um;
    const double *b_r_e_um;
    const int32_t *b_pkt_off;
    const int32_t *b_iface_off;
    const int32_t *b_iface_k_rel;
    const double *b_iface_q_jump;
    const int32_t *b_iface_conn;
    const double *b_pkt_amp_b;
    const double *b_pkt_psi;
    const double *b_pkt_lam_um;
    const double *b_pkt_lam2_um;
    const double *b_pkt_tau0;
    const double *b_pkt_tau02;
    const int32_t *b_bucket_offsets;
    const int32_t *b_bucket_ids;

    /* V3 Upgrade B: No-slip en-echelon crack zones */
    int32_t cz_count;
    const double *cz_origin_xyz;
    const double *cz_n_hat;
    const double *cz_s_hat;
    const double *cz_e_hat;
    const double *cz_half_as_um;
    const double *cz_half_ae_um;
    const double *cz_band_w_um;
    const double *cz_aperture_um;
    const double *cz_fill_prob;
    const double *cz_fbm_amp_um;

    /* V3 Upgrade D1: Exact 3D Euclidean ball-dilated export mask grid */
    int32_t em_enabled;
    int32_t em_is_pancake;
    int32_t em_n_u;
    int32_t em_n_z;
    double em_z_lo_um;
    double em_z_hi_um;
    double em_x_half_um;
    double em_r_max_um;
    double em_rho_bar_um;
    const double *em_cx_z;
    const double *em_cy_z;
    const uint16_t *em_mat_u16;
    const uint16_t *em_dil_u16;

    /* V3 Upgrade D2: Rigidly hinged torn exterior flaps */
    int32_t n_flaps;
    const double *fl_origin;
    const double *fl_rot;
    const double *fl_hab;
    const double *fl_thick;
    const int32_t *fl_src_wrap;

    /* V4 Shattered-Slab optional pointer (NULL on V3) */
    const V4ShardsParamsC *v4;

    /* V5 Folded-Laminate Continuum optional pointer (NULL on V1..V4) */
    const V5StackParamsC *v5;
} ScrollParamsC;

/* === B-spline & Hermite point helpers === */

static inline void bspline3_w(double t, double w[4], double dw[4]) {
    double omt = 1.0 - t;
    double t2 = t * t;
    double t3 = t2 * t;
    w[0] = (omt * omt * omt) / 6.0;
    w[1] = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0;
    w[2] = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0;
    w[3] = t3 / 6.0;
    dw[0] = -0.5 * omt * omt;
    dw[1] = 1.5 * t2 - 2.0 * t;
    dw[2] = -1.5 * t2 + t + 0.5;
    dw[3] = 0.5 * t2;
}

#include "scroll_ops.h"
#include "scroll_v5_folds.h"
#include "scroll_v5_kinks.h"
#include "scroll_v5_ribbons.h"

static inline void eval_bspline_1d_pt(
    const double *ctrl, int32_t len, double dz, double height, double z,
    double *val, double *dv_dz
) {
    int32_t n_int = len - 3;
    double s = z / dz;
    if (s < 0.0) s = 0.0;
    if (s > (double)n_int - 1.0e-12) s = (double)n_int - 1.0e-12;
    int32_t i0 = (int32_t)floor(s);
    double t = s - (double)i0;
    double w[4], dw[4];
    bspline3_w(t, w, dw);
    *val = w[0]*ctrl[i0] + w[1]*ctrl[i0+1] + w[2]*ctrl[i0+2] + w[3]*ctrl[i0+3];
    if (z >= 0.0 && z <= height) {
        *dv_dz = (dw[0]*ctrl[i0] + dw[1]*ctrl[i0+1] + dw[2]*ctrl[i0+2] + dw[3]*ctrl[i0+3]) / dz;
    } else {
        *dv_dz = 0.0;
    }
}

static inline double arc_length_u_pt(const ScrollParamsC *p, double theta) {
    double tc = theta;
    if (tc < 0.0) tc = 0.0;
    if (tc > p->arc_theta_max) tc = p->arc_theta_max;
    double pos = (tc / p->arc_theta_max) * (double)(p->arc_table_len - 1);
    int32_t idx = (int32_t)floor(pos);
    if (idx > p->arc_table_len - 2) idx = p->arc_table_len - 2;
    double frac = pos - (double)idx;
    double u = p->arc_u_table[idx] + frac * (p->arc_u_table[idx + 1] - p->arc_u_table[idx]);
    if (theta > p->arc_theta_max) u += (theta - p->arc_theta_max) * p->r_outer_um;
    if (theta < 0.0) u += theta * p->r_inner_um;
    return u;
}

#include "scroll_overlays.h"

static inline void spiral_r_of_q_pt(
    const ScrollParamsC *p, double q, double *r_out, double *dr_dq
) {
    double span = p->r_outer_um - p->r_inner_um;
    double inv_n = 1.0 / (double)p->n_turns;
    double t = q * inv_n;
    double alpha = p->pitch_grad;
    double f = t + 0.5 * alpha * t * (t - 1.0);
    double df_dt = 1.0 + alpha * (t - 0.5);
    *r_out = p->r_inner_um + span * f;
    *dr_dq = (span * inv_n) * df_dt;
}

typedef struct {
    double r_ref;
    double phi_ref;
    double z_ref;
    double z_c;
    double lam;
    double grad_lam[3];
    double lam_carrier;
    double grad_lam_carrier[3];
    double grad_r_ref[3];
    double grad_phi[3];
    double grad_z_ref[3];
    double grad_z_c[3];
    double det_j_inv;
    int32_t piece_id;
    uint8_t in_fracture_gap;
    int16_t cavity_id;
    int8_t cavity_kind;
    int32_t s_cavern_id;
    int32_t s_cavern_floor;
    int32_t s_cavern_roof;
    double s_cavern_xi;
    uint8_t kink_mask;
    uint8_t hairpin_mask;
    uint8_t in_anvil;
    uint16_t kunit_band_mask;
    uint16_t kunit_side_mask;
    uint16_t fault_side_mask;
    uint16_t fault_cover_mask;
    double q_strip;
    double r_core_um;
    double d_removed;
    double d_outside;
    double export_sdf;
    double d_pocket;
    int16_t pocket_id;
    int8_t pocket_kind;
    double pocket_ash_scale;
    uint8_t in_b_void;
    int32_t b_void_conn;
    double b_void_width_lam;
    uint8_t in_b_fold;
    V3HingePt hinge;
    double export_grad[3];
    double d_from_mat;
    double ext_conc;
    double ext_up_nz;
    double v5_cut_sdf;
    double v5_tear_dist;
} DecodePt;

static void decode_one_point(const ScrollParamsC *p, double xw, double yw, double zw, DecodePt *out) {
    /* O10 brittle carbonized planar cleavage cuts + stepped hull roughness */
    uint64_t seed_u = (uint64_t)p->seed;
    double r_coarse = smooth_3d_field_pt(seed_u, 401, xw, yw, zw, 3600.0, 8500.0, 61);
    double r_fine = smooth_3d_field_pt(seed_u, 401, xw, yw, zw, 950.0, 3400.0, 62);
    double rock_rough = 340.0 * r_coarse + 110.0 * r_fine;

    double dx0 = xw - p->cx_fov;
    double dy0 = yw - p->cy_fov;
    double z_lo = p->o10_z_lo + p->o10_tilt_lo[0]*dx0 + p->o10_tilt_lo[1]*dy0
                + p->o10_ripple * sin(dx0 * 0.00018 + dy0 * 0.00013) + 0.85 * rock_rough;
    double z_hi = p->o10_z_hi + p->o10_tilt_hi[0]*dx0 + p->o10_tilt_hi[1]*dy0
                + p->o10_ripple * cos(dx0 * 0.00015 - dy0 * 0.00021) - 0.85 * rock_rough;
    double d_rem_base = (z_lo - zw > zw - z_hi) ? (z_lo - zw) : (zw - z_hi);
    for (int32_t s = 0; s < p->n_spalls; ++s) {
        double scx = p->o10_sc[3*s + 0], scy = p->o10_sc[3*s + 1], scz = p->o10_sc[3*s + 2];
        double srx = p->o10_sr[3*s + 0], sry = p->o10_sr[3*s + 1], srz = p->o10_sr[3*s + 2];
        double vx = scx - p->cx_fov, vy = scy - p->cy_fov;
        if (p->is_pancake && s >= 2) vx = 0.0;
        double vn = hypot(vx, vy);
        if (vn < 1.0) vn = 1.0;
        double ex = vx / vn, ey = vy / vn;
        double tx = -ey, ty = ex;
        double dx = xw - scx, dy = yw - scy, dz = zw - scz;
        double p_rad = dx * ex + dy * ey;
        double p_tan = dx * tx + dy * ty;
        double nz_t;
        if (p->is_pancake) {
            nz_t = (s < 2) ? ((s % 2 == 0) ? 0.10 : -0.10) : ((s % 2 == 0) ? 0.05 : -0.05);
        } else {
            nz_t = (s % 2 == 0) ? 0.20 : -0.20;
        }
        double uz = fabs(dz) / ((srz > 1.0) ? srz : 1.0);
        double z_recede = (srx + 4500.0) * uz * uz;
        double fbm_sp = v3_eval_spall_fbm_pt(seed_u, s, p_tan, dz);
        double d_plane = p_rad + nz_t * dz + srx - z_recede + rock_rough + fbm_sp;
        double d_tan = sry - fabs(p_tan) + 0.45 * rock_rough;
        double ds = (d_plane < d_tan) ? d_plane : d_tan;
        if (ds > d_rem_base) d_rem_base = ds;
    }

    Dual3 qx = {xw, {1.0, 0.0, 0.0}};
    Dual3 qy = {yw, {0.0, 1.0, 0.0}};
    Dual3 qz = {zw, {0.0, 0.0, 1.0}};

    /* O8 inverse breaks */
    int32_t piece = 0;
    uint8_t in_gap = 0;
    for (int32_t b = p->n_breaks - 1; b >= 0; --b) {
        double pvx = p->o8_pv[2*b + 0], pvy = p->o8_pv[2*b + 1];
        double dxb = qx.v - pvx, dyb = qy.v - pvy;
        double tx = p->o8_tilt[2*b + 0], ty = p->o8_tilt[2*b + 1];
        double amp = p->o8_ramp[b];
        double kx = p->o8_rk[2*b + 0], ky = p->o8_rk[2*b + 1], ph = p->o8_rph[b];
        double arg = kx * dxb + ky * dyb + ph;
        double zf_p = p->o8_z0[b] + tx * dxb + ty * dyb + amp * sin(arg);
        double ca = amp * cos(arg);
        double dzf_dx = tx + ca * kx, dzf_dy = ty + ca * ky;
        double tp_v = qz.v - zf_p;

        double raw = p->o8_gb[b] + p->o8_gs[2*b+0] * dxb + p->o8_gs[2*b+1] * dyb;
        double tau = 40.0;
        double sb = raw / tau;
        double gap_v = tau * ((sb > 0.0 ? sb : 0.0) + log1p(exp(-fabs(sb))));
        double sbc = (sb < -40.0) ? -40.0 : ((sb > 40.0) ? 40.0 : sb);
        double sig = 1.0 / (1.0 + exp(-sbc));
        double dg_dx = sig * p->o8_gs[2*b + 0], dg_dy = sig * p->o8_gs[2*b + 1];

        if (tp_v >= 0.0 && tp_v < gap_v) {
            in_gap = 1;
        } else if (tp_v >= gap_v) {
            piece += 1;
            double tv = tp_v - gap_v;
            double tg[3];
            for (int d = 0; d < 3; ++d) {
                double tpg = qz.g[d] - dzf_dx * qx.g[d] - dzf_dy * qy.g[d];
                double gg = dg_dx * qx.g[d] + dg_dy * qy.g[d];
                tg[d] = tpg - gg;
            }
            double sx = p->o8_ss[2*b + 0], sy = p->o8_ss[2*b + 1];
            double ang = -p->o8_sa[b];
            double cang = cos(ang), sang = sin(ang);
            double uxv = qx.v - pvx - sx, uyv = qy.v - pvy - sy;
            Dual3 nqx, nqy, nqz;
            nqx.v = pvx + cang * uxv - sang * uyv;
            nqy.v = pvy + sang * uxv + cang * uyv;
            for (int d = 0; d < 3; ++d) {
                nqx.g[d] = cang * qx.g[d] - sang * qy.g[d];
                nqy.g[d] = sang * qx.g[d] + cang * qy.g[d];
            }
            double dxo = nqx.v - pvx, dyo = nqy.v - pvy;
            double argo = kx * dxo + ky * dyo + ph;
            double zf_o = p->o8_z0[b] + tx * dxo + ty * dyo + amp * sin(argo);
            double cao = amp * cos(argo);
            double dzfo_dx = tx + cao * kx, dzfo_dy = ty + cao * ky;
            nqz.v = tv + zf_o;
            for (int d = 0; d < 3; ++d) {
                nqz.g[d] = tg[d] + dzfo_dx * nqx.g[d] + dzfo_dy * nqy.g[d];
            }
            qx = nqx; qy = nqy; qz = nqz;
        }
    }

    /* F-block curvilinear stepped faults inverse */
    uint8_t f_gap = 0;
    uint16_t f_side = 0, f_cov = 0;
    double f_dist = 1.0e9, f_slip = 0.0;
    eval_f_block_inverse_pt(p, &qx, &qy, &qz, &f_gap, &f_side, &f_cov, &f_dist, &f_slip);
    if (f_gap) in_gap = 1;
    piece = piece + (int32_t)f_side;

    /* V5 world-space continuum inverse: Cutters + Tears^-1 -> Bends^-1 -> GHSS^-1 -> Kinks^-1 */
    double v5_cut_sdf = 1.0e6;
    double v5_cut_grad[3] = {0.0, 0.0, 0.0};
    double v5_tdist = 1.0e6;
    if (p->v5 != NULL && p->v5->enabled) {
        v5_cutters_sdf_pt(p->v5, seed_u, xw, yw, zw, &v5_cut_sdf, v5_cut_grad);
        uint32_t v5_tside = 0U;
        if (v5_tears_inverse_dual_pt(p->v5, seed_u, &qx, &qy, &qz, &v5_tside, &v5_tdist)) {
            in_gap = 1;
        }
        piece = piece + (int32_t)v5_tside;
        v5_bends_inverse_dual_pt(p->v5, &qx, &qy, &qz);
        v5_ghss_inverse_dual_pt(p->v5, seed_u, &qx, &qy, &qz);
        v5_kinks_inverse_dual_pt(p->v5, seed_u, &qx, &qy, &qz);
    }
    out->v5_cut_sdf = v5_cut_sdf;
    out->v5_tear_dist = v5_tdist;

    /* R-block reversible rotational-eddy inverse */
    eval_r_block_inverse_pt(p, &qx, &qy, &qz);

    /* K-block inclined simple shear inverse (exact det J == 1) */
    uint16_t k_band = 0, k_side = 0;
    eval_k_block_inverse_pt(p, &qx, &qy, &qz, &k_band, &k_side);

    /* A-block directional rigid anvils inverse */
    uint8_t in_anv = 0;
    eval_a_block_inverse_pt(p, &qx, &qy, &qz, &in_anv);

    /* O7 inverse centerline */
    double cxv, dcx_dz, cyv, dcy_dz;
    eval_bspline_1d_pt(p->o7_x, p->o7_len, p->o7_dz, p->o7_height, qz.v, &cxv, &dcx_dz);
    eval_bspline_1d_pt(p->o7_y, p->o7_len, p->o7_dz, p->o7_height, qz.v, &cyv, &dcy_dz);
    qx.v -= cxv; qy.v -= cyv;
    for (int d = 0; d < 3; ++d) {
        qx.g[d] -= dcx_dz * qz.g[d];
        qy.g[d] -= dcy_dz * qz.g[d];
    }

    /* O6 inverse cavities */
    int16_t cav_id = -1;
    int8_t cav_kind = 1; /* PlyKind.AIR_GAP */
    for (int32_t k = p->n_cavs - 1; k >= 0; --k) {
        double cx = p->o6_c[3*k+0], cy = p->o6_c[3*k+1], cz = p->o6_c[3*k+2];
        double rx = p->o6_r[3*k+0], ry = p->o6_r[3*k+1], rz = p->o6_r[3*k+2];
        double c = p->o6_s[k];
        double uxv = (qx.v - cx) / rx, uyv = (qy.v - cy) / ry, uzv = (qz.v - cz) / rz;
        double rp = sqrt(uxv*uxv + uyv*uyv + uzv*uzv);
        if (rp <= c) {
            cav_id = (int16_t)k;
            cav_kind = (int8_t)p->o6_k[k];
        } else if (rp < 1.0) {
            double om2c = 1.0 - 2.0 * c;
            double dr = rp - c;
            double sq = sqrt(om2c * om2c + 4.0 * c * dr);
            double ri = (2.0 * dr) / (om2c + sq);
            double sc = ri / rp;
            double dsc_drp = (1.0 / (rp * sq)) - (ri / (rp * rp));
            double inv_rp = 1.0 / ((rp > EPS) ? rp : EPS);
            double sc_g[3];
            for (int d = 0; d < 3; ++d) {
                double drp_d = (uxv*(qx.g[d]/rx) + uyv*(qy.g[d]/ry) + uzv*(qz.g[d]/rz)) * inv_rp;
                sc_g[d] = dsc_drp * drp_d;
            }
            qx.v = cx + rx * (uxv * sc);
            qy.v = cy + ry * (uyv * sc);
            qz.v = cz + rz * (uzv * sc);
            for (int d = 0; d < 3; ++d) {
                qx.g[d] = qx.g[d] * sc + rx * uxv * sc_g[d];
                qy.g[d] = qy.g[d] * sc + ry * uyv * sc_g[d];
                qz.g[d] = qz.g[d] * sc + rz * uzv * sc_g[d];
            }
        }
    }

    /* O5 inverse shears */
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
        ad.v = av; bd.v = bv;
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
        dg_ct = h00*dg_dc[j] + h10*dd_dc[j] + h01*dg_dc[j+1] + h11*dd_dc[j+1];
        dg_zt = h00*dg_dz[j] + h10*dd_dz[j] + h01*dg_dz[j+1] + h11*dd_dz[j+1];
    }
    Dual3 r_ref;
    r_ref.v = r_ref_v;
    double inv_drw = 1.0 / ((dr_dw > EPS) ? dr_dw : EPS);
    for (int d = 0; d < 3; ++d) {
        r_ref.g[d] = (r3.g[d] - dg_ct * chi.g[d] - dg_zt * qz.g[d]) * inv_drw;
    }

    /* O2 inverse twist */
    double rn = r_ref.v / p->o2_r_scale;
    double zn = qz.v / p->o2_height;
    double spz = sin(M_PI * zn), cpz = cos(M_PI * zn);
    double om = p->o2_c_lin*(zn - 0.5) + p->o2_c_rad_sin*rn*spz + p->o2_c_quad*rn*rn*(zn - 0.5);
    double dom_dr = (p->o2_c_rad_sin*spz + 2.0*p->o2_c_quad*rn*(zn - 0.5)) / p->o2_r_scale;
    double dom_dz = (p->o2_c_lin + p->o2_c_rad_sin*rn*M_PI*cpz + p->o2_c_quad*rn*rn) / p->o2_height;
    Dual3 psi;
    psi.v = chi.v - om;
    for (int d = 0; d < 3; ++d) {
        psi.g[d] = chi.g[d] - dom_dr * r_ref.g[d] - dom_dz * qz.g[d];
    }

    /* O1' closed-form or legacy O1 inverse arc length */
    Dual3 phi_h;
    if (p->o1p_enabled) {
        phi_h = eval_o1p_inverse_pt(p, psi, r_ref, qz);
    } else {
        double phi = psi.v;
        for (int it = 0; it < NEWTON_STEPS; ++it) {
            double fv = phi - psi.v, df = 1.0;
            for (int mi = 0; mi < 4; ++mi) {
                double mf = (double)(mi + 1);
                double a = p->o1_sin[mi], b = p->o1_cos[mi];
                fv += a * sin(mf * phi) + b * cos(mf * phi);
                df += mf * (a * cos(mf * phi) - b * sin(mf * phi));
            }
            phi -= fv / df;
        }
        double dff = 1.0;
        for (int mi = 0; mi < 4; ++mi) {
            double mf = (double)(mi + 1);
            dff += mf * (p->o1_sin[mi] * cos(mf * phi) - p->o1_cos[mi] * sin(mf * phi));
        }
        phi_h.v = mod_two_pi(phi);
        for (int d = 0; d < 3; ++d) phi_h.g[d] = psi.g[d] / dff;
    }

    /* q_of_r (Citardq cancellation-free) -> H-block^-1 -> S-block^-1 -> T-stage */
    double span = p->r_outer_um - p->r_inner_um;
    double yy = (r_ref.v - p->r_inner_um) / span;
    double alpha = p->pitch_grad;
    double bb = 1.0 - 0.5 * alpha;
    double disc = bb * bb + 2.0 * alpha * yy;
    if (disc < 1.0e-12) disc = 1.0e-12;
    double sq = sqrt(disc);
    double tt = (2.0 * yy) / (bb + sq);
    double dt_dy = 1.0 / sq;
    double qv = tt * (double)p->n_turns;
    double dq_dr = ((double)p->n_turns / span) * dt_dy;

    Dual3 lam_c, phi_m, z_c;
    lam_c.v = qv - phi_h.v / TWO_PI;
    for (int d = 0; d < 3; ++d) lam_c.g[d] = dq_dr * r_ref.g[d] - phi_h.g[d] / TWO_PI;
    phi_m = phi_h;
    z_c = qz;
    uint8_t is_hp = 0;
    eval_h_block_inverse_pt(p, &lam_c, &phi_m, &z_c, &is_hp);

    /* V3 5-step inverse chain: K^-1 -> B_macro^-1 -> S_pair^-1 -> B_pkt^-1 -> S_cav^-1 */
    Dual3 lam_4, lam_3, lam_2, lam_1, lam_m;
    V3HingePt h_cr, h_bm, h_bp;
    uint8_t in_bf = 0, is_kink = 0, tmp_k = 0;
    int32_t tmp_cid = -1, tmp_fl = -1, tmp_rf = -1;
    double tmp_xi = 0.0;
    int32_t bv_id = -1, bv_fl = -1, bv_rf = -1, bv_conn = 0;
    double bv_xi = 0.0, bv_wlam = 0.0;
    int32_t sc_id = -1, sc_fl = -1, sc_rf = -1;
    double sc_xi = 0.0;

    v3_eval_crumple_inverse_pt(p, lam_c, phi_m, z_c, &lam_4, &h_cr);
    v3_eval_b_macro_inverse_pt(p, lam_4, phi_m, z_c, &lam_3, &in_bf, &h_bm);
    eval_s_block_inverse_filtered_pt(
        p, lam_3, phi_m, z_c, 2, &lam_2, &tmp_cid, &tmp_fl, &tmp_rf, &tmp_xi, &is_kink
    );
    v3_eval_b_pkt_inverse_pt(
        p, lam_2, phi_m, z_c, &lam_1, &bv_id, &bv_fl, &bv_rf, &bv_xi, &bv_conn, &bv_wlam, &h_bp
    );
    eval_s_block_inverse_filtered_pt(
        p, lam_1, phi_m, z_c, 1, &lam_m, &sc_id, &sc_fl, &sc_rf, &sc_xi, &tmp_k
    );
    if (p->v5 != NULL && p->v5->enabled && p->v5->pw_enabled) {
        double w_dk = 1.0, w_dp = 0.0, w_dz = 0.0;
        double k_v = v5_packet_warp_inv_pt(
            p->v5, seed_u, lam_m.v, phi_m.v, z_c.v, &w_dk, &w_dp, &w_dz
        );
        double inv_wdk = 1.0 / ((w_dk > EPS) ? w_dk : EPS);
        lam_m.v = k_v;
        for (int d = 0; d < 3; ++d) {
            lam_m.g[d] = (lam_m.g[d] - w_dp * phi_m.g[d] - w_dz * z_c.g[d]) * inv_wdk;
        }
    }

    uint8_t in_bv = (bv_id >= 0) ? 1 : 0;
    int32_t s_cav_id = in_bv ? (p->s_count + bv_id) : sc_id;
    int32_t s_cav_fl = in_bv ? bv_fl : sc_fl;
    int32_t s_cav_rf = in_bv ? bv_rf : sc_rf;
    double s_cav_xi = in_bv ? bv_xi : sc_xi;
    is_kink = (uint8_t)(is_kink | in_bf);

    V3HingePt h_best = h_bm;
    if (h_bp.strain > h_best.strain) h_best = h_bp;
    if (is_hp && h_best.strain < 0.16) {
        h_best.strain = 0.16;
        h_best.s_tau_um = 0.0;
        h_best.hinge_key = 6000000LL;
    }

    Dual3 v_m = eval_t_stage_decode_pt(p, lam_m, phi_m, z_c);

    if ((p->s_count > 0 || p->b_count > 0
         || (p->cr_enabled && (p->cr_amp_b > 0.0 || p->cr_amp_b_c > 0.0))
         || p->h_count > 0
         || (p->v5 != NULL && p->v5->enabled && p->v5->pw_enabled))
        && s_cav_id < 0) {
        double q_m = lam_m.v + phi_m.v / TWO_PI;
        double rm_v, dr_dq;
        spiral_r_of_q_pt(p, q_m, &rm_v, &dr_dq);
        r_ref.v = rm_v;
        for (int d = 0; d < 3; ++d) r_ref.g[d] = dr_dq * (lam_m.g[d] + phi_m.g[d] / TWO_PI);
    }

    out->r_ref = r_ref.v;
    out->phi_ref = phi_m.v;
    out->z_ref = v_m.v;
    out->z_c = z_c.v;
    out->lam = lam_m.v;
    out->lam_carrier = lam_c.v;
    for (int d = 0; d < 3; ++d) {
        out->grad_lam[d] = lam_m.g[d];
        out->grad_lam_carrier[d] = lam_c.g[d];
        out->grad_r_ref[d] = r_ref.g[d];
        out->grad_phi[d] = phi_m.g[d];
        out->grad_z_ref[d] = v_m.g[d];
        out->grad_z_c[d] = z_c.g[d];
    }
    double cph = cos(phi_m.v), sph = sin(phi_m.v);
    double dxr[3], dyr[3];
    for (int d = 0; d < 3; ++d) {
        dxr[d] = cph * r_ref.g[d] - (r_ref.v * sph) * phi_m.g[d];
        dyr[d] = sph * r_ref.g[d] + (r_ref.v * cph) * phi_m.g[d];
    }
    out->det_j_inv = dxr[0] * (dyr[1]*v_m.g[2] - dyr[2]*v_m.g[1])
                   - dxr[1] * (dyr[0]*v_m.g[2] - dyr[2]*v_m.g[0])
                   + dxr[2] * (dyr[0]*v_m.g[1] - dyr[1]*v_m.g[0]);
    out->piece_id = piece;
    out->in_fracture_gap = in_gap;
    out->cavity_id = cav_id;
    out->cavity_kind = cav_kind;
    out->s_cavern_id = s_cav_id;
    out->s_cavern_floor = s_cav_fl;
    out->s_cavern_roof = s_cav_rf;
    out->s_cavern_xi = s_cav_xi;
    out->kink_mask = is_kink;
    out->hairpin_mask = is_hp;
    out->in_anvil = in_anv;
    out->kunit_band_mask = k_band;
    out->kunit_side_mask = k_side;
    out->fault_side_mask = f_side;
    out->fault_cover_mask = f_cov;
    out->in_b_void = in_bv;
    out->b_void_conn = bv_conn;
    out->b_void_width_lam = bv_wlam;
    out->in_b_fold = in_bf;
    out->hinge = h_best;

    double q_strip_v, r_core_v;
    eval_stripping_grids_pt(p, phi_m.v, z_c.v, &q_strip_v, &r_core_v);
    if (p->strip_enabled && r_core_v > 1.0) {
        double xc_f = 2500.0 * cos(phi_m.v);
        double yc_f = 2500.0 * sin(phi_m.v);
        uint64_t s_f = (uint64_t)p->seed;
        double fbm_c =
            0.7939619101918482 * smooth_3d_field_pt(s_f, 606, xc_f, yc_f, z_c.v, 1500.0, 1500.0, 11)
          + 0.4887408867291997 * smooth_3d_field_pt(s_f, 606, xc_f, yc_f, z_c.v,  750.0,  750.0, 12)
          + 0.3008553048251087 * smooth_3d_field_pt(s_f, 606, xc_f, yc_f, z_c.v,  375.0,  375.0, 13)
          + 0.1851981629980893 * smooth_3d_field_pt(s_f, 606, xc_f, yc_f, z_c.v,  187.5,  187.5, 14);
        r_core_v *= (1.0 + 0.28 * tanh(0.85 * fbm_c));
    }
    out->q_strip = q_strip_v;
    out->r_core_um = r_core_v;

    if (p->t_enabled) {
        double v_lo_e, v_hi_e;
        eval_t_stage_ends_pt(p, lam_m.v, phi_m.v, &v_lo_e, &v_hi_e);
        double gvn = sqrt(v_m.g[0]*v_m.g[0] + v_m.g[1]*v_m.g[1] + v_m.g[2]*v_m.g[2]);
        if (gvn < 0.5) gvn = 0.5;
        double d_lo_v = v_lo_e - v_m.v;
        double d_hi_v = v_m.v - v_hi_e;
        double d_v_end = ((d_lo_v > d_hi_v) ? d_lo_v : d_hi_v) / gvn;
        if (d_v_end > d_rem_base) d_rem_base = d_v_end;
    }

    if (p->strip_enabled) {
        const double *gl_use = (s_cav_id >= 0) ? lam_c.g : lam_m.g;
        double gl_n = sqrt(gl_use[0]*gl_use[0] + gl_use[1]*gl_use[1] + gl_use[2]*gl_use[2]);
        if (gl_n < 1.0e-4) gl_n = 1.0e-4;
        double d_strip_out = (lam_m.v - (q_strip_v - 0.45)) / gl_n;
        out->d_removed = d_rem_base;
        out->d_outside = (d_strip_out > d_rem_base) ? d_strip_out : d_rem_base;
    } else {
        double gr_n = sqrt(r_ref.g[0]*r_ref.g[0] + r_ref.g[1]*r_ref.g[1] + r_ref.g[2]*r_ref.g[2]);
        if (gr_n < 0.1) gr_n = 0.1;
        double d_rad_out = (r_ref.v - p->r_outer_um) / gr_n;
        double chip_pap;
        double jacket_peel = 0.0;
        double rf_pos = (r_fine > 0.0) ? r_fine : 0.0;
        if (p->is_pancake) {
            chip_pap = 210.0 * (0.5 + 0.5 * tanh(3.0 * (r_coarse - 0.20))) + 75.0 * rf_pos;
        } else {
            chip_pap = 420.0 * (0.5 + 0.5 * tanh(3.2 * (r_coarse - 0.15))) + 150.0 * rf_pos;
            double f_jac = smooth_3d_field_pt(seed_u, 401, 0.0, 0.0, zw, 100000.0, 20000.0, 64);
            jacket_peel = 2200.0 * (f_jac + 0.15);
            if (jacket_peel < 0.0) jacket_peel = 0.0;
            if (jacket_peel > 3400.0) jacket_peel = 3400.0;
        }
        double d_chip = d_rad_out + jacket_peel + chip_pap;
        double d_rem = (d_rem_base > d_chip) ? d_rem_base : d_chip;
        out->d_removed = d_rem;
        out->d_outside = (d_rad_out > d_rem) ? d_rad_out : d_rem;
    }
    double d_pk = 1.0e9, pk_sc = 1.0;
    int16_t pk_id = -1;
    int8_t pk_kind = -1;
    eval_pockets_sdf_pt(p, xw, yw, zw, &d_pk, &pk_id, &pk_kind, &pk_sc);
    out->d_pocket = d_pk;
    out->pocket_id = pk_id;
    out->pocket_kind = pk_kind;
    out->pocket_ash_scale = pk_sc;

    if (p->em_enabled && p->o10_enable_mask) {
        v3_eval_export_mask_grid_pt(
            p, xw, yw, zw, &out->export_sdf, out->export_grad,
            &out->d_from_mat, &out->ext_conc, &out->ext_up_nz
        );
    } else if (p->o10_enable_mask) {
        double c_lo = p->is_pancake ? 22.0 : 18.0;
        double c_hi = p->is_pancake ? 95.0 : 75.0;
        double collar_eff = p->o10_collar * (0.35 + 0.25 * r_coarse + 0.15 * r_fine);
        if (collar_eff < c_lo) collar_eff = c_lo;
        if (collar_eff > c_hi) collar_eff = c_hi;
        double d_u = (out->d_outside < d_pk) ? out->d_outside : d_pk;
        out->export_sdf = d_u - collar_eff;
        const double *g_src = p->strip_enabled ? out->grad_lam_carrier : out->grad_r_ref;
        out->export_grad[0] = g_src[0];
        out->export_grad[1] = g_src[1];
        out->export_grad[2] = g_src[2];
        out->d_from_mat = out->d_outside;
        out->ext_conc = 0.0;
        out->ext_up_nz = 0.0;
    } else {
        out->export_sdf = -1000.0;
        out->export_grad[0] = 1.0; out->export_grad[1] = 0.0; out->export_grad[2] = 0.0;
        out->d_from_mat = out->d_outside;
        out->ext_conc = 0.0;
        out->ext_up_nz = 0.0;
    }
    if (p->v5 != NULL && p->v5->enabled && p->o10_enable_mask && v5_cut_sdf < 1.0e5) {
        double e_c = -v5_cut_sdf - 420.0;
        double e_h = out->d_outside + 2600.0;
        double e_bay = (e_c < e_h) ? e_c : e_h;
        if (e_bay > out->export_sdf) {
            out->export_sdf = e_bay;
            out->export_grad[0] = -v5_cut_grad[0];
            out->export_grad[1] = -v5_cut_grad[1];
            out->export_grad[2] = -v5_cut_grad[2];
        }
    }
}

/* === Exact per-wrap multi-slab renderer === */

static inline double eval_lens_delam_pt(
    uint64_t seed, double u_um, double v_um, int is_pancake
) {
    const double inv_2p20 = 1.0 / (double)(1ULL << 20);
    double prob = is_pancake ? 0.22 : 0.35;
    int64_t iu0 = (int64_t)floor(u_um / 2500.0);
    int64_t iv0 = (int64_t)floor(v_um / 2500.0);
    double w_max = 0.0;
    for (int64_t di = -1; di <= 1; ++di) {
        int64_t iu = iu0 + di;
        for (int64_t dj = -1; dj <= 1; ++dj) {
            int64_t iv = iv0 + dj;
            uint64_t h0 = counter_hash_u64_pt(seed, 603, iu, iv, 0, 1);
            double u_ex = (double)(h0 & 0xFFFFFULL) * inv_2p20;
            if (u_ex >= prob) continue;
            uint64_t h1 = counter_hash_u64_pt(seed, 603, iu, iv, 0, 2);
            uint64_t h2 = counter_hash_u64_pt(seed, 603, iu, iv, 0, 3);
            double uu  = (double)((h0 >> 20) & 0xFFFFFULL) * inv_2p20;
            double uv  = (double)((h0 >> 40) & 0xFFFFFULL) * inv_2p20;
            double ua  = (double)((h1 >> 0)  & 0xFFFFFULL) * inv_2p20;
            double ub  = (double)((h1 >> 20) & 0xFFFFFULL) * inv_2p20;
            double uan = (double)((h1 >> 40) & 0xFFFFFULL) * inv_2p20;
            double ug  = (double)((h2 >> 0)  & 0xFFFFFULL) * inv_2p20;
            double up1 = (double)((h2 >> 20) & 0xFFFFFULL) * inv_2p20 * TWO_PI;
            double up2 = (double)((h2 >> 40) & 0xFFFFFULL) * inv_2p20 * TWO_PI;
            double uc = ((double)iu + 0.5 + 0.25 * (2.0 * uu - 1.0)) * 2500.0;
            double vc = ((double)iv + 0.5 + 0.25 * (2.0 * uv - 1.0)) * 2500.0;
            double a_ax = 500.0 + 1500.0 * ua;
            double b_ax = 300.0 + 700.0 * ub;
            double du = u_um - uc, dv = v_um - vc;
            double max_ax = (a_ax > b_ax) ? a_ax : b_ax;
            if (fabs(du) > 1.32 * max_ax || fabs(dv) > 1.32 * max_ax) continue;
            double ang = M_PI * uan;
            double ca = cos(ang), sa = sin(ang);
            double dup = du * ca + dv * sa;
            double dvp = -du * sa + dv * ca;
            double th_loc = atan2(dvp / b_ax, dup / a_ax);
            double rim_j = 1.0 + 0.18 * sin(3.0 * th_loc + up1) + 0.12 * cos(5.0 * th_loc + up2);
            double rho2 = ((dup / a_ax) * (dup / a_ax) + (dvp / b_ax) * (dvp / b_ax)) / (rim_j * rim_j);
            if (rho2 < 1.0) {
                double w_d = (15.0 + 45.0 * ug) * sqrt(1.0 - rho2);
                if (w_d > w_max) w_max = w_d;
            }
        }
    }
    return w_max;
}

static inline void eval_wrap_compartments_pt(
    const ScrollParamsC *p, int64_t k, double u_um, double v_um, double w_slot,
    double x_ref, double y_ref, double r_ref, double f_comp,
    double *w_air_lo, double *t_eff, double *w_delam, double *mu_ply, double *crack_atten
) {
    (void)k;
    uint64_t seed = (uint64_t)p->seed;
    int is_v5 = (p->v5 != NULL && p->v5->enabled);
    double f_thick = smooth_sheet_field_pt(
        seed, 201, 0, u_um, v_um, is_v5 ? 2400.0 : 4500.0, is_v5 ? 2000.0 : 2400.0, 0
    );
    double f_pos = smooth_sheet_field_pt(
        seed, 202, 0, u_um, v_um, is_v5 ? 1800.0 : 4200.0, is_v5 ? 1900.0 : 3800.0, 0
    );
    double f_pos_cr = smooth_sheet_field_pt(
        seed, 202, 0, u_um, v_um, is_v5 ? 760.0 : 720.0, is_v5 ? 820.0 : 960.0, 19
    );

    double f_wrap = smooth_sheet_field_pt(seed, 201, 0, u_um, v_um, 14000.0, 24000.0, 77);
    double u_wk = 0.5 + 0.5 * tanh(0.85 * f_wrap);
    double wrap_t = p->is_pancake
        ? (0.85 + 0.30 * u_wk)
        : (is_v5 ? (0.62 + 0.78 * u_wk) : (0.72 + 0.58 * u_wk));
    double f_thick_hi = smooth_sheet_field_pt(
        seed, 201, 0, u_um, v_um, is_v5 ? 600.0 : 650.0, is_v5 ? 540.0 : 550.0, 27
    );
    double comp_t = 1.0 + 0.14 * tanh(0.75 * f_comp);
    double thick_mod;
    if (is_v5 && !p->is_pancake) {
        double f_t_mic = smooth_sheet_field_pt(seed, 201, 0, u_um, v_um, 780.0, 860.0, 28);
        thick_mod = (1.0 + 0.20 * tanh(0.85 * f_thick) + 0.34 * tanh(1.00 * f_thick_hi))
                  * (0.86 + 0.48 * tanh(1.00 * f_t_mic));
    } else {
        thick_mod = 1.0
            + (p->is_pancake ? 0.10 : 0.15) * tanh(0.75 * f_thick)
            + (p->is_pancake ? 0.14 : 0.32) * tanh(0.85 * f_thick_hi);
    }
    double t0 = p->ply_t0_um * wrap_t * thick_mod * comp_t;
    double u_mod = fmod(u_um + (double)(p->seed % 97) * 1700.0, p->kollesis_period_um);
    if (u_mod < 0.0) u_mod += p->kollesis_period_um;
    int is_kol = (u_mod >= 0.0 && u_mod < p->kollesis_width_um);

    double r_norm = r_ref / ((p->r_outer_um > 1.0) ? p->r_outer_um : 1.0);
    if (r_norm < 0.0) r_norm = 0.0; else if (r_norm > 1.2) r_norm = 1.2;
    double safe_gap_base = (p->gap_min_um < 0.15 * w_slot) ? p->gap_min_um : (0.15 * w_slot);
    double s_skin = 1.0;
    double safe_gap = safe_gap_base;
    if (is_v5 && p->is_pancake) {
        double skin_u = (r_norm - 0.84) / 0.14;
        if (skin_u < 0.0) skin_u = 0.0; else if (skin_u > 1.0) skin_u = 1.0;
        s_skin = skin_u * skin_u * (3.0 - 2.0 * skin_u);
        safe_gap = s_skin * safe_gap_base;
    }
    double t_cap = 0.5 * (w_slot - safe_gap);
    if (t_cap < 0.5) t_cap = 0.5;
    double t_floor = (p->ply_t_min_um < t_cap) ? p->ply_t_min_um : t_cap;
    double t_w = (t0 < t_floor) ? t_floor : ((t0 > t_cap) ? t_cap : t0);
    double w_fuse = 0.0;
    double f_gran = 0.0;
    if (is_v5) {
        f_gran = smooth_3d_field_pt(
            seed, 301, x_ref, y_ref, v_um,
            p->is_pancake ? 540.0 : 720.0, p->is_pancake ? 480.0 : 720.0, 43
        );
        double g_mat;
        double t_l;
        if (p->is_pancake) {
            double sin_phi = y_ref / ((r_ref > 1.0) ? r_ref : 1.0);
            double s2 = sin_phi * sin_phi;
            double flat_w = s2 * s2 * s2;
            double r_tap = ov_clamp((r_norm - 0.24) / 0.28, 0.0, 1.0);
            double u_op = ov_clamp(0.5 + 0.5 * tanh(1.45 * f_gran + 0.55 * f_comp - 0.35), 0.0, 1.0);
            double f_flat = ov_clamp(flat_w * r_tap * u_op, 0.0, 1.0);
            double sk_f = s_skin * flat_w;
            double open_pan = (sk_f > f_flat) ? sk_f : f_flat;
            w_fuse = 1.0 - 0.86 * open_pan;
            g_mat = open_pan * (10.0 + 24.0 * (0.5 + 0.5 * tanh(0.9 * f_thick_hi + 0.55 * f_gran)));
            t_l = t_w * (0.88 + 0.12 * w_fuse);
        } else {
            double f_sig = 2.6 * (f_comp + 0.40 * f_gran + 0.55 * f_wrap + 0.05);
            if (f_sig < -12.0) f_sig = -12.0; else if (f_sig > 12.0) f_sig = 12.0;
            double sf = (220.0 - w_slot) / 95.0;
            if (sf < 0.0) sf = 0.0; else if (sf > 1.0) sf = 1.0;
            w_fuse = 0.92 * (1.0 / (1.0 + exp(-f_sig))) * sf;
            g_mat = 2.5 + 7.5 * (0.5 + 0.5 * tanh(f_thick_hi));
            t_l = t_w * (0.82 + 0.18 * w_fuse);
        }
        if (t_l < t_floor) t_l = t_floor; else if (t_l > t_cap) t_l = t_cap;
        double t_mat = 0.5 * (w_slot - g_mat);
        if (t_mat < t_l) t_mat = t_l;
        double t_f = t_l + w_fuse * (t_mat - t_l);
        t_w = (t_f < t_floor) ? t_floor : ((t_f > t_cap) ? t_cap : t_f);
    }
    double te = t_w;
    if (is_kol) {
        double tk = 1.38 * t_w;
        te = (tk < t_floor) ? t_floor : ((tk > t_cap) ? t_cap : tk);
    }

    /* A2 discrete elliptic lens delamination (+ V5 asymmetric sheet-following parting pockets) */
    double w_air = w_slot - 2.0 * te;
    if (w_air < 0.0) w_air = 0.0;
    double w_lens = eval_lens_delam_pt(seed, u_um, v_um, p->is_pancake);
    if (is_v5) {
        if (p->is_pancake) {
            double f_sp_p = smooth_sheet_field_pt(seed, 202, 0, u_um, v_um, 640.0, 520.0, 29);
            double sin_phi_l = y_ref / ((r_ref > 1.0) ? r_ref : 1.0);
            double s2_l = sin_phi_l * sin_phi_l;
            double flat_w_l = s2_l * s2_l * s2_l;
            double sk_l = s_skin * flat_w_l;
            double env_p = (sk_l > 0.85 * flat_w_l) ? sk_l : (0.85 * flat_w_l);
            double s_op_p = ov_clamp((w_air - 14.0) / 55.0, 0.0, 1.0) * flat_w_l;
            double th_sp = ov_clamp(tanh(1.5 * f_sp_p - 0.55), 0.0, 1.0);
            w_lens = w_lens * env_p * (1.0 - 0.80 * w_fuse) + (16.0 + 0.35 * w_air) * s_op_p * th_sp;
        } else {
            w_lens *= (1.0 - 0.35 * w_fuse);
            double f_sp = smooth_sheet_field_pt(seed, 202, 0, u_um, v_um, 620.0, 640.0, 29);
            double s_op = (w_air - 30.0) / 75.0;
            if (s_op < 0.0) s_op = 0.0; else if (s_op > 1.0) s_op = 1.0;
            w_lens += w_air * 0.64 * s_op * (0.5 + 0.5 * tanh(1.65 * f_sp));
        }
    }
    double t_floor_dl = (0.5 * t_floor < 0.25 * w_slot) ? (0.5 * t_floor) : (0.25 * w_slot);
    double max_dl = w_slot - 2.0 * t_floor_dl;
    if (max_dl < 0.0) max_dl = 0.0;
    double w_dl = (w_lens < max_dl) ? w_lens : max_dl;
    double thin_need = (w_dl > w_air) ? (w_dl - w_air) : 0.0;
    double te_new = te - 0.5 * thin_need;
    double w_air_rem = w_slot - 2.0 * te_new - w_dl;
    if (w_air_rem < 0.0) w_air_rem = 0.0;

    double frac_lo;
    if (is_v5 && !p->is_pancake) {
        double f_pm = smooth_sheet_field_pt(seed, 202, 0, u_um, v_um, 780.0, 860.0, 23);
        double ep = 0.55 * f_pos + 0.55 * f_pos_cr + 0.65 * tanh(1.15 * f_pm);
        if (ep < -4.0) ep = -4.0; else if (ep > 4.0) ep = 4.0;
        frac_lo = 0.04 + 0.92 / (1.0 + exp(-1.55 * ep));
    } else {
        double ep = is_v5 ? (0.75 * f_pos + 0.60 * f_pos_cr) : (0.85 * f_pos + 0.95 * f_pos_cr);
        if (ep < -4.0) ep = -4.0; else if (ep > 4.0) ep = 4.0;
        frac_lo = is_v5
            ? (0.04 + 0.92 / (1.0 + exp(-1.65 * ep)))
            : (1.0 / (1.0 + exp(-2.0 * ep)));
    }
    *w_air_lo = w_air_rem * frac_lo;
    *w_delam = w_dl;
    *t_eff = te_new;

    double u_bend = 0.0;
    if (is_v5 && p->is_pancake) {
        double sin_phi_b = y_ref / ((r_ref > 1.0) ? r_ref : 1.0);
        double s2_b = sin_phi_b * sin_phi_b;
        double flat_wb = s2_b * s2_b * s2_b;
        u_bend = (1.0 - flat_wb) * ov_clamp((0.82 - r_norm) / 0.28, 0.0, 1.0);
    }
    double t_ref_mass = is_v5 ? (t0 + w_fuse * (t_w - t0)) : t0;
    double ratio = t_ref_mass / ((t_w > 1.0) ? t_w : 1.0);
    double ratio_hi = is_v5 ? (p->is_pancake ? 1.14 : 1.06) : 1.18;
    if (ratio < 0.84) ratio = 0.84; else if (ratio > ratio_hi) ratio = ratio_hi;
    if (u_bend > 0.0) ratio += u_bend * (1.0 - ratio);
    double dl_mass = te / ((te_new > 1.0) ? te_new : 1.0);
    double dl_cap = (is_v5 && !p->is_pancake) ? 1.12 : 1.8;
    if (dl_mass < 1.0) dl_mass = 1.0; else if (dl_mass > dl_cap) dl_mass = dl_cap;
    double fuse_w = (18.0 - w_air_rem) / 18.0;
    if (fuse_w < 0.0) fuse_w = 0.0; else if (fuse_w > 1.0) fuse_w = 1.0;
    double lig_c = (is_v5 && !p->is_pancake) ? 0.05 : (p->is_pancake ? 0.06 : 0.16);
    double lignin = 1.0 + lig_c * fuse_w * (0.65 + 0.35 * tanh(0.8 * f_comp));
    double mottle = 1.0;
    if (is_v5) {
        if (p->is_pancake) {
            double f_por = smooth_3d_field_pt(
                seed, 301, x_ref, y_ref, v_um, 200.0, 180.0, 47
            );
            double wrap_keep = 1.0 - 0.85 * u_bend;
            mottle = 1.0 + w_fuse * (
                wrap_keep * (0.09 * tanh(f_thick) + 0.08 * tanh(f_thick_hi))
                + 0.24 * tanh(0.95 * f_gran)
                + 0.14 * tanh(f_por)
            );
        } else {
            mottle = 1.0 + w_fuse * (
                0.06 * tanh(f_thick)
                + 0.05 * tanh(f_thick_hi)
                + 0.08 * tanh(0.90 * f_gran)
            );
        }
    }
    double rad_grad = p->is_pancake ? (1.12 - 0.20 * r_norm) : (0.96 + 0.07 * r_norm);
    double mu = p->c_mu_scale * ratio * dl_mass * lignin * mottle * rad_grad;
    if (is_kol) mu *= (is_v5 && p->is_pancake) ? 1.04 : 1.10;
    *mu_ply = mu;
    *crack_atten = 1.0;
}

static inline double eval_q_slab_sorted(
    double lo, double hi, double center, double a, double b, double c,
    const ScrollParamsC *p, int use_marginal
) {
    if (!use_marginal) {
        return plane_box_cdf_sorted(hi, center, a, b, c)
             - plane_box_cdf_sorted(lo, center, a, b, c);
    }
    double acc = 0.0;
    for (int t = 0; t < p->n_taps; ++t) {
        double wt = p->tap_weights[t];
        if (fabs(wt) < EPS) continue;
        double cs = center - p->tap_offsets_um[t];
        acc += wt * (plane_box_cdf_sorted(hi, cs, a, b, c)
                   - plane_box_cdf_sorted(lo, cs, a, b, c));
    }
    return acc;
}

#include "scroll_texture.h"

static inline double eval_internal_cleft_sdf_pt(
    const ScrollParamsC *p, double r_ref, double x_ref, double y_ref, double z_ref
) {
    uint64_t seed = (uint64_t)p->seed;
    double r_den = (p->r_outer_um > 1.0) ? p->r_outer_um : 1.0;
    if (p->is_pancake) {
        double f_rad_p = smooth_3d_field_pt(seed, 401, r_ref, 0.0, z_ref, 650.0, 3600.0, 86);
        double f_ang_p = smooth_3d_field_pt(seed, 401, x_ref, y_ref, z_ref, 3200.0, 3600.0, 87);
        double f_wl_p = smooth_3d_field_pt(seed, 401, x_ref, y_ref, z_ref, 480.0, 320.0, 88);
        double rk_p = (0.80 - r_ref / r_den) / 0.14;
        if (rk_p < 0.0) rk_p = 0.0; else if (rk_p > 1.0) rk_p = 1.0;
        double sc_p = (0.55 * f_rad_p + 0.65 * f_ang_p + 0.30 * f_wl_p) * rk_p - 1.92;
        return -sc_p * 700.0;
    }
    double f_rad = smooth_3d_field_pt(seed, 401, r_ref, 0.0, z_ref, 1050.0, 3800.0, 86);
    double f_ang = smooth_3d_field_pt(seed, 401, x_ref, y_ref, z_ref, 2100.0, 3800.0, 87);
    double f_wall = smooth_3d_field_pt(seed, 401, x_ref, y_ref, z_ref, 520.0, 260.0, 88);
    double r_keep = (0.82 - r_ref / r_den) / 0.14;
    if (r_keep < 0.0) r_keep = 0.0; else if (r_keep > 1.0) r_keep = 1.0;
    double score = (0.38 * f_rad + 0.78 * f_ang + 0.42 * f_wall) * r_keep - 1.68;
    return -score * 900.0;
}

#include "scroll_v4_shards.h"
#include "scroll_v4_damage.h"
#include "scroll_v4_render.h"

static void render_one_point(
    const ScrollParamsC *p, double xw, double yw, double zw,
    double hx, double hy, double hz,
    int inc_cupping, int inc_micro, int inc_minerals, int use_marginal,
    double *out_y, double *out_fm, int *out_need_ref
) {
    if (p->v4 != NULL && p->v4->enabled) {
        v4_render_one_point(
            p, xw, yw, zw, hx, hy, hz,
            inc_cupping, inc_micro, inc_minerals, use_marginal,
            out_y, out_fm, out_need_ref
        );
        return;
    }
    DecodePt dec;
    decode_one_point(p, xw, yw, zw, &dec);
    *out_need_ref = 0;

    double fm = 1.0;
    if (p->o10_enable_mask) {
        double ma, mb, mc;
        if (p->em_enabled) {
            double gen = sqrt(dec.export_grad[0]*dec.export_grad[0]
                            + dec.export_grad[1]*dec.export_grad[1]
                            + dec.export_grad[2]*dec.export_grad[2]);
            if (gen < EPS) gen = EPS;
            sort3_desc(
                hx * fabs(dec.export_grad[0] / gen),
                hy * fabs(dec.export_grad[1] / gen),
                hz * fabs(dec.export_grad[2] / gen),
                &ma, &mb, &mc
            );
        } else {
            const double *g_hull = p->strip_enabled ? dec.grad_lam_carrier : dec.grad_r_ref;
            double grn = sqrt(g_hull[0]*g_hull[0] + g_hull[1]*g_hull[1] + g_hull[2]*g_hull[2]);
            if (grn < EPS) grn = EPS;
            int near_end = (zw < p->o10_z_lo + 4000.0) || (zw > p->o10_z_hi - 4000.0);
            int use_z = near_end && (dec.d_removed > dec.d_outside - 1.0e-3);
            double nx = use_z ? 0.0 : (g_hull[0] / grn);
            double ny = use_z ? 0.0 : (g_hull[1] / grn);
            double nz = use_z ? 1.0 : (g_hull[2] / grn);
            if (dec.d_pocket < dec.d_outside) {
                sort3_desc(0.58 * hx, 0.58 * hy, 0.58 * hz, &ma, &mb, &mc);
            } else {
                sort3_desc(hx * nx, hy * ny, hz * nz, &ma, &mb, &mc);
            }
        }
        fm = plane_box_cdf_sorted(0.0, dec.export_sdf, ma, mb, mc);
        if (fm <= 1.0e-7) {
            *out_y = 0.0;
            *out_fm = 0.0;
            return;
        }
    }

    /* Carrier Lambda-space normal & pitch (reduces bit-for-bit to V1 when s_count == 0) */
    double gln = sqrt(dec.grad_lam_carrier[0]*dec.grad_lam_carrier[0]
                    + dec.grad_lam_carrier[1]*dec.grad_lam_carrier[1]
                    + dec.grad_lam_carrier[2]*dec.grad_lam_carrier[2]);
    if (gln < EPS) gln = EPS;
    double d_pitch = 1.0 / gln;
    double vox_eff = cbrt(hx * hy * hz);
    if ((fm > 0.005 && fm < 0.995)
        || (vox_eff >= 25.0 && vox_eff <= 55.0 && fm > 0.005
            && (dec.d_pocket < 2.0 * vox_eff
                || (dec.hinge.strain > 0.04 && fabs(dec.hinge.s_tau_um) < 2.0 * vox_eff)
                || (dec.s_cavern_id >= 0 && (dec.s_cavern_xi < 0.08 || dec.s_cavern_xi > 0.92))))) {
        *out_need_ref = 1;
    }
    double wx_n = hx * fabs(dec.grad_lam_carrier[0]) * d_pitch;
    double wy_n = hy * fabs(dec.grad_lam_carrier[1]) * d_pitch;
    double wz_n = hz * fabs(dec.grad_lam_carrier[2]) * d_pitch;
    double wa, wb, wc;
    sort3_desc(wx_n, wy_n, wz_n, &wa, &wb, &wc);
    int is_v5 = (p->v5 != NULL && p->v5->enabled);
    int has_v5_ribbons = (is_v5 && p->v5->r_n_segs > 0);
    double tap_reach = 0.0;
    if (is_v5 && use_marginal && p->n_taps > 0) {
        for (int t = 0; t < p->n_taps; ++t) {
            double at = fabs(p->tap_offsets_um[t]);
            if (at > tap_reach) tap_reach = at;
        }
    }
    double den_span = (d_pitch > 10.0) ? d_pitch : 10.0;
    if (is_v5) {
        double gmn = sqrt(dec.grad_lam[0]*dec.grad_lam[0]
                        + dec.grad_lam[1]*dec.grad_lam[1]
                        + dec.grad_lam[2]*dec.grad_lam[2]);
        if (gmn < EPS) gmn = EPS;
        double d_m = 1.0 / gmn;
        if (d_m < 10.0) d_m = 10.0;
        if (d_m < den_span) den_span = d_m;
    }
    double w_tot_turns = (wa + wb + wc + 2.0 * tap_reach) / den_span;
    int k_span = (int)ceil(0.5 * w_tot_turns) + 1;
    int max_ks = is_v5 ? 10 : 6;
    if (k_span > max_ks) k_span = max_ks;

    int64_t k_center = (int64_t)llround(dec.lam);
    uint64_t seed = (uint64_t)p->seed;
    double r_eff_u = (dec.r_ref > 500.0) ? dec.r_ref : 500.0;
    double gu[3] = {
        r_eff_u * dec.grad_phi[0], r_eff_u * dec.grad_phi[1], r_eff_u * dec.grad_phi[2]
    };
    double gv[3] = {dec.grad_z_ref[0], dec.grad_z_ref[1], dec.grad_z_ref[2]};
    double w_u_fp = hx * fabs(gu[0]) + hy * fabs(gu[1]) + hz * fabs(gu[2]);
    double w_v_fp = hx * fabs(gv[0]) + hy * fabs(gv[1]) + hz * fabs(gv[2]);
    double eps0_cr = p->cr_enabled ? p->cr_eps0_strain : 0.0;

    /* Scroll-intrinsic 3D compaction strictly for ply thickness t0 (no blurry multipliers!) */
    double x_ref = dec.r_ref * cos(dec.phi_ref);
    double y_ref = dec.r_ref * sin(dec.phi_ref);
    double f_comp = smooth_3d_field_pt(seed, 301, x_ref, y_ref, dec.z_ref, 3600.0, 4800.0, 41);
    double u_bend_v5 = 0.0;
    if (is_v5 && p->is_pancake) {
        double sin_phi_b = y_ref / ((dec.r_ref > 1.0) ? dec.r_ref : 1.0);
        double s2_b = sin_phi_b * sin_phi_b;
        double flat_wb = s2_b * s2_b * s2_b;
        double r_out_b = (p->r_outer_um > 1.0) ? p->r_outer_um : 1.0;
        double r_norm_b = ov_clamp(dec.r_ref / r_out_b, 0.0, 1.2);
        u_bend_v5 = (1.0 - flat_wb) * ov_clamp((0.82 - r_norm_b) / 0.28, 0.0, 1.0);
    }

    /* Per-scroll material-transported ply twist angles */
    double cr_tw, sr_tw, cv_tw, sv_tw;
    v3_ply_twist_sincos_pt(seed, &cr_tw, &sr_tw, &cv_tw, &sv_tw);
    double vs_r[3] = {
        hx * (-sr_tw*gu[0] + cr_tw*gv[0]),
        hy * (-sr_tw*gu[1] + cr_tw*gv[1]),
        hz * (-sr_tw*gu[2] + cr_tw*gv[2])
    };
    double vt_r[3] = {
        hx * ( cr_tw*gu[0] + sr_tw*gv[0]),
        hy * ( cr_tw*gu[1] + sr_tw*gv[1]),
        hz * ( cr_tw*gu[2] + sr_tw*gv[2])
    };
    double vs_v[3] = {
        hx * (cv_tw*gu[0] + sv_tw*gv[0]),
        hy * (cv_tw*gu[1] + sv_tw*gv[1]),
        hz * (cv_tw*gu[2] + sv_tw*gv[2])
    };
    double vt_v[3] = {
        hx * (-sv_tw*gu[0] + cv_tw*gv[0]),
        hy * (-sv_tw*gu[1] + cv_tw*gv[1]),
        hz * (-sv_tw*gu[2] + cv_tw*gv[2])
    };
    double wsr_a, wsr_b, wsr_c, wtr_a, wtr_b, wtr_c;
    double wsv_a, wsv_b, wsv_c, wtv_a, wtv_b, wtv_c;
    sort3_desc(vs_r[0], vs_r[1], vs_r[2], &wsr_a, &wsr_b, &wsr_c);
    sort3_desc(vt_r[0], vt_r[1], vt_r[2], &wtr_a, &wtr_b, &wtr_c);
    sort3_desc(vs_v[0], vs_v[1], vs_v[2], &wsv_a, &wsv_b, &wsv_c);
    sort3_desc(vt_v[0], vt_v[1], vt_v[2], &wtv_a, &wtv_b, &wtv_c);

    double mu_sum = 0.0;
    double frac_sum = 0.0;

    /* Precompute shared beta boundaries + exact A4 gradients mapped forward through chain */
    double b_m_arr[22], db_dp_arr[22], db_dz_arr[22];
    double s1_l[22], s1_r[22], s1p_l[22], s1z_l[22], s1p_r[22], s1z_r[22];
    double lam_edge_l[22], lam_edge_r[22];
    double lp_edge_l[22], lz_edge_l[22], lp_edge_r[22], lz_edge_r[22];
    int n_edges = 2 * k_span + 2;
    V5OctCache v5_c0, v5_c1;
    double v5_cp = 1.0, v5_sp = 0.0;
    if (is_v5 && p->v5->pw_enabled) {
        v5_cp = cos(dec.phi_ref);
        v5_sp = sin(dec.phi_ref);
        double q_mid = (double)k_center + dec.phi_ref / TWO_PI;
        v5_c0.j_base = (int64_t)floor(q_mid / p->v5->pw_delta0) - 14;
        v5_c0.valid_mask = 0U;
        v5_c1.j_base = (int64_t)floor(q_mid / p->v5->pw_delta1) - 14;
        v5_c1.valid_mask = 0U;
    }
    for (int i = 0; i < n_edges; ++i) {
        int64_t kh = k_center - k_span + i;
        double th_h = TWO_PI * ((double)kh - 0.5) + dec.phi_ref;
        double bv, bp, bz;
        if (is_v5) {
            double u_b = arc_length_u_pt(p, th_h);
            double r_b, dr_dq_b;
            spiral_r_of_q_pt(p, th_h / TWO_PI, &r_b, &dr_dq_b);
            double du_dth = hypot(r_b, dr_dq_b / TWO_PI);
            eval_shared_beta_v5_grad_pt(seed, u_b, du_dth, dec.z_c, &bv, &bp, &bz);
        } else {
            eval_shared_beta_grad_pt(seed, kh, th_h, dec.z_c, &bv, &bp, &bz);
        }
        b_m_arr[i] = ((double)kh - 0.5) + bv;
        db_dp_arr[i] = bp;
        db_dz_arr[i] = bz;
        if (is_v5 && p->v5->pw_enabled) {
            double wv, wdk, wdp, wdz;
            v5_packet_warp_fwd_cached_pt(
                p->v5, seed, b_m_arr[i], dec.phi_ref, v5_cp, v5_sp, dec.z_c,
                &v5_c0, &v5_c1, &wv, &wdk, &wdp, &wdz
            );
            b_m_arr[i] = wv;
            db_dp_arr[i] = wdk * db_dp_arr[i] + wdp;
            db_dz_arr[i] = wdk * db_dz_arr[i] + wdz;
        }
    }
    eval_s_block_forward_batch_lr_grad_filtered_pt(
        p, n_edges, b_m_arr, db_dp_arr, db_dz_arr, dec.phi_ref, dec.z_c, 1,
        s1_l, s1_r, s1p_l, s1z_l, s1p_r, s1z_r
    );
    for (int i = 0; i < n_edges; ++i) {
        double ll, llp, llz, lr, lrp, lrz;
        v3_eval_b_pkt_forward_scalar_grad(
            p, s1_l[i], s1p_l[i], s1z_l[i], dec.phi_ref, dec.z_c, 0, &ll, &llp, &llz
        );
        v3_eval_b_pkt_forward_scalar_grad(
            p, s1_r[i], s1p_r[i], s1z_r[i], dec.phi_ref, dec.z_c, 1, &lr, &lrp, &lrz
        );
        int same_lr = (ll == lr && llp == lrp && llz == lrz);
        double tmp_l, tmp_r, tmp_lp, tmp_lz, tmp_rp, tmp_rz;
        eval_s_block_forward_batch_lr_grad_filtered_pt(
            p, 1, &ll, &llp, &llz, dec.phi_ref, dec.z_c, 2,
            &tmp_l, &tmp_r, &tmp_lp, &tmp_lz, &tmp_rp, &tmp_rz
        );
        v3_eval_b_macro_forward_scalar_grad(
            p, tmp_l, tmp_lp, tmp_lz, dec.phi_ref, dec.z_c, &ll, &llp, &llz
        );
        v3_eval_crumple_forward_scalar_grad(
            p, ll, llp, llz, dec.phi_ref, dec.z_c,
            &lam_edge_l[i], &lp_edge_l[i], &lz_edge_l[i]
        );
        if (same_lr) {
            lam_edge_r[i] = lam_edge_l[i];
            lp_edge_r[i] = lp_edge_l[i];
            lz_edge_r[i] = lz_edge_l[i];
        } else {
            eval_s_block_forward_batch_lr_grad_filtered_pt(
                p, 1, &lr, &lrp, &lrz, dec.phi_ref, dec.z_c, 2,
                &tmp_l, &tmp_r, &tmp_lp, &tmp_lz, &tmp_rp, &tmp_rz
            );
            v3_eval_b_macro_forward_scalar_grad(
                p, tmp_r, tmp_rp, tmp_rz, dec.phi_ref, dec.z_c, &lr, &lrp, &lrz
            );
            v3_eval_crumple_forward_scalar_grad(
                p, lr, lrp, lrz, dec.phi_ref, dec.z_c,
                &lam_edge_r[i], &lp_edge_r[i], &lz_edge_r[i]
            );
        }
    }

    /* Pre-filter B6 crack zones once per voxel (r_fbm depends only on xw, yw, zw) */
    int32_t cz_act_id[24];
    double cz_tn_fbm[24], cz_ap_arr[24], cz_fp_arr[24];
    int n_cz_act = 0;
    double half_w_cz = 0.5 * vox_eff;
    for (int32_t c = 0; c < p->cz_count && n_cz_act < 24; ++c) {
        double dx = xw - p->cz_origin_xyz[3*c + 0];
        double dy = yw - p->cz_origin_xyz[3*c + 1];
        double dz = zw - p->cz_origin_xyz[3*c + 2];
        double xi_s = dx*p->cz_s_hat[3*c + 0] + dy*p->cz_s_hat[3*c + 1] + dz*p->cz_s_hat[3*c + 2];
        double xi_e = dx*p->cz_e_hat[3*c + 0] + dy*p->cz_e_hat[3*c + 1] + dz*p->cz_e_hat[3*c + 2];
        double as_c = p->cz_half_as_um[c], ae_c = p->cz_half_ae_um[c];
        if (fabs(xi_s) >= as_c || fabs(xi_e) >= ae_c) continue;
        double tn = dx*p->cz_n_hat[3*c + 0] + dy*p->cz_n_hat[3*c + 1] + dz*p->cz_n_hat[3*c + 2];
        if (fabs(tn) > p->cz_band_w_um[c] + p->cz_fbm_amp_um[c] * 2.2 + half_w_cz) continue;
        double r_fbm, ds_, de_;
        double amp_c = p->cz_fbm_amp_um[c];
        v3_eval_fbm_2d_6oct(p->seed, V3_CH_CRACK_ZONE, 300 + c, xi_s, xi_e, amp_c, &r_fbm, &ds_, &de_);
        double e2 = (1.0 - (xi_s / as_c) * (xi_s / as_c)) * (1.0 - (xi_e / ae_c) * (xi_e / ae_c));
        double env_raw = (e2 > 0.0) ? sqrt(e2) : 0.0;
        cz_act_id[n_cz_act] = c;
        if (is_v5) {
            double step_s = 0.55 * amp_c * (
                tanh((xi_s - 0.18 * xi_e) / 420.0)
                - 0.65 * tanh((xi_s + 0.22 * xi_e - 1800.0) / 380.0)
            );
            double env = env_raw * 2.2;
            if (env > 1.0) env = 1.0;
            double amp_d = (amp_c > 1.0) ? amp_c : 1.0;
            double w_mod = 0.18 + 1.15 * (0.5 + 0.5 * tanh(1.8 * r_fbm / amp_d));
            if (w_mod < 0.0) w_mod = 0.0;
            cz_tn_fbm[n_cz_act] = tn - (r_fbm + step_s);
            cz_ap_arr[n_cz_act] = p->cz_aperture_um[c] * env * w_mod;
        } else {
            cz_tn_fbm[n_cz_act] = tn - r_fbm;
            cz_ap_arr[n_cz_act] = p->cz_aperture_um[c] * env_raw;
        }
        cz_fp_arr[n_cz_act] = p->cz_fill_prob[c];
        n_cz_act++;
    }

    for (int i = 0; i < 2 * k_span + 1; ++i) {
        int64_t k_nb = k_center - k_span + i;
        if (k_nb < 0 || k_nb >= p->n_turns) continue;
        double th_nb = TWO_PI * (double)k_nb + dec.phi_ref;
        double u_nb = arc_length_u_pt(p, th_nb);
        double f_strip = 1.0;
        if (p->strip_enabled) {
            if (is_v5 && p->is_pancake) {
                f_strip = ov_clamp((dec.q_strip - (double)k_nb) / 1.25, 0.0, 1.0);
                if (f_strip <= 1.0e-6) continue;
            } else {
                if (is_wrap_stripped_pt(seed, k_nb, u_nb, dec.z_ref, dec.q_strip)) continue;
            }
            if (dec.r_core_um > 1.0) {
                double r_nb, dr_nb;
                spiral_r_of_q_pt(p, (double)k_nb + dec.phi_ref / TWO_PI, &r_nb, &dr_nb);
                if (r_nb < dec.r_core_um) continue;
            }
        }
        double lam_lo = lam_edge_r[i];
        double lam_hi = lam_edge_l[i + 1];
        double dm_dp = 0.5 * (lp_edge_r[i] + lp_edge_l[i + 1]);
        double dm_dz = 0.5 * (lz_edge_r[i] + lz_edge_l[i + 1]);
        double g_sl[3];
        for (int d = 0; d < 3; ++d) {
            g_sl[d] = dec.grad_lam_carrier[d] - dm_dp * dec.grad_phi[d] - dm_dz * dec.grad_z_c[d];
        }
        double gsn = sqrt(g_sl[0]*g_sl[0] + g_sl[1]*g_sl[1] + g_sl[2]*g_sl[2]);
        if (gsn < EPS) gsn = EPS;
        double d_p = 1.0 / gsn;
        double nh[3] = {g_sl[0] * d_p, g_sl[1] * d_p, g_sl[2] * d_p};
        double vn[3] = {hx * nh[0], hy * nh[1], hz * nh[2]};
        double wna, wnb, wnc;
        sort3_desc(vn[0], vn[1], vn[2], &wna, &wnb, &wnc);

        double w_slot = (lam_hi - lam_lo) * d_p;
        if (w_slot < 5.0) w_slot = 5.0;
        double a_lo, t_p, w_dl, mu_ply, cr_att;
        eval_wrap_compartments_pt(
            p, k_nb, u_nb, dec.z_ref, w_slot, x_ref, y_ref, dec.r_ref, f_comp,
            &a_lo, &t_p, &w_dl, &mu_ply, &cr_att
        );

        double base_n = lam_lo * d_p;
        double center_n = dec.lam_carrier * d_p;
        double f_slot = eval_q_slab_sorted(base_n, base_n + w_slot,
                                           center_n, wna, wnb, wnc, p, use_marginal);
        double f_r_raw = eval_q_slab_sorted(base_n + a_lo, base_n + a_lo + t_p,
                                            center_n, wna, wnb, wnc, p, use_marginal);
        double f_v_raw = eval_q_slab_sorted(base_n + a_lo + t_p + w_dl,
                                            base_n + a_lo + 2.0 * t_p + w_dl,
                                            center_n, wna, wnb, wnc, p, use_marginal);
        if (has_v5_ribbons) {
            double cut_r = v5_r_src_cut_frac_box(p->v5, xw, yw, zw, hx, hy, hz, k_nb, 2);
            double cut_v = v5_r_src_cut_frac_box(p->v5, xw, yw, zw, hx, hy, hz, k_nb, 4);
            if (cut_r > 0.0) {
                f_r_raw -= cut_r;
                if (f_r_raw < 0.0) f_r_raw = 0.0;
            }
            if (cut_v > 0.0) {
                f_v_raw -= cut_v;
                if (f_v_raw < 0.0) f_v_raw = 0.0;
            }
        }
        double f_tear = f_strip;
        if (p->n_tears > 0) {
            f_tear *= eval_tear_keep_frac_pt(p, k_nb, dec.phi_ref, dec.z_ref, w_u_fp);
        }
        double v5_fmr = 1.0, v5_fbr = 1.0, v5_fmv = 1.0, v5_fbv = 1.0;
        if (is_v5) {
            double f_cut = 1.0;
            double c_sdf = dec.v5_cut_sdf;
            if (c_sdf < 1500.0) {
                double e_lip = smooth_3d_field_pt(
                    seed, 202U, x_ref, y_ref, dec.z_ref, 850.0, 650.0, 94
                );
                double d_lip = 220.0 * tanh(0.90 * e_lip);
                double w_aa = (vox_eff > 22.0) ? vox_eff : 22.0;
                f_cut = ov_clamp((c_sdf + d_lip) / w_aa + 0.5, 0.0, 1.0);
                f_tear *= f_cut;
            }
            double w_air = w_slot - 2.0 * t_p;
            if (w_air < 0.0) w_air = 0.0;
            double tear_l = p->is_pancake ? 160.0 : 480.0;
            double s_tear = (dec.v5_tear_dist < 6.0 * tear_l) ? exp(-dec.v5_tear_dist / tear_l) : 0.0;
            double s_cut = (c_sdf < 4000.0) ? exp(-((c_sdf > 0.0) ? c_sdf : 0.0) / 760.0) : 0.0;
            double pitch_nom = (p->r_outer_um - p->r_inner_um) / (double)((p->n_turns > 1) ? p->n_turns : 1);
            double w_open = ov_clamp((w_air - 42.0) / 70.0, 0.0, 1.0);
            double s_strain = ov_clamp((pitch_nom / d_p - 1.55) / 1.40, 0.0, 1.0) * w_open;
            double r_out_safe = (p->r_outer_um > 1.0) ? p->r_outer_um : 1.0;
            double r_norm_m = dec.r_ref / r_out_safe;
            double loose;
            if (p->is_pancake) {
                double s_air = ov_clamp((w_air - 26.0) / 75.0, 0.0, 1.0);
                double s_margin = 0.55 * ov_clamp((r_norm_m - 0.88) / 0.12, 0.0, 1.0);
                loose = s_air;
                if (0.55 * s_tear > loose) loose = 0.55 * s_tear;
                if (s_cut > loose) loose = s_cut;
                if (0.45 * s_strain > loose) loose = 0.45 * s_strain;
                if (s_margin > loose) loose = s_margin;
            } else {
                double s_air = ov_clamp((w_air - 145.0) / 115.0, 0.0, 1.0);
                double s_margin = 0.62 * ov_clamp((r_norm_m - 0.86) / 0.14, 0.0, 1.0);
                loose = s_air;
                if (s_tear > loose) loose = s_tear;
                if (s_cut > loose) loose = s_cut;
                if (0.55 * s_strain > loose) loose = 0.55 * s_strain;
                if (s_margin > loose) loose = s_margin;
            }
            if (loose > 1.0e-6) {
                double u_b = ov_clamp(loose / 0.35, 0.0, 1.0);
                double sb = u_b * u_b * (3.0 - 2.0 * u_b);
                double e0 = smooth_sheet_field_pt(seed, 202U, k_nb, u_nb, dec.z_ref, 600.0, 280.0, 91);
                double e1 = smooth_sheet_field_pt(seed, 202U, k_nb, u_nb, dec.z_ref, 420.0, 320.0, 92);
                double e_ply = smooth_sheet_field_pt(seed, 202U, k_nb, u_nb, dec.z_ref, 440.0, 440.0, 93);
                double e_tot = 0.62 * e0 + 0.38 * e1;
                double ep_v = 0.22 * e_ply;
                double e_r = e_tot + ep_v;
                double e_v = e_tot - ep_v;
                double th_mat = -0.88 + 1.80 * loose;
                double th_bnd = th_mat - 1.10 * loose;
                double f_fl = 0.22 * (1.0 - loose);
                double mr = ov_clamp((e_r - th_mat) / 1.15 + 0.5, 0.0, 1.0);
                double mv = ov_clamp((e_v - th_mat) / 1.15 + 0.5, 0.0, 1.0);
                double mr_raw = (mr > f_fl) ? mr : f_fl;
                double mv_raw = (mv > f_fl) ? mv : f_fl;
                double br_raw = ov_clamp((e_r - th_bnd) / 0.95 + 0.5, 0.0, 1.0);
                double bv_raw = ov_clamp((e_v - th_bnd) / 0.95 + 0.5, 0.0, 1.0);
                v5_fmr = 1.0 - sb * (1.0 - mr_raw);
                v5_fmv = 1.0 - sb * (1.0 - mv_raw);
                v5_fbr = 1.0 - sb * (1.0 - br_raw);
                v5_fbv = 1.0 - sb * (1.0 - bv_raw);
            }
            if (!p->is_pancake && w_air > 165.0) {
                double u_t = ov_clamp((w_air - 165.0) / 115.0, 0.0, 1.0);
                double s_tail = u_t * u_t * (3.0 - 2.0 * u_t);
                double th_t = -0.12 + 0.68 * s_tail;
                double etr = smooth_sheet_field_pt(seed, 202U, k_nb, u_nb, dec.z_ref, 680.0, 480.0, 95);
                double etv = smooth_sheet_field_pt(seed, 202U, k_nb, u_nb, dec.z_ref, 680.0, 480.0, 96);
                double km_tr = 1.0 - s_tail * (1.0 - ov_clamp((etr - th_t) / 0.55 + 0.5, 0.0, 1.0));
                double kb_tr = 1.0 - s_tail * (1.0 - ov_clamp((etr - (th_t - 0.28)) / 0.52 + 0.5, 0.0, 1.0));
                double km_tv = 1.0 - s_tail * (1.0 - ov_clamp((etv - th_t) / 0.55 + 0.5, 0.0, 1.0));
                double kb_tv = 1.0 - s_tail * (1.0 - ov_clamp((etv - (th_t - 0.28)) / 0.52 + 0.5, 0.0, 1.0));
                v5_fmr *= km_tr;
                v5_fbr *= kb_tr;
                v5_fmv *= km_tv;
                v5_fbv *= kb_tv;
            }
        }
        double f_sl_t = f_slot * f_tear;
        double f_r = f_r_raw * f_tear;
        double f_v = f_v_raw * f_tear;
        if (fabs(f_sl_t) <= 1.0e-9) continue;

        V3HingePt h_w;
        v3_eval_wrap_crumple_hinge_pt(
            p, k_nb, dec.phi_ref, dec.z_c, dec.grad_phi, dec.grad_z_c, &dec.hinge, &h_w
        );
        double wsh_a, wsh_b, wsh_c;
        sort3_desc(hx * h_w.grad_s[0], hy * h_w.grad_s[1], hz * h_w.grad_s[2], &wsh_a, &wsh_b, &wsh_c);
        double kr_h = v3_eval_hinge_shatter_pt(
            seed, k_nb, h_w.hinge_key, h_w.strain, eps0_cr,
            h_w.s_tau_um, wsh_a, wsh_b, wsh_c, 0, 0.0, NULL, NULL
        );
        double kv_h = v3_eval_hinge_shatter_pt(
            seed, k_nb, h_w.hinge_key, h_w.strain, eps0_cr,
            h_w.s_tau_um, wsh_a, wsh_b, wsh_c, 1, 0.0, NULL, NULL
        );
        double k_st = v3_eval_sheet_staircase_crack_pt(
            seed, k_nb, u_nb, dec.z_ref, 0.5 * w_u_fp, 0.5 * w_v_fp, p->is_pancake, NULL, NULL
        );
        double k_cz = 1.0, cz_fp = 0.0;
        if (n_cz_act > 0) {
            double occ_cz = 0.0;
            for (int ia = 0; ia < n_cz_act; ++ia) {
                double sd = cz_tn_fbm[ia];
                if (!is_v5) {
                    double h_off = v3_h_u01(seed, V3_CH_CRACK_ZONE, cz_act_id[ia], k_nb, 7, 0);
                    sd -= (2.0 * h_off - 1.0) * 85.0;
                }
                double ap = cz_ap_arr[ia];
                occ_cz += v3_slab_occ_1d(sd, -0.5 * ap, 0.5 * ap, half_w_cz);
                if (occ_cz > 1.0) occ_cz = 1.0;
                if (fabs(sd) < 0.5 * ap) cz_fp = cz_fp_arr[ia];
            }
            k_cz = (1.0 > occ_cz) ? (1.0 - occ_cz) : 0.0;
        }
        double cz_w = (k_cz < 0.999 && cz_fp > 0.0) ? ((1.0 - k_cz) * cz_fp) : 0.0;
        double fmr = kr_h * k_st * k_cz * v5_fmr;
        double fmv = kv_h * k_st * k_cz * v5_fmv;
        double cz_b = is_v5 ? k_cz : (0.15 + 0.85 * k_cz);
        double fbr = (0.65 + 0.35 * kr_h) * k_st * cz_b * v5_fbr;
        double fbv = (0.65 + 0.35 * kv_h) * k_st * cz_b * v5_fbv;

        double mu_base = mu_ply * cr_att;
        if (inc_micro) {
            double sr_c = -u_nb * sr_tw + dec.z_ref * cr_tw;
            double tr_c =  u_nb * cr_tw + dec.z_ref * sr_tw;
            double sv_c =  u_nb * cv_tw + dec.z_ref * sv_tw;
            double tv_c = -u_nb * sv_tw + dec.z_ref * cv_tw;
            double mu_r = (
                is_v5
                ? v5_eval_one_ply_discrete_mu_pt(
                    p, seed, p->is_pancake, 0, sr_c, tr_c,
                    vs_r, wsr_a, wsr_b, wsr_c, vt_r, wtr_a, wtr_b, wtr_c,
                    base_n + a_lo, base_n + a_lo + t_p, center_n,
                    vn, wna, wnb, wnc, f_r_raw, mu_base, use_marginal, fmr, fbr, u_bend_v5
                )
                : v3_eval_one_ply_discrete_mu_pt(
                    p, seed, p->is_pancake, 0, sr_c, tr_c,
                    vs_r, wsr_a, wsr_b, wsr_c, vt_r, wtr_a, wtr_b, wtr_c,
                    base_n + a_lo, base_n + a_lo + t_p, center_n,
                    vn, wna, wnb, wnc, f_r_raw, mu_base, use_marginal, fmr, fbr
                )
            ) * f_tear;
            double mu_v = (
                is_v5
                ? v5_eval_one_ply_discrete_mu_pt(
                    p, seed, p->is_pancake, 1, sv_c, tv_c,
                    vs_v, wsv_a, wsv_b, wsv_c, vt_v, wtv_a, wtv_b, wtv_c,
                    base_n + a_lo + t_p + w_dl, base_n + a_lo + 2.0 * t_p + w_dl, center_n,
                    vn, wna, wnb, wnc, f_v_raw, mu_base, use_marginal, fmv, fbv, u_bend_v5
                )
                : v3_eval_one_ply_discrete_mu_pt(
                    p, seed, p->is_pancake, 1, sv_c, tv_c,
                    vs_v, wsv_a, wsv_b, wsv_c, vt_v, wtv_a, wtv_b, wtv_c,
                    base_n + a_lo + t_p + w_dl, base_n + a_lo + 2.0 * t_p + w_dl, center_n,
                    vn, wna, wnb, wnc, f_v_raw, mu_base, use_marginal, fmv, fbv
                )
            ) * f_tear;
            double mu_gap = 0.0;
            double f_gap = f_sl_t - (f_r + f_v);
            if (!has_v5_ribbons && f_gap > 1.0e-5 && f_tear > 1.0e-6) {
                double j_inv[3][3];
                if (v3_invert_3x3(gu, gv, nh, j_inv)) {
                    double a_hi = w_slot - a_lo - 2.0 * t_p - w_dl;
                    if (a_hi < 0.0) a_hi = 0.0;
                    if (a_lo > 8.0 && v3_slab_frac_1d(base_n, base_n + a_lo, center_n, wna, wnb, wnc) > 1.0e-6) {
                        mu_gap += v3_eval_gap_fibers_mu_pt(
                            seed, p->is_pancake, u_nb, dec.z_ref, center_n - base_n,
                            a_lo, mu_base, j_inv, hx, hy, hz, 0
                        );
                        if (is_v5 && !p->is_pancake && a_lo > 36.0) {
                            mu_gap += v5_eval_cavity_wisps_mu_pt(
                                seed, u_nb, dec.z_ref, center_n - base_n, a_lo,
                                mu_base, gu, gv, nh, hx, hy, hz, 0
                            );
                        }
                    }
                    if (a_hi > 8.0 && v3_slab_frac_1d(base_n + w_slot - a_hi, base_n + w_slot, center_n, wna, wnb, wnc) > 1.0e-6) {
                        mu_gap += v3_eval_gap_fibers_mu_pt(
                            seed, p->is_pancake, u_nb, dec.z_ref, center_n - (base_n + w_slot - a_hi),
                            a_hi, mu_base, j_inv, hx, hy, hz, 1
                        );
                        if (is_v5 && !p->is_pancake && a_hi > 36.0) {
                            mu_gap += v5_eval_cavity_wisps_mu_pt(
                                seed, u_nb, dec.z_ref, center_n - (base_n + w_slot - a_hi), a_hi,
                                mu_base, gu, gv, nh, hx, hy, hz, 1
                            );
                        }
                    }
                    if (w_dl > 8.0 && v3_slab_frac_1d(base_n + a_lo + t_p, base_n + a_lo + t_p + w_dl, center_n, wna, wnb, wnc) > 1.0e-6) {
                        mu_gap += v3_eval_gap_fibers_mu_pt(
                            seed, p->is_pancake, u_nb, dec.z_ref, center_n - (base_n + a_lo + t_p),
                            w_dl, mu_base, j_inv, hx, hy, hz, 2
                        );
                        if (is_v5 && !p->is_pancake && w_dl > 36.0) {
                            mu_gap += v5_eval_cavity_wisps_mu_pt(
                                seed, u_nb, dec.z_ref, center_n - (base_n + a_lo + t_p), w_dl,
                                mu_base, gu, gv, nh, hx, hy, hz, 2
                            );
                        }
                    }
                }
            }
            mu_sum += mu_r + mu_v + mu_gap * f_tear;
        } else {
            mu_sum += (f_r * fmr + f_v * fmv) * mu_base;
        }
        if (inc_minerals && cz_w > 1.0e-6) {
            double mf_cz, oc_cz, mo_cz;
            eval_v3_grain_host_pt(
                seed, V3_HOST_FAULT_CRACK, xw, yw, zw, hx, hy, hz, 55.0, &mf_cz, &oc_cz, &mo_cz
            );
            mu_sum += cz_w * (f_r + f_v) * mf_cz;
        }
        frac_sum += f_r * fmr + f_v * fmv;
    }

    /* Ragged 5-octave angular cuboid breccia core plug (or dark air cleft on V5 when disabled) */
    if (dec.r_core_um > 1.0 && !(is_v5 && !p->ov_breccia_enabled)) {
        double ra, rb, rc;
        sort3_desc(hx * dec.grad_r_ref[0], hy * dec.grad_r_ref[1], hz * dec.grad_r_ref[2], &ra, &rb, &rc);
        double f_core = plane_box_cdf_sorted(dec.r_core_um, dec.r_ref, ra, rb, rc);
        if (f_core > 1.0e-6) {
            double mu_core;
            if (p->ov_breccia_enabled) {
                mu_core = eval_breccia_grains_mu_pt(
                    seed, xw, yw, zw, hx, hy, hz,
                    is_v5 ? V3_HOST_V5_CORE_BED : V3_HOST_CORE_BED
                );
            } else {
                double core_c = smooth_3d_field_pt(seed, 501, x_ref, y_ref, dec.z_ref, 700.0, 500.0, 71);
                mu_core = 0.68 + 0.18 * tanh(0.8 * core_c);
                if (inc_micro) {
                    double core_f = smooth_3d_field_pt(seed, 501, x_ref, y_ref, dec.z_ref, 240.0, 200.0, 72);
                    mu_core += 0.14 * tanh(0.8 * core_f);
                }
                if (mu_core < 0.08) mu_core = 0.08;
            }
            mu_sum += f_core * mu_core;
        }
    }

    double sa, sb, sc_r;
    sort3_desc(0.58 * hx, 0.58 * hy, 0.58 * hz, &sa, &sb, &sc_r);
    double f_not_spalled = plane_box_cdf_sorted(0.0, dec.d_removed, sa, sb, sc_r);
    double f_not_cleft = 1.0;
    if (p->s_count <= 0) {
        double cleft_sdf = eval_internal_cleft_sdf_pt(p, dec.r_ref, x_ref, y_ref, dec.z_ref);
        f_not_cleft = plane_box_cdf_sorted(0.0, -cleft_sdf, sa, sb, sc_r);
    }
    double f_solid = f_not_spalled * f_not_cleft;
    double mu_total = mu_sum * f_solid;
    double paper_frac = frac_sum * f_solid;

    /* Sparse family-calibrated sheet/body mineral flecks (Upgrade C3, paper-hosted on V5) */
    if (inc_minerals && f_solid > 1.0e-6 && dec.s_cavern_id < 0 && !dec.in_fracture_gap
        && (dec.r_core_um <= 1.0 || dec.r_ref > dec.r_core_um + vox_eff)) {
        int host_fl = p->is_pancake ? V3_HOST_FLECK_0009B : V3_HOST_FLECK_0814;
        double mf_fl, occ_fl, mu_occ_fl;
        eval_v3_grain_host_pt(seed, host_fl, xw, yw, zw, hx, hy, hz, 0.0, &mf_fl, &occ_fl, &mu_occ_fl);
        double f_host = is_v5 ? ov_clamp(paper_frac * 2.5, 0.0, 1.0) : 1.0;
        double f_fl_s = f_solid * f_host;
        double w_fl = f_fl_s * occ_fl;
        mu_total = mu_total * (1.0 - w_fl) + f_fl_s * mu_occ_fl;
    }

    if (dec.in_fracture_gap) {
        if (is_v5) {
            mu_total = 0.0;
        } else {
            double mf_g, oc_g, mo_g;
            eval_v3_grain_host_pt(
                seed, V3_HOST_FAULT_CRACK, xw, yw, zw, hx, hy, hz, 65.0, &mf_g, &oc_g, &mo_g
            );
            mu_total = mf_g * f_not_spalled;
        }
    } else if (dec.cavity_id >= 0) {
        if (dec.cavity_kind == 1) {
            mu_total = 0.0;
        } else {
            double th_c = TWO_PI * (double)(k_center > 0 ? k_center : 0) + dec.phi_ref;
            double u_c = arc_length_u_pt(p, th_c);
            double pt = smooth_sheet_field_pt(seed, 501, (int64_t)dec.cavity_id, u_c, dec.z_ref, 600.0, 600.0, 31);
            if (dec.cavity_kind == 6) {
                mu_total = (1.18 + 0.18 * tanh(pt)) * f_not_spalled;
            } else if (dec.cavity_kind == 8) {
                mu_total = (1.85 + 0.35 * tanh(pt)) * f_not_spalled;
            }
        }
    }

    /* P5 Overlays: breccia-filled caverns & connected B-voids, cavern overlays, pockets, rind */
    int is_bc_cav = 0;
    if (p->ov_breccia_enabled && dec.s_cavern_id >= 0 && f_not_spalled > 1.0e-6
        && ((!dec.in_b_void && dec.s_cavern_id < p->s_count
             && p->s_cavern_fill_kind[dec.s_cavern_id] == 1)
            || (dec.in_b_void && dec.b_void_conn != 0))) {
        is_bc_cav = 1;
        double f_b = f_not_spalled * ov_clamp(1.0 - 1.4 * paper_frac, 0.0, 1.0);
        double mu_b = eval_breccia_grains_mu_pt(seed, xw, yw, zw, hx, hy, hz, V3_HOST_CAVERN_BRECCIA);
        mu_total = mu_total * (1.0 - f_b) + f_b * mu_b;
    }
    if ((p->n_tongues > 0 || p->n_flakes > 0) && dec.s_cavern_id >= 0 && f_not_spalled > 1.0e-6) {
        double occ_ov = eval_cavern_overlays_occ_pt(p, dec.s_cavern_id, xw, yw, zw, vox_eff);
        double w_ov = occ_ov * f_not_spalled;
        if (w_ov > 1.0e-6) {
            double ov_tex = smooth_3d_field_pt(seed, 301, xw, yw, zw, 95.0, 115.0, 193);
            double mu_ov = p->c_mu_scale * 0.94 * (1.0 + 0.24 * tanh(0.9 * ov_tex));
            mu_total = mu_total * (1.0 - w_ov) + w_ov * mu_ov;
        }
    }
    if (inc_micro && dec.s_cavern_id >= 0 && !is_bc_cav && f_not_spalled > 1.0e-6
        && dec.s_cavern_xi > 0.02 && dec.s_cavern_xi < 0.98 && dec.s_cavern_floor >= 0) {
        double gn_c = sqrt(
            dec.grad_lam_carrier[0] * dec.grad_lam_carrier[0]
            + dec.grad_lam_carrier[1] * dec.grad_lam_carrier[1]
            + dec.grad_lam_carrier[2] * dec.grad_lam_carrier[2]
        );
        if (gn_c < EPS) gn_c = EPS;
        double dp_c = 1.0 / gn_c;
        double n_loc = (dec.lam_carrier - (double)dec.s_cavern_floor) * dp_c;
        const double w_band = 520.0;
        if (n_loc > -80.0 && n_loc < w_band + 80.0) {
            double nh_c[3] = {
                dec.grad_lam_carrier[0] * dp_c,
                dec.grad_lam_carrier[1] * dp_c,
                dec.grad_lam_carrier[2] * dp_c
            };
            double j_inv_c[3][3];
            if (v3_invert_3x3(gu, gv, nh_c, j_inv_c)) {
                double th_c = TWO_PI * (double)dec.s_cavern_floor + dec.phi_ref;
                double u_cav = arc_length_u_pt(p, th_c);
                double mu_n = v3_eval_gap_fibers_mu_pt(
                    seed, p->is_pancake, u_cav, dec.z_ref, n_loc, w_band,
                    p->c_mu_scale * 0.94, j_inv_c, hx, hy, hz, 7
                );
                mu_total += mu_n * f_not_spalled;
            }
        }
    }
    if (p->n_pockets > 0 && dec.d_pocket < 1.5 * vox_eff
        && (dec.d_outside > -vox_eff || dec.d_removed > -vox_eff)) {
        double w_pk = (vox_eff > 12.0) ? vox_eff : 12.0;
        double f_pk = ov_clamp(-dec.d_pocket / w_pk + 0.5, 0.0, 1.0);
        double d_ext = (dec.d_outside > dec.d_removed) ? dec.d_outside : dec.d_removed;
        double f_ext = ov_clamp(d_ext / w_pk + 0.5, 0.0, 1.0);
        double w_dep = f_pk * f_ext;
        if (w_dep > 1.0e-6) {
            double mu_pk = (dec.pocket_kind == 0)
                ? (dec.pocket_ash_scale * eval_breccia_grains_mu_pt(seed, xw, yw, zw, hx, hy, hz, V3_HOST_LEDGE_ASH))
                : 0.02;
            mu_total = mu_total * (1.0 - w_dep) + w_dep * mu_pk;
        }
    }
    if (p->em_enabled && !p->is_pancake && !is_v5 && dec.export_sdf < vox_eff
        && dec.d_from_mat > -vox_eff) {
        double w_cr = v3_eval_exterior_crust_occ_pt(
            dec.d_from_mat, dec.export_sdf, dec.ext_conc, dec.ext_up_nz, vox_eff, 0
        );
        if (w_cr > 1.0e-6) {
            double mu_cr = eval_breccia_grains_mu_pt(seed, xw, yw, zw, hx, hy, hz, V3_HOST_LEDGE_ASH);
            mu_total = mu_total * (1.0 - w_cr) + w_cr * mu_cr;
        }
    }
    if (p->n_flaps > 0) {
        double w_fl = v3_eval_flaps_pt(p, xw, yw, zw, vox_eff, NULL, NULL);
        if (w_fl > 1.0e-6) {
            double fl_tex = smooth_3d_field_pt(seed, 301, xw, yw, zw, 95.0, 115.0, 197);
            double mu_fl = p->c_mu_scale * 0.92 * (1.0 + 0.22 * tanh(0.9 * fl_tex));
            mu_total = mu_total * (1.0 - w_fl) + w_fl * mu_fl;
        }
    }
    if (p->ov_rind_enabled) {
        double f_r = eval_exterior_rind_occ_pt(
            p, seed, dec.phi_ref, dec.z_ref, dec.d_outside, dec.d_removed, vox_eff
        );
        if (f_r > 1.0e-6) {
            double r_tex = smooth_3d_field_pt(seed, 501, xw, yw, zw, 280.0, 320.0, 187);
            double mu_r = p->ov_rind_mu * (0.92 + 0.16 * tanh(0.8 * r_tex));
            mu_total = mu_total * (1.0 - f_r) + f_r * mu_r;
        }
    }
    if (has_v5_ribbons) {
        double mu_rib = 0.0, frac_rib = 0.0;
        v5_r_dst_mu_and_frac_box(
            p->v5, xw, yw, zw, hx, hy, hz, p->c_mu_scale, &mu_rib, &frac_rib
        );
        mu_total += mu_rib;
    }

    double y_val = p->window_offset_w0 + p->window_gain_wg * mu_total;
    if (inc_cupping) {
        double dxr = xw - p->rot_axis_x_um;
        double dyr = yw - p->rot_axis_y_um;
        double rum = hypot(dxr, dyr);
        double rn = rum / ((0.5 * p->fov_x_um > 1.0) ? (0.5 * p->fov_x_um) : 1.0);
        if (rn > 1.5) rn = 1.5;
        double zn = zw / ((p->height_um > 1.0) ? p->height_um : 1.0);
        if (zn < 0.0) zn = 0.0; else if (zn > 1.0) zn = 1.0;
        double sgn = ((p->seed & 1) == 0) ? 1.0 : -1.0;
        y_val += p->cupping_amp_u8 * (0.55 * (rn*rn - 0.35) + 0.35 * sgn * sin(M_PI * (zn - 0.3)));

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

/* === Multithreaded entry points (<= 2 pthreads) === */

typedef struct {
    const ScrollParamsC *p;
    const double *x;
    const double *y;
    const double *z;
    int64_t i0;
    int64_t i1;
    double hx;
    double hy;
    double hz;
    int inc_cupping;
    int inc_micro;
    int inc_minerals;
    int use_marginal;
    int refine_bounds;
    double *out_y;
    double *out_fm;
} RenderTask;

static void *render_worker(void *arg) {
    RenderTask *t = (RenderTask *)arg;
    for (int64_t i = t->i0; i < t->i1; ++i) {
        double yv, fm;
        int need_ref = 0;
        render_one_point(
            t->p, t->x[i], t->y[i], t->z[i],
            t->hx, t->hy, t->hz,
            t->inc_cupping, t->inc_micro, t->inc_minerals, t->use_marginal,
            &yv, &fm, &need_ref
        );
        if (t->refine_bounds && need_ref) {
            double acc_ym = 0.0, acc_m = 0.0;
            for (int oz = -1; oz <= 1; oz += 2) {
                for (int oy = -1; oy <= 1; oy += 2) {
                    for (int ox = -1; ox <= 1; ox += 2) {
                        double sy, sm;
                        int dummy_ref = 0;
                        render_one_point(
                            t->p,
                            t->x[i] + 0.25 * (double)ox * t->hx,
                            t->y[i] + 0.25 * (double)oy * t->hy,
                            t->z[i] + 0.25 * (double)oz * t->hz,
                            0.5 * t->hx, 0.5 * t->hy, 0.5 * t->hz,
                            t->inc_cupping, t->inc_micro, t->inc_minerals, t->use_marginal,
                            &sy, &sm, &dummy_ref
                        );
                        acc_ym += sy * sm;
                        acc_m += sm;
                    }
                }
            }
            double mm = acc_m / 8.0;
            fm = mm;
            yv = (mm > EPS) ? ((acc_ym / 8.0) / mm) : 0.0;
        }
        t->out_y[i] = yv;
        t->out_fm[i] = fm;
    }
    return NULL;
}

void scroll_render_points_f64(
    const ScrollParamsC *p,
    int64_t n_pts,
    const double *x,
    const double *y,
    const double *z,
    double hx,
    double hy,
    double hz,
    int32_t inc_cupping,
    int32_t inc_micro,
    int32_t inc_minerals,
    int32_t use_marginal,
    int32_t refine_bounds,
    int32_t n_threads,
    double *out_y,
    double *out_fm
) {
    if (n_pts <= 0) return;
    int nt = (n_threads < 1) ? 1 : ((n_threads > MAX_THREADS) ? MAX_THREADS : n_threads);
    if (nt == 1 || n_pts < 4096) {
        RenderTask task = {
            p, x, y, z, 0, n_pts, hx, hy, hz,
            inc_cupping, inc_micro, inc_minerals, use_marginal, refine_bounds,
            out_y, out_fm
        };
        render_worker(&task);
        return;
    }
    int64_t mid = n_pts / 2;
    RenderTask t0 = {
        p, x, y, z, 0, mid, hx, hy, hz,
        inc_cupping, inc_micro, inc_minerals, use_marginal, refine_bounds,
        out_y, out_fm
    };
    RenderTask t1 = {
        p, x, y, z, mid, n_pts, hx, hy, hz,
        inc_cupping, inc_micro, inc_minerals, use_marginal, refine_bounds,
        out_y, out_fm
    };
    pthread_t thr;
    if (pthread_create(&thr, NULL, render_worker, &t1) == 0) {
        render_worker(&t0);
        pthread_join(thr, NULL);
    } else {
        render_worker(&t0);
        render_worker(&t1);
    }
}

/* === V3 Upgrade D1: 2-thread build-time ray-march + exact 3D ball closing & dilation === */

static inline int v3_is_material_world_pt(
    const ScrollParamsC *p, double xw, double yw, double zw
) {
    if (p->n_flaps > 0 && v3_eval_flaps_pt(p, xw, yw, zw, 20.0, NULL, NULL) > 0.05) {
        return 1;
    }
    if (p->v5 != NULL && p->v5->enabled && p->v5->r_n_segs > 0
        && v5_r_dst_has_overlap_pt(p->v5, xw, yw, zw, 45.0)) {
        return 1;
    }
    DecodePt dec;
    decode_one_point(p, xw, yw, zw, &dec);
    if (dec.d_removed > 0.0) return 0;
    if (!p->strip_enabled) return (dec.d_outside <= 0.0) ? 1 : 0;
    if (dec.lam > (double)p->n_turns - 0.5) return 0;
    double kf = floor(dec.lam + 0.5);
    double th_m = TWO_PI * kf + dec.phi_ref;
    double u_m = arc_length_u_pt(p, th_m);
    double eps_k = v3_eval_strip_edge_eps_pt((uint64_t)p->seed, (int64_t)kf, u_m, dec.z_ref);
    return (dec.lam <= dec.q_strip + eps_k + 0.50) ? 1 : 0;
}

static inline uint16_t v3_enc_u16_cyl(double r_um, double r_max) {
    if (r_um <= 0.0) return 0u;
    double sc = (r_um / r_max) * 65535.0;
    if (sc < 1.0) sc = 1.0;
    if (sc > 65535.0) sc = 65535.0;
    return (uint16_t)llround(sc);
}

static inline uint16_t v3_enc_u16_pan(double y_um, double r_max) {
    double sc = ((y_um + r_max) / (2.0 * r_max)) * 65535.0;
    if (sc < 1.0) sc = 1.0;
    if (sc > 65535.0) sc = 65535.0;
    return (uint16_t)llround(sc);
}

typedef struct {
    const ScrollParamsC *p;
    int32_t n_u, n_z;
    int32_t iz0, iz1;
    double z_lo, z_hi, x_half, r_max;
    const double *cx_z;
    const double *cy_z;
    uint16_t *mat_u16;
} RayMarchTask;

static void *v3_raymarch_worker(void *arg) {
    RayMarchTask *t = (RayMarchTask *)arg;
    const ScrollParamsC *p = t->p;
    double dz_step = (t->z_hi - t->z_lo) / (double)((t->n_z > 1) ? (t->n_z - 1) : 1);
    size_t plane = (size_t)t->n_u * (size_t)t->n_z;

    if (!p->is_pancake) {
        double r_hi_scan = (t->r_max - 200.0 < 30000.0) ? (t->r_max - 200.0) : 30000.0;
        const double dr = 480.0;
        for (int32_t iz = t->iz0; iz < t->iz1; ++iz) {
            double zw = t->z_lo + (double)iz * dz_step;
            double cx = t->cx_z[iz], cy = t->cy_z[iz];
            double r_prev = -1.0;
            for (int32_t iu = 0; iu < t->n_u; ++iu) {
                double phi = TWO_PI * (double)iu / (double)t->n_u;
                double cp = cos(phi), sp = sin(phi);
                double lo = -1.0, hi = -1.0;
                if (r_prev > 0.0) {
                    double r_up = (r_prev + 1600.0 < r_hi_scan) ? (r_prev + 1600.0) : r_hi_scan;
                    double r_dn = (r_prev - 1600.0 > 0.0) ? (r_prev - 1600.0) : 0.0;
                    int hit_up = v3_is_material_world_pt(p, cx + r_up * cp, cy + r_up * sp, zw);
                    if (hit_up) {
                        lo = r_up;
                        hi = r_hi_scan;
                        for (double r = r_up + 900.0; r <= r_hi_scan; r += 900.0) {
                            if (!v3_is_material_world_pt(p, cx + r * cp, cy + r * sp, zw)) {
                                hi = r;
                                break;
                            }
                            lo = r;
                        }
                    } else if (v3_is_material_world_pt(p, cx + r_dn * cp, cy + r_dn * sp, zw)) {
                        lo = r_dn;
                        hi = r_up;
                    } else {
                        for (double r = r_dn - dr; r >= 0.0; r -= dr) {
                            if (v3_is_material_world_pt(p, cx + r * cp, cy + r * sp, zw)) {
                                lo = r;
                                hi = r + dr;
                                break;
                            }
                        }
                    }
                } else {
                    for (double r = r_hi_scan; r >= 0.0; r -= dr) {
                        if (v3_is_material_world_pt(p, cx + r * cp, cy + r * sp, zw)) {
                            lo = r;
                            hi = (r + dr < t->r_max) ? (r + dr) : t->r_max;
                            break;
                        }
                    }
                }
                if (lo >= 0.0) {
                    for (int it = 0; it < 9; ++it) {
                        double mid = 0.5 * (lo + hi);
                        if (v3_is_material_world_pt(p, cx + mid * cp, cy + mid * sp, zw)) lo = mid;
                        else hi = mid;
                    }
                    double r_hit = lo;
                    int has_ext_rib = (p->v5 != NULL && p->v5->enabled && p->v5->r_n_segs > 0);
                    if (p->n_flaps > 0 || has_ext_rib) {
                        for (double rf = r_hit + 2400.0; rf > r_hit + 40.0; rf -= 60.0) {
                            double rx = cx + rf * cp, ry = cy + rf * sp;
                            int hit_fl = (p->n_flaps > 0
                                && v3_eval_flaps_pt(p, rx, ry, zw, 20.0, NULL, NULL) > 0.05);
                            int hit_rb = (has_ext_rib
                                && v5_r_dst_has_overlap_pt(p->v5, rx, ry, zw, 45.0));
                            if (hit_fl || hit_rb) {
                                r_hit = rf;
                                break;
                            }
                        }
                    }
                    r_prev = r_hit;
                    t->mat_u16[(size_t)iu * (size_t)t->n_z + (size_t)iz] = v3_enc_u16_cyl(r_hit, t->r_max);
                } else {
                    r_prev = -1.0;
                    t->mat_u16[(size_t)iu * (size_t)t->n_z + (size_t)iz] = 0u;
                }
            }
        }
        return NULL;
    }

    const double dy = 380.0;
    double y_scan = (t->r_max - 200.0 < 12000.0) ? (t->r_max - 200.0) : 12000.0;
    for (int32_t iz = t->iz0; iz < t->iz1; ++iz) {
        double zw = t->z_lo + (double)iz * dz_step;
        double cx = t->cx_z[iz], cy = t->cy_z[iz];
        double yt_prev = -1.0e9, yb_prev = 1.0e9;
        for (int32_t iu = 0; iu < t->n_u; ++iu) {
            double xr = -t->x_half + (2.0 * t->x_half) * (double)iu / (double)(t->n_u - 1);
            double xw = cx + xr;
            double yt = -1.0e9, yb = 1.0e9;
            if (yt_prev > -0.5e9) {
                double yu = (yt_prev + 1000.0 < y_scan) ? (yt_prev + 1000.0) : y_scan;
                double yd = (yt_prev - 1000.0 > -y_scan) ? (yt_prev - 1000.0) : -y_scan;
                if (!v3_is_material_world_pt(p, xw, cy + yu, zw)
                    && v3_is_material_world_pt(p, xw, cy + yd, zw)) {
                    double lo = yd, hi = yu;
                    for (int it = 0; it < 9; ++it) {
                        double mid = 0.5 * (lo + hi);
                        if (v3_is_material_world_pt(p, xw, cy + mid, zw)) lo = mid; else hi = mid;
                    }
                    yt = lo;
                }
            }
            if (yt <= -0.5e9) {
                for (double yr = y_scan; yr >= -y_scan; yr -= dy) {
                    if (v3_is_material_world_pt(p, xw, cy + yr, zw)) {
                        double lo = yr, hi = yr + dy;
                        for (int it = 0; it < 9; ++it) {
                            double mid = 0.5 * (lo + hi);
                            if (v3_is_material_world_pt(p, xw, cy + mid, zw)) lo = mid; else hi = mid;
                        }
                        yt = lo;
                        break;
                    }
                }
            }
            size_t idx = (size_t)iu * (size_t)t->n_z + (size_t)iz;
            if (yt <= -0.5e9) {
                yt_prev = -1.0e9; yb_prev = 1.0e9;
                t->mat_u16[idx] = 0u;
                t->mat_u16[plane + idx] = 0u;
                continue;
            }
            if (yb_prev < 0.5e9) {
                double yd = (yb_prev - 1000.0 > -y_scan) ? (yb_prev - 1000.0) : -y_scan;
                double yu = (yb_prev + 1000.0 < yt) ? (yb_prev + 1000.0) : yt;
                if (!v3_is_material_world_pt(p, xw, cy + yd, zw)
                    && v3_is_material_world_pt(p, xw, cy + yu, zw)) {
                    double lo = yd, hi = yu;
                    for (int it = 0; it < 9; ++it) {
                        double mid = 0.5 * (lo + hi);
                        if (v3_is_material_world_pt(p, xw, cy + mid, zw)) hi = mid; else lo = mid;
                    }
                    yb = hi;
                }
            }
            if (yb >= 0.5e9) {
                for (double yr = -y_scan; yr <= yt; yr += dy) {
                    if (v3_is_material_world_pt(p, xw, cy + yr, zw)) {
                        double lo = yr - dy, hi = yr;
                        for (int it = 0; it < 9; ++it) {
                            double mid = 0.5 * (lo + hi);
                            if (v3_is_material_world_pt(p, xw, cy + mid, zw)) hi = mid; else lo = mid;
                        }
                        yb = hi;
                        break;
                    }
                }
            }
            if (yb >= yt - 2.0) {
                yt_prev = -1.0e9; yb_prev = 1.0e9;
                t->mat_u16[idx] = 0u;
                t->mat_u16[plane + idx] = 0u;
            } else {
                yt_prev = yt; yb_prev = yb;
                t->mat_u16[idx] = v3_enc_u16_pan(yt, t->r_max);
                t->mat_u16[plane + idx] = v3_enc_u16_pan(yb, t->r_max);
            }
        }
    }
    return NULL;
}

typedef struct {
    int32_t is_pancake, n_u, n_z;
    int32_t iz0, iz1;
    double z_lo, z_hi, x_half, r_max, r_close;
    const double *rho_grid;
    const double *in_grid;
    double *out_grid;
    int is_erode;
} BallMorphTask;

static void *v3_ball_morph_worker(void *arg) {
    BallMorphTask *t = (BallMorphTask *)arg;
    double dz_step = (t->z_hi - t->z_lo) / (double)((t->n_z > 1) ? (t->n_z - 1) : 1);
    size_t plane = (size_t)t->n_u * (size_t)t->n_z;

    if (!t->is_pancake) {
        double dphi_step = TWO_PI / (double)t->n_u;
        double r_win = t->is_erode ? t->r_close : (t->r_close + 900.0);
        int32_t dz_rad = (int32_t)ceil(r_win / ((dz_step > 1.0) ? dz_step : 1.0)) + 1;
        int32_t du_rad = (int32_t)ceil(r_win / (3200.0 * dphi_step)) + 2;
        if (du_rad > t->n_u / 4) du_rad = t->n_u / 4;
        for (int32_t iz = t->iz0; iz < t->iz1; ++iz) {
            int32_t jz0 = (iz - dz_rad > 0) ? (iz - dz_rad) : 0;
            int32_t jz1 = (iz + dz_rad < t->n_z - 1) ? (iz + dz_rad) : (t->n_z - 1);
            for (int32_t iu = 0; iu < t->n_u; ++iu) {
                size_t tidx = (size_t)iu * (size_t)t->n_z + (size_t)iz;
                if (!t->is_erode) {
                    double best = 0.0;
                    for (int32_t du = -du_rad; du <= du_rad; ++du) {
                        int32_t ju = (iu + du) % t->n_u;
                        if (ju < 0) ju += t->n_u;
                        double dphi = (double)du * dphi_step;
                        double cd = cos(dphi), sd = sin(dphi);
                        const double *col_in = t->in_grid + (size_t)ju * (size_t)t->n_z;
                        const double *col_rh = t->rho_grid + (size_t)ju * (size_t)t->n_z;
                        for (int32_t jz = jz0; jz <= jz1; ++jz) {
                            double rq = col_in[jz];
                            if (rq <= 1.0) continue;
                            double rad = t->r_close + col_rh[jz];
                            double dz = (double)(iz - jz) * dz_step;
                            double rs = rq * sd;
                            double p2 = rs * rs + dz * dz;
                            if (p2 >= rad * rad) continue;
                            double cand = rq * cd + sqrt(rad * rad - p2);
                            if (cand > best) best = cand;
                        }
                    }
                    t->out_grid[tidx] = best;
                } else {
                    double cur = t->in_grid[tidx];
                    if (cur <= 1.0) { t->out_grid[tidx] = 0.0; continue; }
                    double re = t->r_close;
                    double best = cur - re;
                    for (int32_t du = -du_rad; du <= du_rad; ++du) {
                        int32_t ju = (iu + du) % t->n_u;
                        if (ju < 0) ju += t->n_u;
                        double dphi = (double)du * dphi_step;
                        double cd = cos(dphi), sd = sin(dphi);
                        const double *col_in = t->in_grid + (size_t)ju * (size_t)t->n_z;
                        for (int32_t jz = jz0; jz <= jz1; ++jz) {
                            double rq = col_in[jz];
                            double dz = (double)(iz - jz) * dz_step;
                            if (rq <= 1.0) {
                                if (fabs(dz) < re && du == 0) { best = 0.0; break; }
                                continue;
                            }
                            double rs = rq * sd;
                            double p2 = rs * rs + dz * dz;
                            if (p2 >= re * re) continue;
                            double cap = rq * cd - sqrt(re * re - p2);
                            if (cap < best) best = cap;
                        }
                        if (best <= 0.0) break;
                    }
                    t->out_grid[tidx] = (best > 0.0) ? best : 0.0;
                }
            }
        }
        return NULL;
    }

    double dx_step = (2.0 * t->x_half) / (double)((t->n_u > 1) ? (t->n_u - 1) : 1);
    double r_win = t->is_erode ? t->r_close : (t->r_close + 700.0);
    int32_t dz_rad = (int32_t)ceil(r_win / ((dz_step > 1.0) ? dz_step : 1.0)) + 1;
    int32_t du_rad = (int32_t)ceil(r_win / ((dx_step > 1.0) ? dx_step : 1.0)) + 1;
    for (int32_t iz = t->iz0; iz < t->iz1; ++iz) {
        int32_t jz0 = (iz - dz_rad > 0) ? (iz - dz_rad) : 0;
        int32_t jz1 = (iz + dz_rad < t->n_z - 1) ? (iz + dz_rad) : (t->n_z - 1);
        for (int32_t iu = 0; iu < t->n_u; ++iu) {
            int32_t ju0 = (iu - du_rad > 0) ? (iu - du_rad) : 0;
            int32_t ju1 = (iu + du_rad < t->n_u - 1) ? (iu + du_rad) : (t->n_u - 1);
            size_t tidx = (size_t)iu * (size_t)t->n_z + (size_t)iz;
            if (!t->is_erode) {
                double bt = -1.0e9, bb = 1.0e9;
                for (int32_t ju = ju0; ju <= ju1; ++ju) {
                    double dx = (double)(iu - ju) * dx_step;
                    const double *ct = t->in_grid + (size_t)ju * (size_t)t->n_z;
                    const double *cb = ct + plane;
                    const double *cr = t->rho_grid + (size_t)ju * (size_t)t->n_z;
                    for (int32_t jz = jz0; jz <= jz1; ++jz) {
                        if (ct[jz] <= -0.5e9) continue;
                        double rad = t->r_close + cr[jz];
                        double dz = (double)(iz - jz) * dz_step;
                        double d2 = dx * dx + dz * dz;
                        if (d2 >= rad * rad) continue;
                        double h = sqrt(rad * rad - d2);
                        if (ct[jz] + h > bt) bt = ct[jz] + h;
                        if (cb[jz] - h < bb) bb = cb[jz] - h;
                    }
                }
                t->out_grid[tidx] = bt;
                t->out_grid[plane + tidx] = bb;
            } else {
                double ct0 = t->in_grid[tidx], cb0 = t->in_grid[plane + tidx];
                if (ct0 <= -0.5e9) {
                    t->out_grid[tidx] = -1.0e9;
                    t->out_grid[plane + tidx] = 1.0e9;
                    continue;
                }
                double re = t->r_close;
                double bt = ct0 - re, bb = cb0 + re;
                int killed = 0;
                for (int32_t ju = ju0; ju <= ju1 && !killed; ++ju) {
                    double dx = (double)(iu - ju) * dx_step;
                    const double *ct = t->in_grid + (size_t)ju * (size_t)t->n_z;
                    const double *cb = ct + plane;
                    for (int32_t jz = jz0; jz <= jz1; ++jz) {
                        double dz = (double)(iz - jz) * dz_step;
                        double d2 = dx * dx + dz * dz;
                        if (d2 >= re * re) continue;
                        if (ct[jz] <= -0.5e9) { killed = 1; break; }
                        double h = sqrt(re * re - d2);
                        if (ct[jz] - h < bt) bt = ct[jz] - h;
                        if (cb[jz] + h > bb) bb = cb[jz] + h;
                    }
                }
                if (killed || bt <= bb + 2.0) {
                    t->out_grid[tidx] = -1.0e9;
                    t->out_grid[plane + tidx] = 1.0e9;
                } else {
                    t->out_grid[tidx] = bt;
                    t->out_grid[plane + tidx] = bb;
                }
            }
        }
    }
    return NULL;
}

void scroll_dilate_export_mask_u16(
    int64_t seed,
    int32_t is_pancake,
    int32_t n_u,
    int32_t n_z,
    double z_lo_um,
    double z_hi_um,
    double x_half_um,
    double r_max_um,
    double rho_bar_um,
    double r_close_um,
    const double *cx_z,
    const double *cy_z,
    const uint16_t *mat_u16,
    int32_t n_threads,
    uint16_t *out_dil_u16
) {
    size_t plane = (size_t)n_u * (size_t)n_z;
    size_t n_tot = is_pancake ? (2 * plane) : plane;
    double *mat_f = (double *)malloc(n_tot * sizeof(double));
    double *tmp_f = (double *)malloc(n_tot * sizeof(double));
    double *dil_f = (double *)malloc(n_tot * sizeof(double));
    double *rho_g = (double *)malloc(plane * sizeof(double));
    if (!mat_f || !tmp_f || !dil_f || !rho_g) {
        free(mat_f); free(tmp_f); free(dil_f); free(rho_g);
        return;
    }

    double dz_step = (z_hi_um - z_lo_um) / (double)((n_z > 1) ? (n_z - 1) : 1);
    uint64_t seed_u = (uint64_t)seed;
    for (int32_t iu = 0; iu < n_u; ++iu) {
        double phi = TWO_PI * (double)iu / (double)n_u;
        double cp = cos(phi), sp = sin(phi);
        double xr = -x_half_um + (2.0 * x_half_um) * (double)iu / (double)((n_u > 1) ? (n_u - 1) : 1);
        for (int32_t iz = 0; iz < n_z; ++iz) {
            size_t idx = (size_t)iu * (size_t)n_z + (size_t)iz;
            double zw = z_lo_um + (double)iz * dz_step;
            double cx = cx_z[iz], cy = cy_z[iz];
            double x_p, y_p;
            if (!is_pancake) {
                uint16_t raw = mat_u16[idx];
                double rv = (raw > 0u) ? (((double)raw * V3_INV_U16) * r_max_um) : 0.0;
                mat_f[idx] = rv;
                x_p = cx + rv * cp;
                y_p = cy + rv * sp;
            } else {
                uint16_t rt = mat_u16[idx], rb = mat_u16[plane + idx];
                if (rt == 0u || rb == 0u) {
                    mat_f[idx] = -1.0e9;
                    mat_f[plane + idx] = 1.0e9;
                    x_p = cx + xr; y_p = cy;
                } else {
                    double yt = ((double)rt * V3_INV_U16) * (2.0 * r_max_um) - r_max_um;
                    double yb = ((double)rb * V3_INV_U16) * (2.0 * r_max_um) - r_max_um;
                    mat_f[idx] = yt;
                    mat_f[plane + idx] = yb;
                    x_p = cx + xr; y_p = cy + 0.5 * (yt + yb);
                }
            }
            double fr = smooth_3d_field_pt(seed_u, 401, x_p, y_p, zw, 7200.0, 7200.0, 93);
            double rp = rho_bar_um * (1.0 + 0.65 * tanh(1.15 * fr));
            if (rp < 0.42 * rho_bar_um) rp = 0.42 * rho_bar_um;
            if (rp > 1.95 * rho_bar_um) rp = 1.95 * rho_bar_um;
            rho_g[idx] = rp;
        }
    }

    int nt = (n_threads < 1) ? 1 : ((n_threads > MAX_THREADS) ? MAX_THREADS : n_threads);
    int32_t mid = n_z / 2;
    /* Pass 1: 3D Euclidean ball dilation by (r_close + rho_p) */
    BallMorphTask d0 = {is_pancake, n_u, n_z, 0,   mid, z_lo_um, z_hi_um, x_half_um, r_max_um, r_close_um, rho_g, mat_f, tmp_f, 0};
    BallMorphTask d1 = {is_pancake, n_u, n_z, mid, n_z, z_lo_um, z_hi_um, x_half_um, r_max_um, r_close_um, rho_g, mat_f, tmp_f, 0};
    if (nt > 1) {
        pthread_t thr;
        if (pthread_create(&thr, NULL, v3_ball_morph_worker, &d1) == 0) {
            v3_ball_morph_worker(&d0);
            pthread_join(thr, NULL);
        } else {
            v3_ball_morph_worker(&d0); v3_ball_morph_worker(&d1);
        }
    } else {
        d0.iz1 = n_z; v3_ball_morph_worker(&d0);
    }

    /* Pass 2: 3D Euclidean ball erosion by r_close (exact closing + rho_p dilation) */
    if (r_close_um > 1.0) {
        BallMorphTask e0 = {is_pancake, n_u, n_z, 0,   mid, z_lo_um, z_hi_um, x_half_um, r_max_um, r_close_um, rho_g, tmp_f, dil_f, 1};
        BallMorphTask e1 = {is_pancake, n_u, n_z, mid, n_z, z_lo_um, z_hi_um, x_half_um, r_max_um, r_close_um, rho_g, tmp_f, dil_f, 1};
        if (nt > 1) {
            pthread_t thr;
            if (pthread_create(&thr, NULL, v3_ball_morph_worker, &e1) == 0) {
                v3_ball_morph_worker(&e0);
                pthread_join(thr, NULL);
            } else {
                v3_ball_morph_worker(&e0); v3_ball_morph_worker(&e1);
            }
        } else {
            e0.iz1 = n_z; v3_ball_morph_worker(&e0);
        }
    } else {
        memcpy(dil_f, tmp_f, n_tot * sizeof(double));
    }

    for (size_t i = 0; i < plane; ++i) {
        if (!is_pancake) {
            double rv = dil_f[i];
            if (mat_f[i] > 1.0) {
                double r_fl = mat_f[i] + 0.55 * rho_g[i];
                if (rv < r_fl) rv = r_fl;
            }
            out_dil_u16[i] = v3_enc_u16_cyl(rv, r_max_um);
        } else {
            double yt = dil_f[i], yb = dil_f[plane + i];
            if (mat_f[i] > -0.5e9) {
                double yt_fl = mat_f[i] + 0.55 * rho_g[i];
                double yb_fl = mat_f[plane + i] - 0.55 * rho_g[i];
                if (yt < yt_fl) yt = yt_fl;
                if (yb > yb_fl) yb = yb_fl;
            }
            if (yt <= -0.5e9 || yb >= 0.5e9 || yt <= yb + 2.0) {
                out_dil_u16[i] = 0u;
                out_dil_u16[plane + i] = 0u;
            } else {
                out_dil_u16[i] = v3_enc_u16_pan(yt, r_max_um);
                out_dil_u16[plane + i] = v3_enc_u16_pan(yb, r_max_um);
            }
        }
    }
    free(mat_f); free(tmp_f); free(dil_f); free(rho_g);
}

void scroll_build_export_mask_u16(
    const ScrollParamsC *p,
    int32_t n_u,
    int32_t n_z,
    double z_lo_um,
    double z_hi_um,
    double x_half_um,
    double r_max_um,
    double rho_bar_um,
    double r_close_um,
    int32_t n_threads,
    double *out_cx_z,
    double *out_cy_z,
    uint16_t *out_mat_u16,
    uint16_t *out_dil_u16
) {
    /* Ensure em_enabled is off while probing raw material boundary */
    ScrollParamsC p_raw = *p;
    p_raw.em_enabled = 0;

    /* Step 1: Smooth post-K material centroid (cx_z, cy_z) on coarse Z stride */
    double dz_step = (z_hi_um - z_lo_um) / (double)((n_z > 1) ? (n_z - 1) : 1);
    int32_t stride = 4;
    double *c_x_s = (double *)malloc((size_t)n_z * sizeof(double));
    double *c_y_s = (double *)malloc((size_t)n_z * sizeof(double));
    int *has_s = (int *)calloc((size_t)n_z, sizeof(int));
    if (!c_x_s || !c_y_s || !has_s) {
        free(c_x_s); free(c_y_s); free(has_s);
        return;
    }
    double sx_span = p_raw.is_pancake ? 26000.0 : 22000.0;
    double sy_span = p_raw.is_pancake ? 10500.0 : 22000.0;
    for (int32_t iz = 0; iz < n_z; iz += stride) {
        double zw = z_lo_um + (double)iz * dz_step;
        double ox, oy, dx_, dy_;
        eval_bspline_1d_pt(p_raw.o7_x, p_raw.o7_len, p_raw.o7_dz, p_raw.o7_height, zw, &ox, &dx_);
        eval_bspline_1d_pt(p_raw.o7_y, p_raw.o7_len, p_raw.o7_dz, p_raw.o7_height, zw, &oy, &dy_);
        double sum_x = 0.0, sum_y = 0.0;
        int cnt = 0;
        for (int ix = 0; ix < 15; ++ix) {
            double xw = ox + ((double)ix / 14.0 * 2.0 - 1.0) * sx_span;
            for (int iy = 0; iy < 15; ++iy) {
                double yw = oy + ((double)iy / 14.0 * 2.0 - 1.0) * sy_span;
                DecodePt dec;
                decode_one_point(&p_raw, xw, yw, zw, &dec);
                if (dec.d_removed <= 0.0 && dec.d_outside <= 0.0) {
                    sum_x += xw; sum_y += yw; cnt++;
                }
            }
        }
        if (cnt >= 4) {
            c_x_s[iz] = sum_x / (double)cnt;
            c_y_s[iz] = sum_y / (double)cnt;
            has_s[iz] = 1;
        } else {
            c_x_s[iz] = ox;
            c_y_s[iz] = oy;
        }
    }
    /* Fill gaps with nearest valid centroid and linearly interpolate between stride samples */
    int last_ok = -1;
    for (int32_t iz = 0; iz < n_z; iz += stride) {
        if (has_s[iz]) {
            if (last_ok < 0) {
                for (int32_t k = 0; k < iz; k += stride) {
                    c_x_s[k] = c_x_s[iz]; c_y_s[k] = c_y_s[iz]; has_s[k] = 1;
                }
            }
            last_ok = iz;
        } else if (last_ok >= 0) {
            c_x_s[iz] = c_x_s[last_ok]; c_y_s[iz] = c_y_s[last_ok]; has_s[iz] = 1;
        }
    }
    for (int32_t iz = 0; iz < n_z; ++iz) {
        int32_t i0 = (iz / stride) * stride;
        int32_t i1 = i0 + stride;
        if (i1 >= n_z) {
            out_cx_z[iz] = c_x_s[i0];
            out_cy_z[iz] = c_y_s[i0];
        } else {
            double f = (double)(iz - i0) / (double)stride;
            out_cx_z[iz] = c_x_s[i0] + f * (c_x_s[i1] - c_x_s[i0]);
            out_cy_z[iz] = c_y_s[i0] + f * (c_y_s[i1] - c_y_s[i0]);
        }
    }
    /* 4 passes of 7-tap binomial smoothing along Z */
    static const double SM7[7] = {1.0/64.0, 6.0/64.0, 15.0/64.0, 20.0/64.0, 15.0/64.0, 6.0/64.0, 1.0/64.0};
    for (int pass = 0; pass < 4; ++pass) {
        for (int32_t iz = 0; iz < n_z; ++iz) {
            double sx = 0.0, sy = 0.0;
            for (int k = -3; k <= 3; ++k) {
                int32_t jz = iz + k;
                if (jz < 0) jz = 0;
                if (jz >= n_z) jz = n_z - 1;
                sx += SM7[k + 3] * out_cx_z[jz];
                sy += SM7[k + 3] * out_cy_z[jz];
            }
            c_x_s[iz] = sx;
            c_y_s[iz] = sy;
        }
        memcpy(out_cx_z, c_x_s, (size_t)n_z * sizeof(double));
        memcpy(out_cy_z, c_y_s, (size_t)n_z * sizeof(double));
    }
    free(c_x_s); free(c_y_s); free(has_s);

    /* Step 2: 2-thread ray-march exact outer material boundary */
    int nt = (n_threads < 1) ? 1 : ((n_threads > MAX_THREADS) ? MAX_THREADS : n_threads);
    int32_t mid = n_z / 2;
    RayMarchTask r0 = {&p_raw, n_u, n_z, 0,   mid, z_lo_um, z_hi_um, x_half_um, r_max_um, out_cx_z, out_cy_z, out_mat_u16};
    RayMarchTask r1 = {&p_raw, n_u, n_z, mid, n_z, z_lo_um, z_hi_um, x_half_um, r_max_um, out_cx_z, out_cy_z, out_mat_u16};
    if (nt > 1) {
        pthread_t thr;
        if (pthread_create(&thr, NULL, v3_raymarch_worker, &r1) == 0) {
            v3_raymarch_worker(&r0);
            pthread_join(thr, NULL);
        } else {
            v3_raymarch_worker(&r0); v3_raymarch_worker(&r1);
        }
    } else {
        r0.iz1 = n_z; v3_raymarch_worker(&r0);
    }

    /* Step 3: Exact 3D Euclidean ball closing + dilation */
    scroll_dilate_export_mask_u16(
        p->seed, p->is_pancake, n_u, n_z, z_lo_um, z_hi_um, x_half_um, r_max_um,
        rho_bar_um, r_close_um, out_cx_z, out_cy_z, out_mat_u16, nt, out_dil_u16
    );
}

void v4_classify_points_c(
    const ScrollParamsC *p,
    int64_t n_pts,
    const double *x,
    const double *y,
    const double *z,
    int32_t *out_leaf
) {
    if (p == NULL || p->v4 == NULL || !p->v4->enabled || n_pts <= 0) return;
    for (int64_t i = 0; i < n_pts; ++i) {
        out_leaf[i] = v4_classify_world_pt(p, p->v4, x[i], y[i], z[i]);
    }
}

/* === V5s Fast Native Ribbon Prober (1000x faster than Python decode for build-time cert) === */

static inline void v5_probe_edge_grad(
    const ScrollParamsC *p, uint64_t seed, int is_v5, int64_t kh,
    double phi_ref, double z_c, int right_lim,
    double *out_lam, double *out_lp, double *out_lz
) {
    double th_h = TWO_PI * ((double)kh - 0.5) + phi_ref;
    double bv, bp, bz;
    if (is_v5) {
        double u_b = arc_length_u_pt(p, th_h);
        double r_b, dr_dq_b;
        spiral_r_of_q_pt(p, th_h / TWO_PI, &r_b, &dr_dq_b);
        double du_dth = hypot(r_b, dr_dq_b / TWO_PI);
        eval_shared_beta_v5_grad_pt(seed, u_b, du_dth, z_c, &bv, &bp, &bz);
    } else {
        eval_shared_beta_grad_pt(seed, kh, th_h, z_c, &bv, &bp, &bz);
    }
    double bm = ((double)kh - 0.5) + bv;
    if (is_v5 && p->v5->pw_enabled) {
        V5OctCache c0, c1;
        c0.j_base = (int64_t)floor(bm / p->v5->pw_delta0) - 4;
        c0.valid_mask = 0U;
        c1.j_base = (int64_t)floor(bm / p->v5->pw_delta1) - 4;
        c1.valid_mask = 0U;
        double wv, wdk, wdp, wdz;
        v5_packet_warp_fwd_cached_pt(
            p->v5, seed, bm, phi_ref, cos(phi_ref), sin(phi_ref), z_c,
            &c0, &c1, &wv, &wdk, &wdp, &wdz
        );
        bm = wv;
        bp = wdk * bp + wdp;
        bz = wdk * bz + wdz;
    }
    double s1l, s1r, s1pl, s1zl, s1pr, s1zr;
    eval_s_block_forward_batch_lr_grad_filtered_pt(
        p, 1, &bm, &bp, &bz, phi_ref, z_c, 1, &s1l, &s1r, &s1pl, &s1zl, &s1pr, &s1zr
    );
    double sv = right_lim ? s1r : s1l;
    double sp = right_lim ? s1pr : s1pl;
    double sz = right_lim ? s1zr : s1zl;
    double l0, lp0, lz0;
    v3_eval_b_pkt_forward_scalar_grad(p, sv, sp, sz, phi_ref, z_c, right_lim, &l0, &lp0, &lz0);
    double t2l, t2r, t2pl, t2zl, t2pr, t2zr;
    eval_s_block_forward_batch_lr_grad_filtered_pt(
        p, 1, &l0, &lp0, &lz0, phi_ref, z_c, 2, &t2l, &t2r, &t2pl, &t2zl, &t2pr, &t2zr
    );
    double lm, lmp, lmz;
    v3_eval_b_macro_forward_scalar_grad(
        p, right_lim ? t2r : t2l, right_lim ? t2pr : t2pl, right_lim ? t2zr : t2zl,
        phi_ref, z_c, &lm, &lmp, &lmz
    );
    v3_eval_crumple_forward_scalar_grad(p, lm, lmp, lmz, phi_ref, z_c, out_lam, out_lp, out_lz);
}

void scroll_probe_ribbon_pts_f64(
    const ScrollParamsC *p,
    int64_t n_pts,
    const double *x,
    const double *y,
    const double *z,
    int32_t *out_state,
    int32_t *out_k_own,
    double *out_vals,
    double *out_glam
) {
    if (p == NULL || n_pts <= 0) return;
    uint64_t seed = (uint64_t)p->seed;
    int is_v5 = (p->v5 != NULL && p->v5->enabled);
    for (int64_t i = 0; i < n_pts; ++i) {
        double xw = x[i], yw = y[i], zw = z[i];
        DecodePt dec;
        decode_one_point(p, xw, yw, zw, &dec);

        /* Resolve owning wrap slot [lam_lo, lam_hi) */
        int64_t k0 = (int64_t)llround(dec.lam);
        double lo0, lp_lo, lz_lo, hi0, lp_hi, lz_hi;
        v5_probe_edge_grad(p, seed, is_v5, k0,     dec.phi_ref, dec.z_c, 1, &lo0, &lp_lo, &lz_lo);
        v5_probe_edge_grad(p, seed, is_v5, k0 + 1, dec.phi_ref, dec.z_c, 0, &hi0, &lp_hi, &lz_hi);
        int64_t k_own = k0;
        if (dec.lam_carrier < lo0) {
            k_own = k0 - 1;
            hi0 = lo0; lp_hi = lp_lo; lz_hi = lz_lo;
            v5_probe_edge_grad(p, seed, is_v5, k_own, dec.phi_ref, dec.z_c, 1, &lo0, &lp_lo, &lz_lo);
        } else if (dec.lam_carrier >= hi0) {
            k_own = k0 + 1;
            lo0 = hi0; lp_lo = lp_hi; lz_lo = lz_hi;
            v5_probe_edge_grad(p, seed, is_v5, k_own + 1, dec.phi_ref, dec.z_c, 0, &hi0, &lp_hi, &lz_hi);
        }

        double dm_dp = 0.5 * (lp_lo + lp_hi);
        double dm_dz = 0.5 * (lz_lo + lz_hi);
        double g_sl[3] = {
            dec.grad_lam_carrier[0] - dm_dp * dec.grad_phi[0] - dm_dz * dec.grad_z_c[0],
            dec.grad_lam_carrier[1] - dm_dp * dec.grad_phi[1] - dm_dz * dec.grad_z_c[1],
            dec.grad_lam_carrier[2] - dm_dp * dec.grad_phi[2] - dm_dz * dec.grad_z_c[2],
        };
        double gsn = sqrt(g_sl[0]*g_sl[0] + g_sl[1]*g_sl[1] + g_sl[2]*g_sl[2]);
        if (gsn < EPS) gsn = EPS;
        double d_p = 1.0 / gsn;
        double nh[3] = {g_sl[0] * d_p, g_sl[1] * d_p, g_sl[2] * d_p};
        double w_slot = (hi0 - lo0) * d_p;
        if (w_slot < 5.0) w_slot = 5.0;
        double s_slot = (dec.lam_carrier - lo0) * d_p;

        double th_k = TWO_PI * (double)k_own + dec.phi_ref;
        double u_k = arc_length_u_pt(p, th_k);
        double x_ref = dec.r_ref * cos(dec.phi_ref);
        double y_ref = dec.r_ref * sin(dec.phi_ref);
        double f_comp = smooth_3d_field_pt(seed, 301, x_ref, y_ref, dec.z_ref, 3600.0, 4800.0, 41);
        double a_lo, t_p, w_dl, mu_ply, cr_att;
        eval_wrap_compartments_pt(
            p, k_own, u_k, dec.z_ref, w_slot, x_ref, y_ref, dec.r_ref, f_comp,
            &a_lo, &t_p, &w_dl, &mu_ply, &cr_att
        );

        int in_cz = 0;
        for (int32_t c = 0; c < p->cz_count; ++c) {
            double dx = xw - p->cz_origin_xyz[3*c + 0];
            double dy = yw - p->cz_origin_xyz[3*c + 1];
            double dz = zw - p->cz_origin_xyz[3*c + 2];
            double xi_s = dx*p->cz_s_hat[3*c + 0] + dy*p->cz_s_hat[3*c + 1] + dz*p->cz_s_hat[3*c + 2];
            double xi_e = dx*p->cz_e_hat[3*c + 0] + dy*p->cz_e_hat[3*c + 1] + dz*p->cz_e_hat[3*c + 2];
            double as_c = p->cz_half_as_um[c], ae_c = p->cz_half_ae_um[c];
            if (fabs(xi_s) >= as_c || fabs(xi_e) >= ae_c) continue;
            double tn = dx*p->cz_n_hat[3*c + 0] + dy*p->cz_n_hat[3*c + 1] + dz*p->cz_n_hat[3*c + 2];
            double amp_c = p->cz_fbm_amp_um[c];
            if (fabs(tn) > p->cz_band_w_um[c] + amp_c * 2.2) continue;
            double r_fbm, ds_, de_;
            v3_eval_fbm_2d_6oct(p->seed, V3_CH_CRACK_ZONE, 300 + c, xi_s, xi_e, amp_c, &r_fbm, &ds_, &de_);
            double e2 = (1.0 - (xi_s / as_c) * (xi_s / as_c)) * (1.0 - (xi_e / ae_c) * (xi_e / ae_c));
            double env_raw = (e2 > 0.0) ? sqrt(e2) : 0.0;
            double env = env_raw * 2.2;
            if (env > 1.0) env = 1.0;
            double step_s = 0.55 * amp_c * (
                tanh((xi_s - 0.18 * xi_e) / 420.0)
                - 0.65 * tanh((xi_s + 0.22 * xi_e - 1800.0) / 380.0)
            );
            double amp_d = (amp_c > 1.0) ? amp_c : 1.0;
            double w_mod = 0.18 + 1.15 * (0.5 + 0.5 * tanh(1.8 * r_fbm / amp_d));
            if (w_mod < 0.0) w_mod = 0.0;
            double ap = p->cz_aperture_um[c] * env * w_mod;
            double sd = tn - (r_fbm + step_s);
            if (fabs(sd) < 0.5 * ap) { in_cz = 1; break; }
        }

        int not_spalled = (dec.d_removed <= 0.0);
        int in_core = (dec.r_core_um > 1.0 && dec.r_ref < dec.r_core_um);
        int in_core_clear = (dec.r_core_um > 1.0 && dec.r_ref < dec.r_core_um - 24.0);
        int stripped = 0;
        if (p->strip_enabled) {
            if (is_v5 && p->is_pancake) {
                stripped = ((dec.q_strip - (double)k_own) <= 0.0) ? 1 : 0;
            } else {
                stripped = is_wrap_stripped_pt(seed, k_own, u_k, dec.z_ref, dec.q_strip);
            }
        }
        int valid_k = (k_own >= 0 && k_own < p->n_turns);
        int in_r = (s_slot >= a_lo && s_slot < a_lo + t_p);
        int in_v = (s_slot >= a_lo + t_p + w_dl && s_slot < a_lo + 2.0 * t_p + w_dl);
        int intact = (not_spalled && valid_k && !in_core && !stripped && !in_cz && (in_r || in_v));
        int air_clear = (
            s_slot < a_lo - 10.0
            || (s_slot > a_lo + t_p + 10.0 && s_slot < a_lo + t_p + w_dl - 10.0)
            || s_slot > a_lo + 2.0 * t_p + w_dl + 10.0
        );
        int int_air = (not_spalled && !stripped && (in_core_clear || (valid_k && !in_core && air_clear)));
        int ext_air = (not_spalled && (stripped || !valid_k || dec.lam > dec.q_strip + 0.25 || dec.d_outside > 10.0));
        int fis_air = (not_spalled && in_cz);
        int is_recto = (s_slot < a_lo + t_p + 0.5 * w_dl);

        int32_t st_bits = 0;
        if (intact) st_bits |= 1;
        if (int_air) st_bits |= 2;
        if (ext_air) st_bits |= 4;
        if (fis_air) st_bits |= 8;
        if (is_recto) st_bits |= 16;
        out_state[i] = st_bits;
        out_k_own[i] = (int32_t)k_own;

        double *ov = out_vals + 16 * i;
        ov[0] = dec.lam; ov[1] = dec.r_ref; ov[2] = dec.phi_ref; ov[3] = dec.z_ref;
        ov[4] = dec.r_core_um; ov[5] = dec.q_strip; ov[6] = dec.d_removed; ov[7] = w_slot;
        ov[8] = t_p; ov[9] = s_slot; ov[10] = a_lo; ov[11] = w_dl;
        ov[12] = mu_ply * cr_att; ov[13] = nh[0]; ov[14] = nh[1]; ov[15] = nh[2];
        out_glam[3 * i + 0] = dec.grad_lam[0];
        out_glam[3 * i + 1] = dec.grad_lam[1];
        out_glam[3 * i + 2] = dec.grad_lam[2];
    }
}
