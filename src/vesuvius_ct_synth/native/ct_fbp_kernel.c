/*
 * Strict IEEE-754 float64 C99 Synchrotron Parallel-Beam CT Projection & Backprojection Kernel.
 *
 * Implements:
 *  - Exact Fourier-slice radial extraction using separable Catmull-Rom cubic interpolation
 *    in the 2D frequency plane (for exact parallel-beam line integrals without rotate-and-sum).
 *  - Exact pixel-driven linear-interpolation backprojection across N_theta angles and NZ slices,
 *    with optional off-axis theta-independent detector flat-field residual (physical ring arcs).
 *  - Bounded <= 2 POSIX worker threads across Z slices (respects machine thread cap).
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

static inline double catmull_rom_w(double t, int idx) {
    /* Cubic Catmull-Rom basis weights for samples at offsets -1, 0, 1, 2 */
    double t2 = t * t;
    double t3 = t2 * t;
    switch (idx) {
        case 0: return -0.5 * t + t2 - 0.5 * t3;
        case 1: return 1.0 - 2.5 * t2 + 1.5 * t3;
        case 2: return 0.5 * t + 2.0 * t2 - 1.5 * t3;
        default: return -0.5 * t2 + 0.5 * t3;
    }
}

static inline int32_t wrap_idx(int32_t i, int32_t m) {
    int32_t r = i % m;
    return r < 0 ? r + m : r;
}

typedef struct {
    int32_t z_start;
    int32_t z_end;
    int32_t m;
    int32_t n_theta;
    const double *f_re;      /* (nz, m, m) fftshifted 2D FFT real part */
    const double *f_im;      /* (nz, m, m) fftshifted 2D FFT imag part */
    const double *cos_th;    /* (n_theta,) */
    const double *sin_th;    /* (n_theta,) */
    const double *freq_s;    /* (m,) fftshifted frequencies in [-0.5, 0.5) */
    double *out_re;          /* (n_theta, nz, m) */
    double *out_im;          /* (n_theta, nz, m) */
    int32_t nz_total;
} FourierSliceJob;

static void *fourier_slice_worker(void *arg) {
    const FourierSliceJob *job = (const FourierSliceJob *)arg;
    const int32_t m = job->m;
    const int32_t n_theta = job->n_theta;
    const int32_t nz_total = job->nz_total;
    const double dm = (double)m;
    const double half_m = 0.5 * dm;
    const size_t plane_stride = (size_t)m * (size_t)m;

    for (int32_t z = job->z_start; z < job->z_end; ++z) {
        const double *re_z = job->f_re + (size_t)z * plane_stride;
        const double *im_z = job->f_im + (size_t)z * plane_stride;
        for (int32_t ti = 0; ti < n_theta; ++ti) {
            const double ct = job->cos_th[ti];
            const double st = job->sin_th[ti];
            const size_t out_off = ((size_t)ti * (size_t)nz_total + (size_t)z) * (size_t)m;
            double *ore = job->out_re + out_off;
            double *oim = job->out_im + out_off;
            for (int32_t k = 0; k < m; ++k) {
                const double fk = job->freq_s[k];
                const double fy = fk * st;
                const double fx = fk * ct;
                if (fabs(fy) >= 0.499999 || fabs(fx) >= 0.499999) {
                    ore[k] = 0.0;
                    oim[k] = 0.0;
                    continue;
                }
                const double py = fy * dm + half_m;
                const double px = fx * dm + half_m;
                const int32_t iy0 = (int32_t)floor(py);
                const int32_t ix0 = (int32_t)floor(px);
                const double ty = py - (double)iy0;
                const double tx = px - (double)ix0;

                double wy[4], wx[4];
                int32_t y_idx[4], x_idx[4];
                for (int d = 0; d < 4; ++d) {
                    wy[d] = catmull_rom_w(ty, d);
                    wx[d] = catmull_rom_w(tx, d);
                    y_idx[d] = wrap_idx(iy0 + d - 1, m);
                    x_idx[d] = wrap_idx(ix0 + d - 1, m);
                }
                double sr = 0.0;
                double si = 0.0;
                for (int dy = 0; dy < 4; ++dy) {
                    const size_t row_off = (size_t)y_idx[dy] * (size_t)m;
                    double rr = 0.0;
                    double ri = 0.0;
                    for (int dx = 0; dx < 4; ++dx) {
                        const size_t idx = row_off + (size_t)x_idx[dx];
                        rr += wx[dx] * re_z[idx];
                        ri += wx[dx] * im_z[idx];
                    }
                    sr += wy[dy] * rr;
                    si += wy[dy] * ri;
                }
                ore[k] = sr;
                oim[k] = si;
            }
        }
    }
    return NULL;
}

void fourier_slice_extract_f64(
    int32_t nz,
    int32_t m,
    int32_t n_theta,
    const double *f_re,
    const double *f_im,
    const double *cos_th,
    const double *sin_th,
    const double *freq_s,
    double *out_re,
    double *out_im,
    int32_t n_threads
) {
    int32_t nt = (n_threads >= 2 && nz >= 2) ? 2 : 1;
    if (nt == 1) {
        FourierSliceJob job = {
            0, nz, m, n_theta, f_re, f_im, cos_th, sin_th, freq_s, out_re, out_im, nz
        };
        fourier_slice_worker(&job);
        return;
    }
    int32_t mid = nz / 2;
    FourierSliceJob j0 = {
        0, mid, m, n_theta, f_re, f_im, cos_th, sin_th, freq_s, out_re, out_im, nz
    };
    FourierSliceJob j1 = {
        mid, nz, m, n_theta, f_re, f_im, cos_th, sin_th, freq_s, out_re, out_im, nz
    };
    pthread_t tid;
    if (pthread_create(&tid, NULL, fourier_slice_worker, &j1) == 0) {
        fourier_slice_worker(&j0);
        pthread_join(tid, NULL);
    } else {
        fourier_slice_worker(&j0);
        fourier_slice_worker(&j1);
    }
}

typedef struct {
    int32_t z_start;
    int32_t z_end;
    int32_t nz_total;
    int32_t ny;
    int32_t nx;
    int32_t n_theta;
    int32_t nu;
    const double *sino;      /* (n_theta, nz_total, nu) filtered sinogram */
    const double *cos_th;    /* (n_theta,) */
    const double *sin_th;    /* (n_theta,) */
    double scale_bp;         /* pi / n_theta */
    int32_t nu_ff;           /* 0 if no flat-field residual, else length of ff_sino */
    const double *ff_sino;   /* (nz_total, nu_ff) theta-independent filtered flat-field */
    double axis_off_x;       /* subvolume center offset X from scroll rotation axis (px) */
    double axis_off_y;       /* subvolume center offset Y from scroll rotation axis (px) */
    double *vol_out;         /* (nz_total, ny, nx) */
} BackprojectJob;

static void *backproject_worker(void *arg) {
    const BackprojectJob *job = (const BackprojectJob *)arg;
    const int32_t ny = job->ny;
    const int32_t nx = job->nx;
    const int32_t n_theta = job->n_theta;
    const int32_t nu = job->nu;
    const int32_t nu_max = nu - 2;
    const int32_t nz_total = job->nz_total;
    const double cy = 0.5 * (double)ny;
    const double cx = 0.5 * (double)nx;
    const double u_ctr = 0.5 * (double)nu;
    const double scale_bp = job->scale_bp;
    const int32_t has_ff = (job->nu_ff > 2 && job->ff_sino != NULL) ? 1 : 0;
    const int32_t nu_ff = job->nu_ff;
    const int32_t nu_ff_max = nu_ff - 2;
    const double u_ff_ctr = 0.5 * (double)nu_ff;
    const double ax_x = job->axis_off_x;
    const double ax_y = job->axis_off_y;
    const size_t yx_stride = (size_t)ny * (size_t)nx;

    /* Precompute (u0, frac) table per angle for cache-hot Z-slice accumulation */
    for (int32_t z = job->z_start; z < job->z_end; ++z) {
        double *out_z = job->vol_out + (size_t)z * yx_stride;
        for (size_t idx = 0; idx < yx_stride; ++idx) {
            out_z[idx] = 0.0;
        }
        const double *ff_row = has_ff ? (job->ff_sino + (size_t)z * (size_t)nu_ff) : NULL;

        for (int32_t ti = 0; ti < n_theta; ++ti) {
            const double ct = job->cos_th[ti];
            const double st = job->sin_th[ti];
            const double *s_row =
                job->sino + ((size_t)ti * (size_t)nz_total + (size_t)z) * (size_t)nu;
            const double ff_shift = ax_x * ct + ax_y * st;
            const double frac_shift = (!has_ff && (ax_x != 0.0 || ax_y != 0.0))
                ? (ff_shift - floor(ff_shift))
                : 0.0;

            for (int32_t y = 0; y < ny; ++y) {
                const double dy = (double)y - cy;
                const double u_y = dy * st + frac_shift + u_ctr - cx * ct;
                const double uff_y = dy * st + ff_shift + u_ff_ctr - cx * ct;
                double *out_row = out_z + (size_t)y * (size_t)nx;

                if (!has_ff) {
                    for (int32_t x = 0; x < nx; ++x) {
                        const double u = u_y + (double)x * ct;
                        int32_t u0 = (int32_t)floor(u);
                        double frac = u - (double)u0;
                        if (u0 < 0) {
                            u0 = 0;
                            frac = 0.0;
                        } else if (u0 > nu_max) {
                            u0 = nu_max;
                            frac = 1.0;
                        }
                        out_row[x] += s_row[u0] + frac * (s_row[u0 + 1] - s_row[u0]);
                    }
                } else {
                    for (int32_t x = 0; x < nx; ++x) {
                        const double dx_ct = (double)x * ct;
                        const double u = u_y + dx_ct;
                        int32_t u0 = (int32_t)floor(u);
                        double frac = u - (double)u0;
                        if (u0 < 0) {
                            u0 = 0;
                            frac = 0.0;
                        } else if (u0 > nu_max) {
                            u0 = nu_max;
                            frac = 1.0;
                        }
                        double val = s_row[u0] + frac * (s_row[u0 + 1] - s_row[u0]);

                        const double uf = uff_y + dx_ct;
                        int32_t uf0 = (int32_t)floor(uf);
                        double ff_frac = uf - (double)uf0;
                        if (uf0 >= 0 && uf0 <= nu_ff_max) {
                            val += ff_row[uf0] + ff_frac * (ff_row[uf0 + 1] - ff_row[uf0]);
                        }
                        out_row[x] += val;
                    }
                }
            }
        }
        for (size_t idx = 0; idx < yx_stride; ++idx) {
            out_z[idx] *= scale_bp;
        }
    }
    return NULL;
}

void backproject_linear_f64(
    int32_t nz,
    int32_t ny,
    int32_t nx,
    int32_t n_theta,
    int32_t nu,
    const double *sino,
    const double *cos_th,
    const double *sin_th,
    double scale_bp,
    int32_t nu_ff,
    const double *ff_sino,
    double axis_off_x,
    double axis_off_y,
    double *vol_out,
    int32_t n_threads
) {
    int32_t nt = (n_threads >= 2 && nz >= 2) ? 2 : 1;
    if (nt == 1) {
        BackprojectJob job = {
            0, nz, nz, ny, nx, n_theta, nu, sino, cos_th, sin_th,
            scale_bp, nu_ff, ff_sino, axis_off_x, axis_off_y, vol_out
        };
        backproject_worker(&job);
        return;
    }
    int32_t mid = nz / 2;
    BackprojectJob j0 = {
        0, mid, nz, ny, nx, n_theta, nu, sino, cos_th, sin_th,
        scale_bp, nu_ff, ff_sino, axis_off_x, axis_off_y, vol_out
    };
    BackprojectJob j1 = {
        mid, nz, nz, ny, nx, n_theta, nu, sino, cos_th, sin_th,
        scale_bp, nu_ff, ff_sino, axis_off_x, axis_off_y, vol_out
    };
    pthread_t tid;
    if (pthread_create(&tid, NULL, backproject_worker, &j1) == 0) {
        backproject_worker(&j0);
        pthread_join(tid, NULL);
    } else {
        backproject_worker(&j0);
        backproject_worker(&j1);
    }
}
