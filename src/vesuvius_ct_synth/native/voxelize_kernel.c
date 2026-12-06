/*
 * Strict IEEE-754 float64 C99 Analytical 3D Sheet Mesh Voxelizer.
 *
 * Evaluates exact closest-point projection onto every oriented 3D sheet surface quad
 * (split into 2 triangles with Phong-interpolated vertex normals) at voxel centers.
 * Tracks BOTH nearest (s1) and second-nearest (s2) distinct sheets per voxel for
 * linear additive partial-volume material summation (NEVER max) and exact GT labels.
 *
 * Parallelized over disjoint Z-slabs with <= 2 POSIX threads (zero locks, bit-deterministic).
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>

static inline void closest_point_triangle(
    double px, double py, double pz,
    double ax, double ay, double az,
    double bx, double by, double bz,
    double cx, double cy, double cz,
    double *w0, double *w1, double *w2
) {
    /* Exact Ericson Voronoi-region closest point on triangle ABC */
    const double abx = bx - ax, aby = by - ay, abz = bz - az;
    const double acx = cx - ax, acy = cy - ay, acz = cz - az;
    const double apx = px - ax, apy = py - ay, apz = pz - az;

    const double d1 = abx * apx + aby * apy + abz * apz;
    const double d2 = acx * apx + acy * apy + acz * apz;
    if (d1 <= 0.0 && d2 <= 0.0) {
        *w0 = 1.0; *w1 = 0.0; *w2 = 0.0;
        return;
    }

    const double bpx = px - bx, bpy = py - by, bpz = pz - bz;
    const double d3 = abx * bpx + aby * bpy + abz * bpz;
    const double d4 = acx * bpx + acy * bpy + acz * bpz;
    if (d3 >= 0.0 && d4 <= d3) {
        *w0 = 0.0; *w1 = 1.0; *w2 = 0.0;
        return;
    }

    const double vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        const double v = d1 / (d1 - d3);
        *w0 = 1.0 - v; *w1 = v; *w2 = 0.0;
        return;
    }

    const double cpx = px - cx, cpy = py - cy, cpz = pz - cz;
    const double d5 = abx * cpx + aby * cpy + abz * cpz;
    const double d6 = acx * cpx + acy * cpy + acz * cpz;
    if (d6 >= 0.0 && d5 <= d6) {
        *w0 = 0.0; *w1 = 0.0; *w2 = 1.0;
        return;
    }

    const double vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        const double w = d2 / (d2 - d6);
        *w0 = 1.0 - w; *w1 = 0.0; *w2 = w;
        return;
    }

    const double va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        const double denom = (d4 - d3) + (d5 - d6);
        const double w = denom > 1e-15 ? (d4 - d3) / denom : 0.0;
        *w0 = 0.0; *w1 = 1.0 - w; *w2 = w;
        return;
    }

    const double denom = 1.0 / (va + vb + vc);
    const double v = vb * denom;
    const double w = vc * denom;
    *w0 = 1.0 - v - w;
    *w1 = v;
    *w2 = w;
}

typedef struct {
    int32_t z_start;
    int32_t z_end;
    int32_t nz;
    int32_t ny;
    int32_t nx;
    double voxel_um;
    double margin_um;
    int32_t n_sheets;
    int32_t nv;
    int32_t nu;
    /* Per-vertex arrays of shape (n_sheets, nv, nu) */
    const double *vz_um;
    const double *vy_um;
    const double *vx_um;
    const double *nz_dir;
    const double *ny_dir;
    const double *nx_dir;
    const double *u_um;
    const double *v_um;
    const double *ht_um;
    const double *delam_um;
    const double *alive;     /* 1.0 intact, 0.0 cracked */
    const int8_t *hinge;     /* 1 if plastic hinge */
    /* Output arrays of shape (nz, ny, nx) */
    int16_t *s1_id;          /* sheet index 0..n_sheets-1, or -1 */
    double *s1_abs_n;        /* |distance| um to sheet 1 */
    double *s1_n_um;         /* signed normal distance um */
    double *s1_u_um;
    double *s1_v_um;
    double *s1_ht_um;
    double *s1_delam_um;
    double *s1_nz;
    double *s1_ny;
    double *s1_nx;
    int8_t *s1_hinge;
    int16_t *s2_id;          /* second-nearest distinct sheet index, or -1 */
    double *s2_abs_n;
    double *s2_n_um;
    double *s2_u_um;
    double *s2_v_um;
    double *s2_ht_um;
    double *s2_delam_um;
} VoxJob;

static inline void process_triangle(
    const VoxJob *job,
    int32_t s_idx,
    size_t i0, size_t i1, size_t i2
) {
    /* Skip cracked triangles where majority of vertices are broken */
    if ((job->alive[i0] + job->alive[i1] + job->alive[i2]) < 1.5) {
        return;
    }
    const double az = job->vz_um[i0], ay = job->vy_um[i0], ax = job->vx_um[i0];
    const double bz = job->vz_um[i1], by = job->vy_um[i1], bx = job->vx_um[i1];
    const double cz = job->vz_um[i2], cy = job->vy_um[i2], cx = job->vx_um[i2];

    const double max_ht = fmax(job->ht_um[i0], fmax(job->ht_um[i1], job->ht_um[i2]));
    const double max_dl = fmax(job->delam_um[i0], fmax(job->delam_um[i1], job->delam_um[i2]));
    const double r_um = max_ht + 0.5 * max_dl + job->margin_um;
    const double inv_dx = 1.0 / job->voxel_um;

    double zmin = fmin(az, fmin(bz, cz)) - r_um;
    double zmax = fmax(az, fmax(bz, cz)) + r_um;
    int32_t kz0 = (int32_t)floor(zmin * inv_dx);
    int32_t kz1 = (int32_t)ceil(zmax * inv_dx);
    if (kz1 < job->z_start || kz0 >= job->z_end) return;
    if (kz0 < job->z_start) kz0 = job->z_start;
    if (kz1 >= job->z_end) kz1 = job->z_end - 1;

    double ymin = fmin(ay, fmin(by, cy)) - r_um;
    double ymax = fmax(ay, fmax(by, cy)) + r_um;
    int32_t ky0 = (int32_t)floor(ymin * inv_dx);
    int32_t ky1 = (int32_t)ceil(ymax * inv_dx);
    if (ky1 < 0 || ky0 >= job->ny) return;
    if (ky0 < 0) ky0 = 0;
    if (ky1 >= job->ny) ky1 = job->ny - 1;

    double xmin = fmin(ax, fmin(bx, cx)) - r_um;
    double xmax = fmax(ax, fmax(bx, cx)) + r_um;
    int32_t kx0 = (int32_t)floor(xmin * inv_dx);
    int32_t kx1 = (int32_t)ceil(xmax * inv_dx);
    if (kx1 < 0 || kx0 >= job->nx) return;
    if (kx0 < 0) kx0 = 0;
    if (kx1 >= job->nx) kx1 = job->nx - 1;

    /* Face unit normal for fast plane-distance rejection */
    const double e1x = bx - ax, e1y = by - ay, e1z = bz - az;
    const double e2x = cx - ax, e2y = cy - ay, e2z = cz - az;
    double fnx = e1y * e2z - e1z * e2y;
    double fny = e1z * e2x - e1x * e2z;
    double fnz = e1x * e2y - e1y * e2x;
    const double fn_len = sqrt(fnx * fnx + fny * fny + fnz * fnz);
    if (fn_len < 1e-9) return;
    fnx /= fn_len; fny /= fn_len; fnz /= fn_len;

    const double dx = job->voxel_um;
    const double r_um2 = r_um * r_um;
    const size_t ny_nx = (size_t)job->ny * (size_t)job->nx;
    const size_t nx_sz = (size_t)job->nx;
    const int8_t h_tri = (job->hinge[i0] || job->hinge[i1] || job->hinge[i2]) ? 1 : 0;

    for (int32_t kz = kz0; kz <= kz1; ++kz) {
        const double pz = ((double)kz + 0.5) * dx;
        const double dz_a = pz - az;
        const size_t z_off = (size_t)kz * ny_nx;
        for (int32_t ky = ky0; ky <= ky1; ++ky) {
            const double py = ((double)ky + 0.5) * dx;
            const double dy_a = py - ay;
            const double plane_zy = dz_a * fnz + dy_a * fny;
            const size_t zy_off = z_off + (size_t)ky * nx_sz;
            for (int32_t kx = kx0; kx <= kx1; ++kx) {
                const double px = ((double)kx + 0.5) * dx;
                const double d_plane = fabs(plane_zy + (px - ax) * fnx);
                if (d_plane > r_um) continue;

                double w0, w1, w2;
                closest_point_triangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz, &w0, &w1, &w2);
                const double qx = w0 * ax + w1 * bx + w2 * cx;
                const double qy = w0 * ay + w1 * by + w2 * cy;
                const double qz = w0 * az + w1 * bz + w2 * cz;
                const double rx = px - qx, ry = py - qy, rz = pz - qz;
                const double dist2 = rx * rx + ry * ry + rz * rz;
                if (dist2 > r_um2) continue;

                const double dist = sqrt(dist2);
                const size_t vid = zy_off + (size_t)kx;
                const int16_t cur1 = job->s1_id[vid];
                const double d1 = job->s1_abs_n[vid];
                const int16_t cur2 = job->s2_id[vid];
                const double d2 = job->s2_abs_n[vid];

                if (dist >= d1 && (cur1 == (int16_t)s_idx || dist >= d2)) {
                    continue;
                }

                /* Smooth Phong-interpolated surface normal & attributes */
                double inz = w0 * job->nz_dir[i0] + w1 * job->nz_dir[i1] + w2 * job->nz_dir[i2];
                double iny = w0 * job->ny_dir[i0] + w1 * job->ny_dir[i1] + w2 * job->ny_dir[i2];
                double inx = w0 * job->nx_dir[i0] + w1 * job->nx_dir[i1] + w2 * job->nx_dir[i2];
                const double nlen = sqrt(inz * inz + iny * iny + inx * inx);
                if (nlen > 1e-12) {
                    inz /= nlen; iny /= nlen; inx /= nlen;
                }
                const double dot_n = rz * inz + ry * iny + rx * inx;
                const double n_signed = (dot_n >= 0.0) ? dist : -dist;
                const double iu = w0 * job->u_um[i0] + w1 * job->u_um[i1] + w2 * job->u_um[i2];
                const double iv = w0 * job->v_um[i0] + w1 * job->v_um[i1] + w2 * job->v_um[i2];
                const double iht = w0 * job->ht_um[i0] + w1 * job->ht_um[i1] + w2 * job->ht_um[i2];
                const double idl =
                    w0 * job->delam_um[i0] + w1 * job->delam_um[i1] + w2 * job->delam_um[i2];

                if (dist < d1) {
                    if (cur1 >= 0 && cur1 != (int16_t)s_idx && d1 < d2) {
                        /* Demote previous distinct s1 to s2 */
                        job->s2_id[vid] = cur1;
                        job->s2_abs_n[vid] = d1;
                        job->s2_n_um[vid] = job->s1_n_um[vid];
                        job->s2_u_um[vid] = job->s1_u_um[vid];
                        job->s2_v_um[vid] = job->s1_v_um[vid];
                        job->s2_ht_um[vid] = job->s1_ht_um[vid];
                        job->s2_delam_um[vid] = job->s1_delam_um[vid];
                    }
                    job->s1_id[vid] = (int16_t)s_idx;
                    job->s1_abs_n[vid] = dist;
                    job->s1_n_um[vid] = n_signed;
                    job->s1_u_um[vid] = iu;
                    job->s1_v_um[vid] = iv;
                    job->s1_ht_um[vid] = iht;
                    job->s1_delam_um[vid] = idl;
                    job->s1_nz[vid] = inz;
                    job->s1_ny[vid] = iny;
                    job->s1_nx[vid] = inx;
                    job->s1_hinge[vid] = h_tri;
                } else if (cur1 != (int16_t)s_idx && dist < d2) {
                    job->s2_id[vid] = (int16_t)s_idx;
                    job->s2_abs_n[vid] = dist;
                    job->s2_n_um[vid] = n_signed;
                    job->s2_u_um[vid] = iu;
                    job->s2_v_um[vid] = iv;
                    job->s2_ht_um[vid] = iht;
                    job->s2_delam_um[vid] = idl;
                }
            }
        }
    }
}

static void *voxelize_worker(void *arg) {
    const VoxJob *job = (const VoxJob *)arg;
    const size_t nv = (size_t)job->nv;
    const size_t nu = (size_t)job->nu;
    const size_t sheet_stride = nv * nu;

    for (int32_t s = 0; s < job->n_sheets; ++s) {
        const size_t s_base = (size_t)s * sheet_stride;
        for (size_t iv = 0; iv + 1 < nv; ++iv) {
            const size_t r0 = s_base + iv * nu;
            const size_t r1 = s_base + (iv + 1) * nu;
            for (size_t iu = 0; iu + 1 < nu; ++iu) {
                const size_t i00 = r0 + iu;
                const size_t i01 = r0 + iu + 1;
                const size_t i10 = r1 + iu;
                const size_t i11 = r1 + iu + 1;
                process_triangle(job, s, i00, i01, i11);
                process_triangle(job, s, i00, i11, i10);
            }
        }
    }
    return NULL;
}

void voxelize_sheets_analytical_f64(
    int32_t nz,
    int32_t ny,
    int32_t nx,
    double voxel_um,
    double margin_um,
    int32_t n_sheets,
    int32_t nv,
    int32_t nu,
    const double *vz_um,
    const double *vy_um,
    const double *vx_um,
    const double *nz_dir,
    const double *ny_dir,
    const double *nx_dir,
    const double *u_um,
    const double *v_um,
    const double *ht_um,
    const double *delam_um,
    const double *alive,
    const int8_t *hinge,
    int16_t *s1_id,
    double *s1_abs_n,
    double *s1_n_um,
    double *s1_u_um,
    double *s1_v_um,
    double *s1_ht_um,
    double *s1_delam_um,
    double *s1_nz,
    double *s1_ny,
    double *s1_nx,
    int8_t *s1_hinge,
    int16_t *s2_id,
    double *s2_abs_n,
    double *s2_n_um,
    double *s2_u_um,
    double *s2_v_um,
    double *s2_ht_um,
    double *s2_delam_um,
    int32_t n_threads
) {
    int32_t nt = (n_threads >= 2 && nz >= 2) ? 2 : 1;
    if (nt == 1) {
        VoxJob job = {
            0, nz, nz, ny, nx, voxel_um, margin_um, n_sheets, nv, nu,
            vz_um, vy_um, vx_um, nz_dir, ny_dir, nx_dir, u_um, v_um, ht_um, delam_um, alive, hinge,
            s1_id, s1_abs_n, s1_n_um, s1_u_um, s1_v_um, s1_ht_um, s1_delam_um,
            s1_nz, s1_ny, s1_nx, s1_hinge,
            s2_id, s2_abs_n, s2_n_um, s2_u_um, s2_v_um, s2_ht_um, s2_delam_um
        };
        voxelize_worker(&job);
        return;
    }
    int32_t mid = nz / 2;
    VoxJob j0 = {
        0, mid, nz, ny, nx, voxel_um, margin_um, n_sheets, nv, nu,
        vz_um, vy_um, vx_um, nz_dir, ny_dir, nx_dir, u_um, v_um, ht_um, delam_um, alive, hinge,
        s1_id, s1_abs_n, s1_n_um, s1_u_um, s1_v_um, s1_ht_um, s1_delam_um,
        s1_nz, s1_ny, s1_nx, s1_hinge,
        s2_id, s2_abs_n, s2_n_um, s2_u_um, s2_v_um, s2_ht_um, s2_delam_um
    };
    VoxJob j1 = {
        mid, nz, nz, ny, nx, voxel_um, margin_um, n_sheets, nv, nu,
        vz_um, vy_um, vx_um, nz_dir, ny_dir, nx_dir, u_um, v_um, ht_um, delam_um, alive, hinge,
        s1_id, s1_abs_n, s1_n_um, s1_u_um, s1_v_um, s1_ht_um, s1_delam_um,
        s1_nz, s1_ny, s1_nx, s1_hinge,
        s2_id, s2_abs_n, s2_n_um, s2_u_um, s2_v_um, s2_ht_um, s2_delam_um
    };
    pthread_t tid;
    if (pthread_create(&tid, NULL, voxelize_worker, &j1) == 0) {
        voxelize_worker(&j0);
        pthread_join(tid, NULL);
    } else {
        voxelize_worker(&j0);
        voxelize_worker(&j1);
    }
}
