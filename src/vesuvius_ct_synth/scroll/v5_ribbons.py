"""Exact donor-backed 3D tetrahedral ribbon primitive (V5s) for wispy papyrus strands.

Implements the unified 3D ribbon architecture strictly in float64,
mirrored bit-for-bit in ``src/vesuvius_synth/native/scroll_v5_ribbons.h``:
- Each ribbon strip pairs a pre-tear source strip (cut from one named recto or verso ply)
  with a curved, hooked, S-bent, or detached destination strip using a face-compatible
  alternating 5-tetrahedron decomposition of every consecutive station cell.
- Vertices are quantized once to exact ``2^-10 um`` (``int32``) before collision
  certification and evaluated in ``float64`` in both Python and C99 for bit-exact parity.
- Exact Sutherland-Hodgman tetrahedron-vs-AABB polyhedron clipping delivers strictly
  additive box volumes across multi-scale levels (zero L3-vs-8-L2 ribbon linearity error)
  and exact ``1 / det(J)`` mass conservation.
- Exact barycentric point inversion maps any destination ribbon point back to its exact
  pre-tear donor world coordinate ``X_pre`` and transforms the sheet normal by ``J^{-T}``.

File map:
- Constants & records: quantized ``V5RibbonBlockOp``, spatial grid index, and hit records.
- Canonical 5-tet geometry: vertex unpacking, face-compatible 5-tet split, volumes, AABBs.
- Exact polyhedron clipping: Sutherland-Hodgman tet-vs-AABB volume & centroid integrator.
- Spatial grid & queries: uniform 3D grid builder, exact point GT, and voxel debit/credit.
- Collision & serialization: exact tet-tet SAT disjointness check and KOBSCROLL04 packing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

# === Constants & records ===

RIBBON_COORD_SCALE: Final[float] = 1024.0
RIBBON_INV_SCALE: Final[float] = 1.0 / 1024.0
RIBBON_GRID_CELL_UM: Final[float] = 1200.0
_EPS: Final[float] = 1.0e-12
_CLIP_EPS: Final[float] = 1.0e-11
_BARY_TOL: Final[float] = -1.0e-10

RIBBON_REGION_INTERIOR: Final[int] = 0
RIBBON_REGION_EXTERIOR: Final[int] = 1
RIBBON_REGION_FISSURE: Final[int] = 2

# Canonical alternating 5-tet split of hexahedron (0..3 at station p, 4..7 at station p+1).
# Even parity uses (1,3) on c=0 face and (4,6) on c=1 face; odd uses (0,2) on c=0 and (5,7) on c=1.
_HEX_TETS_EVEN: Final[tuple[tuple[int, int, int, int], ...]] = (
    (0, 1, 3, 4),
    (1, 2, 3, 6),
    (1, 5, 6, 4),
    (3, 6, 7, 4),
    (1, 6, 3, 4),
)
_HEX_TETS_ODD: Final[tuple[tuple[int, int, int, int], ...]] = (
    (0, 1, 2, 5),
    (0, 2, 3, 7),
    (0, 5, 7, 4),
    (2, 6, 7, 5),
    (0, 5, 2, 7),
)

_Vec3 = tuple[float, float, float]
_Tet4 = tuple[_Vec3, _Vec3, _Vec3, _Vec3]


@dataclass(frozen=True, slots=True)
class V5RibbonGrid:
    """Flat CSR uniform 3D spatial grid indexing ribbon segments for O(1) voxel queries."""

    origin_xyz: NDArray[np.float64]  # (3,) um
    cell_um: float
    nx: int
    ny: int
    nz: int
    cell_off: NDArray[np.int32]  # (nx * ny * nz + 1,)
    seg_ids: NDArray[np.int32]  # (nnz,) global segment indices


@dataclass(frozen=True, slots=True)
class V5RibbonBlockOp:
    """Immutable donor-backed 3D tetrahedral ribbon collection stored inside ``V5StackOp``."""

    station_off: NDArray[np.int32]  # (R,) start station index per strip
    station_cnt: NDArray[np.int32]  # (R,) stations per strip (>= 2)
    src_wrap: NDArray[np.int16]  # (R,) donor wrap ID k
    ply_kind: NDArray[np.int8]  # (R,) donor PlyKind (RECTO_PLY=2 or VERSO_PLY=4)
    detached: NDArray[np.int8]  # (R,) 0=attached tongue, 1=detached flake
    region: NDArray[np.int8]  # (R,) 0=0814 interior, 1=0814 exterior, 2=0009B fissure
    src_q: NDArray[np.int32]  # (S, 4, 3) quantized source corners (2^-10 um)
    dst_q: NDArray[np.int32]  # (S, 4, 3) quantized destination corners (2^-10 um)
    rho_src: NDArray[np.float32]  # (S,) pre-tear donor attenuation at each station
    # Derived segment lookup tables (rebuilt deterministically on build/load, not serialized)
    seg_strip: NDArray[np.int32]  # (M,) strip index per segment
    seg_st0: NDArray[np.int32]  # (M,) global station index p of segment (p -> p+1)
    seg_par: NDArray[np.int8]  # (M,) local segment parity (0 or 1)
    seg_src_lo: NDArray[np.float64]  # (M, 3) segment source AABB lo
    seg_src_hi: NDArray[np.float64]  # (M, 3) segment source AABB hi
    seg_dst_lo: NDArray[np.float64]  # (M, 3) segment destination AABB lo
    seg_dst_hi: NDArray[np.float64]  # (M, 3) segment destination AABB hi
    src_grid: V5RibbonGrid
    dst_grid: V5RibbonGrid

    @property
    def n_strips(self) -> int:
        return int(self.station_off.size)

    @property
    def n_segments(self) -> int:
        return int(self.seg_st0.size)

    def nbytes_serialized(self) -> int:
        """Exact byte size of the serialized ribbon arrays inside ``KOBSCROLL04``."""
        arrs = (
            self.station_off,
            self.station_cnt,
            self.src_wrap,
            self.ply_kind,
            self.detached,
            self.region,
            self.src_q,
            self.dst_q,
            self.rho_src,
        )
        return int(sum(a.nbytes for a in arrs))


@dataclass(frozen=True, slots=True)
class RibbonPointHit:
    """Exact analytical point-GT hit inside one certified destination ribbon tetrahedron."""

    strip_id: int
    src_wrap: int
    donor_ply_kind: int
    detached: bool
    pre_xyz: _Vec3
    inv_jac_t: tuple[_Vec3, _Vec3, _Vec3]  # J^{-T} mapping donor normal to destination normal


def empty_v5_ribbon_grid() -> V5RibbonGrid:
    """Return an empty 3D spatial grid."""
    return V5RibbonGrid(
        origin_xyz=np.zeros(3, dtype=np.float64),
        cell_um=RIBBON_GRID_CELL_UM,
        nx=0,
        ny=0,
        nz=0,
        cell_off=np.zeros(1, dtype=np.int32),
        seg_ids=np.zeros(0, dtype=np.int32),
    )


def empty_v5_ribbons() -> V5RibbonBlockOp:
    """Return an empty ``V5RibbonBlockOp`` with zero strips and zero segments."""
    eg = empty_v5_ribbon_grid()
    return V5RibbonBlockOp(
        station_off=np.zeros(0, dtype=np.int32),
        station_cnt=np.zeros(0, dtype=np.int32),
        src_wrap=np.zeros(0, dtype=np.int16),
        ply_kind=np.zeros(0, dtype=np.int8),
        detached=np.zeros(0, dtype=np.int8),
        region=np.zeros(0, dtype=np.int8),
        src_q=np.zeros((0, 4, 3), dtype=np.int32),
        dst_q=np.zeros((0, 4, 3), dtype=np.int32),
        rho_src=np.zeros(0, dtype=np.float32),
        seg_strip=np.zeros(0, dtype=np.int32),
        seg_st0=np.zeros(0, dtype=np.int32),
        seg_par=np.zeros(0, dtype=np.int8),
        seg_src_lo=np.zeros((0, 3), dtype=np.float64),
        seg_src_hi=np.zeros((0, 3), dtype=np.float64),
        seg_dst_lo=np.zeros((0, 3), dtype=np.float64),
        seg_dst_hi=np.zeros((0, 3), dtype=np.float64),
        src_grid=eg,
        dst_grid=eg,
    )


# === Canonical 5-tet geometry ===


def quantize_ribbon_coords(pts_um: NDArray[np.float64]) -> NDArray[np.int32]:
    """Snap world micron coordinates onto the exact ``2^-10 um`` ``int32`` grid.

    Examples:
        >>> arr = quantize_ribbon_coords(np.array([[100.5, -25.25, 0.0]]))
        >>> tuple(int(v) for v in arr[0])
        (102912, -25856, 0)
    """
    return np.rint(pts_um * RIBBON_COORD_SCALE).astype(np.int32)


def _sub3(a: _Vec3, b: _Vec3) -> _Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot3(a: _Vec3, b: _Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross3(a: _Vec3, b: _Vec3) -> _Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def tet_signed_vol6(a: _Vec3, b: _Vec3, c: _Vec3, d: _Vec3) -> float:
    """Return ``6 * signed_volume(a, b, c, d)`` = ``dot(cross(b-a, c-a), d-a)``."""
    return _dot3(_cross3(_sub3(b, a), _sub3(c, a)), _sub3(d, a))


def _unpack_hex_verts(q_arr: NDArray[np.int32], st0: int) -> tuple[_Vec3, ...]:
    """Unpack 8 float64 hex vertices from stations ``st0`` and ``st0 + 1``."""
    s = RIBBON_INV_SCALE
    out: list[_Vec3] = []
    for p in (st0, st0 + 1):
        for c in range(4):
            out.append(
                (float(q_arr[p, c, 0]) * s, float(q_arr[p, c, 1]) * s, float(q_arr[p, c, 2]) * s)
            )
    return tuple(out)


def segment_tet_indices(par: int) -> tuple[tuple[int, int, int, int], ...]:
    """Return the 5 canonical positively oriented vertex quads for parity ``par``."""
    return _HEX_TETS_ODD if (par & 1) else _HEX_TETS_EVEN


def hex_tets_positive(verts: tuple[_Vec3, ...], par: int, min_vol6: float = 1.0) -> bool:
    """Return True iff all 5 canonical tetrahedra have ``6 * volume >= min_vol6``."""
    for i0, i1, i2, i3 in segment_tet_indices(par):
        if tet_signed_vol6(verts[i0], verts[i1], verts[i2], verts[i3]) < min_vol6:
            return False
    return True


def _fill_grid_csr(
    ix0: NDArray[np.int64],
    iy0: NDArray[np.int64],
    iz0: NDArray[np.int64],
    ix1: NDArray[np.int64],
    iy1: NDArray[np.int64],
    iz1: NDArray[np.int64],
    nx: int,
    ny: int,
    n_cells: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Populate CSR ``(cell_off, seg_ids)`` from per-segment integer box ranges."""
    m = int(ix0.size)
    counts = np.zeros(n_cells, dtype=np.int32)
    for s in range(m):
        for iz in range(int(iz0[s]), int(iz1[s]) + 1):
            base_z = iz * ny * nx
            for iy in range(int(iy0[s]), int(iy1[s]) + 1):
                base_y = base_z + iy * nx
                counts[base_y + int(ix0[s]) : base_y + int(ix1[s]) + 1] += 1
    off = np.zeros(n_cells + 1, dtype=np.int32)
    np.cumsum(counts, out=off[1:])
    seg_ids = np.empty(int(off[-1]), dtype=np.int32)
    cursor = off[:-1].copy()
    for s in range(m):
        _scatter_one_seg(
            s, int(ix0[s]), int(ix1[s]), int(iy0[s]), int(iy1[s]),
            int(iz0[s]), int(iz1[s]), nx, ny, cursor, seg_ids,
        )
    return off, seg_ids


def _scatter_one_seg(
    seg_id: int,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    z0: int,
    z1: int,
    nx: int,
    ny: int,
    cursor: NDArray[np.int32],
    seg_ids: NDArray[np.int32],
) -> None:
    """Append ``seg_id`` into all grid cells covering ``[x0..x1] x [y0..y1] x [z0..z1]``."""
    for iz in range(z0, z1 + 1):
        base_z = iz * ny * nx
        for iy in range(y0, y1 + 1):
            base_y = base_z + iy * nx
            for ix in range(x0, x1 + 1):
                cid = base_y + ix
                seg_ids[int(cursor[cid])] = seg_id
                cursor[cid] += 1


def _build_grid_from_aabbs(
    lo_arr: NDArray[np.float64],
    hi_arr: NDArray[np.float64],
    cell_um: float = RIBBON_GRID_CELL_UM,
) -> V5RibbonGrid:
    """Build a flat CSR uniform 3D spatial grid covering all segment AABBs."""
    if int(lo_arr.shape[0]) == 0:
        return empty_v5_ribbon_grid()
    g_lo = np.floor(np.min(lo_arr, axis=0) / cell_um) * cell_um
    g_hi = np.ceil(np.max(hi_arr, axis=0) / cell_um) * cell_um
    dims = np.maximum(1, np.ceil((g_hi - g_lo) / cell_um).astype(np.int64))
    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    ix0 = np.clip(np.floor((lo_arr[:, 0] - g_lo[0]) / cell_um).astype(np.int64), 0, nx - 1)
    iy0 = np.clip(np.floor((lo_arr[:, 1] - g_lo[1]) / cell_um).astype(np.int64), 0, ny - 1)
    iz0 = np.clip(np.floor((lo_arr[:, 2] - g_lo[2]) / cell_um).astype(np.int64), 0, nz - 1)
    ix1 = np.clip(np.floor((hi_arr[:, 0] - g_lo[0]) / cell_um).astype(np.int64), 0, nx - 1)
    iy1 = np.clip(np.floor((hi_arr[:, 1] - g_lo[1]) / cell_um).astype(np.int64), 0, ny - 1)
    iz1 = np.clip(np.floor((hi_arr[:, 2] - g_lo[2]) / cell_um).astype(np.int64), 0, nz - 1)
    off, seg_ids = _fill_grid_csr(ix0, iy0, iz0, ix1, iy1, iz1, nx, ny, nx * ny * nz)
    return V5RibbonGrid(
        origin_xyz=np.ascontiguousarray(g_lo, dtype=np.float64),
        cell_um=cell_um,
        nx=nx,
        ny=ny,
        nz=nz,
        cell_off=off,
        seg_ids=seg_ids,
    )


def assemble_v5_ribbon_block(
    *,
    station_off: NDArray[np.int32],
    station_cnt: NDArray[np.int32],
    src_wrap: NDArray[np.int16],
    ply_kind: NDArray[np.int8],
    detached: NDArray[np.int8],
    region: NDArray[np.int8],
    src_q: NDArray[np.int32],
    dst_q: NDArray[np.int32],
    rho_src: NDArray[np.float32],
) -> V5RibbonBlockOp:
    """Build segment tables and spatial acceleration grids from raw quantized ribbon arrays."""
    n_st = int(station_off.size)
    if n_st == 0:
        return empty_v5_ribbons()
    seg_strips: list[int] = []
    seg_st0s: list[int] = []
    seg_pars: list[int] = []
    for s in range(n_st):
        o = int(station_off[s])
        cnt = int(station_cnt[s])
        for loc in range(cnt - 1):
            seg_strips.append(s)
            seg_st0s.append(o + loc)
            seg_pars.append(loc & 1)
    m = len(seg_st0s)
    if m == 0:
        return empty_v5_ribbons()
    st0_arr = np.asarray(seg_st0s, dtype=np.int32)
    src_f = src_q.astype(np.float64) * RIBBON_INV_SCALE
    dst_f = dst_q.astype(np.float64) * RIBBON_INV_SCALE
    src_lo = np.empty((m, 3), dtype=np.float64)
    src_hi = np.empty((m, 3), dtype=np.float64)
    dst_lo = np.empty((m, 3), dtype=np.float64)
    dst_hi = np.empty((m, 3), dtype=np.float64)
    for i, p in enumerate(seg_st0s):
        s_pair = src_f[p : p + 2].reshape(8, 3)
        d_pair = dst_f[p : p + 2].reshape(8, 3)
        src_lo[i] = np.min(s_pair, axis=0)
        src_hi[i] = np.max(s_pair, axis=0)
        dst_lo[i] = np.min(d_pair, axis=0)
        dst_hi[i] = np.max(d_pair, axis=0)
    return V5RibbonBlockOp(
        station_off=np.ascontiguousarray(station_off, dtype=np.int32),
        station_cnt=np.ascontiguousarray(station_cnt, dtype=np.int32),
        src_wrap=np.ascontiguousarray(src_wrap, dtype=np.int16),
        ply_kind=np.ascontiguousarray(ply_kind, dtype=np.int8),
        detached=np.ascontiguousarray(detached, dtype=np.int8),
        region=np.ascontiguousarray(region, dtype=np.int8),
        src_q=np.ascontiguousarray(src_q, dtype=np.int32),
        dst_q=np.ascontiguousarray(dst_q, dtype=np.int32),
        rho_src=np.ascontiguousarray(rho_src, dtype=np.float32),
        seg_strip=np.asarray(seg_strips, dtype=np.int32),
        seg_st0=st0_arr,
        seg_par=np.asarray(seg_pars, dtype=np.int8),
        seg_src_lo=src_lo,
        seg_src_hi=src_hi,
        seg_dst_lo=dst_lo,
        seg_dst_hi=dst_hi,
        src_grid=_build_grid_from_aabbs(src_lo, src_hi),
        dst_grid=_build_grid_from_aabbs(dst_lo, dst_hi),
    )


# === Exact polyhedron clipping ===


def _clip_polygon_axis(
    poly: list[_Vec3], axis: int, bound: float, sign: float
) -> tuple[list[_Vec3], list[_Vec3]]:
    """Clip convex 3D polygon against ``sign * (v[axis] - bound) >= 0``."""
    n = len(poly)
    if n < 3:
        return [], []
    out: list[_Vec3] = []
    cap_pts: list[_Vec3] = []
    prev = poly[-1]
    d_prev = sign * (prev[axis] - bound)
    for cur in poly:
        d_cur = sign * (cur[axis] - bound)
        in_prev = d_prev >= -_CLIP_EPS
        in_cur = d_cur >= -_CLIP_EPS
        if in_prev and in_cur:
            out.append(cur)
        elif in_prev and not in_cur:
            t = d_prev / (d_prev - d_cur)
            hit = (
                prev[0] + t * (cur[0] - prev[0]),
                prev[1] + t * (cur[1] - prev[1]),
                prev[2] + t * (cur[2] - prev[2]),
            )
            out.append(hit)
            cap_pts.append(hit)
        elif (not in_prev) and in_cur:
            t = d_prev / (d_prev - d_cur)
            hit = (
                prev[0] + t * (cur[0] - prev[0]),
                prev[1] + t * (cur[1] - prev[1]),
                prev[2] + t * (cur[2] - prev[2]),
            )
            out.append(hit)
            out.append(cur)
            cap_pts.append(hit)
        prev = cur
        d_prev = d_cur
    return (out if len(out) >= 3 else []), cap_pts


def _dedup_and_order_cap(
    pts: list[_Vec3], axis: int, sign: float
) -> list[_Vec3]:
    """Deduplicate coplanar intersection vertices and sort CCW around outward plane normal."""
    uniq: list[_Vec3] = []
    for p in pts:
        dup = False
        for q in uniq:
            dx = p[0] - q[0]
            dy = p[1] - q[1]
            dz = p[2] - q[2]
            if dx * dx + dy * dy + dz * dz <= 1.0e-14:
                dup = True
                break
        if not dup:
            uniq.append(p)
    if len(uniq) < 3:
        return []
    inv_n = 1.0 / float(len(uniq))
    cx = sum(p[0] for p in uniq) * inv_n
    cy = sum(p[1] for p in uniq) * inv_n
    cz = sum(p[2] for p in uniq) * inv_n
    # Outward normal of the clip plane is -sign * e_axis (kept half-space is +sign * e_axis).
    # For outward normal +e_axis -> (u, v) = (a1, a2); for -e_axis -> (a2, a1).
    a1 = (axis + 1) % 3
    a2 = (axis + 2) % 3
    if sign > 0.0:
        a1, a2 = a2, a1
    c_arr = (cx, cy, cz)
    uniq.sort(key=lambda p: math.atan2(p[a2] - c_arr[a2], p[a1] - c_arr[a1]))
    return uniq


def _polyhedron_plane_status(
    faces: list[list[_Vec3]], axis: int, bound: float, sign: float
) -> tuple[bool, bool]:
    """Return ``(all_in, any_in)`` for a polyhedron against ``sign * (v[axis] - bound) >= 0``."""
    all_in = True
    any_in = False
    for f in faces:
        for v in f:
            d = sign * (v[axis] - bound)
            if d < -_CLIP_EPS:
                all_in = False
            if d > _CLIP_EPS:
                any_in = True
    return all_in, any_in


def _clip_polyhedron_axis(
    faces: list[list[_Vec3]], axis: int, bound: float, sign: float
) -> list[list[_Vec3]]:
    """Clip a closed convex polyhedron by one half-space ``sign * (v[axis] - bound) >= 0``."""
    all_in, any_in = _polyhedron_plane_status(faces, axis, bound, sign)
    if not any_in:
        return []
    if all_in:
        return faces
    new_faces: list[list[_Vec3]] = []
    cap_pts: list[_Vec3] = []
    for f in faces:
        cf, cp = _clip_polygon_axis(f, axis, bound, sign)
        if cf:
            new_faces.append(cf)
        if cp:
            cap_pts.extend(cp)
    cap = _dedup_and_order_cap(cap_pts, axis, sign)
    if cap:
        new_faces.append(cap)
    return new_faces


def _polyhedron_volume_centroid(faces: list[list[_Vec3]], fallback: _Vec3) -> tuple[float, _Vec3]:
    """Exact volume and centroid of a closed outward-oriented convex polyhedron."""
    ref = faces[0][0]
    v6_sum = 0.0
    cx_sum = 0.0
    cy_sum = 0.0
    cz_sum = 0.0
    for f in faces:
        v0 = f[0]
        p0 = _sub3(v0, ref)
        for i in range(1, len(f) - 1):
            v1, v2 = f[i], f[i + 1]
            tv6 = _dot3(_cross3(p0, _sub3(v1, ref)), _sub3(v2, ref))
            v6_sum += tv6
            cx_sum += tv6 * (ref[0] + v0[0] + v1[0] + v2[0])
            cy_sum += tv6 * (ref[1] + v0[1] + v1[1] + v2[1])
            cz_sum += tv6 * (ref[2] + v0[2] + v1[2] + v2[2])
    if v6_sum <= _EPS:
        return 0.0, fallback
    inv = 0.25 / v6_sum
    return v6_sum / 6.0, (cx_sum * inv, cy_sum * inv, cz_sum * inv)


def _tet_aabb_relation(
    a: _Vec3, b: _Vec3, c: _Vec3, d: _Vec3, b_lo: _Vec3, b_hi: _Vec3
) -> int:
    """Return -1 if tet is disjoint from AABB, 1 if strictly inside, 0 if partial overlap."""
    all_in = True
    for ax in range(3):
        lo_t = min(a[ax], b[ax], c[ax], d[ax])
        hi_t = max(a[ax], b[ax], c[ax], d[ax])
        if hi_t <= b_lo[ax] or lo_t >= b_hi[ax]:
            return -1
        if lo_t < b_lo[ax] or hi_t > b_hi[ax]:
            all_in = False
    return 1 if all_in else 0


def clip_tet_aabb_volume_centroid(
    a: _Vec3,
    b: _Vec3,
    c: _Vec3,
    d: _Vec3,
    b_lo: _Vec3,
    b_hi: _Vec3,
) -> tuple[float, _Vec3]:
    """Compute exact volume and centroid of positively oriented tet ``(a,b,c,d)`` clipped to AABB.

    Examples:
        >>> v, _ = clip_tet_aabb_volume_centroid(
        ...     (0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 10.0, 0.0), (0.0, 0.0, 10.0),
        ...     (0.0, 0.0, 0.0), (10.0, 10.0, 10.0),
        ... )
        >>> abs(v - 1000.0 / 6.0) < 1.0e-9
        True
    """
    vol6 = tet_signed_vol6(a, b, c, d)
    if vol6 <= _EPS:
        return 0.0, a
    rel = _tet_aabb_relation(a, b, c, d, b_lo, b_hi)
    if rel < 0:
        return 0.0, a
    if rel > 0:
        cen = (
            0.25 * (a[0] + b[0] + c[0] + d[0]),
            0.25 * (a[1] + b[1] + c[1] + d[1]),
            0.25 * (a[2] + b[2] + c[2] + d[2]),
        )
        return vol6 / 6.0, cen

    faces: list[list[_Vec3]] = [[a, c, b], [a, b, d], [b, c, d], [c, a, d]]
    planes = (
        (0, b_lo[0], 1.0),
        (0, b_hi[0], -1.0),
        (1, b_lo[1], 1.0),
        (1, b_hi[1], -1.0),
        (2, b_lo[2], 1.0),
        (2, b_hi[2], -1.0),
    )
    for ax, bnd, sgn in planes:
        faces = _clip_polyhedron_axis(faces, ax, bnd, sgn)
        if len(faces) < 4:
            return 0.0, a
    return _polyhedron_volume_centroid(faces, a)


# === Spatial grid & queries ===


def _grid_candidates_aabb(
    grid: V5RibbonGrid, b_lo: _Vec3, b_hi: _Vec3
) -> list[int]:
    """Return sorted unique segment IDs intersecting AABB ``[b_lo, b_hi]``."""
    if grid.nx <= 0 or grid.ny <= 0 or grid.nz <= 0:
        return []
    ox, oy, oz = float(grid.origin_xyz[0]), float(grid.origin_xyz[1]), float(grid.origin_xyz[2])
    inv = 1.0 / grid.cell_um
    ix0 = max(0, int(math.floor((b_lo[0] - ox) * inv)))
    iy0 = max(0, int(math.floor((b_lo[1] - oy) * inv)))
    iz0 = max(0, int(math.floor((b_lo[2] - oz) * inv)))
    ix1 = min(grid.nx - 1, int(math.floor((b_hi[0] - ox) * inv)))
    iy1 = min(grid.ny - 1, int(math.floor((b_hi[1] - oy) * inv)))
    iz1 = min(grid.nz - 1, int(math.floor((b_hi[2] - oz) * inv)))
    if ix1 < ix0 or iy1 < iy0 or iz1 < iz0:
        return []
    seen: set[int] = set()
    for iz in range(iz0, iz1 + 1):
        bz = iz * grid.ny * grid.nx
        for iy in range(iy0, iy1 + 1):
            by = bz + iy * grid.nx
            for ix in range(ix0, ix1 + 1):
                cid = by + ix
                s0 = int(grid.cell_off[cid])
                s1 = int(grid.cell_off[cid + 1])
                for k in range(s0, s1):
                    seen.add(int(grid.seg_ids[k]))
    return sorted(seen)


def _solve_tet_barycentric(
    p: _Vec3, a: _Vec3, b: _Vec3, c: _Vec3, d: _Vec3
) -> tuple[float, float, float, float] | None:
    """Return barycentric weights ``(l0, l1, l2, l3)`` if ``p`` lies inside tet ``(a,b,c,d)``."""
    v6 = tet_signed_vol6(a, b, c, d)
    if v6 <= _EPS:
        return None
    inv = 1.0 / v6
    l0 = tet_signed_vol6(p, b, c, d) * inv
    if l0 < _BARY_TOL:
        return None
    l1 = tet_signed_vol6(a, p, c, d) * inv
    if l1 < _BARY_TOL:
        return None
    l2 = tet_signed_vol6(a, b, p, d) * inv
    if l2 < _BARY_TOL:
        return None
    l3 = 1.0 - l0 - l1 - l2
    if l3 < _BARY_TOL:
        return None
    return (l0, l1, l2, l3)


def _tet_inv_jac_transpose(
    s_t: _Tet4, d_t: _Tet4
) -> tuple[_Vec3, _Vec3, _Vec3]:
    """Compute ``J^{-T}`` mapping donor normal to destination normal for affine tet map."""
    # J = M_dst @ M_src^{-1} => J^{-T} = (M_src @ M_dst^{-1})^T
    md = np.column_stack(
        [np.subtract(d_t[1], d_t[0]), np.subtract(d_t[2], d_t[0]), np.subtract(d_t[3], d_t[0])]
    )
    ms = np.column_stack(
        [np.subtract(s_t[1], s_t[0]), np.subtract(s_t[2], s_t[0]), np.subtract(s_t[3], s_t[0])]
    )
    det = float(np.linalg.det(md))
    if abs(det) <= _EPS:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    j_inv_t = (ms @ np.linalg.inv(md)).T
    return (
        (float(j_inv_t[0, 0]), float(j_inv_t[0, 1]), float(j_inv_t[0, 2])),
        (float(j_inv_t[1, 0]), float(j_inv_t[1, 1]), float(j_inv_t[1, 2])),
        (float(j_inv_t[2, 0]), float(j_inv_t[2, 1]), float(j_inv_t[2, 2])),
    )


def eval_ribbon_dst_point_gt(
    op: V5RibbonBlockOp, xw: float, yw: float, zw: float
) -> RibbonPointHit | None:
    """Exact point-in-destination-ribbon GT query returning donor world coordinate & ``J^{-T}``."""
    if op.n_segments == 0:
        return None
    p = (xw, yw, zw)
    cands = _grid_candidates_aabb(op.dst_grid, p, p)
    for seg in cands:
        if (
            xw < float(op.seg_dst_lo[seg, 0])
            or xw > float(op.seg_dst_hi[seg, 0])
            or yw < float(op.seg_dst_lo[seg, 1])
            or yw > float(op.seg_dst_hi[seg, 1])
            or zw < float(op.seg_dst_lo[seg, 2])
            or zw > float(op.seg_dst_hi[seg, 2])
        ):
            continue
        st0 = int(op.seg_st0[seg])
        par = int(op.seg_par[seg])
        dv = _unpack_hex_verts(op.dst_q, st0)
        for i0, i1, i2, i3 in segment_tet_indices(par):
            bary = _solve_tet_barycentric(p, dv[i0], dv[i1], dv[i2], dv[i3])
            if bary is None:
                continue
            sv = _unpack_hex_verts(op.src_q, st0)
            s_t = (sv[i0], sv[i1], sv[i2], sv[i3])
            d_t = (dv[i0], dv[i1], dv[i2], dv[i3])
            l0, l1, l2, l3 = bary
            pre = (
                l0 * s_t[0][0] + l1 * s_t[1][0] + l2 * s_t[2][0] + l3 * s_t[3][0],
                l0 * s_t[0][1] + l1 * s_t[1][1] + l2 * s_t[2][1] + l3 * s_t[3][1],
                l0 * s_t[0][2] + l1 * s_t[1][2] + l2 * s_t[2][2] + l3 * s_t[3][2],
            )
            sid = int(op.seg_strip[seg])
            return RibbonPointHit(
                strip_id=sid,
                src_wrap=int(op.src_wrap[sid]),
                donor_ply_kind=int(op.ply_kind[sid]),
                detached=bool(int(op.detached[sid]) != 0),
                pre_xyz=pre,
                inv_jac_t=_tet_inv_jac_transpose(s_t, d_t),
            )
    return None


def eval_ribbon_src_cut_point(
    op: V5RibbonBlockOp, xw: float, yw: float, zw: float, k_wrap: int, ply_kind: int
) -> bool:
    """Return True iff ``(xw, yw, zw)`` lies inside a peeled donor source tet for ``(k, ply)``."""
    if op.n_segments == 0:
        return False
    p = (xw, yw, zw)
    for seg in _grid_candidates_aabb(op.src_grid, p, p):
        sid = int(op.seg_strip[seg])
        if int(op.src_wrap[sid]) != k_wrap or int(op.ply_kind[sid]) != ply_kind:
            continue
        if (
            xw < float(op.seg_src_lo[seg, 0])
            or xw > float(op.seg_src_hi[seg, 0])
            or yw < float(op.seg_src_lo[seg, 1])
            or yw > float(op.seg_src_hi[seg, 1])
            or zw < float(op.seg_src_lo[seg, 2])
            or zw > float(op.seg_src_hi[seg, 2])
        ):
            continue
        sv = _unpack_hex_verts(op.src_q, int(op.seg_st0[seg]))
        for i0, i1, i2, i3 in segment_tet_indices(int(op.seg_par[seg])):
            if _solve_tet_barycentric(p, sv[i0], sv[i1], sv[i2], sv[i3]) is not None:
                return True
    return False


def eval_ribbon_src_cut_frac_box(
    op: V5RibbonBlockOp,
    xw: float,
    yw: float,
    zw: float,
    hx: float,
    hy: float,
    hz: float,
    k_wrap: int,
    ply_kind: int,
) -> float:
    """Exact linear voxel volume fraction of vacated donor source material for ``(k, ply)``."""
    if op.n_segments == 0:
        return 0.0
    b_lo = (xw - 0.5 * hx, yw - 0.5 * hy, zw - 0.5 * hz)
    b_hi = (xw + 0.5 * hx, yw + 0.5 * hy, zw + 0.5 * hz)
    cands = _grid_candidates_aabb(op.src_grid, b_lo, b_hi)
    if not cands:
        return 0.0
    vol_sum = 0.0
    for seg in cands:
        sid = int(op.seg_strip[seg])
        if int(op.src_wrap[sid]) != k_wrap or int(op.ply_kind[sid]) != ply_kind:
            continue
        if (
            b_hi[0] <= float(op.seg_src_lo[seg, 0])
            or b_lo[0] >= float(op.seg_src_hi[seg, 0])
            or b_hi[1] <= float(op.seg_src_lo[seg, 1])
            or b_lo[1] >= float(op.seg_src_hi[seg, 1])
            or b_hi[2] <= float(op.seg_src_lo[seg, 2])
            or b_lo[2] >= float(op.seg_src_hi[seg, 2])
        ):
            continue
        sv = _unpack_hex_verts(op.src_q, int(op.seg_st0[seg]))
        for i0, i1, i2, i3 in segment_tet_indices(int(op.seg_par[seg])):
            v_clip, _ = clip_tet_aabb_volume_centroid(
                sv[i0], sv[i1], sv[i2], sv[i3], b_lo, b_hi
            )
            vol_sum += v_clip
    return min(1.0, vol_sum / max(hx * hy * hz, _EPS))


def eval_ribbon_dst_mu_and_frac_box(
    op: V5RibbonBlockOp,
    xw: float,
    yw: float,
    zw: float,
    hx: float,
    hy: float,
    hz: float,
    *,
    c_mu_scale: float,
) -> tuple[float, float]:
    """Exact mass-conserving linear voxel ``(mu_dst, paper_frac_dst)`` for destination ribbons."""
    if op.n_segments == 0:
        return 0.0, 0.0
    b_lo = (xw - 0.5 * hx, yw - 0.5 * hy, zw - 0.5 * hz)
    b_hi = (xw + 0.5 * hx, yw + 0.5 * hy, zw + 0.5 * hz)
    cands = _grid_candidates_aabb(op.dst_grid, b_lo, b_hi)
    if not cands:
        return 0.0, 0.0
    inv_vol = 1.0 / max(hx * hy * hz, _EPS)
    mu_acc = 0.0
    frac_acc = 0.0
    for seg in cands:
        if (
            b_hi[0] <= float(op.seg_dst_lo[seg, 0])
            or b_lo[0] >= float(op.seg_dst_hi[seg, 0])
            or b_hi[1] <= float(op.seg_dst_lo[seg, 1])
            or b_lo[1] >= float(op.seg_dst_hi[seg, 1])
            or b_hi[2] <= float(op.seg_dst_lo[seg, 2])
            or b_lo[2] >= float(op.seg_dst_hi[seg, 2])
        ):
            continue
        st0 = int(op.seg_st0[seg])
        par = int(op.seg_par[seg])
        sv = _unpack_hex_verts(op.src_q, st0)
        dv = _unpack_hex_verts(op.dst_q, st0)
        rho_seg = 0.5 * (float(op.rho_src[st0]) + float(op.rho_src[st0 + 1])) * c_mu_scale
        for i0, i1, i2, i3 in segment_tet_indices(par):
            v_clip, _ = clip_tet_aabb_volume_centroid(
                dv[i0], dv[i1], dv[i2], dv[i3], b_lo, b_hi
            )
            if v_clip <= _EPS:
                continue
            v6_dst = tet_signed_vol6(dv[i0], dv[i1], dv[i2], dv[i3])
            v6_src = tet_signed_vol6(sv[i0], sv[i1], sv[i2], sv[i3])
            if v6_dst <= _EPS or v6_src <= _EPS:
                continue
            f_i = v_clip * inv_vol
            rho_dst = rho_seg * (v6_src / v6_dst)
            mu_acc += f_i * rho_dst
            frac_acc += f_i
    return mu_acc, min(1.0, frac_acc)


def eval_ribbon_dst_has_overlap_pt(
    op: V5RibbonBlockOp, xw: float, yw: float, zw: float, pad_um: float
) -> bool:
    """Return True if ``(xw, yw, zw)`` lies within ``pad_um`` of any destination ribbon segment."""
    if op.n_segments == 0:
        return False
    b_lo = (xw - pad_um, yw - pad_um, zw - pad_um)
    b_hi = (xw + pad_um, yw + pad_um, zw + pad_um)
    for seg in _grid_candidates_aabb(op.dst_grid, b_lo, b_hi):
        if (
            b_hi[0] > float(op.seg_dst_lo[seg, 0])
            and b_lo[0] < float(op.seg_dst_hi[seg, 0])
            and b_hi[1] > float(op.seg_dst_lo[seg, 1])
            and b_lo[1] < float(op.seg_dst_hi[seg, 1])
            and b_hi[2] > float(op.seg_dst_lo[seg, 2])
            and b_lo[2] < float(op.seg_dst_hi[seg, 2])
        ):
            return True
    return False


# === Collision & serialization ===


def _separated_by_plane(t1: _Tet4, t2: _Tet4, n: _Vec3) -> bool:
    n2 = _dot3(n, n)
    if n2 <= 1.0e-20:
        return False
    p1 = [_dot3(v, n) for v in t1]
    p2 = [_dot3(v, n) for v in t2]
    return (max(p1) <= min(p2) + _CLIP_EPS) or (max(p2) <= min(p1) + _CLIP_EPS)


def _tets_separated_by_faces(t1: _Tet4, t2: _Tet4) -> bool:
    face_idx = ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))
    for t in (t1, t2):
        for i0, i1, i2 in face_idx:
            if _separated_by_plane(t1, t2, _cross3(_sub3(t[i1], t[i0]), _sub3(t[i2], t[i0]))):
                return True
    return False


def _tets_separated_by_edges(t1: _Tet4, t2: _Tet4) -> bool:
    edge_idx = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    for e1a, e1b in edge_idx:
        d1 = _sub3(t1[e1b], t1[e1a])
        for e2a, e2b in edge_idx:
            if _separated_by_plane(t1, t2, _cross3(d1, _sub3(t2[e2b], t2[e2a]))):
                return True
    return False


def tets_strictly_intersect(t1: _Tet4, t2: _Tet4) -> bool:
    """Exact separating-axis test: True iff open interiors of ``t1`` and ``t2`` intersect.

    Examples:
        >>> a = ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0))
        >>> b = ((2.0, 0.0, 0.0), (4.0, 0.0, 0.0), (2.0, 2.0, 0.0), (2.0, 0.0, 2.0))
        >>> tets_strictly_intersect(a, b)
        False
        >>> c = ((0.2, 0.2, 0.2), (1.2, 0.2, 0.2), (0.2, 1.2, 0.2), (0.2, 0.2, 1.2))
        >>> tets_strictly_intersect(a, c)
        True
    """
    for ax in range(3):
        if (
            max(v[ax] for v in t1) <= min(v[ax] for v in t2) + _CLIP_EPS
            or max(v[ax] for v in t2) <= min(v[ax] for v in t1) + _CLIP_EPS
        ):
            return False
    return not (_tets_separated_by_faces(t1, t2) or _tets_separated_by_edges(t1, t2))


_RibArr = NDArray[np.int32] | NDArray[np.int16] | NDArray[np.int8] | NDArray[np.float32]


def v5_ribbons_to_arrays(op: V5RibbonBlockOp) -> dict[str, _RibArr]:
    """Serialize ``V5RibbonBlockOp`` compactly for ``KOBSCROLL04`` npz persistence."""
    return {
        "v5_r_off": op.station_off,
        "v5_r_cnt": op.station_cnt,
        "v5_r_wrp": op.src_wrap,
        "v5_r_ply": op.ply_kind,
        "v5_r_det": op.detached,
        "v5_r_reg": op.region,
        "v5_r_sq": op.src_q,
        "v5_r_dq": op.dst_q,
        "v5_r_rho": op.rho_src,
    }


def v5_ribbons_from_npz(zf: np.lib.npyio.NpzFile) -> V5RibbonBlockOp:
    """Reconstruct ``V5RibbonBlockOp`` losslessly from ``KOBSCROLL04`` npz."""
    if "v5_r_off" not in zf.files:
        return empty_v5_ribbons()
    return assemble_v5_ribbon_block(
        station_off=np.asarray(zf["v5_r_off"], dtype=np.int32),
        station_cnt=np.asarray(zf["v5_r_cnt"], dtype=np.int32),
        src_wrap=np.asarray(zf["v5_r_wrp"], dtype=np.int16),
        ply_kind=np.asarray(zf["v5_r_ply"], dtype=np.int8),
        detached=np.asarray(zf["v5_r_det"], dtype=np.int8),
        region=np.asarray(zf["v5_r_reg"], dtype=np.int8),
        src_q=np.asarray(zf["v5_r_sq"], dtype=np.int32),
        dst_q=np.asarray(zf["v5_r_dq"], dtype=np.int32),
        rho_src=np.asarray(zf["v5_r_rho"], dtype=np.float32),
    )
