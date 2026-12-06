"""Causal whole-scroll V5s builders for crinkly donor-backed 3D tetrahedral ribbons.

Constructs certified, collision-free, mass-conserving ``V5RibbonBlockOp`` collections
directly from the solved bulk scroll geometry across three physical damage regimes:
- Region A (``PHerc0814`` interior): multi-strand clusters of crinkly hooks, S-turns,
  lengthwise split-ply tendrils, and detached flakes peeling off the core cleft rim and
  wide splayed inter-sheet pockets across the full active axial span.
- Region B (``PHerc0814`` exterior): billowing multi-layered curling outer fringes
  (``0.75-1.95 mm`` = ``10-26 L3 px`` reach) and detached exterior flakes along exposed
  lips and recesses across 100% of active Z.
- Region C (``PHerc0009B`` fissures): independent opposing-bank ragged projecting ledges
  and bank-curled splinters along every stepped fissure corridor.

Every accepted ribbon is snapped to ``2^-10 um`` before certification, verified for
strictly positive tetrahedral volumes on both source and destination, certified in open
void against retained bulk sheets, and verified SAT-disjoint against itself and all
previously accepted ribbons.

File map:
- Constants & accumulator: budgets, strip shape enums, and incremental SAT spatial grid.
- Vectorized geometry helpers: batch donor-ply snap, crinkly paths, and open-air checks.
- Region builders: 0814 interior clefts/pockets, 0814 exterior fringes, 0009B fissures.
- Public factory: ``build_v5_ribbons_causal(kin_cz, rng)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.scroll.kinematics import (
    ScrollKinematics,
    forward_map_xyz,
)
from vesuvius_ct_synth.scroll.spec import MorphologyFamily, PlyKind
from vesuvius_ct_synth.scroll.v3_buckling import eval_fbm_2d_6oct_scalar
from vesuvius_ct_synth.scroll.v5_ribbons import (
    RIBBON_COORD_SCALE,
    RIBBON_INV_SCALE,
    RIBBON_REGION_EXTERIOR,
    RIBBON_REGION_FISSURE,
    RIBBON_REGION_INTERIOR,
    V5RibbonBlockOp,
    assemble_v5_ribbon_block,
    empty_v5_ribbons,
    hex_tets_positive,
    segment_tet_indices,
    tets_strictly_intersect,
)
from vesuvius_ct_synth.stateless_fields import FieldChannel

if TYPE_CHECKING:
    from vesuvius_ct_synth.scan.native_render import NativeRibbonProber

# === Constants & accumulator ===

_TWO_PI: Final[float] = 2.0 * math.pi
_EPS: Final[float] = 1.0e-12
_MAX_RIBBON_STRIPS: Final[int] = 1_350
_MAX_RIBBON_STATIONS: Final[int] = 19_500
_ACC_CELL_UM: Final[float] = 600.0
_MIN_TET_VOL6: Final[float] = 50.0

_Vec3 = tuple[float, float, float]
_Tet4 = tuple[_Vec3, _Vec3, _Vec3, _Vec3]

_ST_INTACT: Final[int] = 1
_ST_INT_AIR: Final[int] = 2
_ST_EXT_AIR: Final[int] = 4
_ST_FIS_AIR: Final[int] = 8
_ST_RECTO: Final[int] = 16


class _StripShape(IntEnum):
    """Macro trajectory archetype modulated by sharp piecewise micro-crinkles."""

    HOOK = 0
    S_TURN = 1
    SLACK_SPAN = 2
    OUTER_LOOP = 3
    FISSURE_LEDGE = 4


@dataclass(slots=True)
class _RibbonCandidate:
    """One quantized strip ready for volume, open-air, and SAT collision certification."""

    src_wrap: int
    ply_kind: int
    detached: int
    region: int
    src_q: NDArray[np.int32]  # (n_st, 4, 3)
    dst_q: NDArray[np.int32]  # (n_st, 4, 3)
    rho_src: NDArray[np.float32]  # (n_st,)


@dataclass(slots=True)
class _SegRecord:
    """Cached unpacked destination AABB and 5 tets for incremental SAT collision checks."""

    strip_id: int
    lo: _Vec3
    hi: _Vec3
    tets: tuple[_Tet4, ...]


def _new_int_list() -> list[int]:
    return []


def _new_i32_chunks() -> list[NDArray[np.int32]]:
    return []


def _new_f32_chunks() -> list[NDArray[np.float32]]:
    return []


def _new_seg_list() -> list[_SegRecord]:
    return []


def _new_grid_dict() -> dict[tuple[int, int, int], list[int]]:
    return {}


@dataclass(slots=True)
class _RibbonAccumulator:
    """Incremental collision-certified ribbon collector with a 600 um spatial hash."""

    station_offs: list[int] = field(default_factory=_new_int_list)
    station_cnts: list[int] = field(default_factory=_new_int_list)
    src_wraps: list[int] = field(default_factory=_new_int_list)
    ply_kinds: list[int] = field(default_factory=_new_int_list)
    detacheds: list[int] = field(default_factory=_new_int_list)
    regions: list[int] = field(default_factory=_new_int_list)
    src_q_chunks: list[NDArray[np.int32]] = field(default_factory=_new_i32_chunks)
    dst_q_chunks: list[NDArray[np.int32]] = field(default_factory=_new_i32_chunks)
    rho_chunks: list[NDArray[np.float32]] = field(default_factory=_new_f32_chunks)
    n_stations: int = 0
    seg_records: list[_SegRecord] = field(default_factory=_new_seg_list)
    grid: dict[tuple[int, int, int], list[int]] = field(default_factory=_new_grid_dict)

    def has_budget(self, need_stations: int) -> bool:
        return (
            len(self.station_offs) < _MAX_RIBBON_STRIPS
            and self.n_stations + need_stations <= _MAX_RIBBON_STATIONS
        )

    def _cell_range(self, lo: _Vec3, hi: _Vec3) -> tuple[int, int, int, int, int, int]:
        inv = 1.0 / _ACC_CELL_UM
        return (
            int(math.floor(lo[0] * inv)),
            int(math.floor(hi[0] * inv)),
            int(math.floor(lo[1] * inv)),
            int(math.floor(hi[1] * inv)),
            int(math.floor(lo[2] * inv)),
            int(math.floor(hi[2] * inv)),
        )

    def _query_nearby_segs(self, lo: _Vec3, hi: _Vec3) -> set[int]:
        x0, x1, y0, y1, z0, z1 = self._cell_range(lo, hi)
        found: set[int] = set()
        for iz in range(z0, z1 + 1):
            for iy in range(y0, y1 + 1):
                for ix in range(x0, x1 + 1):
                    bucket = self.grid.get((ix, iy, iz))
                    if bucket is not None:
                        found.update(bucket)
        return found

    def seg_collides_existing(self, lo: _Vec3, hi: _Vec3, tets: tuple[_Tet4, ...]) -> bool:
        for sid in self._query_nearby_segs(lo, hi):
            rec = self.seg_records[sid]
            if (
                hi[0] <= rec.lo[0]
                or lo[0] >= rec.hi[0]
                or hi[1] <= rec.lo[1]
                or lo[1] >= rec.hi[1]
                or hi[2] <= rec.lo[2]
                or lo[2] >= rec.hi[2]
            ):
                continue
            for ta in tets:
                for tb in rec.tets:
                    if tets_strictly_intersect(ta, tb):
                        return True
        return False

    def _insert_seg(self, rec: _SegRecord) -> None:
        idx = len(self.seg_records)
        self.seg_records.append(rec)
        x0, x1, y0, y1, z0, z1 = self._cell_range(rec.lo, rec.hi)
        for iz in range(z0, z1 + 1):
            for iy in range(y0, y1 + 1):
                for ix in range(x0, x1 + 1):
                    self.grid.setdefault((ix, iy, iz), []).append(idx)

    def try_commit_prefix(
        self,
        cand: _RibbonCandidate,
        max_valid_st: int,
        min_stations: int,
    ) -> bool:
        """Certify longest valid collision-free prefix ``>= min_stations`` and commit it."""
        n_lim = min(max_valid_st, int(cand.dst_q.shape[0]))
        if n_lim < min_stations or not self.has_budget(min_stations):
            return False
        strip_id = len(self.station_offs)
        accepted_segs: list[_SegRecord] = []
        for seg_idx in range(n_lim - 1):
            par = seg_idx & 1
            sv = _unpack_q_hex(cand.src_q, seg_idx)
            dv = _unpack_q_hex(cand.dst_q, seg_idx)
            if not (
                hex_tets_positive(sv, par, _MIN_TET_VOL6)
                and hex_tets_positive(dv, par, _MIN_TET_VOL6)
            ):
                break
            lo, hi, tets = _seg_aabb_and_tets(dv, par)
            if _collides_own_prefix(accepted_segs, lo, hi, tets):
                break
            if self.seg_collides_existing(lo, hi, tets):
                break
            accepted_segs.append(_SegRecord(strip_id=strip_id, lo=lo, hi=hi, tets=tets))

        n_keep = len(accepted_segs) + 1
        if n_keep < min_stations or not self.has_budget(n_keep):
            return False
        self.station_offs.append(self.n_stations)
        self.station_cnts.append(n_keep)
        self.src_wraps.append(cand.src_wrap)
        self.ply_kinds.append(cand.ply_kind)
        self.detacheds.append(cand.detached)
        self.regions.append(cand.region)
        self.src_q_chunks.append(np.ascontiguousarray(cand.src_q[:n_keep], dtype=np.int32))
        self.dst_q_chunks.append(np.ascontiguousarray(cand.dst_q[:n_keep], dtype=np.int32))
        self.rho_chunks.append(np.ascontiguousarray(cand.rho_src[:n_keep], dtype=np.float32))
        self.n_stations += n_keep
        for rec in accepted_segs:
            self._insert_seg(rec)
        return True

    def finalize(self) -> V5RibbonBlockOp:
        if not self.station_offs:
            return empty_v5_ribbons()
        return assemble_v5_ribbon_block(
            station_off=np.asarray(self.station_offs, dtype=np.int32),
            station_cnt=np.asarray(self.station_cnts, dtype=np.int32),
            src_wrap=np.asarray(self.src_wraps, dtype=np.int16),
            ply_kind=np.asarray(self.ply_kinds, dtype=np.int8),
            detached=np.asarray(self.detacheds, dtype=np.int8),
            region=np.asarray(self.regions, dtype=np.int8),
            src_q=np.concatenate(self.src_q_chunks, axis=0),
            dst_q=np.concatenate(self.dst_q_chunks, axis=0),
            rho_src=np.concatenate(self.rho_chunks, axis=0),
        )


# === Vectorized geometry helpers ===


def _norm3(v: NDArray[np.float64]) -> NDArray[np.float64]:
    n = float(np.linalg.norm(v))
    return v / max(n, _EPS)


def _quantize_quads(quads: NDArray[np.float64]) -> NDArray[np.int32]:
    return np.rint(quads * RIBBON_COORD_SCALE).astype(np.int32)


def _unpack_q_hex(q_arr: NDArray[np.int32], seg_idx: int) -> tuple[_Vec3, ...]:
    s0 = q_arr[seg_idx].astype(np.float64) * RIBBON_INV_SCALE
    s1 = q_arr[seg_idx + 1].astype(np.float64) * RIBBON_INV_SCALE
    return (
        (float(s0[0, 0]), float(s0[0, 1]), float(s0[0, 2])),
        (float(s0[1, 0]), float(s0[1, 1]), float(s0[1, 2])),
        (float(s0[2, 0]), float(s0[2, 1]), float(s0[2, 2])),
        (float(s0[3, 0]), float(s0[3, 1]), float(s0[3, 2])),
        (float(s1[0, 0]), float(s1[0, 1]), float(s1[0, 2])),
        (float(s1[1, 0]), float(s1[1, 1]), float(s1[1, 2])),
        (float(s1[2, 0]), float(s1[2, 1]), float(s1[2, 2])),
        (float(s1[3, 0]), float(s1[3, 1]), float(s1[3, 2])),
    )


def _seg_aabb_and_tets(
    dv: tuple[_Vec3, ...], par: int
) -> tuple[_Vec3, _Vec3, tuple[_Tet4, ...]]:
    lo = (
        min(v[0] for v in dv),
        min(v[1] for v in dv),
        min(v[2] for v in dv),
    )
    hi = (
        max(v[0] for v in dv),
        max(v[1] for v in dv),
        max(v[2] for v in dv),
    )
    tets = tuple((dv[i0], dv[i1], dv[i2], dv[i3]) for i0, i1, i2, i3 in segment_tet_indices(par))
    return lo, hi, tets


def _collides_own_prefix(
    accepted: list[_SegRecord], lo: _Vec3, hi: _Vec3, tets: tuple[_Tet4, ...]
) -> bool:
    """Check non-adjacent self-intersection against segments ``0 .. len-2`` of the same strip."""
    for prev in accepted[:-1]:
        if (
            hi[0] <= prev.lo[0]
            or lo[0] >= prev.hi[0]
            or hi[1] <= prev.lo[1]
            or lo[1] >= prev.hi[1]
            or hi[2] <= prev.lo[2]
            or lo[2] >= prev.hi[2]
        ):
            continue
        for ta in tets:
            for tb in prev.tets:
                if tets_strictly_intersect(ta, tb):
                    return True
    return False


def _sample_crinkly_path_profile(
    shape: _StripShape, n_st: int, rng: np.random.Generator
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Generate piecewise-kinked crinkly ``(angles_rad, ds_mult, z_drift_um)`` along a strip."""
    s = np.linspace(0.0, 1.0, n_st)
    if shape is _StripShape.HOOK:
        turn = float(rng.uniform(1.65, 3.25))
        base = float(rng.uniform(0.18, 0.55)) + turn * (s ** float(rng.uniform(1.05, 1.55)))
    elif shape is _StripShape.S_TURN:
        a1 = float(rng.uniform(0.75, 1.35))
        base = float(rng.uniform(0.25, 0.65)) + a1 * np.sin(
            float(rng.uniform(1.35, 1.95)) * math.pi * s
        )
    elif shape is _StripShape.OUTER_LOOP:
        turn = float(rng.uniform(1.85, 3.45)) * float(rng.choice([-1.0, 1.0]))
        base = float(rng.uniform(0.20, 0.72)) + turn * (s ** float(rng.uniform(0.95, 1.45)))
    elif shape is _StripShape.SLACK_SPAN:
        base = float(rng.uniform(0.08, 0.30)) + float(rng.uniform(-0.42, 0.55)) * s
    elif shape is _StripShape.FISSURE_LEDGE:
        base = float(rng.uniform(0.24, 0.52)) * np.sin(math.pi * s)
    else:
        base = float(rng.uniform(0.15, 0.62)) + float(rng.uniform(-0.85, 1.05)) * s

    # Overlay sharp irregular papyrus micro-crinkles (sudden 28-68 deg angular kinks)
    crink = np.zeros(n_st, dtype=np.float64)
    kink_amp = 0.26 if shape is _StripShape.FISSURE_LEDGE else float(rng.uniform(0.52, 0.98))
    acc = 0.0
    next_kink = 1
    for j in range(1, n_st):
        if j >= next_kink:
            acc = 0.28 * acc + float(rng.choice([-1.0, 1.0])) * float(
                rng.uniform(0.50 * kink_amp, kink_amp)
            )
            next_kink = j + int(rng.integers(1, 3))
        crink[j] = acc
    angles = base + crink

    ds_mult = rng.uniform(0.66, 1.38, size=n_st)
    z_amp = 45.0 if shape is _StripShape.FISSURE_LEDGE else float(rng.uniform(85.0, 260.0))
    z_steps = rng.normal(0.0, 0.35 * z_amp / max(math.sqrt(float(n_st)), 1.0), size=n_st)
    z_steps[0] = 0.0
    z_drift = np.cumsum(z_steps) + float(rng.choice([-1.0, 1.0])) * z_amp * np.sin(
        float(rng.uniform(0.8, 1.7)) * math.pi * s
    )
    return angles, ds_mult, z_drift


def _sample_crinkly_thickness_profile(
    ht_base: float, n_st: int, rng: np.random.Generator
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return wildly varying ``(ht_dst, ht_src_ratio, rho_mod)`` with gossamer pinches & swells."""
    s = np.linspace(0.0, 1.0, n_st)
    ph1 = float(rng.uniform(0.0, _TWO_PI))
    ph2 = float(rng.uniform(0.0, _TWO_PI))
    f1 = float(rng.uniform(1.6, 3.6))
    f2 = float(rng.uniform(3.6, 6.8))
    wave = 0.56 * np.sin(f1 * math.pi * s + ph1) + 0.34 * np.cos(f2 * math.pi * s + ph2)
    taper = 1.0 - float(rng.uniform(0.20, 0.48)) * (s ** 1.30)
    ht_dst = np.clip(ht_base * taper * np.exp(wave), 8.0, 48.0)
    # Near-1:1 source thickness ratio so mass-conserved rho_dst stays full realistic papyrus density
    ht_src_ratio = np.clip(1.04 - 0.12 * s + 0.10 * np.sin(2.5 * math.pi * s + ph1), 0.85, 1.22)
    rho_mod = np.clip(1.0 + 0.18 * np.sin(f2 * math.pi * s + ph2), 0.82, 1.22)
    return ht_dst, ht_src_ratio, rho_mod


def _batch_snap_donor_edges(
    kin: ScrollKinematics,
    prober: NativeRibbonProber,
    *,
    k_wrap: int,
    ply_kind: int,
    phis: NDArray[np.float64],
    zs: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Batch-snap ``(phis, zs)`` onto exact wrap ``k_wrap`` recto/verso center via C99 prober."""
    q_arr = float(k_wrap) + phis / _TWO_PI
    rq, _ = kin.spiral.r_of_q(q_arr)
    xw, yw, zw = forward_map_xyz(kin, rq, phis, zs)
    pts = np.stack([xw, yw, zw], axis=1)
    n_pts = pts.shape[0]
    n_xyz = np.zeros((n_pts, 3), dtype=np.float64)
    t_ply = np.full(n_pts, 32.0, dtype=np.float64)
    mu_arr = np.ones(n_pts, dtype=np.float64)

    for _ in range(3):
        _, k_own, vals, glam = prober.probe(pts[:, 0], pts[:, 1], pts[:, 2])
        n_xyz = vals[:, 13:16]
        t_ply = vals[:, 8]
        mu_arr = vals[:, 12]
        wrong_k = k_own != k_wrap
        if bool(np.any(wrong_k)):
            gl = glam[wrong_k]
            gn2 = np.maximum(np.sum(gl * gl, axis=1), _EPS)
            step = ((float(k_wrap) - vals[wrong_k, 0]) / gn2)[:, None] * gl
            pts[wrong_k] += step
        right_k = ~wrong_k
        if bool(np.any(right_k)):
            tp_r = vals[right_k, 8]
            wd_r = vals[right_k, 11]
            alo_r = vals[right_k, 10]
            target_s = (
                alo_r + 0.5 * tp_r
                if ply_kind == int(PlyKind.RECTO_PLY)
                else alo_r + tp_r + wd_r + 0.5 * tp_r
            )
            shift = target_s - vals[right_k, 9]
            pts[right_k] += shift[:, None] * n_xyz[right_k]
    return pts, n_xyz, t_ply, mu_arr


def _build_donor_src_quads(
    kin: ScrollKinematics,
    prober: NativeRibbonProber,
    *,
    k_wrap: int,
    ply_kind: int,
    phi0: float,
    z0: float,
    ds_steps: NDArray[np.float64],
    half_z_src: NDArray[np.float64],
    ht_src_target: NDArray[np.float64],
    rho_mod: NDArray[np.float64],
    dir_sign: float,
    full_sheet: bool = False,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float32],
    NDArray[np.float64],
]:
    """Sample a curved 3D donor source strip hugging wrap ``k_wrap`` with exact arc-length match."""
    n_st = int(ds_steps.size)
    # Measure true local world arc-length speed |dP/dphi| so src & dst have 1:1 segment lengths!
    dphi_probe = 0.015 * dir_sign
    q_p = np.array([float(k_wrap) + phi0 / _TWO_PI, float(k_wrap) + (phi0 + dphi_probe) / _TWO_PI])
    rq_p, _ = kin.spiral.r_of_q(q_p)
    xp, yp, zp = forward_map_xyz(
        kin, rq_p, np.array([phi0, phi0 + dphi_probe]), np.array([z0, z0])
    )
    dx_p, dy_p, dz_p = float(xp[1] - xp[0]), float(yp[1] - yp[0]), float(zp[1] - zp[0])
    ds_dphi = math.sqrt(dx_p * dx_p + dy_p * dy_p + dz_p * dz_p) / abs(dphi_probe)
    r_safe = max(ds_dphi, 700.0)
    s_cum = np.zeros(n_st, dtype=np.float64)
    s_cum[1:] = np.cumsum(ds_steps[:-1])
    phis = phi0 + dir_sign * (s_cum / r_safe)

    phis_both = np.concatenate([phis, phis])
    zs_both = np.concatenate([z0 - half_z_src, z0 + half_z_src])
    pts_b, n_b, tp_b, mu_b = _batch_snap_donor_edges(
        kin, prober, k_wrap=k_wrap, ply_kind=ply_kind, phis=phis_both, zs=zs_both
    )
    p_lo, p_hi = pts_b[:n_st], pts_b[n_st:]
    n_lo, n_hi = n_b[:n_st], n_b[n_st:]
    ply_cap = 0.92 if full_sheet else 0.48
    ht_lo = np.minimum(ht_src_target, ply_cap * tp_b[:n_st])
    ht_hi = np.minimum(ht_src_target, ply_cap * tp_b[n_st:])
    ht_src_eff = 0.5 * (ht_lo + ht_hi)

    orient_n = (
        1.0
        if float(np.dot(np.cross(p_hi[0] - p_lo[0], n_lo[0]), p_lo[1] - p_lo[0])) > 0.0
        else -1.0
    )
    quads = np.zeros((n_st, 4, 3), dtype=np.float64)
    quads[:, 0] = p_lo - (orient_n * ht_lo)[:, None] * n_lo
    quads[:, 1] = p_hi - (orient_n * ht_hi)[:, None] * n_hi
    quads[:, 2] = p_hi + (orient_n * ht_hi)[:, None] * n_hi
    quads[:, 3] = p_lo + (orient_n * ht_lo)[:, None] * n_lo

    centers = 0.5 * (p_lo + p_hi)
    tangents = np.zeros((n_st, 3), dtype=np.float64)
    for j in range(n_st):
        j0 = max(0, j - 1)
        j1 = min(n_st - 1, j + 1)
        tangents[j] = _norm3(centers[j1] - centers[j0])
    normals = np.array([_norm3(n_lo[j] + n_hi[j]) for j in range(n_st)], dtype=np.float64)
    rho_src = (0.5 * (mu_b[:n_st] + mu_b[n_st:]) * rho_mod).astype(np.float32)
    return quads, centers, tangents, normals, rho_src, ht_src_eff


def _build_crinkly_dst_quads(
    *,
    root_center: NDArray[np.float64],
    t0: NDArray[np.float64],
    v_into_void: NDArray[np.float64],
    z_axis: NDArray[np.float64],
    ds_steps: NDArray[np.float64],
    angles_rad: NDArray[np.float64],
    z_drift_um: NDArray[np.float64],
    half_z_dst: NDArray[np.float64],
    ht_dst: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Build twist-free crinkly destination hex quads with constant binormal axis ``z_hat``."""
    n_st = int(ds_steps.size)
    t_hat = _norm3(t0)
    v_hat = _norm3(v_into_void - float(np.dot(v_into_void, t_hat)) * t_hat)
    z_hat = _norm3(np.cross(t_hat, v_hat))
    if float(np.dot(z_hat, z_axis)) < 0.0:
        z_hat = -z_hat

    pts = np.zeros((n_st, 3), dtype=np.float64)
    pts[0] = root_center
    for j in range(1, n_st):
        ang = 0.5 * (float(angles_rad[j - 1]) + float(angles_rad[j]))
        dir_j = math.cos(ang) * t_hat + math.sin(ang) * v_hat
        dz = float(z_drift_um[j] - z_drift_um[j - 1])
        pts[j] = pts[j - 1] + float(ds_steps[j - 1]) * dir_j + dz * z_hat

    quads = np.zeros((n_st, 4, 3), dtype=np.float64)
    for j in range(n_st):
        ang_j = float(angles_rad[j])
        t_pl = math.cos(ang_j) * t_hat + math.sin(ang_j) * v_hat
        ej_n = _norm3(np.cross(t_pl, z_hat))
        if float(np.dot(np.cross(z_hat, ej_n), t_pl)) < 0.0:
            ej_n = -ej_n
        hw = float(half_z_dst[j])
        ht = float(ht_dst[j])
        c = pts[j]
        quads[j, 0] = c - hw * z_hat - ht * ej_n
        quads[j, 1] = c + hw * z_hat - ht * ej_n
        quads[j, 2] = c + hw * z_hat + ht * ej_n
        quads[j, 3] = c - hw * z_hat + ht * ej_n
    return quads


def _max_open_air_prefix(
    kin: ScrollKinematics,
    prober: NativeRibbonProber,
    dst_quads: NDArray[np.float64],
    *,
    region: int,
    detached: bool,
) -> int:
    """Return longest prefix of ``dst_quads`` whose stations lie strictly inside open air."""
    n_st = int(dst_quads.shape[0])
    c_mid = np.mean(dst_quads, axis=1)
    e_lo = 0.35 * c_mid + 0.65 * (0.5 * (dst_quads[:, 0] + dst_quads[:, 3]))
    e_hi = 0.35 * c_mid + 0.65 * (0.5 * (dst_quads[:, 1] + dst_quads[:, 2]))
    pts = np.concatenate([c_mid, e_lo, e_hi], axis=0)
    state, _, _, _ = prober.probe(pts[:, 0], pts[:, 1], pts[:, 2])

    rec = kin.recipe
    z_ok = (pts[:, 2] >= rec.active_z_lo_um + 1800.0) & (pts[:, 2] <= rec.active_z_hi_um - 1800.0)
    if region == RIBBON_REGION_INTERIOR:
        bit = _ST_INT_AIR
    elif region == RIBBON_REGION_EXTERIOR:
        bit = _ST_EXT_AIR
    else:
        bit = _ST_FIS_AIR
    ok_all = z_ok & ((state & bit) != 0) & ((state & _ST_INTACT) == 0)
    st_ok = ok_all[:n_st] & ok_all[n_st : 2 * n_st] & ok_all[2 * n_st :]
    start_j = 0 if detached else 2
    for j in range(start_j, n_st):
        if not bool(st_ok[j]):
            return j
    return n_st


def _attempt_ribbon_at_site(
    kin: ScrollKinematics,
    prober: NativeRibbonProber,
    acc: _RibbonAccumulator,
    *,
    k_wrap: int,
    ply_kind: int,
    phi0: float,
    z0: float,
    v_into_void: NDArray[np.float64],
    shape: _StripShape,
    region: int,
    detached: bool,
    n_st: int,
    ds_base: float,
    half_z_base: float,
    ht_base: float,
    root_push_um: float,
    dir_sign: float,
    min_stations: int,
    rng: np.random.Generator,
    full_sheet: bool = False,
) -> bool:
    """Construct, open-air-trim, and SAT-certify one crinkly donor-backed ribbon."""
    if not acc.has_budget(min_stations):
        return False
    angles, ds_mult, z_drift = _sample_crinkly_path_profile(shape, n_st, rng)
    ds_steps = ds_base * ds_mult
    ht_dst, ht_src_ratio, rho_mod = _sample_crinkly_thickness_profile(ht_base, n_st, rng)
    s = np.linspace(0.0, 1.0, n_st)
    hz_taper = 1.0 - float(rng.uniform(0.16, 0.40)) * s
    half_z_dst = np.maximum(110.0, half_z_base * hz_taper)
    # Preserve exact 1:1 axial strip height between donor and destination (zero Z dilution!)
    half_z_src = half_z_dst.copy()

    src_q_f, src_c, src_t, _, rho_src, ht_src_eff = _build_donor_src_quads(
        kin,
        prober,
        k_wrap=k_wrap,
        ply_kind=ply_kind,
        phi0=phi0,
        z0=z0,
        ds_steps=ds_steps,
        half_z_src=half_z_src,
        ht_src_target=ht_dst * ht_src_ratio,
        rho_mod=rho_mod,
        dir_sign=dir_sign,
        full_sheet=full_sheet,
    )
    # Keep dst thickness tied cleanly to available donor mass (no 4x ghost dilution!)
    ht_dst_eff = np.clip(ht_dst, 0.58 * ht_src_eff, 1.32 * ht_src_eff)
    # Attached ribbons share their donor root face directly (zero floating root gap!)
    eff_push = root_push_um if detached else 0.0
    root_ctr = src_c[0] + eff_push * _norm3(v_into_void)
    # Slight organic 3D tilt (6-16 deg) so ribbons never slice as vertical ruler sticks in XZ/YZ
    tx_z = float(rng.uniform(-0.24, 0.24))
    ty_z = float(rng.uniform(-0.24, 0.24))
    z_ax_tilt = _norm3(np.array([tx_z, ty_z, 1.0], dtype=np.float64))
    dst_q_f = _build_crinkly_dst_quads(
        root_center=root_ctr,
        t0=src_t[0],
        v_into_void=v_into_void,
        z_axis=z_ax_tilt,
        ds_steps=ds_steps,
        angles_rad=angles,
        z_drift_um=z_drift,
        half_z_dst=half_z_dst,
        ht_dst=ht_dst_eff,
    )
    n_air = _max_open_air_prefix(kin, prober, dst_q_f, region=region, detached=detached)
    if n_air < min_stations:
        return False
    cand = _RibbonCandidate(
        src_wrap=k_wrap,
        ply_kind=ply_kind,
        detached=1 if detached else 0,
        region=region,
        src_q=_quantize_quads(src_q_f[:n_air]),
        dst_q=_quantize_quads(dst_q_f[:n_air]),
        rho_src=rho_src[:n_air],
    )
    return acc.try_commit_prefix(cand, n_air, min_stations)


# === Region builders ===


def _find_core_rim_wrap(
    kin: ScrollKinematics, r_core: float, phi: float
) -> int:
    """Return first intact wrap index strictly outside ``r_core`` at angle ``phi``."""
    rec = kin.recipe
    for k in range(rec.n_turns):
        q = float(k) + phi / _TWO_PI
        rq, _ = kin.spiral.r_of_q(np.array([q]))
        if float(rq[0]) > r_core + 210.0:
            return k
    return min(4, rec.n_turns - 1)


def _build_0814_core_cleft_ribbons(
    kin: ScrollKinematics,
    prober: NativeRibbonProber,
    acc: _RibbonAccumulator,
    rng: np.random.Generator,
) -> None:
    """Region A1: dense tangled nests of crinkly hooks, splits & flakes inside the core cleft."""
    rec = kin.recipe
    z_lo = rec.active_z_lo_um + 3_500.0
    z_hi = rec.active_z_hi_um - 3_500.0
    n_bands = 96
    z_bands = np.linspace(z_lo, z_hi, n_bands)
    r_probe = np.full(n_bands, max(100.0, 0.45 * rec.r_inner_um), dtype=np.float64)
    cx_b, cy_b, cz_b = forward_map_xyz(kin, r_probe, np.zeros(n_bands), z_bands)
    _, _, vals_b, _ = prober.probe(cx_b, cy_b, cz_b)
    shapes = (_StripShape.HOOK, _StripShape.S_TURN, _StripShape.SLACK_SPAN)

    for bi in range(n_bands):
        r_core = float(vals_b[bi, 4])
        if r_core < 350.0:
            continue
        cleft_ctr = np.array([float(cx_b[bi]), float(cy_b[bi]), float(cz_b[bi])], dtype=np.float64)
        n_rays = 8
        phi_base = float(rng.uniform(0.0, _TWO_PI))
        for ri in range(n_rays):
            step_r = (float(ri) + float(rng.uniform(-0.22, 0.22))) / float(n_rays)
            phi = (phi_base + _TWO_PI * step_r) % _TWO_PI
            k_rim = _find_core_rim_wrap(kin, r_core, phi)
            q_rim = float(k_rim) + phi / _TWO_PI
            rq, _ = kin.spiral.r_of_q(np.array([q_rim]))
            px, py, pz = forward_map_xyz(kin, rq, np.array([phi]), np.array([float(z_bands[bi])]))
            wall_pt = np.array([float(px[0]), float(py[0]), float(pz[0])], dtype=np.float64)
            v_in = _norm3(cleft_ctr - wall_pt)
            is_det = (ri % 4 == 3) and float(rng.uniform()) < 0.50
            shape = shapes[int(rng.integers(0, len(shapes)))]
            ply_k = int(PlyKind.RECTO_PLY if (ri & 1) == 0 else PlyKind.VERSO_PLY)
            d0 = float(rng.choice([-1.0, 1.0]))
            for d_try in (d0, -d0):
                ok = _attempt_ribbon_at_site(
                    kin,
                    prober,
                    acc,
                    k_wrap=k_rim + (1 if (ri % 3 == 2 and k_rim + 1 < rec.n_turns) else 0),
                    ply_kind=ply_k,
                    phi0=phi,
                    z0=float(z_bands[bi]) + float(rng.uniform(-420.0, 420.0)),
                    v_into_void=v_in,
                    shape=shape,
                    region=RIBBON_REGION_INTERIOR,
                    detached=is_det,
                    n_st=int(rng.integers(10, 16)) if is_det else int(rng.integers(11, 19)),
                    ds_base=float(rng.uniform(46.0, 76.0)),
                    half_z_base=float(rng.uniform(280.0, 580.0)),
                    ht_base=float(rng.uniform(16.0, 34.0)),
                    root_push_um=(
                        float(rng.uniform(240.0, 560.0))
                        if is_det
                        else float(rng.uniform(95.0, 210.0))
                    ),
                    dir_sign=d_try,
                    min_stations=6,
                    rng=rng,
                    full_sheet=(ri % 2 == 0),
                )
                if ok:
                    break


def _select_wide_pocket_sites(
    xw: NDArray[np.float64],
    yw: NDArray[np.float64],
    zw: NDArray[np.float64],
    w_air: NDArray[np.float64],
    cand_idx: NDArray[np.intp],
    *,
    max_sites: int,
    min_sep_um: float,
) -> list[int]:
    """Greedy NMS selection of well-separated wide interior pocket indices."""
    order = cand_idx[np.argsort(-w_air[cand_idx])]
    chosen: list[int] = []
    min_sep2 = min_sep_um * min_sep_um
    for idx in order:
        i = int(idx)
        px, py, pz = float(xw[i]), float(yw[i]), float(zw[i])
        if all(
            (px - float(xw[c])) ** 2 + (py - float(yw[c])) ** 2 + (pz - float(zw[c])) ** 2
            >= min_sep2
            for c in chosen
        ):
            chosen.append(i)
            if len(chosen) >= max_sites:
                break
    return chosen


def _build_0814_interior_pocket_ribbons(
    kin: ScrollKinematics,
    prober: NativeRibbonProber,
    acc: _RibbonAccumulator,
    rng: np.random.Generator,
) -> None:
    """Region A2: discover wide splayed inter-sheet pockets and peel independent split strands."""
    rec = kin.recipe
    n_probes = 6000
    r_p = rng.uniform(max(rec.r_inner_um * 1.3, 2100.0), 0.88 * rec.r_outer_um, size=n_probes)
    phi_p = rng.uniform(0.0, _TWO_PI, size=n_probes)
    z_p = rng.uniform(rec.active_z_lo_um + 3_500.0, rec.active_z_hi_um - 3_500.0, size=n_probes)
    xw, yw, zw = forward_map_xyz(kin, r_p, phi_p, z_p)
    state, k_own, vals, _ = prober.probe(xw, yw, zw)
    w_air = vals[:, 7] - 2.0 * vals[:, 8]
    cand_mask = (
        ((state & _ST_INT_AIR) != 0)
        & ((state & _ST_INTACT) == 0)
        & (w_air > 95.0)
        & (vals[:, 1] > vals[:, 4] + 250.0)
        & (vals[:, 0] < vals[:, 5] - 1.5)
    )
    cand_idx = np.nonzero(cand_mask)[0]
    if cand_idx.size == 0:
        return
    chosen = _select_wide_pocket_sites(
        xw, yw, zw, w_air, cand_idx, max_sites=280, min_sep_um=950.0
    )

    for ci in chosen:
        kw = max(2, min(rec.n_turns - 3, int(k_own[ci])))
        n_xyz = _norm3(vals[ci, 13:16])
        wa_i = float(w_air[ci])
        for branch in range(2):
            sgn = 1.0 if branch == 0 else -1.0
            k_donor = max(1, min(rec.n_turns - 2, kw + (0 if branch == 0 else 1)))
            ply_k = int(PlyKind.VERSO_PLY if branch == 0 else PlyKind.RECTO_PLY)
            sh = (
                _StripShape.HOOK
                if (wa_i > 175.0 and float(rng.uniform()) < 0.48)
                else (_StripShape.S_TURN if float(rng.uniform()) < 0.52 else _StripShape.SLACK_SPAN)
            )
            d0 = float(rng.choice([-1.0, 1.0]))
            for d_try in (d0, -d0):
                ok = _attempt_ribbon_at_site(
                    kin,
                    prober,
                    acc,
                    k_wrap=k_donor,
                    ply_kind=ply_k,
                    phi0=float(vals[ci, 2]),
                    z0=float(vals[ci, 3]) + float(rng.uniform(-160.0, 160.0)),
                    v_into_void=sgn * n_xyz,
                    shape=sh,
                    region=RIBBON_REGION_INTERIOR,
                    detached=False,
                    n_st=int(rng.integers(9, 17)),
                    ds_base=float(rng.uniform(40.0, 68.0)),
                    half_z_base=float(rng.uniform(220.0, 460.0)),
                    ht_base=float(rng.uniform(14.0, 30.0)),
                    root_push_um=float(rng.uniform(0.28 * wa_i, 0.50 * wa_i)),
                    dir_sign=d_try,
                    min_stations=6,
                    rng=rng,
                    full_sheet=(branch == 0 and wa_i > 160.0),
                )
                if ok:
                    break


def _build_0814_exterior_fringe_ribbons(
    kin: ScrollKinematics,
    prober: NativeRibbonProber,
    acc: _RibbonAccumulator,
    rng: np.random.Generator,
) -> None:
    """Region B: billowing multi-ply exterior fringes (10-26 L3 px reach) & detached flakes."""
    rec = kin.recipe
    if not kin.v2.stripping.enabled:
        return
    z_lo = rec.active_z_lo_um + 2_200.0
    z_hi = rec.active_z_hi_um - 2_200.0
    n_bands = 104
    z_bands = np.linspace(z_lo, z_hi, n_bands)
    q_grid = kin.v2.stripping.q_strip_grid
    nz_g, nphi_g = q_grid.shape
    h_den = max(rec.lattice.height_um, 1.0)

    for bi in range(n_bands):
        z_b = float(z_bands[bi])
        iz = max(0, min(nz_g - 1, int((z_b / h_den) * float(nz_g - 1))))
        n_cl = int(rng.integers(4, 6))
        phi_seed = float(rng.uniform(0.0, _TWO_PI))
        for ci in range(n_cl):
            step_c = (float(ci) + float(rng.uniform(-0.22, 0.22))) / float(n_cl)
            phi_c = (phi_seed + _TWO_PI * step_c) % _TWO_PI
            ip = int(math.floor((phi_c / _TWO_PI) * float(nphi_g))) % nphi_g
            k_out = max(4, min(rec.n_turns - 2, int(math.floor(float(q_grid[iz, ip]))) - 1))
            rq, _ = kin.spiral.r_of_q(np.array([float(k_out) + phi_c / _TWO_PI]))
            px, py, pz = forward_map_xyz(kin, rq, np.array([phi_c]), np.array([z_b]))
            _, _, vals_o, _ = prober.probe(px, py, pz)
            if float(vals_o[0, 6]) > -600.0:
                continue
            v_out = _norm3(vals_o[0, 13:16])

            n_layers = int(rng.integers(2, 4))
            for li in range(n_layers):
                is_det = (li == n_layers - 1) and float(rng.uniform()) < 0.26
                k_lay = max(3, k_out - li)
                ply_k = int(PlyKind.VERSO_PLY if (li & 1) == 0 else PlyKind.RECTO_PLY)
                shape = (
                    _StripShape.OUTER_LOOP
                    if float(rng.uniform()) < 0.65
                    else _StripShape.S_TURN
                )
                _attempt_ribbon_at_site(
                    kin,
                    prober,
                    acc,
                    k_wrap=k_lay,
                    ply_kind=ply_k,
                    phi0=(phi_c + float(rng.uniform(-0.10, 0.10))) % _TWO_PI,
                    z0=z_b + float(rng.uniform(-520.0, 520.0)),
                    v_into_void=v_out,
                    shape=shape,
                    region=RIBBON_REGION_EXTERIOR,
                    detached=is_det,
                    n_st=int(rng.integers(9, 13)) if is_det else int(rng.integers(12, 18)),
                    ds_base=float(rng.uniform(62.0, 102.0)),
                    half_z_base=float(rng.uniform(280.0, 580.0)),
                    ht_base=float(rng.uniform(22.0, 42.0)),
                    root_push_um=(
                        float(rng.uniform(160.0, 480.0))
                        if is_det
                        else float(rng.uniform(65.0, 175.0))
                    ),
                    dir_sign=float(rng.choice([-1.0, 1.0])),
                    min_stations=6,
                    rng=rng,
                    full_sheet=True,
                )


def _eval_v5_fissure_surface_pt(
    kin: ScrollKinematics, c: int, xi_s: float, xi_e: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Return ``(center_pt, n_hat, s_hat, aperture_um)`` on V5 0009B stepped fissure ``c``."""
    cz = kin.v2.crack_zones
    as_c = float(cz.half_as_um[c])
    ae_c = float(cz.half_ae_um[c])
    amp_c = float(cz.fbm_amp_um[c])
    r_fbm, _, _ = eval_fbm_2d_6oct_scalar(
        kin.recipe.seed, FieldChannel.V3_CRACK_ZONE, 300 + c, xi_s, xi_e, amp_c
    )
    e2 = (1.0 - (xi_s / as_c) ** 2) * (1.0 - (xi_e / ae_c) ** 2)
    env = min(1.0, math.sqrt(max(0.0, e2)) * 2.2)
    step_s = 0.55 * amp_c * (
        math.tanh((xi_s - 0.18 * xi_e) / 420.0)
        - 0.65 * math.tanh((xi_s + 0.22 * xi_e - 1800.0) / 380.0)
    )
    w_mod = max(0.0, 0.18 + 1.15 * (0.5 + 0.5 * math.tanh(1.8 * r_fbm / max(amp_c, 1.0))))
    ap = float(cz.aperture_um[c]) * env * w_mod
    nv = cz.n_hat[c]
    sv = cz.s_hat[c]
    ev = cz.e_hat[c]
    pt = cz.origin_xyz[c] + xi_s * sv + xi_e * ev + (r_fbm + step_s) * nv
    return pt, nv, sv, ap


def _build_0009b_fissure_bank_ribbons(
    kin: ScrollKinematics,
    prober: NativeRibbonProber,
    acc: _RibbonAccumulator,
    rng: np.random.Generator,
) -> None:
    """Region C: independent opposing-bank ragged projecting ledges on every 0009B fissure."""
    cz = kin.v2.crack_zones
    nc = int(cz.aperture_um.size)
    if nc == 0:
        return
    rec = kin.recipe
    for c in range(nc):
        as_c = float(cz.half_as_um[c])
        ae_c = float(cz.half_ae_um[c])
        for bank_sgn in (-1.0, 1.0):
            for _ in range(28):
                xi_s = float(rng.uniform(-0.78 * as_c, 0.78 * as_c))
                xi_e = float(rng.uniform(-0.78 * ae_c, 0.78 * ae_c))
                f_pt, nv, _, ap = _eval_v5_fissure_surface_pt(kin, c, xi_s, xi_e)
                if ap < 95.0:
                    continue
                bank_pt = f_pt + bank_sgn * (0.5 * ap + 36.0) * nv
                st_b, k_b, val_b, _ = prober.probe(
                    np.array([bank_pt[0]]), np.array([bank_pt[1]]), np.array([bank_pt[2]])
                )
                if (int(st_b[0]) & _ST_INTACT) == 0:
                    continue
                k_d = int(k_b[0])
                if k_d < 1 or k_d >= rec.n_turns - 1:
                    continue
                ply_k = int(
                    PlyKind.RECTO_PLY if (int(st_b[0]) & _ST_RECTO) != 0 else PlyKind.VERSO_PLY
                )
                inward = -bank_sgn * nv
                _attempt_ribbon_at_site(
                    kin,
                    prober,
                    acc,
                    k_wrap=k_d,
                    ply_kind=ply_k,
                    phi0=float(val_b[0, 2]),
                    z0=float(val_b[0, 3]),
                    v_into_void=inward,
                    shape=_StripShape.FISSURE_LEDGE,
                    region=RIBBON_REGION_FISSURE,
                    detached=False,
                    n_st=int(rng.integers(7, 13)),
                    ds_base=float(rng.uniform(38.0, 62.0)),
                    half_z_base=float(rng.uniform(180.0, 420.0)),
                    ht_base=float(rng.uniform(13.0, min(22.0, 0.16 * ap))),
                    root_push_um=float(rng.uniform(0.16 * ap, 0.30 * ap)),
                    dir_sign=float(rng.choice([-1.0, 1.0])),
                    min_stations=5,
                    rng=rng,
                )


# === Public factory ===


def build_v5_ribbons_causal(
    kin_cz: ScrollKinematics,
    rng: np.random.Generator,
) -> V5RibbonBlockOp:
    """Build collision-certified donor-backed V5s 3D ribbons for ``0814`` or ``0009B``."""
    from vesuvius_ct_synth.scan.native_render import NativeRibbonProber

    acc = _RibbonAccumulator()
    prober = NativeRibbonProber(kin_cz)
    if kin_cz.recipe.family is MorphologyFamily.PANCAKE:
        _build_0009b_fissure_bank_ribbons(kin_cz, prober, acc, rng)
    else:
        _build_0814_core_cleft_ribbons(kin_cz, prober, acc, rng)
        _build_0814_interior_pocket_ribbons(kin_cz, prober, acc, rng)
        _build_0814_exterior_fringe_ribbons(kin_cz, prober, acc, rng)
    return acc.finalize()
