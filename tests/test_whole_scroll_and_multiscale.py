"""Property-based and contract tests for whole-scroll, multi-scale cubes, and unrolled surfaces."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from vesuvius_ct_synth.nd_ops import reduce_box_2x_u8
from vesuvius_ct_synth.presets import ScrollPreset
from vesuvius_ct_synth.scan.noise_tree import scanner_noise_box_u8_f64
from vesuvius_ct_synth.scan.scanner import scan_profile_for
from vesuvius_ct_synth.scroll.destruction import Dual3
from vesuvius_ct_synth.scroll.spec import GeometryVersion, MorphologyFamily
from vesuvius_ct_synth.scroll.v5_folds import (
    V5BendOp,
    V5GhssOp,
    V5PacketWarpOp,
    eval_v5_bends_forward_val,
    eval_v5_bends_inverse_dual,
    eval_v5_ghss_forward_val,
    eval_v5_ghss_inverse_dual,
    eval_v5_packet_warp_fwd_scalar,
    eval_v5_packet_warp_inv_scalar,
)
from vesuvius_ct_synth.sdk import (
    build_scroll,
    pick_intact_landmark,
    render_whole_scroll_slices,
    sample_cube,
    sample_unrolled_surface,
)


def _id_dual(x: float, y: float, z: float) -> tuple[Dual3, Dual3, Dual3]:
    gx = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    gy = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    gz = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    return (
        Dual3(np.array([x], dtype=np.float64), gx),
        Dual3(np.array([y], dtype=np.float64), gy),
        Dual3(np.array([z], dtype=np.float64), gz),
    )


@given(
    angle=st.floats(min_value=-1.5, max_value=1.5, allow_nan=False, allow_infinity=False),
    x=st.floats(min_value=-4000.0, max_value=4000.0, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=-4000.0, max_value=4000.0, allow_nan=False, allow_infinity=False),
    z=st.floats(min_value=-5000.0, max_value=5000.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_property_v5_bend_exact_inverse_and_unit_det(
    angle: float, x: float, y: float, z: float
) -> None:
    """Compact 3D Rodrigues bend is exactly invertible with unit Jacobian determinant."""
    op = V5BendOp(
        center_xyz=np.array([[100.0, -50.0, 200.0]], dtype=np.float64),
        axis_xyz=np.array([[0.6, 0.0, 0.8]], dtype=np.float64),
        angle_rad=np.array([angle], dtype=np.float64),
        r_in_um=np.array([1500.0], dtype=np.float64),
        r_out_um=np.array([6500.0], dtype=np.float64),
        l_in_um=np.array([1800.0], dtype=np.float64),
        l_out_um=np.array([7500.0], dtype=np.float64),
        aabb_lo=np.array([[-9000.0, -9000.0, -9000.0]], dtype=np.float64),
        aabb_hi=np.array([[9000.0, 9000.0, 9000.0]], dtype=np.float64),
    )
    xa, ya, za = np.array([x]), np.array([y]), np.array([z])
    fx, fy, fz = eval_v5_bends_forward_val(op, xa, ya, za)
    ix, iy, iz = eval_v5_bends_inverse_dual(op, *_id_dual(float(fx[0]), float(fy[0]), float(fz[0])))
    rt = math.sqrt(
        (float(ix.val[0]) - x) ** 2 + (float(iy.val[0]) - y) ** 2 + (float(iz.val[0]) - z) ** 2
    )
    det_j = float(np.linalg.det(np.stack([ix.grad[0], iy.grad[0], iz.grad[0]], axis=0)))
    assert rt <= 1.0e-10
    assert abs(det_j - 1.0) <= 1.0e-11


@given(
    kind=st.sampled_from([0, 1]),
    amp=st.floats(min_value=-1600.0, max_value=1600.0, allow_nan=False, allow_infinity=False),
    x=st.floats(min_value=-3000.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=-3000.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
    z=st.floats(min_value=-3000.0, max_value=3000.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20, deadline=None)
def test_property_v5_ghss_exact_inverse(
    kind: int, amp: float, x: float, y: float, z: float
) -> None:
    """Oblique harmonic fold train is globally invertible with strictly positive det J."""
    ls = max(3.85 * abs(amp), 3000.0)
    op = V5GhssOp(
        kind=np.array([kind], dtype=np.int32),
        salt_id=np.array([107], dtype=np.int32),
        center_xyz=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        a_xyz=np.array([[0.6, 0.0, 0.8]], dtype=np.float64),
        e1_xyz=np.array([[0.8, 0.0, -0.6]], dtype=np.float64),
        e2_xyz=np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
        amp_um=np.array([amp], dtype=np.float64),
        wl_um=np.array([2200.0], dtype=np.float64),
        w2_um=np.array([3800.0], dtype=np.float64),
        ls_um=np.array([ls], dtype=np.float64),
        b_ref=np.array([0.14], dtype=np.float64),
        aabb_lo=np.array([[-14000.0, -14000.0, -14000.0]], dtype=np.float64),
        aabb_hi=np.array([[14000.0, 14000.0, 14000.0]], dtype=np.float64),
    )
    xa, ya, za = np.array([x]), np.array([y]), np.array([z])
    fx, fy, fz = eval_v5_ghss_forward_val(op, 19, xa, ya, za)
    ix, iy, iz = eval_v5_ghss_inverse_dual(
        op, 19, *_id_dual(float(fx[0]), float(fy[0]), float(fz[0]))
    )
    rt = math.sqrt(
        (float(ix.val[0]) - x) ** 2 + (float(iy.val[0]) - y) ** 2 + (float(iz.val[0]) - z) ** 2
    )
    det_j = float(np.linalg.det(np.stack([ix.grad[0], iy.grad[0], iz.grad[0]], axis=0)))
    assert rt <= 1.0e-10
    assert det_j > 0.15


@given(
    kappa=st.floats(min_value=0.05, max_value=0.95, allow_nan=False, allow_infinity=False),
    phi=st.floats(min_value=-math.pi, max_value=math.pi, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=25, deadline=None)
def test_property_packet_warp_roundtrip(kappa: float, phi: float) -> None:
    """Radial packet compression warp inverts monotonically across azimuth."""
    pw = V5PacketWarpOp(
        enabled=True,
        delta0=2.0,
        amp0=0.34,
        cell_xy0=480.0,
        cell_z0=560.0,
        delta1=5.0,
        amp1=1.05,
        cell_xy1=1200.0,
        cell_z1=1500.0,
        calm_cell_xy=4000.0,
        calm_cell_z=5000.0,
        r_inner_um=400.0,
        r_outer_um=20000.0,
        n_turns=120,
    )
    lv, dk, _, _ = eval_v5_packet_warp_fwd_scalar(pw, 123, 25.0 + kappa, phi, 50000.0)
    k_back, _, _ = eval_v5_packet_warp_inv_scalar(pw, 123, lv, phi, 50000.0)
    assert abs(k_back - (25.0 + kappa)) <= 1.0e-10
    assert dk > 0.25


@given(
    seed=st.integers(min_value=1, max_value=10000),
    z0=st.integers(min_value=4, max_value=40),
    y0=st.integers(min_value=4, max_value=40),
    x0=st.integers(min_value=4, max_value=40),
)
@settings(max_examples=12, deadline=None)
def test_property_scanner_noise_overlap_and_pooling(
    seed: int, z0: int, y0: int, x0: int
) -> None:
    """V5 scanner noise is bit-identical on overlaps and exact under 2x2x2 box pooling."""
    prof = scan_profile_for(ScrollPreset.CYLINDER_9UM, is_v5=True)
    fine = scanner_noise_box_u8_f64(
        prof, seed, level=1, origin_zyx=(2 * z0, 2 * y0, 2 * x0), shape_zyx=(8, 8, 8)
    )
    coarse = scanner_noise_box_u8_f64(
        prof, seed, level=2, origin_zyx=(z0, y0, x0), shape_zyx=(4, 4, 4)
    )
    pooled = fine.reshape(4, 2, 4, 2, 4, 2).mean(axis=(1, 3, 5))
    assert float(np.max(np.abs(pooled - coarse))) <= 1.0e-12

    shifted = scanner_noise_box_u8_f64(
        prof, seed, level=2, origin_zyx=(z0 - 2, y0 - 2, x0 - 2), shape_zyx=(6, 6, 6)
    )
    assert np.array_equal(coarse, shifted[2:, 2:, 2:])


@given(
    val=st.integers(min_value=0, max_value=255),
    dz=st.integers(min_value=2, max_value=7),
    dy=st.integers(min_value=2, max_value=7),
    dx=st.integers(min_value=2, max_value=7),
)
@settings(max_examples=20, deadline=None)
def test_property_reduce_box_2x_constant_and_shape(
    val: int, dz: int, dy: int, dx: int
) -> None:
    """OME-Zarr 2x2x2 box pooling preserves constants and exact ceil(d/2) shapes."""
    vol = np.full((dz, dy, dx), val, dtype=np.uint8)
    out = reduce_box_2x_u8(vol)
    assert out.shape == ((dz + 1) // 2, (dy + 1) // 2, (dx + 1) // 2)
    assert np.all(out == val)


def test_whole_scroll_multiscale_cubes_seam_and_page() -> None:
    """Verify whole scroll, multi-scale cubes, zero-seam overlap, and unrolled surface."""
    scroll, sampler = build_scroll(
        MorphologyFamily.CYLINDER, seed=9100, geometry=GeometryVersion.V5, audit_points=128
    )
    mark = pick_intact_landmark(scroll)
    assert mark.wrap_id >= 0

    # Coarse whole-scroll slices at L5 (fast C99 verification)
    sl = render_whole_scroll_slices(scroll, level_xy=5, level_side=5)
    assert sl.xy_u8.ndim == 2 and sl.xz_u8.ndim == 2 and sl.yz_u8.ndim == 2
    assert float(sl.xy_u8.max()) > 100.0

    # Multi-size cubes at L2 and L0 with exact analytical GT
    box_l2 = sample_cube(sampler, level=2, shape_zyx=(4, 16, 16), with_labels=True)
    box_l0 = sample_cube(sampler, level=0, shape_zyx=(4, 16, 16), with_labels=True)
    assert box_l2.labels is not None and box_l0.labels is not None
    assert box_l2.ct_u8.shape == (4, 16, 16)
    assert box_l0.labels.normal_zyx.shape == (4, 16, 16, 3)

    # Bit-identical overlapping tile seam at L0
    lat = scroll.recipe.lattice
    p0 = lat.voxel_um_at_level(0)
    sh0 = lat.shape_at_level(0)
    oz = max(0, min(sh0[0] - 4, int(math.floor(mark.z_um / p0)) - 2))
    oy = max(0, min(sh0[1] - 24, int(math.floor(mark.y_um / p0)) - 12))
    ox = max(0, min(sh0[2] - 40, int(math.floor(mark.x_um / p0)) - 20))
    chain = sampler.tile_chain(
        level=0,
        origin_zyx=(oz, oy, ox),
        shape_zyx=(4, 24, 24),
        step_zyx=(0, 0, 12),
        n_tiles=2,
        with_labels=False,
    )
    assert np.array_equal(chain.tiles[0].ct_u8[:, :, 12:], chain.tiles[1].ct_u8[:, :, :12])

    # Unrolled surface page with focal-offset GT
    pg = sample_unrolled_surface(
        sampler, landmark=mark, shape_duv=(8, 32, 32), drift_amp_vox=1.2, with_slab_labels=False
    )
    assert pg.ct_u8.shape == (8, 32, 32)
    assert pg.focal_offset_gt_vox.shape == (32, 32)
    assert float(pg.focal_offset_gt_vox.std()) > 0.05
