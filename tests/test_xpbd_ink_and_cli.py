"""Property-based tests for acquisition, stateless 3D ink, native build, and CLI smoke checks."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from vesuvius_ct_synth.acquisition import AcquisitionParams, detector_object_transfer_2d
from vesuvius_ct_synth.cli import main as cli_main
from vesuvius_ct_synth.ink.field import eval_ink_at_uvn, sample_ink_recipe
from vesuvius_ct_synth.ink.spec import (
    InkFamily,
    InkTwinKind,
    PerturbationTier,
    SheetInkContext,
)
from vesuvius_ct_synth.native_build import build_all_native_kernels
from vesuvius_ct_synth.presets import ScrollPreset, default_scan_metadata
from vesuvius_ct_synth.sdk import simulate_ink_twins


@given(
    sigma_det=st.floats(min_value=0.2, max_value=2.0),
    unsharp_c=st.floats(min_value=0.0, max_value=5.0),
    alpha_ratio=st.floats(min_value=0.1, max_value=1.0),
)
@settings(max_examples=20, deadline=None)
def test_property_detector_transfer_dc_preserving_and_even(
    sigma_det: float, unsharp_c: float, alpha_ratio: float
) -> None:
    """2D synchrotron detector transfer function preserves DC and is even in frequency."""
    params = AcquisitionParams(
        scroll=ScrollPreset.CYLINDER_9UM,
        voxel_um=9.362,
        alpha_paganin_px2=11.95,
        unsharp_coeff=unsharp_c,
        unsharp_sigma_px=1.2,
        sigma_det_px=sigma_det,
        sigma_noise_px=0.5,
        alpha_ratio_light=1.0,
        alpha_ratio_dense=alpha_ratio,
        noise_sd_u8=3.8,
        flat_field_sd_u8=1.0,
        window_gain_wg=90.0,
        window_offset_w0=55.0,
        cupping_amp_u8=1.0,
    )
    dc = detector_object_transfer_2d(
        np.array([[0.0]], dtype=np.float64), np.array([[0.0]], dtype=np.float64), params
    )
    assert abs(float(dc[0, 0]) - 1.0) <= 1.0e-12
    fv = np.array([[0.15, -0.15]], dtype=np.float64)
    fu = np.array([[0.22, -0.22]], dtype=np.float64)
    tf = detector_object_transfer_2d(fv, fu, params)
    assert abs(float(tf[0, 0]) - float(tf[0, 1])) <= 1.0e-12


@given(
    seed=st.integers(min_value=1, max_value=5000),
    tier=st.sampled_from(list(PerturbationTier)),
)
@settings(max_examples=12, deadline=None)
def test_property_ink_zero_amplitude_is_exact_zero(seed: int, tier: PerturbationTier) -> None:
    """Zero-amplitude ink recipe yields identically zero attenuation deltas everywhere."""
    rec = replace(
        sample_ink_recipe(tier, np.random.default_rng(seed), seed=seed),
        amplitude=0.0,
    )
    n = 32
    u = np.linspace(0.0, 2000.0, n, dtype=np.float64)
    v = np.linspace(0.0, 2000.0, n, dtype=np.float64)
    n_um = np.linspace(-25.0, 25.0, n, dtype=np.float64)
    ht = np.full(n, 24.0, dtype=np.float64)
    ctx = SheetInkContext(
        sheet_id=np.ones(n, dtype=np.int64),
        ply_half_thick_um=ht,
        delam_gap_um=np.zeros(n, dtype=np.float64),
        papyrus_solid_frac=np.full(n, 0.65, dtype=np.float64),
        recto_surface_mu=np.full(n, 0.55, dtype=np.float64),
        recto_local_mean_mu=np.full(n, 0.55, dtype=np.float64),
        gap_above_um=np.full(n, 40.0, dtype=np.float64),
        voxel_um=9.362,
        neighbor_sheet_id=np.full(n, 2, dtype=np.int64),
        neighbor_u_um=u.copy(),
        neighbor_v_um=v.copy(),
    )
    delta = eval_ink_at_uvn(u, v, n_um, ctx, rec)
    assert np.all(delta.delta_mu_phase == 0.0)
    assert np.all(delta.delta_mu_pe == 0.0)


def test_presets_and_native_kernel_compilation() -> None:
    """Built-in presets have physical Paganin scales and all four C99 kernels compile."""
    m_cyl = default_scan_metadata(ScrollPreset.CYLINDER_9UM)
    m_pan = default_scan_metadata(ScrollPreset.PANCAKE_9UM)
    assert 11.0 < m_cyl.alpha_paganin_px2 < 13.0
    assert 12.5 < m_pan.alpha_paganin_px2 < 14.5
    built = build_all_native_kernels(force=False)
    assert set(built.keys()) == {"scroll_eval", "voxelize_kernel", "ct_fbp_kernel", "xpbd_kernel"}
    assert all(p.is_file() for p in built.values())


def test_ink_twins_sham_bit_identity_and_gt_invariance() -> None:
    """Counterfactual T0 blank and T3 sham twins are bit-identical with exact GT invariance."""
    twins = simulate_ink_twins(
        ScrollPreset.CYLINDER_9UM,
        seed=17,
        ink_family=InkFamily.PURE_CARBON,
        interior_edge=128,
        crop_margin=12,
        exotic_family=None,
    )
    t0 = twins[InkTwinKind.T0_BLANK]
    t1 = twins[InkTwinKind.T1_REALISTIC_CARBON]
    t3 = twins[InkTwinKind.T3_ZERO_AMP_SHAM]
    assert np.array_equal(t0.ct_interior_u8, t3.ct_interior_u8)
    assert t0.unrolled_slab_u8 is not None and t3.unrolled_slab_u8 is not None
    assert np.array_equal(t0.unrolled_slab_u8, t3.unrolled_slab_u8)
    assert np.array_equal(t0.wrap_id, t1.wrap_id)
    assert np.array_equal(t0.sdf_vox, t1.sdf_vox)
    assert np.array_equal(t0.normal_zyx, t1.normal_zyx)


def test_cli_smoke_build_cube_and_surface(tmp_path: Path, capsys: object) -> None:
    """CLI subcommands run cleanly and write verified NPZ + PNG artifacts."""
    rc_build = cli_main(["build-native"])
    assert rc_build == 0

    cube_out = tmp_path / "cube_l2.npz"
    rc_cube = cli_main(
        [
            "cube",
            "--morphology",
            "pancake",
            "--seed",
            "9200",
            "--level",
            "2",
            "--size",
            "12",
            "--out",
            str(cube_out),
        ]
    )
    assert rc_cube == 0
    assert cube_out.is_file() and cube_out.with_suffix(".wraps.png").is_file()
    with np.load(cube_out) as zf:
        assert zf["ct_u8"].shape == (12, 12, 12)
        assert zf["normal_zyx"].shape == (12, 12, 12, 3)

    surf_out = tmp_path / "page.npz"
    rc_surf = cli_main(
        [
            "surface",
            "--morphology",
            "cylinder",
            "--seed",
            "9100",
            "--size",
            "32",
            "--depth",
            "8",
            "--out",
            str(surf_out),
        ]
    )
    assert rc_surf == 0
    assert surf_out.is_file() and surf_out.with_suffix(".mid.png").is_file()
    out_text = capsys.readouterr().out  # type: ignore[attr-defined]
    last_json = out_text[out_text.rfind("{") :]
    parsed = json.loads(last_json)
    assert parsed["shape"] == [8, 32, 32]
