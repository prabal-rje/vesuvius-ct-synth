"""Command-line interface for multi-scale procedural Herculaneum micro-CT synthesis.

Subcommands:
- ``build-native``: Pre-compile all four C99 acceleration kernels into the cache directory.
- ``whole-scroll``: Render full-scroll XY, XZ, and YZ cross-sections (L2/L3) as PNG and NPZ.
- ``cube``: Sample a 3D rolled CT cube of arbitrary size and pyramid level with exact 3D GT.
- ``surface``: Extract an unrolled papyrus surface slab (16xHxW) with exact focal-offset GT.
- ``ink-twins``: Generate matched counterfactual 3D CT and unrolled surface ink twins (T0..T4).
- ``export-zarr``: Export a rolled 3D CT cube directly as OME-Zarr v0.4 (VC3D / napari / khartes).
- ``export-volpkg``: Export a VC3D ``.volpkg`` bundle with OME-Zarr CT, GT, and ``.tifxyz``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from vesuvius_ct_synth.exporters import export_ome_zarr, export_tiff_stack_u8, export_volpkg
from vesuvius_ct_synth.ink.spec import InkFamily, InkTwinKind
from vesuvius_ct_synth.native_build import build_all_native_kernels
from vesuvius_ct_synth.png_io import (
    colorize_normals_zyx,
    colorize_ply_kind,
    colorize_wrap_ids,
    overlay_mask_contour,
    write_gray_png,
    write_rgb_png,
)
from vesuvius_ct_synth.sdk import (
    build_scroll,
    render_whole_scroll_slices,
    sample_cube,
    sample_unrolled_surface,
    simulate_ink_twins,
)


def _cmd_build_native(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    built = build_all_native_kernels(force=bool(args.force))
    dt = time.perf_counter() - t0
    payload = {
        "compiled_seconds": round(dt, 3),
        "kernels": {k: str(v) for k, v in built.items()},
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_whole_scroll(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    scroll, _ = build_scroll(
        morphology=str(args.morphology),
        seed=int(args.seed),
        geometry=str(args.geometry),
    )
    slices = render_whole_scroll_slices(
        scroll,
        level_xy=int(args.level_xy),
        level_side=int(args.level_side),
    )
    dt = time.perf_counter() - t0
    stem = f"{slices.morphology.value}_s{slices.seed}"
    xy_png = out_dir / f"{stem}_L{slices.level_xy}_XY.png"
    xz_png = out_dir / f"{stem}_L{slices.level_side}_XZ.png"
    yz_png = out_dir / f"{stem}_L{slices.level_side}_YZ.png"
    npz_path = out_dir / f"{stem}_slices.npz"
    write_gray_png(xy_png, slices.xy_u8)
    write_gray_png(xz_png, slices.xz_u8)
    write_gray_png(yz_png, slices.yz_u8)
    np.savez_compressed(
        npz_path,
        xy_u8=slices.xy_u8,
        xz_u8=slices.xz_u8,
        yz_u8=slices.yz_u8,
        voxel_um_xy=np.float64(slices.voxel_um_xy),
        voxel_um_side=np.float64(slices.voxel_um_side),
    )
    summary = {
        "morphology": slices.morphology.value,
        "seed": slices.seed,
        "geometry": str(args.geometry),
        "xy_shape": list(slices.xy_u8.shape),
        "xz_shape": list(slices.xz_u8.shape),
        "yz_shape": list(slices.yz_u8.shape),
        "voxel_um_xy": round(slices.voxel_um_xy, 3),
        "voxel_um_side": round(slices.voxel_um_side, 3),
        "elapsed_seconds": round(dt, 2),
        "outputs": [str(xy_png), str(xz_png), str(yz_png), str(npz_path)],
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_cube(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    size = int(args.size)
    t0 = time.perf_counter()
    _, sampler = build_scroll(
        morphology=str(args.morphology),
        seed=int(args.seed),
        geometry=str(args.geometry),
    )
    box = sample_cube(
        sampler,
        level=int(args.level),
        shape_zyx=(size, size, size),
        with_labels=True,
    )
    dt = time.perf_counter() - t0
    assert box.labels is not None
    np.savez_compressed(
        out_path,
        ct_u8=box.ct_u8,
        wrap_id=box.labels.wrap_id,
        ply=box.labels.ply,
        sdf_um=box.labels.sdf_um.astype(np.float32),
        normal_zyx=box.labels.normal_zyx.astype(np.float32),
        u_um=box.labels.u_um.astype(np.float32),
        v_um=box.labels.v_um.astype(np.float32),
        crack=box.labels.crack,
        delam=box.labels.delam,
        voxel_um=np.float64(box.voxel_um),
    )
    mid = size // 2
    write_gray_png(out_path.with_suffix(".ct.png"), box.ct_u8[mid])
    write_rgb_png(out_path.with_suffix(".wraps.png"), colorize_wrap_ids(box.labels.wrap_id[mid]))
    write_rgb_png(out_path.with_suffix(".ply.png"), colorize_ply_kind(box.labels.ply[mid]))
    write_rgb_png(
        out_path.with_suffix(".normals.png"),
        colorize_normals_zyx(box.labels.normal_zyx[mid]),
    )
    summary = {
        "morphology": str(args.morphology),
        "level": int(args.level),
        "voxel_um": round(box.voxel_um, 3),
        "shape": list(box.ct_u8.shape),
        "unique_wraps": int(np.unique(box.labels.wrap_id[box.labels.wrap_id >= 0]).size),
        "elapsed_seconds": round(dt, 2),
        "output": str(out_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_surface(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    edge = int(args.size)
    depth = int(args.depth)
    t0 = time.perf_counter()
    _, sampler = build_scroll(
        morphology=str(args.morphology),
        seed=int(args.seed),
        geometry=str(args.geometry),
    )
    page = sample_unrolled_surface(
        sampler,
        shape_duv=(depth, edge, edge),
        drift_amp_vox=float(args.drift),
    )
    dt = time.perf_counter() - t0
    np.savez_compressed(
        out_path,
        ct_u8=page.ct_u8,
        focal_offset_gt_vox=page.focal_offset_gt_vox.astype(np.float32),
        recto_depth_vox=page.recto_depth_vox.astype(np.float32),
        verso_depth_vox=page.verso_depth_vox.astype(np.float32),
        neighbor_wrap_mask=page.neighbor_wrap_mask,
        wrap_id_grid=page.wrap_id_grid,
        ply_grid=page.ply_grid,
        step_uv_um=np.float64(page.step_uv_um),
    )
    write_gray_png(out_path.with_suffix(".mid.png"), page.ct_u8[depth // 2])
    summary = {
        "morphology": str(args.morphology),
        "wrap_id": page.wrap_id,
        "shape": list(page.ct_u8.shape),
        "step_uv_um": round(page.step_uv_um, 3),
        "focal_offset_std_vox": round(float(page.focal_offset_gt_vox.std()), 4),
        "elapsed_seconds": round(dt, 2),
        "output": str(out_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_ink_twins(args: argparse.Namespace) -> int:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    twins = simulate_ink_twins(
        preset=str(args.preset),
        seed=int(args.seed),
        ink_family=str(args.family),
        interior_edge=int(args.size),
        exotic_family=None,
    )
    dt = time.perf_counter() - t0
    t0_vol = twins[InkTwinKind.T0_BLANK]
    t1_vol = twins[InkTwinKind.T1_REALISTIC_CARBON]
    t3_vol = twins[InkTwinKind.T3_ZERO_AMP_SHAM]
    sham_exact = bool(np.array_equal(t0_vol.ct_interior_u8, t3_vol.ct_interior_u8))
    t0_unr = t0_vol.unrolled_slab_u8 if t0_vol.unrolled_slab_u8 is not None else np.zeros(0)
    t1_unr = t1_vol.unrolled_slab_u8 if t1_vol.unrolled_slab_u8 is not None else np.zeros(0)
    np.savez_compressed(
        out_path,
        t0_ct_u8=t0_vol.ct_interior_u8,
        t1_ct_u8=t1_vol.ct_interior_u8,
        t0_unrolled_u8=t0_unr,
        t1_unrolled_u8=t1_unr,
        unrolled_ink_cov=(
            t1_vol.unrolled_written_cov.astype(np.float32)
            if t1_vol.unrolled_written_cov is not None
            else np.zeros(0, dtype=np.float32)
        ),
        wrap_id=t1_vol.wrap_id,
    )
    if t1_vol.unrolled_slab_u8 is not None and t1_vol.unrolled_written_cov is not None:
        mid_d = t1_vol.unrolled_slab_u8.shape[0] // 2
        ov = overlay_mask_contour(
            t1_vol.unrolled_slab_u8[mid_d],
            t1_vol.unrolled_written_cov >= 0.35,
        )
        write_rgb_png(out_path.with_suffix(".ink_overlay.png"), ov)
    summary = {
        "preset": str(args.preset),
        "family": str(args.family),
        "shape": list(t1_vol.ct_interior_u8.shape),
        "sham_bit_identical": sham_exact,
        "elapsed_seconds": round(dt, 2),
        "output": str(out_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_export_zarr(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    size = int(args.size)
    t0 = time.perf_counter()
    _, sampler = build_scroll(
        morphology=str(args.morphology),
        seed=int(args.seed),
        geometry=str(args.geometry),
    )
    box = sample_cube(
        sampler,
        level=int(args.level),
        shape_zyx=(size, size, size),
        with_labels=False,
    )
    export_ome_zarr(
        box.ct_u8,
        out_dir,
        voxel_um=box.voxel_um,
        n_levels=int(args.levels),
        name=f"{args.morphology}_L{args.level}",
    )
    if bool(args.also_tiff):
        export_tiff_stack_u8(box.ct_u8, out_dir.with_suffix(".tif"))
    dt = time.perf_counter() - t0
    summary = {
        "format": "ome-zarr-0.4",
        "shape": list(box.ct_u8.shape),
        "voxel_um": round(box.voxel_um, 3),
        "pyramid_levels": int(args.levels),
        "elapsed_seconds": round(dt, 2),
        "output": str(out_dir),
    }
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_export_volpkg(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    size = int(args.size)
    t0 = time.perf_counter()
    _, sampler = build_scroll(
        morphology=str(args.morphology),
        seed=int(args.seed),
        geometry=str(args.geometry),
    )
    with_gt = bool(args.with_gt)
    box = sample_cube(
        sampler,
        level=int(args.level),
        shape_zyx=(size, size, size),
        with_labels=with_gt,
    )
    surf_xyz = None
    surf_slab = None
    if bool(args.with_surface):
        pg = sample_unrolled_surface(
            sampler,
            shape_duv=(16, min(128, size), min(128, size)),
            drift_amp_vox=0.0,
            with_slab_labels=False,
        )
        surf_xyz = pg.world_xyz_um[pg.world_xyz_um.shape[0] // 2]
        surf_slab = pg.ct_u8
    origin = box.origin_zyx if box.origin_zyx is not None else (0, 0, 0)
    export_volpkg(
        out_dir,
        ct_u8=box.ct_u8,
        voxel_um=box.voxel_um,
        wrap_id=box.labels.wrap_id if box.labels is not None else None,
        ply=box.labels.ply if box.labels is not None else None,
        surface_world_xyz_um=surf_xyz,
        surface_slab_u8=surf_slab,
        origin_zyx_vox=origin,
        name=f"{args.morphology}_s{args.seed}_L{args.level}",
        n_levels=int(args.levels),
    )
    dt = time.perf_counter() - t0
    summary = {
        "format": "vc3d-volpkg",
        "shape": list(box.ct_u8.shape),
        "voxel_um": round(box.voxel_um, 3),
        "with_gt": with_gt,
        "with_surface": bool(args.with_surface),
        "elapsed_seconds": round(dt, 2),
        "output": str(out_dir),
    }
    print(json.dumps(summary, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the ``vesuvius-ct-synth`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="vesuvius-ct-synth",
        description=(
            "Multi-scale procedural synchrotron micro-CT simulator for rolled Herculaneum "
            "papyrus scrolls, multi-size cubes, unrolled surfaces, and synthetic 3D ink."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-native", help="Compile all C99 acceleration kernels.")
    p_build.add_argument("--force", action="store_true", help="Force recompile even if up to date.")

    p_whole = sub.add_parser("whole-scroll", help="Render whole-scroll XY, XZ, and YZ cuts.")
    p_whole.add_argument("--morphology", choices=("cylinder", "pancake"), default="cylinder")
    p_whole.add_argument("--geometry", choices=("v3", "v4", "v5"), default="v5")
    p_whole.add_argument("--seed", type=int, default=9100)
    p_whole.add_argument("--level-xy", type=int, default=2)
    p_whole.add_argument("--level-side", type=int, default=3)
    p_whole.add_argument("--out-dir", type=str, default="outputs/whole_scroll")

    p_cube = sub.add_parser("cube", help="Sample a 3D rolled CT cube with exact analytical GT.")
    p_cube.add_argument("--morphology", choices=("cylinder", "pancake"), default="cylinder")
    p_cube.add_argument("--geometry", choices=("v3", "v4", "v5"), default="v5")
    p_cube.add_argument("--seed", type=int, default=9100)
    p_cube.add_argument("--level", type=int, default=0)
    p_cube.add_argument("--size", type=int, default=128)
    p_cube.add_argument("--out", type=str, default="outputs/cube_L0_128.npz")

    p_surf = sub.add_parser(
        "surface", help="Extract an unrolled surface slab with focal-offset GT."
    )
    p_surf.add_argument("--morphology", choices=("cylinder", "pancake"), default="cylinder")
    p_surf.add_argument("--geometry", choices=("v3", "v4", "v5"), default="v5")
    p_surf.add_argument("--seed", type=int, default=9100)
    p_surf.add_argument("--size", type=int, default=256)
    p_surf.add_argument("--depth", type=int, default=16)
    p_surf.add_argument("--drift", type=float, default=1.5)
    p_surf.add_argument("--out", type=str, default="outputs/unrolled_page.npz")

    ink_choices = tuple(f.value for f in InkFamily)
    p_ink = sub.add_parser("ink-twins", help="Generate counterfactual 3D CT and surface ink twins.")
    p_ink.add_argument("--preset", choices=("cylinder_9um", "pancake_9um"), default="cylinder_9um")
    p_ink.add_argument("--family", choices=ink_choices, default="pure_carbon")
    p_ink.add_argument("--size", type=int, default=128)
    p_ink.add_argument("--seed", type=int, default=42)
    p_ink.add_argument("--out", type=str, default="outputs/ink_twins.npz")

    p_zarr = sub.add_parser(
        "export-zarr", help="Export a 3D rolled cube as OME-Zarr v0.4 (VC3D, napari, khartes)."
    )
    p_zarr.add_argument("--morphology", choices=("cylinder", "pancake"), default="cylinder")
    p_zarr.add_argument("--geometry", choices=("v3", "v4", "v5"), default="v5")
    p_zarr.add_argument("--seed", type=int, default=9100)
    p_zarr.add_argument("--level", type=int, default=0)
    p_zarr.add_argument("--size", type=int, default=128)
    p_zarr.add_argument("--levels", type=int, default=2)
    p_zarr.add_argument("--also-tiff", action="store_true", help="Also write a 3D TIFF stack.")
    p_zarr.add_argument("--out", type=str, default="outputs/synth_scroll.zarr")

    p_vpkg = sub.add_parser(
        "export-volpkg", help="Export a VC3D .volpkg bundle (OME-Zarr CT, GT, and .tifxyz)."
    )
    p_vpkg.add_argument("--morphology", choices=("cylinder", "pancake"), default="cylinder")
    p_vpkg.add_argument("--geometry", choices=("v3", "v4", "v5"), default="v5")
    p_vpkg.add_argument("--seed", type=int, default=9100)
    p_vpkg.add_argument("--level", type=int, default=0)
    p_vpkg.add_argument("--size", type=int, default=128)
    p_vpkg.add_argument("--levels", type=int, default=2)
    p_vpkg.add_argument("--with-gt", action="store_true", help="Include wrap_id and ply Zarr GT.")
    p_vpkg.add_argument(
        "--with-surface", action="store_true", help="Include VC3D .tifxyz mesh and TIFF slab."
    )
    p_vpkg.add_argument("--out", type=str, default="outputs/synth.volpkg")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``vesuvius-ct-synth``."""
    args = build_parser().parse_args(argv)
    match str(args.command):
        case "build-native":
            return _cmd_build_native(args)
        case "whole-scroll":
            return _cmd_whole_scroll(args)
        case "cube":
            return _cmd_cube(args)
        case "surface":
            return _cmd_surface(args)
        case "ink-twins":
            return _cmd_ink_twins(args)
        case "export-zarr":
            return _cmd_export_zarr(args)
        case "export-volpkg":
            return _cmd_export_volpkg(args)
        case _:
            raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
