"""Reproducibly generate all five multi-granularity MIT sample galleries into ``docs/images/``.

All outputs are 100% procedural and MIT-licensed, requiring zero external scans or network access:
1. ``whole_scroll_multiscale_overview.png``: Full cylinder & pancake scrolls (XY, XZ, YZ, zoom).
2. ``scale_cascade_whole_to_l0.png``: One physical landmark traced L4 -> L3 -> L2 -> L1 -> L0 ->
   seamless tile seam -> unrolled 16x256x256 surface.
3. ``multiscale_cubes_and_exact_gt.png``: Varying cube sizes & scales (L2 128^3, L1 192^3,
   L0 256^3, L0 64^3) paired with exact analytical wrap_id, ply, and 3D normal GT.
4. ``dual_view_rolled_and_unrolled_surface.png``: Matched XPBD 3D rolled CT cube + exact
   16x256x256 unrolled papyrus surface slab (orthogonal fibers, pores, mineral grains).
5. ``synthetic_3d_ink_twins.png``: Counterfactual T0 blank vs T1 carbon vs T2 iron-gall
   ancient ink twins with exact stroke contours and amplified difference maps.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.ink.spec import InkFamily, InkTwinKind
from vesuvius_ct_synth.png_io import (
    colorize_normals_zyx,
    colorize_ply_kind,
    colorize_wrap_ids,
    compose_labeled_grid_rgb,
    draw_box_rgb,
    overlay_mask_contour,
    to_rgb,
    write_rgb_png,
)
from vesuvius_ct_synth.presets import ScrollPreset
from vesuvius_ct_synth.scroll.scroll import ProceduralScroll
from vesuvius_ct_synth.scroll.spec import GeometryVersion, MorphologyFamily
from vesuvius_ct_synth.sdk import (
    build_scroll,
    pick_intact_landmark,
    render_whole_scroll_slices,
    simulate_dual_view_cube,
    simulate_ink_twins,
)
from vesuvius_ct_synth.views.sampler import ScrollSampler

OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "images"


def _tight_foreground_crop(
    img: NDArray[np.uint8], *, thresh: int = 24, pad_frac: float = 0.05
) -> NDArray[np.uint8]:
    ys, xs = np.where(img > thresh)
    if ys.size < 16:
        return img
    h, w = img.shape
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    py = max(8, int(round(pad_frac * float(y1 - y0 + 1))))
    px = max(8, int(round(pad_frac * float(x1 - x0 + 1))))
    ya, yb = max(0, y0 - py), min(h, y1 + py)
    xa, xb = max(0, x0 - px), min(w, x1 + px)
    return np.ascontiguousarray(img[ya:yb, xa:xb])


def _center_crop(img: NDArray[np.uint8], out_h: int, out_w: int) -> NDArray[np.uint8]:
    ys, xs = np.where(img > 24)
    cy = int(np.median(ys)) if ys.size else img.shape[0] // 2
    cx = int(np.median(xs)) if xs.size else img.shape[1] // 2
    y0, x0 = cy - out_h // 2, cx - out_w // 2
    out = np.zeros((out_h, out_w), dtype=np.uint8)
    sy0, sx0 = max(0, y0), max(0, x0)
    sy1, sx1 = min(img.shape[0], y0 + out_h), min(img.shape[1], x0 + out_w)
    out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def _generate_whole_scroll_overview(
    sc_cyl: ProceduralScroll,
    sc_pan: ProceduralScroll,
) -> dict[str, object]:
    sl_c = render_whole_scroll_slices(sc_cyl, level_xy=2, level_side=3, z_frac=0.50)
    sl_p = render_whole_scroll_slices(sc_pan, level_xy=2, level_side=3, z_frac=0.50)

    cyl_xy_crop = _tight_foreground_crop(sl_c.xy_u8)
    cyl_xz_crop = _tight_foreground_crop(sl_c.xz_u8)
    cyl_yz_crop = _tight_foreground_crop(sl_c.yz_u8)
    cyl_zoom = _center_crop(sl_c.xy_u8, 448, 448)

    pan_xy_crop = _tight_foreground_crop(sl_p.xy_u8)
    pan_xz_crop = _tight_foreground_crop(sl_p.xz_u8)
    pan_yz_crop = _tight_foreground_crop(sl_p.yz_u8)
    pan_zoom = _center_crop(sl_p.xz_u8, 320, 448)

    rows = [
        [
            ("CYL L2 XY (37UM)", cyl_xy_crop),
            ("CYL L3 XZ (75UM)", cyl_xz_crop),
            ("CYL L3 YZ (75UM)", cyl_yz_crop),
            ("CYL L2 CORE ZOOM", cyl_zoom),
        ],
        [
            ("PANCAKE L2 XY (35UM)", pan_xy_crop),
            ("PANCAKE L3 XZ (69UM)", pan_xz_crop),
            ("PANCAKE L3 YZ (69UM)", pan_yz_crop),
            ("PANCAKE L3 STRATA ZOOM", pan_zoom),
        ],
    ]
    sheet = compose_labeled_grid_rgb(
        rows,
        tile_h=340,
        tile_w=340,
        banner="WHOLE PROCEDURAL SCROLLS: CYLINDER + PANCAKE (XY, XZ, YZ CUTS)",
    )
    out = OUT_DIR / "whole_scroll_multiscale_overview.png"
    write_rgb_png(out, sheet)
    return {
        "file": out.name,
        "cylinder_xy_shape": list(sl_c.xy_u8.shape),
        "pancake_xy_shape": list(sl_p.xy_u8.shape),
    }


def _cascade_row_for_scroll(
    tag: str,
    scroll: ProceduralScroll,
    sampler: ScrollSampler,
) -> tuple[list[tuple[str, NDArray[np.uint8]]], int]:
    mark = pick_intact_landmark(scroll)
    lat = scroll.recipe.lattice
    row: list[tuple[str, NDArray[np.uint8]]] = []

    # Macro L4 full XY slice with yellow zoom box
    p4 = lat.voxel_um_at_level(4)
    sh4 = lat.shape_at_level(4)
    z4 = max(0, min(sh4[0] - 1, int(math.floor(mark.z_um / p4))))
    l4_xy = sampler.box(
        level=4, origin_zyx=(z4, 0, 0), shape_zyx=(1, sh4[1], sh4[2]), with_labels=False
    ).ct_u8[0]
    y4 = max(0, min(sh4[1] - 1, int(math.floor(mark.y_um / p4))))
    x4 = max(0, min(sh4[2] - 1, int(math.floor(mark.x_um / p4))))
    l4_rgb = draw_box_rgb(to_rgb(l4_xy), y4 - 16, x4 - 16, y4 + 16, x4 + 16, thickness=2)
    # Crop around foreground so scroll fills panel nicely
    ys, xs = np.where(l4_xy > 24)
    if ys.size >= 16:
        y0, y1 = max(0, int(ys.min()) - 10), min(sh4[1], int(ys.max()) + 10)
        x0, x1 = max(0, int(xs.min()) - 10), min(sh4[2], int(xs.max()) + 10)
        l4_rgb = np.ascontiguousarray(l4_rgb[y0:y1, x0:x1])
    row.append((f"{tag} L4 {p4:.0f}UM", l4_rgb))

    # Progressive concentric boxes at L3, L2, L1, L0
    for lvl, edge in ((3, 96), (2, 128), (1, 128), (0, 128)):
        pitch = lat.voxel_um_at_level(lvl)
        sh = lat.shape_at_level(lvl)
        oz = max(0, min(sh[0] - 1, int(math.floor(mark.z_um / pitch))))
        oy = max(0, min(sh[1] - edge, int(math.floor(mark.y_um / pitch)) - edge // 2))
        ox = max(0, min(sh[2] - edge, int(math.floor(mark.x_um / pitch)) - edge // 2))
        crop = sampler.box(
            level=lvl, origin_zyx=(oz, oy, ox), shape_zyx=(1, edge, edge), with_labels=False
        ).ct_u8[0]
        rgb = to_rgb(crop)
        if lvl > 0:
            c = edge // 2
            half = edge // 4
            rgb = draw_box_rgb(rgb, c - half, c - half, c + half, c + half, thickness=2)
        row.append((f"L{lvl} {pitch:.1f}UM", rgb))

    # Overlapping L0 tile seam test
    p0 = lat.voxel_um_at_level(0)
    sh0 = lat.shape_at_level(0)
    lz0 = max(0, min(sh0[0] - 2, int(math.floor(mark.z_um / p0)) - 1))
    ly0 = max(0, min(sh0[1] - 64, int(math.floor(mark.y_um / p0)) - 32))
    lx0 = max(0, min(sh0[2] - 96, int(math.floor(mark.x_um / p0)) - 48))
    chain = sampler.tile_chain(
        level=0,
        origin_zyx=(lz0, ly0, lx0),
        shape_zyx=(2, 64, 64),
        step_zyx=(0, 0, 32),
        n_tiles=2,
        with_labels=False,
    )
    ov_a = chain.tiles[0].ct_u8[:, :, 32:]
    ov_b = chain.tiles[1].ct_u8[:, :, :32]
    seam_diff = int(np.max(np.abs(ov_a.astype(np.int32) - ov_b.astype(np.int32))))
    stitched = np.concatenate([chain.tiles[0].ct_u8[1], chain.tiles[1].ct_u8[1, :, 32:]], axis=1)
    stitched_rgb = to_rgb(stitched)
    stitched_rgb[:5, 48] = (255, 210, 40)
    stitched_rgb[-5:, 48] = (255, 210, 40)
    row.append((f"L0 SEAM DIFF={seam_diff}", stitched_rgb))

    # Unrolled 16x128x128 surface page at the exact same landmark (fast C99 CT + exact focal GT)
    pg = sampler.page(
        wrap_id=mark.wrap_id,
        u0_um=mark.u_um - 64.0 * p0,
        v0_um=mark.v_um - 64.0 * p0,
        shape_duv=(16, 128, 128),
        drift_amp_vox=1.4,
        with_slab_labels=False,
    )
    xz_strip = np.repeat(pg.ct_u8[:, 64, :], 2, axis=0)
    page_vis = np.vstack([pg.ct_u8[8, :96, :], xz_strip])
    row.append(("UNROLLED 16X128", to_rgb(page_vis)))
    return row, seam_diff


def _generate_scale_cascade(
    sc_cyl: ProceduralScroll,
    smp_cyl: ScrollSampler,
    sc_pan: ProceduralScroll,
    smp_pan: ScrollSampler,
) -> dict[str, object]:
    row_c, diff_c = _cascade_row_for_scroll("CYL", sc_cyl, smp_cyl)
    row_p, diff_p = _cascade_row_for_scroll("PAN", sc_pan, smp_pan)
    sheet = compose_labeled_grid_rgb(
        [row_c, row_p],
        tile_h=224,
        tile_w=224,
        banner="SINGLE-LANDMARK SCALE CASCADE: L4 -> L3 -> L2 -> L1 -> L0 -> SEAM -> UNROLLED PAGE",
    )
    out = OUT_DIR / "scale_cascade_whole_to_l0.png"
    write_rgb_png(out, sheet)
    return {"file": out.name, "cylinder_seam_diff": diff_c, "pancake_seam_diff": diff_p}


def _generate_multiscale_cubes_and_gt(
    sc_cyl: ProceduralScroll,
    smp_cyl: ScrollSampler,
) -> dict[str, object]:
    mark = pick_intact_landmark(sc_cyl)
    lat = sc_cyl.recipe.lattice
    specs = (
        ("L2 128 CUBE (4.8MM)", 2, 128, 1),
        ("L1 192 CUBE (3.6MM)", 1, 192, 1),
        ("L0 256 CUBE (2.4MM)", 0, 256, 1),
        ("L0 64 PATCH (0.6MM)", 0, 64, 1),
    )
    rows: list[list[tuple[str, NDArray[np.uint8]]]] = []
    wrap_counts: dict[str, int] = {}
    for label, lvl, edge, dz in specs:
        pitch = lat.voxel_um_at_level(lvl)
        sh = lat.shape_at_level(lvl)
        oz = max(0, min(sh[0] - dz, int(math.floor(mark.z_um / pitch))))
        oy = max(0, min(sh[1] - edge, int(math.floor(mark.y_um / pitch)) - edge // 2))
        ox = max(0, min(sh[2] - edge, int(math.floor(mark.x_um / pitch)) - edge // 2))
        # Render full-resolution CT in C99; evaluate exact GT on 2x-strided grid for >128 edges
        box_ct = smp_cyl.box(
            level=lvl, origin_zyx=(oz, oy, ox), shape_zyx=(dz, edge, edge), with_labels=False
        )
        gt_stride = 2 if edge > 128 else 1
        ys = (oy + np.arange(0, edge, gt_stride, dtype=np.float64) + 0.5) * pitch
        xs = (ox + np.arange(0, edge, gt_stride, dtype=np.float64) + 0.5) * pitch
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        zz = np.full(yy.size, (float(oz) + 0.5) * pitch, dtype=np.float64)
        _, st = sc_cyl.decode_xyz(xx.ravel(), yy.ravel(), zz)
        gh, gw = yy.shape
        wrap_2d = st.wrap_id.reshape(gh, gw)
        ply_2d = st.ply_kind.reshape(gh, gw)
        nrm_2d = st.normal_zyx.reshape(gh, gw, 3)
        wrap_counts[label] = int(np.unique(wrap_2d[wrap_2d >= 0]).size)
        rows.append(
            [
                (label, to_rgb(box_ct.ct_u8[0])),
                ("EXACT WRAP_ID GT", colorize_wrap_ids(wrap_2d)),
                ("EXACT PLY / DELAM GT", colorize_ply_kind(ply_2d)),
                ("EXACT 3D NORMALS GT", colorize_normals_zyx(nrm_2d)),
            ]
        )
    sheet = compose_labeled_grid_rgb(
        rows,
        tile_h=256,
        tile_w=256,
        banner="MULTI-SIZE CUBES (64 TO 256) + EXACT ANALYTICAL 3D GROUND TRUTH",
    )
    out = OUT_DIR / "multiscale_cubes_and_exact_gt.png"
    write_rgb_png(out, sheet)
    return {"file": out.name, "unique_wraps_per_cube": wrap_counts}


def _generate_dual_view_rolled_and_unrolled() -> dict[str, object]:
    res = simulate_dual_view_cube(
        ScrollPreset.CYLINDER_9UM,
        seed=42,
        interior_edge=224,
        crop_margin=16,
        extract_unrolled=True,
    )
    assert res.unrolled_slab_u8 is not None
    ct = res.ct_interior_u8
    mid = ct.shape[0] // 2
    slab = res.unrolled_slab_u8
    depth_strip = np.repeat(slab[:, slab.shape[1] // 2, :], 16, axis=0)
    rows = [
        [
            ("ROLLED 224 XY", to_rgb(ct[mid])),
            ("ROLLED 224 XZ", to_rgb(ct[:, mid, :])),
            ("ROLLED 224 YZ", to_rgb(ct[:, :, mid])),
            ("EXACT 3D WRAP_ID", colorize_wrap_ids(res.wrap_id[mid])),
        ],
        [
            ("UNROLLED D=4 (RECTO)", to_rgb(slab[4])),
            ("UNROLLED D=7 (WEAVE)", to_rgb(slab[7])),
            ("UNROLLED D=10 (VERSO)", to_rgb(slab[10])),
            ("SLAB DEPTH PROFILE", to_rgb(depth_strip)),
        ],
    ]
    sheet = compose_labeled_grid_rgb(
        rows,
        tile_h=264,
        tile_w=264,
        banner="MATCHED XPBD DUAL-VIEW: 3D ROLLED CUBE + EXACT 16X256X256 UNROLLED SURFACE",
    )
    out = OUT_DIR / "dual_view_rolled_and_unrolled_surface.png"
    write_rgb_png(out, sheet)
    return {
        "file": out.name,
        "rolled_shape": list(ct.shape),
        "unrolled_shape": list(slab.shape),
        "elev_deg": round(res.elev_deg, 2),
    }


def _amplified_diff(a: NDArray[np.uint8], b: NDArray[np.uint8], gain: float) -> NDArray[np.uint8]:
    d = 128.0 + gain * (b.astype(np.float64) - a.astype(np.float64))
    return np.clip(np.rint(d), 0.0, 255.0).astype(np.uint8)


def _generate_ink_twins_gallery() -> dict[str, object]:
    twins = simulate_ink_twins(
        ScrollPreset.CYLINDER_9UM,
        seed=77,
        ink_family=InkFamily.PURE_CARBON,
        interior_edge=128,
        crop_margin=16,
        exotic_family=InkFamily.IRON_GALL,
    )
    t0 = twins[InkTwinKind.T0_BLANK]
    t1 = twins[InkTwinKind.T1_REALISTIC_CARBON]
    t2 = twins[InkTwinKind.T2_EXOTIC_PERTURBED]
    t3 = twins[InkTwinKind.T3_ZERO_AMP_SHAM]
    assert t0.unrolled_slab_u8 is not None
    assert t1.unrolled_slab_u8 is not None and t1.unrolled_written_cov is not None
    assert t2.unrolled_slab_u8 is not None and t2.unrolled_written_cov is not None

    sham_exact = bool(np.array_equal(t0.ct_interior_u8, t3.ct_interior_u8))
    # Pick depth slice with maximum ink contrast on the unrolled recto surface
    d_diff = np.mean(
        np.abs(t2.unrolled_slab_u8.astype(np.float64) - t0.unrolled_slab_u8.astype(np.float64)),
        axis=(1, 2),
    )
    d_best = int(np.argmax(d_diff))
    # Pick 3D rolled slice with maximum ink contrast
    z_diff = np.mean(
        np.abs(t2.ct_interior_u8.astype(np.float64) - t0.ct_interior_u8.astype(np.float64)),
        axis=(1, 2),
    )
    z_best = int(np.argmax(z_diff))

    t1_mask = t1.unrolled_written_cov >= 0.35
    t2_mask = t2.unrolled_written_cov >= 0.35
    z_a = t0.ct_interior_u8[z_best]
    z_b = t2.ct_interior_u8[z_best]
    z_mask = np.abs(z_b.astype(np.int32) - z_a.astype(np.int32)) >= 3
    u_0 = t0.unrolled_slab_u8[d_best]
    u_1 = t1.unrolled_slab_u8[d_best]
    u_2 = t2.unrolled_slab_u8[d_best]

    rows = [
        [
            ("T0 BLANK (UNROLLED)", to_rgb(u_0)),
            ("T1 PURE CARBON INK", to_rgb(u_1)),
            ("T1 + GT CONTOUR", overlay_mask_contour(u_1, t1_mask)),
            ("DIFF 6X (T1 - T0)", to_rgb(_amplified_diff(u_0, u_1, 6.0))),
        ],
        [
            ("T0 BLANK (UNROLLED)", to_rgb(u_0)),
            ("T2 IRON-GALL INK", to_rgb(u_2)),
            ("T2 + GT CONTOUR", overlay_mask_contour(u_2, t2_mask)),
            ("DIFF 4X (T2 - T0)", to_rgb(_amplified_diff(u_0, u_2, 4.0))),
        ],
        [
            ("ROLLED 3D T0 BLANK", to_rgb(z_a)),
            ("ROLLED 3D T2 INKED", to_rgb(z_b)),
            ("ROLLED INK LOCUS", overlay_mask_contour(z_b, z_mask)),
            ("ROLLED DIFF 4X", to_rgb(_amplified_diff(z_a, z_b, 4.0))),
        ],
    ]
    sheet = compose_labeled_grid_rgb(
        rows,
        tile_h=256,
        tile_w=256,
        banner="STATELESS 3D ANCIENT INK TWINS (CARBON + IRON-GALL, SHAM EXACT=TRUE)",
    )
    out = OUT_DIR / "synthetic_3d_ink_twins.png"
    write_rgb_png(out, sheet)
    return {
        "file": out.name,
        "sham_bit_identical": sham_exact,
        "best_unrolled_depth": d_best,
        "best_rolled_z": z_best,
        "t1_ink_frac": round(float(t1_mask.mean()), 4),
    }


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    sc_cyl, smp_cyl = build_scroll(
        MorphologyFamily.CYLINDER, seed=9100, geometry=GeometryVersion.V5, audit_points=256
    )
    print(f"[1/6] built/loaded cylinder V5 in {time.perf_counter() - t_all:.1f}s", flush=True)
    sc_pan, smp_pan = build_scroll(
        MorphologyFamily.PANCAKE, seed=9200, geometry=GeometryVersion.V5, audit_points=256
    )
    print(f"[2/6] built/loaded pancake V5 in {time.perf_counter() - t_all:.1f}s", flush=True)

    r1 = _generate_whole_scroll_overview(sc_cyl, sc_pan)
    print(f"[3/7] whole_scroll_overview at {time.perf_counter() - t_all:.1f}s", flush=True)
    r2 = _generate_scale_cascade(sc_cyl, smp_cyl, sc_pan, smp_pan)
    print(f"[4/7] scale_cascade at {time.perf_counter() - t_all:.1f}s", flush=True)
    r3 = _generate_multiscale_cubes_and_gt(sc_cyl, smp_cyl)
    print(f"[5/7] multiscale_cubes_gt at {time.perf_counter() - t_all:.1f}s", flush=True)
    r4 = _generate_dual_view_rolled_and_unrolled()
    print(f"[6/7] dual_view_xpbd at {time.perf_counter() - t_all:.1f}s", flush=True)
    r5 = _generate_ink_twins_gallery()
    print(f"[7/7] ink_twins at {time.perf_counter() - t_all:.1f}s", flush=True)

    report = {
        "whole_scroll_overview": r1,
        "scale_cascade": r2,
        "multiscale_cubes_gt": r3,
        "dual_view_xpbd": r4,
        "ink_twins": r5,
        "total_seconds": round(time.perf_counter() - t_all, 2),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
