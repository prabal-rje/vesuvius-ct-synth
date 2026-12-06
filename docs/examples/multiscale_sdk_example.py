"""End-to-end Python SDK example spanning whole scrolls, multi-size cubes, surfaces, and ink."""

from __future__ import annotations

import numpy as np

from vesuvius_ct_synth import (
    GeometryVersion,
    InkFamily,
    InkTwinKind,
    MorphologyFamily,
    ScrollPreset,
    build_scroll,
    pick_intact_landmark,
    render_whole_scroll_slices,
    sample_cube,
    sample_unrolled_surface,
    simulate_ink_twins,
)


def main() -> None:
    # 1. Build one procedural cylindrical scroll (V5 continuum mechanics)
    scroll, sampler = build_scroll(
        MorphologyFamily.CYLINDER,
        seed=9100,
        geometry=GeometryVersion.V5,
    )
    landmark = pick_intact_landmark(scroll)
    print(f"Built scroll with {scroll.recipe.n_turns} wraps; landmark wrap={landmark.wrap_id}")

    # 2. Whole-scroll orthogonal slices (XY axial, XZ longitudinal, YZ sagittal)
    slices = render_whole_scroll_slices(scroll, level_xy=3, level_side=4)
    print(f"Whole-scroll cuts: XY={slices.xy_u8.shape}, XZ={slices.xz_u8.shape}")

    # 3. Varying-size 3D rolled cubes (fast C99 CT + analytical 3D ground truth)
    cube_l2 = sample_cube(sampler, level=2, shape_zyx=(4, 32, 32), with_labels=True)
    cube_l0 = sample_cube(sampler, level=0, shape_zyx=(4, 32, 32), with_labels=True)
    cube_128_ct = sample_cube(sampler, level=0, shape_zyx=(128, 128, 128), with_labels=False)
    assert cube_l2.labels is not None and cube_l0.labels is not None
    print(
        f"L2 cube ({cube_l2.voxel_um:.1f} um/vox): "
        f"{int(np.unique(cube_l2.labels.wrap_id).size)} wraps"
    )
    print(
        f"L0 cube ({cube_l0.voxel_um:.1f} um/vox): "
        f"{int(np.unique(cube_l0.labels.wrap_id).size)} wraps; "
        f"full C99 128^3 CT shape={cube_128_ct.ct_u8.shape}"
    )

    # 4. Unrolled papyrus surface slab with exact focal-offset ground truth
    page = sample_unrolled_surface(sampler, landmark=landmark, shape_duv=(16, 64, 64))
    print(
        f"Unrolled page: shape={page.ct_u8.shape}, "
        f"focal_offset_std={float(page.focal_offset_gt_vox.std()):.3f} vox"
    )

    # 5. Stateless 3D ancient ink counterfactual twins (T0 blank vs T1 carbon vs T3 sham)
    twins = simulate_ink_twins(
        ScrollPreset.CYLINDER_9UM,
        seed=42,
        ink_family=InkFamily.PURE_CARBON,
        interior_edge=128,
        exotic_family=None,
    )
    t0 = twins[InkTwinKind.T0_BLANK]
    t3 = twins[InkTwinKind.T3_ZERO_AMP_SHAM]
    sham_ok = bool(np.array_equal(t0.ct_interior_u8, t3.ct_interior_u8))
    print(f"Counterfactual sham bit-identical: {sham_ok}")


if __name__ == "__main__":
    main()
