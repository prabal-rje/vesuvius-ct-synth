# vesuvius-ct-synth

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![Discord](https://img.shields.io/discord/1079907749569237093.svg?logo=discord&style=flat-square)](https://discord.com/invite/V4fJhvtaQn)

Multi-scale procedural synchrotron micro-CT simulator for rolled Herculaneum papyrus scrolls, multi-size 3D cubes, unrolled papyrus surfaces, and synthetic 3D ancient ink.

Every voxel and every ground-truth label is computed procedurally in `float64` with C99 acceleration kernels and zero external CT scan files.

- Whole rolled scrolls in cylindrical and flattened pancake morphologies (XY axial, XZ longitudinal, YZ sagittal cuts across pyramid levels `L5` to `L0`).
- Seamless cross-scale zoom continuity and exact `2x2x2` box-pooling coherence from macro cross-sections down to ~9 um native resolution with zero tile seams.
- Arbitrary-size 3D rolled cubes (`64^3`, `128^3`, `192^3`, `256^3`) paired with exact analytical 3D ground truth (`wrap_id`, `ply`, `sdf_um`, `normal_zyx`, `u_um`, `v_um`, `crack`, `delam`, `hinge`).
- Matched unrolled `16x256x256` papyrus surface slabs with orthogonal reed fibers, pith pores, mineral grains, and exact `focal_offset_gt_vox` supervision.
- Stateless 3D ancient ink simulation across ten historical pigment families with counterfactual twins (`T0_BLANK`, `T1_REALISTIC_CARBON`, `T2_EXOTIC_PERTURBED`, `T3_ZERO_AMP_SHAM`, `T4_OFF_SHEET_DEPTH`).
- Direct viewer-ready export to OME-Zarr v0.4 (`.zarr`), multi-page 3D TIFF stacks (`.tif`), native VC3D `.tifxyz` surface meshes, and complete VC3D `.volpkg` bundles with zero extra dependencies (accepted directly by VC3D / `volume-cartographer`, `khartes`, `napari`, `neuroglancer`, and Fiji/ImageJ).
- Verified zero-shot signal in real-trained Vesuvius ink detectors (`hecate_9p6um`, `ink_9um`, and MIT-licensed 3D/2D architectures), with consistent positive lift over blank papyrus and single-slab pixel AUROC up to `0.74` to `0.85` on stronger `NEAR`-tier carbon and metallic ink perturbations (see [Zero-Shot Real-Trained Ink Detector Response](#zero-shot-real-trained-ink-detector-response)).

## Entrypoints

- `vesuvius-ct-synth build-native` pre-compiles all four pure C99 acceleration kernels into the user cache directory.
- `vesuvius-ct-synth whole-scroll` renders full-scroll XY, XZ, and YZ cuts for cylindrical or pancake scroll recipes.
- `vesuvius-ct-synth cube` extracts an arbitrary-size rolled 3D CT cube at any pyramid level with exact analytical 3D ground truth.
- `vesuvius-ct-synth surface` unrolls a `(D, H, W)` papyrus surface slab from a rolled scroll with exact focal-offset and recto/verso depth ground truth.
- `vesuvius-ct-synth ink-twins` generates matched counterfactual 3D CT and unrolled surface ink twins with exact stroke coverage masks.
- `vesuvius-ct-synth export-zarr` writes standard OME-Zarr v0.4 multiscale pyramids (and optional 3D TIFF stacks) directly openable in VC3D, `khartes`, `napari`, `neuroglancer`, and Fiji.
- `vesuvius-ct-synth export-volpkg` writes a complete VC3D `.volpkg` bundle containing OME-Zarr CT, exact analytical `wrap_id` and `ply` OME-Zarr volumes, a native `.tifxyz` ground-truth surface mesh, and a 3D TIFF slab.
- `python scripts/generate_samples.py` reproduces all five multi-granularity figures in `docs/images/`.

## Installation

Requires Python 3.12+, `numpy`, `scipy`, and a standard C99 compiler (`clang`, `cc`, or `gcc`).

```bash
git clone https://github.com/prabal-rje/vesuvius-ct-synth.git
cd vesuvius-ct-synth
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
vesuvius-ct-synth build-native
```

Compiled shared libraries are cached automatically in `~/.cache/vesuvius-ct-synth/native/` (override with `VESUVIUS_CT_SYNTH_CACHE`). No precompiled binaries are stored in the repository.

## Quickstart

### Command Line

```bash
# 1. Full whole-scroll cross-sections (L2 XY + L3 XZ/YZ)
vesuvius-ct-synth whole-scroll --morphology cylinder --seed 9100 --out-dir outputs/whole

# 2. Multi-size rolled 3D CT cubes with exact analytical ground truth
vesuvius-ct-synth cube --morphology cylinder --level 2 --size 128 --out outputs/cube_L2_128.npz
vesuvius-ct-synth cube --morphology cylinder --level 0 --size 128 --out outputs/cube_L0_128.npz

# 3. Unrolled 16x256x256 papyrus surface slab with exact focal-offset GT
vesuvius-ct-synth surface --morphology cylinder --size 256 --depth 16 --drift 1.5 --out outputs/page.npz

# 4. Counterfactual 3D CT and unrolled surface ancient ink twins
vesuvius-ct-synth ink-twins --preset cylinder_9um --family pure_carbon --size 128 --out outputs/ink.npz

# 5. Viewer-ready OME-Zarr v0.4 and VC3D .volpkg export (VC3D, khartes, napari, Fiji)
vesuvius-ct-synth export-zarr --morphology cylinder --level 0 --size 128 --also-tiff --out outputs/synth.zarr
vesuvius-ct-synth export-volpkg --morphology cylinder --level 0 --size 128 --with-gt --with-surface --out outputs/synth.volpkg
```

### Python SDK

See [docs/examples/multiscale_sdk_example.py](docs/examples/multiscale_sdk_example.py) for a runnable end-to-end script.

```python
from vesuvius_ct_synth import (
    GeometryVersion,
    InkFamily,
    MorphologyFamily,
    ScrollPreset,
    build_scroll,
    render_whole_scroll_slices,
    sample_cube,
    sample_unrolled_surface,
    simulate_ink_twins,
)

scroll, sampler = build_scroll(MorphologyFamily.CYLINDER, seed=9100, geometry=GeometryVersion.V5)
slices = render_whole_scroll_slices(scroll, level_xy=2, level_side=3)
cube_l0 = sample_cube(sampler, level=0, shape_zyx=(128, 128, 128), with_labels=True)
page = sample_unrolled_surface(sampler, shape_duv=(16, 256, 256), drift_amp_vox=1.5)
twins = simulate_ink_twins(ScrollPreset.CYLINDER_9UM, seed=42, ink_family=InkFamily.PURE_CARBON)
```

## Sample Results

Every image below is 100% procedural (MIT licensed) and reproduced directly by `python scripts/generate_samples.py`.

### 1. Whole Procedural Scrolls (Cylinder and Flattened Pancake)

Full axial XY (`L2`, ~35 to 37 um) and longitudinal XZ / sagittal YZ (`L3`, ~69 to 75 um) cross-sections from unified continuous V5 scroll models, including multi-lobed buckling, central crushed clefts, kinks, ribbons, and flat-face stratigraphy.

![Whole procedural scrolls overview](docs/images/whole_scroll_multiscale_overview.png)

### 2. Continuous Scale Cascade (Whole Scroll L4 to Native L0, Tile Seam, and Unrolled Page)

One physical sheet landmark traced continuously from whole-scroll `L4` (~150 um) through `L3`, `L2`, `L1`, and native `L0` (~9 um), into a bit-identical overlapping tile seam (`0` byte difference) and an unrolled `16x128x128` surface slab centered on the exact same coordinate.

![Single-landmark multi-scale cascade](docs/images/scale_cascade_whole_to_l0.png)

### 3. Varying Cube Sizes and Resolutions with Exact Analytical 3D Ground Truth

Rolled 3D crops spanning `L2` 128-voxel regional blocks (4.8 mm), `L1` 192-voxel mesoscale cubes (3.6 mm), `L0` 256-voxel native cubes (2.4 mm), and `L0` 64-voxel tight patches (0.6 mm), paired with analytical `wrap_id`, `ply` compartment segmentation, and 3D unit `normal_zyx` labels.

![Multi-size cubes and analytical 3D ground truth](docs/images/multiscale_cubes_and_exact_gt.png)

### 4. Matched XPBD Dual-View (Rolled 3D Cube and Unrolled 16x256x256 Papyrus Surface)

Single-object 23-parameter XPBD bilayer mechanics simulation rendered simultaneously as a `224^3` rolled 3D synchrotron CT cube (XY, XZ, YZ, and exact `wrap_id`) and its matched unrolled `16x256x256` papyrus surface slab showing orthogonal recto/verso reed fibers, pith pores, delamination pockets, and mineral grains.

![Matched XPBD dual-view rolled and unrolled surface](docs/images/dual_view_rolled_and_unrolled_surface.png)

### 5. Stateless 3D Ancient Ink Counterfactual Twins

Exact common-random-number counterfactual twins comparing `T0` blank papyrus against `T1` realistic pure carbon ink and `T2` iron-gall ink on both unrolled recto surfaces and rolled 3D cross-sections, with verified bit-identical `T0 == T3` zero-amplitude sham controls and exact `0.000 um` ground-truth invariance.

![Stateless 3D ancient ink counterfactual twins](docs/images/synthetic_3d_ink_twins.png)

### Zero-Shot Real-Trained Ink Detector Response

Four neural ink detectors trained exclusively on real Herculaneum papyrus scans (never on synthetic data) were evaluated zero-shot on counterfactual synthetic twins (`T0` blank vs `T1` realistic pure carbon vs `T2` pigment perturbations vs `T4` off-sheet depth controls), including Vesuvius Challenge's `hecate_9p6um` volumetric slab model, an `ink_9um` ensemble, and two MIT-licensed 3D/2D architectures (`hybrid3d2d` and `r3d50`).

- On flattened-scroll (`pancake_9um`) twins, all four real-trained detectors showed positive directional lift from `T0` blank to `T1` realistic pure carbon (`+0.046` to `+0.065` pixel AUROC; `+0.072` to `+0.313` mean logit shift) and stronger response on `T2` pigment perturbations (up to `0.641` mean AUROC across `T2` slabs for `r3d50`, a `+0.270` lift over blank).
- On stronger `NEAR`-tier single-slab pigment checks, zero-shot pixel AUROC reached `0.852` (`pure_carbon_near` on `ink_9um`), `0.806` (`copper_vitriol_near` on `r3d50`), `0.799` (`pure_carbon_near` on `r3d50`), and `0.744` (`iron_gall_near` on `hecate_9p6um`).
- Crucially for 3D ink research, average zero-shot `T1` realistic carbon AUROC remained modest (`0.437` to `0.579` versus `0.572` to `0.857` on real calibration slabs), and `T4` off-sheet controls triggered nonzero response (`0.447` to `0.563`). Full per-model measurements are documented in [docs/benchmarks.md](docs/benchmarks.md), and a drop-in audit harness for your own 2.5D/3D detector is provided in [docs/examples/audit_detector_twins.py](docs/examples/audit_detector_twins.py).

### Potential Uses for the 3D Ink Detection Challenge

Because all generated cubes and ink twins are 100% procedural (zero overlap with reserved evaluation scroll regions) and already trigger measurable responses in real-trained Vesuvius ink detectors, teams working on direct 3D ink detection can use this package in three concrete ways:

- Recto, verso, and winding localization pretraining: train 3D surface-aware backbones on arbitrary `L0` to `L2` rolled cubes (`64^3` to `256^3`) with exact `wrap_id`, `ply`, `sdf_um`, and `normal_zyx` labels to constrain where 3D ink predictions are permitted to appear.
- Controlled 3D ink pretraining and data augmentation: generate volumetric rolled 3D ink volumes alongside unrolled twins at `NEAR` and `REALISTIC` pigment tiers without risking reserved-scroll contamination.
- Counterfactual shortcut auditing: run candidate 2.5D or 3D ink models through [docs/examples/audit_detector_twins.py](docs/examples/audit_detector_twins.py) to check paired `T1 - T0` lift, verify exact `T0 == T3` zero-amplitude invariance, and catch `T4` off-sheet depth leakage before spending GPU hours on full-scroll inference.

## Honest Limitations

Synthetic micro-CT volumes are a controlled testbed and training complement, not a replacement for real Herculaneum papyrus scans.

- Real carbonized Herculaneum scrolls exhibit extreme localized crushing, fused carbonized blocks, mud-infilled collapse cavities, and scanning artifacts that remain harder than procedural continuum folds.
- Synthetic pure carbon ink contrast is subtle by design (often only a few gray levels in 8-bit space) and models idealized stroke geometry and pore-partition physics; models trained solely on synthetic ink will not generalize to real scrolls without real-scroll domain data or fine-tuning.
- Full `256^3` native `L0` rendering and 23-parameter XPBD dual-view volumes take seconds to tens of seconds on CPU; use `BoundedScrollDiskCache` and coarse-to-fine sampling for large training pipelines.
- C99 compilation on first run requires a local C compiler (`clang`, `cc`, or `gcc`) with POSIX threads support (`pthreads`).

## Documentation

- [Quickstart guide](docs/quickstart.md)
- [Architecture and physics pipeline](docs/architecture.md)
- [Benchmarks and verification invariants](docs/benchmarks.md)
- [Data and license notice](DATA_NOTICE.md)
- [Contributing guidelines](CONTRIBUTING.md)

## Related Standalone Tools

- [vesuvius-slab-refocus](https://github.com/prabal-rje/vesuvius-slab-refocus): pure-CT surface slab refocusing via global Ishikawa min-cut and cubic B-spline polish (pairs directly with `vesuvius-ct-synth surface` slabs).
- [vesuvius-bilayer-unroll](https://github.com/prabal-rje/vesuvius-bilayer-unroll): pure-CT multi-scale coupled bilayer HMM unrolling with VC3D `.tifxyz` export.

## License

Released under the [MIT License](LICENSE). See [DATA_NOTICE.md](DATA_NOTICE.md) for license boundaries regarding external synchrotron scan parameters.
