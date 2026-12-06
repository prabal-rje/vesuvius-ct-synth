# Quickstart Guide

This guide walks through installing `vesuvius-ct-synth`, compiling its C99 kernels, and generating data across every spatial granularity.

## 1. Environment Setup

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
vesuvius-ct-synth build-native
```

The `build-native` command compiles `scroll_eval.c`, `voxelize_kernel.c`, `ct_fbp_kernel.c`, and `xpbd_kernel.c` into `~/.cache/vesuvius-ct-synth/native/`. Subsequent runs load the cached shared libraries immediately.

## 2. Whole-Scroll Cross-Sections

Generate full axial XY (`L2`) and longitudinal XZ / sagittal YZ (`L3`) cuts for either morphology:

```bash
vesuvius-ct-synth whole-scroll --morphology cylinder --seed 9100 --out-dir outputs/cyl
vesuvius-ct-synth whole-scroll --morphology pancake --seed 9200 --out-dir outputs/pan
```

Each command saves lossless 8-bit grayscale PNGs (zero auto-contrast) alongside a compressed `.npz` bundle.

## 3. Rolled 3D CT Cubes of Any Size and Scale

Request cubes at any OME-Zarr pyramid level (`0` = native ~9 um, `1` = ~18 um, `2` = ~37 um, `3` = ~75 um) and any edge length (`64`, `128`, `192`, `256`):

```bash
vesuvius-ct-synth cube --morphology cylinder --level 2 --size 128 --out outputs/cube_l2.npz
vesuvius-ct-synth cube --morphology cylinder --level 0 --size 128 --out outputs/cube_l0.npz
```

The output `.npz` contains `ct_u8`, `wrap_id`, `ply`, `sdf_um`, `normal_zyx`, `u_um`, `v_um`, `crack`, `delam`, and `voxel_um`, accompanied by preview PNGs (`*.ct.png`, `*.wraps.png`, `*.ply.png`, `*.normals.png`).

## 4. Unrolled Papyrus Surface Slabs

Extract a `(D, H, W)` unrolled papyrus slab directly from a rolled scroll with synthetic segmentation drift and exact ground truth (`focal_offset_gt_vox`, `recto_depth_vox`, `verso_depth_vox`, `neighbor_wrap_mask`):

```bash
vesuvius-ct-synth surface --morphology cylinder --size 256 --depth 16 --drift 1.5 --out outputs/page.npz
```

These slabs pair directly with surface refocusing algorithms (such as `vesuvius-slab-refocus`) for quantitative focal-drift recovery benchmarks.

## 5. Stateless 3D Ancient Ink Twins

Generate matched counterfactual twins on one shared 3D papyrus scene:

```bash
vesuvius-ct-synth ink-twins --preset cylinder_9um --family pure_carbon --size 128 --seed 42 --out outputs/ink.npz
```

Ten historical pigment families are supported: `pure_carbon`, `trace_metallic_carbon`, `iron_gall`, `copper_vitriol`, `cinnabar`, `red_lead`, `ochre_clay`, `bone_black`, `white_lead_gypsum`, `negative_etched`, and `phase_only_neutral`.

To benchmark a 2.5D or 3D ink detector zero-shot on paired blank (`T0`), carbon (`T1`), iron-gall (`T2`), sham (`T3`), and off-sheet (`T4`) twins, start from `docs/examples/audit_detector_twins.py`:

```bash
python docs/examples/audit_detector_twins.py
```

## 6. Exporting to Vesuvius Challenge Viewers (VC3D, khartes, napari, Neuroglancer, Fiji)

Export any procedural 3D cube directly as a standard OME-Zarr v0.4 multiscale store (plus an optional multi-page 3D TIFF stack):

```bash
vesuvius-ct-synth export-zarr --morphology cylinder --level 0 --size 128 --levels 2 --also-tiff --out outputs/synth.zarr
```

Or export a complete VC3D `.volpkg` folder containing `config.json`, `volumes/ct.zarr/`, `volumes/wrap_id.zarr/`, `volumes/ply.zarr/`, `paths/wrap_gt/` (`.tifxyz` surface mesh), and `surface_slab.tif`:

```bash
vesuvius-ct-synth export-volpkg --morphology cylinder --level 0 --size 128 --with-gt --with-surface --out outputs/synth.volpkg
```

## 7. Regenerating Documentation Figures

```bash
python scripts/generate_samples.py
```

All five multi-granularity figures are written directly into `docs/images/`.
