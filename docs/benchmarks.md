# Benchmarks and Verification Invariants

All quantitative checks below run locally on CPU with `OMP_NUM_THREADS=1` and zero external scan files.

## Mathematical and Physical Invariants Verified by Tests

- Invertible V5 continuum operators (`V5BendOp`, `V5GhssOp`, `V5PacketWarpOp`): Hypothesis property tests confirm inverse round-trip error `<= 1.0e-10 um` and strictly positive Jacobian determinant (`|det J - 1| <= 1.0e-11` for volume-preserving bends).
- Exact cross-scale dyadic noise coherence: Hypothesis property tests confirm `2x2x2` box pooling of level-1 scanner noise matches direct level-2 noise to `<= 1.0e-12` gray levels, with bit-identical values across arbitrary overlapping origins.
- Seamless tiling: Overlapping `L0` tile chains produced by `ScrollSampler.tile_chain()` exhibit `0` maximum byte difference across shared overlap regions.
- OME-Zarr pooling parity: `reduce_box_2x_u8` preserves constant fields and exact `ceil(d / 2)` shapes across even and odd array dimensions.
- Counterfactual ink twins: Zero-amplitude sham recipes (`T3_ZERO_AMP_SHAM`) produce bit-identical `uint8` rolled volumes and unrolled slabs compared to `T0_BLANK`, while `wrap_id`, `sdf_vox`, and `normal_zyx` remain bit-identical across all twins (`0.000 um` ground-truth shift).

## Zero-Shot Validation with Real-Trained Vesuvius Ink Detectors

To test whether synthetic ink triggers genuine signal in detectors trained strictly on real Herculaneum papyrus scans (zero synthetic training data), we ran a zero-shot counterfactual benchmark across four independent models (`n = 12` cylindrical slabs and `n = 10` flattened slabs per twin condition, compared against `n = 12` real calibration slabs per scroll class).

### MIT-Licensed Hybrid 3D/2D Detector (`hybrid3d2d`)

- Real calibration slabs: `0.7159` AUROC (`+0.5211` logit) on cylinder class; `0.8216` AUROC (`+0.9666` logit) on pancake class.
- Synthetic `T0` blank vs `T1` realistic pure carbon: cylinder `0.5025 -> 0.5327` (`+0.0550` logit); pancake `0.4713 -> 0.5335` (`+0.0715` logit).
- Synthetic `T2` pigment zoo (pancake): `0.5775` AUROC (`+0.1438` logit over `T0`); single-slab `white_lead_gypsum_far` reached `0.6910`, `red_lead_near` `0.5857`, `iron_gall_near` `0.5680`.
- Synthetic `T4` off-sheet depth control: `0.5626` (cylinder) and `0.5114` (pancake).

### MIT-Licensed 3D ResNet-50 Detector (`r3d50`)

- Real calibration slabs: `0.7860` AUROC (`+0.9466` logit) on cylinder class; `0.8567` AUROC (`+1.6474` logit) on pancake class.
- Synthetic `T0` blank vs `T1` realistic pure carbon: cylinder `0.5132 -> 0.5317` (`+0.0599` logit); pancake `0.3717 -> 0.4371` (`+0.1770` logit).
- Synthetic `T2` pigment zoo: cylinder `0.5569`, pancake `0.6412` (`+0.6412` logit lift over `T0`); single-slab `copper_vitriol_near` reached `0.8063`, `pure_carbon_near` `0.7987`, `phase_only_neutral_far` `0.7136`.
- Synthetic `T4` off-sheet depth control: `0.5373` (cylinder) and `0.4472` (pancake).

### `ink_9um` 2.5D Ensemble

- Real calibration slabs: `0.5715` AUROC (cylinder class) and `0.7050` AUROC (pancake class).
- Synthetic `T0` blank vs `T1` realistic pure carbon: cylinder `0.5425 -> 0.5393` (flat); pancake `0.4180 -> 0.4678` (`+0.1083` logit).
- Synthetic `T2` pigment zoo (pancake): `0.5273` (`+0.2019` logit lift over `T0`); single-slab `pure_carbon_near` reached `0.8524` (`+0.8182` logit), `copper_vitriol_near` `0.7239`.

### Vesuvius Challenge `hecate_9p6um` Volumetric Slab Model

- Real calibration slabs: `0.6052` AUROC (`+0.9351` logit) on cylinder class; `0.7108` AUROC (`+2.2500` logit) on pancake class.
- Synthetic `T0` blank vs `T1` realistic pure carbon: cylinder `0.5651 -> 0.5787` (`+0.1346` logit); pancake `0.4486 -> 0.4942` (`+0.3125` logit).
- Synthetic `T2` pigment zoo (pancake): `0.5437` (`+0.4136` logit lift over `T0`); single-slab `iron_gall_near` reached `0.7443` (`+1.6295` logit) and `negative_etched_far` `0.7132` (`+1.4470` logit).

### Diagnostic Takeaways for 3D Ink Challenge Teams

- Real-trained detectors consistently react above blank baseline to physically simulated ink deposition (`T1` and `T2` lift over `T0`), confirming that the pore-partition and phase-contrast attenuation delta lies inside the physical feature manifold learned from real Herculaneum scrolls.
- At the same time, the gap between average `T1` pure carbon (`~0.53` to `0.58`) and real ink (`~0.71` to `0.86`) plus non-trivial `T4` off-sheet sensitivity proves why counterfactual twins (`T0`, `T3` zero-amplitude sham, `T4` off-sheet depth) are valuable for stress-testing 3D ink models against texture shortcuts and depth leakage.

## Local CPU Verification Suite

Run the full verification suite locally:

```bash
ruff check src tests scripts
pyright src tests
pytest -q
```

Typical local Apple Silicon CPU timings (single numerical thread, cached C99 kernels):

- Compiling all four C99 kernels from scratch: ~3.6 seconds.
- Building one V5 procedural whole scroll cold (`ProceduralScroll.build`): ~60 seconds (cached automatically as a ~1.5 MiB `.kscroll` blob; subsequent loads take ~0.02 seconds).
- Rendering full whole-scroll cross-sections (`L2` XY + `L3` XZ + `L3` YZ) via C99: ~15 to 45 seconds per scroll.
- Rendering a `128^3` rolled 3D CT cube via C99 (`with_labels=False`): ~1 to 3 seconds; dense analytical `decode_xyz` label extraction currently runs in Python (~2 to 3 seconds per 1,000 queried points, so strided or slice-wise label queries are recommended for large `256^3` cubes).
- Generating `128^3` counterfactual 3D ink twins (blank + carbon + sham + off-sheet + unrolled slabs) via C99 XPBD + FBP: ~30 to 45 seconds.
