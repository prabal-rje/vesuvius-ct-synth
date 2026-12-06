# Data and License Notice

All source code, C99 acceleration kernels, tests, CLI tools, and documentation sample figures in `vesuvius-ct-synth` are 100% procedural and released under the [MIT License](LICENSE).

## Zero Real Scan Data Bundled

This repository ships zero real Herculaneum papyrus CT scans, zero extracted donor texture arrays, and zero real-scroll derivatives. Every voxel across whole scrolls, multi-size 3D cubes, unrolled papyrus pages, and synthetic 3D ink twins is synthesized procedurally on the user's machine from analytical geometry, XPBD contact mechanics, 3D fiber models, Thomas-Pareto mineral grain laws, and synchrotron phase-contrast optics.

## External Synchrotron Geometry Presets

The two built-in scan presets (`cylinder_9um` at 9.362 um / 113 keV and `pancake_9um` at 8.640 um / 116 keV) use published synchrotron beamline optical parameters (voxel pitch, beam energy, propagation distance, Paganin delta/beta ratio, and Gaussian unsharp mask coefficients) inspired by open-access ESRF BM18 tomography scans released by the Vesuvius Challenge (<https://scrollprize.org/data>, CC-BY-NC 4.0). No real CT voxel values or files from those scans are included in or downloaded by this package.
