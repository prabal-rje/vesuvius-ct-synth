# Contributing to vesuvius-ct-synth

Thank you for contributing. This package is an MIT-licensed multi-scale synchrotron micro-CT simulator for rolled Herculaneum papyrus scrolls, multi-size 3D cubes, unrolled surfaces, and synthetic 3D ancient ink.

## What makes a strong pull request

- Improves physical fidelity (whole-scroll continuum folds, XPBD mechanics, 3D fiber material, mineral inclusions, synchrotron optics, or synthetic ink physics) while keeping ground-truth `wrap_id`, `ply`, `sdf_um`, and `normal_zyx` labels exact and shift-free.
- Preserves 100% procedural MIT-clean operation with zero bundled `CC-BY-NC 4.0` CT scan arrays and zero precompiled native binaries in Git.
- Includes quantitative before-and-after diagnostic metrics and sample contact sheets.

## Development checks

```bash
vesuvius-ct-synth build-native
ruff check src tests scripts docs/examples
pyright
pytest
```
