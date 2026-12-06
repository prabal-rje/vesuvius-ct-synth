# Architecture and Physics Pipeline

`vesuvius-ct-synth` unifies three tightly coupled procedural simulation engines under one `float64` coordinate architecture with pure C99 acceleration kernels.

## 1. Whole-Scroll Continuum Engine (`scroll/`, `scan/`, `views/`)

The whole-scroll engine models an entire rolled Herculaneum papyrus scroll as an immutable, compact parameter blob (`<= 4 MiB`) supporting constant-time spatial queries at any 3D world coordinate `(x_um, y_um, z_um)`.

- Parametric spiral stratigraphy models dozens of papyrus wraps with bilayer recto/verso plies, inter-sheet air gaps, kollesis glue seams, delamination pockets, and exterior carbonized margins.
- Invertible 3D continuum deformation stacks (`V5` folded-laminate engine) compose compact Rodrigues bends, oblique harmonic fold trains, planar kink-hinge slabs, radial packet compression warps, tears, and donor-backed 3D tetrahedral peeling ribbons with exact `Dual3` automatic differentiation for analytical Jacobian and surface normal calculation.
- Cross-scale direct box-integrated synchrotron rendering (`scan/pyramid.py`, `scan/scanner.py`, `scan/noise_tree.py`) evaluates 1D system marginal quadrature taps (`Q_k`) and a globally keyed dyadic Gaussian white-noise tree plus four cardinal cubic B-spline colored noise bands so coarse pyramid levels (`L5..L1`) obey exact `2x2x2` box-pooling coherence against `L0` without materializing full native volumes.
- `ScrollSampler` (`views/sampler.py`) exposes `.whole()`, `.box()`, `.pyramid()`, `.tile_chain()`, `.plane()`, `.grid()`, and `.page()` with an optional bounded GreedyDual-Size-Frequency disk cache (`BoundedScrollDiskCache`).

## 2. Local XPBD Dual-View Engine (`xpbd_mechanics.py`, `geometry.py`, `material.py`, `grains.py`, `acquisition.py`, `engine.py`)

For high-magnification local studies (`128^3` to `256^3`), the 23-parameter local physics engine simulates the full 3D object before acquisition:

- Z-marching Extended Position-Based Dynamics (`xpbd_kernel.c`) compresses and buckles a bilayer rod stack around rigid convex-polygon mineral grit obstacles with plastic hinge yielding, Weibull brittle cracking, and recto-verso delamination.
- Short-scale correlated surface crinkle and 3D `SO(3)` object rotation position the stack in scanner coordinates before analytical triangle-projection voxelization (`voxelize_kernel.c`) produces exact `wrap_id`, `ply`, `sdf_vox`, and `normal_zyx` labels.
- 3D orthogonal reed fiber tubes, porous pith matrix, and Thomas-Pareto sheet-bedded mineral clouds generate dual-channel `(phase, photoelectric)` attenuation volumes passed through a synchrotron Paganin phase-contrast and FBP acquisition chain (`ct_fbp_kernel.c`), followed by a single affine 8-bit window and matched `16x256x256` trilinear unrolled page extraction.

## 3. Stateless 3D Ancient Ink Engine (`ink/`)

The ink engine injects physical 3D attenuation deltas strictly before synchrotron acquisition (`I = W(R(mu_papyrus + delta_mu_ink) + n)`):

- Stateless counter-based evaluation (`ink/field.py`, `ink/strokes.py`, `ink/substances.py`, `ink/contaminants.py`, `ink/interactions.py`) models cursive/uncial stroke fields, pore-partitioned wicking into the recto surface, surviving dry caps, micro-fissure crackle, contact ghosting onto adjacent wraps, and non-ink mineral contaminants.
- Common-random-number counterfactual twinning (`render_inked_volume_and_twins`) renders blank (`T0`), realistic carbon (`T1`), exotic/perturbed (`T2`), zero-amplitude sham (`T3`), and off-sheet depth (`T4`) twins on the exact same 3D scene so detectors can be audited for label leakage and zero-signal false positives.

## 4. Portable C99 Kernel Compilation (`native/`, `native_build.py`)

Four standalone C99 kernels (`scroll_eval.c`, `voxelize_kernel.c`, `ct_fbp_kernel.c`, `xpbd_kernel.c`, plus eleven `scroll_*.h` headers) are shipped as MIT-licensed source files and compiled atomically on first use into `~/.cache/vesuvius-ct-synth/native/<platform>-<arch>/`. No compiled binaries are committed to Git.
