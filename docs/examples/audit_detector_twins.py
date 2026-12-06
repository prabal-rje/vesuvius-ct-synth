"""Counterfactual ink-detector audit template (T0 blank, T1 carbon, T3 sham, T4 off-sheet).

Drop any 2.5D or 3D ink detector callback ``score_fn(slab_u8) -> score_2d`` into
``evaluate_detector_on_twins`` to measure zero-shot pixel AUROC, logit lift over
blank papyrus, zero-amplitude sham invariance (T0 == T3), and off-sheet depth leakage (T4).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth import InkFamily, InkTwinKind, ScrollPreset, simulate_ink_twins


def exact_pixel_auroc(scores: NDArray[np.float64], labels: NDArray[np.bool_]) -> float:
    """Compute exact Mann-Whitney pixel AUROC without external ML packages."""
    pos = scores[labels].ravel()
    neg = scores[~labels].ravel()
    if pos.size == 0 or neg.size == 0:
        return 0.5
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, order.size + 1, dtype=np.float64)
    sum_pos = float(np.sum(ranks[: pos.size]))
    u_stat = sum_pos - 0.5 * float(pos.size * (pos.size + 1))
    return u_stat / float(pos.size * neg.size)


def example_recto_contrast_scorer(slab_u8: NDArray[np.uint8]) -> NDArray[np.float64]:
    """Toy zero-dependency baseline scorer (replace with your PyTorch 2.5D/3D ink model)."""
    f = slab_u8.astype(np.float64)
    mid = f.shape[0] // 2
    return np.asarray(f[mid] - np.mean(f, axis=0), dtype=np.float64)


def evaluate_detector_on_twins(
    score_fn: Callable[[NDArray[np.uint8]], NDArray[np.float64]],
    *,
    preset: ScrollPreset = ScrollPreset.CYLINDER_9UM,
    ink_family: InkFamily = InkFamily.PURE_CARBON,
    seed: int = 42,
    interior_edge: int = 128,
) -> dict[str, float | bool]:
    """Audit ``score_fn`` on common-random-number counterfactual synthetic ink twins."""
    twins = simulate_ink_twins(
        preset,
        seed=seed,
        ink_family=ink_family,
        interior_edge=interior_edge,
        exotic_family=InkFamily.IRON_GALL,
    )
    t0 = twins[InkTwinKind.T0_BLANK]
    t1 = twins[InkTwinKind.T1_REALISTIC_CARBON]
    t2 = twins[InkTwinKind.T2_EXOTIC_PERTURBED]
    t3 = twins[InkTwinKind.T3_ZERO_AMP_SHAM]
    t4 = twins[InkTwinKind.T4_OFF_SHEET_DEPTH]
    assert t0.unrolled_slab_u8 is not None and t1.unrolled_slab_u8 is not None
    assert t2.unrolled_slab_u8 is not None and t3.unrolled_slab_u8 is not None
    assert t4.unrolled_slab_u8 is not None and t1.unrolled_written_cov is not None
    assert t2.unrolled_written_cov is not None

    mask_t1 = t1.unrolled_written_cov >= 0.35
    mask_t2 = t2.unrolled_written_cov >= 0.35
    s0 = score_fn(t0.unrolled_slab_u8)
    s1 = score_fn(t1.unrolled_slab_u8)
    s2 = score_fn(t2.unrolled_slab_u8)
    s3 = score_fn(t3.unrolled_slab_u8)
    s4 = score_fn(t4.unrolled_slab_u8)

    return {
        "sham_bit_identical": bool(np.array_equal(s0, s3)),
        "t0_blank_auroc": round(exact_pixel_auroc(s0, mask_t1), 4),
        "t1_carbon_auroc": round(exact_pixel_auroc(s1, mask_t1), 4),
        "t2_iron_gall_auroc": round(exact_pixel_auroc(s2, mask_t2), 4),
        "t4_off_sheet_auroc": round(exact_pixel_auroc(s4, mask_t1), 4),
    }


if __name__ == "__main__":
    print(evaluate_detector_on_twins(example_recto_contrast_scorer))
