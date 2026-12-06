"""Bounded ScrollDiskCache and unified multi-scale ScrollSampler/ScrollStreamDataset."""

from __future__ import annotations

from vesuvius_ct_synth.views.cache import (
    DEFAULT_CACHE_CAP_BYTES,
    DEFAULT_SCROLL_CACHE_ROOT,
    MIN_FREE_SSD_BYTES,
    BoundedScrollDiskCache,
    CacheEntryRecord,
    DiskCacheStats,
    ScrollArtifactKind,
    ScrollCacheKey,
    compute_engine_source_epoch,
    gdsf_priority,
)
from vesuvius_ct_synth.views.sampler import (
    CANONICAL_BRICK_EDGE,
    BoxSample,
    HardCaseTag,
    PlaneSample,
    PyramidSample,
    RegionDifficulty,
    ScrollSampler,
    ScrollStreamDataset,
    TileChainSample,
    UnrolledPageSample,
    VoxelLabels,
    decode_labels_for_coords,
)

__all__ = [
    "BoundedScrollDiskCache",
    "BoxSample",
    "CANONICAL_BRICK_EDGE",
    "CacheEntryRecord",
    "DEFAULT_CACHE_CAP_BYTES",
    "DEFAULT_SCROLL_CACHE_ROOT",
    "DiskCacheStats",
    "HardCaseTag",
    "MIN_FREE_SSD_BYTES",
    "PlaneSample",
    "PyramidSample",
    "RegionDifficulty",
    "ScrollArtifactKind",
    "ScrollCacheKey",
    "ScrollSampler",
    "ScrollStreamDataset",
    "TileChainSample",
    "UnrolledPageSample",
    "VoxelLabels",
    "compute_engine_source_epoch",
    "decode_labels_for_coords",
    "gdsf_priority",
]
