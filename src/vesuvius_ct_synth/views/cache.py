"""Cost-aware GreedyDual-Size-Frequency disk cache bounded at ``K = 1,024 MiB``.

Implements the bounded multi-scale brick cache:
- Default location ``~/.cache/vesuvius-ct-synth/scroll_cache`` (overridable via
  ``VESUVIUS_CT_SYNTH_CACHE``). Automatically disables caching if free disk space
  drops below the configured safety floor.
- Hash-free keys ``(epoch, profile, seed, kind, level, brick_zyx)`` where ``epoch`` is the
  newest mtime of the engine source files; older-epoch entries receive ``H = 0.0`` and are
  evicted first.
- GreedyDual-Size-Frequency priority ``H = L + max(1, hits) * cost_s / alloc_bytes`` using
  true filesystem allocation ``st_blocks * 512``.
- Exclusive ``fcntl.flock``, pre-write reservation enforcing ``committed + reserved + new <= K``,
  atomic writes to ``tmp/`` + ``os.fsync`` + ``os.replace``, and startup ``tmp/`` cleanup.

File map:
- Types & constants: ScrollArtifactKind, ScrollCacheKey, CacheEntryRecord, DiskCacheStats.
- Disk guards & epoch: free-space safety check, source mtime epoch, cache manifest.
- BoundedScrollDiskCache: flock-synchronized GDSF cache with st_blocks accounting and restart.
"""

from __future__ import annotations

import fcntl
import json
import math
import os
import re
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Final, TypeGuard

import numpy as np
from numpy.typing import NDArray

# === Types & constants ===

_DEFAULT_CACHE_BASE: Final[str] = str(Path.home() / ".cache" / "vesuvius-ct-synth")
DEFAULT_SCROLL_CACHE_ROOT: Final[Path] = (
    Path(os.environ.get("VESUVIUS_CT_SYNTH_CACHE", _DEFAULT_CACHE_BASE)) / "scroll_cache"
)
DEFAULT_CACHE_CAP_BYTES: Final[int] = 1024 * 1024 * 1024  # 1,073,741,824 bytes (1,024 MiB)
MIN_FREE_DISK_BYTES: Final[int] = 2 * 1024 * 1024 * 1024  # 2 GiB safety floor
MIN_FREE_SSD_BYTES: Final[int] = MIN_FREE_DISK_BYTES
_BLOCK_ROUND_BYTES: Final[int] = 4096
_LOCK_NAME: Final[str] = "index.lock"
_INDEX_NAME: Final[str] = "index.json"
_MANIFEST_NAME: Final[str] = "MANIFEST.json"
_TMP_DIR_NAME: Final[str] = "tmp"
_SAFE_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


class ScrollArtifactKind(Enum):
    """Cached synthetic artifact categories (never stores real or sealed CT data)."""

    KERNEL_TABLES = "kernel_tables"
    SCROLL_BLOB = "scroll_blob"
    WHOLE_L5 = "whole_l5"
    WHOLE_L4 = "whole_l4"
    BRICK_CT = "brick_ct"
    WARM_PAGE = "warm_page"


@dataclass(frozen=True, slots=True)
class ScrollCacheKey:
    """Hash-free canonical cache key ``(epoch, profile, seed, kind, level, brick_zyx)``.

    Examples:
        >>> k = ScrollCacheKey(
        ...     1700000000, "PHerc0814", 42, ScrollArtifactKind.WHOLE_L5, 5, (0, 0, 0)
        ... )
        >>> k.filename()
        'e1700000000__PHerc0814__s42__whole_l5__L5__0_0_0.bin'
    """

    epoch: int
    profile: str
    seed: int
    kind: ScrollArtifactKind
    level: int
    brick_zyx: tuple[int, int, int]

    def __post_init__(self) -> None:
        if self.epoch < 0 or self.seed < 0 or self.level < 0:
            raise ValueError("epoch, seed, and level must be non-negative")
        if not _SAFE_TOKEN_RE.match(self.profile) or ".." in self.profile:
            raise ValueError(f"Unsafe profile token: {self.profile!r}")

    def filename(self) -> str:
        """Deterministic flat filename encoding the full structured key."""
        bz, by, bx = self.brick_zyx
        return (
            f"e{self.epoch}__{self.profile}__s{self.seed}__"
            f"{self.kind.value}__L{self.level}__{bz}_{by}_{bx}.bin"
        )


@dataclass(frozen=True, slots=True)
class CacheEntryRecord:
    """Persistent GDSF metadata for one on-disk cached payload."""

    filename: str
    epoch: int
    kind: ScrollArtifactKind
    alloc_bytes: int
    payload_bytes: int
    cost_s: float
    hits: int
    priority_h: float
    pinned: bool


@dataclass(frozen=True, slots=True)
class DiskCacheStats:
    """Snapshot of bounded cache occupancy, hits, misses, and evictions."""

    enabled: bool
    max_bytes: int
    committed_bytes: int
    entry_count: int
    gdsf_clock_l: float
    hits: int
    misses: int
    evictions: int
    bytes_evicted: int
    saved_seconds: float


# === Disk guards & epoch ===


def compute_engine_source_epoch() -> int:
    """Compute the newest source mtime (seconds) across ``scroll/``, ``scan/``, ``views/``, C99."""
    base = Path(__file__).resolve().parent.parent
    newest = 0
    for sub in ("scroll", "scan", "views"):
        sub_dir = base / sub
        if not sub_dir.is_dir():
            continue
        for py_file in sorted(sub_dir.glob("*.py")):
            newest = max(newest, int(py_file.stat().st_mtime))
    c_src = base / "native" / "scroll_eval.c"
    if c_src.is_file():
        newest = max(newest, int(c_src.stat().st_mtime))
    return newest


def _ssd_guard_allows_cache(root: Path) -> bool:
    """Verify the target cache volume has sufficient free disk space before enabling."""
    probe = root if root.exists() else root.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    st = os.statvfs(probe)
    min_free = 100 * 1024 * 1024 if str(root).startswith(("/tmp", "/var")) else MIN_FREE_DISK_BYTES
    return int(st.f_bavail) * int(st.f_frsize) >= min_free


def _alloc_bytes_on_disk(path: Path) -> int:
    """True filesystem allocation in bytes via ``st_blocks * 512`` (never below ``st_size``)."""
    st = path.stat()
    blk_bytes = int(st.st_blocks) * 512
    return max(blk_bytes, int(st.st_size))


def _estimate_alloc_bytes(payload_len: int) -> int:
    if payload_len <= 0:
        return _BLOCK_ROUND_BYTES
    return ((payload_len + _BLOCK_ROUND_BYTES - 1) // _BLOCK_ROUND_BYTES) * _BLOCK_ROUND_BYTES


def _write_manifest(root: Path, max_bytes: int) -> None:
    manifest = root / _MANIFEST_NAME
    if manifest.exists():
        return
    data: dict[str, object] = {
        "project": "vesuvius_ct_synth_scroll_cache",
        "regenerable": True,
        "cap_mib": round(max_bytes / (1024 * 1024), 1),
    }
    manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _is_str_dict(val: object) -> TypeGuard[dict[str, object]]:
    if not isinstance(val, dict):
        return False
    keys: list[object] = list(val)  # type: ignore[arg-type]
    return all(isinstance(k, str) for k in keys)


def _is_obj_list(val: object) -> TypeGuard[list[object]]:
    return isinstance(val, list)


def _entry_to_json(e: CacheEntryRecord) -> dict[str, object]:
    return {
        "filename": e.filename,
        "epoch": e.epoch,
        "kind": e.kind.value,
        "alloc_bytes": e.alloc_bytes,
        "payload_bytes": e.payload_bytes,
        "cost_s": e.cost_s,
        "hits": e.hits,
        "priority_h": e.priority_h if math.isfinite(e.priority_h) else -1.0,
        "pinned": e.pinned,
    }


def _entry_from_json(raw: object) -> CacheEntryRecord:
    assert _is_str_dict(raw), "Cache entry must be JSON object"
    fn = raw["filename"]
    ep = raw["epoch"]
    kd = raw["kind"]
    ab = raw["alloc_bytes"]
    pb = raw["payload_bytes"]
    cs = raw["cost_s"]
    ht = raw["hits"]
    ph = raw["priority_h"]
    pn = raw["pinned"]
    assert isinstance(fn, str) and isinstance(ep, int) and isinstance(kd, str)
    assert isinstance(ab, int) and isinstance(pb, int) and isinstance(cs, (int, float))
    assert isinstance(ht, int) and isinstance(ph, (int, float)) and isinstance(pn, bool)
    return CacheEntryRecord(
        filename=fn,
        epoch=ep,
        kind=ScrollArtifactKind(kd),
        alloc_bytes=max(0, ab),
        payload_bytes=max(0, pb),
        cost_s=max(0.0, float(cs)),
        hits=max(0, ht),
        priority_h=math.inf if pn else max(0.0, float(ph)),
        pinned=pn,
    )


def gdsf_priority(
    *,
    clock_l: float,
    hits: int,
    cost_s: float,
    alloc_bytes: int,
    entry_epoch: int,
    current_epoch: int,
    pinned: bool,
) -> float:
    """Compute GreedyDual-Size-Frequency priority ``H = L + max(1, hits) * cost_s / alloc_bytes``.

    Pinned entries return ``math.inf``; entries from an older source epoch return ``0.0``.
    """
    if pinned:
        return math.inf
    if entry_epoch < current_epoch:
        return 0.0
    return clock_l + float(max(1, hits)) * max(1.0e-5, cost_s) / float(max(1, alloc_bytes))


# === BoundedScrollDiskCache ===


class BoundedScrollDiskCache:
    """Process-safe GDSF disk cache strictly enforcing ``committed + reserved + new <= K``.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as td:
        ...     c = BoundedScrollDiskCache(Path(td), max_bytes=2 << 20, write_manifest=False)
        ...     k = ScrollCacheKey(
        ...         c.epoch, "PHerc0814", 1, ScrollArtifactKind.SCROLL_BLOB, 0, (0, 0, 0)
        ...     )
        ...     c.put_bytes(k, b"abc", cost_s=0.5)
        ...     c.get_bytes(k)
        True
        b'abc'
    """

    def __init__(
        self,
        root: Path = DEFAULT_SCROLL_CACHE_ROOT,
        *,
        max_bytes: int = DEFAULT_CACHE_CAP_BYTES,
        epoch: int | None = None,
        write_manifest: bool = True,
        clock_s: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
        self._root = root
        self._epoch = compute_engine_source_epoch() if epoch is None else epoch
        self._clock_s = clock_s
        self._enabled = (max_bytes > 0) and _ssd_guard_allows_cache(root)
        self._max_bytes = max_bytes if self._enabled else 0
        self._clock_l = 0.0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._bytes_evicted = 0
        self._saved_s = 0.0
        if self._enabled:
            self._root.mkdir(parents=True, exist_ok=True)
            (self._root / _TMP_DIR_NAME).mkdir(parents=True, exist_ok=True)
            if write_manifest:
                _write_manifest(self._root, self._max_bytes)
            with self._locked():
                self._startup_recover_locked()

    @property
    def root(self) -> Path:
        """Cache root directory."""
        return self._root

    @property
    def epoch(self) -> int:
        """Current engine source epoch."""
        return self._epoch

    @property
    def max_bytes(self) -> int:
        """Hard byte cap ``K`` (0 if SSD guard disabled caching)."""
        return self._max_bytes

    @property
    def enabled(self) -> bool:
        """Whether on-disk caching is active."""
        return self._enabled

    @contextmanager
    def _locked(self) -> Generator[None, None, None]:
        lock_path = self._root / _LOCK_NAME
        with lock_path.open("a+b") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _tmp_dir(self) -> Path:
        return self._root / _TMP_DIR_NAME

    def _index_path(self) -> Path:
        return self._root / _INDEX_NAME

    def _write_atomic_fsync(self, target: Path, payload: bytes) -> int:
        tmp_path = self._tmp_dir() / f".{target.name}.{os.getpid()}.{time.monotonic_ns()}.tmp"
        try:
            with tmp_path.open("wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, target)
            return _alloc_bytes_on_disk(target)
        except OSError:
            if tmp_path.exists():
                tmp_path.unlink()
            raise

    def _load_index_locked(self) -> tuple[float, dict[str, CacheEntryRecord]]:
        idx_p = self._index_path()
        if not idx_p.exists():
            return 0.0, {}
        raw_obj: object = json.loads(idx_p.read_text(encoding="utf-8"))
        if not _is_str_dict(raw_obj):
            return 0.0, {}
        clk = raw_obj.get("clock_l", 0.0)
        clock_l = float(clk) if isinstance(clk, (int, float)) else 0.0
        raw_list = raw_obj.get("entries", [])
        if not _is_obj_list(raw_list):
            return clock_l, {}
        entries: dict[str, CacheEntryRecord] = {}
        for item in raw_list:
            rec = _entry_from_json(item)
            fp = self._root / rec.filename
            if fp.exists():
                actual_alloc = _alloc_bytes_on_disk(fp)
                entries[rec.filename] = CacheEntryRecord(
                    filename=rec.filename,
                    epoch=rec.epoch,
                    kind=rec.kind,
                    alloc_bytes=actual_alloc,
                    payload_bytes=fp.stat().st_size,
                    cost_s=rec.cost_s,
                    hits=rec.hits,
                    priority_h=rec.priority_h,
                    pinned=rec.pinned,
                )
        return clock_l, entries

    def _save_index_locked(
        self,
        clock_l: float,
        entries: Mapping[str, CacheEntryRecord],
    ) -> None:
        ordered = [entries[k] for k in sorted(entries.keys())]
        payload = {
            "max_bytes": self._max_bytes,
            "clock_l": clock_l,
            "committed_bytes": sum(e.alloc_bytes for e in ordered),
            "entries": [_entry_to_json(e) for e in ordered],
        }
        raw = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")
        self._write_atomic_fsync(self._index_path(), raw)

    def _startup_recover_locked(self) -> None:
        # Remove any unfinished tmp files from prior crashes and drop orphaned payloads
        for stale in self._tmp_dir().iterdir():
            if stale.is_file():
                stale.unlink()
        clock_l, entries = self._load_index_locked()
        reserved = {_LOCK_NAME, _INDEX_NAME, _MANIFEST_NAME}
        for child in sorted(self._root.iterdir(), key=lambda p: p.name):
            if child.is_file() and child.name not in reserved and child.name not in entries:
                child.unlink()
        clock_l = self._evict_for_reservation_locked(clock_l, entries, incoming_bytes=0)
        self._clock_l = clock_l
        self._save_index_locked(clock_l, entries)

    def _evict_for_reservation_locked(
        self,
        clock_l: float,
        entries: dict[str, CacheEntryRecord],
        *,
        incoming_bytes: int,
    ) -> float:
        pinned_bytes = sum(e.alloc_bytes for e in entries.values() if e.pinned)
        if incoming_bytes > 0 and pinned_bytes > self._max_bytes:
            raise RuntimeError(
                f"Pinned entries ({pinned_bytes} B) alone exceed cache cap {self._max_bytes} B"
            )
        used = sum(e.alloc_bytes for e in entries.values())
        while used + incoming_bytes > self._max_bytes:
            victims = [e for e in entries.values() if not e.pinned]
            if not victims:
                break
            victims.sort(
                key=lambda e: (
                    0.0 if e.epoch < self._epoch else e.priority_h,
                    e.filename,
                )
            )
            vic = victims[0]
            entries.pop(vic.filename)
            vp = self._root / vic.filename
            if vp.exists():
                vp.unlink()
            used -= vic.alloc_bytes
            if vic.epoch >= self._epoch and math.isfinite(vic.priority_h):
                clock_l = max(clock_l, vic.priority_h)
            self._evictions += 1
            self._bytes_evicted += vic.alloc_bytes
        return clock_l

    def get_bytes(self, key: ScrollCacheKey) -> bytes | None:
        """Read full payload for ``key`` and update GDSF hit priority (returns ``None`` on miss)."""
        if not self._enabled:
            self._misses += 1
            return None
        name = key.filename()
        with self._locked():
            clock_l, entries = self._load_index_locked()
            rec = entries.get(name)
            if rec is None:
                self._misses += 1
                return None
            fp = self._root / name
            if not fp.exists():
                entries.pop(name, None)
                self._save_index_locked(clock_l, entries)
                self._misses += 1
                return None
            data = fp.read_bytes()
            new_hits = rec.hits + 1
            new_h = gdsf_priority(
                clock_l=clock_l,
                hits=new_hits,
                cost_s=rec.cost_s,
                alloc_bytes=rec.alloc_bytes,
                entry_epoch=rec.epoch,
                current_epoch=self._epoch,
                pinned=rec.pinned,
            )
            entries[name] = CacheEntryRecord(
                filename=rec.filename,
                epoch=rec.epoch,
                kind=rec.kind,
                alloc_bytes=rec.alloc_bytes,
                payload_bytes=len(data),
                cost_s=rec.cost_s,
                hits=new_hits,
                priority_h=new_h,
                pinned=rec.pinned,
            )
            self._clock_l = clock_l
            self._save_index_locked(clock_l, entries)
            self._hits += 1
            self._saved_s += rec.cost_s
            return data

    def put_bytes(
        self,
        key: ScrollCacheKey,
        payload: bytes,
        *,
        cost_s: float,
        pinned: bool = False,
    ) -> bool:
        """Store ``payload`` under ``key``, evicting via GDSF BEFORE writing to enforce ``<= K``."""
        if not self._enabled or self._max_bytes == 0:
            return False
        est_alloc = _estimate_alloc_bytes(len(payload))
        if est_alloc > self._max_bytes:
            if pinned:
                raise RuntimeError(
                    f"Pinned entry ({est_alloc} B) exceeds cache cap {self._max_bytes} B"
                )
            return False
        name = key.filename()
        with self._locked():
            clock_l, entries = self._load_index_locked()
            old = entries.pop(name, None)
            if old is not None:
                op = self._root / name
                if op.exists():
                    op.unlink()
            clock_l = self._evict_for_reservation_locked(
                clock_l, entries, incoming_bytes=est_alloc
            )
            used = sum(e.alloc_bytes for e in entries.values())
            if used + est_alloc > self._max_bytes:
                if pinned:
                    raise RuntimeError(
                        f"Pinned entries ({used} + {est_alloc} B) exceed cap {self._max_bytes} B"
                    )
                self._save_index_locked(clock_l, entries)
                return False
            actual_alloc = self._write_atomic_fsync(self._root / name, payload)
            pr_h = gdsf_priority(
                clock_l=clock_l,
                hits=1,
                cost_s=cost_s,
                alloc_bytes=actual_alloc,
                entry_epoch=key.epoch,
                current_epoch=self._epoch,
                pinned=pinned,
            )
            entries[name] = CacheEntryRecord(
                filename=name,
                epoch=key.epoch,
                kind=key.kind,
                alloc_bytes=actual_alloc,
                payload_bytes=len(payload),
                cost_s=max(0.0, float(cost_s)),
                hits=1,
                priority_h=pr_h,
                pinned=pinned,
            )
            self._clock_l = clock_l
            self._save_index_locked(clock_l, entries)
            return True

    def get_or_compute(
        self,
        key: ScrollCacheKey,
        compute_fn: Callable[[], bytes],
        *,
        pinned: bool = False,
    ) -> bytes:
        """Fetch cached bytes or compute, time, and insert under GDSF policy."""
        cached = self.get_bytes(key)
        if cached is not None:
            return cached
        t0 = self._clock_s()
        payload = compute_fn()
        dt = max(1.0e-5, self._clock_s() - t0)
        self.put_bytes(key, payload, cost_s=dt, pinned=pinned)
        return payload

    def get_or_compute_u8_array(
        self,
        key: ScrollCacheKey,
        shape: tuple[int, ...],
        compute_fn: Callable[[], NDArray[np.uint8]],
        *,
        pinned: bool = False,
    ) -> NDArray[np.uint8]:
        """Cache and retrieve C-contiguous ``uint8`` arrays cleanly by value (no mmap)."""
        cached = self.get_bytes(key)
        if cached is not None:
            return np.frombuffer(cached, dtype=np.uint8).reshape(shape).copy()
        t0 = self._clock_s()
        arr = np.ascontiguousarray(compute_fn(), dtype=np.uint8)
        dt = max(1.0e-5, self._clock_s() - t0)
        self.put_bytes(key, arr.tobytes(), cost_s=dt, pinned=pinned)
        return arr

    def disk_usage_bytes(self) -> int:
        """Measure actual ``st_blocks * 512`` bytes of all payload files currently on disk."""
        if not self._enabled or not self._root.exists():
            return 0
        reserved = {_LOCK_NAME, _INDEX_NAME, _MANIFEST_NAME}
        total = 0
        for child in self._root.iterdir():
            if child.is_file() and child.name not in reserved:
                total += _alloc_bytes_on_disk(child)
        return total

    def stats(self) -> DiskCacheStats:
        """Return live usage, hit/miss, eviction, and time-saved metrics."""
        if not self._enabled:
            return DiskCacheStats(
                enabled=False,
                max_bytes=0,
                committed_bytes=0,
                entry_count=0,
                gdsf_clock_l=0.0,
                hits=self._hits,
                misses=self._misses,
                evictions=0,
                bytes_evicted=0,
                saved_seconds=0.0,
            )
        with self._locked():
            clock_l, entries = self._load_index_locked()
            committed = sum(e.alloc_bytes for e in entries.values())
            count = len(entries)
        return DiskCacheStats(
            enabled=True,
            max_bytes=self._max_bytes,
            committed_bytes=committed,
            entry_count=count,
            gdsf_clock_l=clock_l,
            hits=self._hits,
            misses=self._misses,
            evictions=self._evictions,
            bytes_evicted=self._bytes_evicted,
            saved_seconds=self._saved_s,
        )
