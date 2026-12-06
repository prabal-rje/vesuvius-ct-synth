"""Portable on-demand C99 shared-library compiler and cache loader.

Compiles the pure C99 simulation kernels shipped under ``vesuvius_ct_synth/native/``
into a writable user cache directory on first use so source installations and
read-only wheel environments work identically across macOS and Linux.

File map:
- Compiler & cache paths: C compiler discovery, platform suffix, and cache directory.
- Kernel builder: atomic compile-on-demand with header mtime tracking and build-all entry.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Final

NATIVE_SRC_DIR: Final[Path] = Path(__file__).resolve().parent / "native"

KERNEL_SPECS: Final[tuple[tuple[str, str, tuple[str, ...], bool], ...]] = (
    ("scroll_eval", "scroll_eval.c", ("scroll_*.h",), True),
    ("voxelize_kernel", "voxelize_kernel.c", (), True),
    ("ct_fbp_kernel", "ct_fbp_kernel.c", (), True),
    ("xpbd_kernel", "xpbd_kernel.c", (), False),
)


def _shared_ext() -> str:
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def native_cache_dir() -> Path:
    """Return the writable cache directory for compiled native C99 kernels.

    Examples:
        >>> native_cache_dir().name
        'native'
    """
    env_root = os.environ.get("VESUVIUS_CT_SYNTH_CACHE")
    base = Path(env_root) if env_root else (Path.home() / ".cache" / "vesuvius-ct-synth")
    return base / "native"


def find_c_compiler() -> str:
    """Locate a working C99 compiler via ``CC`` or standard system names."""
    candidates: list[str] = []
    env_cc = os.environ.get("CC")
    if env_cc:
        candidates.append(env_cc)
    candidates.extend(("clang", "cc", "gcc"))
    for name in candidates:
        found = shutil.which(name)
        if found is not None:
            return found
    raise RuntimeError(
        "No C99 compiler found (checked CC, clang, cc, gcc). "
        "Install Xcode Command Line Tools on macOS or gcc/clang on Linux."
    )


def _latest_source_mtime(c_path: Path, header_globs: tuple[str, ...]) -> float:
    newest = c_path.stat().st_mtime
    for pat in header_globs:
        for hdr in NATIVE_SRC_DIR.glob(pat):
            newest = max(newest, hdr.stat().st_mtime)
    return newest


def compile_native_kernel(
    kernel_name: str,
    c_filename: str,
    *,
    header_globs: tuple[str, ...] = (),
    use_pthreads: bool = True,
    force: bool = False,
) -> Path:
    """Compile a C99 kernel on demand into the user cache directory and return its path."""
    c_path = NATIVE_SRC_DIR / c_filename
    if not c_path.is_file():
        raise FileNotFoundError(f"Missing native C99 source: {c_path}")

    arch_tag = f"{sys.platform}-{platform.machine()}"
    out_dir = native_cache_dir() / arch_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    lib_path = out_dir / f"lib{kernel_name}{_shared_ext()}"
    src_mtime = _latest_source_mtime(c_path, header_globs)

    if not force and lib_path.is_file() and lib_path.stat().st_mtime >= src_mtime:
        return lib_path

    compiler = find_c_compiler()
    tmp_path = out_dir / f".lib{kernel_name}.{os.getpid()}.tmp{_shared_ext()}"
    cmd: list[str] = [
        compiler,
        "-O3",
        "-std=c99",
        "-ffp-contract=off",
        "-shared",
        "-fPIC",
    ]
    if use_pthreads:
        cmd.append("-pthread")
    cmd.extend([str(c_path), "-o", str(tmp_path), "-lm"])
    try:
        subprocess.run(cmd, check=True)
        os.replace(tmp_path, lib_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return lib_path


def load_native_kernel(
    kernel_name: str,
    c_filename: str,
    *,
    header_globs: tuple[str, ...] = (),
    use_pthreads: bool = True,
) -> ctypes.CDLL:
    """Compile if needed and load one native C99 shared library via ctypes."""
    lib_path = compile_native_kernel(
        kernel_name,
        c_filename,
        header_globs=header_globs,
        use_pthreads=use_pthreads,
    )
    return ctypes.CDLL(str(lib_path))


def build_all_native_kernels(*, force: bool = False) -> dict[str, Path]:
    """Compile all four C99 acceleration kernels and return their cached binary paths."""
    built: dict[str, Path] = {}
    for name, src, globs, pthreads in KERNEL_SPECS:
        built[name] = compile_native_kernel(
            name,
            src,
            header_globs=globs,
            use_pthreads=pthreads,
            force=force,
        )
    return built
