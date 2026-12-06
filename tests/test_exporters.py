"""Tests for OME-Zarr v0.4, multi-page TIFF, VC3D .tifxyz, and .volpkg viewer exports."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from vesuvius_ct_synth.cli import main as cli_main
from vesuvius_ct_synth.exporters import (
    export_ome_zarr,
    export_tiff_stack_u8,
    export_tifxyz_surface,
    export_volpkg,
)


@given(
    dz=st.integers(min_value=8, max_value=18),
    dy=st.integers(min_value=8, max_value=18),
    dx=st.integers(min_value=8, max_value=18),
    seed=st.integers(min_value=1, max_value=1000),
)
@settings(max_examples=10, deadline=None)
def test_property_ome_zarr_roundtrips_with_zarr_python(
    dz: int, dy: int, dx: int, seed: int
) -> None:
    """Exported OME-Zarr v0.4 store opens bit-identically in standard zarr-python."""
    import tempfile

    zarr_mod = __import__("zarr")
    rng = np.random.default_rng(seed)
    vol = rng.integers(0, 256, size=(dz, dy, dx), dtype=np.uint8)
    with tempfile.TemporaryDirectory() as td:
        zdir = Path(td) / "vol.zarr"
        export_ome_zarr(vol, zdir, voxel_um=9.362, chunk_zyx=(8, 8, 8), n_levels=2, name="ct")
        grp = zarr_mod.open_group(str(zdir), mode="r")
        got0 = np.asarray(grp["0"])
        got1 = np.asarray(grp["1"])
        assert np.array_equal(got0, vol)
        assert got1.shape == ((dz + 1) // 2, (dy + 1) // 2, (dx + 1) // 2)
        attrs = json.loads((zdir / ".zattrs").read_text(encoding="utf-8"))
        assert attrs["multiscales"][0]["version"] == "0.4"
        meta = json.loads((zdir / "meta.json").read_text(encoding="utf-8"))
        assert meta["format"] == "zarr" and meta["slices"] == dz


def test_tiff_stack_tifxyz_and_volpkg_export(tmp_path: Path) -> None:
    """Verify multi-page TIFF stack, VC3D .tifxyz coordinates, and full .volpkg layout."""
    vol = np.arange(4 * 12 * 16, dtype=np.uint8).reshape(4, 12, 16)
    tif_path = export_tiff_stack_u8(vol, tmp_path / "stack.tif")
    raw = tif_path.read_bytes()
    assert raw[:4] == b"II*\x00"
    # Verify 4 IFD pages exist by walking next-IFD offsets
    ifd_off = int(struct.unpack_from("<I", raw, 4)[0])
    pages = 0
    while ifd_off != 0:
        pages += 1
        n_tags = int(struct.unpack_from("<H", raw, ifd_off)[0])
        ifd_off = int(struct.unpack_from("<I", raw, ifd_off + 2 + n_tags * 12)[0])
    assert pages == 4

    xyz_um = np.zeros((8, 10, 3), dtype=np.float64)
    xyz_um[:, :, 0] = 93.62
    xyz_um[:, :, 1] = 187.24
    xyz_um[:, :, 2] = 280.86
    seg_dir = export_tifxyz_surface(xyz_um, tmp_path / "seg", voxel_um=9.362)
    assert (seg_dir / "x.tif").is_file()
    assert (seg_dir / "y.tif").is_file()
    assert (seg_dir / "z.tif").is_file()
    seg_meta = json.loads((seg_dir / "meta.json").read_text(encoding="utf-8"))
    assert seg_meta["format"] == "tifxyz"
    assert abs(seg_meta["bbox"][0][0] - 10.0) < 1e-4

    vpkg = export_volpkg(
        tmp_path / "bundle.volpkg",
        ct_u8=vol,
        voxel_um=9.362,
        wrap_id=np.ones((4, 12, 16), dtype=np.int16),
        ply=np.full((4, 12, 16), 2, dtype=np.int8),
        surface_world_xyz_um=xyz_um,
        surface_slab_u8=vol,
    )
    assert (vpkg / "config.json").is_file()
    assert (vpkg / "volumes" / "ct.zarr" / ".zattrs").is_file()
    assert (vpkg / "volumes" / "wrap_id.zarr" / "0" / ".zarray").is_file()
    assert (vpkg / "paths" / "wrap_gt" / "x.tif").is_file()
    assert (vpkg / "paths" / "wrap_gt" / "surface_slab.tif").is_file()


def test_cli_export_zarr_and_volpkg_smoke(tmp_path: Path) -> None:
    """CLI export-zarr and export-volpkg write valid viewer-ready bundles."""
    zarr_out = tmp_path / "synth.zarr"
    rc1 = cli_main(
        [
            "export-zarr",
            "--morphology",
            "cylinder",
            "--seed",
            "9100",
            "--level",
            "2",
            "--size",
            "16",
            "--levels",
            "2",
            "--also-tiff",
            "--out",
            str(zarr_out),
        ]
    )
    assert rc1 == 0
    assert (zarr_out / "0" / ".zarray").is_file()
    assert (zarr_out / "1" / ".zarray").is_file()
    assert zarr_out.with_suffix(".tif").is_file()

    vpkg_out = tmp_path / "synth.volpkg"
    rc2 = cli_main(
        [
            "export-volpkg",
            "--morphology",
            "cylinder",
            "--seed",
            "9100",
            "--level",
            "2",
            "--size",
            "12",
            "--with-gt",
            "--with-surface",
            "--out",
            str(vpkg_out),
        ]
    )
    assert rc2 == 0
    assert (vpkg_out / "config.json").is_file()
    assert (vpkg_out / "volumes" / "ct.zarr" / ".zattrs").is_file()
    assert (vpkg_out / "volumes" / "wrap_id.zarr" / ".zattrs").is_file()
    assert (vpkg_out / "paths" / "wrap_gt" / "x.tif").is_file()
