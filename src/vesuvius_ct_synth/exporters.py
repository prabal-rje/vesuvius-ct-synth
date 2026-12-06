"""Zero-dependency exporters for Vesuvius Challenge viewer formats (OME-Zarr, VC3D, TIFF).

Writes standard formats accepted directly by VC3D (``volume-cartographer``), ``khartes``,
``napari``, ``neuroglancer``, ``Fiji/ImageJ``, and ``zarr-python`` using only NumPy and
the Python standard library (``json``, ``struct``, ``zlib``):
- OME-NGFF v0.4 / Zarr v2 multi-scale directory stores (``.zarr``) with zlib chunks.
- Multi-page uncompressed 8-bit 3D TIFF stacks (``.tif``).
- Native VC3D ``.tifxyz`` float32 surface folders (``x.tif``, ``y.tif``, ``z.tif``, ``meta.json``).
- Complete VC3D ``.volpkg`` bundles combining OME-Zarr volumes, exact 3D GT volumes, and meshes.

File map:
- TIFF encoders: classic float32 single-page TIFF and multi-page uint8 3D TIFF stack.
- OME-Zarr v0.4 writer: chunked Zarr v2 writer with 2x2x2 pyramid levels and VC3D metadata.
- VC3D surface & volpkg exporters: .tifxyz folder writer and complete .volpkg bundler.
"""

from __future__ import annotations

import json
import math
import struct
import zlib
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

from vesuvius_ct_synth.nd_ops import reduce_box_2x_u8

_TIFF_MAGIC: Final[int] = 42
_ZLIB_LEVEL: Final[int] = 5


# === TIFF encoders ===


def encode_tiff_f32(arr: NDArray[np.float32]) -> bytes:
    """Encode a 2D float32 array as an uncompressed classic little-endian TIFF.

    Examples:
        >>> encode_tiff_f32(np.zeros((2, 3), dtype=np.float32))[:4]
        b'II*\\x00'
    """
    arr_c = np.ascontiguousarray(arr, dtype="<f4")
    if arr_c.ndim != 2:
        raise ValueError(f"Expected 2D float32 array, got shape {arr_c.shape}")
    h, w = int(arr_c.shape[0]), int(arr_c.shape[1])
    payload = arr_c.tobytes()
    n_tags = 10
    data_off = 8 + 2 + n_tags * 12 + 4
    entries = (
        (256, 4, 1, w),
        (257, 4, 1, h),
        (258, 3, 1, 32),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (273, 4, 1, data_off),
        (277, 3, 1, 1),
        (278, 4, 1, h),
        (279, 4, 1, len(payload)),
        (339, 3, 1, 3),
    )
    parts = [struct.pack("<2sHIH", b"II", _TIFF_MAGIC, 8, n_tags)]
    for tag, typ, cnt, val in entries:
        parts.append(struct.pack("<HHII", tag, typ, cnt, val))
    parts.append(struct.pack("<I", 0))
    parts.append(payload)
    return b"".join(parts)


def export_tiff_stack_u8(volume_u8: NDArray[np.uint8], out_path: Path) -> Path:
    """Write a 3D ``(Z, Y, X)`` uint8 volume as a multi-page uncompressed classic TIFF stack.

    Opens directly in Fiji/ImageJ, ``khartes``, ``napari``, and VC3D.
    """
    vol = np.ascontiguousarray(volume_u8, dtype=np.uint8)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D uint8 volume, got shape {vol.shape}")
    z_cnt, h, w = int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2])
    slice_bytes = h * w
    n_tags = 9
    ifd_size = 2 + n_tags * 12 + 4
    first_ifd_off = 8
    data_base = first_ifd_off + z_cnt * ifd_size
    if data_base + z_cnt * slice_bytes >= (1 << 32):
        raise ValueError("Volume exceeds 4 GiB classic TIFF limit; use export_ome_zarr instead.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts: list[bytes] = [struct.pack("<2sHI", b"II", _TIFF_MAGIC, first_ifd_off)]
    for idx in range(z_cnt):
        strip_off = data_base + idx * slice_bytes
        next_ifd = (first_ifd_off + (idx + 1) * ifd_size) if (idx + 1 < z_cnt) else 0
        entries = (
            (256, 4, 1, w),
            (257, 4, 1, h),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, strip_off),
            (277, 3, 1, 1),
            (278, 4, 1, h),
            (279, 4, 1, slice_bytes),
        )
        parts.append(struct.pack("<H", n_tags))
        for tag, typ, cnt, val in entries:
            parts.append(struct.pack("<HHII", tag, typ, cnt, val))
        parts.append(struct.pack("<I", next_ifd))
    for idx in range(z_cnt):
        parts.append(vol[idx].tobytes())
    out_path.write_bytes(b"".join(parts))
    return out_path


# === OME-Zarr v0.4 writer ===


def _zarr_dtype_str(dtype: np.dtype[np.generic]) -> str:
    if dtype == np.uint8:
        return "|u1"
    if dtype == np.int8:
        return "|i1"
    if dtype == np.int16:
        return "<i2"
    if dtype == np.int32:
        return "<i4"
    if dtype == np.float32:
        return "<f4"
    raise ValueError(f"Unsupported Zarr export dtype: {dtype}")


def _write_zarr_v2_level(
    level_dir: Path,
    arr: NDArray[np.generic],
    chunk_zyx: tuple[int, int, int],
) -> None:
    """Write one 3D Zarr v2 array level with zlib-compressed chunks."""
    level_dir.mkdir(parents=True, exist_ok=True)
    dt_str = _zarr_dtype_str(arr.dtype)
    data = np.ascontiguousarray(arr, dtype=np.dtype(dt_str))
    sz, sy, sx = (int(d) for d in data.shape)
    cz = min(sz, max(1, int(chunk_zyx[0])))
    cy = min(sy, max(1, int(chunk_zyx[1])))
    cx = min(sx, max(1, int(chunk_zyx[2])))

    zarray_meta = {
        "chunks": [cz, cy, cx],
        "compressor": {"id": "zlib", "level": _ZLIB_LEVEL},
        "dtype": dt_str,
        "fill_value": 0,
        "filters": None,
        "order": "C",
        "shape": [sz, sy, sx],
        "zarr_format": 2,
    }
    (level_dir / ".zarray").write_text(json.dumps(zarray_meta, indent=2) + "\n", encoding="utf-8")

    nz = math.ceil(sz / cz)
    ny = math.ceil(sy / cy)
    nx = math.ceil(sx / cx)
    for iz in range(nz):
        z0, z1 = iz * cz, min(sz, (iz + 1) * cz)
        for iy in range(ny):
            y0, y1 = iy * cy, min(sy, (iy + 1) * cy)
            for ix in range(nx):
                x0, x1 = ix * cx, min(sx, (ix + 1) * cx)
                chunk = np.zeros((cz, cy, cx), dtype=data.dtype)
                chunk[: z1 - z0, : y1 - y0, : x1 - x0] = data[z0:z1, y0:y1, x0:x1]
                payload = zlib.compress(chunk.tobytes(), level=_ZLIB_LEVEL)
                (level_dir / f"{iz}.{iy}.{ix}").write_bytes(payload)


def export_ome_zarr(
    volume: NDArray[np.generic],
    out_zarr_dir: Path,
    *,
    voxel_um: float,
    chunk_zyx: tuple[int, int, int] = (64, 64, 64),
    n_levels: int = 2,
    name: str = "ct",
) -> Path:
    """Export a 3D volume as a standard OME-NGFF v0.4 / Zarr v2 multiscale store.

    Opens directly in VC3D (``volume-cartographer``), ``napari``, ``khartes``,
    ``neuroglancer``, and ``zarr-python`` (v2 and v3). Also writes VC3D ``meta.json``.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D volume, got shape {volume.shape}")
    out_zarr_dir.mkdir(parents=True, exist_ok=True)
    (out_zarr_dir / ".zgroup").write_text(
        json.dumps({"zarr_format": 2}, indent=2) + "\n", encoding="utf-8"
    )

    datasets: list[dict[str, object]] = []
    cur: NDArray[np.generic] = volume
    max_lvls = max(1, int(n_levels)) if volume.dtype == np.uint8 else 1
    for lvl in range(max_lvls):
        if lvl > 0 and min(cur.shape) < 2:
            break
        _write_zarr_v2_level(out_zarr_dir / str(lvl), cur, chunk_zyx)
        sc = float(voxel_um) * float(1 << lvl)
        datasets.append(
            {
                "path": str(lvl),
                "coordinateTransformations": [{"type": "scale", "scale": [sc, sc, sc]}],
            }
        )
        if lvl + 1 < max_lvls and cur.dtype == np.uint8:
            cur = reduce_box_2x_u8(np.asarray(cur, dtype=np.uint8))

    zattrs = {
        "multiscales": [
            {
                "version": "0.4",
                "name": name,
                "axes": [
                    {"name": "z", "type": "space", "unit": "micrometer"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                ],
                "datasets": datasets,
            }
        ]
    }
    (out_zarr_dir / ".zattrs").write_text(json.dumps(zattrs, indent=2) + "\n", encoding="utf-8")

    sz, sy, sx = (int(d) for d in volume.shape)
    vc3d_meta = {
        "format": "zarr",
        "name": name,
        "type": "vol",
        "uuid": name,
        "voxelsize": float(voxel_um),
        "width": sx,
        "height": sy,
        "slices": sz,
    }
    (out_zarr_dir / "meta.json").write_text(
        json.dumps(vc3d_meta, indent=2) + "\n", encoding="utf-8"
    )
    return out_zarr_dir


# === VC3D surface & volpkg exporters ===


def export_tifxyz_surface(
    world_xyz_um: NDArray[np.float64],
    out_dir: Path,
    *,
    voxel_um: float,
    origin_zyx_vox: tuple[int, int, int] = (0, 0, 0),
    mesh_uuid: str = "synth_wrap_gt",
    scale_uv: tuple[float, float] = (1.0, 1.0),
) -> Path:
    """Export a 2D ``(H, W, 3)`` surface coordinate grid as a native VC3D ``.tifxyz`` folder.

    Converts physical ``(x_um, y_um, z_um)`` coordinates into volume-local voxel coordinates
    relative to ``origin_zyx_vox`` and writes ``x.tif``, ``y.tif``, ``z.tif``, and ``meta.json``.
    """
    if world_xyz_um.ndim != 3 or world_xyz_um.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) world_xyz_um, got shape {world_xyz_um.shape}")
    oz, oy, ox = origin_zyx_vox
    inv_v = 1.0 / float(voxel_um)
    x_vox = (world_xyz_um[:, :, 0] * inv_v - float(ox)).astype(np.float32)
    y_vox = (world_xyz_um[:, :, 1] * inv_v - float(oy)).astype(np.float32)
    z_vox = (world_xyz_um[:, :, 2] * inv_v - float(oz)).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "x.tif").write_bytes(encode_tiff_f32(x_vox))
    (out_dir / "y.tif").write_bytes(encode_tiff_f32(y_vox))
    (out_dir / "z.tif").write_bytes(encode_tiff_f32(z_vox))
    meta = {
        "bbox": [
            [float(x_vox.min()), float(y_vox.min()), float(z_vox.min())],
            [float(x_vox.max()), float(y_vox.max()), float(z_vox.max())],
        ],
        "format": "tifxyz",
        "scale": [float(scale_uv[0]), float(scale_uv[1])],
        "type": "seg",
        "uuid": mesh_uuid,
        "voxelsize": float(voxel_um),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return out_dir


def export_volpkg(
    out_volpkg_dir: Path,
    *,
    ct_u8: NDArray[np.uint8],
    voxel_um: float,
    wrap_id: NDArray[np.int16] | NDArray[np.int32] | None = None,
    ply: NDArray[np.int8] | None = None,
    surface_world_xyz_um: NDArray[np.float64] | None = None,
    surface_slab_u8: NDArray[np.uint8] | None = None,
    origin_zyx_vox: tuple[int, int, int] = (0, 0, 0),
    name: str = "vesuvius_ct_synth",
    n_levels: int = 2,
) -> Path:
    """Export a complete VC3D ``.volpkg`` bundle with OME-Zarr volumes, GT labels, and meshes."""
    out_volpkg_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "materialthickness": 100.0,
        "name": name,
        "version": 1,
    }
    (out_volpkg_dir / "config.json").write_text(
        json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
    )
    vols_dir = out_volpkg_dir / "volumes"
    export_ome_zarr(ct_u8, vols_dir / "ct.zarr", voxel_um=voxel_um, n_levels=n_levels, name="ct")
    if wrap_id is not None:
        export_ome_zarr(
            wrap_id, vols_dir / "wrap_id.zarr", voxel_um=voxel_um, n_levels=1, name="wrap_id"
        )
    if ply is not None:
        export_ome_zarr(ply, vols_dir / "ply.zarr", voxel_um=voxel_um, n_levels=1, name="ply")

    if surface_world_xyz_um is not None or surface_slab_u8 is not None:
        seg_dir = out_volpkg_dir / "paths" / "wrap_gt"
        seg_dir.mkdir(parents=True, exist_ok=True)
        if surface_world_xyz_um is not None:
            export_tifxyz_surface(
                surface_world_xyz_um,
                seg_dir,
                voxel_um=voxel_um,
                origin_zyx_vox=origin_zyx_vox,
                mesh_uuid="wrap_gt",
            )
        if surface_slab_u8 is not None:
            export_tiff_stack_u8(surface_slab_u8, seg_dir / "surface_slab.tif")
    return out_volpkg_dir
