"""Pure-stdlib lossless PNG I/O, bitmap captions, and scientific ground-truth colormaps.

Writes exact raw 8-bit grayscale and RGB PNG figures without Pillow or Matplotlib,
ensuring CT intensity slices are never auto-stretched while analytical ground-truth
overlays (wrap IDs, ply compartments, 3D normals, ink contours) remain legible.

File map:
- PNG writer: lossless 8-bit grayscale and RGB PNG encoders using stdlib zlib/struct.
- Bitmap captions & resizing: crisp 5x7 header labels, zoom rectangles, aspect-preserving fit.
- Scientific colormaps: wrap_id palette, ply compartment palette, normal RGB, ink contour overlay.
- Grid composer: labeled multi-panel RGB contact-sheet builder.
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Final

import numpy as np
from numpy.typing import NDArray

_FONT_5X7: Final[dict[str, tuple[str, ...]]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10001", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10001", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "11110", "10001", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00001", "01110"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00110", "00110"),
    ",": ("00000", "00000", "00000", "00000", "00000", "00100", "01000"),
    ":": ("00000", "00100", "00100", "00000", "00100", "00100", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    ">": ("10000", "01000", "00100", "00010", "00100", "01000", "10000"),
}

# Colorblind-friendly cyclic palette for distinct wrap IDs
_WRAP_PALETTE: Final[NDArray[np.uint8]] = np.array(
    [
        [31, 119, 180],
        [255, 127, 14],
        [44, 160, 44],
        [214, 39, 40],
        [148, 103, 189],
        [23, 190, 207],
        [227, 119, 194],
        [188, 189, 34],
        [140, 86, 75],
        [102, 194, 165],
        [252, 141, 98],
        [141, 160, 203],
    ],
    dtype=np.uint8,
)


def _png_chunk(tag: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def write_gray_png(path: Path, img: NDArray[np.uint8]) -> None:
    """Write a lossless 8-bit grayscale PNG without auto-contrast."""
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D grayscale array, got shape {arr.shape}")
    h, w = arr.shape
    raw = b"".join(b"\x00" + arr[r].tobytes() for r in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=6))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def write_rgb_png(path: Path, img: NDArray[np.uint8]) -> None:
    """Write a lossless 8-bit RGB PNG from an ``(H, W, 3)`` array."""
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected (H, W, 3) RGB array, got shape {arr.shape}")
    h, w, _ = arr.shape
    raw = b"".join(b"\x00" + arr[r].tobytes() for r in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    data = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=6))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def to_rgb(img: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Promote 2D grayscale uint8 images to 3-channel RGB without scaling."""
    if img.ndim == 2:
        return np.repeat(img[:, :, None], 3, axis=2)
    if img.ndim == 3 and img.shape[2] == 3:
        return np.ascontiguousarray(img, dtype=np.uint8)
    raise ValueError(f"Unsupported image shape: {img.shape}")


def draw_text_rgb(
    canvas: NDArray[np.uint8],
    text: str,
    y0: int,
    x0: int,
    *,
    scale: int = 2,
    color: tuple[int, int, int] = (238, 240, 244),
) -> None:
    """Draw crisp bitmap text directly onto an RGB canvas."""
    h, w, _ = canvas.shape
    col = np.array(color, dtype=np.uint8)
    cursor_x = x0
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for r, row_bits in enumerate(glyph):
            for c, bit in enumerate(row_bits):
                if bit == "1":
                    ry0, ry1 = y0 + r * scale, min(h, y0 + (r + 1) * scale)
                    cx0, cx1 = cursor_x + c * scale, min(w, cursor_x + (c + 1) * scale)
                    if ry0 < ry1 and cx0 < cx1:
                        canvas[ry0:ry1, cx0:cx1] = col
        cursor_x += 6 * scale


def draw_box_rgb(
    img_rgb: NDArray[np.uint8],
    y0: int,
    x0: int,
    y1: int,
    x1: int,
    *,
    color: tuple[int, int, int] = (255, 210, 40),
    thickness: int = 2,
) -> NDArray[np.uint8]:
    """Return a copy of ``img_rgb`` with a rectangular highlight box."""
    out = img_rgb.copy()
    h, w, _ = out.shape
    col = np.array(color, dtype=np.uint8)
    ya, yb = max(0, min(h - 1, y0)), max(0, min(h - 1, y1))
    xa, xb = max(0, min(w - 1, x0)), max(0, min(w - 1, x1))
    t = max(1, thickness)
    out[ya : min(h, ya + t), xa : xb + 1] = col
    out[max(0, yb - t + 1) : yb + 1, xa : xb + 1] = col
    out[ya : yb + 1, xa : min(w, xa + t)] = col
    out[ya : yb + 1, max(0, xb - t + 1) : xb + 1] = col
    return out


def fit_panel_rgb(
    img: NDArray[np.uint8],
    target_h: int,
    target_w: int,
    *,
    bg: tuple[int, int, int] = (0, 0, 0),
) -> NDArray[np.uint8]:
    """Aspect-preserving bilinear fit of a grayscale or RGB image into ``(target_h, target_w)``."""
    src_rgb = to_rgb(img)
    h, w, _ = src_rgb.shape
    sc = min(float(target_h) / float(max(1, h)), float(target_w) / float(max(1, w)))
    nh = max(1, int(round(float(h) * sc)))
    nw = max(1, int(round(float(w) * sc)))
    ys = np.linspace(0.0, float(max(0, h - 1)), nh, dtype=np.float64)
    xs = np.linspace(0.0, float(max(0, w - 1)), nw, dtype=np.float64)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0.astype(np.float64))[:, None, None]
    wx = (xs - x0.astype(np.float64))[None, :, None]
    src = src_rgb.astype(np.float64)
    top = (1.0 - wx) * src[y0[:, None], x0[None, :]] + wx * src[y0[:, None], x1[None, :]]
    bot = (1.0 - wx) * src[y1[:, None], x0[None, :]] + wx * src[y1[:, None], x1[None, :]]
    resized = np.clip(np.rint((1.0 - wy) * top + wy * bot), 0.0, 255.0).astype(np.uint8)
    out = np.empty((target_h, target_w, 3), dtype=np.uint8)
    out[:, :] = np.array(bg, dtype=np.uint8)
    oy = (target_h - nh) // 2
    ox = (target_w - nw) // 2
    out[oy : oy + nh, ox : ox + nw] = resized
    return out


def colorize_wrap_ids(wrap_id: NDArray[np.int16] | NDArray[np.int32]) -> NDArray[np.uint8]:
    """Map integer wrap IDs onto a colorblind-friendly RGB palette (background dark)."""
    h, w = wrap_id.shape
    out = np.full((h, w, 3), 14, dtype=np.uint8)
    valid = wrap_id >= 0
    if bool(np.any(valid)):
        idx = np.mod(wrap_id[valid].astype(np.int64), _WRAP_PALETTE.shape[0])
        out[valid] = _WRAP_PALETTE[idx]
    return out


def colorize_ply_kind(ply: NDArray[np.int8]) -> NDArray[np.uint8]:
    """Colorize structural ply compartments (recto cyan, verso gold, delam magenta, mineral red)."""
    h, w = ply.shape
    out = np.full((h, w, 3), 16, dtype=np.uint8)
    out[ply == 1] = (28, 32, 42)  # air gap
    out[ply == 2] = (56, 189, 248)  # recto ply (sky cyan)
    out[ply == 3] = (232, 121, 249)  # delam gap (magenta)
    out[ply == 4] = (250, 204, 21)  # verso ply (warm amber)
    out[ply == 5] = (52, 211, 153)  # kollesis glue (emerald)
    out[(ply == 6) | (ply == 11) | (ply == 16)] = (248, 113, 113)  # breccia/plug/ash
    out[ply == 8] = (255, 255, 255)  # mineral inclusion
    out[(ply == 7) | (ply == 9) | (ply == 10)] = (99, 102, 241)  # fracture/cavern/tear
    out[ply >= 12] = (148, 163, 184)  # flakes/rind/wisps
    return out


def colorize_normals_zyx(normal_zyx: NDArray[np.float64]) -> NDArray[np.uint8]:
    """Encode unit 3D sheet normals ``(H, W, 3)`` as RGB orientation map ``0.5*(n + 1)``."""
    clipped = np.clip(0.5 * (normal_zyx + 1.0), 0.0, 1.0)
    return np.clip(np.rint(clipped * 255.0), 0.0, 255.0).astype(np.uint8)


def overlay_mask_contour(
    gray_u8: NDArray[np.uint8],
    mask: NDArray[np.bool_],
    *,
    color: tuple[int, int, int] = (245, 65, 65),
) -> NDArray[np.uint8]:
    """Overlay 1-pixel boundary contours of a boolean mask onto a grayscale CT image."""
    rgb = to_rgb(gray_u8)
    pad = np.pad(mask, 1, mode="constant", constant_values=False)
    interior = (
        pad[1:-1, 1:-1]
        & pad[:-2, 1:-1]
        & pad[2:, 1:-1]
        & pad[1:-1, :-2]
        & pad[1:-1, 2:]
    )
    edge = mask & (~interior)
    rgb[edge] = np.array(color, dtype=np.uint8)
    return rgb


def compose_labeled_grid_rgb(
    rows: list[list[tuple[str, NDArray[np.uint8]]]],
    *,
    tile_h: int = 288,
    tile_w: int = 288,
    banner: str | None = None,
) -> NDArray[np.uint8]:
    """Compose labeled grayscale/RGB tiles into a clean publication-grade contact sheet."""
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    hdr_h = 28
    gap = 8
    top_h = 40 if banner else 0
    out_h = top_h + n_rows * (tile_h + hdr_h + gap) + gap
    out_w = n_cols * (tile_w + gap) + gap
    canvas = np.full((out_h, out_w, 3), 20, dtype=np.uint8)
    if banner:
        canvas[:top_h, :] = np.array([28, 32, 40], dtype=np.uint8)
        draw_text_rgb(canvas, banner, 12, gap + 4, scale=2, color=(248, 250, 252))
    for r_idx, row in enumerate(rows):
        y_hdr = top_h + gap + r_idx * (tile_h + hdr_h + gap)
        y_img = y_hdr + hdr_h
        for c_idx, (title, img) in enumerate(row):
            x_img = gap + c_idx * (tile_w + gap)
            canvas[y_hdr:y_img, x_img : x_img + tile_w] = np.array([32, 37, 46], dtype=np.uint8)
            draw_text_rgb(canvas, title, y_hdr + 7, x_img + 6, scale=2)
            canvas[y_img : y_img + tile_h, x_img : x_img + tile_w] = fit_panel_rgb(
                img, tile_h, tile_w
            )
    return canvas
