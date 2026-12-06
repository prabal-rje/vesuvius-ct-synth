"""Strictly typed float64 boundary wrappers around SciPy ndimage/optimize routines.

SciPy ships incomplete internal stubs; this boundary module narrows third-party return
values into strictly typed NumPy arrays so all domain modules pass pyright strict cleanly.

File map:
- Boundary narrowing helpers: runtime-checked conversions to typed NumPy arrays.
- Filtering & morphology: Gaussian blur, gradient magnitude, dilation/erosion/closing, labeling.
- Distance & resampling: Euclidean distance transform, map_coordinates, zoom, max filter.
- Optimization: bounded Powell minimization wrapper.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage, optimize

# === Boundary narrowing helpers ===


def _as_f64(val: Any) -> NDArray[np.float64]:  # Any: third-party scipy ndarray boundary
    assert hasattr(val, "shape")
    return np.asarray(val, dtype=np.float64)


def _as_bool(val: Any) -> NDArray[np.bool_]:  # Any: third-party scipy ndarray boundary
    assert hasattr(val, "shape")
    return np.asarray(val, dtype=np.bool_)


def _as_i64(val: Any) -> NDArray[np.int64]:  # Any: third-party scipy ndarray boundary
    assert hasattr(val, "shape")
    return np.asarray(val, dtype=np.int64)


def _nd() -> Any:  # Any: third-party scipy.ndimage has incomplete stubs
    return ndimage


def _opt() -> Any:  # Any: third-party scipy.optimize has incomplete stubs
    return optimize


# === Filtering & morphology ===


def gaussian_blur_f64(
    arr: NDArray[np.float64],
    sigma: float | tuple[float, ...],
    mode: str = "reflect",
) -> NDArray[np.float64]:
    """Apply float64 Gaussian smoothing to an N-D array.

    Examples:
        >>> gaussian_blur_f64(np.ones((4, 4), dtype=np.float64), 1.0).dtype
        dtype('float64')
    """
    assert arr.dtype == np.float64
    res: object = _nd().gaussian_filter(arr, sigma=sigma, mode=mode)
    return _as_f64(res)


def gaussian_grad_mag_f64(
    arr: NDArray[np.float64],
    sigma: float,
) -> NDArray[np.float64]:
    """Compute float64 Gaussian gradient magnitude.

    Examples:
        >>> gaussian_grad_mag_f64(np.zeros((4, 4), dtype=np.float64), 1.0).dtype
        dtype('float64')
    """
    assert arr.dtype == np.float64
    res: object = _nd().gaussian_gradient_magnitude(arr, sigma=sigma)
    return _as_f64(res)


def binary_dilation_bool(
    mask: NDArray[np.bool_],
    iterations: int = 1,
) -> NDArray[np.bool_]:
    """Dilate a boolean N-D mask by ``iterations`` steps.

    Examples:
        >>> bool(binary_dilation_bool(np.array([False, True, False]), 1)[0])
        True
    """
    res: object = _nd().binary_dilation(mask, iterations=iterations)
    return _as_bool(res)


def binary_erosion_bool(
    mask: NDArray[np.bool_],
    iterations: int = 1,
) -> NDArray[np.bool_]:
    """Erode a boolean N-D mask by ``iterations`` steps.

    Examples:
        >>> bool(binary_erosion_bool(np.array([True, True, True]), 1)[1])
        True
    """
    res: object = _nd().binary_erosion(mask, iterations=iterations)
    return _as_bool(res)


def binary_closing_bool(
    mask: NDArray[np.bool_],
    iterations: int = 1,
) -> NDArray[np.bool_]:
    """Morphologically close a boolean N-D mask.

    Examples:
        >>> bool(binary_closing_bool(np.array([True, False, True]), 1)[1])
        True
    """
    res: object = _nd().binary_closing(mask, iterations=iterations)
    return _as_bool(res)


def binary_fill_holes_bool(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Fill enclosed holes inside a boolean N-D mask.

    Examples:
        >>> m = np.ones((3, 3), dtype=np.bool_)
        >>> m[1, 1] = False
        >>> bool(binary_fill_holes_bool(m)[1, 1])
        True
    """
    res: object = _nd().binary_fill_holes(mask)
    return _as_bool(res)


def label_components_i64(
    mask: NDArray[np.bool_],
    connectivity: int = 1,
) -> tuple[NDArray[np.int64], int]:
    """Label connected components of a boolean N-D mask.

    Examples:
        >>> lbl, n = label_components_i64(np.array([True, False, True]))
        >>> n
        2
    """
    struct: Any = _nd().generate_binary_structure(  # Any: scipy ndimage boundary
        mask.ndim, connectivity
    )
    raw: Any = _nd().label(mask, structure=struct)  # Any: scipy ndimage boundary
    labels_raw, count_raw = raw[0], raw[1]
    return _as_i64(labels_raw), int(count_raw)


# === Distance & resampling ===


def distance_transform_edt_f64(mask: NDArray[np.bool_]) -> NDArray[np.float64]:
    """Compute exact float64 Euclidean distance transform on a boolean mask.

    Examples:
        >>> distance_transform_edt_f64(np.array([False, True, True])).dtype
        dtype('float64')
    """
    res: object = _nd().distance_transform_edt(mask)
    return _as_f64(res)


def distance_transform_edt_with_indices(
    mask: NDArray[np.bool_],
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Compute exact float64 EDT along with nearest-background voxel indices.

    Examples:
        >>> d, idx = distance_transform_edt_with_indices(np.array([False, True, True]))
        >>> int(idx[0, 2])
        0
    """
    raw: Any = _nd().distance_transform_edt(  # Any: scipy ndimage boundary
        mask, return_distances=True, return_indices=True
    )
    return _as_f64(raw[0]), _as_i64(raw[1])


def map_coordinates_f64(
    arr: NDArray[np.float64],
    coords: NDArray[np.float64],
    order: int = 3,
    mode: str = "nearest",
    cval: float = 0.0,
) -> NDArray[np.float64]:
    """Sample a float64 array at fractional coordinates using B-spline interpolation.

    Examples:
        >>> src = np.array([0.0, 10.0, 20.0], dtype=np.float64)
        >>> float(map_coordinates_f64(src, np.array([[1.5]], dtype=np.float64), order=1)[0])
        15.0
    """
    assert arr.dtype == np.float64 and coords.dtype == np.float64
    res: object = _nd().map_coordinates(arr, coords, order=order, mode=mode, cval=cval)
    return _as_f64(res)


def zoom_f64(
    arr: NDArray[np.float64],
    zoom_factors: float | tuple[float, ...],
    order: int = 3,
) -> NDArray[np.float64]:
    """Resample a float64 array via spline zoom.

    Examples:
        >>> zoom_f64(np.ones((4, 4), dtype=np.float64), 0.5, order=1).shape
        (2, 2)
    """
    assert arr.dtype == np.float64
    res: object = _nd().zoom(arr, zoom=zoom_factors, order=order)
    return _as_f64(res)


def maximum_filter_f64(
    arr: NDArray[np.float64],
    size: int | tuple[int, ...],
) -> NDArray[np.float64]:
    """Apply a maximum filter of width ``size`` to a float64 array.

    Examples:
        >>> float(maximum_filter_f64(np.array([1.0, 5.0, 2.0], dtype=np.float64), 3)[0])
        5.0
    """
    assert arr.dtype == np.float64
    res: object = _nd().maximum_filter(arr, size=size)
    return _as_f64(res)


def minimum_filter_f64(
    arr: NDArray[np.float64],
    size: int | tuple[int, ...],
) -> NDArray[np.float64]:
    """Apply a minimum filter of width ``size`` to a float64 array.

    Examples:
        >>> float(minimum_filter_f64(np.array([1.0, 5.0, 2.0], dtype=np.float64), 3)[1])
        1.0
    """
    assert arr.dtype == np.float64
    res: object = _nd().minimum_filter(arr, size=size)
    return _as_f64(res)


def convolve1d_f64(
    arr: NDArray[np.float64],
    weights: NDArray[np.float64],
    axis: int = -1,
    mode: str = "reflect",
) -> NDArray[np.float64]:
    """Apply a 1D float64 convolution along ``axis``.

    Examples:
        >>> k = np.array([0.25, 0.5, 0.25], dtype=np.float64)
        >>> float(convolve1d_f64(np.ones(4, dtype=np.float64), k)[1])
        1.0
    """
    assert arr.dtype == np.float64 and weights.dtype == np.float64
    res: object = _nd().convolve1d(arr, weights=weights, axis=axis, mode=mode)
    return _as_f64(res)


# === Optimization ===


def minimize_bounded_f64(
    fn: Callable[[NDArray[np.float64]], float],
    x0: NDArray[np.float64],
    bounds: Sequence[tuple[float, float]],
    maxiter: int = 400,
) -> tuple[NDArray[np.float64], float]:
    """Minimize a float64 scalar objective over box bounds via Powell.

    Examples:
        >>> x, f = minimize_bounded_f64(
        ...     lambda v: float((v[0] - 2.0) ** 2),
        ...     np.array([0.0], dtype=np.float64),
        ...     [(0.0, 5.0)],
        ... )
        >>> abs(float(x[0]) - 2.0) < 1e-4 and f < 1e-8
        True
    """
    assert x0.dtype == np.float64
    res: Any = _opt().minimize(  # Any: scipy.optimize.OptimizeResult lacks strict stubs
        fn,
        x0,
        method="Powell",
        bounds=list(bounds),
        options={"maxiter": maxiter, "ftol": 1e-8},
    )
    return _as_f64(res.x), float(res.fun)


# === OME-Zarr 2x2x2 pyramid pooling ===


def _pad_odd_axis_u8(arr: NDArray[np.uint8]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pad any odd axis by 1 with zero value and zero weight so mean averages valid children."""
    pad_spec = tuple((0, dim % 2) for dim in arr.shape)
    vals = np.pad(arr.astype(np.float64), pad_spec, mode="constant", constant_values=0.0)
    weights = np.pad(
        np.ones(arr.shape, dtype=np.float64),
        pad_spec,
        mode="constant",
        constant_values=0.0,
    )
    return vals, weights


def reduce_box_2x_u8(volume_u8: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Reduce a 3D uint8 volume by 2x2x2 box mean with IEEE round-to-even (``np.rint``).

    Examples:
        >>> blk = np.full((2, 2, 2), 100, dtype=np.uint8)
        >>> int(reduce_box_2x_u8(blk)[0, 0, 0])
        100
    """
    if volume_u8.ndim != 3:
        raise ValueError(f"Expected 3D uint8 array, got shape {volume_u8.shape}")
    if volume_u8.dtype != np.uint8:
        raise ValueError(f"Expected uint8 dtype, got {volume_u8.dtype}")
    z, y, x = volume_u8.shape
    if z % 2 == 0 and y % 2 == 0 and x % 2 == 0:
        reshaped = volume_u8.astype(np.float64).reshape(z // 2, 2, y // 2, 2, x // 2, 2)
        mean_f64 = reshaped.mean(axis=(1, 3, 5))
        return np.clip(np.rint(mean_f64), 0.0, 255.0).astype(np.uint8)
    vals, weights = _pad_odd_axis_u8(volume_u8)
    pz, py, px = vals.shape
    num = vals.reshape(pz // 2, 2, py // 2, 2, px // 2, 2).sum(axis=(1, 3, 5))
    den = np.maximum(1.0, weights.reshape(pz // 2, 2, py // 2, 2, px // 2, 2).sum(axis=(1, 3, 5)))
    return np.clip(np.rint(num / den), 0.0, 255.0).astype(np.uint8)


def reduce_pyramid_u8(volume_u8: NDArray[np.uint8], steps: int) -> NDArray[np.uint8]:
    """Apply ``reduce_box_2x_u8`` sequentially ``steps`` times.

    Examples:
        >>> reduce_pyramid_u8(np.full((4, 4, 4), 42, dtype=np.uint8), 2).shape
        (1, 1, 1)
    """
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    cur = volume_u8
    for _ in range(steps):
        cur = reduce_box_2x_u8(cur)
    return cur

