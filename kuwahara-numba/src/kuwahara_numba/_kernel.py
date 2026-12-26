from typing import TYPE_CHECKING, Literal

import numpy as np
from kuwahara import validate_kernel
from numba import njit

NumbaMethod = Literal["default", "integral", "separable"]
_VALID_METHODS = ("default", "integral", "separable")

if TYPE_CHECKING:
    prange = range
else:
    from numba import prange


@njit(parallel=True, fastmath=True)
def _direct(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    img = image
    kernel_sz = kernel_size
    h, w = img.shape[:2]
    is_multichannel = img.ndim == 3
    c = img.shape[2] if is_multichannel else 1

    r = (kernel_sz - 1) // 2
    sub_size = r + 1
    num_pixels = sub_size * sub_size

    intensity = np.empty((h, w), dtype=img.dtype)
    if is_multichannel and c == 3:
        for i in prange(h):
            for j in range(w):
                intensity[i, j] = (
                    0.299 * img[i, j, 0] + 0.587 * img[i, j, 1] + 0.114 * img[i, j, 2]
                )
    elif is_multichannel:
        for i in prange(h):
            for j in range(w):
                val = 0.0
                for ch in range(c):
                    val += img[i, j, ch]
                intensity[i, j] = val / c
    else:
        intensity = img.copy()

    output = np.empty_like(img)

    quadrant_offsets = np.array(
        [
            [-r, 0, -r, 0],
            [-r, 0, 0, r],
            [0, r, -r, 0],
            [0, r, 0, r],
        ],
        dtype=np.int64,
    )

    for i in prange(h):
        for j in range(w):
            min_var = 1e18
            best_q = 0

            for q in range(4):
                r_start = quadrant_offsets[q, 0]
                r_end = quadrant_offsets[q, 1]
                c_start = quadrant_offsets[q, 2]
                c_end = quadrant_offsets[q, 3]

                sum_int = 0.0
                sum_sq_int = 0.0

                for y in range(r_start, r_end + 1):
                    py = abs(i + y)
                    if py >= h:
                        py = 2 * h - 2 - py
                    for x in range(c_start, c_end + 1):
                        px = abs(j + x)
                        if px >= w:
                            px = 2 * w - 2 - px
                        val = intensity[py, px]
                        sum_int += val
                        sum_sq_int += val * val

                mean_int = sum_int / num_pixels
                var = (sum_sq_int / num_pixels) - (mean_int * mean_int)

                if var < min_var:
                    min_var = var
                    best_q = q

            r_start = quadrant_offsets[best_q, 0]
            r_end = quadrant_offsets[best_q, 1]
            c_start = quadrant_offsets[best_q, 2]
            c_end = quadrant_offsets[best_q, 3]

            if is_multichannel:
                for ch in range(c):
                    sum_channel = 0.0
                    for y in range(r_start, r_end + 1):
                        py = abs(i + y)
                        if py >= h:
                            py = 2 * h - 2 - py
                        for x in range(c_start, c_end + 1):
                            px = abs(j + x)
                            if px >= w:
                                px = 2 * w - 2 - px
                            sum_channel += img[py, px, ch]
                    output[i, j, ch] = sum_channel / num_pixels
            else:
                sum_val = 0.0
                for y in range(r_start, r_end + 1):
                    py = abs(i + y)
                    if py >= h:
                        py = 2 * h - 2 - py
                    for x in range(c_start, c_end + 1):
                        px = abs(j + x)
                        if px >= w:
                            px = 2 * w - 2 - px
                        sum_val += img[py, px]
                output[i, j] = sum_val / num_pixels

    return output


@njit(parallel=True)
def _box_integral(a: np.ndarray, n: int) -> np.ndarray:
    h, w, c = a.shape
    t = np.zeros((h + 1, w + 1, c), np.float64)
    out = np.empty((h - n + 1, w - n + 1, c), np.float64)
    for y in prange(h):
        for z in range(w):
            for k in range(c):
                t[y + 1, z + 1, k] = t[y + 1, z, k] + a[y, z, k]
    for z in prange(w):
        for y in range(h):
            for k in range(c):
                t[y + 1, z + 1, k] += t[y, z + 1, k]
    inv_area = 1.0 / (n * n)
    for y in prange(h - n + 1):
        for z in range(w - n + 1):
            for k in range(c):
                out[y, z, k] = (
                    t[y + n, z + n, k] - t[y, z + n, k] - t[y + n, z, k] + t[y, z, k]
                ) * inv_area
    return out


@njit(parallel=True)
def _box_separable(a: np.ndarray, n: int) -> np.ndarray:
    h, w, c = a.shape
    out_w = w - n + 1
    out_h = h - n + 1
    t = np.zeros((h, out_w, c), np.float64)
    out = np.empty((out_h, out_w, c), np.float64)
    for y in prange(h):
        for z in range(out_w):
            for k in range(c):
                val = 0.0
                for i in range(n):
                    val += a[y, z + i, k]
                t[y, z, k] = val
    inv_area = 1.0 / (n * n)
    for y in prange(out_h):
        for z in range(out_w):
            for k in range(c):
                val = 0.0
                for i in range(n):
                    val += t[y + i, z, k]
                out[y, z, k] = val * inv_area
    return out


def kuwahara_filter_numba(
    image: np.ndarray, kernel_size: int = 5, method: NumbaMethod = "default"
) -> np.ndarray:
    if method not in _VALID_METHODS:
        raise ValueError(f"Unknown method: {method!r}")
    h, w = image.shape[:2]
    validate_kernel(h, w, kernel_size)
    image = np.asarray(image, dtype=np.float32)
    if method == "default":
        return _direct(image, kernel_size)
    r = kernel_size // 2
    x = np.pad(image.reshape(h, w, -1), ((r, r), (r, r), (0, 0)), mode="reflect")
    intensity = (
        x @ [0.299, 0.587, 0.114] if x.shape[-1] == 3 else x.mean(-1, dtype=np.float64)
    )
    box_fn = _box_integral if method == "integral" else _box_separable
    stats = box_fn(np.dstack((intensity, intensity**2, x)), r + 1)
    var = stats[:, :, 1] - stats[:, :, 0] ** 2
    best = np.full((h, w), np.inf)
    out = np.empty((h, w, x.shape[-1]), np.float32)
    for y in (0, r):
        for z in (0, r):
            region = np.s_[y : y + h, z : z + w]
            take = var[region] < best
            best[take] = var[region][take]
            np.copyto(
                out, stats[region][:, :, 2:], where=take[:, :, None], casting="unsafe"
            )
    return out.reshape(image.shape)
