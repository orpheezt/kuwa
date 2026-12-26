import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def validate_kernel(height: int, width: int, kernel_size: int) -> None:
    if (
        not isinstance(kernel_size, (int, np.integer))
        or kernel_size < 3
        or kernel_size % 2 == 0
    ):
        raise ValueError("kernel_size must be an odd integer >= 3")
    if kernel_size // 2 >= min(height, width):
        raise ValueError("Reflection radius must be smaller than both image dimensions")


def reference_filter(image: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Double precision, reflected boundaries, first minimum in raster order."""
    h, w = image.shape[:2]
    validate_kernel(h, w, kernel_size)
    r = kernel_size // 2
    x = image.reshape(h, w, -1).astype(np.float64)
    padded = np.pad(x, ((r, r), (r, r), (0, 0)), mode="reflect")
    intensity = padded @ [0.299, 0.587, 0.114] if x.shape[-1] == 3 else padded.mean(-1)

    def mean(a: np.ndarray) -> np.ndarray:
        # Separate axes to avoid materializing all square windows.
        rows = sliding_window_view(a, r + 1, axis=1).mean(-1)
        return sliding_window_view(rows, r + 1, axis=0).mean(-1)

    variance = mean(intensity**2) - mean(intensity) ** 2
    channel_means = [mean(padded[:, :, c]) for c in range(x.shape[-1])]
    best = np.full((h, w), np.inf)
    output = np.empty_like(x)
    for y in (0, r):
        for z in (0, r):
            region = np.s_[y : y + h, z : z + w]
            candidate = variance[region]
            take = candidate < best - 1e-14
            best[take] = candidate[take]
            for c, ch_mean in enumerate(channel_means):
                output[:, :, c][take] = ch_mean[region][take]
    return output.reshape(image.shape)
