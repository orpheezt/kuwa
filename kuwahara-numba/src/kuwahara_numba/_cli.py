from functools import partial
from time import perf_counter

import numba
import numpy as np
from kuwahara import KuwaharaFilter, make_bench_app

from ._kernel import (
    NumbaMethod,
    _box_integral,
    _box_separable,
    _direct,
    kuwahara_filter_numba,
)

_METHODS: tuple[NumbaMethod, ...] = ("default", "integral", "separable")

variants: dict[str, KuwaharaFilter] = {
    m: partial(kuwahara_filter_numba, method=m) for m in _METHODS
}


def prepare(img: np.ndarray, k: int, variant: str) -> float:
    start = perf_counter()
    if variant == "default":
        _direct.compile((numba.typeof(img), numba.typeof(k)))
    elif variant == "integral":
        _box_integral.compile((numba.float64[:, :, ::1], numba.typeof(k)))
    else:
        _box_separable.compile((numba.float64[:, :, ::1], numba.typeof(k)))
    return perf_counter() - start


app = make_bench_app(
    variants,
    "kuwahara-numba",
    prepare,
    lambda: f"CPU ({numba.get_num_threads()} threads)",
)
