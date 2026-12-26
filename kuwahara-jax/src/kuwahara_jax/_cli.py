from functools import partial
from time import perf_counter

import jax
import numpy as np
from kuwahara import KuwaharaFilter, make_bench_app

from ._kernel import JaxMethod, _filter_jax, kuwahara_filter_jax

_METHODS: tuple[JaxMethod, ...] = ("default", "integral", "separable")

variants: dict[str, KuwaharaFilter] = {
    m: partial(kuwahara_filter_jax, method=m) for m in _METHODS
}


def prepare(img: np.ndarray, k: int, variant: str) -> float:
    channels = img.shape[2] if img.ndim == 3 else 1
    spec = jax.ShapeDtypeStruct((1, channels, *img.shape[:2]), img.dtype)
    with jax.enable_x64(variant == "integral"):
        start = perf_counter()
        _filter_jax.lower(spec, k, variant).compile()
        return perf_counter() - start


app = make_bench_app(
    variants, "kuwahara-jax", prepare, lambda: str(jax.devices()[0].device_kind)
)
