from time import perf_counter
from typing import Any

import numpy as np
import torch
from kuwahara import KuwaharaFilter, make_bench_app

from ._kernel import (
    experimental_variants,
    get_compile_variants,
    kuwahara_filter_torch_eager,
)

_compile_variants = get_compile_variants()

variants: dict[str, KuwaharaFilter] = {
    "eager": kuwahara_filter_torch_eager,
    **experimental_variants(),
    **_compile_variants,
}


def prepare(img: np.ndarray, k: int, variant: str) -> float:
    if variant not in _compile_variants:
        return 0.0
    try:
        from torch._dynamo.callback import callback_handler
    except ImportError:
        start = perf_counter()
        variants[variant](img, k)
        return perf_counter() - start

    elapsed = 0.0
    start = 0.0

    def begin(_args: Any) -> None:
        nonlocal start
        start = perf_counter()

    def end(_args: Any) -> None:
        nonlocal elapsed
        elapsed += perf_counter() - start

    callback_handler.register_start_callback(begin)
    callback_handler.register_end_callback(end)
    try:
        variants[variant](img, k)
    finally:
        callback_handler.remove_start_callback(begin)
        callback_handler.remove_end_callback(end)
    return elapsed


def device() -> str:
    return (
        torch.cuda.get_device_name()
        if torch.cuda.is_available()
        else f"CPU ({torch.get_num_threads()} threads)"
    )


app = make_bench_app(variants, "kuwahara-torch", prepare, device)
