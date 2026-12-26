import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from importlib.metadata import distributions
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import typer
from PIL import Image

from ._protocol import KuwaharaFilter
from ._reference import reference_filter, validate_kernel


def _count_kuwahara_flops(
    height: int, width: int, kernel_size: int, channels: int = 3
) -> int:
    r = (kernel_size - 1) // 2
    s = r + 1
    H, W, C = height, width, channels

    flops = (3 + C) * H * W

    for _ in range(4):
        flops += 2 * H * W * s * s
        flops += (H + r) * (W + r)
        flops += 2 * H * W * s * s
        flops += 2 * H * W
        flops += 2 * C * H * W * s * s

    return flops


def environment() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except OSError, subprocess.CalledProcessError:
        commit = None
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        cpu = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            cpu,
        )
    return {
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "available_cpus": os.process_cpu_count(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "commit": commit,
        "packages": {d.name: d.version for d in distributions()},
        "settings": {
            k: v
            for k, v in os.environ.items()
            if k
            in {
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "CUDA_VISIBLE_DEVICES",
                "JAX_PLATFORMS",
                "JAX_ENABLE_X64",
                "XLA_FLAGS",
                "OMP_PROC_BIND",
                "OMP_PLACES",
                "NUMBA_THREADING_LAYER",
                "TORCHINDUCTOR_COMPILE_THREADS",
            }
        },
    }


def make_bench_app(
    variants: Mapping[str, KuwaharaFilter],
    name: str,
    prepare: Callable[[np.ndarray, int, str], float] | None = None,
    device: Callable[[], str] = lambda: "cpu",
) -> typer.Typer:
    app = typer.Typer()
    variant_names = list(variants.keys())

    @app.command()
    def run(
        image: Annotated[str | None, typer.Argument(help="Path to input image")] = None,
        kernel_size: Annotated[int, typer.Option(help="Kernel size (odd, >=3)")] = 5,
        warmup: Annotated[int, typer.Option(help="Number of warmup runs")] = 3,
        runs: Annotated[int, typer.Option(help="Number of timed runs")] = 10,
        variant: Annotated[
            str,
            typer.Option(help=f"Variant to run: {', '.join(variant_names)}"),
        ] = variant_names[0],
        json_output: Annotated[
            bool, typer.Option("--json", help="Output JSON")
        ] = False,
        list_variants: Annotated[
            bool,
            typer.Option("--list-variants", help="List available variants and exit"),
        ] = False,
        max_side: Annotated[int | None, typer.Option(min=2)] = None,
        environment_only: Annotated[bool, typer.Option("--environment")] = False,
        save_output_dir: Annotated[
            str | None,
            typer.Option("--save-output-dir", help="Directory to save output image"),
        ] = None,
    ):
        if list_variants:
            print(f"Available variants for {name}: {', '.join(variant_names)}")
            raise typer.Exit()

        if environment_only:
            print(
                json.dumps(
                    {**environment(), "device": device(), "variants": variant_names}
                )
            )
            return
        if image is None:
            typer.echo("Error: Missing argument 'IMAGE'.", err=True)
            raise typer.Exit(code=2)

        if variant not in variants:
            valid = ", ".join(variant_names)
            typer.echo(f"Unknown variant '{variant}'. Valid: {valid}", err=True)
            raise typer.Exit(code=1)

        filter_fn = variants[variant]
        backend_label = f"{name}/{variant}"

        if warmup < 0 or runs < 1:
            raise typer.BadParameter(
                "warmup must be nonnegative and runs must be positive"
            )
        with Image.open(image) as source:
            if max_side:
                source.thumbnail((max_side, max_side))
            img = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
        h, w, c = img.shape
        try:
            validate_kernel(h, w, kernel_size)
        except ValueError as error:
            raise typer.BadParameter(str(error)) from error
        hardware = device()
        compilation = prepare(img, kernel_size, variant) if prepare else 0.0
        for _ in range(warmup):
            filter_fn(img, kernel_size)
        timings: list[float] = []
        result: np.ndarray | None = None
        for _ in range(runs):
            result = None
            start = time.perf_counter()
            result = filter_fn(img, kernel_size)
            timings.append((time.perf_counter() - start) * 1000)
        if result is None:
            raise RuntimeError("Benchmark produced no output")
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
            1024**2 if sys.platform == "darwin" else 1024
        )
        samples = np.asarray(timings)
        mean = float(samples.mean())
        std = float(samples.std(ddof=1)) if runs > 1 else None
        ci = None
        if std is not None:
            margin = 1.96 * std / np.sqrt(runs)
            ci = [mean - margin, mean + margin]
        total = _count_kuwahara_flops(h, w, kernel_size, c)
        reference = reference_filter(img, kernel_size)
        diff = np.abs(reference - result)
        files = {}
        if save_output_dir:
            directory = Path(save_output_dir)
            directory.mkdir(parents=True, exist_ok=True)
            stem = (
                Path(image).stem
                + "-"
                + hashlib.sha256(str(Path(image).resolve()).encode()).hexdigest()[:12]
            )
            prefix = f"{stem}_k{kernel_size}"
            for key, array, filename in (
                ("reference", reference, prefix + "_reference.png"),
                ("output", result, f"{prefix}_{name}_{variant}.png"),
            ):
                path = directory / filename
                if key == "output" or not path.exists():
                    Image.fromarray(
                        np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)
                    ).save(path)
                files[key] = str(path.resolve())
        data = {
            "backend": name,
            "variant": variant,
            "kernel_size": kernel_size,
            "image": {"path": image, "shape": list(img.shape)},
            "files": files,
            "config": {"warmup": warmup, "runs": runs, "max_side": max_side},
            "environment": {**environment(), "device": hardware},
            "compile_ms": compilation * 1000,
            "peak_rss_mib": peak,
            "mpix_s": h * w / (mean * 1000),
            "timing_ms": {
                "mean": mean,
                "median": float(np.median(samples)),
                "p95": float(np.percentile(samples, 95)),
                "std": std,
                "min": float(samples.min()),
                "max": float(samples.max()),
                "samples": timings,
            },
            "ci_95": ci,
            "error": {"mae": float(diff.mean()), "max": float(diff.max())},
            "flops": {
                "total": total,
                "gflops": total / (mean * 1e6),
                "gflops_lo": total / (ci[1] * 1e6) if ci else None,
                "gflops_hi": total / (ci[0] * 1e6) if ci and ci[0] > 0 else None,
            },
        }
        if json_output:
            print(json.dumps(data, allow_nan=False))
        else:
            print(
                f"{backend_label}  {img.shape}  k={kernel_size}  warmup={warmup} runs={runs}"
            )
            print(
                f"Mean {mean:.3f} ms  median {data['timing_ms']['median']:.3f} ms  p95 {data['timing_ms']['p95']:.3f} ms"
            )
            print(
                f"{data['mpix_s']:.2f} MPix/s  {data['flops']['gflops']:.2f} effective GFLOPS"
            )
            print(
                f"Compile {compilation * 1000:.2f} ms  peak RSS {peak:.1f} MiB  MAE {diff.mean():.4g}"
            )

    return app
