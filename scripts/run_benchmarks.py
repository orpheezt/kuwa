#!/usr/bin/env python3
# /// script
# requires-python = ">=3.15"
# dependencies = ["typer>=0.30.1", "pyyaml>=6.0.5"]
# ///
import hashlib
import json
import os
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "bench" / "default.yaml"
app = typer.Typer()


def run_bench(
    backend_dir: str,
    cmd: str,
    variant: str,
    image: str,
    kernel_size: int,
    warmup: int,
    runs: int,
    max_side: int | None = None,
    save_output_dir: str | None = None,
) -> dict | None:
    cmd_args = [
        "uv",
        "run",
        "--directory",
        str(PROJECT_ROOT / backend_dir),
        cmd,
        image,
        "--kernel-size",
        str(kernel_size),
        "--warmup",
        str(warmup),
        "--runs",
        str(runs),
        "--variant",
        variant,
        "--json",
    ]
    if max_side is not None:
        cmd_args.extend(["--max-side", str(max_side)])
    if save_output_dir is not None:
        cmd_args.extend(["--save-output-dir", save_output_dir])
    try:
        result = subprocess.run(cmd_args, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as e:
        if "Unknown variant" in e.stderr:
            print(f"  Skipping {variant} (not available)", file=sys.stderr)
            return None
        print(e.stderr, file=sys.stderr)
        raise
    return json.loads(result.stdout)


def _append_event(events_path: Path, event: dict) -> None:
    events_path.parent.mkdir(parents=True, exist_ok=True)
    with open(events_path, "a") as f:
        f.write(json.dumps(event, default=str) + "\n")


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checkpoint(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    tmp.replace(path)


def key(row: dict[str, Any]) -> tuple[str, str, str, int]:
    return (row["image"]["path"], row["backend"], row["variant"], row["kernel_size"])


def select_run(
    root: Path, resume: str | None, new: bool, signature: str
) -> tuple[Path, dict[str, Any] | None]:
    if new and resume:
        raise typer.BadParameter("Choose --new or --resume")
    candidate = root / (resume or "latest")
    if not new and candidate.is_dir():
        path = candidate / "data/benchmark_results.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved.get("metadata", {}).get("signature") == signature:
                return candidate.resolve(), saved
        if resume:
            raise typer.BadParameter(
                "Configuration, sources or environment changed. Use --new."
            )
    elif resume:
        raise typer.BadParameter("Cannot find requested run")
    return root / str(uuid.uuid7()), None


def _load_config(config_path: Path) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if cfg is None:
        print(f"Empty config: {config_path}", file=sys.stderr)
        raise typer.Exit(code=1)
    required_keys = ["backends", "images", "kernel_sizes"]
    for key in required_keys:
        if key not in cfg:
            print(f"Missing '{key}' in {config_path}", file=sys.stderr)
            raise typer.Exit(code=1)
    return cfg


@app.command()
def run(
    config: Annotated[
        str,
        typer.Option(
            "--config",
            "-c",
            help="Path to YAML benchmark config",
        ),
    ] = str(DEFAULT_CONFIG),
    images: Annotated[
        str | None,
        typer.Option(
            "--images",
            help="Comma-separated image paths (overrides config)",
        ),
    ] = None,
    kernel_sizes: Annotated[
        str | None,
        typer.Option(
            "--kernel-sizes",
            help="Comma-separated kernel sizes (overrides config)",
        ),
    ] = None,
    warmup: Annotated[
        int | None,
        typer.Option(
            "--warmup",
            help="Number of warmup runs (overrides config)",
        ),
    ] = None,
    runs: Annotated[
        int | None,
        typer.Option(
            "--runs",
            help="Number of timed runs (overrides config)",
        ),
    ] = None,
    max_side: Annotated[int | None, typer.Option(min=2)] = None,
    project: Annotated[
        str | None,
        typer.Option(
            "--project",
            help="Filter backends by project dir (comma-separated, overrides config)",
        ),
    ] = None,
    new: Annotated[
        bool,
        typer.Option(
            "--new",
            help="Start a new run instead of resuming",
        ),
    ] = False,
    resume: Annotated[
        str | None,
        typer.Option(
            "--resume",
            help="Resume a previous run (run ID or 'latest')",
        ),
    ] = None,
) -> None:
    os.environ.pop("VIRTUAL_ENV", None)
    config_path = Path(config).resolve()
    cfg = _load_config(config_path)

    benchmark_name = cfg.get("name")
    if images is not None:
        image_list = [str(Path(p).resolve()) for p in images.split(",")]
    else:
        image_list = [str(Path(p).resolve()) for p in cfg["images"]]
    if kernel_sizes is not None:
        ks_list = [int(x) for x in kernel_sizes.split(",")]
    else:
        ks_list = cfg["kernel_sizes"]
    if warmup is None:
        warmup = cfg.get("warmup", 3)
    if runs is None:
        runs = cfg.get("runs", 10)
    backends = [(b["dir"], b["cmd"], b["variants"]) for b in cfg["backends"]]

    if project is not None:
        project_dirs = set(project.split(","))
        backends = [b for b in backends if b[0] in project_dirs]
        if not backends:
            print(f"No matching backends for --project {project}", file=sys.stderr)
            raise typer.Exit(code=1)

    if max_side is None:
        max_side = cfg.get("max_side")
    if (
        not image_list
        or not ks_list
        or runs < 1
        or warmup < 0
        or any(k < 3 or k % 2 == 0 for k in ks_list)
    ):
        raise typer.BadParameter(
            "Require images, odd kernels >=3, runs >=1 and warmup >=0"
        )
    environments = {}
    for directory, cmd, _ in backends:
        environments[directory] = json.loads(
            subprocess.check_output(
                [
                    "uv",
                    "run",
                    "--directory",
                    str(PROJECT_ROOT / directory),
                    cmd,
                    "--environment",
                ],
                text=True,
            )
        )
    sources = [Path(__file__)]
    for directory in ["kuwahara", *environments]:
        base = PROJECT_ROOT / directory
        sources.extend((base / "src").rglob("*.py"))
        sources.extend(
            p for p in (base / "uv.lock", base / "pyproject.toml") if p.exists()
        )
    metadata = {
        "benchmark_name": benchmark_name,
        "config_path": str(config_path),
        "images": image_list,
        "kernel_sizes": ks_list,
        "backends": [{"backend": b, "cmd": c, "variants": v} for b, c, v in backends],
        "warmup": warmup,
        "runs": runs,
        "max_side": max_side,
        "environments": environments,
        "inputs": {p: digest(Path(p)) for p in image_list},
        "sources": {str(p.relative_to(PROJECT_ROOT)): digest(p) for p in sources},
    }
    signature = hashlib.sha256(
        json.dumps(metadata, sort_keys=True).encode()
    ).hexdigest()
    root = Path(os.environ.get("OUT_DIR", PROJECT_ROOT / "out")).resolve() / "runs"
    run_dir, saved = select_run(root, resume, new, signature)
    for name in ("data", "images", "plot"):
        (run_dir / name).mkdir(parents=True, exist_ok=True)
    path = run_dir / "data/benchmark_results.json"
    payload: dict = saved or {
        "metadata": dict(
            metadata,
            signature=signature,
            run_id=run_dir.name,
            timestamp=datetime.now(UTC).isoformat(),
        ),
        "results": [],
    }
    completed = {key(r) for r in payload["results"]}

    def event(kind: str, **fields: Any) -> None:
        _append_event(
            run_dir / "run_events.jsonl",
            dict(event=kind, timestamp=datetime.now(UTC).isoformat(), **fields),
        )

    if not saved:
        checkpoint(path, payload)
    event("resumed" if saved else "started")
    link = root / f".latest-{uuid.uuid4()}"
    link.symlink_to(run_dir.name, target_is_directory=True)
    link.replace(root / "latest")
    print(f"Run {run_dir.name} ({len(completed)} completed)", file=sys.stderr)
    try:
        for img in image_list:
            for ks in ks_list:
                for directory, cmd, variants in backends:
                    for variant in variants:
                        combo = (img, directory, variant, ks)
                        if combo in completed:
                            continue
                        fields = {
                            "image": img,
                            "backend": directory,
                            "variant": variant,
                            "kernel_size": ks,
                        }
                        print(
                            f"{directory}/{variant} k={ks} {Path(img).name}",
                            file=sys.stderr,
                        )
                        data = run_bench(
                            directory,
                            cmd,
                            variant,
                            img,
                            ks,
                            warmup,
                            runs,
                            max_side,
                            str(run_dir / "images"),
                        )
                        if data is None:
                            event("skipped", **fields)
                            continue
                        if key(data) != combo:
                            raise ValueError("Unexpected result identity")
                        payload["results"].append(data)
                        checkpoint(path, payload)
                        completed.add(combo)
                        event("result", **fields)
        if not completed:
            raise typer.BadParameter("No available variants")
        event("complete")
    except KeyboardInterrupt:
        event("interrupted")
        raise typer.Exit(130)
    except Exception:
        event("failed")
        raise


if __name__ == "__main__":
    app()
