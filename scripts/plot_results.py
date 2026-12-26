#!/usr/bin/env python3
# /// script
# requires-python = ">=3.15"
# dependencies = ["typer>=0.30.1", "matplotlib>=3.11.1"]
# ///
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Any

import matplotlib
from matplotlib.ticker import FuncFormatter
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import typer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

app = typer.Typer()


LABELS = {
    "timing": "Mean time (ms)",
    "throughput": "Throughput (MPix/s)",
    "flops": "Effective GFLOPS",
    "memory": "Peak process RSS (MiB)",
    "speedup": "Speedup (×)",
    "compile": "Compilation (ms)",
    "accuracy": "Mean absolute error",
}


def label(row: dict[str, Any]) -> str:
    return f"{row['backend']}/{row.get('variant', 'default')}"


def compare(rows: list[dict[str, Any]], path: Path, title: str) -> None:
    def preview(filename: str) -> np.ndarray:
        with Image.open(filename) as image:
            image.thumbnail((640, 480))
            return np.asarray(image, dtype=np.float32) / 255.0

    ref = preview(rows[0]["files"]["reference"])
    fig, axes = plt.subplots(
        len(rows), 3, squeeze=False, figsize=(11, 3 * len(rows)), layout="constrained"
    )
    for row, (a, b, c) in zip(rows, axes):
        out = preview(row["files"]["output"])
        diff = np.abs(out - ref).max(-1)
        max_diff = float(diff.max())
        a.imshow(ref)
        a.set_title("NumPy reference")
        b.imshow(out)
        b.set_title(label(row))
        im = c.imshow(diff, cmap="magma", vmin=0, vmax=max(max_diff, 1e-6))
        c.set_title(f"Max channel diff (max={max_diff:.4g})")
        fig.colorbar(im, ax=c)
        for ax in (a, b, c):
            ax.axis("off")
    fig.suptitle(title)
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"Saved {path}")


MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">", "h", "d"]
BACKEND_LINESTYLES = {
    "kuwahara-torch": "-",
    "kuwahara-numba": "--",
    "kuwahara-jax": "-.",
}


def _series_palette(n: int) -> list[Any]:
    cmap = plt.get_cmap("tab20")
    order = [*range(0, 20, 2), *range(1, 20, 2)]
    return [cmap(order[i % len(order)]) for i in range(n)]


def _short_label(name: str) -> str:
    return name.removeprefix("kuwahara-")


def _format_log_tick(value: float, _pos: Any) -> str:
    if value <= 0:
        return ""
    if value >= 1:
        return f"{value:g}"
    return f"{value:.3g}"


def _place_right_labels(
    ax: Any,
    items: list[tuple[float, float, str, Any]],
    use_log: bool,
) -> None:
    """Place non-overlapping end-of-line labels on the right side of an axis."""
    if not items:
        return
    ymin, ymax = ax.get_ylim()
    if use_log:
        lo, hi = np.log10(max(ymin, 1e-12)), np.log10(max(ymax, 1e-11))
        coords = [
            (x, float(np.log10(max(y, 1e-12))), text, c) for x, y, text, c in items
        ]
    else:
        lo, hi = ymin, ymax
        coords = list(items)

    # Sort bottom-to-top and relax positions to stay within [lo, hi] with min_gap.
    coords.sort(key=lambda item: item[1])
    span = max(hi - lo, 1e-9)
    pad = 0.02 * span
    lo_bound, hi_bound = lo + pad, hi - pad
    n = len(coords)
    min_gap = min(span / max(n + 3, 14), (hi_bound - lo_bound) / max(n - 1, 1))
    ys = [min(max(item[1], lo_bound), hi_bound) for item in coords]
    for i in range(1, n):
        if ys[i] - ys[i - 1] < min_gap:
            ys[i] = ys[i - 1] + min_gap
    if ys[-1] > hi_bound:
        ys[-1] = hi_bound
        for i in range(n - 2, -1, -1):
            if ys[i + 1] - ys[i] < min_gap:
                ys[i] = ys[i + 1] - min_gap

    xmin, xmax = ax.get_xlim()
    x_span = max(xmax - xmin, 1.0)
    x_text = xmax + 0.02 * x_span
    ax.set_xlim(xmin, xmax + 0.42 * x_span)

    for (x_pt, y_orig, text, color), y_pos in zip(coords, ys):
        y_draw = 10**y_pos if use_log else y_pos
        y_pt = 10**y_orig if use_log else y_orig
        r, g, b = color[:3]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        text_color = (r * 0.72, g * 0.72, b * 0.72) if lum > 0.65 else color
        ax.annotate(
            text,
            xy=(x_pt, y_pt),
            xytext=(x_text, y_draw),
            color=text_color,
            fontsize=7.5,
            va="center",
            ha="left",
            arrowprops={
                "arrowstyle": "-",
                "color": text_color,
                "alpha": 0.45,
                "lw": 0.8,
                "shrinkA": 2,
                "shrinkB": 3,
            },
        )


LOWER_IS_BETTER = {"timing", "memory", "compile", "accuracy"}


def _bar_chart(
    series: list[tuple[str, list[float], list[float], list[tuple[float, float]]]],
    path: Path,
    title: str,
    metric: str,
    baseline: str,
    kernel_size: float,
    log_scale: bool,
    dual_panel: bool,
) -> None:
    ranked = sorted(
        series,
        key=lambda item: item[2][0],
        reverse=metric not in LOWER_IS_BETTER,
    )
    colors = _series_palette(len(ranked))
    labels = [_short_label(name) for name, _, _, _ in ranked]
    values = [ys[0] for _, _, ys, _ in ranked]
    errs = [e[0] for _, _, _, e in ranked]
    has_err = any(lo > 0 or hi > 0 for lo, hi in errs)
    y_pos = np.arange(len(ranked))
    height = max(4.2, 0.45 * len(ranked) + 1.4)

    if dual_panel:
        fig, axes = plt.subplots(
            1, 2, figsize=(14.5, height), sharey=True, layout="constrained"
        )
        panels = [(axes[0], False, "Linear"), (axes[1], True, "Log scale")]
    else:
        fig, ax = plt.subplots(figsize=(9.5, height), layout="constrained")
        panels = [(ax, log_scale, None)]

    chart_title = f"{title} (k={int(kernel_size)})" + (
        f" vs {_short_label(baseline)}" if metric == "speedup" else ""
    )
    for idx, (ax, use_log, subtitle) in enumerate(panels):
        bars = ax.barh(
            y_pos,
            values,
            xerr=np.asarray(errs).T if has_err else None,
            color=colors,
            alpha=0.88,
            height=0.68,
            error_kw={"elinewidth": 1.1, "capsize": 2.5, "alpha": 0.45},
            zorder=3,
        )
        ax.set_yticks(y_pos)
        if idx == 0:
            ax.set_yticklabels(labels, fontsize=8.5)
            ax.invert_yaxis()
        ax.set(
            xlabel=LABELS[metric],
            title=subtitle if subtitle else chart_title,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if use_log:
            ax.set_xscale("log")
            formatter = FuncFormatter(_format_log_tick)
            ax.xaxis.set_major_formatter(formatter)
            ax.xaxis.set_minor_formatter(formatter)
            ax.tick_params(axis="x", which="minor", labelsize=7)
            ax.grid(True, axis="x", which="major", alpha=0.3)
            ax.grid(True, axis="x", which="minor", alpha=0.14)
        else:
            ax.grid(True, axis="x", alpha=0.25)

        xmin, xmax = ax.get_xlim()
        if use_log:
            ax.set_xlim(xmin, xmax * 1.45)
        else:
            ax.set_xlim(xmin, xmax * 1.16)
        for bar, val, (_, hi) in zip(bars, values, errs):
            tip = val + hi
            x_text = tip * 1.05 if use_log else tip + (xmax - xmin) * 0.015
            ax.text(
                x_text,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4g}",
                va="center",
                ha="left",
                fontsize=7.5,
            )

    if dual_panel:
        fig.suptitle(chart_title)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")


def chart(
    groups: dict[str, list[dict[str, Any]]],
    path: Path,
    title: str,
    metric: str,
    baseline: str,
    error: str,
    log_scale: bool,
) -> bool:
    base = {r["kernel_size"]: r["timing_ms"]["mean"] for r in groups.get(baseline, [])}
    is_scatter = metric in ("compile", "accuracy")
    series: list[tuple[str, list[float], list[float], list[tuple[float, float]]]] = []
    for name, entries in groups.items():
        xs: list[float] = []
        ys: list[float] = []
        errs: list[tuple[float, float]] = []
        for r in sorted(entries, key=lambda row: row["kernel_size"]):
            k = r["kernel_size"]
            t = r["timing_ms"]["mean"]
            f = r.get("flops", {})
            y = {
                "timing": t,
                "throughput": r.get("mpix_s"),
                "memory": r.get("peak_rss_mib"),
                "flops": f.get("gflops"),
                "compile": r.get("compile_ms"),
                "accuracy": r.get("error", {}).get("mae"),
                "speedup": base[k] / t if k in base else None,
            }[metric]
            if y is None:
                continue
            xs.append(t if is_scatter else k)
            ys.append(float(y))
            lo = hi = 0.0
            if metric == "timing":
                if error == "std":
                    lo = hi = float(r["timing_ms"].get("std") or 0)
                elif error == "ci" and r.get("ci_95"):
                    lo = hi = float((r["ci_95"][1] - r["ci_95"][0]) / 2)
            if (
                metric == "flops"
                and error != "none"
                and f.get("gflops_hi")
                and f.get("gflops_lo")
            ):
                lo, hi = max(0.0, y - f["gflops_lo"]), max(0.0, f["gflops_hi"] - y)
            errs.append((lo, hi))
        if ys:
            series.append((name, xs, ys, errs))
    if not series:
        return False

    # Sort descending by rightmost value so legend matches top-to-bottom curve order.
    series.sort(key=lambda item: item[2][-1], reverse=True)
    colors = _series_palette(len(series))
    all_ys = [y for _, _, ys, _ in series for y in ys]
    all_xs = sorted({x for _, xs, _, _ in series for x in xs})
    pos_ys = [y for y in all_ys if y > 0]
    dual_panel = (
        not log_scale
        and not is_scatter
        and len(pos_ys) == len(all_ys)
        and (max(pos_ys) / min(pos_ys) >= 8.0)
    )
    single_x = not is_scatter and len(all_xs) == 1
    if single_x:
        _bar_chart(
            series, path, title, metric, baseline, all_xs[0], log_scale, dual_panel
        )
        return True

    if dual_panel:
        fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8), layout="constrained")
        panels = [(axes[0], False, "Linear"), (axes[1], True, "Log scale")]
    else:
        fig, ax = plt.subplots(figsize=(11, 5.8), layout="constrained")
        panels = [(ax, log_scale, None)]

    chart_title = title + (
        f" vs {_short_label(baseline)}" if metric == "speedup" else ""
    )
    xlabel = "Mean execution time (ms)" if is_scatter else "Kernel size"

    for panel_idx, (ax, use_log, subtitle) in enumerate(panels):
        right_labels: list[tuple[float, float, str, Any]] = []
        for i, (name, xs, ys, errs) in enumerate(series):
            backend = name.split("/", 1)[0]
            color = colors[i]
            marker = MARKERS[i % len(MARKERS)]
            linestyle = BACKEND_LINESTYLES.get(backend, ":")
            short = _short_label(name)
            legend_label = f"{short} ({ys[-1]:.4g})"
            if is_scatter:
                ax.scatter(
                    xs,
                    ys,
                    label=legend_label,
                    color=color,
                    marker=marker,
                    s=55,
                    edgecolors="white",
                    linewidths=0.6,
                    zorder=3,
                )
            else:
                line = ax.errorbar(
                    xs,
                    ys,
                    yerr=np.asarray(errs).T if np.any(errs) else None,
                    label=legend_label,
                    color=color,
                    marker=marker,
                    linestyle=linestyle,
                    linewidth=1.8,
                    markersize=6.5,
                    markeredgecolor="white",
                    markeredgewidth=0.6,
                    elinewidth=1.1,
                    capsize=2.5,
                    alpha=0.9,
                    zorder=3,
                )
                for bar in line[2]:
                    bar.set_alpha(0.4)
                for cap in line[1]:
                    cap.set_alpha(0.4)
            right_labels.append((xs[-1], ys[-1], f"{short} ({ys[-1]:.4g})", color))

        ax.set(
            xlabel=xlabel,
            ylabel=LABELS[metric],
            title=subtitle if subtitle else chart_title,
        )
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if not is_scatter and len(all_xs) <= 12:
            ax.set_xticks(all_xs)
        if use_log:
            ax.set_yscale("log")
            formatter = FuncFormatter(_format_log_tick)
            ax.yaxis.set_major_formatter(formatter)
            ax.yaxis.set_minor_formatter(formatter)
            ax.tick_params(axis="y", which="minor", labelsize=7)
            ax.grid(True, which="major", alpha=0.3)
            ax.grid(True, which="minor", alpha=0.14)
        else:
            ax.grid(True, alpha=0.25)

        if not is_scatter and panel_idx == len(panels) - 1:
            _place_right_labels(ax, right_labels, use_log)

    if dual_panel:
        fig.suptitle(chart_title)
    if is_scatter:
        panels[-1][0].legend(
            loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8, framealpha=0.9
        )

    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")
    return True


def _resolve_run_dir(run_id: str | None) -> Path:
    runs_dir = Path(os.environ.get("OUT_DIR", PROJECT_ROOT / "out")) / "runs"
    if run_id is not None:
        return runs_dir / run_id
    latest = runs_dir / "latest"
    if latest.is_symlink() and latest.exists():
        return latest.resolve()
    existing = (
        sorted(d for d in runs_dir.iterdir() if d.is_dir() and d.name != "latest")
        if runs_dir.is_dir()
        else []
    )
    if not existing:
        print("No runs found", file=sys.stderr)
        raise typer.Exit(code=1)
    return existing[-1]


@app.command()
def plot(
    run_id: Annotated[
        str | None,
        typer.Option("--run-id", help="Specific run ID (default: latest)"),
    ] = None,
    input: Annotated[
        str | None,
        typer.Option(
            "--input",
            help="Input JSON file (default: <run>/data/benchmark_results.json)",
        ),
    ] = None,
    output: Annotated[
        str | None,
        typer.Option(
            "--output",
            help="Output image path (default: <run>/plot/benchmark_plot_<metric>.png)",
        ),
    ] = None,
    log_scale: Annotated[
        bool, typer.Option("--log-scale", help="Log scale y-axis")
    ] = False,
    error: Annotated[
        str, typer.Option("--error", help="Error bar type: std, ci, or none")
    ] = "std",
    baseline: str | None = None,
    metric: Annotated[
        str,
        typer.Option(
            "--metric",
            help="timing, throughput, memory, speedup, flops, compile, accuracy, images or all",
        ),
    ] = "timing",
) -> None:

    run_dir = _resolve_run_dir(run_id) if not input else Path(input).parent
    data = json.loads(
        (Path(input) if input else run_dir / "data/benchmark_results.json").read_text()
    )
    by_image = defaultdict(list)
    for r in data.get("results", [data]):
        by_image[r["image"]["path"]].append(r)
    if not by_image:
        raise typer.BadParameter("No results")
    if metric not in (*LABELS, "all", "images") or error not in ("none", "std", "ci"):
        raise typer.BadParameter("Unknown metric or error")
    for image, rows in by_image.items():
        groups = defaultdict(list)
        for row in rows:
            groups[label(row)].append(row)
        name = baseline or min(groups)
        if name not in groups and metric in ("speedup", "all"):
            raise typer.BadParameter(f"Missing baseline {name}")
        image_suffix = (
            f"_{Path(image).stem}_{hashlib.sha256(image.encode()).hexdigest()[:10]}"
            if len(by_image) > 1
            else ""
        )
        for m in [*LABELS, "images"] if metric == "all" else [metric]:
            if output:
                dest = Path(output)
                if image_suffix:
                    dest = dest.with_stem(f"{dest.stem}{image_suffix}")
                if metric == "all":
                    dest = dest.with_stem(f"{dest.stem}_{m}")
            else:
                dest = run_dir / "plot" / f"benchmark_plot_{m}{image_suffix}.png"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if m == "images":
                kernels = sorted({r["kernel_size"] for r in rows})
                for k in kernels:
                    subset = [
                        r
                        for r in rows
                        if r["kernel_size"] == k
                        and r.get("files")
                        and all(Path(f).exists() for f in r["files"].values())
                    ]
                    if subset:
                        compare(
                            subset,
                            dest.with_stem(f"{dest.stem}_k{k}")
                            if len(kernels) > 1
                            else dest,
                            f"{Path(image).name} k={k}",
                        )
                    elif metric != "all":
                        raise typer.BadParameter("No saved images")
            elif (
                not chart(groups, dest, Path(image).name, m, name, error, log_scale)
                and metric != "all"
            ):
                raise typer.BadParameter(f"No {m} data")


@app.command(name="list")
def list_runs(
    after: Annotated[
        str | None, typer.Option("--after", help="Show runs after ISO datetime")
    ] = None,
    before: Annotated[
        str | None, typer.Option("--before", help="Show runs before ISO datetime")
    ] = None,
    limit: Annotated[
        int | None, typer.Option("--limit", help="Max number of runs to show")
    ] = None,
    json_output: Annotated[
        bool, typer.Option("--json", help="Output as JSON array")
    ] = False,
) -> None:
    runs_dir = Path(os.environ.get("OUT_DIR", PROJECT_ROOT / "out")) / "runs"
    if not runs_dir.is_dir():
        print("No runs directory", file=sys.stderr)
        raise typer.Exit(code=1)

    entries: list[dict] = []
    for d in sorted(runs_dir.iterdir()):
        if not d.is_dir() or d.name == "latest":
            continue
        events_path = d / "run_events.jsonl"
        results_path = d / "data" / "benchmark_results.json"

        status = "unknown"
        started_at = None
        events = []
        if events_path.exists():
            with open(events_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    ev = json.loads(line)
                    events.append(ev)
                    if ev["event"] == "started":
                        started_at = ev["timestamp"]
            if events:
                last_event = events[-1]["event"]
                if last_event == "complete":
                    status = "complete"
                elif last_event == "failed":
                    status = "failed"
                elif last_event == "interrupted":
                    status = "interrupted"
                else:
                    status = "in_progress"

        metadata = {}
        if results_path.exists():
            with open(results_path) as f:
                payload = json.load(f)
                metadata = payload.get("metadata", {})

        ts = started_at or metadata.get("timestamp")
        if ts is None:
            continue

        if after is not None and ts < after:
            continue
        if before is not None and ts > before:
            continue

        entries.append(
            {
                "timestamp": ts,
                "run_id": d.name,
                "status": status,
                "name": metadata.get("benchmark_name"),
                "images": metadata.get("images", []),
                "kernel_sizes": metadata.get("kernel_sizes", []),
                "num_backends": len(metadata.get("backends", [])),
            }
        )

    entries.sort(key=lambda e: e["timestamp"], reverse=True)
    if limit is not None:
        entries = entries[:limit]

    if json_output:
        print(json.dumps(entries, indent=2))
    else:
        header = f"{'TIMESTAMP':<32} {'RUN_ID':<38} {'STATUS':<14} {'NAME':<20} {'IMAGES':<8} {'BACKENDS':<9}"
        print(header)
        print("-" * len(header))
        for e in entries:
            name = e["name"] or "(none)"
            num_img = str(len(e["images"]))
            num_be = str(e["num_backends"])
            print(
                f"{e['timestamp']:<32} {e['run_id']:<38} {e['status']:<14} {name:<20} {num_img:<8} {num_be:<9}"
            )


if __name__ == "__main__":
    app()
