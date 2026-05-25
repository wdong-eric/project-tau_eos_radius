"""Plot timing comparisons from saved parallel-KF benchmark JSON files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BENCHMARK_ORDER = [
    "prepare_only",
    "skf_states",
    "pkf_states",
    "skf_likelihood",
    "pkf_likelihood",
    "e2e_skf_likelihood",
    "e2e_pkf_likelihood",
]

BENCHMARK_LABELS = {
    "prepare_only": "Prepare",
    "skf_states": "SKF states",
    "pkf_states": "PKF states",
    "skf_likelihood": "SKF likelihood",
    "pkf_likelihood": "PKF likelihood",
    "e2e_skf_likelihood": "E2E SKF likelihood",
    "e2e_pkf_likelihood": "E2E PKF likelihood",
}

HARDWARE_LABELS = {
    "AMDEPYC7543": "AMD EPYC 7543",
    "IntelGold6140": "Intel Gold 6140",
    "A100": "NVIDIA A100",
    "P100": "NVIDIA P100",
}

DEVICE_HATCHES = {
    "cpu": "",
    "gpu": "//",
}


def parse_result_name(path: Path) -> tuple[str, str, str]:
    """Extract cluster, device kind, and hardware from the saved result filename."""
    stem = path.stem.strip()
    prefix = "pkf-bench-"
    if not stem.startswith(prefix):
        raise ValueError(f"Expected filename to start with {prefix!r}: {path.name}")

    match = re.fullmatch(r"(?P<cluster>.+)_(?P<device>cpu|gpu)-(?P<hardware>.+)", stem.removeprefix(prefix))
    if match is None:
        raise ValueError(f"Expected filename shape {prefix}<cluster>_<cpu|gpu>-<hardware>.json: {path.name}")
    return match.group("cluster"), match.group("device"), match.group("hardware").strip()


def load_results(results_dir: Path) -> list[dict[str, object]]:
    """Load benchmark results and validate that each has the expected measurements."""
    results = []
    for path in sorted(results_dir.glob("pkf-bench-*.json")):
        with path.open() as fp:
            payload = json.load(fp)

        missing = [key for key in BENCHMARK_ORDER if key not in payload["benchmarks"]]
        if missing:
            raise ValueError(f"{path} is missing benchmark results: {missing}")

        cluster, device, hardware = parse_result_name(path)
        label = f"{cluster} {device.upper()}\n{HARDWARE_LABELS.get(hardware, hardware)}"
        results.append(
            {
                "path": path,
                "cluster": cluster,
                "device": device,
                "hardware": hardware,
                "label": label,
                "benchmarks": payload["benchmarks"],
            }
        )

    if not results:
        raise ValueError(f"No pkf-bench-*.json files found in {results_dir}")

    return sorted(results, key=lambda item: (item["device"] == "gpu", item["cluster"], item["hardware"]))


def plot_results(results: list[dict[str, object]], out_path: Path) -> None:
    """Create a grouped bar chart of benchmark timings."""
    benchmark_labels = [BENCHMARK_LABELS[key] for key in BENCHMARK_ORDER]
    x = np.arange(len(BENCHMARK_ORDER))
    bar_width = min(0.18, 0.8 / len(results))
    offsets = (np.arange(len(results)) - (len(results) - 1) / 2) * bar_width
    palette = plt.get_cmap("tab10").colors
    if len(results) > len(palette):
        raise ValueError(f"Plot supports up to {len(palette)} runs with distinct colors.")

    fig, ax = plt.subplots(figsize=(13.0, 6.8), constrained_layout=True)

    for color, offset, result in zip(palette[: len(results)], offsets, results, strict=True):
        benchmarks = result["benchmarks"]
        means = np.array([benchmarks[key]["mean_s"] for key in BENCHMARK_ORDER])
        stds = np.array([benchmarks[key]["std_s"] for key in BENCHMARK_ORDER])
        device = result["device"]
        ax.bar(
            x + offset,
            means,
            width=bar_width,
            yerr=stds,
            capsize=3,
            label=result["label"],
            color=color,
            hatch=DEVICE_HATCHES[device],
            alpha=0.9,
            edgecolor="black",
            linewidth=0.5,
        )

    ax.set_title("Parallel-KF benchmark performance by CPU/GPU")
    ax.set_ylabel("Mean runtime per call (seconds, log scale)")
    ax.set_xticks(x)
    ax.set_xticklabels(benchmark_labels, rotation=22, ha="right")
    ax.set_yscale("log")
    ax.grid(axis="y", which="both", linestyle=":", linewidth=0.7, alpha=0.55)
    ax.legend(title="Run", ncols=2, frameon=False)
    ax.text(
        0.995,
        0.02,
        "Lower is faster. Error bars show 1 standard deviation across 50 iterations.",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("benchmark/results"),
        help="Directory containing pkf-bench-*.json files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("benchmark/results/performance_comparison.png"),
        help="Output plot path.",
    )
    args = parser.parse_args()

    results = load_results(args.results_dir)
    plot_results(results, args.out)
    print(f"Saved benchmark comparison plot to {args.out}")


if __name__ == "__main__":
    main()
