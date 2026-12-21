#!/usr/bin/env python3
"""Create paper figures from repeated removal-layer benchmark JSON files."""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import apply_paper_style


apply_paper_style()


def load(pattern: str) -> list[dict[str, object]]:
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(pattern)
    return [json.loads(Path(path).read_text()) for path in paths]


def medians(runs: list[dict[str, object]], key: str) -> tuple[list[dict[str, object]], np.ndarray]:
    rows = runs[0][key]
    times = np.asarray(
        [[run[key][index]["seconds"] for run in runs] for index in range(len(rows))]
    )
    return rows, np.median(times, axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="experiments/results/gcp-e2-standard-4*.json",
        help="glob matching repeated benchmark JSON files",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/removal_scaling"),
    )
    args = parser.parse_args()
    runs = load(args.input)
    repeated, repeated_time = medians(runs, "repeated_alphabet_scaling")
    distinct, distinct_time = medians(runs, "output_sensitive_scaling")
    ranges, range_time = medians(runs, "numeric_range_scaling")

    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.0))

    repeated_n = np.asarray([row["n"] for row in repeated])
    repeated_states = np.asarray([row["state_counts"][4] for row in repeated])
    distinct_n = np.asarray([row["n"] for row in distinct])
    distinct_states = np.asarray([row["state_counts"][4] for row in distinct])
    axes[0].plot(repeated_n, repeated_states, marker="o", color="#1b9e77", label="9-point alphabet")
    axes[0].plot(distinct_n, distinct_states, marker="s", color="#d95f02", label="near collision-free")
    axes[0].set_yscale("log")
    axes[0].set_xscale("log", base=2)
    axes[0].set_xlabel("dataset size, n")
    axes[0].set_ylabel("reachable states at q=4")
    axes[0].set_title("State-space compression")
    axes[0].legend(frameon=False, fontsize=8)

    repeated_effort = 1000.0 * repeated_time / repeated_n
    distinct_effort = 1000.0 * distinct_time / distinct_n
    all_states = np.concatenate((repeated_states, distinct_states))
    all_effort = np.concatenate((repeated_effort, distinct_effort))
    axes[1].scatter(repeated_states, repeated_effort, marker="o", color="#1b9e77", label="9-point alphabet")
    axes[1].scatter(distinct_states, distinct_effort, marker="s", color="#d95f02", label="near collision-free")
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("reachable states at q=4")
    axes[1].set_ylabel("median milliseconds / record")
    axes[1].set_title("Output-sensitive runtime")
    correlation = np.corrcoef(np.log(all_states), np.log(all_effort))[0, 1]
    axes[1].text(0.04, 0.94, fr"corr(log S, log(t/n))={correlation:.2f}", transform=axes[1].transAxes, va="top")

    bounds = np.asarray([row["coordinate_bound"] for row in ranges])
    collision = np.asarray([row["q4_collision_ratio"] for row in ranges])
    axes[2].plot(bounds, collision, marker="o", color="#7570b3")
    axes[2].set_xscale("log", base=2)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_xlabel("integer coordinate bound")
    axes[2].set_ylabel(r"distinct sums / $\binom{n}{4}$")
    axes[2].set_title("Loss of lattice collisions")

    for label, axis in zip(("(a)", "(b)", "(c)"), axes):
        axis.text(-0.18, 1.08, label, transform=axis.transAxes, fontweight="bold")
        axis.grid(alpha=0.18, linewidth=0.6)
    figure.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(args.output.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(figure)

    summary = {
        "runs": len(runs),
        "median_total_seconds": statistics.median(float(run["total_seconds"]) for run in runs),
        "log_state_time_correlation": float(correlation),
    }
    args.output.with_name(args.output.name + "-figure-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
