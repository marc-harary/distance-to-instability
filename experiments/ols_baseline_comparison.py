#!/usr/bin/env python3
"""Compare exact OLS deletion profiles with common audit heuristics.

The comparison aligns the edit graph and output: all methods seek the minimum
and maximum first slope after exactly q record deletions.  Exact subset
enumeration is compared with a one-shot influence ranking, adaptive greedy
deletion, and a fixed-budget random search.  The influence method is an
AMIP-style first-order control, not a reproduction of any author's software.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import math
import random
import time
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import apply_paper_style


SEED = 20261120
apply_paper_style()


def coefficient(records: np.ndarray) -> float | None:
    design = np.column_stack([np.ones(len(records)), records[:, :2]])
    if np.linalg.matrix_rank(design) < 3:
        return None
    beta, *_ = np.linalg.lstsq(design, records[:, 2], rcond=None)
    return float(beta[1])


def retained(records: np.ndarray, removed: tuple[int, ...]) -> np.ndarray:
    mask = np.ones(len(records), dtype=bool)
    mask[list(removed)] = False
    return records[mask]


def exact_endpoints(records: np.ndarray, q: int) -> dict[str, object]:
    low = (math.inf, ())
    high = (-math.inf, ())
    undefined = None
    started = time.perf_counter()
    count = 0
    for removed in itertools.combinations(range(len(records)), q):
        count += 1
        value = coefficient(retained(records, removed))
        if value is None:
            undefined = removed
            continue
        if value < low[0]:
            low = (value, removed)
        if value > high[0]:
            high = (value, removed)
    return {
        "low": low[0],
        "high": high[0],
        "low_removed": list(low[1]),
        "high_removed": list(high[1]),
        "undefined_removed": None if undefined is None else list(undefined),
        "subsets": count,
        "seconds": time.perf_counter() - started,
    }


def influence_choices(records: np.ndarray, q: int) -> dict[str, object]:
    design = np.column_stack([np.ones(len(records)), records[:, :2]])
    gram_inverse = np.linalg.inv(design.T @ design)
    beta = gram_inverse @ design.T @ records[:, 2]
    residual = records[:, 2] - design @ beta
    deletion_delta = -np.asarray(
        [(gram_inverse @ design[index] * residual[index])[1] for index in range(len(records))]
    )
    low_removed = tuple(np.argsort(deletion_delta)[:q].tolist())
    high_removed = tuple(np.argsort(deletion_delta)[-q:].tolist())
    return {
        "low": coefficient(retained(records, low_removed)),
        "high": coefficient(retained(records, high_removed)),
        "low_removed": list(low_removed),
        "high_removed": list(high_removed),
    }


def greedy_choice(records: np.ndarray, q: int, minimize: bool) -> tuple[float | None, list[int]]:
    removed: list[int] = []
    for _ in range(q):
        candidates = []
        for index in range(len(records)):
            if index in removed:
                continue
            trial = tuple(sorted(removed + [index]))
            value = coefficient(retained(records, trial))
            if value is not None:
                candidates.append((value, index))
        if not candidates:
            return None, sorted(removed)
        selected = min(candidates) if minimize else max(candidates)
        removed.append(selected[1])
    return coefficient(retained(records, tuple(removed))), sorted(removed)


def random_choices(records: np.ndarray, q: int, rng: random.Random, budget: int) -> dict[str, object]:
    total = math.comb(len(records), q)
    if budget >= total:
        subsets = list(itertools.combinations(range(len(records)), q))
    else:
        subsets_set = set()
        while len(subsets_set) < budget:
            subsets_set.add(tuple(sorted(rng.sample(range(len(records)), q))))
        subsets = sorted(subsets_set)
    values = []
    undefined = None
    for removed in subsets:
        value = coefficient(retained(records, removed))
        if value is None:
            undefined = removed
        else:
            values.append((value, removed))
    low = min(values)
    high = max(values)
    return {
        "low": low[0],
        "high": high[0],
        "low_removed": list(low[1]),
        "high_removed": list(high[1]),
        "undefined_removed": None if undefined is None else list(undefined),
        "evaluated_subsets": len(subsets),
    }


def datasets(cache: Path) -> list[tuple[str, np.ndarray, str]]:
    rng = np.random.default_rng(SEED + 61)
    count = 22
    regular_x = rng.uniform(-1, 1, size=(count, 2))
    regular_y = 0.7 * regular_x[:, 0] - 0.35 * regular_x[:, 1] + rng.normal(0, 0.22, count)
    regular = np.column_stack([regular_x, np.clip(regular_y, -1, 1)])

    near_x1 = rng.uniform(-1, 1, count)
    near_x2 = np.clip(0.98 * near_x1 + rng.normal(0, 0.025, count), -1, 1)
    near_y = np.clip(0.6 * near_x1 - 0.2 * near_x2 + rng.normal(0, 0.18, count), -1, 1)
    near = np.column_stack([near_x1, near_x2, near_y])

    leverage = regular.copy()
    leverage[0] = np.asarray([1.0, -1.0, -1.0])
    leverage[1] = np.asarray([-1.0, 1.0, 1.0])

    archive = cache / "concrete-slump.zip"
    output = [
        ("regular", regular, "synthetic regular design"),
        ("near_collinear", near, "synthetic near-collinear design"),
        ("high_leverage", leverage, "synthetic high-leverage design"),
    ]
    if archive.exists():
        with zipfile.ZipFile(archive) as bundle:
            frame = pd.read_csv(io.BytesIO(bundle.read("slump_test.data")))
        raw = frame[["Cement", "Water", "SLUMP(cm)"]].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
        scaled = 2 * (raw - raw.min(axis=0)) / (raw.max(axis=0) - raw.min(axis=0)) - 1
        order = np.lexsort((scaled[:, 1], scaled[:, 0]))
        indices = order[np.linspace(0, len(order) - 1, count, dtype=int)]
        output.append(("concrete", scaled[indices], "UCI Concrete Slump; predictor-order sample"))
    return output


def run(cache: Path, quick: bool) -> dict[str, object]:
    rng = random.Random(SEED + 67)
    rows = []
    maximum_q = 3 if quick else 5
    budget = 200 if quick else 1000
    for dataset_id, records, description in datasets(cache):
        base = coefficient(records)
        for q in range(1, maximum_q + 1):
            exact = exact_endpoints(records, q)
            started = time.perf_counter()
            influence = influence_choices(records, q)
            influence_seconds = time.perf_counter() - started
            started = time.perf_counter()
            greedy_low, greedy_low_removed = greedy_choice(records, q, True)
            greedy_high, greedy_high_removed = greedy_choice(records, q, False)
            greedy_seconds = time.perf_counter() - started
            started = time.perf_counter()
            random_result = random_choices(records, q, rng, budget)
            random_seconds = time.perf_counter() - started
            methods = {
                "influence": {**influence, "seconds": influence_seconds},
                "greedy": {
                    "low": greedy_low,
                    "high": greedy_high,
                    "low_removed": greedy_low_removed,
                    "high_removed": greedy_high_removed,
                    "seconds": greedy_seconds,
                },
                "random": {**random_result, "seconds": random_seconds},
            }
            exact_range = max(exact["high"] - exact["low"], 1e-15)
            for method in methods.values():
                method["low_gap"] = None if method["low"] is None else method["low"] - exact["low"]
                method["high_gap"] = None if method["high"] is None else exact["high"] - method["high"]
                finite_gaps = [gap for gap in (method["low_gap"], method["high_gap"]) if gap is not None]
                method["normalized_worst_gap"] = max(finite_gaps) / exact_range
            rows.append(
                {
                    "dataset": dataset_id,
                    "description": description,
                    "n": len(records),
                    "q": q,
                    "base_beta1": base,
                    "exact": exact,
                    "methods": methods,
                }
            )
    return {
        "schema_version": 1,
        "seed": SEED + 67,
        "target": "minimum and maximum first OLS slope after exactly q deletions",
        "edit_graph": "record deletion",
        "random_search_budget": budget,
        "summary": {
            "datasets": len({row["dataset"] for row in rows}),
            "profiles": len(rows),
            "exact_subsets": sum(row["exact"]["subsets"] for row in rows),
            "median_normalized_worst_gap": {
                method: float(np.median([row["methods"][method]["normalized_worst_gap"] for row in rows]))
                for method in ("influence", "greedy", "random")
            },
        },
        "rows": rows,
    }


def plot(results: dict[str, object], stem: Path) -> None:
    rows = results["rows"]
    methods = ("influence", "greedy", "random")
    colors = {"influence": "#b64b4b", "greedy": "#315f97", "random": "#6b8e23"}
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    positions = np.arange(len(methods))
    data = [[row["methods"][method]["normalized_worst_gap"] for row in rows] for method in methods]
    boxes = axes[0].boxplot(data, positions=positions, widths=0.58, patch_artist=True, showfliers=True)
    for box, method in zip(boxes["boxes"], methods):
        box.set_facecolor(colors[method]); box.set_alpha(0.45)
    axes[0].set_xticks(positions, ["first-order", "adaptive greedy", "random-1000"])
    axes[0].set_ylabel("missed endpoint / exact profile width")
    axes[0].set_title("(a) Specialized deletion controls")
    for method in methods:
        selected = [row for row in rows if row["dataset"] == "near_collinear"]
        axes[1].plot(
            [row["q"] for row in selected],
            [row["methods"][method]["normalized_worst_gap"] for row in selected],
            marker="o", color=colors[method], label=method.replace("influence", "first-order"),
        )
    axes[1].set_xlabel("deletions q")
    axes[1].set_ylabel("normalized worst endpoint gap")
    axes[1].set_title("(b) Near-collinear stress case")
    axes[1].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument("--output", type=Path, default=Path("experiments/venue-results/ols-baselines"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--postprocess-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "ols_baseline_comparison.json"
    if args.postprocess_only:
        results = json.loads(result_path.read_text())
    else:
        results = run(args.cache, args.quick)
        result_path.write_text(json.dumps(results, indent=2) + "\n")
    plot(results, args.output / "ols_baseline_comparison")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
