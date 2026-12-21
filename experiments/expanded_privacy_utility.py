#!/usr/bin/env python3
"""Powered full-replacement utility study using analytic variance endpoints.

Every removal subset in the declared radius window is enumerated and the
bounded-addition variance envelope is evaluated analytically.  Chi-square
tail probabilities remain floating-point calculations.  The experiment
varies sample size, effect size, significance level, epsilon, and delta and
reports Monte Carlo standard errors, censoring, abstention, oracle error,
power, and false-positive probability for selective and nonselective release
rules.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import math
import os
import platform
import time
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from plot_style import apply_paper_style


SEED = 20261118
VARIANCE_NULL = 0.12
BOX = (-1.0, 1.0)
ALPHAS = (0.01, 0.05, 0.10)
EPSILONS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
DELTAS = (1e-6, 1e-4, 1e-3)
MAXIMUM_RADIUS = 5
DIRECT_NOISY_P_SCHEMA_KEY = "naive p-value Laplace"
MECHANISM_DISPLAY_LABELS = {
    DIRECT_NOISY_P_SCHEMA_KEY: r"direct noisy-$p$ rule",
}
apply_paper_style()


def json_default(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


@lru_cache(maxsize=None)
def combination_matrix(n: int, q: int) -> np.ndarray:
    if q == 0:
        return np.empty((1, 0), dtype=np.int16)
    return np.asarray(list(itertools.combinations(range(n), q)), dtype=np.int16)


def variance_pvalue(centered_ss: np.ndarray | float, n: int) -> np.ndarray:
    statistic = np.asarray(centered_ss, dtype=float) / VARIANCE_NULL
    lower = stats.chi2.cdf(statistic, n - 1)
    upper = stats.chi2.sf(statistic, n - 1)
    return np.minimum(1.0, 2 * np.minimum(lower, upper))


def bounded_addition_bounds(
    retained_count: int,
    retained_sum: np.ndarray,
    retained_ss: np.ndarray,
    q: int,
) -> tuple[np.ndarray, np.ndarray]:
    if q == 0:
        return retained_ss.copy(), retained_ss.copy()
    if retained_count <= 0:
        candidates = [j * (q - j) / q * 4.0 for j in range(q + 1)]
        return np.zeros_like(retained_ss), np.full_like(retained_ss, max(candidates))
    retained_mean = retained_sum / retained_count
    candidates = []
    for upper_count in range(q + 1):
        lower_count = q - upper_count
        batch_mean = (upper_count - lower_count) / q
        within = upper_count * lower_count / q * 4.0
        merge = retained_count * q / (retained_count + q) * (batch_mean - retained_mean) ** 2
        candidates.append(retained_ss + within + merge)
    return retained_ss.copy(), np.max(np.vstack(candidates), axis=0)


def pvalue_interval(low: float, high: float, n: int) -> tuple[float, float]:
    endpoints = variance_pvalue(np.asarray([low, high]), n)
    minimum = float(np.min(endpoints))
    median_ss = float(stats.chi2.ppf(0.5, n - 1) * VARIANCE_NULL)
    maximum = 1.0 if low <= median_ss <= high else float(np.max(endpoints))
    return minimum, maximum


def replacement_profile_window(values: np.ndarray, maximum_radius: int) -> dict[str, object]:
    values = np.asarray(values, dtype=float)
    n = len(values)
    total = float(values.sum())
    total2 = float(values @ values)
    base_ss = total2 - total * total / n
    base_pvalue = float(variance_pvalue(base_ss, n))
    layers = []
    for q in range(maximum_radius + 1):
        indices = combination_matrix(n, q)
        if q == 0:
            removed_sum = np.zeros(1)
            removed_sum2 = np.zeros(1)
        else:
            removed = values[indices]
            removed_sum = removed.sum(axis=1)
            removed_sum2 = (removed * removed).sum(axis=1)
        retained_count = n - q
        retained_sum = total - removed_sum
        retained_ss = total2 - removed_sum2 - retained_sum * retained_sum / retained_count
        retained_ss = np.maximum(retained_ss, 0.0)
        low_by_subset, high_by_subset = bounded_addition_bounds(
            retained_count, retained_sum, retained_ss, q
        )
        low = float(np.min(low_by_subset))
        high = float(np.max(high_by_subset))
        minimum_pvalue, maximum_pvalue = pvalue_interval(low, high, n)
        layers.append(
            {
                "q": q,
                "subsets": len(indices),
                "minimum_centered_ss": low,
                "maximum_centered_ss": high,
                "minimum_pvalue": minimum_pvalue,
                "maximum_pvalue": maximum_pvalue,
            }
        )
    radii = {}
    for alpha in ALPHAS:
        base_decision = base_pvalue <= alpha
        radius = None
        for layer in layers:
            flip = (
                base_decision and float(layer["maximum_pvalue"]) > alpha
            ) or (
                (not base_decision) and float(layer["minimum_pvalue"]) <= alpha
            )
            if flip:
                radius = int(layer["q"])
                break
        radii[str(alpha)] = {
            "base_decision": base_decision,
            "radius": radius,
            "right_censored": radius is None,
        }
    return {
        "base_pvalue": base_pvalue,
        "base_centered_ss": base_ss,
        "radii": radii,
        "layers": layers,
    }


def simulate_cell(spec: tuple[int, float, int, int]) -> dict[str, object]:
    n, sd_factor, replicates, seed = spec
    rng = np.random.default_rng(seed)
    profiles = []
    standard_deviation = math.sqrt(VARIANCE_NULL) * sd_factor
    for replicate in range(replicates):
        values = np.clip(rng.normal(0.0, standard_deviation, size=n), BOX[0], BOX[1])
        profile = replacement_profile_window(values, MAXIMUM_RADIUS)
        profiles.append(
            {
                "replicate": replicate,
                "base_pvalue": profile["base_pvalue"],
                "radii": profile["radii"],
            }
        )
    return {
        "n": n,
        "sd_factor": sd_factor,
        "standard_deviation": standard_deviation,
        "replicates": replicates,
        "profiles": profiles,
    }


def laplace_cdf(value: float, scale: float) -> float:
    if value < 0:
        return 0.5 * math.exp(value / scale)
    return 1.0 - 0.5 * math.exp(-value / scale)


def randomized_response_correct(epsilon: float) -> float:
    return math.exp(epsilon) / (1.0 + math.exp(epsilon))


def optimal_selective_probability(rho: int, epsilon: float, delta: float) -> float:
    """Pointwise-maximal selectively correct radial release probability."""
    probability = delta
    multiplier = math.exp(epsilon)
    for _ in range(1, rho):
        probability = min(
            1.0,
            multiplier * probability + delta,
            1.0 - (1.0 - probability - delta) / multiplier,
        )
    return probability


def ptr_probability(rho: int, epsilon: float, delta: float) -> float:
    """Classical Laplace PTR release probability for the supplied radius."""
    threshold = 1.0 + math.log(1.0 / (2.0 * delta)) / epsilon
    return 1.0 - laplace_cdf(threshold - rho, 1.0 / epsilon)


def mean_and_se(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    mean = float(np.mean(array))
    standard_error = float(np.std(array, ddof=1) / math.sqrt(len(array))) if len(array) > 1 else 0.0
    return mean, standard_error


def mechanism_probability(
    mechanism: str,
    base_pvalue: float,
    base_decision: bool,
    radius_lower_bound: int,
    epsilon: float,
    delta: float,
    alpha: float,
) -> tuple[float, float, float]:
    """Return reject, abstain, and disagreement probabilities."""
    if mechanism == "optimal selective":
        release = optimal_selective_probability(radius_lower_bound, epsilon, delta)
        return (release if base_decision else 0.0), 1.0 - release, 0.0
    if mechanism == "Laplace PTR":
        release = ptr_probability(radius_lower_bound, epsilon, delta)
        return (release if base_decision else 0.0), 1.0 - release, 0.0
    if mechanism == "randomized response":
        correct = randomized_response_correct(epsilon)
        reject = correct if base_decision else 1.0 - correct
        return reject, 0.0, 1.0 - correct
    if mechanism == "inverse sensitivity":
        correct = 1.0 / (1.0 + math.exp(-epsilon * radius_lower_bound / 2.0))
        reject = correct if base_decision else 1.0 - correct
        return reject, 0.0, 1.0 - correct
    if mechanism == DIRECT_NOISY_P_SCHEMA_KEY:
        reject = laplace_cdf(alpha - base_pvalue, 1.0 / epsilon)
        wrong = 1.0 - reject if base_decision else reject
        return reject, 0.0, wrong
    raise ValueError(mechanism)


def aggregate(cells: list[dict[str, object]]) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    mechanisms = (
        "optimal selective",
        "Laplace PTR",
        "randomized response",
        "inverse sensitivity",
        DIRECT_NOISY_P_SCHEMA_KEY,
    )
    rows = []
    stability = []
    for cell in cells:
        for alpha in ALPHAS:
            radius_rows = [profile["radii"][str(alpha)] for profile in cell["profiles"]]
            radii = [
                int(row["radius"]) if row["radius"] is not None else MAXIMUM_RADIUS + 1
                for row in radius_rows
            ]
            censored = [bool(row["right_censored"]) for row in radius_rows]
            smooth_rows = {}
            for beta in (0.25, 0.5, 1.0):
                values = [math.exp(-beta * max(0, radius - 1)) for radius in radii]
                smooth_rows[str(beta)] = mean_and_se(values)
            stability.append(
                {
                    "n": cell["n"],
                    "sd_factor": cell["sd_factor"],
                    "alpha": alpha,
                    "profiles": cell["replicates"],
                    "censored_fraction": float(np.mean(censored)),
                    "mean_radius_lower_bound": float(np.mean(radii)),
                    "smooth_sensitivity_upper_diagnostics": {
                        key: {"mean": value[0], "monte_carlo_se": value[1]}
                        for key, value in smooth_rows.items()
                    },
                }
            )
            for epsilon in EPSILONS:
                for delta in DELTAS:
                    for mechanism in mechanisms:
                        reject_probabilities = []
                        abstention_probabilities = []
                        disagreement_probabilities = []
                        for profile, radius_row, radius in zip(
                            cell["profiles"], radius_rows, radii
                        ):
                            reject, abstain, disagreement = mechanism_probability(
                                mechanism,
                                float(profile["base_pvalue"]),
                                bool(radius_row["base_decision"]),
                                radius,
                                epsilon,
                                delta,
                                alpha,
                            )
                            reject_probabilities.append(reject)
                            abstention_probabilities.append(abstain)
                            disagreement_probabilities.append(disagreement)
                        reject_mean, reject_se = mean_and_se(reject_probabilities)
                        abstain_mean, abstain_se = mean_and_se(abstention_probabilities)
                        wrong_mean, wrong_se = mean_and_se(disagreement_probabilities)
                        rows.append(
                            {
                                "n": cell["n"],
                                "sd_factor": cell["sd_factor"],
                                "alpha": alpha,
                                "epsilon": epsilon,
                                "delta": delta,
                                "mechanism": mechanism,
                                "reject_probability": reject_mean,
                                "reject_monte_carlo_se": reject_se,
                                "abstention_probability": abstain_mean,
                                "abstention_monte_carlo_se": abstain_se,
                                "oracle_disagreement_probability": wrong_mean,
                                "oracle_disagreement_monte_carlo_se": wrong_se,
                                "censored_radius_fraction": float(np.mean(censored)),
                                "selective_values_are_conservative_lower_bounds": bool(
                                    any(censored)
                                    and mechanism in ("optimal selective", "Laplace PTR")
                                ),
                            }
                        )
    return rows, stability


def plot_results(results: dict[str, object], output: Path) -> None:
    rows = results["rows"]
    stability = results["stability"]
    design_n = sorted(int(value) for value in results["design"]["n"])
    design_factors = sorted(
        float(value) for value in results["design"]["standard_deviation_factors"]
    )
    profile_n = 14 if 14 in design_n else design_n[len(design_n) // 2]
    censoring_n = 18 if 18 in design_n else design_n[-1]
    alternative_factor = 1.6 if 1.6 in design_factors else design_factors[-1]
    null_factor = 1.0 if 1.0 in design_factors else design_factors[0]
    fig, axes = plt.subplots(2, 2, figsize=(11.3, 7.5))

    selected = [
        row for row in stability
        if row["alpha"] == 0.05 and row["n"] == profile_n
    ]
    axes[0, 0].plot(
        [row["sd_factor"] for row in selected],
        [row["mean_radius_lower_bound"] for row in selected],
        "o-",
        color="#315f97",
    )
    axes[0, 0].set_xlabel("standard-deviation factor")
    axes[0, 0].set_ylabel("mean replacement-radius lower bound")
    axes[0, 0].set_title("(a) Stability versus effect")

    censoring_maximum = 0.0
    for alpha, marker in ((0.01, "o"), (0.05, "s"), (0.10, "^")):
        group = [
            row
            for row in stability
            if row["alpha"] == alpha and row["n"] == censoring_n
        ]
        censoring_maximum = max(
            censoring_maximum,
            max((float(row["censored_fraction"]) for row in group), default=0.0),
        )
        axes[0, 1].plot(
            [row["sd_factor"] for row in group],
            [row["censored_fraction"] for row in group],
            marker=marker,
            label=f"alpha={alpha:.2f}",
        )
    axes[0, 1].set_ylim(-0.001, max(0.01, 1.2 * censoring_maximum))
    axes[0, 1].set_xlabel("standard-deviation factor")
    axes[0, 1].set_ylabel(f"fraction stable through radius {MAXIMUM_RADIUS}")
    axes[0, 1].set_title(f"(b) Right censoring at n={censoring_n}")
    axes[0, 1].legend(fontsize=8)

    mechanisms = {
        "optimal selective": ("#315f97", "-"),
        "Laplace PTR": ("#d95f02", "--"),
        "randomized response": ("#777777", ":"),
        "inverse sensitivity": ("#8c4f9e", (0, (3, 1, 1, 1))),
        DIRECT_NOISY_P_SCHEMA_KEY: ("#1b9e77", "-."),
    }
    for mechanism, (color, linestyle) in mechanisms.items():
        group = [
            row for row in rows
            if row["n"] == profile_n
            and row["sd_factor"] == alternative_factor
            and row["alpha"] == 0.05
            and row["delta"] == 0.001
            and row["mechanism"] == mechanism
        ]
        axes[1, 0].plot(
            [row["epsilon"] for row in group],
            [row["reject_probability"] for row in group],
            color=color,
            linestyle=linestyle,
            marker="o",
            label=MECHANISM_DISPLAY_LABELS.get(mechanism, mechanism),
        )
    axes[1, 0].set_ylim(-0.02, 1.02)
    axes[1, 0].set_xlabel("privacy budget epsilon")
    axes[1, 0].set_ylabel("rejection probability")
    axes[1, 0].set_title("(c) Alternative rejection probability")
    axes[1, 0].legend(fontsize=7.5)

    for mechanism, (color, linestyle) in mechanisms.items():
        group = [
            row for row in rows
            if row["n"] == profile_n
            and row["sd_factor"] == null_factor
            and row["alpha"] == 0.05
            and row["delta"] == 0.001
            and row["mechanism"] == mechanism
        ]
        axes[1, 1].plot(
            [row["epsilon"] for row in group],
            [row["reject_probability"] for row in group],
            color=color,
            linestyle=linestyle,
            marker="o",
            label=MECHANISM_DISPLAY_LABELS.get(mechanism, mechanism),
        )
    axes[1, 1].axhline(0.05, color="#222222", lw=0.8, ls="--", label="nominal alpha")
    null_maximum = max(
        (
            float(row["reject_probability"])
            for row in rows
            if row["n"] == profile_n
            and row["sd_factor"] == null_factor
            and row["alpha"] == 0.05
            and row["delta"] == 0.001
            and row["mechanism"] in mechanisms
        ),
        default=0.0,
    )
    axes[1, 1].set_ylim(-0.01, max(0.30, 1.08 * null_maximum))
    axes[1, 1].set_xlabel("privacy budget epsilon")
    axes[1, 1].set_ylabel("false-positive probability")
    axes[1, 1].set_title("(d) Null rejection probability")
    axes[1, 1].legend(fontsize=7.5)

    for axis in axes.ravel():
        axis.grid(alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    plot_error_abstention_frontier(
        results, output.with_name("expanded_privacy_frontier")
    )


def plot_error_abstention_frontier(
    results: dict[str, object], output: Path
) -> None:
    """Plot the mechanism tradeoff in the two losses reviewers compare."""
    rows = results["rows"]
    design_n = sorted(int(value) for value in results["design"]["n"])
    design_factors = sorted(
        float(value) for value in results["design"]["standard_deviation_factors"]
    )
    profile_n = 14 if 14 in design_n else design_n[len(design_n) // 2]
    alternative_factor = 1.6 if 1.6 in design_factors else design_factors[-1]
    null_factor = 1.0 if 1.0 in design_factors else design_factors[0]
    styles = {
        "optimal selective": ("#315f97", "o", "-"),
        "Laplace PTR": ("#d95f02", "s", "--"),
        "randomized response": ("#777777", "^", ":"),
        "inverse sensitivity": ("#8c4f9e", "D", "-."),
        DIRECT_NOISY_P_SCHEMA_KEY: ("#1b9e77", "v", "-"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.15), sharex=True, sharey=True)
    for axis, factor, title in zip(
        axes,
        (alternative_factor, null_factor),
        ("(a) Alternative cell", "(b) Matched null cell"),
    ):
        for mechanism, (color, marker, linestyle) in styles.items():
            group = sorted(
                [
                    row
                    for row in rows
                    if row["n"] == profile_n
                    and row["sd_factor"] == factor
                    and row["alpha"] == 0.05
                    and row["delta"] == 0.001
                    and row["mechanism"] == mechanism
                ],
                key=lambda row: row["epsilon"],
            )
            axis.plot(
                [row["oracle_disagreement_probability"] for row in group],
                [row["abstention_probability"] for row in group],
                color=color,
                marker=marker,
                linestyle=linestyle,
                linewidth=1.35,
                markersize=5,
                label=MECHANISM_DISPLAY_LABELS.get(mechanism, mechanism),
            )
        axis.set_title(title)
        axis.set_xlabel("oracle-disagreement probability")
        axis.grid(alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].set_ylabel("abstention probability")
    axes[1].legend(fontsize=7.5, loc="upper right")
    fig.suptitle(
        "Error-abstention frontier across privacy budgets "
        rf"($n={profile_n}$, $\alpha=.05$, $\delta=10^{{-3}}$; points ordered "
        r"$\epsilon=.25\rightarrow8$)"
    )
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/venue-suite/privacy"),
    )
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="regenerate figures from the existing JSON without rerunning simulations",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        result_path = args.output / "expanded_privacy_utility.json"
        results = json.loads(result_path.read_text())
        plot_results(results, args.output / "expanded_privacy_utility")
        print(json.dumps({"plot_only": True, **results["summary"]}, indent=2))
        return
    started = time.perf_counter()
    n_values = (10,) if args.quick else (10, 14, 18)
    factors = (1.0, 1.6) if args.quick else (1.0, 1.2, 1.6, 2.0)
    replicates = min(args.replicates, 20) if args.quick else args.replicates
    specs = []
    for n in n_values:
        for factor in factors:
            specs.append((n, factor, replicates, SEED + len(specs)))
    if args.workers <= 1:
        cells = [simulate_cell(spec) for spec in specs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            cells = list(pool.map(simulate_cell, specs))
    rows, stability = aggregate(cells)
    results = {
        "schema_version": 1,
        "seed": SEED,
        "status": (
            "exhaustive removal through the declared radius and analytic bounded-addition "
            "variance envelopes; chi-square comparisons are floating point"
        ),
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "workers": args.workers,
        },
        "design": {
            "n": list(n_values),
            "standard_deviation_factors": list(factors),
            "replicates_per_cell": replicates,
            "alphas": list(ALPHAS),
            "epsilons": list(EPSILONS),
            "deltas": list(DELTAS),
            "maximum_radius": MAXIMUM_RADIUS,
            "box": list(BOX),
        },
        "summary": {
            "profiles": sum(int(cell["replicates"]) for cell in cells),
            "mechanism_budget_rows": len(rows),
            "stability_rows": len(stability),
            "maximum_reported_reject_se": float(max(row["reject_monte_carlo_se"] for row in rows)),
        },
        "cells": cells,
        "stability": stability,
        "rows": rows,
        "wall_seconds": time.perf_counter() - started,
    }
    (args.output / "expanded_privacy_utility.json").write_text(
        json.dumps(results, indent=2, default=json_default, allow_nan=False) + "\n"
    )
    plot_results(results, args.output / "expanded_privacy_utility")
    print(json.dumps({"wall_seconds": results["wall_seconds"], **results["summary"]}, indent=2))


if __name__ == "__main__":
    main()
