#!/usr/bin/env python3
"""End-to-end diagnostics for bounded replacement and private testing.

The PCC component exhaustively enumerates every removal subset and numerically
optimizes the bounded equal-weight added batch for each retained dataset.  It
then cross-checks the selected endpoint in the unrestricted q-atom
parameterization.  The scalar-variance component is analytic: after each
removal, its bounded-addition endpoints follow the closed merge formula, so the
reported replacement profile and DTI therefore combine exhaustive discrete
search with numerical floating-point evaluation of the chi-square CDF.  Those
numerically classified radii drive the diagnostic privacy operating curves.
"""

from __future__ import annotations

import argparse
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

from family_atlas import optimal_selective_probability, ptr_probability
from plot_style import apply_paper_style
from tightness_validation import (
    integer_partitions,
    local_support_search,
    unrestricted_global_search,
    unrestricted_release_polish,
    weighted_pcc,
)


SEED = 20261117
ALPHA = 0.05
PCC_THRESHOLD = 0.5
VARIANCE_NULL = 0.12
BOX = (-1.0, 1.0)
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
def combinations(n: int, q: int) -> np.ndarray:
    if q == 0:
        return np.empty((1, 0), dtype=np.int16)
    return np.asarray(list(itertools.combinations(range(n), q)), dtype=np.int16)


def make_pcc_dataset(n: int, target: float, rng: np.random.Generator) -> np.ndarray:
    for _ in range(200):
        x = rng.normal(size=n)
        noise = rng.normal(size=n)
        y = target * x + math.sqrt(1 - target * target) * noise
        points = np.column_stack([x, y])
        points /= max(1.2 * float(np.max(np.abs(points))), 1.0)
        if math.isfinite(weighted_pcc(points)):
            return points
    raise RuntimeError("failed to draw a nondegenerate PCC dataset")


def pcc_addition_endpoint(
    retained: np.ndarray,
    q: int,
    direction: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    if q == 0:
        return {
            "value": weighted_pcc(retained),
            "support": np.empty((0, 2)),
            "multiplicities": (),
        }
    best: dict[str, object] | None = None
    for partition in integer_partitions(q, min(8, q)):
        candidate = local_support_search(
            retained,
            partition,
            direction,
            rng,
            random_starts=1,
        )
        if best is None or direction * float(candidate["value"]) < direction * float(best["value"]):
            best = candidate
    if best is None:
        raise RuntimeError("addition search returned no endpoint")
    return best


def pcc_component_endpoint(
    points: np.ndarray,
    q: int,
    mode: str,
    direction: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    n = len(points)
    if mode == "deletion":
        best_value = math.inf if direction == 1 else -math.inf
        best_subset: tuple[int, ...] = ()
        for subset in itertools.combinations(range(n), q):
            keep = np.ones(n, dtype=bool)
            keep[list(subset)] = False
            value = weighted_pcc(points[keep])
            if math.isfinite(value) and direction * value < direction * best_value:
                best_value = value
                best_subset = subset
        return {"value": best_value, "removed": best_subset, "support_size": 0}
    if mode == "addition":
        endpoint = pcc_addition_endpoint(points, q, direction, rng)
        return {
            "value": endpoint["value"],
            "removed": (),
            "support_size": len(endpoint["multiplicities"]),
        }
    if mode != "replacement":
        raise ValueError(mode)

    best: dict[str, object] | None = None
    for subset in itertools.combinations(range(n), q):
        keep = np.ones(n, dtype=bool)
        keep[list(subset)] = False
        retained = points[keep]
        endpoint = pcc_addition_endpoint(retained, q, direction, rng)
        if best is None or direction * float(endpoint["value"]) < direction * float(best["value"]):
            best = {
                **endpoint,
                "removed": subset,
                "retained": retained,
                "support_size": len(endpoint["multiplicities"]),
            }
    if best is None:
        raise RuntimeError("replacement search returned no endpoint")
    return best


def decision_can_flip(low: float, high: float, base_decision: bool) -> bool:
    if base_decision:
        return low < PCC_THRESHOLD and high > -PCC_THRESHOLD
    return low <= -PCC_THRESHOLD or high >= PCC_THRESHOLD


def pcc_full_replacement_study(rng: np.random.Generator) -> dict[str, object]:
    datasets: list[dict[str, object]] = []
    endpoint_checks: list[dict[str, object]] = []
    dataset_id = 0
    for target in (0.35, 0.65):
        for replicate in range(2):
            points = make_pcc_dataset(7, target, rng)
            base = weighted_pcc(points)
            base_decision = abs(base) >= PCC_THRESHOLD
            layers = [
                {
                    "q": 0,
                    "deletion_low": base,
                    "deletion_high": base,
                    "addition_low": base,
                    "addition_high": base,
                    "replacement_low": base,
                    "replacement_high": base,
                }
            ]
            deletion_dti = None
            replacement_dti = None
            for q in (1, 2):
                started = time.perf_counter()
                deletion_low = pcc_component_endpoint(points, q, "deletion", 1, rng)
                deletion_high = pcc_component_endpoint(points, q, "deletion", -1, rng)
                addition_low = pcc_component_endpoint(points, q, "addition", 1, rng)
                addition_high = pcc_component_endpoint(points, q, "addition", -1, rng)
                replacement_low = pcc_component_endpoint(points, q, "replacement", 1, rng)
                replacement_high = pcc_component_endpoint(points, q, "replacement", -1, rng)
                elapsed = time.perf_counter() - started
                layer = {
                    "q": q,
                    "deletion_low": deletion_low["value"],
                    "deletion_high": deletion_high["value"],
                    "addition_low": addition_low["value"],
                    "addition_high": addition_high["value"],
                    "replacement_low": replacement_low["value"],
                    "replacement_high": replacement_high["value"],
                    "replacement_low_removed": list(replacement_low["removed"]),
                    "replacement_high_removed": list(replacement_high["removed"]),
                    "replacement_low_support": replacement_low["support_size"],
                    "replacement_high_support": replacement_high["support_size"],
                    "localized_seconds": elapsed,
                }
                layers.append(layer)
                if deletion_dti is None and decision_can_flip(
                    float(deletion_low["value"]), float(deletion_high["value"]), base_decision
                ):
                    deletion_dti = q
                if replacement_dti is None and decision_can_flip(
                    float(replacement_low["value"]),
                    float(replacement_high["value"]),
                    base_decision,
                ):
                    replacement_dti = q

                for label, direction, endpoint in (
                    ("low", 1, replacement_low),
                    ("high", -1, replacement_high),
                ):
                    unrestricted = unrestricted_global_search(
                        np.asarray(endpoint["retained"]),
                        q,
                        direction,
                        SEED + 1000 * dataset_id + 10 * q + (0 if label == "low" else 1),
                    )
                    released = unrestricted_release_polish(
                        np.asarray(endpoint["retained"]),
                        np.asarray(endpoint["support"]),
                        tuple(endpoint["multiplicities"]),
                        direction,
                        rng,
                    )
                    unrestricted_value = (
                        min(float(unrestricted["value"]), float(released["value"]))
                        if direction == 1
                        else max(float(unrestricted["value"]), float(released["value"]))
                    )
                    endpoint_checks.append(
                        {
                            "dataset_id": dataset_id,
                            "q": q,
                            "endpoint": label,
                            "localized": endpoint["value"],
                            "independent_unrestricted": unrestricted["value"],
                            "released_unrestricted": released["value"],
                            "unrestricted": unrestricted_value,
                            "absolute_discrepancy": abs(
                                float(endpoint["value"]) - unrestricted_value
                            ),
                            "independent_absolute_discrepancy": abs(
                                float(endpoint["value"]) - float(unrestricted["value"])
                            ),
                            "support_size": endpoint["support_size"],
                            "unrestricted_evaluations": unrestricted["evaluations"],
                            "released_evaluations": released["evaluations"],
                        }
                    )
            datasets.append(
                {
                    "dataset_id": dataset_id,
                    "target_correlation": target,
                    "replicate": replicate,
                    "n": len(points),
                    "points": points,
                    "base_r": base,
                    "base_decision": base_decision,
                    "deletion_dti_through_two": deletion_dti,
                    "replacement_dti_through_two": replacement_dti,
                    "layers": layers,
                }
            )
            dataset_id += 1
    gaps = np.asarray([row["absolute_discrepancy"] for row in endpoint_checks], dtype=float)
    return {
        "design": {
            "datasets": 4,
            "n": 7,
            "target_correlations": [0.35, 0.65],
            "replicates_per_target": 2,
            "radii": [1, 2],
            "box": list(BOX) * 2,
            "status": (
                "removal subsets are exhaustive; continuous addition endpoints are fixed-seed "
                "localized numerical searches, cross-checked at the selected retained state "
                "by unrestricted differential evolution"
            ),
        },
        "summary": {
            "datasets": len(datasets),
            "radius_cases": 2 * len(datasets),
            "endpoint_cross_checks": len(endpoint_checks),
            "median_absolute_cross_check_gap": float(np.median(gaps)),
            "maximum_absolute_cross_check_gap": float(np.max(gaps)),
            "maximum_selected_support_size": int(
                max(row["support_size"] for row in endpoint_checks)
            ),
            "replacement_dti_differs_from_deletion_count": int(
                sum(
                    row["replacement_dti_through_two"] != row["deletion_dti_through_two"]
                    for row in datasets
                )
            ),
        },
        "datasets": datasets,
        "endpoint_checks": endpoint_checks,
    }


def variance_pvalue(centered_ss: np.ndarray | float, n: int) -> np.ndarray:
    statistic = np.asarray(centered_ss, dtype=float) / VARIANCE_NULL
    lower = stats.chi2.cdf(statistic, n - 1)
    upper = stats.chi2.sf(statistic, n - 1)
    return np.minimum(1.0, 2 * np.minimum(lower, upper))


def bounded_variance_addition_bounds(
    count: int,
    retained_sum: np.ndarray,
    retained_ss: np.ndarray,
    q: int,
) -> tuple[np.ndarray, np.ndarray]:
    if q == 0:
        return retained_ss.copy(), retained_ss.copy()
    lower, upper = BOX
    if count == 0:
        minimum = np.zeros_like(retained_ss)
        candidates = [j * (q - j) / q * (upper - lower) ** 2 for j in range(q + 1)]
        maximum = np.full_like(retained_ss, max(candidates))
        return minimum, maximum
    retained_mean = retained_sum / count
    candidates = []
    for j in range(q + 1):
        batch_mean = (j * upper + (q - j) * lower) / q
        within = j * (q - j) / q * (upper - lower) ** 2
        merge = count * q / (count + q) * (batch_mean - retained_mean) ** 2
        candidates.append(retained_ss + within + merge)
    return retained_ss.copy(), np.max(np.vstack(candidates), axis=0)


def pvalue_interval_from_ss(low: float, high: float, n: int) -> tuple[float, float]:
    endpoint_values = variance_pvalue(np.asarray([low, high]), n)
    minimum = float(np.min(endpoint_values))
    median_ss = float(stats.chi2.ppf(0.5, n - 1) * VARIANCE_NULL)
    if low <= median_ss <= high:
        maximum = 1.0
    else:
        maximum = float(np.max(endpoint_values))
    return minimum, maximum


def variance_replacement_profile(values: np.ndarray) -> dict[str, object]:
    values = np.asarray(values, dtype=float)
    n = len(values)
    total = float(np.sum(values))
    total2 = float(values @ values)
    base_ss = total2 - total * total / n
    base_p = float(variance_pvalue(base_ss, n))
    base_decision = base_p <= ALPHA
    dti = None
    layers = []
    for q in range(n + 1):
        index = combinations(n, q)
        if q == 0:
            removed_sum = np.zeros(1)
            removed_sum2 = np.zeros(1)
        else:
            removed = values[index]
            removed_sum = removed.sum(axis=1)
            removed_sum2 = (removed * removed).sum(axis=1)
        count = n - q
        retained_sum = total - removed_sum
        if count == 0:
            retained_ss = np.zeros_like(retained_sum)
        else:
            retained_ss = total2 - removed_sum2 - retained_sum * retained_sum / count
            retained_ss = np.maximum(retained_ss, 0.0)
        low_by_subset, high_by_subset = bounded_variance_addition_bounds(
            count, retained_sum, retained_ss, q
        )
        low = float(np.min(low_by_subset))
        high = float(np.max(high_by_subset))
        pmin, pmax = pvalue_interval_from_ss(low, high, n)
        flip = (base_decision and pmax > ALPHA) or ((not base_decision) and pmin <= ALPHA)
        if dti is None and flip:
            dti = q
        layers.append(
            {
                "q": q,
                "subsets": len(index),
                "minimum_centered_ss": low,
                "maximum_centered_ss": high,
                "minimum_pvalue": pmin,
                "maximum_pvalue": pmax,
                "decision_flip_reachable": flip,
            }
        )
    return {
        "n": n,
        "base_centered_ss": base_ss,
        "base_pvalue": base_p,
        "base_decision": base_decision,
        "dti": dti,
        "layers": layers,
    }


def variance_deletion_profile(values: np.ndarray, maximum_radius: int) -> dict[str, object]:
    values = np.asarray(values, dtype=float)
    n = len(values)
    total = float(np.sum(values))
    total2 = float(values @ values)
    base_ss = total2 - total * total / n
    base_p = float(variance_pvalue(base_ss, n))
    base_decision = base_p <= ALPHA
    dti = None
    layers = []
    for q in range(maximum_radius + 1):
        index = combinations(n, q)
        if q == 0:
            removed_sum = np.zeros(1)
            removed_sum2 = np.zeros(1)
        else:
            removed = values[index]
            removed_sum = removed.sum(axis=1)
            removed_sum2 = (removed * removed).sum(axis=1)
        count = n - q
        retained_sum = total - removed_sum
        retained_ss = total2 - removed_sum2 - retained_sum * retained_sum / count
        pvalues = variance_pvalue(np.maximum(retained_ss, 0.0), count)
        pmin = float(np.min(pvalues))
        pmax = float(np.max(pvalues))
        flip = (base_decision and pmax > ALPHA) or ((not base_decision) and pmin <= ALPHA)
        if dti is None and flip:
            dti = q
        layers.append(
            {
                "q": q,
                "minimum_pvalue": pmin,
                "maximum_pvalue": pmax,
                "decision_flip_reachable": flip,
            }
        )
    return {"dti": dti, "layers": layers}


def selected_variance_case(rng: np.random.Generator) -> dict[str, object]:
    candidates = []
    for candidate_id in range(160):
        scale = rng.uniform(0.28, 0.62)
        values = np.clip(rng.normal(0, scale, size=16), BOX[0], BOX[1])
        replacement = variance_replacement_profile(values)
        deletion = variance_deletion_profile(values, 4)
        difference = deletion["dti"] != replacement["dti"]
        score = abs(math.log10(max(replacement["base_pvalue"], 1e-15)) - math.log10(ALPHA))
        candidates.append((not difference, score, candidate_id, values, replacement, deletion))
    _, _, candidate_id, values, replacement, deletion = min(candidates, key=lambda row: row[:2])
    return {
        "selection": (
            "best threshold proximity among 160 fixed-seed candidates, prioritizing a "
            "different deletion and replacement DTI"
        ),
        "selected_candidate": candidate_id,
        "values": values,
        "replacement": replacement,
        "deletion": deletion,
    }


def randomized_response_correct(epsilon: float) -> float:
    return math.exp(epsilon) / (1 + math.exp(epsilon))


def private_testing_study(rng: np.random.Generator) -> dict[str, object]:
    samples = []
    n = 14
    for state, scale in (("null", math.sqrt(VARIANCE_NULL)), ("alternative", 0.58)):
        for replicate in range(80):
            values = np.clip(rng.normal(0, scale, size=n), BOX[0], BOX[1])
            profile = variance_replacement_profile(values)
            samples.append(
                {
                    "state": state,
                    "replicate": replicate,
                    "base_decision": profile["base_decision"],
                    "base_pvalue": profile["base_pvalue"],
                    "dti": profile["dti"],
                }
            )
    epsilon_grid = np.linspace(0.25, 4.0, 16)
    delta = 1e-3
    rows = []
    for epsilon in epsilon_grid:
        for mechanism in ("optimal selective", "Laplace PTR", "randomized response", "inverse sensitivity"):
            by_state: dict[str, dict[str, float]] = {}
            for state in ("null", "alternative"):
                group = [sample for sample in samples if sample["state"] == state]
                reject_probability = []
                abstention_probability = []
                wrong_oracle_probability = []
                for sample in group:
                    rho = int(sample["dti"])
                    decision = bool(sample["base_decision"])
                    if mechanism == "optimal selective":
                        release = optimal_selective_probability(rho, float(epsilon), delta)
                        reject = release if decision else 0.0
                        abstain = 1 - release
                        wrong = 0.0
                    elif mechanism == "Laplace PTR":
                        release = ptr_probability(rho, float(epsilon), delta)
                        reject = release if decision else 0.0
                        abstain = 1 - release
                        wrong = 0.0
                    elif mechanism == "randomized response":
                        correct = randomized_response_correct(float(epsilon))
                        reject = correct if decision else 1 - correct
                        abstain = 0.0
                        wrong = 1 - correct
                    else:
                        correct = 1 / (1 + math.exp(-float(epsilon) * rho / 2))
                        reject = correct if decision else 1 - correct
                        abstain = 0.0
                        wrong = 1 - correct
                    reject_probability.append(reject)
                    abstention_probability.append(abstain)
                    wrong_oracle_probability.append(wrong)
                by_state[state] = {
                    "reject_probability": float(np.mean(reject_probability)),
                    "abstention_probability": float(np.mean(abstention_probability)),
                    "wrong_oracle_probability": float(np.mean(wrong_oracle_probability)),
                }
            rows.append(
                {
                    "epsilon": float(epsilon),
                    "delta": delta,
                    "mechanism": mechanism,
                    "false_positive_probability": by_state["null"]["reject_probability"],
                    "power": by_state["alternative"]["reject_probability"],
                    "false_negative_probability": 1 - by_state["alternative"]["reject_probability"],
                    "null_abstention_probability": by_state["null"]["abstention_probability"],
                    "alternative_abstention_probability": by_state["alternative"]["abstention_probability"],
                    "mean_wrong_oracle_probability": 0.5
                    * (
                        by_state["null"]["wrong_oracle_probability"]
                        + by_state["alternative"]["wrong_oracle_probability"]
                    ),
                }
            )
    return {
        "design": {
            "n": n,
            "profiles_per_state": 80,
            "null_standard_deviation": math.sqrt(VARIANCE_NULL),
            "alternative_standard_deviation": 0.58,
            "epsilon_grid": epsilon_grid,
            "delta": delta,
            "adjacency": (
                "bounded replacement on [-1,1] with exhaustive removal, analytic addition "
                "endpoints, and floating-point chi-square comparisons"
            ),
        },
        "samples": samples,
        "rows": rows,
    }


def plot_results(results: dict[str, object], output: Path) -> None:
    pcc = results["pcc"]
    variance = results["variance_case"]
    privacy = results["privacy"]
    plt.rcParams.update(
        {
            "font.size": 10.2,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))

    representative = pcc["datasets"][0]
    layers = representative["layers"]
    q = np.asarray([row["q"] for row in layers])
    axes[0, 0].fill_between(
        q,
        [row["replacement_low"] for row in layers],
        [row["replacement_high"] for row in layers],
        color="#9eb6d8",
        alpha=0.5,
        label="full replacement",
    )
    axes[0, 0].plot(q, [row["deletion_low"] for row in layers], "o--", color="#666666", label="deletion component")
    axes[0, 0].plot(q, [row["deletion_high"] for row in layers], "o--", color="#666666")
    axes[0, 0].plot(q, [row["addition_low"] for row in layers], "s:", color="#d95f02", label="addition component")
    axes[0, 0].plot(q, [row["addition_high"] for row in layers], "s:", color="#d95f02")
    axes[0, 0].axhline(PCC_THRESHOLD, color="#1b9e77", lw=0.9, ls="--")
    axes[0, 0].axhline(-PCC_THRESHOLD, color="#1b9e77", lw=0.9, ls="--")
    axes[0, 0].set_xticks(q)
    axes[0, 0].set_ylim(-1.03, 1.03)
    axes[0, 0].set_xlabel("batch radius, q")
    axes[0, 0].set_ylabel("PCC endpoint")
    axes[0, 0].set_title("(a) End-to-end PCC replacement")
    axes[0, 0].legend(fontsize=8.4, loc="lower left")

    checks = pcc["endpoint_checks"]
    for radius, marker, color in ((1, "o", "#315f97"), (2, "s", "#d95f02")):
        selected = [row for row in checks if row["q"] == radius]
        axes[0, 1].scatter(
            [checks.index(row) + 1 for row in selected],
            [max(float(row["absolute_discrepancy"]), 1e-16) for row in selected],
            s=[28 + 18 * int(row["support_size"]) for row in selected],
            marker=marker,
            color=color,
            label=f"q={radius}",
        )
    axes[0, 1].axhline(2e-6, color="#1b9e77", ls="--", label="diagnostic tolerance")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_xlabel("selected replacement endpoint")
    axes[0, 1].set_ylabel("localized vs unrestricted gap")
    axes[0, 1].set_title("(b) Full-parameter cross-check")
    axes[0, 1].legend(fontsize=8.4)

    full_layers = variance["replacement"]["layers"][:5]
    deletion_layers = variance["deletion"]["layers"]
    qv = np.arange(5)
    axes[1, 0].fill_between(
        qv,
        [max(row["minimum_pvalue"], 1e-12) for row in full_layers],
        [max(row["maximum_pvalue"], 1e-12) for row in full_layers],
        color="#9eb6d8",
        alpha=0.55,
        label="full replacement",
    )
    axes[1, 0].plot(
        qv,
        [max(row["minimum_pvalue"], 1e-12) for row in deletion_layers],
        "o--",
        color="#666666",
        label="deletion only",
    )
    axes[1, 0].plot(
        qv,
        [max(row["maximum_pvalue"], 1e-12) for row in deletion_layers],
        "o--",
        color="#666666",
    )
    axes[1, 0].axhline(ALPHA, color="#d95f02", ls="--", label="alpha=0.05")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_ylim(1e-6, 1.05)
    axes[1, 0].set_xticks(qv)
    axes[1, 0].set_xlabel("radius, q")
    axes[1, 0].set_ylabel("attainable p-value")
    axes[1, 0].set_title("(c) Analytic non-PCC replacement profile")
    axes[1, 0].legend(fontsize=8.4, loc="lower right")

    styles = {
        "optimal selective": ("#315f97", "-"),
        "Laplace PTR": ("#d95f02", "--"),
        "randomized response": ("#777777", ":"),
    }
    for mechanism, (color, linestyle) in styles.items():
        rows = [row for row in privacy["rows"] if row["mechanism"] == mechanism]
        axes[1, 1].plot(
            [row["epsilon"] for row in rows],
            [row["power"] for row in rows],
            color=color,
            ls=linestyle,
            label=f"{mechanism}: power",
        )
        axes[1, 1].plot(
            [row["epsilon"] for row in rows],
            [row["false_positive_probability"] for row in rows],
            color=color,
            ls=linestyle,
            alpha=0.45,
        )
    axes[1, 1].set_ylim(-0.02, 1.02)
    axes[1, 1].set_xlabel("privacy budget, epsilon")
    axes[1, 1].set_ylabel("power (dark) / false positive (light)")
    axes[1, 1].set_title("(d) Utility from full-replacement DTI")
    axes[1, 1].legend(fontsize=8.0, loc="center right")

    for axis in axes.ravel():
        axis.grid(alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/full-replacement"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    pcc = pcc_full_replacement_study(rng)
    variance_case = selected_variance_case(rng)
    privacy = private_testing_study(rng)
    results = {
        "seed": args.seed,
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "pcc": pcc,
        "variance_case": variance_case,
        "privacy": privacy,
        "seconds": time.perf_counter() - started,
    }
    result_path = args.output / "full_replacement_results.json"
    result_path.write_text(json.dumps(results, indent=2, default=json_default, allow_nan=False))
    plot_results(results, args.output / "full_replacement_validation")
    print(
        json.dumps(
            {
                "seconds": results["seconds"],
                "pcc": pcc["summary"],
                "variance_base_pvalue": variance_case["replacement"]["base_pvalue"],
                "variance_deletion_dti": variance_case["deletion"]["dti"],
                "variance_replacement_dti": variance_case["replacement"]["dti"],
                "privacy_profiles": len(privacy["samples"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
