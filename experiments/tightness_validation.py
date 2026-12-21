#!/usr/bin/env python3
"""Numerical diagnostics for the KKT relaxation and addition localization.

The removal experiment compares exhaustively enumerated fixed-cardinality
subset endpoints, evaluated in floating point, with multistart SLSQP estimates
of the continuous hypersimplex relaxation.  The
addition experiment compares an unrestricted q-atom global-search heuristic
with a legacy conservative search over every integer multiplicity partition
having at most eight support points.  The later sharp PCC theorem reduces the
exact support bound to two; this older superset search is retained as an
independent numerical diagnostic.  Neither numerical search replaces the
paper's proofs; their purpose is to measure tightness and expose failures in
practice.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import platform
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import differential_evolution, minimize

from plot_style import apply_paper_style


SEED = 20261115
TAU = 0.50
TIGHT_TOL = 2e-7
INTEGRAL_TOL = 2e-6
ADDITION_TOL = 2e-6
apply_paper_style()


def weighted_pcc(points: np.ndarray, weights: np.ndarray | None = None) -> float:
    points = np.asarray(points, dtype=np.float64)
    if weights is None:
        weights = np.ones(len(points), dtype=np.float64)
    else:
        weights = np.asarray(weights, dtype=np.float64)
    mass = float(np.sum(weights))
    if mass <= 0:
        return math.nan
    x = points[:, 0]
    y = points[:, 1]
    sx = float(weights @ x)
    sy = float(weights @ y)
    qx = float(weights @ (x * x) - sx * sx / mass)
    qy = float(weights @ (y * y) - sy * sy / mass)
    qxy = float(weights @ (x * y) - sx * sy / mass)
    if qx <= 1e-13 or qy <= 1e-13:
        return math.nan
    value = qxy / math.sqrt(qx * qy)
    return float(np.clip(value, -1.0, 1.0))


def exact_deletion_endpoints(points: np.ndarray, q: int) -> dict[str, object]:
    n = len(points)
    low = math.inf
    high = -math.inf
    low_subset: tuple[int, ...] | None = None
    high_subset: tuple[int, ...] | None = None
    for subset in itertools.combinations(range(n), q):
        keep = np.ones(n, dtype=bool)
        keep[list(subset)] = False
        value = weighted_pcc(points[keep])
        if not math.isfinite(value):
            continue
        if value < low:
            low = value
            low_subset = subset
        if value > high:
            high = value
            high_subset = subset
    if low_subset is None or high_subset is None:
        raise ValueError("all deletion subsets were degenerate")
    return {
        "low": low,
        "high": high,
        "low_subset": low_subset,
        "high_subset": high_subset,
    }


def project_hypersimplex(values: np.ndarray, q: int) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    lower = float(np.min(values) - 1.0)
    upper = float(np.max(values) + 1.0)
    for _ in range(80):
        middle = (lower + upper) / 2
        total = float(np.clip(values - middle, 0.0, 1.0).sum())
        if total > q:
            lower = middle
        else:
            upper = middle
    return np.clip(values - (lower + upper) / 2, 0.0, 1.0)


def subset_vertex(n: int, subset: tuple[int, ...]) -> np.ndarray:
    vertex = np.zeros(n, dtype=np.float64)
    vertex[list(subset)] = 1.0
    return vertex


def relaxed_endpoint(
    points: np.ndarray,
    q: int,
    direction: int,
    exact_subset: tuple[int, ...],
    rng: np.random.Generator,
    random_starts: int = 8,
) -> dict[str, object]:
    """Estimate min (direction=1) or max (direction=-1) over Delta(n,q)."""
    n = len(points)

    def objective(z: np.ndarray) -> float:
        value = weighted_pcc(points, 1.0 - z)
        if not math.isfinite(value):
            return 10.0
        return direction * value

    starts = [subset_vertex(n, exact_subset), np.full(n, q / n, dtype=float)]
    for _ in range(random_starts):
        starts.append(project_hypersimplex(rng.normal(size=n), q))
    for _ in range(2):
        subset = tuple(sorted(rng.choice(n, size=q, replace=False).tolist()))
        starts.append(subset_vertex(n, subset))

    constraint = {
        "type": "eq",
        "fun": lambda z: float(np.sum(z) - q),
        "jac": lambda z: np.ones_like(z),
    }
    best_value = math.inf
    best_z = starts[0]
    successes = 0
    for start in starts:
        start_value = objective(start)
        if start_value < best_value:
            best_value = start_value
            best_z = start.copy()
        result = minimize(
            objective,
            start,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * n,
            constraints=[constraint],
            options={"ftol": 1e-12, "maxiter": 800, "disp": False},
        )
        feasible = abs(float(np.sum(result.x)) - q) <= 2e-7
        if result.success and feasible and math.isfinite(result.fun):
            successes += 1
            if float(result.fun) < best_value:
                best_value = float(result.fun)
                best_z = np.clip(result.x, 0.0, 1.0)
    return {
        "value": float(direction * best_value),
        "z": best_z,
        "successful_starts": successes,
        "total_starts": len(starts),
    }


def can_flip(low: float, high: float, base_decision: bool, tau: float) -> bool:
    if base_decision:
        return low < tau and high > -tau
    return low <= -tau or high >= tau


def make_dataset(
    n: int,
    target_rho: float,
    precision: str,
    rng: np.random.Generator,
) -> np.ndarray:
    for _ in range(100):
        x = rng.normal(size=n)
        noise = rng.normal(size=n)
        y = target_rho * x + math.sqrt(1 - target_rho**2) * noise
        points = np.column_stack([x, y])
        if precision == "one_decimal":
            points = np.round(points, 1)
        if math.isfinite(weighted_pcc(points)):
            return points
    raise RuntimeError("failed to draw a nondegenerate dataset")


def kkt_tightness_study(rng: np.random.Generator) -> dict[str, object]:
    cases: list[dict[str, object]] = []
    dataset_summaries: list[dict[str, object]] = []
    dataset_id = 0
    for n in (8, 12, 16):
        for target_rho in (0.35, 0.50, 0.65):
            for precision in ("full", "one_decimal"):
                for replicate in range(4):
                    points = make_dataset(n, target_rho, precision, rng)
                    base_r = weighted_pcc(points)
                    base_decision = abs(base_r) >= TAU
                    exact_dti = None
                    relaxed_dti = None
                    for q in range(1, 5):
                        exact = exact_deletion_endpoints(points, q)
                        relaxed_low = relaxed_endpoint(
                            points,
                            q,
                            1,
                            exact["low_subset"],
                            rng,
                        )
                        relaxed_high = relaxed_endpoint(
                            points,
                            q,
                            -1,
                            exact["high_subset"],
                            rng,
                        )
                        low_gap = max(0.0, float(exact["low"]) - float(relaxed_low["value"]))
                        high_gap = max(0.0, float(relaxed_high["value"]) - float(exact["high"]))
                        low_tight = low_gap <= TIGHT_TOL
                        high_tight = high_gap <= TIGHT_TOL
                        low_integral = bool(
                            np.all(
                                np.minimum(
                                    np.abs(relaxed_low["z"]),
                                    np.abs(1.0 - relaxed_low["z"]),
                                )
                                <= INTEGRAL_TOL
                            )
                        )
                        high_integral = bool(
                            np.all(
                                np.minimum(
                                    np.abs(relaxed_high["z"]),
                                    np.abs(1.0 - relaxed_high["z"]),
                                )
                                <= INTEGRAL_TOL
                            )
                        )
                        exact_flip = can_flip(
                            float(exact["low"]),
                            float(exact["high"]),
                            base_decision,
                            TAU,
                        )
                        relaxed_flip = can_flip(
                            float(relaxed_low["value"]),
                            float(relaxed_high["value"]),
                            base_decision,
                            TAU,
                        )
                        if exact_dti is None and exact_flip:
                            exact_dti = q
                        if relaxed_dti is None and relaxed_flip:
                            relaxed_dti = q
                        cases.append(
                            {
                                "dataset_id": dataset_id,
                                "n": n,
                                "target_rho": target_rho,
                                "precision": precision,
                                "replicate": replicate,
                                "q": q,
                                "base_r": base_r,
                                "base_decision": base_decision,
                                "exact_low": exact["low"],
                                "exact_high": exact["high"],
                                "relaxed_low": relaxed_low["value"],
                                "relaxed_high": relaxed_high["value"],
                                "low_gap": low_gap,
                                "high_gap": high_gap,
                                "low_tight": low_tight,
                                "high_tight": high_tight,
                                "low_integral": low_integral,
                                "high_integral": high_integral,
                                "exact_flip": exact_flip,
                                "relaxed_flip": relaxed_flip,
                                "false_crossing": relaxed_flip and not exact_flip,
                                "low_fractional_count": int(
                                    np.sum(
                                        np.minimum(
                                            np.abs(relaxed_low["z"]),
                                            np.abs(1.0 - relaxed_low["z"]),
                                        )
                                        > INTEGRAL_TOL
                                    )
                                ),
                                "high_fractional_count": int(
                                    np.sum(
                                        np.minimum(
                                            np.abs(relaxed_high["z"]),
                                            np.abs(1.0 - relaxed_high["z"]),
                                        )
                                        > INTEGRAL_TOL
                                    )
                                ),
                            }
                        )
                    dataset_summaries.append(
                        {
                            "dataset_id": dataset_id,
                            "n": n,
                            "target_rho": target_rho,
                            "precision": precision,
                            "replicate": replicate,
                            "base_r": base_r,
                            "base_decision": base_decision,
                            "exact_dti": exact_dti,
                            "relaxed_dti": relaxed_dti,
                            "dti_agreement": exact_dti == relaxed_dti,
                        }
                    )
                    dataset_id += 1

    endpoint_rows = []
    for case in cases:
        for endpoint in ("low", "high"):
            endpoint_rows.append(
                {
                    "q": case["q"],
                    "precision": case["precision"],
                    "gap": case[f"{endpoint}_gap"],
                    "tight": case[f"{endpoint}_tight"],
                    "integral": case[f"{endpoint}_integral"],
                    "fractional_count": case[f"{endpoint}_fractional_count"],
                }
            )
    gaps = np.asarray([row["gap"] for row in endpoint_rows], dtype=float)
    loose_gaps = gaps[gaps > TIGHT_TOL]
    summary = {
        "datasets": len(dataset_summaries),
        "radius_cases": len(cases),
        "endpoints": len(endpoint_rows),
        "endpoint_tight_fraction": float(np.mean([row["tight"] for row in endpoint_rows])),
        "endpoint_integral_fraction": float(np.mean([row["integral"] for row in endpoint_rows])),
        "fractional_but_tight_fraction": float(
            np.mean([row["tight"] and not row["integral"] for row in endpoint_rows])
        ),
        "loose_endpoint_fraction": float(np.mean([not row["tight"] for row in endpoint_rows])),
        "median_absolute_gap_all": float(np.median(gaps)),
        "median_absolute_gap_loose": float(np.median(loose_gaps)) if len(loose_gaps) else 0.0,
        "p95_absolute_gap": float(np.quantile(gaps, 0.95)),
        "maximum_absolute_gap": float(np.max(gaps)),
        "false_crossing_fraction": float(np.mean([row["false_crossing"] for row in cases])),
        "dti_agreement_fraction": float(
            np.mean([row["dti_agreement"] for row in dataset_summaries])
        ),
    }
    counterexample_points = np.asarray([(0.0, 0.0), (1.0, 2.0), (2.0, 3.0)])
    counterexample_exact = exact_deletion_endpoints(counterexample_points, 1)
    counterexample_relaxed = relaxed_endpoint(
        counterexample_points,
        1,
        1,
        counterexample_exact["low_subset"],
        rng,
        random_starts=24,
    )
    counterexample_tau = 0.99
    counterexample = {
        "points": counterexample_points.tolist(),
        "q": 1,
        "threshold": counterexample_tau,
        "exact_low": counterexample_exact["low"],
        "relaxed_low": counterexample_relaxed["value"],
        "analytic_fractional_value": math.sqrt(27 / 28),
        "exact_crossing": can_flip(
            float(counterexample_exact["low"]),
            float(counterexample_exact["high"]),
            True,
            counterexample_tau,
        ),
        "relaxed_crossing": can_flip(
            float(counterexample_relaxed["value"]),
            1.0,
            True,
            counterexample_tau,
        ),
        "fractional_coordinates": counterexample_relaxed["z"].tolist(),
    }
    return {
        "tau": TAU,
        "design": {
            "n": [8, 12, 16],
            "target_rho": [0.35, 0.50, 0.65],
            "precision": ["full", "one_decimal"],
            "replicates_per_cell": 4,
            "maximum_radius": 4,
            "relaxation_random_starts_per_endpoint": 8,
        },
        "summary": summary,
        "constructed_counterexample": counterexample,
        "datasets": dataset_summaries,
        "cases": cases,
        "endpoints": endpoint_rows,
    }


def integer_partitions(total: int, max_parts: int) -> list[tuple[int, ...]]:
    output: list[tuple[int, ...]] = []

    def visit(remaining: int, largest: int, prefix: tuple[int, ...]) -> None:
        if remaining == 0:
            output.append(prefix)
            return
        if len(prefix) == max_parts:
            return
        for value in range(min(largest, remaining), 0, -1):
            visit(remaining - value, value, prefix + (value,))

    visit(total, total, ())
    return output


def combined_pcc(base: np.ndarray, support: np.ndarray, multiplicities: np.ndarray) -> float:
    points = np.vstack([base, support])
    weights = np.concatenate([np.ones(len(base)), multiplicities.astype(float)])
    return weighted_pcc(points, weights)


def support_starts(size: int, rng: np.random.Generator, random_starts: int) -> list[np.ndarray]:
    corners = np.asarray([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
    starts = [np.tile(corner, (size, 1)) for corner in corners]
    starts.append(corners[np.arange(size) % 4])
    starts.append(corners[(np.arange(size) * 3) % 4])
    for _ in range(random_starts):
        starts.append(rng.uniform(-1.0, 1.0, size=(size, 2)))
    return starts


def local_support_search(
    base: np.ndarray,
    multiplicities: tuple[int, ...],
    direction: int,
    rng: np.random.Generator,
    random_starts: int,
) -> dict[str, object]:
    mult = np.asarray(multiplicities, dtype=np.int64)
    size = len(mult)

    def objective(flat: np.ndarray) -> float:
        value = combined_pcc(base, flat.reshape(size, 2), mult)
        if not math.isfinite(value):
            return 10.0
        return direction * value

    best = math.inf
    best_support = None
    for start in support_starts(size, rng, random_starts):
        initial = objective(start.ravel())
        if initial < best:
            best = initial
            best_support = start.copy()
        clipped = np.clip(start.ravel(), -1.0 + 1e-7, 1.0 - 1e-7)
        try:
            result = minimize(
                objective,
                clipped,
                method="L-BFGS-B",
                bounds=[(-1.0, 1.0)] * (2 * size),
                options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 800},
            )
        except ValueError as error:
            if "violates bound constraints" not in str(error):
                raise
            result = minimize(
                objective,
                clipped,
                method="Powell",
                bounds=[(-1.0, 1.0)] * (2 * size),
                options={"ftol": 1e-12, "xtol": 1e-9, "maxiter": 1200},
            )
        if result.success and math.isfinite(result.fun) and float(result.fun) < best:
            best = float(result.fun)
            best_support = result.x.reshape(size, 2)
    if best_support is None:
        raise RuntimeError("support optimization returned no finite point")
    return {
        "value": float(direction * best),
        "support": best_support,
        "multiplicities": multiplicities,
    }


def unrestricted_global_search(
    base: np.ndarray,
    q: int,
    direction: int,
    seed: int,
) -> dict[str, object]:
    def objective(flat: np.ndarray) -> float:
        support = flat.reshape(q, 2)
        value = combined_pcc(base, support, np.ones(q, dtype=int))
        if not math.isfinite(value):
            return 10.0
        return direction * value

    result = differential_evolution(
        objective,
        [(-1.0, 1.0)] * (2 * q),
        seed=seed,
        init="sobol",
        maxiter=120,
        popsize=6,
        tol=2e-8,
        atol=1e-9,
        polish=True,
        updating="immediate",
        workers=1,
    )
    return {
        "value": float(direction * result.fun),
        "success": bool(result.success),
        "evaluations": int(result.nfev),
    }


def unrestricted_release_polish(
    base: np.ndarray,
    support: np.ndarray,
    multiplicities: tuple[int, ...],
    direction: int,
    rng: np.random.Generator,
) -> dict[str, object]:
    """Release all q atoms and test whether independent movement improves value."""
    expanded = np.repeat(support, np.asarray(multiplicities, dtype=int), axis=0)
    q = len(expanded)

    def objective(flat: np.ndarray) -> float:
        value = combined_pcc(base, flat.reshape(q, 2), np.ones(q, dtype=int))
        if not math.isfinite(value):
            return 10.0
        return direction * value

    starts = [expanded]
    for scale in (1e-4, 1e-3, 1e-2, 5e-2, 0.15):
        starts.append(np.clip(expanded + rng.normal(scale=scale, size=expanded.shape), -1, 1))
    for _ in range(3):
        starts.append(rng.uniform(-1.0, 1.0, size=expanded.shape))
    best = math.inf
    evaluations = 0
    for start in starts:
        initial = objective(start.ravel())
        best = min(best, initial)
        clipped = np.clip(start.ravel(), -1.0 + 1e-7, 1.0 - 1e-7)
        try:
            result = minimize(
                objective,
                clipped,
                method="L-BFGS-B",
                bounds=[(-1.0, 1.0)] * (2 * q),
                options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 1200},
            )
        except ValueError as error:
            if "violates bound constraints" not in str(error):
                raise
            result = minimize(
                objective,
                clipped,
                method="Powell",
                bounds=[(-1.0, 1.0)] * (2 * q),
                options={"ftol": 1e-12, "xtol": 1e-9, "maxiter": 1600},
            )
        evaluations += int(result.nfev)
        if math.isfinite(result.fun):
            best = min(best, float(result.fun))
    return {"value": float(direction * best), "evaluations": evaluations}


def make_addition_base(target_rho: float, rng: np.random.Generator) -> np.ndarray:
    for _ in range(100):
        x = rng.normal(size=8)
        noise = rng.normal(size=8)
        y = target_rho * x + math.sqrt(1 - target_rho**2) * noise
        points = np.column_stack([x, y])
        points /= max(1.25 * float(np.max(np.abs(points))), 1.0)
        if math.isfinite(weighted_pcc(points)):
            return points
    raise RuntimeError("failed to draw addition base")


def addition_localization_study(rng: np.random.Generator) -> dict[str, object]:
    cases: list[dict[str, object]] = []
    case_id = 0
    for q in (10, 12):
        partitions = integer_partitions(q, 8)
        for target_rho in (0.0, 0.6):
            for replicate in range(2):
                base = make_addition_base(target_rho, rng)
                record: dict[str, object] = {
                    "case_id": case_id,
                    "q": q,
                    "target_rho": target_rho,
                    "replicate": replicate,
                    "base_r": weighted_pcc(base),
                    "partition_count": len(partitions),
                }
                for label, direction in (("low", 1), ("high", -1)):
                    best_localized = None
                    for partition in partitions:
                        candidate = local_support_search(
                            base,
                            partition,
                            direction,
                            rng,
                            random_starts=1,
                        )
                        if best_localized is None:
                            best_localized = candidate
                        elif direction * candidate["value"] < direction * best_localized["value"]:
                            best_localized = candidate
                    assert best_localized is not None
                    independent = unrestricted_global_search(
                        base,
                        q,
                        direction,
                        SEED + 1000 * case_id + (0 if label == "low" else 1),
                    )
                    released = unrestricted_release_polish(
                        base,
                        best_localized["support"],
                        best_localized["multiplicities"],
                        direction,
                        rng,
                    )
                    unrestricted_value = (
                        min(float(independent["value"]), float(released["value"]))
                        if direction == 1
                        else max(float(independent["value"]), float(released["value"]))
                    )
                    localized_value = float(best_localized["value"])
                    discrepancy = abs(unrestricted_value - localized_value)
                    independent_discrepancy = abs(
                        float(independent["value"]) - localized_value
                    )
                    improvement = max(0.0, direction * (localized_value - unrestricted_value))
                    record[f"unrestricted_{label}"] = unrestricted_value
                    record[f"independent_unrestricted_{label}"] = independent["value"]
                    record[f"released_unrestricted_{label}"] = released["value"]
                    record[f"localized_{label}"] = best_localized["value"]
                    record[f"{label}_discrepancy"] = discrepancy
                    record[f"{label}_independent_discrepancy"] = independent_discrepancy
                    record[f"{label}_unrestricted_improvement"] = improvement
                    record[f"{label}_matched"] = discrepancy <= ADDITION_TOL
                    record[f"{label}_independent_matched"] = independent_discrepancy <= ADDITION_TOL
                    record[f"{label}_support_size"] = len(best_localized["multiplicities"])
                    record[f"{label}_multiplicities"] = list(best_localized["multiplicities"])
                    record[f"independent_{label}_evaluations"] = independent["evaluations"]
                    record[f"released_{label}_evaluations"] = released["evaluations"]
                cases.append(record)
                case_id += 1
    discrepancies = np.asarray(
        [case[f"{endpoint}_discrepancy"] for case in cases for endpoint in ("low", "high")],
        dtype=float,
    )
    support_sizes = [
        case[f"{endpoint}_support_size"] for case in cases for endpoint in ("low", "high")
    ]
    independent_discrepancies = np.asarray(
        [
            case[f"{endpoint}_independent_discrepancy"]
            for case in cases
            for endpoint in ("low", "high")
        ],
        dtype=float,
    )
    improvements = np.asarray(
        [
            case[f"{endpoint}_unrestricted_improvement"]
            for case in cases
            for endpoint in ("low", "high")
        ],
        dtype=float,
    )
    return {
        "design": {
            "base_size": 8,
            "batch_sizes": [10, 12],
            "target_rho": [0.0, 0.6],
            "replicates_per_cell": 2,
            "box": [-1.0, 1.0, -1.0, 1.0],
            "unrestricted_search": "Sobol-initialized differential evolution plus polishing",
            "localized_search": "legacy conservative search over all integer partitions with at most eight parts; boundary and random local starts",
            "release_check": "expand the selected multiplicities into q independent atoms, perturb, and repolish",
        },
        "summary": {
            "cases": len(cases),
            "endpoints": 2 * len(cases),
            "matched_fraction": float(np.mean(discrepancies <= ADDITION_TOL)),
            "independent_global_search_matched_fraction": float(
                np.mean(independent_discrepancies <= ADDITION_TOL)
            ),
            "median_absolute_discrepancy": float(np.median(discrepancies)),
            "maximum_absolute_discrepancy": float(np.max(discrepancies)),
            "maximum_unrestricted_improvement_after_atom_release": float(
                np.max(improvements)
            ),
            "maximum_selected_support_size": int(max(support_sizes)),
        },
        "cases": cases,
    }


def plot_results(results: dict[str, object], output: Path) -> None:
    kkt = results["kkt"]
    addition = results["addition"]
    plt.rcParams.update(
        {
            "font.size": 10.2,
            "axes.titlesize": 11.2,
            "axes.labelsize": 10.2,
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
        }
    )
    endpoint_groups: dict[int, list[dict[str, object]]] = defaultdict(list)
    for row in kkt["endpoints"]:
        endpoint_groups[int(row["q"])].append(row)

    fig = plt.figure(figsize=(9.4, 7.0))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.08])
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, :]),
    ]

    q_values = sorted(endpoint_groups)
    integral_tight = []
    fractional_tight = []
    loose = []
    for q in q_values:
        rows = endpoint_groups[q]
        integral_tight.append(np.mean([row["tight"] and row["integral"] for row in rows]))
        fractional_tight.append(np.mean([row["tight"] and not row["integral"] for row in rows]))
        loose.append(np.mean([not row["tight"] for row in rows]))
    axes[0].bar(q_values, integral_tight, color="#315f97", label="integral, tight")
    axes[0].bar(
        q_values,
        fractional_tight,
        bottom=integral_tight,
        color="#8fb8de",
        label="fractional, tight",
    )
    axes[0].bar(
        q_values,
        loose,
        bottom=np.asarray(integral_tight) + np.asarray(fractional_tight),
        color="#d95f02",
        label="numerically loose relaxation",
    )
    axes[0].set_ylim(0, 1)
    axes[0].set_xticks(q_values)
    axes[0].set_xlabel("deletion radius, q")
    axes[0].set_ylabel("fraction of endpoints")
    axes[0].set_title("(a) Numerical relaxation status")
    axes[0].legend(fontsize=8.4, loc="lower left")

    dataset_groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in kkt["datasets"]:
        dataset_groups[str(row["precision"])].append(row)
    labels = ["full", "one decimal"]
    keys = ["full", "one_decimal"]
    agreements = [np.mean([row["dti_agreement"] for row in dataset_groups[key]]) for key in keys]
    false_crossings = []
    for key in keys:
        rows = [row for row in kkt["cases"] if row["precision"] == key]
        false_crossings.append(np.mean([row["false_crossing"] for row in rows]))
    x = np.arange(len(labels))
    width = 0.34
    axes[1].bar(x - width / 2, agreements, width, color="#1b9e77", label="decision-radius agreement")
    axes[1].bar(
        x + width / 2,
        false_crossings,
        width,
        color="#d95f02",
        label="false crossing",
    )
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("fraction of instances/radii")
    axes[1].set_title("(b) Decision consequences")
    axes[1].legend(fontsize=8.4, loc="upper right")
    axes[1].annotate(
        "targeted counterexample:\n" + r"relaxed crossing only at $\tau=.99$",
        xy=(x[0] + width / 2, max(false_crossings[0], 0.012)),
        xycoords="data",
        xytext=(0.50, 0.16),
        textcoords="axes fraction",
        ha="center",
        va="center",
        fontsize=8.4,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": "0.65", "alpha": 0.96},
        arrowprops={"arrowstyle": "-", "color": "0.35", "linewidth": 0.8},
    )

    endpoint_number = 0
    for case in addition["cases"]:
        for endpoint in ("low", "high"):
            endpoint_number += 1
            independent = max(
                float(case[f"{endpoint}_independent_discrepancy"]),
                1e-16,
            )
            released = max(float(case[f"{endpoint}_discrepancy"]), 1e-16)
            axes[2].scatter(
                endpoint_number,
                independent,
                color="#9e9e9e",
                marker="o",
                s=25,
                label="independent global heuristic" if endpoint_number == 1 else None,
            )
            axes[2].scatter(
                endpoint_number,
                released,
                color="#315f97",
                marker="x",
                s=30,
                label="after atom release and repolish" if endpoint_number == 1 else None,
            )
    axes[2].axhline(ADDITION_TOL, color="#d95f02", ls="--", label="match tolerance")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("addition endpoint")
    axes[2].set_ylabel("absolute endpoint discrepancy")
    axes[2].set_title(r"(c) Unrestricted vs. $\leq 8$ support")
    axes[2].legend(fontsize=8.4, loc="upper right")
    axes[2].text(
        0.04,
        0.12,
        "selected localized supports use\nat most "
        f"{addition['summary']['maximum_selected_support_size']} points",
        transform=axes[2].transAxes,
        fontsize=8.4,
    )

    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout(h_pad=1.25, w_pad=1.0)
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/tightness"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    kkt = kkt_tightness_study(rng)
    addition = addition_localization_study(rng)
    results = {
        "seed": args.seed,
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "numerical_status": (
            "fixed-seed diagnostics, not certified global optimization; subset endpoints are "
            "exhaustively enumerated and numerically evaluated, while both continuous searches "
            "are numerical"
        ),
        "kkt": kkt,
        "addition": addition,
        "seconds": time.perf_counter() - started,
    }
    with (args.output / "tightness_results.json").open("w") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
    plot_results(results, args.output / "tightness_validation")
    print(
        json.dumps(
            {
                "seconds": results["seconds"],
                "kkt": kkt["summary"],
                "addition": addition["summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
