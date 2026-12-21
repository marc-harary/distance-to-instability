#!/usr/bin/env python3
"""Execute an exact global convex certificate and two-predictor OLS replacement.

The first half is an exact rational implementation of the projected-convex
certificate for centered sum of squares on a continuous public interval.  It
constructs the projected hypersimplex in the two-dimensional raw-moment state,
uses the exact convex hull of the quadratic moment curve on [-1,1], and solves
the resulting nonlinear endpoint problem in Fraction arithmetic.  Exhaustive
equal-weight replacement endpoints provide an independent containment check.

The second half executes bounded replacement for two-predictor OLS.  Removal
subsets and a {-1,0,1}^3 addition grid are exhaustive; the continuous box layer
adds deterministic Sobol coverage and local polishing.  These OLS endpoints
are numerical diagnostics.  Rank-loss and constant-response radii, however,
are exact finite-sample combinatorial quantities for each declared dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import math
import os
import platform
import random
import time
import urllib.request
import zipfile
from fractions import Fraction
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from scipy.stats import qmc

from plot_style import apply_paper_style


SEED = 20261120
ALPHA = 0.05
LOWER = Fraction(-1)
UPPER = Fraction(1)
OBSERVABLES = ("beta1", "beta2", "r2", "f", "p_f", "p_beta1", "p_beta2")
apply_paper_style()


def json_default(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def centered_ss(values: Iterable[Fraction]) -> Fraction:
    data = tuple(values)
    if not data:
        return Fraction()
    total = sum(data, Fraction())
    return sum((value * value for value in data), Fraction()) - total * total / len(data)


Point = tuple[Fraction, Fraction]


def cross(origin: Point, left: Point, right: Point) -> Fraction:
    return (left[0] - origin[0]) * (right[1] - origin[1]) - (
        left[1] - origin[1]
    ) * (right[0] - origin[0])


def convex_hull(points: Iterable[Point]) -> list[Point]:
    """Return counterclockwise vertices of a rational planar convex hull."""
    ordered = sorted(set(points))
    if len(ordered) <= 1:
        return ordered
    lower: list[Point] = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[Point] = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def retained_states(values: tuple[Fraction, ...], q: int) -> list[tuple[Point, tuple[int, ...]]]:
    output = []
    for removed in itertools.combinations(range(len(values)), q):
        removed_set = set(removed)
        kept = tuple(value for index, value in enumerate(values) if index not in removed_set)
        output.append(((sum(kept, Fraction()), sum((x * x for x in kept), Fraction())), removed))
    return output


def actual_variance_maximum(retained: tuple[Fraction, ...], q: int) -> tuple[Fraction, int]:
    if q == 0:
        return centered_ss(retained), 0
    n = len(retained) + q
    best: tuple[Fraction, int] | None = None
    for upper_count in range(q + 1):
        additions = (UPPER,) * upper_count + (LOWER,) * (q - upper_count)
        value = centered_ss(retained + additions)
        if best is None or value > best[0]:
            best = (value, upper_count)
    assert best is not None
    assert n > 0
    return best


def outer_value(point: Point, addition_sum: Fraction, q: int, n: int) -> Fraction:
    s, s2 = point
    addition_second = Fraction(q) if q else Fraction()
    return s2 + addition_second - (s + addition_sum) ** 2 / n


def edge_maximum(
    left: Point, right: Point, q: int, n: int
) -> tuple[Fraction, Fraction, Fraction]:
    """Maximize the convex-state variance profile along one projected edge.

    Returns (value, edge_parameter, added_sum).  The added second moment is q.
    """
    ds = right[0] - left[0]
    dt = right[1] - left[1]
    cuts = {Fraction(), Fraction(1)}
    if ds:
        for boundary in (Fraction(-q), Fraction(q)):
            parameter = (boundary - left[0]) / ds
            if 0 < parameter < 1:
                cuts.add(parameter)
    ordered = sorted(cuts)
    candidates = set(ordered)
    for lo, hi in zip(ordered[:-1], ordered[1:]):
        middle = (lo + hi) / 2
        middle_sum = left[0] + ds * middle
        if abs(middle_sum) <= q or ds == 0:
            continue
        boundary = Fraction(q if middle_sum > q else -q)
        critical = (Fraction(n) * dt / (2 * ds) - (left[0] - boundary)) / ds
        if lo <= critical <= hi:
            candidates.add(critical)

    best: tuple[Fraction, Fraction, Fraction] | None = None
    for parameter in candidates:
        retained_sum = left[0] + ds * parameter
        retained_second = left[1] + dt * parameter
        point = (retained_sum, retained_second)
        addition_sum = min(Fraction(q), max(Fraction(-q), -retained_sum))
        value = outer_value(point, addition_sum, q, n)
        if best is None or value > best[0]:
            best = (value, parameter, addition_sum)
    assert best is not None
    return best


def exact_global_variance_certificate(values: tuple[Fraction, ...], q: int) -> dict[str, object]:
    n = len(values)
    states = retained_states(values, q)
    state_to_removed = {state: removed for state, removed in states}
    hull = convex_hull(state for state, _ in states)

    actual_low: tuple[Fraction, tuple[int, ...], Fraction] | None = None
    actual_high: tuple[Fraction, tuple[int, ...], int] | None = None
    for state, removed in states:
        removed_set = set(removed)
        retained = tuple(value for index, value in enumerate(values) if index not in removed_set)
        retained_mean = sum(retained, Fraction()) / len(retained) if retained else Fraction()
        low = centered_ss(retained)
        high, upper_count = actual_variance_maximum(retained, q)
        if actual_low is None or low < actual_low[0]:
            actual_low = (low, removed, retained_mean)
        if actual_high is None or high > actual_high[0]:
            actual_high = (high, removed, upper_count)
    assert actual_low is not None and actual_high is not None

    # A concave function reaches its minimum over the convex state at an
    # extreme point.  Along q*psi(x), the exact minimizer is the retained mean.
    outer_low: tuple[Fraction, Point, Fraction] | None = None
    for state in hull:
        retained_mass = n - q
        addition_location = state[0] / retained_mass if retained_mass else Fraction()
        value = (
            state[1] + q * addition_location * addition_location
            - (state[0] + q * addition_location) ** 2 / n
        )
        if outer_low is None or value < outer_low[0]:
            outer_low = (value, state, addition_location)
    assert outer_low is not None

    if len(hull) == 1:
        addition_sum = min(Fraction(q), max(Fraction(-q), -hull[0][0]))
        outer_high = (outer_value(hull[0], addition_sum, q, n), 0, Fraction(), addition_sum)
    else:
        outer_high = None
        for edge_index, left in enumerate(hull):
            right = hull[(edge_index + 1) % len(hull)]
            value, parameter, addition_sum = edge_maximum(left, right, q, n)
            candidate = (value, edge_index, parameter, addition_sum)
            if outer_high is None or candidate[0] > outer_high[0]:
                outer_high = candidate
        assert outer_high is not None

    high_value, edge_index, edge_parameter, addition_sum = outer_high
    low_exact = outer_low[0] == actual_low[0]
    containment = outer_low[0] <= actual_low[0] <= actual_high[0] <= high_value
    if not containment:
        raise AssertionError("global convex containment failed")
    return {
        "n": n,
        "q": q,
        "values": [fraction_text(value) for value in values],
        "projected_states": len(states),
        "projected_vertices": len(hull),
        "projected_facets": len(hull) if len(hull) > 1 else 0,
        "projected_hull": [[fraction_text(a), fraction_text(b)] for a, b in hull],
        "actual": {
            "minimum": fraction_text(actual_low[0]),
            "maximum": fraction_text(actual_high[0]),
            "minimum_removed": list(actual_low[1]),
            "minimum_added_location": fraction_text(actual_low[2]),
            "maximum_removed": list(actual_high[1]),
            "maximum_upper_endpoint_count": actual_high[2],
        },
        "convex_certificate": {
            "minimum": fraction_text(outer_low[0]),
            "maximum": fraction_text(high_value),
            "minimum_projected_vertex": [fraction_text(x) for x in outer_low[1]],
            "minimum_added_location": fraction_text(outer_low[2]),
            "maximum_projected_edge": int(edge_index),
            "maximum_edge_parameter": fraction_text(edge_parameter),
            "maximum_added_sum": fraction_text(addition_sum),
            "maximum_added_second_moment": q,
            "maximum_uses_fractional_removal": edge_parameter not in (0, 1),
            "maximum_uses_fractional_addition": abs(addition_sum) < q,
        },
        "containment": containment,
        "minimum_is_exact": low_exact,
        "upper_gap": fraction_text(high_value - actual_high[0]),
        "upper_gap_float": float(high_value - actual_high[0]),
        "actual_maximum_float": float(actual_high[0]),
        "convex_maximum_float": float(high_value),
    }


def rational_dataset(rng: random.Random, n: int) -> tuple[Fraction, ...]:
    denominator = rng.choice((3, 4, 5, 6, 8))
    return tuple(Fraction(rng.randint(-denominator, denominator), denominator) for _ in range(n))


def run_global_certificate_suite(quick: bool) -> dict[str, object]:
    rng = random.Random(SEED)
    datasets = [
        tuple(Fraction(value) for value in (-1, -1, 0, 1, 1, 1)),
        tuple(Fraction(value, 4) for value in (-4, -3, -1, 0, 1, 2, 4)),
    ]
    random_count = 4 if quick else 28
    for _ in range(random_count):
        datasets.append(rational_dataset(rng, rng.randint(6, 11)))
    cases = []
    for dataset_id, values in enumerate(datasets):
        maximum_q = min(2 if quick else 4, len(values))
        for q_value in range(1, maximum_q + 1):
            case = exact_global_variance_certificate(values, q_value)
            case["dataset_id"] = dataset_id
            cases.append(case)
    gaps = np.asarray([case["upper_gap_float"] for case in cases], dtype=float)
    return {
        "status": (
            "exact rational global convex certificate for continuous bounded variance; "
            "projected vertices, curved added-moment hull, endpoints, and witnesses are exact"
        ),
        "domain": "continuous interval [-1,1]",
        "summary": {
            "datasets": len(datasets),
            "radius_cases": len(cases),
            "containment_checks": sum(bool(case["containment"]) for case in cases),
            "exact_lower_endpoint_checks": sum(bool(case["minimum_is_exact"]) for case in cases),
            "fractional_removal_witnesses": sum(
                bool(case["convex_certificate"]["maximum_uses_fractional_removal"])
                for case in cases
            ),
            "fractional_addition_witnesses": sum(
                bool(case["convex_certificate"]["maximum_uses_fractional_addition"])
                for case in cases
            ),
            "tight_upper_fraction": float(np.mean(gaps == 0)),
            "median_upper_gap": float(np.median(gaps)),
            "maximum_upper_gap": float(np.max(gaps)),
        },
        "cases": cases,
    }


def ols_statistics(records: np.ndarray, tolerance: float = 1e-10) -> dict[str, object]:
    records = np.asarray(records, dtype=float)
    n = len(records)
    predictors = records[:, :2]
    response = records[:, 2]
    centered_x = predictors - predictors.mean(axis=0)
    centered_y = response - response.mean()
    gram = centered_x.T @ centered_x
    cross_xy = centered_x.T @ centered_y
    qy = float(centered_y @ centered_y)
    eigenvalues = np.linalg.eigvalsh(gram)
    scale = max(float(eigenvalues[-1]), 1.0)
    rank = int(np.sum(eigenvalues > tolerance * scale))
    output: dict[str, object] = {
        "n": n,
        "rank": rank,
        "gram": gram,
        "cross": cross_xy,
        "response_ss": qy,
        "coefficient_identified": rank == 2,
        "response_nondegenerate": qy > tolerance,
    }
    if qy <= tolerance:
        output.update({"status": "constant_response", "r2": None, "f": None, "p_f": None})
        return output
    if rank == 0:
        output.update({"status": "constant_predictors", "r2": 0.0, "f": None, "p_f": None})
        return output

    beta_mp = np.linalg.pinv(gram, rcond=tolerance) @ cross_xy
    ssr = float(np.clip(cross_xy @ beta_mp, 0.0, qy))
    rss = max(0.0, qy - ssr)
    r2 = float(np.clip(ssr / qy, 0.0, 1.0))
    residual_df = n - 1 - rank
    if residual_df <= 0:
        f_value = None
        p_f = None
    elif rss <= tolerance and ssr > tolerance:
        f_value = math.inf
        p_f = 0.0
    else:
        f_value = (ssr / rank) / (rss / residual_df) if rss > tolerance else 0.0
        p_f = float(stats.f.sf(f_value, rank, residual_df))
    output.update(
        {
            "status": "full_rank" if rank == 2 else "rank_one",
            "beta_moore_penrose": beta_mp,
            "ssr": ssr,
            "rss": rss,
            "r2": r2,
            "f": f_value,
            "p_f": p_f,
            "model_df": rank,
            "residual_df": residual_df,
        }
    )
    if rank < 2:
        output.update({"beta": None, "t": None, "p_beta": None})
        return output

    beta = np.linalg.solve(gram, cross_xy)
    if residual_df <= 0:
        t_values = np.asarray([math.nan, math.nan])
        p_beta = np.asarray([math.nan, math.nan])
    elif rss <= tolerance:
        t_values = np.sign(beta) * np.inf
        t_values[np.abs(beta) <= tolerance] = math.nan
        p_beta = np.where(np.isfinite(t_values) | np.isinf(t_values), 0.0, math.nan)
    else:
        sigma2 = rss / residual_df
        covariance = sigma2 * np.linalg.inv(gram)
        standard_error = np.sqrt(np.maximum(np.diag(covariance), 0.0))
        t_values = beta / standard_error
        p_beta = 2 * stats.t.sf(np.abs(t_values), residual_df)
    output.update({"beta": beta, "t": t_values, "p_beta": p_beta})
    return output


def vectorized_ols(retained: np.ndarray, batches: np.ndarray) -> dict[str, np.ndarray]:
    """Evaluate full-rank two-predictor OLS for many equal-weight batches."""
    retained = np.asarray(retained, dtype=float)
    batches = np.asarray(batches, dtype=float)
    sample_count = len(batches)
    q_value = batches.shape[1]
    n = len(retained) + q_value
    retained_sum = retained.sum(axis=0)
    retained_cross = retained.T @ retained
    total_sum = retained_sum + batches.sum(axis=1)
    total_cross = retained_cross[None, :, :] + np.einsum("nqi,nqj->nij", batches, batches)
    centered = total_cross - np.einsum("ni,nj->nij", total_sum, total_sum) / n
    g11 = centered[:, 0, 0]
    g12 = centered[:, 0, 1]
    g22 = centered[:, 1, 1]
    c1 = centered[:, 0, 2]
    c2 = centered[:, 1, 2]
    qy = centered[:, 2, 2]
    determinant = g11 * g22 - g12 * g12
    scale = np.maximum(g11 + g22, 1.0)
    defined = (determinant > 1e-11 * scale * scale) & (qy > 1e-11) & (n > 3)

    beta1 = np.full(sample_count, np.nan)
    beta2 = np.full(sample_count, np.nan)
    beta1[defined] = (c1[defined] * g22[defined] - c2[defined] * g12[defined]) / determinant[defined]
    beta2[defined] = (c2[defined] * g11[defined] - c1[defined] * g12[defined]) / determinant[defined]
    ssr = np.full(sample_count, np.nan)
    ssr[defined] = c1[defined] * beta1[defined] + c2[defined] * beta2[defined]
    ssr[defined] = np.clip(ssr[defined], 0.0, qy[defined])
    rss = qy - ssr
    r2 = ssr / qy
    residual_df = n - 3
    f_value = (ssr / 2) / np.maximum(rss / residual_df, 1e-300)
    p_f = stats.f.sf(f_value, 2, residual_df)
    sigma2 = rss / residual_df
    se1 = np.sqrt(np.maximum(sigma2 * g22 / determinant, 0.0))
    se2 = np.sqrt(np.maximum(sigma2 * g11 / determinant, 0.0))
    t1 = beta1 / se1
    t2 = beta2 / se2
    p_beta1 = 2 * stats.t.sf(np.abs(t1), residual_df)
    p_beta2 = 2 * stats.t.sf(np.abs(t2), residual_df)
    for array in (r2, f_value, p_f, p_beta1, p_beta2):
        array[~defined] = np.nan
    return {
        "defined": defined,
        "beta1": beta1,
        "beta2": beta2,
        "r2": r2,
        "f": f_value,
        "p_f": p_f,
        "p_beta1": p_beta1,
        "p_beta2": p_beta2,
    }


def grid_atoms() -> np.ndarray:
    return np.asarray(list(itertools.product((-1.0, 0.0, 1.0), repeat=3)), dtype=float)


def grid_batches(q_value: int) -> np.ndarray:
    atoms = grid_atoms()
    if q_value == 0:
        return np.empty((1, 0, 3), dtype=float)
    indices = itertools.combinations_with_replacement(range(len(atoms)), q_value)
    return np.asarray([[atoms[index] for index in batch] for batch in indices], dtype=float)


def continuous_batches(q_value: int, seed: int, quick: bool) -> tuple[np.ndarray, int]:
    grid = grid_batches(q_value)
    power = (8 if q_value == 1 else 10) if quick else (10 if q_value == 1 else 12)
    sampler = qmc.Sobol(d=3 * q_value, scramble=True, seed=seed)
    sobol = 2 * sampler.random_base2(power) - 1
    sobol = sobol.reshape(-1, q_value, 3)
    corners = np.asarray(
        list(itertools.product((-1.0, 1.0), repeat=3 * q_value)), dtype=float
    ).reshape(-1, q_value, 3)
    batches = np.concatenate([grid, corners, sobol], axis=0)
    return batches, len(grid)


def declared_fraction(value: float) -> Fraction:
    """Interpret the serialized decimal coordinate as an exact rational."""
    return Fraction(str(float(value)))


def collinear_indices(points: np.ndarray) -> list[int]:
    """Return a largest exactly collinear subset of declared 2D records."""
    rational = [tuple(declared_fraction(value) for value in row) for row in points]
    if len(rational) <= 2:
        return list(range(len(rational)))
    duplicate_groups: dict[Point, list[int]] = {}
    for index, point in enumerate(rational):
        duplicate_groups.setdefault(point, []).append(index)
    best = max(duplicate_groups.values(), key=len)
    for i, j in itertools.combinations(range(len(rational)), 2):
        dx = rational[j][0] - rational[i][0]
        dy = rational[j][1] - rational[i][1]
        if dx == 0 and dy == 0:
            continue
        indices = [
            k
            for k, point in enumerate(rational)
            if dx * (point[1] - rational[i][1])
            - dy * (point[0] - rational[i][0])
            == 0
        ]
        if len(indices) > len(best):
            best = indices
    return list(best)


def maximum_equal_count(values: np.ndarray) -> int:
    counts: dict[Fraction, int] = {}
    for value in values:
        key = declared_fraction(float(value))
        counts[key] = counts.get(key, 0) + 1
    return max(counts.values())


def ols_degeneracy(records: np.ndarray) -> dict[str, object]:
    line = collinear_indices(records[:, :2])
    response_count = maximum_equal_count(records[:, 2])
    return {
        "maximum_collinear_predictors": len(line),
        "collinear_indices": line,
        "rank_loss_radius": len(records) - len(line),
        "maximum_equal_responses": response_count,
        "constant_response_radius": len(records) - response_count,
    }


def singular_witness(records: np.ndarray, q_value: int, line_indices: list[int]) -> dict[str, object] | None:
    keep_count = len(records) - q_value
    if keep_count > len(line_indices):
        return None
    kept = line_indices[:keep_count]
    removed = [index for index in range(len(records)) if index not in kept]
    anchor = records[kept[0]] if kept else np.zeros(3)
    additions = np.repeat(anchor[None, :], q_value, axis=0)
    final = np.concatenate([records[kept], additions], axis=0)
    stats_row = ols_statistics(final)
    return {
        "removed": removed,
        "added": additions,
        "final_rank": stats_row["rank"],
        "status": stats_row["status"],
    }


def endpoint_record(value: float, removed: tuple[int, ...], batch: np.ndarray, source: str) -> dict[str, object]:
    return {
        "value": float(value),
        "removed": list(removed),
        "added": np.asarray(batch, dtype=float),
        "source": source,
    }


def optimize_ols_radius(
    records: np.ndarray,
    q_value: int,
    seed: int,
    quick: bool,
) -> dict[str, object]:
    endpoints: dict[str, dict[str, dict[str, object] | None]] = {
        observable: {"low": None, "high": None} for observable in OBSERVABLES
    }
    grid_endpoints: dict[str, dict[str, float | None]] = {
        observable: {"low": None, "high": None} for observable in OBSERVABLES
    }
    subset_count = math.comb(len(records), q_value)
    batches, grid_count = continuous_batches(q_value, seed, quick)
    started = time.perf_counter()
    for subset_index, removed in enumerate(itertools.combinations(range(len(records)), q_value)):
        keep = np.ones(len(records), dtype=bool)
        keep[list(removed)] = False
        retained = records[keep]
        values = vectorized_ols(retained, batches)
        for observable in OBSERVABLES:
            array = values[observable]
            finite = np.isfinite(array)
            if np.any(finite):
                finite_indices = np.flatnonzero(finite)
                low_index = int(finite_indices[np.argmin(array[finite])])
                high_index = int(finite_indices[np.argmax(array[finite])])
                for label, index in (("low", low_index), ("high", high_index)):
                    candidate = endpoint_record(
                        float(array[index]), removed, batches[index], "grid" if index < grid_count else "continuous"
                    )
                    current = endpoints[observable][label]
                    if current is None or (
                        label == "low" and candidate["value"] < current["value"]
                    ) or (
                        label == "high" and candidate["value"] > current["value"]
                    ):
                        endpoints[observable][label] = candidate

            grid_array = array[:grid_count]
            grid_finite = np.isfinite(grid_array)
            if np.any(grid_finite):
                low = float(np.min(grid_array[grid_finite]))
                high = float(np.max(grid_array[grid_finite]))
                current_low = grid_endpoints[observable]["low"]
                current_high = grid_endpoints[observable]["high"]
                grid_endpoints[observable]["low"] = low if current_low is None else min(current_low, low)
                grid_endpoints[observable]["high"] = high if current_high is None else max(current_high, high)

    # Polish only the global candidates.  The exhaustive grid points remain in
    # the candidate set, so finite-grid containment does not depend on polishing.
    for observable in OBSERVABLES:
        for label, direction in (("low", 1.0), ("high", -1.0)):
            candidate = endpoints[observable][label]
            if candidate is None:
                continue
            removed = tuple(candidate["removed"])
            keep = np.ones(len(records), dtype=bool)
            keep[list(removed)] = False
            retained = records[keep]

            def objective(flat: np.ndarray) -> float:
                batch = np.asarray(flat, dtype=float).reshape(1, q_value, 3)
                value = vectorized_ols(retained, batch)[observable][0]
                return 1e9 if not math.isfinite(float(value)) else direction * float(value)

            result = minimize(
                objective,
                np.asarray(candidate["added"]).reshape(-1),
                method="L-BFGS-B",
                bounds=[(-1.0, 1.0)] * (3 * q_value),
                options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 500},
            )
            if math.isfinite(float(result.fun)):
                polished_value = direction * float(result.fun)
                if (label == "low" and polished_value < candidate["value"]) or (
                    label == "high" and polished_value > candidate["value"]
                ):
                    endpoints[observable][label] = endpoint_record(
                        polished_value,
                        removed,
                        np.asarray(result.x).reshape(q_value, 3),
                        "continuous-polish",
                    )

    containment = {}
    for observable in OBSERVABLES:
        low = endpoints[observable]["low"]
        high = endpoints[observable]["high"]
        grid_low = grid_endpoints[observable]["low"]
        grid_high = grid_endpoints[observable]["high"]
        containment[observable] = bool(
            low is not None
            and high is not None
            and grid_low is not None
            and grid_high is not None
            and low["value"] <= grid_low + 1e-10
            and high["value"] >= grid_high - 1e-10
        )
    return {
        "q": q_value,
        "removal_subsets": subset_count,
        "continuous_candidates_per_subset": len(batches),
        "exhaustive_grid_batches_per_subset": grid_count,
        "endpoints": endpoints,
        "grid_endpoints": grid_endpoints,
        "grid_containment": containment,
        "all_grid_containment_checks_passed": all(containment.values()),
        "seconds": time.perf_counter() - started,
    }


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    request = urllib.request.Request(url, headers={"User-Agent": "computing-distance-to-instability/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())
    return destination


def concrete_records(cache: Path) -> tuple[np.ndarray, dict[str, object]]:
    archive = download(
        "https://archive.ics.uci.edu/static/public/182/concrete+slump+test.zip",
        cache / "concrete-slump.zip",
    )
    with zipfile.ZipFile(archive) as bundle:
        frame = pd.read_csv(io.BytesIO(bundle.read("slump_test.data")))
    columns = ["Cement", "Water", "SLUMP(cm)"]
    data = frame[columns].apply(pd.to_numeric, errors="coerce").dropna().to_numpy(float)
    lower = data.min(axis=0)
    upper = data.max(axis=0)
    scaled = 2 * (data - lower) / (upper - lower) - 1
    order = np.lexsort((scaled[:, 1], scaled[:, 0]))
    selected_positions = np.linspace(0, len(order) - 1, 10, dtype=int)
    indices = order[selected_positions]
    return scaled[indices], {
        "source": "UCI Concrete Slump Test, doi:10.24432/C5FG7D",
        "archive": str(archive),
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "columns": columns,
        "selection": "ten evenly spaced records after lexicographic predictor sorting; no outcome selection",
        "scaling": "columnwise public min-max scaling to [-1,1] using the complete dataset",
    }


def ols_datasets(cache: Path) -> list[dict[str, object]]:
    rng = np.random.default_rng(SEED + 1000)
    x1 = np.linspace(-0.9, 0.9, 8)
    x2 = np.asarray([-0.7, 0.4, -0.1, 0.8, -0.5, 0.2, 0.9, -0.3])
    y = np.clip(0.65 * x1 - 0.45 * x2 + rng.normal(0, 0.18, 8), -1, 1)
    regular = np.column_stack([x1, x2, y])

    near_x1 = np.linspace(-0.85, 0.85, 8)
    near_x2 = np.clip(0.92 * near_x1 + np.asarray([-.03, .02, -.01, .04, -.02, .01, -.04, .03]), -1, 1)
    near_y = np.clip(0.7 * near_x1 - 0.25 * near_x2 + rng.normal(0, 0.12, 8), -1, 1)
    near = np.column_stack([near_x1, near_x2, near_y])

    line_x1 = np.asarray([-0.9, -0.6, -0.3, 0.0, 0.3, 0.6])
    line_x2 = np.asarray([-0.35, -0.20, -0.05, 0.10, 0.25, 0.40])
    line_y = np.clip(0.55 * line_x1 - 0.3 * line_x2 + rng.normal(0, 0.1, 6), -1, 1)
    off = np.asarray([[0.8, -0.7, 0.9], [-0.8, 0.75, -0.85]])
    collinear = np.vstack([np.column_stack([line_x1, line_x2, line_y]), off])

    concrete, provenance = concrete_records(cache)
    return [
        {"id": "regular", "label": "regular synthetic design", "records": regular, "radii": [1, 2], "synthetic": True},
        {"id": "near_collinear", "label": "near-collinear synthetic design", "records": near, "radii": [1, 2], "synthetic": True},
        {"id": "rank_loss_at_two", "label": "rank loss reachable at radius two", "records": collinear, "radii": [1, 2], "synthetic": True},
        {"id": "concrete", "label": "UCI concrete slump", "records": concrete, "radii": [1], "synthetic": False, "provenance": provenance},
    ]


def run_ols_suite(cache: Path, quick: bool) -> dict[str, object]:
    datasets = []
    for dataset_index, specification in enumerate(ols_datasets(cache)):
        if quick and dataset_index > 1:
            continue
        records = np.asarray(specification["records"], dtype=float)
        base = ols_statistics(records)
        degeneracy = ols_degeneracy(records)
        rows = []
        dti = None
        base_decision = bool(base.get("p_f") is not None and float(base["p_f"]) <= ALPHA)
        for q_value in specification["radii"]:
            if quick and q_value > 1:
                continue
            row = optimize_ols_radius(
                records,
                q_value,
                SEED + 10000 * dataset_index + q_value,
                quick,
            )
            rank_loss_reachable = q_value >= int(degeneracy["rank_loss_radius"])
            response_degenerate_reachable = q_value >= int(degeneracy["constant_response_radius"])
            row["rank_loss_reachable"] = rank_loss_reachable
            row["constant_response_reachable"] = response_degenerate_reachable
            row["singular_witness"] = singular_witness(
                records, q_value, list(degeneracy["collinear_indices"])
            )
            p_low = row["endpoints"]["p_f"]["low"]
            p_high = row["endpoints"]["p_f"]["high"]
            decision_flip = bool(
                rank_loss_reachable
                or response_degenerate_reachable
                or (
                    p_low is not None
                    and p_high is not None
                    and ((base_decision and p_high["value"] > ALPHA) or ((not base_decision) and p_low["value"] <= ALPHA))
                )
            )
            row["decision_flip_or_undefined_reachable"] = decision_flip
            if dti is None and decision_flip:
                dti = q_value
            rows.append(row)
        datasets.append(
            {
                "id": specification["id"],
                "label": specification["label"],
                "synthetic": specification["synthetic"],
                "provenance": specification.get("provenance"),
                "n": len(records),
                **({"records": records} if specification["synthetic"] else {}),
                "base": base,
                "degeneracy": degeneracy,
                "joint_significance_decision": base_decision,
                "decision_change_radius_in_executed_window": dti,
                "rows": rows,
            }
        )
    rows = [row for dataset in datasets for row in dataset["rows"]]
    containment = [
        passed
        for row in rows
        for passed in row["grid_containment"].values()
    ]
    return {
        "status": (
            "exhaustive removal and finite-grid addition; deterministic Sobol plus local "
            "polishing for the continuous box; continuous endpoints are numerical"
        ),
        "summary": {
            "datasets": len(datasets),
            "real_datasets": sum(not dataset["synthetic"] for dataset in datasets),
            "radius_cases": len(rows),
            "exhaustive_grid_endpoint_checks": len(containment),
            "grid_containment_checks_passed": sum(containment),
            "rank_loss_witnesses": sum(row["singular_witness"] is not None for row in rows),
            "total_seconds": float(sum(row["seconds"] for row in rows)),
        },
        "datasets": datasets,
    }


def parse_fraction(text: str) -> float:
    return float(Fraction(text))


def plot_results(results: dict[str, object], output: Path) -> None:
    global_cases = results["global_certificate"]["cases"]
    ols = results["ols"]["datasets"]
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.7))

    actual = np.asarray([case["actual_maximum_float"] for case in global_cases])
    outer = np.asarray([case["convex_maximum_float"] for case in global_cases])
    radii = np.asarray([case["q"] for case in global_cases])
    scatter = axes[0, 0].scatter(actual, outer, c=radii, cmap="viridis", s=28, alpha=0.8)
    limit = max(float(np.max(actual)), float(np.max(outer))) * 1.03
    axes[0, 0].plot([0, limit], [0, limit], "--", color="#666666", lw=1)
    axes[0, 0].set_xlabel("exact replacement maximum")
    axes[0, 0].set_ylabel("global convex upper certificate")
    axes[0, 0].set_title("(a) Certified containment")
    fig.colorbar(scatter, ax=axes[0, 0], label="radius q", fraction=0.05)

    q_values = sorted(set(radii.tolist()))
    gap_groups = [[case["upper_gap_float"] for case in global_cases if case["q"] == q_value] for q_value in q_values]
    axes[0, 1].boxplot(gap_groups, showfliers=False)
    axes[0, 1].set_xticks(np.arange(1, len(q_values) + 1), [str(value) for value in q_values])
    for index, group in enumerate(gap_groups, start=1):
        axes[0, 1].scatter(np.full(len(group), index), group, s=12, alpha=0.35, color="#315f97")
    axes[0, 1].set_xlabel("replacement radius q")
    axes[0, 1].set_ylabel("certified upper gap")
    axes[0, 1].set_title("(b) Price of convexification")

    selected = next(dataset for dataset in ols if dataset["id"] == "regular")
    q_axis = [0] + [row["q"] for row in selected["rows"]]
    base_r2 = float(selected["base"]["r2"])
    r2_low = [base_r2] + [row["endpoints"]["r2"]["low"]["value"] for row in selected["rows"]]
    r2_high = [base_r2] + [row["endpoints"]["r2"]["high"]["value"] for row in selected["rows"]]
    p_base = float(selected["base"]["p_f"])
    p_low = [p_base] + [row["endpoints"]["p_f"]["low"]["value"] for row in selected["rows"]]
    p_high = [p_base] + [row["endpoints"]["p_f"]["high"]["value"] for row in selected["rows"]]
    axes[1, 0].fill_between(q_axis, r2_low, r2_high, color="#8fb8de", alpha=0.65, label="$R^2$ range")
    axes[1, 0].plot(q_axis, r2_low, "o-", color="#315f97", lw=1)
    axes[1, 0].plot(q_axis, r2_high, "o-", color="#315f97", lw=1)
    twin = axes[1, 0].twinx()
    twin.fill_between(q_axis, p_low, p_high, color="#fdbf6f", alpha=0.35, label="joint p-value range")
    twin.axhline(ALPHA, color="#d95f02", ls="--", lw=1)
    axes[1, 0].set_xlabel("replacement radius q")
    axes[1, 0].set_ylabel("attainable $R^2$")
    twin.set_ylabel("attainable joint p-value")
    axes[1, 0].set_ylim(0, 1)
    twin.set_ylim(0, 1)
    axes[1, 0].set_xticks(q_axis)
    axes[1, 0].set_title("(c) Two-predictor OLS replacement")

    labels = []
    raw_widths = []
    singular_flags = []
    for dataset in ols:
        for row in dataset["rows"]:
            low = row["endpoints"]["beta1"]["low"]
            high = row["endpoints"]["beta1"]["high"]
            short_label = {
                "regular": "regular",
                "near_collinear": "near-collinear",
                "rank_loss_at_two": "rank-loss",
                "concrete": "concrete",
            }[dataset["id"]]
            labels.append(f"{short_label}\nq={row['q']}")
            raw_widths.append(float(high["value"] - low["value"]) if low and high else math.nan)
            singular_flags.append(bool(row["rank_loss_reachable"]))
    transformed = [math.log10(1 + width) if math.isfinite(width) else 0.0 for width in raw_widths]
    regular_max = max((value for value, singular in zip(transformed, singular_flags) if not singular), default=1.0)
    heights = [regular_max + 0.35 if singular else value for value, singular in zip(transformed, singular_flags)]
    bars = axes[1, 1].bar(
        np.arange(len(heights)),
        heights,
        color=["#d95f02" if singular else "#315f97" for singular in singular_flags],
    )
    for index, (bar, singular) in enumerate(zip(bars, singular_flags)):
        if singular:
            bar.set_hatch("//")
            axes[1, 1].text(index, bar.get_height() - 0.08, r"$\perp$", ha="center", va="top", color="white", fontsize=12)
    axes[1, 1].set_xticks(np.arange(len(labels)), labels, rotation=35, ha="right", fontsize=7.5)
    axes[1, 1].set_ylabel(r"$\log_{10}(1+\text{width}(\beta_1))$")
    axes[1, 1].set_title("(d) Regular and singular regimes")

    for axis in axes.ravel():
        axis.grid(alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_results(cache: Path, quick: bool) -> dict[str, object]:
    started = time.perf_counter()
    global_certificate = run_global_certificate_suite(quick)
    ols = run_ols_suite(cache, quick)
    return {
        "schema_version": 1,
        "seed": SEED,
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
        },
        "guarantees": {
            "global_variance_certificate": "exact rational arithmetic over a continuous interval",
            "ols_rank_radii": "exact finite-sample combinatorial calculation for the declared data",
            "ols_finite_grid": "exhaustive",
            "ols_continuous_endpoints": "deterministic numerical diagnostics",
        },
        "global_certificate": global_certificate,
        "ols": ols,
        "wall_seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/venue-results/global-ols"),
    )
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--postprocess-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "global_certificate_ols.json"
    if args.postprocess_only:
        results = json.loads(result_path.read_text())
    else:
        results = build_results(args.cache, args.quick)
        result_path.write_text(json.dumps(results, indent=2, default=json_default, allow_nan=False) + "\n")
    plot_results(results, args.output / "global_certificate_ols")
    print(
        json.dumps(
            {
                "wall_seconds": results["wall_seconds"],
                "global_certificate": results["global_certificate"]["summary"],
                "ols": results["ols"]["summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
