"""Exact fixed-cardinality deletion profiles for Pearson correlation."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator

import numpy as np
from scipy import stats


def lift(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the five additive raw moments for each observation."""
    return np.column_stack((x, y, x * x, y * y, x * y)).astype(float)


def correlation_from_moments(count: int, moments: np.ndarray) -> np.ndarray:
    """Vectorized Pearson correlations from rows of five raw moments."""
    values = np.atleast_2d(moments)
    sx, sy, sxx, syy, sxy = values.T
    qx = count * sxx - sx * sx
    qy = count * syy - sy * sy
    qxy = count * sxy - sx * sy
    denominator = np.sqrt(np.maximum(qx * qy, 0.0))
    output = np.full(values.shape[0], np.nan)
    valid = (qx > 0.0) & (qy > 0.0)
    output[valid] = np.clip(qxy[valid] / denominator[valid], -1.0, 1.0)
    return output


def p_value(correlation: float | np.ndarray, count: int) -> float | np.ndarray:
    """Classical two-sided t-test p-value for Pearson correlation."""
    value = np.asarray(correlation, dtype=float)
    clipped = np.minimum(np.abs(value), np.nextafter(1.0, 0.0))
    statistic = clipped * np.sqrt((count - 2) / np.maximum(1.0 - clipped**2, 1e-300))
    result = 2.0 * stats.t.sf(statistic, count - 2)
    return float(result) if result.ndim == 0 else result


def critical_correlation(count: int, alpha: float) -> float:
    quantile = stats.t.ppf(1.0 - alpha / 2.0, count - 2)
    return float(quantile / math.sqrt(quantile * quantile + count - 2))


def combination_chunks(n: int, q: int, chunk_size: int) -> Iterator[np.ndarray]:
    combinations = itertools.combinations(range(n), q)
    while True:
        chunk = list(itertools.islice(combinations, chunk_size))
        if not chunk:
            return
        yield np.asarray(chunk, dtype=np.int32)


def exact_deletion_profile(
    x: np.ndarray,
    y: np.ndarray,
    max_k: int,
    *,
    alpha: float = 0.05,
    chunk_size: int = 100_000,
    track_indices: bool = True,
) -> dict[str, object]:
    """Enumerate every subset of each size through ``max_k``.

    The returned layers describe exactly-q deletions. ``dti`` is the first
    layer containing a significance decision different from the original.
    Retained samples of size below three or with zero coordinate variance
    receive the total-oracle label ``u``, which differs from either binary
    significance label.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("x and y must be same-length one-dimensional arrays")
    if len(x) < 3:
        raise ValueError("the starting dataset must contain at least three observations")
    if max_k < 0 or max_k > len(x):
        raise ValueError("max_k must lie between zero and the sample size")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("x and y must be finite")

    lifted = lift(x, y)
    total = lifted.sum(axis=0)
    base_r = float(correlation_from_moments(len(x), total)[0])
    if not math.isfinite(base_r):
        raise ValueError("the starting dataset must have positive coordinate variances")
    base_p = float(p_value(base_r, len(x)))
    base_significant = base_p <= alpha
    dti: int | None = None
    layers: list[dict[str, object]] = []

    for q in range(max_k + 1):
        retained_count = len(x) - q
        minimum = math.inf
        maximum = -math.inf
        minimum_abs = math.inf
        maximum_abs = -math.inf
        argminimum: tuple[int, ...] | None = None
        argmaximum: tuple[int, ...] | None = None
        argminimum_abs: tuple[int, ...] | None = None
        argmaximum_abs: tuple[int, ...] | None = None
        any_significant = False
        any_nonsignificant = False
        any_undefined = False
        evaluated = 0

        if q == 0:
            batches = [np.empty((1, 0), dtype=np.int32)]
        else:
            batches = combination_chunks(len(x), q, chunk_size)

        for indices in batches:
            if q == 0:
                removed = np.zeros((1, 5), dtype=float)
            else:
                removed = lifted[indices].sum(axis=1)
            correlations = correlation_from_moments(retained_count, total - removed)
            finite = np.isfinite(correlations) & (retained_count >= 3)
            any_undefined |= bool((~finite).any())
            correlations = correlations[finite]
            if correlations.size == 0:
                continue
            finite_indices = indices[finite]
            evaluated += int(correlations.size)
            absolute = np.abs(correlations)
            significant = absolute >= critical_correlation(retained_count, alpha)
            any_significant |= bool(significant.any())
            any_nonsignificant |= bool((~significant).any())

            positions = (
                int(np.argmin(correlations)),
                int(np.argmax(correlations)),
                int(np.argmin(absolute)),
                int(np.argmax(absolute)),
            )
            candidates = tuple(float(correlations[position]) for position in positions)
            candidate_indices = tuple(
                tuple(int(i) for i in finite_indices[position]) for position in positions
            )
            if candidates[0] < minimum:
                minimum, argminimum = candidates[0], candidate_indices[0]
            if candidates[1] > maximum:
                maximum, argmaximum = candidates[1], candidate_indices[1]
            if abs(candidates[2]) < minimum_abs:
                minimum_abs, argminimum_abs = abs(candidates[2]), candidate_indices[2]
            if abs(candidates[3]) > maximum_abs:
                maximum_abs, argmaximum_abs = abs(candidates[3]), candidate_indices[3]

        layer: dict[str, object] = {
            "q": q,
            "retained_count": retained_count,
            "subset_count": math.comb(len(x), q),
            "defined_count": evaluated,
            "minimum_r": minimum if evaluated else None,
            "maximum_r": maximum if evaluated else None,
            "minimum_abs_r": minimum_abs if evaluated else None,
            "maximum_abs_r": maximum_abs if evaluated else None,
            "critical_abs_r": (
                critical_correlation(retained_count, alpha)
                if retained_count >= 3
                else None
            ),
            "any_significant": any_significant,
            "any_nonsignificant": any_nonsignificant,
        }
        if track_indices:
            layer["argminimum"] = argminimum
            layer["argmaximum"] = argmaximum
            layer["argminimum_abs"] = argminimum_abs
            layer["argmaximum_abs"] = argmaximum_abs
        layers.append(layer)

        decision_can_flip = any_undefined or (
            any_nonsignificant if base_significant else any_significant
        )
        if dti is None and decision_can_flip:
            dti = q

    return {
        "n": len(x),
        "alpha": alpha,
        "base_r": base_r,
        "base_p": base_p,
        "base_significant": base_significant,
        "dti": dti,
        "dti_censored_above": max_k if dti is None else None,
        "layers": layers,
    }
