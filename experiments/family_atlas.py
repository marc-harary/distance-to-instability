#!/usr/bin/env python3
"""Broad empirical atlas for the master additive-summary theory.

The experiment has four components:

1. exhaustive-search deletion reversal-radius phase diagrams for six additive-summary test families;
2. repeated-sampling calibration, power, and stability distributions;
3. real-data boundary-stress profiles for ANOVA, multivariate regression,
   and two-sample Hotelling T^2; and
4. privacy-frontier and compact-domain diagnostics.

Every deletion profile is computed by exhaustive fixed-cardinality subset
enumeration.  The compactness panel uses exact scalar formulas and explicit
feasible PCC batches; it is a constructive diagnostic, not an endpoint claim.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import math
import os
import platform
import time
import zipfile
from functools import lru_cache
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from plot_style import METHOD_STYLES, apply_paper_style


SEED = 20261116
ALPHA = 0.05
MAX_Q = 4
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


Evaluator = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]


def exact_profile(
    features: np.ndarray,
    evaluator: Evaluator,
    max_q: int = MAX_Q,
    *,
    keep_witness: bool = False,
) -> dict[str, object]:
    """Enumerate every deletion subset and return the exact decision profile."""
    features = np.asarray(features, dtype=np.float64)
    n = len(features)
    total = features.sum(axis=0)
    base_stat, base_p, base_valid = evaluator(total[None, :])
    if not bool(base_valid[0]):
        raise ValueError("base dataset has an undefined statistic")
    base_decision = bool(base_p[0] <= ALPHA)
    dti: int | None = None
    first_witness: list[int] | None = None
    layers = []
    for q in range(max_q + 1):
        combinations = combination_matrix(n, q)
        if q == 0:
            removed = np.zeros((1, features.shape[1]), dtype=np.float64)
        else:
            removed = features[combinations].sum(axis=1)
        statistic, pvalue, valid = evaluator(total[None, :] - removed)
        decision = pvalue <= ALPHA
        flips = (~valid) | (decision != base_decision)
        if dti is None and np.any(flips):
            dti = q
            if keep_witness:
                first_witness = combinations[np.flatnonzero(flips)[0]].astype(int).tolist()
        finite_stat = statistic[np.isfinite(statistic)]
        finite_p = pvalue[np.isfinite(pvalue)]
        layers.append(
            {
                "q": q,
                "subsets": int(len(combinations)),
                "minimum_statistic": float(np.min(finite_stat)),
                "maximum_statistic": float(np.max(finite_stat)),
                "minimum_pvalue": float(np.min(finite_p)),
                "maximum_pvalue": float(np.max(finite_p)),
                "undefined_fraction": float(np.mean(~valid)),
                "flip_fraction": float(np.mean(flips)),
            }
        )
    return {
        "n": n,
        "base_statistic": float(base_stat[0]),
        "base_pvalue": float(base_p[0]),
        "base_decision": base_decision,
        "dti": dti,
        "censored_above": None if dti is not None else max_q,
        "first_witness": first_witness,
        "layers": layers,
    }


def scalar_features(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    return np.column_stack([np.ones(len(y)), y, y * y])


def t_evaluator(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, sy, syy = states.T
    with np.errstate(divide="ignore", invalid="ignore"):
        centered = syy - sy * sy / n
        variance = centered / (n - 1)
        statistic = (sy / n) / np.sqrt(variance / n)
        pvalue = 2 * stats.t.sf(np.abs(statistic), n - 1)
    valid = (n >= 3) & (variance > 0) & np.isfinite(statistic)
    return statistic, pvalue, valid


def variance_evaluator(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, sy, syy = states.T
    with np.errstate(divide="ignore", invalid="ignore"):
        statistic = syy - sy * sy / n
        df = n - 1
        lower = stats.chi2.cdf(statistic, df)
        upper = stats.chi2.sf(statistic, df)
        pvalue = np.minimum(1.0, 2 * np.minimum(lower, upper))
    valid = (n >= 3) & (statistic > 0) & np.isfinite(pvalue)
    return statistic, pvalue, valid


def table_features(group: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    group = np.asarray(group, dtype=int)
    outcome = np.asarray(outcome, dtype=int)
    cell = 2 * group + outcome
    return np.eye(4, dtype=float)[cell]


def proportion_evaluator(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a, b, c, d = states.T
    n0, n1 = a + b, c + d
    n = n0 + n1
    with np.errstate(divide="ignore", invalid="ignore"):
        p0, p1 = b / n0, d / n1
        pooled = (b + d) / n
        se = np.sqrt(pooled * (1 - pooled) * (1 / n0 + 1 / n1))
        statistic = (p1 - p0) / se
        pvalue = 2 * stats.norm.sf(np.abs(statistic))
    valid = (n0 > 0) & (n1 > 0) & np.isfinite(statistic)
    return statistic, pvalue, valid


def grouped_scalar_features(group: np.ndarray, y: np.ndarray, groups: int = 3) -> np.ndarray:
    group = np.asarray(group, dtype=int)
    y = np.asarray(y, dtype=float)
    output = np.zeros((len(y), 3 * groups), dtype=float)
    rows = np.arange(len(y))
    output[rows, 3 * group] = 1
    output[rows, 3 * group + 1] = y
    output[rows, 3 * group + 2] = y * y
    return output


def anova_evaluator(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blocks = states.reshape(-1, 3, 3)
    counts, sums, sums2 = blocks[:, :, 0], blocks[:, :, 1], blocks[:, :, 2]
    n = counts.sum(axis=1)
    total = sums.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        within = np.sum(sums2 - sums * sums / counts, axis=1)
        between = np.sum(sums * sums / counts, axis=1) - total * total / n
        statistic = (between / 2) / (within / (n - 3))
        pvalue = stats.f.sf(statistic, 2, n - 3)
    valid = np.all(counts > 0, axis=1) & (within > 0) & np.isfinite(statistic)
    return statistic, pvalue, valid


def pcc_features(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    return np.column_stack([np.ones(len(x)), x, y, x * x, y * y, x * y])


def correlation_evaluator(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, sx, sy, sxx, syy, sxy = states.T
    with np.errstate(divide="ignore", invalid="ignore"):
        vx = sxx - sx * sx / n
        vy = syy - sy * sy / n
        cov = sxy - sx * sy / n
        correlation = cov / np.sqrt(vx * vy)
        correlation = np.clip(correlation, -1, 1)
        statistic = correlation * np.sqrt((n - 2) / np.maximum(1e-15, 1 - correlation**2))
        pvalue = 2 * stats.t.sf(np.abs(statistic), n - 2)
    valid = (n >= 3) & (vx > 0) & (vy > 0) & np.isfinite(statistic)
    return statistic, pvalue, valid


def grouped_vector_features(group: np.ndarray, values: np.ndarray) -> np.ndarray:
    group = np.asarray(group, dtype=int)
    values = np.asarray(values, dtype=float)
    output = np.zeros((len(values), 12), dtype=float)
    for index, (g, (x, y)) in enumerate(zip(group, values)):
        offset = 6 * g
        output[index, offset : offset + 6] = (1, x, y, x * x, y * y, x * y)
    return output


def hotelling_evaluator(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    blocks = states.reshape(-1, 2, 6)
    n0, n1 = blocks[:, 0, 0], blocks[:, 1, 0]
    n = n0 + n1
    means_x = blocks[:, :, 1] / blocks[:, :, 0]
    means_y = blocks[:, :, 2] / blocks[:, :, 0]
    scatter_xx = blocks[:, :, 3] - blocks[:, :, 1] ** 2 / blocks[:, :, 0]
    scatter_yy = blocks[:, :, 4] - blocks[:, :, 2] ** 2 / blocks[:, :, 0]
    scatter_xy = blocks[:, :, 5] - blocks[:, :, 1] * blocks[:, :, 2] / blocks[:, :, 0]
    pooled_xx = scatter_xx.sum(axis=1) / (n - 2)
    pooled_yy = scatter_yy.sum(axis=1) / (n - 2)
    pooled_xy = scatter_xy.sum(axis=1) / (n - 2)
    det = pooled_xx * pooled_yy - pooled_xy * pooled_xy
    dx = means_x[:, 1] - means_x[:, 0]
    dy = means_y[:, 1] - means_y[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        quadratic = (pooled_yy * dx * dx - 2 * pooled_xy * dx * dy + pooled_xx * dy * dy) / det
        t2 = (n0 * n1 / n) * quadratic
        statistic = ((n - 3) / (2 * (n - 2))) * t2
        pvalue = stats.f.sf(statistic, 2, n - 3)
    valid = (n0 >= 3) & (n1 >= 3) & (det > 1e-12) & np.isfinite(statistic)
    return statistic, pvalue, valid


def regression_features(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x1, x2 = x[:, 0], x[:, 1]
    return np.column_stack(
        [
            np.ones(len(y)),
            x1,
            x2,
            y,
            x1 * x1,
            x2 * x2,
            x1 * x2,
            x1 * y,
            x2 * y,
            y * y,
        ]
    )


def regression_evaluator(states: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, sx1, sx2, sy, sx11, sx22, sx12, sx1y, sx2y, syy = states.T
    matrices = np.empty((len(states), 3, 3), dtype=float)
    matrices[:, 0, :] = np.column_stack([n, sx1, sx2])
    matrices[:, 1, :] = np.column_stack([sx1, sx11, sx12])
    matrices[:, 2, :] = np.column_stack([sx2, sx12, sx22])
    targets = np.column_stack([sy, sx1y, sx2y])
    determinant = np.linalg.det(matrices)
    valid = (n >= 6) & (np.abs(determinant) > 1e-10)
    beta = np.full_like(targets, np.nan)
    beta[valid] = np.linalg.solve(matrices[valid], targets[valid])
    with np.errstate(divide="ignore", invalid="ignore"):
        sst = syy - sy * sy / n
        sse = syy - np.sum(beta * targets, axis=1)
        ssr = np.maximum(0, sst - sse)
        statistic = (ssr / 2) / (sse / (n - 3))
        pvalue = stats.f.sf(statistic, 2, n - 3)
    valid &= (sse > 1e-12) & np.isfinite(statistic)
    return statistic, pvalue, valid


FAMILY_SPECS: dict[str, dict[str, object]] = {
    "mean_t": {"label": "One-sample t", "effects": [0, 0.2, 0.4, 0.6, 0.8]},
    "variance": {"label": "Variance test", "effects": [0, 0.1, 0.2, 0.35, 0.5]},
    "proportion": {"label": "Two proportions", "effects": [0, 0.04, 0.08, 0.12, 0.16]},
    "anova": {"label": "Three-group ANOVA", "effects": [0, 0.2, 0.4, 0.6, 0.8]},
    "correlation": {"label": "Correlation / slope", "effects": [0, 0.15, 0.3, 0.45, 0.6]},
    "hotelling": {"label": "Hotelling T2", "effects": [0, 0.2, 0.4, 0.6, 0.8]},
}


def rounded(values: np.ndarray, bound: float = 4.0) -> np.ndarray:
    return np.clip(np.round(values * 4) / 4, -bound, bound)


def synthetic_family(
    family: str, n: int, effect: float, seed: int
) -> tuple[np.ndarray, Evaluator]:
    rng = np.random.default_rng(seed)
    if family == "mean_t":
        y = rounded(rng.normal(size=n) + effect)
        return scalar_features(y), t_evaluator
    if family == "variance":
        y = rounded(rng.normal(size=n) * (1 + effect))
        return scalar_features(y), variance_evaluator
    if family == "proportion":
        group = np.arange(n) % 2
        uniforms = rng.uniform(size=n)
        probability = np.where(group == 0, 0.25, 0.25 + effect)
        outcome = (uniforms < probability).astype(int)
        return table_features(group, outcome), proportion_evaluator
    if family == "anova":
        group = np.arange(n) % 3
        direction = np.asarray([-1.0, 0.0, 1.0])
        y = rounded(rng.normal(size=n) + effect * direction[group])
        return grouped_scalar_features(group, y), anova_evaluator
    if family == "correlation":
        x = rng.normal(size=n)
        noise = rng.normal(size=n)
        y = effect * x + math.sqrt(max(0, 1 - effect * effect)) * noise
        return pcc_features(rounded(x), rounded(y)), correlation_evaluator
    if family == "hotelling":
        group = np.arange(n) % 2
        values = rng.normal(size=(n, 2))
        values[group == 1] += np.asarray([effect, effect / 2])
        return grouped_vector_features(group, rounded(values)), hotelling_evaluator
    raise KeyError(family)


def synthetic_experiment() -> dict[str, object]:
    n_grid = [24, 32, 48, 64]
    deterministic = []
    simulations = []
    for family_index, (family, spec) in enumerate(FAMILY_SPECS.items()):
        effects = list(spec["effects"])
        for n_index, n in enumerate(n_grid):
            base_seed = SEED + 100_000 * family_index + 1_000 * n_index
            for effect_index, effect in enumerate(effects):
                features, evaluator = synthetic_family(family, n, float(effect), base_seed)
                profile = exact_profile(features, evaluator)
                deterministic.append(
                    {"family": family, "n": n, "effect": effect, "profile": profile}
                )
        chosen_effects = [effects[0], effects[len(effects) // 2], effects[-1]]
        for effect_index, effect in enumerate(chosen_effects):
            for replicate in range(40):
                seed = SEED + 900_000 + 100_000 * family_index + 1_000 * effect_index + replicate
                features, evaluator = synthetic_family(family, 32, float(effect), seed)
                profile = exact_profile(features, evaluator)
                simulations.append(
                    {
                        "family": family,
                        "effect": effect,
                        "replicate": replicate,
                        "base_pvalue": profile["base_pvalue"],
                        "base_decision": profile["base_decision"],
                        "dti": profile["dti"],
                        "censored_above": profile["censored_above"],
                    }
                )
    return {
        "n_grid": n_grid,
        "max_q": MAX_Q,
        "rounding_grid": 0.25,
        "deterministic": deterministic,
        "simulations": simulations,
    }


def read_penguins(cache: Path) -> pd.DataFrame:
    return pd.read_csv(cache / "penguins.csv").dropna(subset=["species", "body_mass_g"])


def read_concrete(cache: Path) -> pd.DataFrame:
    with zipfile.ZipFile(cache / "concrete-slump.zip") as bundle:
        return pd.read_csv(io.BytesIO(bundle.read("slump_test.data")))


def read_nhanes(cache: Path) -> pd.DataFrame:
    body = pd.read_sas(cache / "BMX_J.XPT", format="xport")[["SEQN", "BMXBMI"]]
    bp = pd.read_sas(cache / "BPX_J.XPT", format="xport")
    columns = [column for column in ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4") if column in bp]
    bp = bp[["SEQN", *columns]].copy()
    bp["mean_systolic"] = bp[columns].mean(axis=1)
    demo = pd.read_sas(cache / "DEMO_J.XPT", format="xport")[["SEQN", "RIDAGEYR", "RIAGENDR"]]
    frame = body.merge(bp[["SEQN", "mean_systolic"]], on="SEQN").merge(demo, on="SEQN")
    return frame[frame["RIDAGEYR"] >= 20].dropna(subset=["BMXBMI", "mean_systolic", "RIAGENDR"])


def boundary_sample(
    features: np.ndarray,
    evaluator: Evaluator,
    candidate_indices: list[np.ndarray],
) -> tuple[np.ndarray, int, float]:
    distances = []
    for indices in candidate_indices:
        _, pvalue, valid = evaluator(features[indices].sum(axis=0, keepdims=True))
        distances.append(abs(float(pvalue[0]) - ALPHA) if valid[0] else math.inf)
    selected = int(np.argmin(distances))
    return candidate_indices[selected], selected, distances[selected]


def balanced_candidates(
    groups: np.ndarray, per_group: int, rng: np.random.Generator, count: int
) -> list[np.ndarray]:
    labels = np.unique(groups)
    by_group = {label: np.flatnonzero(groups == label) for label in labels}
    output = []
    for _ in range(count):
        indices = np.concatenate(
            [rng.choice(by_group[label], size=per_group, replace=False) for label in labels]
        )
        output.append(np.sort(indices))
    return output


def real_data_experiment(cache: Path) -> dict[str, object]:
    rng = np.random.default_rng(SEED + 7_000_000)
    cases = []

    penguins = read_penguins(cache)
    penguin_group = pd.Categorical(penguins["species"]).codes
    penguin_y = rounded((penguins["body_mass_g"].to_numpy() - penguins["body_mass_g"].mean()) / penguins["body_mass_g"].std())
    features = grouped_scalar_features(penguin_group, penguin_y)
    candidates = balanced_candidates(penguin_group, 16, rng, 100)
    indices, rank, distance = boundary_sample(features, anova_evaluator, candidates)
    cases.append(
        {
            "key": "penguins_anova",
            "label": "Penguins: body mass by species",
            "test": "three-group ANOVA",
            "source": "Palmer Penguins",
            "selection": "closest-to-alpha among 100 seeded balanced samples",
            "selected_candidate": rank,
            "selection_distance": distance,
            "profile": exact_profile(features[indices], anova_evaluator),
        }
    )

    concrete = read_concrete(cache).dropna(subset=["Cement", "Water", "SLUMP(cm)"])
    x = concrete[["Cement", "Water"]].to_numpy(float)
    y = concrete["SLUMP(cm)"].to_numpy(float)
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    y = (y - y.mean()) / y.std()
    features = regression_features(x, y)
    candidates = [np.sort(rng.choice(len(features), size=48, replace=False)) for _ in range(100)]
    indices, rank, distance = boundary_sample(features, regression_evaluator, candidates)
    cases.append(
        {
            "key": "concrete_regression",
            "label": "Concrete: two-predictor slump model",
            "test": "overall OLS F test",
            "source": "UCI Concrete Slump Test",
            "selection": "closest-to-alpha among 100 seeded samples",
            "selected_candidate": rank,
            "selection_distance": distance,
            "profile": exact_profile(features[indices], regression_evaluator),
        }
    )

    nhanes = read_nhanes(cache)
    group = (nhanes["RIAGENDR"].to_numpy(int) == 2).astype(int)
    values = nhanes[["BMXBMI", "mean_systolic"]].to_numpy(float)
    values = (values - values.mean(axis=0)) / values.std(axis=0)
    features = grouped_vector_features(group, values)
    candidates = balanced_candidates(group, 24, rng, 100)
    indices, rank, distance = boundary_sample(features, hotelling_evaluator, candidates)
    cases.append(
        {
            "key": "nhanes_hotelling",
            "label": "NHANES: BMI and systolic BP by sex",
            "test": "two-sample Hotelling T2",
            "source": "NHANES 2017--2018 public-use files",
            "interpretation_warning": "descriptive sex-group comparison, not a causal model",
            "selection": "closest-to-alpha among 100 seeded balanced samples",
            "selected_candidate": rank,
            "selection_distance": distance,
            "profile": exact_profile(features[indices], hotelling_evaluator),
        }
    )
    return {"candidate_samples_per_case": 100, "cases": cases}


def laplace_cdf(x: float, scale: float) -> float:
    if x < 0:
        return 0.5 * math.exp(x / scale)
    return 1 - 0.5 * math.exp(-x / scale)


def optimal_selective_probability(rho: int, epsilon: float, delta: float) -> float:
    q = delta
    a = math.exp(epsilon)
    for _ in range(1, rho):
        q = min(1.0, a * q + delta, 1 - (1 - q - delta) / a)
    return q


def ptr_probability(rho: int, epsilon: float, delta: float) -> float:
    threshold = 1 + math.log(1 / (2 * delta)) / epsilon
    return 1 - laplace_cdf(threshold - rho, 1 / epsilon)


def privacy_experiment(synthetic: dict[str, object]) -> dict[str, object]:
    simulations = pd.DataFrame(synthetic["simulations"])
    epsilon_grid = np.linspace(0.1, 4.0, 40)
    delta = 1e-3
    rows = []
    for family in FAMILY_SPECS:
        radii = simulations.loc[
            (simulations["family"] == family) & simulations["dti"].notna(), "dti"
        ].astype(int)
        for epsilon in epsilon_grid:
            optimal = [optimal_selective_probability(rho, float(epsilon), delta) for rho in radii]
            ptr = [ptr_probability(rho, float(epsilon), delta) for rho in radii]
            inverse = [1 / (1 + math.exp(-float(epsilon) * rho / 2)) for rho in radii]
            rows.append(
                {
                    "family": family,
                    "epsilon": float(epsilon),
                    "delta": delta,
                    "finite_profiles": int(len(radii)),
                    "mean_optimal_selective_release": float(np.mean(optimal)),
                    "mean_ptr_release": float(np.mean(ptr)),
                    "mean_inverse_sensitivity_correct": float(np.mean(inverse)),
                    "randomized_response_correct": float(math.exp(epsilon) / (1 + math.exp(epsilon))),
                }
            )
    return {"delta": delta, "rows": rows}


def correlation(values: np.ndarray) -> float:
    return float(np.corrcoef(values[:, 0], values[:, 1])[0, 1])


def compactness_experiment() -> dict[str, object]:
    rng = np.random.default_rng(SEED + 8_000_000)
    base_y = np.clip(rng.normal(0.1, 0.35, size=24), -0.8, 0.8)
    base_xy = np.clip(rng.multivariate_normal([0, 0], [[0.16, 0.06], [0.06, 0.16]], size=24), -0.8, 0.8)
    q = 4
    limits = [1, 2, 4, 8, 16, 32]
    rows = []
    n = len(base_y)
    mean = float(base_y.mean())
    centered = float(np.sum((base_y - mean) ** 2))
    total = float(base_y.sum())
    for limit in limits:
        mean_min = (total - q * limit) / (n + q)
        mean_max = (total + q * limit) / (n + q)
        variance_candidates = []
        for upper_count in range(q + 1):
            batch_mean = (upper_count * limit + (q - upper_count) * (-limit)) / q
            batch_ss = upper_count * (limit - batch_mean) ** 2 + (q - upper_count) * (-limit - batch_mean) ** 2
            merged = centered + batch_ss + (n * q / (n + q)) * (batch_mean - mean) ** 2
            variance_candidates.append(merged / (n + q - 1))
        positive = np.vstack([base_xy, np.tile([limit, limit], (q, 1))])
        negative = np.vstack([base_xy, np.tile([limit, -limit], (q, 1))])
        rows.append(
            {
                "limit": limit,
                "mean_min": mean_min,
                "mean_max": mean_max,
                "variance_max": float(max(variance_candidates)),
                "pcc_positive_witness": correlation(positive),
                "pcc_negative_witness": correlation(negative),
            }
        )
    return {
        "base_n": n,
        "added_batch": q,
        "base_mean": mean,
        "base_variance": float(np.var(base_y, ddof=1)),
        "base_pcc": correlation(base_xy),
        "rows": rows,
        "pcc_scope": "constructive feasible batches, not optimized endpoints",
    }


def plot_phase_diagrams(synthetic: dict[str, object], output: Path) -> None:
    frame = pd.DataFrame(
        [
            {
                "family": row["family"],
                "n": row["n"],
                "effect": row["effect"],
                "dti": row["profile"]["dti"],
                "decision": row["profile"]["base_decision"],
            }
            for row in synthetic["deterministic"]
        ]
    )
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.4))
    for axis, (family, spec) in zip(axes.ravel(), FAMILY_SPECS.items()):
        subset = frame[frame["family"] == family]
        effects = list(spec["effects"])
        sizes = synthetic["n_grid"]
        values = np.full((len(sizes), len(effects)), MAX_Q + 1, dtype=float)
        decisions = np.zeros_like(values, dtype=bool)
        for i, n in enumerate(sizes):
            for j, effect in enumerate(effects):
                row = subset[(subset["n"] == n) & np.isclose(subset["effect"], effect)].iloc[0]
                values[i, j] = MAX_Q + 1 if pd.isna(row["dti"]) else row["dti"]
                decisions[i, j] = bool(row["decision"])
        image = axis.imshow(values, vmin=1, vmax=MAX_Q + 1, cmap="viridis_r", aspect="auto")
        for i in range(len(sizes)):
            for j in range(len(effects)):
                radius = ">{}".format(MAX_Q) if values[i, j] > MAX_Q else str(int(values[i, j]))
                marker = "S" if decisions[i, j] else "N"
                axis.text(j, i, f"{radius}\n{marker}", ha="center", va="center", fontsize=8,
                          color="white" if values[i, j] <= 2 else "black")
        axis.set_xticks(range(len(effects)), [f"{value:g}" for value in effects])
        axis.set_yticks(range(len(sizes)), sizes)
        axis.set_title(str(spec["label"]))
        axis.set_xlabel("signal parameter")
        axis.set_ylabel("sample size")
    fig.suptitle("Stability phase diagrams across additive-summary tests\nS = significant, N = nonsignificant", y=1.01)
    fig.subplots_adjust(left=0.07, right=0.87, bottom=0.09, top=0.88, wspace=0.28, hspace=0.38)
    color_axis = fig.add_axes([0.90, 0.19, 0.018, 0.61])
    colorbar = fig.colorbar(image, cax=color_axis)
    colorbar.set_ticks(range(1, MAX_Q + 2))
    colorbar.set_ticklabels([str(q) for q in range(1, MAX_Q + 1)] + [f">{MAX_Q}"])
    colorbar.set_label("deletion reversal radius")
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_sampling(synthetic: dict[str, object], output: Path) -> None:
    frame = pd.DataFrame(synthetic["simulations"])
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2))
    for axis, (family, spec) in zip(axes.ravel(), FAMILY_SPECS.items()):
        subset = frame[frame["family"] == family]
        grouped = subset.groupby("effect", sort=True)
        effects = []
        rejection = []
        finite_fraction = []
        for effect, group in grouped:
            effects.append(effect)
            rejection.append(group["base_decision"].mean())
            finite_fraction.append(group["dti"].notna().mean())
        x = np.arange(len(effects))
        axis.plot(x, rejection, "o-", label="rejection rate")
        axis.plot(x, finite_fraction, "s--", label=f"DTI <= {MAX_Q}")
        axis.set_xticks(x, [f"{value:g}" for value in effects])
        axis.set_ylim(-0.03, 1.03)
        axis.set_title(str(spec["label"]))
        axis.set_xlabel("signal parameter")
        axis.grid(alpha=0.2)
    axes[0, 0].set_ylabel("fraction of 40 samples")
    axes[1, 0].set_ylabel("fraction of 40 samples")
    axes[0, 2].legend(fontsize=8, loc="center right")
    fig.suptitle("Sampling variation separates ordinary power from adversarial stability", y=1.01)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_real_profiles(real: dict[str, object], output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.5))
    for axis, case in zip(axes, real["cases"]):
        profile = case["profile"]
        layers = profile["layers"]
        q = np.asarray([row["q"] for row in layers])
        pmin = np.asarray([max(row["minimum_pvalue"], 1e-14) for row in layers])
        pmax = np.asarray([max(row["maximum_pvalue"], 1e-14) for row in layers])
        axis.fill_between(q, pmin, pmax, color="#9eb6d8", alpha=0.55)
        axis.plot(q, pmin, "o-", color="#315f97", ms=3)
        axis.plot(q, pmax, "o-", color="#315f97", ms=3)
        axis.axhline(ALPHA, color="#d95f02", ls="--")
        if profile["dti"] is not None:
            axis.axvline(profile["dti"], color="#1b9e77", ls=":")
        axis.set_yscale("log")
        axis.set_ylim(1e-12, 1)
        axis.set_xticks(range(MAX_Q + 1))
        axis.set_title(case["label"])
        axis.set_xlabel("records deleted, q")
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("attainable p-value envelope")
    fig.suptitle(
        "Exhaustively enumerated deletion profiles for three further additive-summary families",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_privacy(privacy: dict[str, object], output: Path) -> None:
    frame = pd.DataFrame(privacy["rows"])
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.2), sharex=True, sharey=True)
    for axis, (family, spec) in zip(axes.ravel(), FAMILY_SPECS.items()):
        rows = frame[frame["family"] == family]
        axis.plot(
            rows["epsilon"],
            rows["mean_optimal_selective_release"],
            label="pointwise radial schedule",
            **METHOD_STYLES["pointwise_schedule"],
        )
        axis.plot(
            rows["epsilon"],
            rows["mean_ptr_release"],
            label="Laplace-style schedule",
            **METHOD_STYLES["laplace_schedule"],
        )
        axis.plot(
            rows["epsilon"],
            rows["mean_inverse_sensitivity_correct"],
            label="inverse sensitivity",
            **METHOD_STYLES["inverse_sensitivity"],
        )
        axis.plot(
            rows["epsilon"],
            rows["randomized_response_correct"],
            label="randomized response",
            **METHOD_STYLES["randomized_response"],
        )
        axis.set_title(f"{spec['label']} (m={int(rows['finite_profiles'].iloc[0])})")
        axis.set_ylim(-0.02, 1.02)
        axis.grid(alpha=0.2)
        axis.set_xlabel("schedule parameter, epsilon")
    axes[0, 0].set_ylabel("mean scheduled release probability")
    axes[1, 0].set_ylabel("mean scheduled release probability")
    axes[0, 2].legend(fontsize=7, loc="lower right")
    fig.suptitle(
        f"Deletion-radius release-schedule diagnostics (delta={privacy['delta']:g})",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_compactness(compactness: dict[str, object], output: Path) -> None:
    frame = pd.DataFrame(compactness["rows"])
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.3))
    axes[0].fill_between(frame["limit"], frame["mean_min"], frame["mean_max"], alpha=0.35, color="#4c78a8")
    axes[0].plot(frame["limit"], frame["mean_min"], "o-", color="#315f97")
    axes[0].plot(frame["limit"], frame["mean_max"], "o-", color="#315f97")
    axes[0].set_title("Mean: exact attainable range")
    axes[0].set_ylabel("endpoint")
    axes[1].plot(frame["limit"], frame["variance_max"], "o-", color="#d95f02")
    axes[1].set_title("Variance: exact upper endpoint")
    axes[1].set_ylabel("sample variance")
    axes[2].plot(frame["limit"], frame["pcc_positive_witness"], "o-", label="concordant batch")
    axes[2].plot(frame["limit"], frame["pcc_negative_witness"], "o-", label="discordant batch")
    axes[2].axhline(1, color="0.5", ls=":")
    axes[2].axhline(-1, color="0.5", ls=":")
    axes[2].set_ylim(-1.05, 1.05)
    axes[2].set_title("PCC: explicit feasible batches")
    axes[2].set_ylabel("attained correlation")
    axes[2].legend(fontsize=8)
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xlabel("public box half-width")
        axis.grid(alpha=0.2)
    fig.suptitle("Without a fixed compact domain, bounded-addition questions degenerate", y=1.03)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/family-atlas"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    synthetic = synthetic_experiment()
    real = real_data_experiment(args.cache)
    privacy = privacy_experiment(synthetic)
    compactness = compactness_experiment()
    payload = {
        "schema_version": 1,
        "seed": SEED,
        "alpha": ALPHA,
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "scope": {
            "deletion_profiles": (
                "exhaustive fixed-cardinality enumeration with numerical "
                "distributional comparisons"
            ),
            "compactness_pcc": "constructive feasible batches, not optimized endpoints",
            "real_selection": "declared boundary-stress samples, not population estimates",
        },
        "synthetic": synthetic,
        "real_data": real,
        "privacy": privacy,
        "compactness": compactness,
        "total_seconds": time.perf_counter() - started,
    }
    (args.output / "family_atlas_results.json").write_text(
        json.dumps(payload, indent=2, default=json_default, allow_nan=False) + "\n"
    )
    plot_phase_diagrams(synthetic, args.output / "family_stability")
    plot_sampling(synthetic, args.output / "family_sampling")
    plot_real_profiles(real, args.output / "real_family_profiles")
    plot_privacy(privacy, args.output / "family_privacy")
    plot_compactness(compactness, args.output / "compactness_stress")
    print(json.dumps({"total_seconds": payload["total_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
