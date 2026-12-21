#!/usr/bin/env python3
"""Cross-application stress test for the reachable-state oracle interface.

The suite deliberately separates the expensive adversarial search from the
bad-set predicates evaluated on its output.  It contains two real-data states
already committed by the public-data experiments (Criteo and HMDA) and three
controlled applications outside ordinary hypothesis testing (portfolio
allocation, sensor alarms, and plurality decisions).  Every profile exhausts
its declared fixed-cardinality deletion window; distributional comparisons are
floating-point evaluations, and no continuous-addition claim is made.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
import time
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from plot_style import apply_paper_style


SEED = 20261118
ALPHA = 0.05
DELTA = 1e-3
apply_paper_style()


APPLICATION_STYLES = {
    "Criteo visit lift": {"marker": "o", "hatch": "///"},
    "HMDA approval audit": {"marker": "s", "hatch": "\\\\\\"},
    "Portfolio allocation": {"marker": "D", "hatch": "xx"},
    "Sensor trend alarm": {"marker": "^", "hatch": ".."},
    "Plurality and runoff": {"marker": "P", "hatch": "++"},
}


def compositions(parts: int, total: int) -> np.ndarray:
    """All weak compositions of ``total`` into ``parts`` cells."""
    if parts == 1:
        return np.asarray([[total]], dtype=np.int64)
    rows: list[tuple[int, ...]] = []

    def visit(prefix: tuple[int, ...], remaining_parts: int, remaining: int) -> None:
        if remaining_parts == 1:
            rows.append((*prefix, remaining))
            return
        for value in range(remaining + 1):
            visit((*prefix, value), remaining_parts - 1, remaining - value)

    visit((), parts, total)
    return np.asarray(rows, dtype=np.int64)


def laplace_cdf(x: float, scale: float) -> float:
    if x < 0:
        return 0.5 * math.exp(x / scale)
    return 1 - 0.5 * math.exp(-x / scale)


def optimal_selective_probability(rho: int, epsilon: float, delta: float) -> float:
    probability = delta
    multiplier = math.exp(epsilon)
    for _ in range(1, rho):
        probability = min(
            1.0,
            multiplier * probability + delta,
            1 - (1 - probability - delta) / multiplier,
        )
    return probability


def ptr_probability(rho: int, epsilon: float, delta: float) -> float:
    threshold = 1 + math.log(1 / (2 * delta)) / epsilon
    return 1 - laplace_cdf(threshold - rho, 1 / epsilon)


def table_metrics(states: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics for [group-0 fail, group-0 success, group-1 fail, group-1 success]."""
    a, b, c, d = np.asarray(states, dtype=float).T
    n0, n1 = a + b, c + d
    with np.errstate(divide="ignore", invalid="ignore"):
        p0, p1 = b / n0, d / n1
        gap = p1 - p0
        pooled = (b + d) / (n0 + n1)
        standard_error = np.sqrt(pooled * (1 - pooled) * (1 / n0 + 1 / n1))
        z = gap / standard_error
        pvalue = 2 * stats.norm.sf(np.abs(z))
        risk_ratio = p1 / p0
        odds_ratio = (d * a) / (c * b)
    return {
        "gap": gap,
        "z": z,
        "pvalue": pvalue,
        "risk_ratio": risk_ratio,
        "odds_ratio": odds_ratio,
        "valid": (n0 > 0) & (n1 > 0) & np.isfinite(z),
    }


Query = tuple[str, str, Callable[[dict[str, np.ndarray]], np.ndarray]]


def weighted_count_profile(
    label: str,
    counts: np.ndarray,
    max_q: int,
    queries: list[Query],
) -> dict[str, object]:
    """Exhaustive profile on a collapsed categorical state, weighted by record subsets."""
    counts = np.asarray(counts, dtype=np.int64)
    n = int(counts.sum())
    base_metrics = table_metrics(counts[None, :])
    base_values = {key: np.asarray(predicate(base_metrics))[0].item() for key, _, predicate in queries}
    answers = {
        key: {
            "key": key,
            "label": query_label,
            "base_output": base_values[key],
            "dti": None,
            "censored_above": max_q,
            "first_witness": None,
            "first_flip_fraction": None,
        }
        for key, query_label, _ in queries
    }
    layers: list[dict[str, object]] = []
    state_evaluations = 0
    started = time.perf_counter()
    for q in range(max_q + 1):
        removals = compositions(4, q)
        removals = removals[np.all(removals <= counts[None, :], axis=1)]
        retained = counts[None, :] - removals
        metrics = table_metrics(retained)
        valid = metrics["valid"]
        state_evaluations += len(retained)
        layer: dict[str, object] = {
            "q": q,
            "reachable_states": int(len(retained)),
            "minimum_gap": float(np.nanmin(metrics["gap"][valid])),
            "maximum_gap": float(np.nanmax(metrics["gap"][valid])),
            "minimum_pvalue": float(np.nanmin(metrics["pvalue"][valid])),
            "maximum_pvalue": float(np.nanmax(metrics["pvalue"][valid])),
        }
        total_subsets = math.comb(n, q)
        for key, _, predicate in queries:
            values = np.asarray(predicate(metrics))
            bad = valid & (values != base_values[key])
            if answers[key]["dti"] is None and np.any(bad):
                bad_removals = removals[bad]
                bad_weight = 0
                for removal in bad_removals:
                    ways = 1
                    for capacity, removed in zip(counts, removal):
                        ways *= math.comb(int(capacity), int(removed))
                    bad_weight += ways
                answers[key].update(
                    {
                        "dti": q,
                        "censored_above": None,
                        "first_witness": bad_removals[0].astype(int).tolist(),
                        "first_flip_fraction": float(bad_weight / total_subsets),
                    }
                )
        layers.append(layer)
    return {
        "label": label,
        "kind": "real categorical state",
        "summary": "four group/outcome cell counts",
        "n": n,
        "max_q": max_q,
        "counts": counts.tolist(),
        "state_evaluations": state_evaluations,
        "profile_seconds": time.perf_counter() - started,
        "queries": list(answers.values()),
        "layers": layers,
    }


def exact_feature_profile(
    label: str,
    kind: str,
    summary: str,
    features: np.ndarray,
    derive: Callable[[np.ndarray], dict[str, np.ndarray]],
    max_q: int,
    queries: list[Query],
) -> dict[str, object]:
    """Enumerate record subsets once and evaluate all declared bad sets."""
    features = np.asarray(features, dtype=float)
    n = len(features)
    total = features.sum(axis=0)
    base_metrics = derive(total[None, :])
    base_values = {key: np.asarray(predicate(base_metrics))[0].item() for key, _, predicate in queries}
    answers = {
        key: {
            "key": key,
            "label": query_label,
            "base_output": base_values[key],
            "dti": None,
            "censored_above": max_q,
            "first_witness": None,
            "first_flip_fraction": None,
        }
        for key, query_label, _ in queries
    }
    state_evaluations = 0
    layer_counts: list[dict[str, int]] = []
    started = time.perf_counter()
    for q in range(max_q + 1):
        subsets = list(itertools.combinations(range(n), q))
        if q == 0:
            removed = np.zeros((1, features.shape[1]))
        else:
            index = np.asarray(subsets, dtype=np.int16)
            removed = features[index].sum(axis=1)
        metrics = derive(total[None, :] - removed)
        valid = np.asarray(metrics.get("valid", np.ones(len(removed), dtype=bool)))
        state_evaluations += len(subsets)
        layer_counts.append({"q": q, "reachable_subsets": len(subsets)})
        for key, _, predicate in queries:
            values = np.asarray(predicate(metrics))
            bad = valid & (values != base_values[key])
            if answers[key]["dti"] is None and np.any(bad):
                first = int(np.flatnonzero(bad)[0])
                answers[key].update(
                    {
                        "dti": q,
                        "censored_above": None,
                        "first_witness": list(subsets[first]),
                        "first_flip_fraction": float(np.mean(bad)),
                    }
                )
    return {
        "label": label,
        "kind": kind,
        "summary": summary,
        "n": n,
        "max_q": max_q,
        "state_evaluations": state_evaluations,
        "profile_seconds": time.perf_counter() - started,
        "queries": list(answers.values()),
        "layers": layer_counts,
    }


def pvalue_bin(values: np.ndarray) -> np.ndarray:
    return np.digitize(values, np.asarray([0.01, 0.05, 0.10]))


def real_table_applications(source: Path) -> list[dict[str, object]]:
    data = json.loads(source.read_text())
    criteo_counts = np.asarray(data["criteo"]["canonical"]["counts"], dtype=int)
    hmda_counts = np.asarray(data["hmda"]["canonical"]["counts"], dtype=int)
    criteo_queries: list[Query] = [
        ("significance", "significance decision", lambda m: m["pvalue"] <= 0.05),
        ("evidence_bin", "p-value evidence bin", lambda m: pvalue_bin(m["pvalue"])),
        ("lift_direction", "positive-lift direction", lambda m: m["gap"] > 0),
        ("practical_lift", "lift at least 2 points", lambda m: m["gap"] >= 0.02),
        ("risk_ratio", "risk ratio at least 1.5", lambda m: m["risk_ratio"] >= 1.5),
    ]
    hmda_queries: list[Query] = [
        ("significance", "significance decision", lambda m: m["pvalue"] <= 0.05),
        ("evidence_bin", "p-value evidence bin", lambda m: pvalue_bin(m["pvalue"])),
        ("four_fifths", "four-fifths threshold", lambda m: m["risk_ratio"] < 0.8),
        ("practical_gap", "absolute gap at least 10 points", lambda m: np.abs(m["gap"]) >= 0.10),
        ("odds_half", "odds ratio below one-half", lambda m: m["odds_ratio"] < 0.5),
    ]
    return [
        weighted_count_profile("Criteo visit lift", criteo_counts, 18, criteo_queries),
        weighted_count_profile("HMDA approval audit", hmda_counts, 40, hmda_queries),
    ]


def portfolio_features(returns: np.ndarray) -> np.ndarray:
    x1, x2, x3 = returns.T
    return np.column_stack(
        [
            np.ones(len(returns)),
            x1,
            x2,
            x3,
            x1 * x1,
            x2 * x2,
            x3 * x3,
            x1 * x2,
            x1 * x3,
            x2 * x3,
        ]
    )


def portfolio_metrics(states: np.ndarray) -> dict[str, np.ndarray]:
    output = {key: [] for key in ("top_asset", "has_short", "return", "risk", "valid")}
    for state in states:
        n = state[0]
        mean = state[1:4] / n
        second = np.asarray(
            [
                [state[4], state[7], state[8]],
                [state[7], state[5], state[9]],
                [state[8], state[9], state[6]],
            ]
        ) / n
        covariance = second - np.outer(mean, mean)
        covariance += 1e-8 * np.eye(3)
        try:
            inverse_one = np.linalg.solve(covariance, np.ones(3))
            weights = inverse_one / inverse_one.sum()
            valid = bool(np.all(np.isfinite(weights)))
        except np.linalg.LinAlgError:
            weights = np.full(3, np.nan)
            valid = False
        output["top_asset"].append(int(np.nanargmax(weights)) if valid else -1)
        output["has_short"].append(bool(np.any(weights < -0.05)) if valid else True)
        output["return"].append(float(weights @ mean) if valid else np.nan)
        output["risk"].append(float(np.sqrt(weights @ covariance @ weights)) if valid else np.nan)
        output["valid"].append(valid)
    return {key: np.asarray(value) for key, value in output.items()}


def sensor_features(time_value: np.ndarray, measurement: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            np.ones(len(time_value)),
            time_value,
            measurement,
            time_value * time_value,
            measurement * measurement,
            time_value * measurement,
        ]
    )


def sensor_metrics(states: np.ndarray) -> dict[str, np.ndarray]:
    n, sx, sy, sxx, syy, sxy = states.T
    with np.errstate(divide="ignore", invalid="ignore"):
        sxx_centered = sxx - sx * sx / n
        syy_centered = syy - sy * sy / n
        sxy_centered = sxy - sx * sy / n
        slope = sxy_centered / sxx_centered
        residual = syy_centered - slope * sxy_centered
        rmse = np.sqrt(np.maximum(residual, 0) / n)
        standard_error = np.sqrt((residual / (n - 2)) / sxx_centered)
        tvalue = slope / standard_error
        pvalue = 2 * stats.t.sf(np.abs(tvalue), n - 2)
    return {
        "slope": slope,
        "rmse": rmse,
        "pvalue": pvalue,
        "valid": (n >= 4) & (sxx_centered > 0) & (residual > 0) & np.isfinite(slope),
    }


def voting_metrics(states: np.ndarray) -> dict[str, np.ndarray]:
    order = np.argsort(-states, axis=1, kind="stable")
    sorted_counts = np.take_along_axis(states, order, axis=1)
    total = states.sum(axis=1)
    return {
        "winner": order[:, 0],
        "top_two": order[:, 0] * 3 + order[:, 1],
        "close": (sorted_counts[:, 0] - sorted_counts[:, 1]) <= 5,
        "runoff": (sorted_counts[:, 0] / total) < 0.40,
        "valid": total > 0,
    }


def controlled_applications(seed: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    covariance = np.asarray(
        [[0.00045, 0.00015, 0.00008], [0.00015, 0.00030, 0.00011], [0.00008, 0.00011, 0.00022]]
    )
    returns = rng.multivariate_normal([0.006, 0.004, 0.002], covariance, size=20)
    portfolio_queries: list[Query] = [
        ("top_asset", "largest portfolio weight", lambda m: m["top_asset"]),
        ("short_sale", "short-sale status", lambda m: m["has_short"]),
        ("return_target", "expected return at least 0.4%", lambda m: m["return"] >= 0.004),
        ("risk_limit", "risk below 1.2%", lambda m: m["risk"] <= 0.012),
    ]
    portfolio = exact_feature_profile(
        "Portfolio allocation",
        "controlled optimization",
        "first and second moments of three returns",
        portfolio_features(returns),
        portfolio_metrics,
        5,
        portfolio_queries,
    )

    time_value = np.linspace(-1, 1, 24)
    measurement = 0.055 * time_value + rng.normal(0, 0.065, size=len(time_value))
    measurement[[2, 20]] += np.asarray([-0.16, 0.14])
    sensor_queries: list[Query] = [
        ("significance", "trend significance", lambda m: m["pvalue"] <= 0.05),
        ("trend_direction", "positive trend", lambda m: m["slope"] > 0),
        ("alarm", "slope alarm above 0.05", lambda m: m["slope"] > 0.05),
        ("fit_quality", "RMSE above 0.075", lambda m: m["rmse"] > 0.075),
    ]
    sensor = exact_feature_profile(
        "Sensor trend alarm",
        "controlled monitoring",
        "time/measurement quadratic moments",
        sensor_features(time_value, measurement),
        sensor_metrics,
        5,
        sensor_queries,
    )

    voting_counts = np.asarray([39, 35, 27], dtype=np.int64)
    voting_queries: list[Query] = [
        ("winner", "plurality winner", lambda m: m["winner"]),
        ("top_two", "top-two slate", lambda m: m["top_two"]),
        ("close_race", "winner margin at most five", lambda m: m["close"]),
        ("runoff", "runoff required", lambda m: m["runoff"]),
    ]
    voting = weighted_generic_count_profile(
        "Plurality and runoff",
        voting_counts,
        12,
        voting_metrics,
        voting_queries,
    )
    return [portfolio, sensor, voting]


def weighted_generic_count_profile(
    label: str,
    counts: np.ndarray,
    max_q: int,
    derive: Callable[[np.ndarray], dict[str, np.ndarray]],
    queries: list[Query],
) -> dict[str, object]:
    counts = np.asarray(counts, dtype=np.int64)
    n = int(counts.sum())
    base_metrics = derive(counts[None, :])
    base_values = {key: np.asarray(predicate(base_metrics))[0].item() for key, _, predicate in queries}
    answers = {
        key: {
            "key": key,
            "label": query_label,
            "base_output": base_values[key],
            "dti": None,
            "censored_above": max_q,
            "first_witness": None,
            "first_flip_fraction": None,
        }
        for key, query_label, _ in queries
    }
    state_evaluations = 0
    layers = []
    started = time.perf_counter()
    for q in range(max_q + 1):
        removals = compositions(len(counts), q)
        removals = removals[np.all(removals <= counts[None, :], axis=1)]
        retained = counts[None, :] - removals
        metrics = derive(retained)
        valid = np.asarray(metrics.get("valid", np.ones(len(retained), dtype=bool)))
        state_evaluations += len(retained)
        layers.append({"q": q, "reachable_states": int(len(retained))})
        total_subsets = math.comb(n, q)
        for key, _, predicate in queries:
            values = np.asarray(predicate(metrics))
            bad = valid & (values != base_values[key])
            if answers[key]["dti"] is None and np.any(bad):
                bad_removals = removals[bad]
                bad_weight = 0
                for removal in bad_removals:
                    ways = 1
                    for capacity, removed in zip(counts, removal):
                        ways *= math.comb(int(capacity), int(removed))
                    bad_weight += ways
                answers[key].update(
                    {
                        "dti": q,
                        "censored_above": None,
                        "first_witness": bad_removals[0].astype(int).tolist(),
                        "first_flip_fraction": float(bad_weight / total_subsets),
                    }
                )
    return {
        "label": label,
        "kind": "controlled social choice",
        "summary": "three candidate counts",
        "n": n,
        "max_q": max_q,
        "counts": counts.tolist(),
        "state_evaluations": state_evaluations,
        "profile_seconds": time.perf_counter() - started,
        "queries": list(answers.values()),
        "layers": layers,
    }


def downstream_reductions(applications: list[dict[str, object]]) -> dict[str, object]:
    representatives = {
        "Criteo visit lift": "risk_ratio",
        "HMDA approval audit": "significance",
        "Portfolio allocation": "top_asset",
        "Sensor trend alarm": "alarm",
        "Plurality and runoff": "winner",
    }
    epsilon_grid = np.linspace(0.2, 4.0, 20)
    rows: list[dict[str, object]] = []
    robust_rows: list[dict[str, object]] = []
    for application in applications:
        query_map = {query["key"]: query for query in application["queries"]}
        selected = query_map[representatives[application["label"]]]
        rho = selected["dti"]
        if rho is None:
            continue
        robust_rows.append(
            {
                "application": application["label"],
                "query": selected["label"],
                "rho": rho,
                "first_flip_fraction": selected["first_flip_fraction"],
                "uniform_trials_for_95pct_detection": (
                    None
                    if not selected["first_flip_fraction"]
                    else math.ceil(math.log(0.05) / math.log1p(-selected["first_flip_fraction"]))
                ),
            }
        )
        for epsilon in epsilon_grid:
            beta = float(epsilon) / (2 * math.log(2 / DELTA))
            rows.append(
                {
                    "application": application["label"],
                    "query": selected["label"],
                    "rho": rho,
                    "epsilon": float(epsilon),
                    "delta": DELTA,
                    "optimal_selective_release": optimal_selective_probability(rho, float(epsilon), DELTA),
                    "ptr_release": ptr_probability(rho, float(epsilon), DELTA),
                    "categorical_smooth_sensitivity": math.exp(-beta * max(0, rho - 1)),
                }
            )
    reuse = []
    for application in applications:
        query_count = len(application["queries"])
        reuse.append(
            {
                "application": application["label"],
                "declared_queries": query_count,
                "shared_state_evaluations": application["state_evaluations"],
                "query_by_query_state_evaluations": query_count * application["state_evaluations"],
                "search_reuse_factor": query_count,
            }
        )
    return {"privacy_rows": rows, "robust_rows": robust_rows, "reuse": reuse}


def plot_results(payload: dict[str, object], output: Path) -> None:
    applications = payload["applications"]
    downstream = payload["downstream"]
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.7))

    query_rows = []
    for application in applications:
        for query in application["queries"]:
            query_rows.append(
                {
                    "application": application["label"],
                    "query": query["label"],
                    "dti": query["dti"] if query["dti"] is not None else application["max_q"] + 1,
                    "censored": query["dti"] is None,
                }
            )
    frame = pd.DataFrame(query_rows)
    colors = dict(zip([app["label"] for app in applications], plt.cm.tab10.colors))
    for position, row in frame.reset_index(drop=True).iterrows():
        style = APPLICATION_STYLES[row["application"]]
        axes[0, 0].scatter(
            row["dti"],
            position,
            facecolors="none" if row["censored"] else colors[row["application"]],
            edgecolors=colors[row["application"]],
            marker=style["marker"],
            linewidths=1.2,
            s=42,
        )
    for application, color in colors.items():
        axes[0, 0].scatter(
            [],
            [],
            color=color,
            marker=APPLICATION_STYLES[application]["marker"],
            label=application,
            s=32,
        )
    axes[0, 0].set_yticks(range(len(frame)), frame["query"], fontsize=7)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("first changing deletion radius (open symbols are censored)")
    axes[0, 0].set_title("One profile, many unsafe sets")
    axes[0, 0].legend(fontsize=6.2, loc="lower right")
    axes[0, 0].grid(axis="x", alpha=0.2)

    reuse = pd.DataFrame(downstream["reuse"])
    labels = [value.replace(" ", "\n", 1) for value in reuse["application"]]
    reuse_bars = axes[0, 1].bar(
        labels,
        reuse["query_by_query_state_evaluations"] / reuse["shared_state_evaluations"],
        color=[colors[value] for value in reuse["application"]],
        edgecolor="black",
        linewidth=0.45,
    )
    for patch, application in zip(reuse_bars, reuse["application"]):
        patch.set_hatch(APPLICATION_STYLES[application]["hatch"])
    axes[0, 1].axhline(1, color="black", ls=":")
    axes[0, 1].set_ylabel("adversarial state searches (relative)")
    axes[0, 1].set_title("Searches avoided by profile reuse")
    axes[0, 1].tick_params(axis="x", labelsize=7)
    axes[0, 1].grid(axis="y", alpha=0.2)

    privacy = pd.DataFrame(downstream["privacy_rows"])
    for application, group in privacy.groupby("application", sort=False):
        marker = APPLICATION_STYLES[application]["marker"]
        axes[1, 0].plot(
            group["epsilon"],
            group["optimal_selective_release"],
            label=application,
            color=colors[application],
            marker=marker,
            markevery=4,
            markersize=4.2,
        )
        axes[1, 0].plot(
            group["epsilon"],
            group["ptr_release"],
            ls="--",
            alpha=0.7,
            color=colors[application],
            marker=marker,
            markerfacecolor="white",
            markevery=4,
            markersize=4.2,
        )
    axes[1, 0].plot([], [], color="black", label="pointwise radial schedule")
    axes[1, 0].plot([], [], color="black", ls="--", alpha=0.55, label="Laplace-style schedule")
    axes[1, 0].set_ylim(-0.02, 1.02)
    axes[1, 0].set_xlabel("schedule parameter, ε")
    axes[1, 0].set_ylabel("scheduled release probability")
    axes[1, 0].set_title("Release schedules applied to deletion radii")
    axes[1, 0].legend(fontsize=6.8)
    axes[1, 0].grid(alpha=0.2)

    robust = pd.DataFrame(downstream["robust_rows"])
    probabilities = robust["first_flip_fraction"].clip(lower=1e-300)
    robust_bars = axes[1, 1].barh(
        robust["application"],
        probabilities,
        color=[colors[value] for value in robust["application"]],
        edgecolor="black",
        linewidth=0.45,
    )
    for patch, application in zip(robust_bars, robust["application"]):
        patch.set_hatch(APPLICATION_STYLES[application]["hatch"])
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_xlabel("fraction of radius-ρ subsets that are counterexamples")
    axes[1, 1].set_title("Worst-case witnesses versus random audits")
    axes[1, 1].grid(axis="x", alpha=0.2)

    fig.suptitle("The same reachable-state oracle across statistical and nonstatistical decisions", y=1.015)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Main-text top half: use the full text width for the label-dense query
    # panel instead of shrinking 22 rows into one quadrant.
    top, top_axes = plt.subplots(
        2,
        1,
        figsize=(8.3, 8.4),
        gridspec_kw={"height_ratios": [3.35, 1.35]},
    )
    for position, row in frame.reset_index(drop=True).iterrows():
        style = APPLICATION_STYLES[row["application"]]
        top_axes[0].scatter(
            row["dti"],
            position,
            facecolors="none" if row["censored"] else colors[row["application"]],
            edgecolors=colors[row["application"]],
            marker=style["marker"],
            linewidths=1.3,
            s=48,
        )
    for application, color in colors.items():
        top_axes[0].scatter(
            [],
            [],
            color=color,
            marker=APPLICATION_STYLES[application]["marker"],
            label=application,
            s=36,
        )
    top_axes[0].set_yticks(range(len(frame)), frame["query"], fontsize=8.6)
    top_axes[0].invert_yaxis()
    top_axes[0].set_xlabel("first changing deletion radius (open symbols are censored)")
    top_axes[0].set_title("(a) First-hit radii from five exhaustive-search deletion profiles")
    top_axes[0].legend(fontsize=7.4, loc="lower right", ncols=2)
    top_axes[0].grid(axis="x", alpha=0.2)

    reuse_factor = reuse["query_by_query_state_evaluations"] / reuse["shared_state_evaluations"]
    reuse_bars = top_axes[1].barh(
        reuse["application"],
        reuse_factor,
        color=[colors[value] for value in reuse["application"]],
        edgecolor="black",
        linewidth=0.45,
    )
    for patch, application in zip(reuse_bars, reuse["application"]):
        patch.set_hatch(APPLICATION_STYLES[application]["hatch"])
    top_axes[1].axvline(1, color="black", ls=":")
    top_axes[1].invert_yaxis()
    top_axes[1].set_xlabel("independent searches / one shared retained-state search")
    top_axes[1].set_title("(b) Exhaustive-search reuse within each stored deletion profile")
    top_axes[1].tick_params(axis="y", labelsize=8.6)
    top_axes[1].grid(axis="x", alpha=0.2)
    top.tight_layout(h_pad=1.2)
    top_path = output.with_name(f"{output.stem}_top")
    top.savefig(top_path.with_suffix(".pdf"), bbox_inches="tight")
    top.savefig(top_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(top)

    # Main-text bottom half: these panels have little label pressure and remain
    # clearest side by side.
    bottom, bottom_axes = plt.subplots(1, 2, figsize=(11.6, 3.75))
    for application, group in privacy.groupby("application", sort=False):
        marker = APPLICATION_STYLES[application]["marker"]
        bottom_axes[0].plot(
            group["epsilon"],
            group["optimal_selective_release"],
            label=application,
            color=colors[application],
            marker=marker,
            markevery=4,
            markersize=4.4,
        )
        bottom_axes[0].plot(
            group["epsilon"],
            group["ptr_release"],
            ls="--",
            alpha=0.7,
            color=colors[application],
            marker=marker,
            markerfacecolor="white",
            markevery=4,
            markersize=4.4,
        )
    bottom_axes[0].plot([], [], color="black", label="pointwise radial schedule")
    bottom_axes[0].plot([], [], color="black", ls="--", alpha=0.55, label="Laplace-style schedule")
    bottom_axes[0].set_ylim(-0.02, 1.02)
    bottom_axes[0].set_xlabel("schedule parameter, ε")
    bottom_axes[0].set_ylabel("scheduled release probability")
    bottom_axes[0].set_title("(a) Release schedules applied to deletion radii")
    bottom_axes[0].legend(fontsize=7.2)
    bottom_axes[0].grid(alpha=0.2)

    robust_bars = bottom_axes[1].barh(
        robust["application"],
        probabilities,
        color=[colors[value] for value in robust["application"]],
        edgecolor="black",
        linewidth=0.45,
    )
    for patch, application in zip(robust_bars, robust["application"]):
        patch.set_hatch(APPLICATION_STYLES[application]["hatch"])
    bottom_axes[1].set_xscale("log")
    bottom_axes[1].set_xlabel("fraction of first-hit subsets that are counterexamples")
    bottom_axes[1].set_title("(b) Worst-case witnesses versus random audits")
    bottom_axes[1].tick_params(axis="y", labelsize=8)
    bottom_axes[1].grid(axis="x", alpha=0.2)
    bottom.tight_layout(w_pad=1.2)
    bottom_path = output.with_name(f"{output.stem}_bottom")
    bottom.savefig(bottom_path.with_suffix(".pdf"), bbox_inches="tight")
    bottom.savefig(bottom_path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(bottom)


def json_default(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("experiments/results/additive-stress/additive_stress_results.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/oracle-applications"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    applications = real_table_applications(args.source) + controlled_applications(args.seed)
    downstream = downstream_reductions(applications)
    payload = {
        "schema_version": 1,
        "seed": args.seed,
        "scope": {
            "adjacency": "exhaustive fixed-cardinality record deletion in each declared window",
            "real_data": "committed Criteo and HMDA count states from the public-data atlas",
            "controlled": "fixed-seed portfolio, sensor, and voting boundary-stress examples",
            "release_schedule": (
                "diagnostic postprocessing of deletion first-hit radii; "
                "not a replacement-DP guarantee"
            ),
        },
        "machine": {"platform": platform.platform(), "python": platform.python_version()},
        "applications": applications,
        "downstream": downstream,
        "total_seconds": time.perf_counter() - started,
    }
    result_path = args.output / "oracle_applications_results.json"
    result_path.write_text(json.dumps(payload, indent=2, default=json_default, allow_nan=False) + "\n")
    plot_results(payload, args.output / "oracle_applications")
    print(json.dumps({"applications": len(applications), "total_seconds": payload["total_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
