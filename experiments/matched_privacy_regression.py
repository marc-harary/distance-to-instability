#!/usr/bin/env python3
"""Matched direct-summary and PTR benchmark for ill-conditioned OLS decisions.

The model has two bounded predictors, a bounded response, and an intercept.
All records lie on the eight vertices of ``{-1,1}^3``.  Complete histogram
enumeration gives the exact replacement distance to a change in the sign of
the first OLS slope, including predictor-rank singularities.  A fast score is
obtained from adjacency-coherent boxes for the six nonconstant additive
moments and is exhaustively audited against exact DTI and every graph edge.

The competing direct mechanism releases those six moments with jointly
calibrated analytic Gaussian noise.  As in ``matched_privacy_benchmark.py``, a
public validation stream selects among privacy-valid sensitivity ellipsoids,
and an independent stream reports Bayes risk under the same priors and
abstention losses as PTR.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bayesian_dti import multinomial_probability
from fast_dti_stress import compositions, count_neighbors, distance_maps
from matched_privacy_benchmark import (
    DELTA,
    Family,
    completed_ptr_metrics,
    direct_metrics,
    direct_outputs,
    fit_precision,
    selective_transcript_metrics,
)
from plot_style import apply_paper_style


SEED = 20261124
DOMAIN = tuple(
    (x1, x2, y)
    for x1 in (-1, 1)
    for x2 in (-1, 1)
    for y in (-1, 1)
)
FEATURES = np.asarray(
    [[x1, x2, y, x1 * x2, x1 * y, x2 * y] for x1, x2, y in DOMAIN],
    dtype=float,
)
apply_paper_style()


@dataclass(frozen=True)
class Interval:
    lower: float
    upper: float

    def __add__(self, other: "Interval") -> "Interval":
        return Interval(
            float(np.nextafter(self.lower + other.lower, -math.inf)),
            float(np.nextafter(self.upper + other.upper, math.inf)),
        )

    def __sub__(self, other: "Interval") -> "Interval":
        return Interval(
            float(np.nextafter(self.lower - other.upper, -math.inf)),
            float(np.nextafter(self.upper - other.lower, math.inf)),
        )

    def __mul__(self, other: "Interval") -> "Interval":
        values = (
            self.lower * other.lower,
            self.lower * other.upper,
            self.upper * other.lower,
            self.upper * other.upper,
        )
        return Interval(
            float(np.nextafter(min(values), -math.inf)),
            float(np.nextafter(max(values), math.inf)),
        )

    def square(self) -> "Interval":
        if self.lower <= 0.0 <= self.upper:
            lower = 0.0
        else:
            lower = min(self.lower * self.lower, self.upper * self.upper)
        upper = max(self.lower * self.lower, self.upper * self.upper)
        return Interval(
            float(np.nextafter(lower, -math.inf)),
            float(np.nextafter(upper, math.inf)),
        )


def summary_sums(state: Sequence[int]) -> np.ndarray:
    return np.asarray(state, dtype=np.int64) @ FEATURES.astype(np.int64)


def ols_label(state: Sequence[int]) -> str:
    n = sum(state)
    s1, s2, sy, s12, s1y, s2y = map(int, summary_sums(state))
    v1 = n * n - s1 * s1
    v2 = n * n - s2 * s2
    c12 = n * s12 - s1 * s2
    c1y = n * s1y - s1 * sy
    c2y = n * s2y - s2 * sy
    determinant = v1 * v2 - c12 * c12
    if determinant == 0:
        return "undefined"
    numerator = c1y * v2 - c2y * c12
    return "positive" if numerator > 0 else "nonpositive"


def interval_ols_quantities(box: Sequence[Interval]) -> tuple[Interval, Interval]:
    m1, m2, my, m12, m1y, m2y = box
    one = Interval(1.0, 1.0)
    v1 = one - m1.square()
    v2 = one - m2.square()
    c12 = m12 - m1 * m2
    c1y = m1y - m1 * my
    c2y = m2y - m2 * my
    determinant = v1 * v2 - c12.square()
    numerator = c1y * v2 - c2y * c12
    return determinant, numerator


def box_score(state: Sequence[int], label: str) -> int:
    if label == "undefined":
        return 0
    n = sum(state)
    expanded = np.repeat(FEATURES, np.asarray(state, dtype=int), axis=0)
    summary = expanded.mean(axis=0)
    ordered = np.sort(expanded, axis=0)
    for radius in range(1, n + 1):
        box = []
        for coordinate in range(FEATURES.shape[1]):
            removed_large = float(ordered[-radius:, coordinate].sum())
            removed_small = float(ordered[:radius, coordinate].sum())
            lower = summary[coordinate] + (-radius - removed_large) / n
            upper = summary[coordinate] + (radius - removed_small) / n
            box.append(
                Interval(
                    float(np.nextafter(lower, -math.inf)),
                    float(np.nextafter(upper, math.inf)),
                )
            )
        determinant, numerator = interval_ols_quantities(box)
        rank_safe = determinant.lower > 0.0
        sign_safe = (
            numerator.lower > 0.0
            if label == "positive"
            else numerator.upper <= 0.0
        )
        if not (rank_safe and sign_safe):
            return radius - 1
    return n


def exponential_family(theta1: float, theta2: float, theta12: float) -> tuple[float, ...]:
    weights = np.asarray(
        [
            math.exp(theta1 * x1 * y + theta2 * x2 * y + theta12 * x1 * x2)
            for x1, x2, y in DOMAIN
        ],
        dtype=float,
    )
    weights /= weights.sum()
    return tuple(weights.tolist())


def probability_vector(states: Sequence[tuple[int, ...]], probabilities: Sequence[float]) -> np.ndarray:
    result = np.asarray(
        [multinomial_probability(state, probabilities) for state in states], dtype=float
    )
    result /= result.sum()
    return result


def population_ols_label(probabilities: Sequence[float]) -> str:
    pseudo_state = np.asarray(probabilities) @ FEATURES
    m1, m2, my, m12, m1y, m2y = pseudo_state
    v1, v2 = 1.0 - m1 * m1, 1.0 - m2 * m2
    c12 = m12 - m1 * m2
    c1y = m1y - m1 * my
    c2y = m2y - m2 * my
    determinant = v1 * v2 - c12 * c12
    numerator = c1y * v2 - c2y * c12
    if determinant <= 0:
        return "undefined"
    return "positive" if numerator > 0 else "nonpositive"


def ols_plugin(values: np.ndarray) -> np.ndarray:
    m1, m2, my, m12, m1y, m2y = values.T
    v1, v2 = 1.0 - m1 * m1, 1.0 - m2 * m2
    c12 = m12 - m1 * m2
    c1y = m1y - m1 * my
    c2y = m2y - m2 * my
    determinant = v1 * v2 - c12 * c12
    numerator = c1y * v2 - c2y * c12
    labels = np.full(len(values), -1, dtype=int)
    defined = determinant > 1e-12
    labels[defined] = (numerator[defined] > 0.0).astype(int)
    return labels


def base_state_space(n: int) -> dict[str, object]:
    states = tuple(compositions(n, len(DOMAIN)))
    labels = {state: ols_label(state) for state in states}
    radii = distance_maps(states, labels)
    actions = np.asarray(
        [1 if labels[state] == "positive" else 0 if labels[state] == "nonpositive" else -1 for state in states],
        dtype=int,
    )
    exact = np.asarray(
        [max(0, radii[state] - 1) if actions[index] >= 0 else 0 for index, state in enumerate(states)],
        dtype=float,
    )
    fast = np.asarray(
        [box_score(state, labels[state]) if actions[index] >= 0 else 0 for index, state in enumerate(states)],
        dtype=float,
    )
    if np.any(fast > exact):
        index = int(np.argmax(fast - exact))
        raise AssertionError(("box score exceeds exact DTI", states[index], fast[index], exact[index]))
    state_index = {state: index for index, state in enumerate(states)}
    adjacency_checks = 0
    maximum_difference = 0.0
    for index, state in enumerate(states):
        for neighbor in count_neighbors(state):
            if neighbor not in state_index:
                continue
            difference = abs(fast[index] - fast[state_index[neighbor]])
            maximum_difference = max(maximum_difference, difference)
            adjacency_checks += 1
    if maximum_difference > 1.0:
        raise AssertionError(("box score is not sensitivity one", maximum_difference))
    return {
        "states": states,
        "actions": actions,
        "exact_scores": exact,
        "fast_scores": fast,
        "adjacency_checks": adjacency_checks,
        "maximum_adjacency_difference": maximum_difference,
    }


def build_families(n_values: Sequence[int]) -> tuple[list[Family], list[dict[str, object]]]:
    families = []
    audits = []
    for n in n_values:
        base = base_state_space(n)
        states = base["states"]
        means = np.asarray(states, dtype=float) @ FEATURES / n
        audits.append(
            {
                "n": n,
                "states": len(states),
                "adjacency_checks": base["adjacency_checks"],
                "maximum_adjacency_difference": base["maximum_adjacency_difference"],
                "positive_fast_scores": int(np.sum(base["fast_scores"] > 0)),
                "positive_exact_scores": int(np.sum(base["exact_scores"] > 0)),
            }
        )
        for scenario, collinearity in (("regular", 0.15), ("near_collinear", 2.2)):
            null = exponential_family(-0.45, 0.35, collinearity)
            alternative = exponential_family(0.45, 0.35, collinearity)
            if population_ols_label(null) != "nonpositive" or population_ols_label(alternative) != "positive":
                raise AssertionError((scenario, population_ols_label(null), population_ols_label(alternative)))
            families.append(
                Family(
                    slug=f"ols_{scenario}",
                    name="Two-predictor OLS slope sign",
                    scenario=scenario,
                    n=n,
                    domain_features=FEATURES,
                    states=states,
                    means=means,
                    actions=base["actions"],
                    exact_scores=base["exact_scores"],
                    fast_scores=base["fast_scores"],
                    probabilities=(
                        probability_vector(states, null),
                        probability_vector(states, alternative),
                    ),
                    plugin=ols_plugin,
                    threshold=0.0,
                )
            )
    return families, audits


def run_study(quick: bool) -> tuple[dict[str, object], list[dict[str, object]], dict[str, object]]:
    n_values = (8,) if quick else (8, 10)
    epsilons = (1.0,) if quick else (0.5, 1.0, 2.0, 4.0)
    priors = (0.1, 0.5)
    abstention_losses = (0.1, 0.25, 0.5)
    validation_replicates = 150 if quick else 600
    evaluation_replicates = 300 if quick else 2000
    families, audits = build_families(n_values)
    fits = {
        name: fit_precision(FEATURES, name)
        for name in ("isotropic", "minimum_volume", "minimum_trace")
    }
    rows = []
    for family_index, family in enumerate(families):
        for epsilon_index, epsilon in enumerate(epsilons):
            validation = {}
            evaluation = {}
            for candidate_index, (candidate, fit) in enumerate(sorted(fits.items())):
                validation[candidate] = direct_outputs(
                    family,
                    fit["covariance_shape"],
                    epsilon,
                    DELTA,
                    validation_replicates,
                    SEED + 100000 * family_index + 1000 * epsilon_index + 10 * candidate_index,
                )
                evaluation[candidate] = direct_outputs(
                    family,
                    fit["covariance_shape"],
                    epsilon,
                    DELTA,
                    evaluation_replicates,
                    SEED + 5000000 + 100000 * family_index + 1000 * epsilon_index + 10 * candidate_index,
                )
            for prior in priors:
                for abstention_loss in abstention_losses:
                    validation_metrics = {
                        name: direct_metrics(output, prior, abstention_loss)
                        for name, output in validation.items()
                    }
                    selected = min(
                        validation_metrics,
                        key=lambda name: (validation_metrics[name]["population"]["risk"], name),
                    )
                    direct = direct_metrics(evaluation[selected], prior, abstention_loss)
                    mechanisms = {
                        "joint_gaussian_bayes": {
                            "population": direct["population"],
                            "empirical": direct["empirical"],
                        },
                        "exact_ptr_selective": selective_transcript_metrics(
                            family, family.exact_scores, prior, epsilon, DELTA, abstention_loss
                        ),
                        "exact_ptr_bayes": completed_ptr_metrics(
                            family, family.exact_scores, prior, epsilon, DELTA, abstention_loss
                        ),
                        "box_ptr_selective": selective_transcript_metrics(
                            family, family.fast_scores, prior, epsilon, DELTA, abstention_loss
                        ),
                        "box_ptr_bayes": completed_ptr_metrics(
                            family, family.fast_scores, prior, epsilon, DELTA, abstention_loss
                        ),
                    }
                    for mechanism, metrics in mechanisms.items():
                        rows.append(
                            {
                                "family": family.slug,
                                "scenario": family.scenario,
                                "n": family.n,
                                "states": len(family.states),
                                "epsilon": epsilon,
                                "delta": DELTA,
                                "prior_h1": prior,
                                "abstention_loss": abstention_loss,
                                "mechanism": mechanism,
                                "selected_gaussian_shape": selected if mechanism == "joint_gaussian_bayes" else None,
                                "population": metrics["population"],
                                "empirical": metrics["empirical"],
                            }
                        )

    cells = {}
    for row in rows:
        key = (row["family"], row["n"], row["epsilon"], row["prior_h1"], row["abstention_loss"])
        cells.setdefault(key, {})[row["mechanism"]] = row
    advantages = [
        cell["joint_gaussian_bayes"]["population"]["risk"]
        - cell["box_ptr_bayes"]["population"]["risk"]
        for cell in cells.values()
    ]
    meaningful_ptr_wins = 0
    meaningful_direct_wins = 0
    for cell, advantage in zip(cells.values(), advantages):
        standard_error = cell["joint_gaussian_bayes"]["population"]["risk_se"]
        threshold = max(0.005, 2.0 * standard_error)
        meaningful_ptr_wins += advantage > threshold
        meaningful_direct_wins += advantage < -threshold
    summary = {
        "families": sorted({family.slug for family in families}),
        "family_designs": len(families),
        "n_values": list(n_values),
        "rows": len(rows),
        "complete_histogram_states": sum(audit["states"] for audit in audits),
        "box_score_adjacency_checks": sum(audit["adjacency_checks"] for audit in audits),
        "maximum_box_score_adjacency_difference": max(audit["maximum_adjacency_difference"] for audit in audits),
        "all_box_scores_below_exact_dti": True,
        "matched_cells": len(cells),
        "meaningful_box_ptr_population_risk_wins": meaningful_ptr_wins,
        "meaningful_direct_population_risk_wins": meaningful_direct_wins,
        "inconclusive_cells": len(cells) - meaningful_ptr_wins - meaningful_direct_wins,
        "median_direct_minus_box_ptr_risk": float(np.median(advantages)),
        "maximum_direct_minus_box_ptr_risk": max(advantages),
        "minimum_direct_minus_box_ptr_risk": min(advantages),
        "maximum_reported_direct_risk_se": max(
            row["population"]["risk_se"]
            for row in rows if row["mechanism"] == "joint_gaussian_bayes"
        ),
        "audits": audits,
    }
    fits_serialized = {
        name: {
            field: value.tolist() if isinstance(value, np.ndarray) else value
            for field, value in fit.items()
        }
        for name, fit in fits.items()
    }
    return summary, rows, fits_serialized


def make_figure(rows: Sequence[dict[str, object]], output: Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(11.4, 3.4))
    styles = {
        "joint_gaussian_bayes": ("#1b9e77", "o", "-", "joint Gaussian"),
        "exact_ptr_bayes": ("#7570b3", "s", "--", "exact-DTI PTR"),
        "box_ptr_bayes": ("#d95f02", "^", "-.", "box-certified PTR"),
    }
    n_values = sorted({row["n"] for row in rows})
    profile_n = max(n_values)
    epsilon_values = sorted({row["epsilon"] for row in rows})
    profile_epsilon = 1.0 if 1.0 in epsilon_values else epsilon_values[0]

    for axis, family, title in (
        (axes[0], "ols_regular", "(a) Regular OLS"),
        (axes[1], "ols_near_collinear", "(b) Near-collinear OLS"),
    ):
        for mechanism, (color, marker, linestyle, label) in styles.items():
            group = sorted(
                (
                    row for row in rows
                    if row["family"] == family
                    and row["n"] == profile_n
                    and row["epsilon"] == profile_epsilon
                    and row["prior_h1"] == 0.5
                    and row["mechanism"] == mechanism
                ),
                key=lambda row: row["population"]["coverage"],
            )
            axis.plot(
                [row["population"]["coverage"] for row in group],
                [row["population"]["wrong"] for row in group],
                color=color, marker=marker, linestyle=linestyle, label=label,
            )
        axis.set_xlabel("population-decision coverage")
        axis.set_ylabel("wrong-decision probability")
        axis.set_title(title)
    axes[0].legend(frameon=False, fontsize=7)

    axis = axes[2]
    family_order = ("ols_regular", "ols_near_collinear")
    differences = []
    for family in family_order:
        direct = {
            (row["n"], row["epsilon"], row["prior_h1"], row["abstention_loss"]): row
            for row in rows
            if row["family"] == family and row["mechanism"] == "joint_gaussian_bayes"
        }
        box = {
            (row["n"], row["epsilon"], row["prior_h1"], row["abstention_loss"]): row
            for row in rows
            if row["family"] == family and row["mechanism"] == "box_ptr_bayes"
        }
        differences.append(
            [direct[key]["population"]["risk"] - box[key]["population"]["risk"] for key in direct]
        )
    axis.boxplot(differences, showfliers=False)
    axis.set_xticks((1, 2), ("regular", "near-collinear"))
    axis.axhline(0.0, color="0.4", linewidth=0.8)
    axis.set_ylabel("direct risk minus certified-PTR risk")
    axis.set_title("(c) Matched risk difference")

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(output.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/venue-suite/matched-regression"),
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary, rows, fits = run_study(args.quick)
    make_figure(rows, args.output / "matched_privacy_regression")
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "matplotlib": matplotlib.__version__,
        "scipy": version("scipy"),
    }
    artifact = {
        "schema_version": 1,
        "seed": SEED,
        "privacy_claim": "ordinary worst-case approximate DP under fixed-size replacement adjacency",
        "design": {
            "decision": "sign of the first slope in bounded two-predictor OLS with an intercept",
            "fast_score": "adjacency-coherent six-moment box certificate including determinant-zero strata",
            "direct_release": "six bounded moments with jointly calibrated analytic Gaussian noise",
            "postprocessing": "exact finite-mixture Bayes decision under the public simple hypotheses",
        },
        "summary": summary,
        "covariance_fits": fits,
        "rows": rows,
        "total_seconds": time.perf_counter() - started,
        "environment": environment,
    }
    (args.output / "matched_privacy_regression.json").write_text(
        json.dumps(artifact, indent=2) + "\n"
    )
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    print(json.dumps({"summary": summary, "total_seconds": artifact["total_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
