#!/usr/bin/env python3
"""Prior-aware use of exact and fast distance-to-instability scores.

The experiment keeps the privacy guarantee worst case.  A public prior enters
only through postprocessing or through the objective of a finite private-
channel linear program.  Complete histogram state spaces make every reported
sampling probability, posterior, and Bayes risk deterministic rather than
Monte Carlo.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import platform
import time
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from typing import Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linprog

from fast_dti_certificate import certificate_profile, pcc_critical_value, ptr_release_probability
from fast_dti_stress import (
    PCC_DOMAIN,
    STUDENTIZED_SPEC,
    VARIANCE_SPEC,
    count_neighbors,
    expanded_points,
    pcc_state_space,
    scalar_certificate,
    scalar_state_space,
)
from plot_style import apply_paper_style


SEED = 20261122
apply_paper_style()


def multinomial_probability(counts: Sequence[int], probabilities: Sequence[float]) -> float:
    n = sum(counts)
    log_probability = math.lgamma(n + 1)
    for count, probability in zip(counts, probabilities):
        log_probability -= math.lgamma(count + 1)
        if count:
            log_probability += count * math.log(probability)
    return math.exp(log_probability)


def binary_entropy(probability: float) -> float:
    if probability <= 0.0 or probability >= 1.0:
        return 0.0
    return -probability * math.log2(probability) - (1.0 - probability) * math.log2(1.0 - probability)


def posterior(prior: float, likelihood1: float, likelihood0: float) -> float | None:
    denominator = prior * likelihood1 + (1.0 - prior) * likelihood0
    if denominator == 0.0:
        return None
    return prior * likelihood1 / denominator


def transcript_metrics(
    prior: float,
    conditional: dict[int, dict[str, float]],
) -> dict[str, object]:
    outputs = ("0", "bot", "1")
    joint = {
        (hypothesis, output): (prior if hypothesis else 1.0 - prior)
        * conditional[hypothesis][output]
        for hypothesis in (0, 1)
        for output in outputs
    }
    posteriors = {}
    bayes_error = 0.0
    posterior_entropy = 0.0
    for output in outputs:
        mass0 = joint[(0, output)]
        mass1 = joint[(1, output)]
        mass = mass0 + mass1
        posteriors[output] = None if mass == 0.0 else mass1 / mass
        bayes_error += min(mass0, mass1)
        if mass:
            posterior_entropy += mass * binary_entropy(mass1 / mass)
    return {
        "posterior_h1": posteriors,
        "bayes_classification_error": bayes_error,
        "mutual_information_bits": binary_entropy(prior) - posterior_entropy,
    }


def family_designs(quick: bool) -> list[dict[str, object]]:
    n = 12 if quick else 20
    pcc_threshold = pcc_critical_value(n)
    pcc_states, pcc_labels, pcc_radii = pcc_state_space(n, pcc_threshold)

    def pcc_fast(state: tuple[int, ...]) -> float:
        if pcc_labels[state] not in {"significant", "nonsignificant"}:
            return 0.0
        return float(
            certificate_profile(
                expanded_points(state, PCC_DOMAIN),
                pcc_threshold,
                finite_domain=PCC_DOMAIN,
                maximum_radius=n,
            ).ptr_score
        )

    designs: list[dict[str, object]] = [
        {
            "name": "PCC significance",
            "slug": "pcc",
            "states": pcc_states,
            "labels": pcc_labels,
            "radii": pcc_radii,
            "action_labels": {"nonsignificant": 0, "significant": 1},
            "probabilities": {
                0: (0.25, 0.25, 0.25, 0.25),
                1: (0.375, 0.125, 0.125, 0.375),
            },
            "fast": pcc_fast,
            "threshold": float(pcc_threshold),
        }
    ]

    scalar_specs = [
        (
            "Studentized mean significance",
            "studentized_mean",
            STUDENTIZED_SPEC,
            Fraction(4),
            {"nonsignificant": 0, "significant": 1},
            {0: (0.25, 0.5, 0.25), 1: (0.15, 0.35, 0.5)},
        ),
        (
            "Variance threshold",
            "variance",
            VARIANCE_SPEC,
            Fraction(1, 2),
            {"low": 0, "high": 1},
            {0: (0.1, 0.8, 0.1), 1: (0.4, 0.2, 0.4)},
        ),
    ]
    for name, slug, spec, threshold, action_labels, probabilities in scalar_specs:
        states, labels, radii = scalar_state_space(n, spec, threshold)

        def fast(state: tuple[int, ...], spec=spec, threshold=threshold, labels=labels) -> float:
            if labels[state] not in spec.labels:
                return 0.0
            return float(Fraction(scalar_certificate(state, spec, threshold)["combined_score"]))

        designs.append(
            {
                "name": name,
                "slug": slug,
                "states": states,
                "labels": labels,
                "radii": radii,
                "action_labels": action_labels,
                "probabilities": probabilities,
                "fast": fast,
                "threshold": float(threshold),
            }
        )
    return designs


def prepare_family(design: dict[str, object]) -> dict[str, object]:
    states = design["states"]
    labels = design["labels"]
    radii = design["radii"]
    action_labels = design["action_labels"]
    fast_function: Callable[[tuple[int, ...]], float] = design["fast"]
    probabilities = design["probabilities"]
    state_rows = []
    distributions: dict[int, dict[tuple[int, ...], float]] = {0: {}, 1: {}}
    for state in states:
        exact = float(max(0, radii[state] - 1))
        fast = fast_function(state)
        if fast > exact + 1e-10:
            raise AssertionError((design["slug"], state, fast, exact))
        action = action_labels.get(labels[state])
        for hypothesis in (0, 1):
            distributions[hypothesis][state] = multinomial_probability(
                state, probabilities[hypothesis]
            )
        state_rows.append(
            {
                "state": state,
                "label": labels[state],
                "action": action,
                "exact_score": exact if action is not None else 0.0,
                "fast_score": fast if action is not None else 0.0,
            }
        )
    for hypothesis in (0, 1):
        total = sum(distributions[hypothesis].values())
        if not math.isclose(total, 1.0, rel_tol=1e-10, abs_tol=1e-10):
            raise AssertionError((design["slug"], hypothesis, total))
    return {"rows": state_rows, "distributions": distributions}


def induced_transcript(
    prepared: dict[str, object], score_name: str, epsilon: float, delta: float
) -> dict[int, dict[str, float]]:
    result = {0: {"0": 0.0, "bot": 0.0, "1": 0.0}, 1: {"0": 0.0, "bot": 0.0, "1": 0.0}}
    distributions = prepared["distributions"]
    for row in prepared["rows"]:
        action = row["action"]
        release = 0.0 if action is None else ptr_release_probability(row[score_name], epsilon, delta)
        for hypothesis in (0, 1):
            mass = distributions[hypothesis][row["state"]]
            result[hypothesis]["bot"] += mass * (1.0 - release)
            if action is not None:
                result[hypothesis][str(action)] += mass * release
    return result


def sample_oracle_completion_risk(
    prepared: dict[str, object], prior: float, score_name: str, epsilon: float, delta: float
) -> tuple[float, float]:
    bot_by_label = [0.0, 0.0]
    mean_release = 0.0
    distributions = prepared["distributions"]
    for row in prepared["rows"]:
        action = row["action"]
        release = 0.0 if action is None else ptr_release_probability(row[score_name], epsilon, delta)
        mixture_mass = sum(
            (prior if hypothesis else 1.0 - prior)
            * distributions[hypothesis][row["state"]]
            for hypothesis in (0, 1)
        )
        mean_release += mixture_mass * release
        if action is not None:
            bot_by_label[action] += mixture_mass * (1.0 - release)
    return min(bot_by_label), mean_release


def quotient_private_channel(
    design: dict[str, object],
    prepared: dict[str, object],
    prior: float,
    epsilon: float,
    delta: float,
    abstention_loss: float = 0.25,
) -> dict[str, object]:
    """Optimal standard-DP channel among maps measurable in (label, floor fast score)."""

    cells = sorted(
        {
            ("undefined" if row["action"] is None else str(row["action"]), int(math.floor(row["fast_score"])))
            for row in prepared["rows"]
        }
    )
    cell_index = {cell: index for index, cell in enumerate(cells)}
    state_cell = {
        row["state"]: cell_index[("undefined" if row["action"] is None else str(row["action"]), int(math.floor(row["fast_score"])))]
        for row in prepared["rows"]
    }
    edges = set()
    state_set = set(design["states"])
    for state in design["states"]:
        left = state_cell[state]
        for neighbor in count_neighbors(state):
            if neighbor not in state_set:
                continue
            right = state_cell[neighbor]
            if left != right:
                edges.add((left, right))
                edges.add((right, left))

    outputs = (0, 1, 2)  # 2 means bot
    number_probabilities = len(cells) * len(outputs)
    oriented_output_pairs = [(left, right, output) for left, right in sorted(edges) for output in outputs]
    number_hockey = len(oriented_output_pairs)
    variable_count = number_probabilities + number_hockey

    def probability_variable(cell: int, output: int) -> int:
        return cell * len(outputs) + output

    objective = np.zeros(variable_count)
    distributions = prepared["distributions"]
    cell_hypothesis_mass = np.zeros((len(cells), 2))
    for row in prepared["rows"]:
        cell = state_cell[row["state"]]
        for hypothesis in (0, 1):
            cell_hypothesis_mass[cell, hypothesis] += (
                prior if hypothesis else 1.0 - prior
            ) * distributions[hypothesis][row["state"]]
    for cell in range(len(cells)):
        objective[probability_variable(cell, 0)] = cell_hypothesis_mass[cell, 1]
        objective[probability_variable(cell, 1)] = cell_hypothesis_mass[cell, 0]
        objective[probability_variable(cell, 2)] = abstention_loss * cell_hypothesis_mass[cell].sum()

    equality = np.zeros((len(cells), variable_count))
    for cell in range(len(cells)):
        for output in outputs:
            equality[cell, probability_variable(cell, output)] = 1.0
    equality_rhs = np.ones(len(cells))

    inequality_rows = []
    inequality_rhs = []
    hockey_by_edge: dict[tuple[int, int], list[int]] = collections.defaultdict(list)
    exp_epsilon = math.exp(epsilon)
    for hockey_offset, (left, right, output) in enumerate(oriented_output_pairs):
        hockey_variable = number_probabilities + hockey_offset
        row = np.zeros(variable_count)
        row[probability_variable(left, output)] = 1.0
        row[probability_variable(right, output)] = -exp_epsilon
        row[hockey_variable] = -1.0
        inequality_rows.append(row)
        inequality_rhs.append(0.0)
        hockey_by_edge[(left, right)].append(hockey_variable)
    for edge, variables in hockey_by_edge.items():
        row = np.zeros(variable_count)
        row[variables] = 1.0
        inequality_rows.append(row)
        inequality_rhs.append(delta)

    solution = linprog(
        objective,
        A_ub=np.asarray(inequality_rows),
        b_ub=np.asarray(inequality_rhs),
        A_eq=equality,
        b_eq=equality_rhs,
        bounds=[(0.0, None)] * variable_count,
        method="highs",
    )
    if not solution.success:
        raise RuntimeError(solution.message)
    return {
        "risk": float(solution.fun),
        "cells": len(cells),
        "oriented_edges": len(edges),
        "variables": variable_count,
        "maximum_equality_residual": float(np.max(np.abs(equality @ solution.x - equality_rhs))),
        "status": solution.message,
    }


def run_study(quick: bool) -> tuple[dict[str, object], list[dict[str, object]]]:
    designs = family_designs(quick)
    priors = [1e-6, 1e-4, 0.01, 0.1, 0.5]
    budgets = [(1.0, 1e-4)] if quick else [(0.5, 1e-4), (1.0, 1e-4), (2.0, 1e-4)]
    rows = []
    maximum_regret_bound_violation = 0.0
    for design in designs:
        prepared = prepare_family(design)
        for epsilon, delta in budgets:
            transcripts = {
                "exact": induced_transcript(prepared, "exact_score", epsilon, delta),
                "fast": induced_transcript(prepared, "fast_score", epsilon, delta),
            }
            for prior in priors:
                metrics = {
                    mechanism: transcript_metrics(prior, conditional)
                    for mechanism, conditional in transcripts.items()
                }
                exact_oracle_risk, exact_release = sample_oracle_completion_risk(
                    prepared, prior, "exact_score", epsilon, delta
                )
                fast_oracle_risk, fast_release = sample_oracle_completion_risk(
                    prepared, prior, "fast_score", epsilon, delta
                )
                regret = fast_oracle_risk - exact_oracle_risk
                regret_bound = exact_release - fast_release
                maximum_regret_bound_violation = max(
                    maximum_regret_bound_violation, regret - regret_bound
                )
                bot0_exact = transcripts["exact"][0]["bot"]
                bot1_exact = transcripts["exact"][1]["bot"]
                bot0_fast = transcripts["fast"][0]["bot"]
                bot1_fast = transcripts["fast"][1]["bot"]
                exact_bot_posterior = posterior(prior, bot1_exact, bot0_exact)
                fast_bot_posterior = posterior(prior, bot1_fast, bot0_fast)
                private_channel = quotient_private_channel(
                    design, prepared, prior, epsilon, delta
                )
                prior_only_risk = min(prior, 1.0 - prior, 0.25)
                rows.append(
                    {
                        "family": design["slug"],
                        "family_name": design["name"],
                        "states": len(design["states"]),
                        "prior_h1": prior,
                        "epsilon": epsilon,
                        "delta": delta,
                        "exact": {
                            "conditional_transcript": transcripts["exact"],
                            **metrics["exact"],
                            "sample_oracle_completion_risk": exact_oracle_risk,
                            "mean_release_probability": exact_release,
                        },
                        "fast": {
                            "conditional_transcript": transcripts["fast"],
                            **metrics["fast"],
                            "sample_oracle_completion_risk": fast_oracle_risk,
                            "mean_release_probability": fast_release,
                        },
                        "posterior_h1_after_bot_gap_fast_minus_exact": fast_bot_posterior - exact_bot_posterior,
                        "bot_bayes_factor_exact": bot1_exact / bot0_exact,
                        "bot_bayes_factor_fast": bot1_fast / bot0_fast,
                        "equal_cost_rescue_prior_exact": bot0_exact / (bot0_exact + bot1_exact),
                        "equal_cost_rescue_prior_fast": bot0_fast / (bot0_fast + bot1_fast),
                        "fast_oracle_completion_regret": regret,
                        "release_deficit_regret_bound": regret_bound,
                        "quotient_private_channel": private_channel,
                        "prior_only_risk": prior_only_risk,
                        "private_channel_improvement_over_prior_only": prior_only_risk - private_channel["risk"],
                    }
                )
    summary = {
        "families": len(designs),
        "family_names": [design["name"] for design in designs],
        "complete_histogram_states": sum(len(design["states"]) for design in designs),
        "priors": priors,
        "budgets": [{"epsilon": epsilon, "delta": delta} for epsilon, delta in budgets],
        "rows": len(rows),
        "all_fast_scores_below_exact_dti": True,
        "maximum_regret_bound_violation": maximum_regret_bound_violation,
        "maximum_absolute_bot_posterior_gap": max(
            abs(row["posterior_h1_after_bot_gap_fast_minus_exact"]) for row in rows
        ),
        "private_channel_cells": sorted(
            {row["quotient_private_channel"]["cells"] for row in rows}
        ),
        "private_channel_risk_improvements": sum(
            row["private_channel_improvement_over_prior_only"] > 1e-9 for row in rows
        ),
        "sparse_prior_rows": sum(row["prior_h1"] <= 0.01 for row in rows),
    }
    if maximum_regret_bound_violation > 1e-10:
        raise AssertionError(maximum_regret_bound_violation)
    return summary, rows


def make_figure(rows: Sequence[dict[str, object]], output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.2))
    selected = [row for row in rows if row["epsilon"] == 2.0]
    colors = {"pcc": "#1b9e77", "studentized_mean": "#7570b3", "variance": "#d95f02"}

    axis = axes[0, 0]
    for family in colors:
        family_rows = [row for row in selected if row["family"] == family]
        axis.plot(
            [row["prior_h1"] for row in family_rows],
            [row["exact"]["posterior_h1"]["bot"] for row in family_rows],
            marker="o",
            color=colors[family],
            label=family.replace("_", " "),
        )
        axis.plot(
            [row["prior_h1"] for row in family_rows],
            [row["fast"]["posterior_h1"]["bot"] for row in family_rows],
            marker="x",
            linestyle="--",
            color=colors[family],
        )
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel(r"prior $\Pr(H_1)$")
    axis.set_ylabel(r"posterior $\Pr(H_1\mid\bot)$")
    axis.set_title("(a) Abstention is evidence")
    axis.legend(frameon=False, fontsize=7)

    axis = axes[0, 1]
    family_order = list(colors)
    x_positions = np.arange(len(family_order))
    rescue_exact = []
    rescue_fast = []
    for family in family_order:
        representative = next(row for row in selected if row["family"] == family)
        rescue_exact.append(representative["equal_cost_rescue_prior_exact"])
        rescue_fast.append(representative["equal_cost_rescue_prior_fast"])
    axis.bar(x_positions - 0.18, rescue_exact, width=0.36, color="#1b9e77", label="exact DTI")
    axis.bar(x_positions + 0.18, rescue_fast, width=0.36, color="#7570b3", label="fast DTI")
    axis.set_xticks(x_positions, [family.replace("_", "\n") for family in family_order])
    axis.set_ylabel("minimum prior making bot favor $H_1$")
    axis.set_title("(b) Prior needed to rescue an abstention")
    axis.legend(frameon=False, fontsize=7)

    axis = axes[1, 0]
    for family in colors:
        family_rows = [row for row in selected if row["family"] == family]
        axis.plot(
            [row["release_deficit_regret_bound"] for row in family_rows],
            [row["fast_oracle_completion_regret"] for row in family_rows],
            marker="o",
            linestyle="none",
            color=colors[family],
            label=family.replace("_", " "),
        )
    limit = max(row["release_deficit_regret_bound"] for row in selected)
    axis.plot([0.0, limit], [0.0, limit], linestyle="--", color="0.45")
    axis.set_xlabel("release-deficit upper bound")
    axis.set_ylabel("fast minus exact Bayes risk")
    axis.set_title("(c) Cost of the fast certificate")

    axis = axes[1, 1]
    prior_values = sorted({row["prior_h1"] for row in selected})
    axis.plot(
        prior_values,
        [min(prior, 1.0 - prior, 0.25) for prior in prior_values],
        linestyle="--",
        color="0.45",
        label="prior only",
    )
    for family in colors:
        family_rows = [row for row in selected if row["family"] == family]
        axis.plot(
            [row["prior_h1"] for row in family_rows],
            [row["quotient_private_channel"]["risk"] for row in family_rows],
            marker="o",
            color=colors[family],
            label=family.replace("_", " "),
        )
    axis.set_xscale("log")
    axis.set_xlabel(r"prior $\Pr(H_1)$")
    axis.set_ylabel("Bayes loss")
    axis.set_title("(d) Priors optimize utility, not privacy")
    axis.legend(frameon=False, fontsize=7)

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
        default=Path("experiments/results/venue-suite/bayesian-dti"),
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary, rows = run_study(args.quick)
    make_figure(rows, args.output / "bayesian_dti")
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
        "privacy_claim": "ordinary worst-case approximate DP; priors enter only utility objectives and postprocessing",
        "design": {
            "state_spaces": "complete fixed-size histograms",
            "sampling_probabilities": "exact multinomial enumeration in floating point",
            "latent_states": "simple null and alternative distributions",
            "private_channel": "finite quotient-graph hockey-stick linear program",
            "abstention_loss": 0.25,
        },
        "summary": summary,
        "rows": rows,
        "total_seconds": time.perf_counter() - started,
        "environment": environment,
    }
    (args.output / "bayesian_dti.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    print(json.dumps({"summary": summary, "total_seconds": artifact["total_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
