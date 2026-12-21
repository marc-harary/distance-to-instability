#!/usr/bin/env python3
"""Matched private-decision benchmark for noisy summaries and certified PTR.

The experiment answers a deliberately narrower question than the surrounding
monograph: once a distance-to-instability score is computationally available,
is it useful compared with releasing the statistic's bounded additive summary?

Every family is evaluated on a complete finite histogram space.  This gives
exact sampling probabilities, exact replacement-graph DTI, and exact PTR
transcript risks.  The direct baseline releases the full additive summary with
joint Gaussian noise.  Its covariance is calibrated to the *joint* sensitivity
set, not coordinate by coordinate: isotropic, minimum-volume, and
minimum-trace sensitivity ellipsoids are fit once to the public domain.  A
public validation stream chooses among them, and a disjoint evaluation stream
reports Monte Carlo uncertainty.  Bayes postprocessing gives both mechanisms
the same public prior and the same abstention loss.

The finite alphabets make the Gaussian-mixture posterior exact up to floating-
point evaluation.  Privacy remains ordinary worst-case approximate DP; priors
enter only public mechanism selection and postprocessing.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
import time
from dataclasses import dataclass
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from typing import Callable, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import optimize, stats
from scipy.special import logsumexp

from bayesian_dti import multinomial_probability
from fast_dti_certificate import certificate_profile, pcc_critical_value, ptr_release_probability
from fast_dti_stress import (
    PCC_DOMAIN,
    SCALAR_DOMAIN,
    STUDENTIZED_SPEC,
    VARIANCE_SPEC,
    expanded_points,
    pcc_state_space,
    scalar_certificate,
    scalar_state_space,
)
from plot_style import apply_paper_style


SEED = 20261123
PRIORS = (0.01, 0.1, 0.5)
EPSILONS = (0.5, 1.0, 2.0, 4.0)
DELTA = 1e-4
ABSTENTION_LOSSES = (0.05, 0.1, 0.25, 0.5)
apply_paper_style()


@dataclass(frozen=True)
class Family:
    slug: str
    name: str
    scenario: str
    n: int
    domain_features: np.ndarray
    states: tuple[tuple[int, ...], ...]
    means: np.ndarray
    actions: np.ndarray
    exact_scores: np.ndarray
    fast_scores: np.ndarray
    probabilities: tuple[np.ndarray, np.ndarray]
    plugin: Callable[[np.ndarray], np.ndarray]
    threshold: float


def symmetric_unpack(values: np.ndarray, dimension: int) -> np.ndarray:
    matrix = np.zeros((dimension, dimension), dtype=float)
    cursor = 0
    for row in range(dimension):
        for column in range(row, dimension):
            matrix[row, column] = matrix[column, row] = values[cursor]
            cursor += 1
    return matrix


def symmetric_pack(matrix: np.ndarray) -> np.ndarray:
    return np.asarray(
        [matrix[row, column] for row in range(len(matrix)) for column in range(row, len(matrix))],
        dtype=float,
    )


def sensitivity_differences(domain_features: np.ndarray) -> np.ndarray:
    differences = {
        tuple((left - right).tolist())
        for left in domain_features
        for right in domain_features
        if not np.array_equal(left, right)
    }
    return np.asarray(sorted(differences), dtype=float)


def fit_precision(domain_features: np.ndarray, objective: str) -> dict[str, object]:
    """Fit a privacy-valid sensitivity ellipsoid in precision coordinates."""

    differences = sensitivity_differences(domain_features)
    dimension = domain_features.shape[1]
    maximum_norm = float(np.max(np.sum(differences * differences, axis=1)))
    initial = np.eye(dimension) / maximum_norm

    if objective == "isotropic":
        precision = initial
        result_message = "closed form"
        result_success = True
    else:
        def matrix(values: np.ndarray) -> np.ndarray:
            return symmetric_unpack(values, dimension)

        def criterion(values: np.ndarray) -> float:
            candidate = matrix(values)
            sign, logdet = np.linalg.slogdet(candidate)
            if sign <= 0:
                return 1e12
            if objective == "minimum_volume":
                return -float(logdet)
            if objective == "minimum_trace":
                return float(np.trace(np.linalg.inv(candidate)))
            raise ValueError(objective)

        def privacy_slack(values: np.ndarray) -> np.ndarray:
            candidate = matrix(values)
            return 1.0 - np.einsum("ij,jk,ik->i", differences, candidate, differences)

        def positive_slack(values: np.ndarray) -> np.ndarray:
            return np.linalg.eigvalsh(matrix(values)) - 1e-9

        solved = optimize.minimize(
            criterion,
            symmetric_pack(initial),
            method="SLSQP",
            constraints=(
                {"type": "ineq", "fun": privacy_slack},
                {"type": "ineq", "fun": positive_slack},
            ),
            options={"ftol": 1e-11, "maxiter": 4000, "disp": False},
        )
        precision = matrix(solved.x)
        result_message = solved.message
        result_success = bool(solved.success)

    eigenvalues, eigenvectors = np.linalg.eigh((precision + precision.T) / 2.0)
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    precision = (eigenvectors * eigenvalues) @ eigenvectors.T
    maximum_squared_sensitivity = float(
        np.max(np.einsum("ij,jk,ik->i", differences, precision, differences))
    )
    # Scaling down the precision can only add noise and restores validity after
    # numerical optimization.  Scaling up when slack remains makes comparisons
    # between objectives nonartificially conservative.
    precision /= maximum_squared_sensitivity
    maximum_squared_sensitivity = float(
        np.max(np.einsum("ij,jk,ik->i", differences, precision, differences))
    )
    covariance_shape = np.linalg.inv(precision)
    return {
        "name": objective,
        "precision": precision,
        "covariance_shape": covariance_shape,
        "maximum_squared_raw_sensitivity": maximum_squared_sensitivity,
        "precision_eigenvalues": np.linalg.eigvalsh(precision),
        "covariance_trace": float(np.trace(covariance_shape)),
        "covariance_logdet": float(np.linalg.slogdet(covariance_shape)[1]),
        "solver_success": result_success,
        "solver_message": str(result_message),
    }


def analytic_gaussian_mu(epsilon: float, delta: float) -> float:
    """Return the largest GDP parameter satisfying analytic Gaussian DP."""

    def achieved(candidate: float) -> float:
        return (
            stats.norm.cdf(candidate / 2.0 - epsilon / candidate)
            - math.exp(epsilon) * stats.norm.cdf(-candidate / 2.0 - epsilon / candidate)
        )

    return float(optimize.brentq(lambda value: achieved(value) - delta, 1e-8, 100.0))


def project_convex_hull(values: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    """Euclidean projection onto a small convex hull by complete face search."""

    values = np.atleast_2d(values)
    best = np.empty_like(values)
    subsets = []
    for size in range(1, len(vertices) + 1):
        for indices in itertools.combinations(range(len(vertices)), size):
            face = vertices[list(indices)].T
            gram = face.T @ face
            kkt = np.block(
                [[gram, np.ones((size, 1))], [np.ones((1, size)), np.zeros((1, 1))]]
            )
            inverse = np.linalg.pinv(kkt)
            subsets.append((face, inverse, size))
    for index, value in enumerate(values):
        best_distance = math.inf
        best_value = None
        for face, inverse, size in subsets:
            rhs = np.concatenate([face.T @ value, np.ones(1)])
            weights = (inverse @ rhs)[:size]
            if np.min(weights) < -1e-9:
                continue
            candidate = face @ weights
            distance = float(np.sum((candidate - value) ** 2))
            if distance < best_distance:
                best_distance = distance
                best_value = candidate
        if best_value is None:
            raise AssertionError("convex-hull projection found no face")
        best[index] = best_value
    return best


def pcc_plugin(threshold: float, vertices: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    def classify(values: np.ndarray) -> np.ndarray:
        projected = project_convex_hull(values, vertices)
        mx, my, mxy = projected.T
        vx = np.maximum(0.0, 1.0 - mx * mx)
        vy = np.maximum(0.0, 1.0 - my * my)
        covariance = mxy - mx * my
        defined = (vx > 1e-12) & (vy > 1e-12)
        labels = np.full(len(projected), -1, dtype=int)
        labels[defined] = (
            covariance[defined] ** 2 > threshold * threshold * vx[defined] * vy[defined]
        ).astype(int)
        return labels

    return classify


def scalar_plugin(
    kind: str, threshold: float, n: int, vertices: np.ndarray
) -> Callable[[np.ndarray], np.ndarray]:
    def classify(values: np.ndarray) -> np.ndarray:
        projected = project_convex_hull(values, vertices)
        mean, second = projected.T
        variance = np.maximum(0.0, second - mean * mean)
        labels = np.full(len(projected), -1, dtype=int)
        if kind == "variance":
            labels[:] = (variance > threshold).astype(int)
        else:
            defined = variance > 1e-12
            margin = ((n - 1) + threshold) * mean * mean - threshold * second
            labels[defined] = (margin[defined] > 0.0).astype(int)
        return labels

    return classify


def pcc_base(n: int) -> dict[str, object]:
    threshold = pcc_critical_value(n)
    states, labels, radii = pcc_state_space(n, threshold)
    features = np.asarray(
        [[float(x), float(y), float(x * y)] for x, y in PCC_DOMAIN], dtype=float
    )
    rows = []
    for state in states:
        action = {"nonsignificant": 0, "significant": 1}.get(labels[state], -1)
        fast = 0.0
        if action >= 0:
            fast = float(
                certificate_profile(
                    expanded_points(state, PCC_DOMAIN),
                    threshold,
                    finite_domain=PCC_DOMAIN,
                    maximum_radius=n,
                ).ptr_score
            )
        rows.append((state, action, max(0, radii[state] - 1) if action >= 0 else 0, fast))
    return {
        "states": tuple(row[0] for row in rows),
        "actions": np.asarray([row[1] for row in rows], dtype=int),
        "exact_scores": np.asarray([row[2] for row in rows], dtype=float),
        "fast_scores": np.asarray([row[3] for row in rows], dtype=float),
        "features": features,
        "threshold": float(threshold),
        "plugin": pcc_plugin(float(threshold), features),
    }


def scalar_base(n: int, kind: str) -> dict[str, object]:
    if kind == "variance":
        spec, threshold = VARIANCE_SPEC, Fraction(1, 2)
    elif kind == "studentized_mean":
        spec, threshold = STUDENTIZED_SPEC, Fraction(4)
    else:
        raise ValueError(kind)
    states, labels, radii = scalar_state_space(n, spec, threshold)
    features = np.asarray([[float(x), float(x * x)] for x in SCALAR_DOMAIN], dtype=float)
    rows = []
    for state in states:
        action = {spec.labels[0]: 0, spec.labels[1]: 1}.get(labels[state], -1)
        fast = 0.0 if action < 0 else float(Fraction(scalar_certificate(state, spec, threshold)["combined_score"]))
        rows.append((state, action, max(0, radii[state] - 1) if action >= 0 else 0, fast))
    return {
        "states": tuple(row[0] for row in rows),
        "actions": np.asarray([row[1] for row in rows], dtype=int),
        "exact_scores": np.asarray([row[2] for row in rows], dtype=float),
        "fast_scores": np.asarray([row[3] for row in rows], dtype=float),
        "features": features,
        "threshold": float(threshold),
        "plugin": scalar_plugin(kind, float(threshold), n, features),
    }


def probability_vector(states: Sequence[tuple[int, ...]], probabilities: Sequence[float]) -> np.ndarray:
    result = np.asarray(
        [multinomial_probability(state, probabilities) for state in states], dtype=float
    )
    result /= result.sum()
    return result


def build_families(n_values: Sequence[int]) -> list[Family]:
    families = []
    for n in n_values:
        pcc = pcc_base(n)
        pcc_scenarios = (
            (
                "ordinary",
                (0.25, 0.25, 0.25, 0.25),
                (0.375, 0.125, 0.125, 0.375),
            ),
            (
                "near_singular",
                (0.0025, 0.0475, 0.0475, 0.9025),
                (0.04, 0.01, 0.01, 0.94),
            ),
        )
        for scenario, null, alternative in pcc_scenarios:
            states = pcc["states"]
            counts = np.asarray(states, dtype=float)
            means = counts @ pcc["features"] / n
            families.append(
                Family(
                    slug=f"pcc_{scenario}",
                    name="Pearson correlation",
                    scenario=scenario,
                    n=n,
                    domain_features=pcc["features"],
                    states=states,
                    means=means,
                    actions=pcc["actions"],
                    exact_scores=pcc["exact_scores"],
                    fast_scores=pcc["fast_scores"],
                    probabilities=(
                        probability_vector(states, null),
                        probability_vector(states, alternative),
                    ),
                    plugin=pcc["plugin"],
                    threshold=pcc["threshold"],
                )
            )

        for kind, name, null, alternative in (
            (
                "studentized_mean",
                "Studentized mean",
                (0.25, 0.5, 0.25),
                (0.15, 0.35, 0.5),
            ),
            (
                "variance",
                "Variance threshold",
                (0.1, 0.8, 0.1),
                (0.4, 0.2, 0.4),
            ),
        ):
            base = scalar_base(n, kind)
            states = base["states"]
            counts = np.asarray(states, dtype=float)
            means = counts @ base["features"] / n
            families.append(
                Family(
                    slug=kind,
                    name=name,
                    scenario="ordinary",
                    n=n,
                    domain_features=base["features"],
                    states=states,
                    means=means,
                    actions=base["actions"],
                    exact_scores=base["exact_scores"],
                    fast_scores=base["fast_scores"],
                    probabilities=(
                        probability_vector(states, null),
                        probability_vector(states, alternative),
                    ),
                    plugin=base["plugin"],
                    threshold=base["threshold"],
                )
            )
    return families


def log_weight(probabilities: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    values = probabilities.copy()
    if mask is not None:
        values = values * mask
    output = np.full(len(values), -math.inf, dtype=float)
    positive = values > 0
    output[positive] = np.log(values[positive])
    return output


def mixture_logs(
    observations: np.ndarray,
    means: np.ndarray,
    inverse_covariance: np.ndarray,
    log_weights: Sequence[np.ndarray],
    batch_size: int = 128,
) -> np.ndarray:
    outputs = [np.empty(len(observations), dtype=float) for _ in log_weights]
    for start in range(0, len(observations), batch_size):
        stop = min(len(observations), start + batch_size)
        difference = observations[start:stop, None, :] - means[None, :, :]
        kernel = -0.5 * np.einsum(
            "bsi,ij,bsj->bs", difference, inverse_covariance, difference, optimize=True
        )
        for index, weights in enumerate(log_weights):
            outputs[index][start:stop] = logsumexp(kernel + weights[None, :], axis=1)
    return np.vstack(outputs)


def posterior_actions(probability_one: np.ndarray, abstention_loss: float) -> np.ndarray:
    costs = np.column_stack(
        [probability_one, 1.0 - probability_one, np.full(len(probability_one), abstention_loss)]
    )
    actions = np.argmin(costs, axis=1)
    return np.where(actions == 2, -1, actions)


def metrics_from_actions(
    actions_by_hypothesis: tuple[np.ndarray, np.ndarray],
    truths_by_hypothesis: tuple[np.ndarray, np.ndarray],
    prior: float,
    abstention_loss: float,
    condition_on_defined: bool,
) -> dict[str, float]:
    numerator_wrong = 0.0
    numerator_abstain = 0.0
    denominator = 0.0
    risk_variance = 0.0
    for hypothesis, mixture_weight in ((0, 1.0 - prior), (1, prior)):
        actions = actions_by_hypothesis[hypothesis]
        truths = truths_by_hypothesis[hypothesis]
        mask = truths >= 0 if condition_on_defined else np.ones(len(truths), dtype=bool)
        if not np.any(mask):
            continue
        action = actions[mask]
        truth = truths[mask]
        wrong = (action >= 0) & (action != truth)
        abstain = action < 0
        if condition_on_defined:
            mass = mixture_weight * float(np.mean(mask))
            numerator_wrong += mass * float(np.mean(wrong))
            numerator_abstain += mass * float(np.mean(abstain))
            denominator += mass
        else:
            numerator_wrong += mixture_weight * float(np.mean(wrong))
            numerator_abstain += mixture_weight * float(np.mean(abstain))
            denominator += mixture_weight
        losses = wrong.astype(float) + abstention_loss * abstain.astype(float)
        risk_variance += mixture_weight * mixture_weight * float(np.var(losses, ddof=1)) / len(losses)
    if denominator <= 0:
        return {"wrong": math.nan, "abstention": math.nan, "coverage": math.nan, "risk": math.nan, "risk_se": math.nan}
    wrong_probability = numerator_wrong / denominator
    abstention_probability = numerator_abstain / denominator
    return {
        "wrong": wrong_probability,
        "abstention": abstention_probability,
        "coverage": min(1.0, max(0.0, 1.0 - abstention_probability)),
        "risk": wrong_probability + abstention_loss * abstention_probability,
        "risk_se": math.sqrt(risk_variance) / denominator,
    }


def direct_outputs(
    family: Family,
    covariance_shape: np.ndarray,
    epsilon: float,
    delta: float,
    replicates: int,
    seed: int,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    mu = analytic_gaussian_mu(epsilon, delta)
    covariance = covariance_shape / (family.n * family.n * mu * mu)
    covariance = (covariance + covariance.T) / 2.0
    inverse_covariance = np.linalg.inv(covariance)
    cholesky = np.linalg.cholesky(covariance)
    masks = (family.actions == 0, family.actions == 1)
    weight_sets = [
        log_weight(family.probabilities[0]),
        log_weight(family.probabilities[1]),
        log_weight(family.probabilities[0], masks[0]),
        log_weight(family.probabilities[0], masks[1]),
        log_weight(family.probabilities[1], masks[0]),
        log_weight(family.probabilities[1], masks[1]),
    ]
    observations = []
    sampled_actions = []
    logs = []
    plugins = []
    for hypothesis in (0, 1):
        indices = rng.choice(
            len(family.states), size=replicates, p=family.probabilities[hypothesis]
        )
        noise = rng.normal(size=(replicates, family.means.shape[1])) @ cholesky.T
        noisy = family.means[indices] + noise
        observations.append(noisy)
        sampled_actions.append(family.actions[indices])
        logs.append(mixture_logs(noisy, family.means, inverse_covariance, weight_sets))
        plugins.append(family.plugin(noisy))
    return {
        "mu": mu,
        "covariance": covariance,
        "observations": observations,
        "sampled_actions": tuple(sampled_actions),
        "logs": tuple(logs),
        "plugins": tuple(plugins),
    }


def direct_metrics(
    output: dict[str, object], prior: float, abstention_loss: float
) -> dict[str, dict[str, float]]:
    population_actions = []
    empirical_actions = []
    for hypothesis in (0, 1):
        logs = output["logs"][hypothesis]
        population_log0 = math.log1p(-prior) + logs[0]
        population_log1 = math.log(prior) + logs[1]
        population_p1 = 1.0 / (1.0 + np.exp(np.clip(population_log0 - population_log1, -700, 700)))
        population_actions.append(posterior_actions(population_p1, abstention_loss))

        empirical_log0 = np.logaddexp(
            math.log1p(-prior) + logs[2], math.log(prior) + logs[4]
        )
        empirical_log1 = np.logaddexp(
            math.log1p(-prior) + logs[3], math.log(prior) + logs[5]
        )
        empirical_p1 = 1.0 / (1.0 + np.exp(np.clip(empirical_log0 - empirical_log1, -700, 700)))
        empirical_actions.append(posterior_actions(empirical_p1, abstention_loss))

    sample_actions = output["sampled_actions"]
    population_truths = (
        np.zeros(len(population_actions[0]), dtype=int),
        np.ones(len(population_actions[1]), dtype=int),
    )
    return {
        "population": metrics_from_actions(
            tuple(population_actions), population_truths, prior, abstention_loss, False
        ),
        "empirical": metrics_from_actions(
            tuple(empirical_actions), sample_actions, prior, abstention_loss, True
        ),
        "plugin_population": metrics_from_actions(
            output["plugins"], population_truths, prior, abstention_loss, False
        ),
        "plugin_empirical": metrics_from_actions(
            output["plugins"], sample_actions, prior, abstention_loss, True
        ),
    }


def transcript_joint(
    family: Family, score: np.ndarray, prior: float, epsilon: float, delta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return joint masses (population H, transcript) and (sample label, transcript)."""

    release = np.asarray(
        [ptr_release_probability(float(value), epsilon, delta) for value in score], dtype=float
    )
    # Transcripts are 0, 1, bot.
    population = np.zeros((2, 3), dtype=float)
    empirical = np.zeros((2, 3), dtype=float)
    for hypothesis, prior_mass in ((0, 1.0 - prior), (1, prior)):
        state_mass = prior_mass * family.probabilities[hypothesis]
        defined = family.actions >= 0
        population[hypothesis, 2] += float(np.sum(state_mass * (1.0 - release * defined)))
        for label in (0, 1):
            selected = family.actions == label
            released_mass = state_mass * release * selected
            population[hypothesis, label] += float(np.sum(released_mass))
            empirical[label, label] += float(np.sum(released_mass))
            empirical[label, 2] += float(np.sum(state_mass * (1.0 - release) * selected))
    return population, empirical


def optimal_transcript_metrics(
    joint: np.ndarray, abstention_loss: float, condition_mass: float | None = None
) -> dict[str, float]:
    wrong = 0.0
    abstention = 0.0
    denominator = float(joint.sum()) if condition_mass is None else condition_mass
    for transcript in range(joint.shape[1]):
        masses = joint[:, transcript]
        total = float(masses.sum())
        if total == 0:
            continue
        posterior_one = float(masses[1] / total)
        costs = (posterior_one, 1.0 - posterior_one, abstention_loss)
        action = int(np.argmin(costs))
        if action == 2:
            abstention += total
        else:
            wrong += float(masses[1 - action])
    wrong /= denominator
    abstention /= denominator
    return {
        "wrong": wrong,
        "abstention": abstention,
        "coverage": 1.0 - abstention,
        "risk": wrong + abstention_loss * abstention,
        "risk_se": 0.0,
    }


def selective_transcript_metrics(
    family: Family,
    score: np.ndarray,
    prior: float,
    epsilon: float,
    delta: float,
    abstention_loss: float,
) -> dict[str, dict[str, float]]:
    release = np.asarray(
        [ptr_release_probability(float(value), epsilon, delta) for value in score], dtype=float
    )
    population_wrong = 0.0
    population_abstention = 0.0
    empirical_abstention_mass = 0.0
    empirical_defined_mass = 0.0
    for hypothesis, prior_mass in ((0, 1.0 - prior), (1, prior)):
        state_mass = prior_mass * family.probabilities[hypothesis]
        defined = family.actions >= 0
        population_wrong += float(
            np.sum(state_mass * release * defined * (family.actions != hypothesis))
        )
        population_abstention += float(np.sum(state_mass * (1.0 - release * defined)))
        empirical_defined_mass += float(np.sum(state_mass * defined))
        empirical_abstention_mass += float(np.sum(state_mass * defined * (1.0 - release)))
    return {
        "population": {
            "wrong": population_wrong,
            "abstention": population_abstention,
            "coverage": 1.0 - population_abstention,
            "risk": population_wrong + abstention_loss * population_abstention,
            "risk_se": 0.0,
        },
        "empirical": {
            "wrong": 0.0,
            "abstention": empirical_abstention_mass / empirical_defined_mass,
            "coverage": 1.0 - empirical_abstention_mass / empirical_defined_mass,
            "risk": abstention_loss * empirical_abstention_mass / empirical_defined_mass,
            "risk_se": 0.0,
        },
    }


def completed_ptr_metrics(
    family: Family,
    score: np.ndarray,
    prior: float,
    epsilon: float,
    delta: float,
    abstention_loss: float,
) -> dict[str, dict[str, float]]:
    population, empirical = transcript_joint(family, score, prior, epsilon, delta)
    return {
        "population": optimal_transcript_metrics(population, abstention_loss),
        "empirical": optimal_transcript_metrics(
            empirical, abstention_loss, condition_mass=float(empirical.sum())
        ),
    }


def select_direct_candidates(
    validation: dict[str, dict[str, object]], prior: float, abstention_loss: float
) -> tuple[str, str, dict[str, dict[str, dict[str, float]]]]:
    evaluated = {
        name: direct_metrics(output, prior, abstention_loss)
        for name, output in validation.items()
    }
    selected_bayes = min(
        evaluated, key=lambda name: (evaluated[name]["population"]["risk"], name)
    )
    selected_plugin = min(
        evaluated, key=lambda name: (evaluated[name]["plugin_population"]["risk"], name)
    )
    return selected_bayes, selected_plugin, evaluated


def run_study(quick: bool) -> tuple[dict[str, object], list[dict[str, object]], dict[str, object]]:
    n_values = (12,) if quick else (12, 20, 30)
    validation_replicates = 250 if quick else 1000
    evaluation_replicates = 500 if quick else 4000
    epsilons = (1.0,) if quick else EPSILONS
    families = build_families(n_values)

    domain_key = {
        family.slug: tuple(map(tuple, family.domain_features.tolist())) for family in families
    }
    fitted_by_domain: dict[tuple[tuple[float, ...], ...], dict[str, dict[str, object]]] = {}
    for key in sorted(set(domain_key.values())):
        domain = np.asarray(key, dtype=float)
        fitted_by_domain[key] = {
            objective: fit_precision(domain, objective)
            for objective in ("isotropic", "minimum_volume", "minimum_trace")
        }

    rows = []
    maximum_privacy_sensitivity = 0.0
    all_fast_below_exact = True
    for family_index, family in enumerate(families):
        fits = fitted_by_domain[domain_key[family.slug]]
        all_fast_below_exact = all_fast_below_exact and bool(
            np.all(family.fast_scores <= family.exact_scores + 1e-10)
        )
        for fit in fits.values():
            maximum_privacy_sensitivity = max(
                maximum_privacy_sensitivity,
                float(fit["maximum_squared_raw_sensitivity"]),
            )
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

            for prior in PRIORS:
                for abstention_loss in ABSTENTION_LOSSES:
                    selected_bayes, selected_plugin, validation_metrics = select_direct_candidates(
                        validation, prior, abstention_loss
                    )
                    evaluated_direct_bayes = direct_metrics(
                        evaluation[selected_bayes], prior, abstention_loss
                    )
                    evaluated_direct_plugin = direct_metrics(
                        evaluation[selected_plugin], prior, abstention_loss
                    )
                    mechanisms = {
                        "joint_gaussian_plugin": {
                            "population": evaluated_direct_plugin["plugin_population"],
                            "empirical": evaluated_direct_plugin["plugin_empirical"],
                        },
                        "joint_gaussian_bayes": {
                            "population": evaluated_direct_bayes["population"],
                            "empirical": evaluated_direct_bayes["empirical"],
                        },
                        "exact_ptr_selective": selective_transcript_metrics(
                            family,
                            family.exact_scores,
                            prior,
                            epsilon,
                            DELTA,
                            abstention_loss,
                        ),
                        "exact_ptr_bayes": completed_ptr_metrics(
                            family,
                            family.exact_scores,
                            prior,
                            epsilon,
                            DELTA,
                            abstention_loss,
                        ),
                        "fast_ptr_selective": selective_transcript_metrics(
                            family,
                            family.fast_scores,
                            prior,
                            epsilon,
                            DELTA,
                            abstention_loss,
                        ),
                        "fast_ptr_bayes": completed_ptr_metrics(
                            family,
                            family.fast_scores,
                            prior,
                            epsilon,
                            DELTA,
                            abstention_loss,
                        ),
                    }
                    for mechanism, metrics in mechanisms.items():
                        rows.append(
                            {
                                "family": family.slug,
                                "family_name": family.name,
                                "scenario": family.scenario,
                                "n": family.n,
                                "states": len(family.states),
                                "defined_mass_h0": float(
                                    np.sum(family.probabilities[0][family.actions >= 0])
                                ),
                                "defined_mass_h1": float(
                                    np.sum(family.probabilities[1][family.actions >= 0])
                                ),
                                "epsilon": epsilon,
                                "delta": DELTA,
                                "prior_h1": prior,
                                "abstention_loss": abstention_loss,
                                "mechanism": mechanism,
                                "selected_gaussian_shape": (
                                    selected_plugin
                                    if mechanism == "joint_gaussian_plugin"
                                    else selected_bayes
                                    if mechanism == "joint_gaussian_bayes"
                                    else None
                                ),
                                "validation_population_risk": (
                                    validation_metrics[
                                        selected_plugin
                                        if mechanism == "joint_gaussian_plugin"
                                        else selected_bayes
                                    ][
                                        "plugin_population"
                                        if mechanism == "joint_gaussian_plugin"
                                        else "population"
                                    ]["risk"]
                                    if mechanism.startswith("joint_gaussian")
                                    else None
                                ),
                                "population": metrics["population"],
                                "empirical": metrics["empirical"],
                            }
                        )

    comparison_cells = {}
    for row in rows:
        key = (
            row["family"], row["n"], row["epsilon"], row["prior_h1"], row["abstention_loss"]
        )
        comparison_cells.setdefault(key, {})[row["mechanism"]] = row
    matched = [
        cell for cell in comparison_cells.values()
        if "joint_gaussian_bayes" in cell and "fast_ptr_bayes" in cell
    ]
    ptr_wins = sum(
        cell["fast_ptr_bayes"]["population"]["risk"]
        < cell["joint_gaussian_bayes"]["population"]["risk"]
        for cell in matched
    )
    direct_wins = sum(
        cell["joint_gaussian_bayes"]["population"]["risk"]
        < cell["fast_ptr_bayes"]["population"]["risk"]
        for cell in matched
    )
    ties = len(matched) - ptr_wins - direct_wins
    meaningful_ptr_wins = 0
    meaningful_direct_wins = 0
    inconclusive = 0
    selective_ptr_wins = 0
    selective_direct_wins = 0
    for cell in matched:
        advantage = (
            cell["joint_gaussian_bayes"]["population"]["risk"]
            - cell["fast_ptr_bayes"]["population"]["risk"]
        )
        uncertainty = cell["joint_gaussian_bayes"]["population"]["risk_se"]
        materiality = max(0.005, 2.0 * uncertainty)
        if advantage > materiality:
            meaningful_ptr_wins += 1
        elif advantage < -materiality:
            meaningful_direct_wins += 1
        else:
            inconclusive += 1

        selective_advantage = (
            cell["joint_gaussian_plugin"]["empirical"]["risk"]
            - cell["fast_ptr_selective"]["empirical"]["risk"]
        )
        selective_uncertainty = cell["joint_gaussian_plugin"]["empirical"]["risk_se"]
        selective_materiality = max(0.005, 2.0 * selective_uncertainty)
        if selective_advantage > selective_materiality:
            selective_ptr_wins += 1
        elif selective_advantage < -selective_materiality:
            selective_direct_wins += 1

    frontier_groups: dict[tuple[object, ...], dict[str, list[dict[str, object]]]] = {}
    for row in rows:
        if row["mechanism"] not in {"joint_gaussian_bayes", "fast_ptr_bayes"}:
            continue
        key = (row["family"], row["n"], row["epsilon"], row["prior_h1"])
        frontier_groups.setdefault(key, {}).setdefault(row["mechanism"], []).append(row)

    def dominates(left: dict[str, float], right: dict[str, float]) -> bool:
        no_worse = left["wrong"] <= right["wrong"] + 1e-12 and left["coverage"] >= right["coverage"] - 1e-12
        strict = left["wrong"] < right["wrong"] - 1e-12 or left["coverage"] > right["coverage"] + 1e-12
        return no_worse and strict

    direct_frontier_dominances = 0
    ptr_frontier_dominances = 0
    frontier_comparisons = 0
    for group in frontier_groups.values():
        direct_points = group.get("joint_gaussian_bayes", [])
        ptr_points = group.get("fast_ptr_bayes", [])
        for direct_row in direct_points:
            for ptr_row in ptr_points:
                frontier_comparisons += 1
                direct_frontier_dominances += dominates(
                    direct_row["population"], ptr_row["population"]
                )
                ptr_frontier_dominances += dominates(
                    ptr_row["population"], direct_row["population"]
                )

    sample_complexity = []
    for family in sorted({row["family"] for row in rows}):
        for mechanism in ("joint_gaussian_bayes", "exact_ptr_bayes", "fast_ptr_bayes"):
            selected_rows = [
                row for row in rows
                if row["family"] == family
                and row["mechanism"] == mechanism
                and row["epsilon"] == (1.0 if 1.0 in epsilons else epsilons[0])
                and row["prior_h1"] == 0.5
                and row["abstention_loss"] == 0.25
            ]
            achieving = [row["n"] for row in selected_rows if row["population"]["risk"] <= 0.2]
            sample_complexity.append(
                {
                    "family": family,
                    "mechanism": mechanism,
                    "target_population_risk": 0.2,
                    "smallest_tested_n": min(achieving) if achieving else None,
                    "right_censored": not achieving,
                }
            )

    summary = {
        "families": sorted({family.slug for family in families}),
        "family_designs": len(families),
        "n_values": list(n_values),
        "privacy_budgets": len(epsilons),
        "priors": list(PRIORS),
        "abstention_losses": list(ABSTENTION_LOSSES),
        "mechanisms": 6,
        "rows": len(rows),
        "validation_replicates_per_hypothesis": validation_replicates,
        "evaluation_replicates_per_hypothesis": evaluation_replicates,
        "maximum_ellipsoid_squared_sensitivity": maximum_privacy_sensitivity,
        "all_fast_scores_below_exact_dti": all_fast_below_exact,
        "matched_fast_ptr_vs_direct_cells": len(matched),
        "fast_ptr_population_risk_wins": ptr_wins,
        "direct_population_risk_wins": direct_wins,
        "population_risk_ties": ties,
        "meaningful_fast_ptr_population_risk_wins": meaningful_ptr_wins,
        "meaningful_direct_population_risk_wins": meaningful_direct_wins,
        "population_risk_inconclusive_cells": inconclusive,
        "meaningful_selective_ptr_empirical_risk_wins": selective_ptr_wins,
        "meaningful_plugin_direct_empirical_risk_wins": selective_direct_wins,
        "frontier_pairwise_comparisons": frontier_comparisons,
        "direct_frontier_dominances": direct_frontier_dominances,
        "fast_ptr_frontier_dominances": ptr_frontier_dominances,
        "sample_complexity": sample_complexity,
        "maximum_reported_direct_risk_se": max(
            row["population"]["risk_se"]
            for row in rows
            if row["mechanism"].startswith("joint_gaussian")
        ),
    }
    fits_serialized = {
        str(key): {
            name: {
                field: (value.tolist() if isinstance(value, np.ndarray) else value)
                for field, value in fit.items()
            }
            for name, fit in fits.items()
        }
        for key, fits in fitted_by_domain.items()
    }
    return summary, rows, fits_serialized


def make_figure(rows: Sequence[dict[str, object]], output: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.3))
    styles = {
        "joint_gaussian_bayes": ("#1b9e77", "o", "-", "joint Gaussian"),
        "exact_ptr_bayes": ("#7570b3", "s", "--", "exact-DTI PTR"),
        "fast_ptr_bayes": ("#d95f02", "^", "-.", "certified PTR"),
    }

    def select(family: str, n: int, epsilon: float, prior: float) -> list[dict[str, object]]:
        return [
            row for row in rows
            if row["family"] == family
            and row["n"] == n
            and row["epsilon"] == epsilon
            and row["prior_h1"] == prior
            and row["mechanism"] in styles
        ]

    n_values = sorted({row["n"] for row in rows})
    epsilon_values = sorted({row["epsilon"] for row in rows})
    profile_n = 20 if 20 in n_values else n_values[0]
    profile_epsilon = 1.0 if 1.0 in epsilon_values else epsilon_values[0]

    axis = axes[0, 0]
    selected = select("pcc_ordinary", profile_n, profile_epsilon, 0.5)
    for mechanism, (color, marker, linestyle, label) in styles.items():
        group = sorted(
            (row for row in selected if row["mechanism"] == mechanism),
            key=lambda row: row["population"]["coverage"],
        )
        axis.plot(
            [row["population"]["coverage"] for row in group],
            [row["population"]["wrong"] for row in group],
            color=color, marker=marker, linestyle=linestyle, label=label,
        )
    axis.set_xlabel("population-decision coverage")
    axis.set_ylabel("wrong-decision probability")
    axis.set_title("(a) Ordinary PCC: risk--coverage frontier")
    axis.legend(frameon=False, fontsize=7)

    axis = axes[0, 1]
    selected = select("pcc_near_singular", profile_n, profile_epsilon, 0.5)
    for mechanism, (color, marker, linestyle, label) in styles.items():
        group = sorted(
            (row for row in selected if row["mechanism"] == mechanism),
            key=lambda row: row["empirical"]["coverage"],
        )
        axis.plot(
            [row["empirical"]["coverage"] for row in group],
            [row["empirical"]["wrong"] for row in group],
            color=color, marker=marker, linestyle=linestyle, label=label,
        )
    axis.set_xlabel("empirical-oracle coverage")
    axis.set_ylabel("oracle disagreement probability")
    axis.set_title("(b) Near-singular PCC")

    axis = axes[1, 0]
    for mechanism, (color, marker, linestyle, label) in styles.items():
        group = sorted(
            (
                row for row in rows
                if row["family"] == "studentized_mean"
                and row["mechanism"] == mechanism
                and row["epsilon"] == profile_epsilon
                and row["prior_h1"] == 0.5
                and row["abstention_loss"] == 0.25
            ),
            key=lambda row: row["n"],
        )
        axis.errorbar(
            [row["n"] for row in group],
            [row["population"]["risk"] for row in group],
            yerr=[2 * row["population"]["risk_se"] for row in group],
            color=color, marker=marker, linestyle=linestyle, label=label,
        )
    axis.axhline(0.2, color="0.6", linewidth=0.8, linestyle=":")
    axis.set_xlabel("sample size")
    axis.set_ylabel(r"population risk $R_{.25}$")
    axis.set_title("(c) Studentized-mean sample complexity")

    axis = axes[1, 1]
    family_order = ["pcc_ordinary", "pcc_near_singular", "studentized_mean", "variance"]
    differences = []
    for family in family_order:
        direct = {
            (row["n"], row["epsilon"], row["prior_h1"], row["abstention_loss"]): row
            for row in rows
            if row["family"] == family and row["mechanism"] == "joint_gaussian_bayes"
        }
        fast = {
            (row["n"], row["epsilon"], row["prior_h1"], row["abstention_loss"]): row
            for row in rows
            if row["family"] == family and row["mechanism"] == "fast_ptr_bayes"
        }
        values = [direct[key]["population"]["risk"] - fast[key]["population"]["risk"] for key in direct]
        differences.append(values)
    axis.boxplot(differences, showfliers=False)
    axis.set_xticks(
        range(1, len(family_order) + 1),
        ["PCC", "near-sing.\nPCC", "studentized\nmean", "variance"],
    )
    axis.axhline(0.0, color="0.4", linewidth=0.8)
    axis.set_ylabel("direct risk minus certified-PTR risk")
    axis.set_title("(d) Matched population-risk comparison")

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
        default=Path("experiments/results/venue-suite/matched-privacy"),
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary, rows, covariance_fits = run_study(args.quick)
    make_figure(rows, args.output / "matched_privacy_benchmark")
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
            "direct_release": "complete additive summary with analytic jointly calibrated Gaussian noise",
            "covariance_selection": "public validation selection among isotropic, minimum-volume, and minimum-trace joint-sensitivity ellipsoids",
            "postprocessing": "convex-hull repair for plug-in decisions and exact finite-mixture Bayes decisions",
            "ptr": "exact-DTI and sorted-score certified scores with the same epsilon, delta, prior, and abstention loss",
            "uncertainty": "PTR risks exact; direct risks use independent validation and evaluation Monte Carlo streams",
        },
        "summary": summary,
        "covariance_fits": covariance_fits,
        "rows": rows,
        "total_seconds": time.perf_counter() - started,
        "environment": environment,
    }
    (args.output / "matched_privacy_benchmark.json").write_text(
        json.dumps(artifact, indent=2) + "\n"
    )
    (args.output / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    print(json.dumps({"summary": summary, "total_seconds": artifact["total_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
