#!/usr/bin/env python3
"""Adversarial validation of the sorted-score DTI certificate.

This suite closes the empirical gaps left by the first practical prototype:

* complete finite state spaces with nontrivial exact DTI strata;
* exhaustive adjacency, sensitivity, and moment-box coherence checks;
* aligned Taylor/box/combined, greedy, random, and exact comparisons;
* two non-PCC additive-summary decisions;
* an exact-DTI selective-release utility benchmark; and
* repeated runtime, domain-width, and fixed-point-precision stress tests.

All certificate and finite-state comparisons use ``Fraction`` arithmetic.
Floating point is used for sampling, timing, plotting, and mechanism
probabilities only.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import platform
import random
import statistics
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

from fast_dti_certificate import (
    Feature,
    Point,
    RationalInterval,
    add_feature,
    certificate_profile,
    correlation_float,
    decision_label,
    feature,
    fraction_bounds,
    mean_summary,
    oriented_margin,
    pcc_critical_value,
    pcc_margin_interval,
    ptr_release_probability,
    scale_feature,
    squared_pcc_margin,
    sub_feature,
)
from plot_style import apply_paper_style


SEED = 20261121
PCC_DOMAIN: tuple[Point, ...] = (
    (Fraction(-1), Fraction(-1)),
    (Fraction(-1), Fraction(1)),
    (Fraction(1), Fraction(-1)),
    (Fraction(1), Fraction(1)),
)
SCALAR_DOMAIN: tuple[Fraction, ...] = (Fraction(-1), Fraction(0), Fraction(1))
apply_paper_style()


def compositions(total: int, parts: int) -> Iterable[tuple[int, ...]]:
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for tail in compositions(total - first, parts - 1):
            yield (first,) + tail


def expanded_points(counts: Sequence[int], domain: Sequence[Point]) -> tuple[Point, ...]:
    return tuple(point for count, point in zip(counts, domain) for _ in range(count))


def expanded_scalars(counts: Sequence[int]) -> tuple[Fraction, ...]:
    return tuple(value for count, value in zip(counts, SCALAR_DOMAIN) for _ in range(count))


def count_neighbors(counts: tuple[int, ...]) -> Iterable[tuple[int, ...]]:
    for source, count in enumerate(counts):
        if count == 0:
            continue
        for target in range(len(counts)):
            if source == target:
                continue
            neighbor = list(counts)
            neighbor[source] -= 1
            neighbor[target] += 1
            yield tuple(neighbor)


def graph_distance(left: Sequence[int], right: Sequence[int]) -> int:
    return sum(abs(a - b) for a, b in zip(left, right)) // 2


def distance_maps(
    states: Sequence[tuple[int, ...]], labels: dict[tuple[int, ...], str]
) -> dict[tuple[int, ...], int]:
    """Exact distance to a different label by multi-source BFS per label."""

    output: dict[tuple[int, ...], int] = {}
    state_set = set(states)
    for label in sorted(set(labels.values())):
        queue = collections.deque(state for state in states if labels[state] != label)
        distances = {state: 0 for state in queue}
        while queue:
            state = queue.popleft()
            next_distance = distances[state] + 1
            for neighbor in count_neighbors(state):
                if neighbor in state_set and neighbor not in distances:
                    distances[neighbor] = next_distance
                    queue.append(neighbor)
        for state in states:
            if labels[state] == label:
                output[state] = distances[state]
    return output


def moment_boxes(
    data: Sequence[Point], domain: Sequence[Point], maximum_radius: int
) -> tuple[tuple[RationalInterval, ...], ...]:
    n = len(data)
    values = [feature(point) for point in data]
    domain_values = [feature(point) for point in domain]
    minima = tuple(min(row[j] for row in domain_values) for j in range(5))
    maxima = tuple(max(row[j] for row in domain_values) for j in range(5))
    summary = mean_summary(data)
    small_prefixes: list[list[Fraction]] = []
    large_prefixes: list[list[Fraction]] = []
    for coordinate in range(5):
        ordered = sorted(row[coordinate] for row in values)
        small = [Fraction(0)]
        large = [Fraction(0)]
        for value in ordered:
            small.append(small[-1] + value)
        for value in reversed(ordered):
            large.append(large[-1] + value)
        small_prefixes.append(small)
        large_prefixes.append(large)
    boxes: list[tuple[RationalInterval, ...]] = []
    for h in range(maximum_radius + 1):
        intervals = []
        for coordinate in range(5):
            lower = summary[coordinate] + Fraction(
                h * minima[coordinate] - large_prefixes[coordinate][h], n
            )
            upper = summary[coordinate] + Fraction(
                h * maxima[coordinate] - small_prefixes[coordinate][h], n
            )
            intervals.append(RationalInterval(lower, upper))
        boxes.append(tuple(intervals))
    return tuple(boxes)


def interval_subset(left: Sequence[RationalInterval], right: Sequence[RationalInterval]) -> bool:
    return all(r.lower <= l.lower and l.upper <= r.upper for l, r in zip(left, right))


def pcc_label_from_counts(
    counts: tuple[int, ...], threshold: Fraction
) -> str:
    return decision_label(mean_summary(expanded_points(counts, PCC_DOMAIN)), threshold)


def pcc_state_space(
    n: int, threshold: Fraction
) -> tuple[list[tuple[int, ...]], dict[tuple[int, ...], str], dict[tuple[int, ...], int]]:
    states = list(compositions(n, len(PCC_DOMAIN)))
    labels = {state: pcc_label_from_counts(state, threshold) for state in states}
    return states, labels, distance_maps(states, labels)


def greedy_pcc_attack(
    data: Sequence[Point], threshold: Fraction, domain: Sequence[Point]
) -> dict[str, object]:
    original = decision_label(mean_summary(data), threshold)
    current = list(data)
    edits: list[dict[str, object]] = []
    if original not in {"significant", "nonsignificant"}:
        return {"radius": 0, "edits": edits}
    for step in range(1, len(data) + 1):
        best: tuple[Fraction, int, Point] | None = None
        for index, old in enumerate(current):
            for replacement in domain:
                if replacement == old:
                    continue
                candidate = list(current)
                candidate[index] = replacement
                value = oriented_margin(mean_summary(candidate), threshold, original)
                record = (value, -index, replacement)
                if best is None or record > best:
                    best = record
        if best is None:
            break
        _value, neg_index, replacement = best
        index = -neg_index
        old = current[index]
        current[index] = replacement
        edits.append(
            {
                "index": index,
                "from": [int(old[0]), int(old[1])],
                "to": [int(replacement[0]), int(replacement[1])],
            }
        )
        new_label = decision_label(mean_summary(current), threshold)
        if new_label != original:
            return {"radius": step, "edits": edits, "result_label": new_label}
    return {"radius": None, "edits": edits, "result_label": original}


def random_pcc_attack_rate(
    data: Sequence[Point], threshold: Fraction, radius: int, trials: int, seed: int
) -> tuple[float, float]:
    rng = random.Random(seed)
    original = decision_label(mean_summary(data), threshold)
    successes = 0
    for _ in range(trials):
        changed = list(data)
        for index in rng.sample(range(len(data)), radius):
            changed[index] = rng.choice(
                tuple(point for point in PCC_DOMAIN if point != changed[index])
            )
        successes += decision_label(mean_summary(changed), threshold) != original
    rate = successes / trials
    se = math.sqrt(rate * (1.0 - rate) / trials)
    return rate, se


def select_stratified_cases(
    spaces: Sequence[
        tuple[
            Fraction,
            Sequence[tuple[int, ...]],
            dict[tuple[int, ...], str],
            dict[tuple[int, ...], int],
            dict[tuple[int, ...], object],
        ]
    ],
    per_stratum: int,
) -> list[dict[str, object]]:
    groups: dict[tuple[str, int], list[tuple[Fraction, tuple[int, ...], object]]] = collections.defaultdict(list)
    for threshold, states, labels, radii, profiles in spaces:
        for state in states:
            label = labels[state]
            if label not in {"significant", "nonsignificant"}:
                continue
            dti = max(0, radii[state] - 1)
            if dti <= 6:
                groups[(label, dti)].append((threshold, state, profiles[state]))

    selected: list[dict[str, object]] = []
    for (label, dti), candidates in sorted(groups.items()):
        candidates.sort(key=lambda row: (row[0], row[1]))
        if len(candidates) <= per_stratum:
            picks = candidates
        else:
            indices = sorted(
                set(round(i * (len(candidates) - 1) / (per_stratum - 1)) for i in range(per_stratum))
            )
            picks = [candidates[index] for index in indices]
        for threshold, state, profile_object in picks:
            profile = profile_object
            data = expanded_points(state, PCC_DOMAIN)
            exact_radius = dti + 1
            greedy = greedy_pcc_attack(data, threshold, PCC_DOMAIN)
            random_rate, random_se = random_pcc_attack_rate(
                data, threshold, exact_radius, 2000, SEED + len(selected)
            )
            selected.append(
                {
                    "case": len(selected),
                    "counts": list(state),
                    "label": label,
                    "threshold": fraction_bounds(threshold),
                    "exact_dti": dti,
                    "taylor_dti_lower": profile.taylor_dti_lower,
                    "box_dti_lower": profile.box_dti_lower,
                    "combined_score": fraction_bounds(profile.ptr_score),
                    "certified_dti": [profile.dti_lower, profile.dti_upper],
                    "linear_or_degeneracy_witness_dti_upper": profile.dti_upper,
                    "certificate_upper_witness": profile.upper_witness,
                    "greedy_witness_radius": greedy["radius"],
                    "greedy_witness": greedy,
                    "random_attack_trials": 2000,
                    "random_attack_success_at_exact_radius": random_rate,
                    "random_attack_success_se": random_se,
                }
            )
    return selected


def exhaustive_pcc_audit(quick: bool) -> tuple[dict[str, object], list[dict[str, object]]]:
    n = 12 if quick else 20
    thresholds = (Fraction(1, 3), Fraction(1, 2)) if quick else (
        Fraction(1, 3),
        Fraction(1, 2),
        Fraction(2, 3),
    )
    total_states = 0
    releasable_states = 0
    positive_dti_states = 0
    positive_combined_states = 0
    interval_checks = 0
    same_label_edges = 0
    cross_label_edges = 0
    radiuswise_sensitivity_checks = 0
    combined_sensitivity_checks = 0
    box_coherence_checks = 0
    ratios: list[float] = []
    spaces = []

    for threshold in thresholds:
        states, labels, radii = pcc_state_space(n, threshold)
        total_states += len(states)
        profiles: dict[tuple[int, ...], object] = {}
        boxes: dict[tuple[int, ...], tuple[tuple[RationalInterval, ...], ...]] = {}
        for state in states:
            if labels[state] not in {"significant", "nonsignificant"}:
                continue
            releasable_states += 1
            data = expanded_points(state, PCC_DOMAIN)
            profile = certificate_profile(
                data, threshold, finite_domain=PCC_DOMAIN, maximum_radius=n
            )
            profiles[state] = profile
            boxes[state] = moment_boxes(data, PCC_DOMAIN, n)
            exact_dti = max(0, radii[state] - 1)
            if not (profile.dti_lower <= exact_dti <= profile.dti_upper):
                raise AssertionError((threshold, state, exact_dti, profile))
            if profile.ptr_score > exact_dti:
                raise AssertionError((threshold, state, exact_dti, profile.ptr_score))
            interval_checks += 1
            if exact_dti > 0:
                positive_dti_states += 1
                ratios.append(float(profile.ptr_score / exact_dti))
                if profile.ptr_score > 0:
                    positive_combined_states += 1

        state_index = {state: index for index, state in enumerate(states)}
        for state in states:
            for neighbor in count_neighbors(state):
                if state_index[state] >= state_index[neighbor]:
                    continue
                left = profiles.get(state)
                right = profiles.get(neighbor)
                if labels[state] == labels[neighbor] and left is not None and right is not None:
                    same_label_edges += 1
                    if abs(left.ptr_score - right.ptr_score) > 1:
                        raise AssertionError(("combined sensitivity", state, neighbor))
                    combined_sensitivity_checks += 1
                    for left_row, right_row in zip(left.rows, right.rows):
                        sensitivity = Fraction(left_row["sensitivity"])
                        if abs(Fraction(left_row["certificate"]) - Fraction(right_row["certificate"])) > sensitivity:
                            raise AssertionError(("radius sensitivity", state, neighbor))
                        if abs(Fraction(left_row["ptr_score"]) - Fraction(right_row["ptr_score"])) > 1:
                            raise AssertionError(("normalized sensitivity", state, neighbor))
                        radiuswise_sensitivity_checks += 1
                    for h in range(n):
                        if not interval_subset(boxes[state][h], boxes[neighbor][h + 1]):
                            raise AssertionError(("box coherence", state, neighbor, h))
                        if not interval_subset(boxes[neighbor][h], boxes[state][h + 1]):
                            raise AssertionError(("box coherence reverse", state, neighbor, h))
                        box_coherence_checks += 2
                elif labels[state] != labels[neighbor]:
                    cross_label_edges += 1
                    if left is not None and left.ptr_score != 0:
                        raise AssertionError(("cross label left", state, neighbor, left.ptr_score))
                    if right is not None and right.ptr_score != 0:
                        raise AssertionError(("cross label right", state, neighbor, right.ptr_score))

        spaces.append((threshold, states, labels, radii, profiles))

    selected = select_stratified_cases(spaces, 2 if quick else 3)
    summary = {
        "n": n,
        "thresholds": [fraction_bounds(value) for value in thresholds],
        "complete_histogram_states": total_states,
        "releasable_states": releasable_states,
        "positive_exact_dti_states": positive_dti_states,
        "positive_combined_certificate_states": positive_combined_states,
        "interval_containment_checks": interval_checks,
        "all_intervals_contained_exact_dti": True,
        "all_combined_scores_below_exact_dti": True,
        "same_label_edges": same_label_edges,
        "cross_label_edges": cross_label_edges,
        "radiuswise_sensitivity_checks": radiuswise_sensitivity_checks,
        "combined_sensitivity_checks": combined_sensitivity_checks,
        "box_coherence_inclusions": box_coherence_checks,
        "median_combined_to_exact_ratio_on_positive_dti": statistics.median(ratios),
        "mean_combined_to_exact_ratio_on_positive_dti": statistics.fmean(ratios),
        "positive_certificate_fraction_on_positive_dti": positive_combined_states / positive_dti_states,
        "selected_stratified_cases": len(selected),
        "maximum_selected_exact_dti": max(row["exact_dti"] for row in selected),
    }
    return summary, selected


@dataclass(frozen=True)
class ScalarSpec:
    name: str
    threshold_name: str
    labels: tuple[str, str]


VARIANCE_SPEC = ScalarSpec("variance", "variance_threshold", ("low", "high"))
STUDENTIZED_SPEC = ScalarSpec(
    "studentized_mean", "squared_t_threshold", ("nonsignificant", "significant")
)


def scalar_summary(values: Sequence[Fraction]) -> tuple[Fraction, Fraction]:
    n = len(values)
    return sum(values, Fraction(0)) / n, sum((x * x for x in values), Fraction(0)) / n


def scalar_margin(
    summary: tuple[Fraction, Fraction], spec: ScalarSpec, threshold: Fraction, n: int
) -> Fraction:
    mean, second = summary
    if spec is VARIANCE_SPEC:
        return second - mean * mean - threshold
    coefficient = Fraction(n - 1) + threshold
    return coefficient * mean * mean - threshold * second


def scalar_label(
    values: Sequence[Fraction], spec: ScalarSpec, threshold: Fraction
) -> str:
    summary = scalar_summary(values)
    variance = summary[1] - summary[0] * summary[0]
    if spec is STUDENTIZED_SPEC and variance == 0:
        return "undefined"
    margin = scalar_margin(summary, spec, threshold, len(values))
    if margin == 0:
        return "boundary"
    return spec.labels[1] if margin > 0 else spec.labels[0]


def scalar_gradient(
    summary: tuple[Fraction, Fraction], spec: ScalarSpec, threshold: Fraction, n: int
) -> tuple[Fraction, Fraction]:
    mean, _second = summary
    if spec is VARIANCE_SPEC:
        return -2 * mean, Fraction(1)
    coefficient = Fraction(n - 1) + threshold
    return 2 * coefficient * mean, -threshold


def scalar_oriented_margin(
    summary: tuple[Fraction, Fraction], spec: ScalarSpec, threshold: Fraction, n: int, label: str
) -> Fraction:
    value = scalar_margin(summary, spec, threshold, n)
    if label == spec.labels[0]:
        return value
    if label == spec.labels[1]:
        return -value
    raise ValueError(label)


def scalar_interval_margin(
    mean: RationalInterval,
    second: RationalInterval,
    spec: ScalarSpec,
    threshold: Fraction,
    n: int,
) -> RationalInterval:
    if spec is VARIANCE_SPEC:
        return second - mean.square() + RationalInterval(-threshold, -threshold)
    coefficient = Fraction(n - 1) + threshold
    return mean.square().scale(coefficient) - second.scale(threshold)


def ceil_sqrt(value: Fraction) -> int:
    guess = math.isqrt((value.numerator + value.denominator - 1) // value.denominator)
    while Fraction(guess * guess) < value:
        guess += 1
    return guess


def scalar_certificate(
    counts: tuple[int, ...], spec: ScalarSpec, threshold: Fraction
) -> dict[str, object]:
    values = expanded_scalars(counts)
    n = len(values)
    summary = scalar_summary(values)
    label = scalar_label(values, spec, threshold)
    if label not in spec.labels:
        raise ValueError(label)
    gradient = scalar_gradient(summary, spec, threshold, n)
    if label == spec.labels[1]:
        gradient = (-gradient[0], -gradient[1])
    base = scalar_oriented_margin(summary, spec, threshold, n, label)
    domain_features = [(x, x * x) for x in SCALAR_DOMAIN]
    scores = [gradient[0] * x + gradient[1] * x * x for x in values]
    ordered = sorted(scores)
    support = max(gradient[0] * x + gradient[1] * x * x for x in SCALAR_DOMAIN)
    delta_sq = Fraction(4)
    if spec is VARIANCE_SPEC:
        lipschitz = Fraction(2)
        gradient_diameter = Fraction(5)
    else:
        coefficient = Fraction(n - 1) + threshold
        lipschitz = 2 * coefficient
        gradient_diameter = Fraction(ceil_sqrt((4 * coefficient * coefficient + threshold * threshold) * delta_sq))

    feature_values = [(x, x * x) for x in values]
    coordinate_order = [sorted(row[j] for row in feature_values) for j in range(2)]
    domain_min = [min(row[j] for row in domain_features) for j in range(2)]
    domain_max = [max(row[j] for row in domain_features) for j in range(2)]
    first_taylor_fail: int | None = None
    first_box_fail: int | None = None
    best_q = Fraction(0)
    rows = []
    for h in range(1, n + 1):
        linear = Fraction(h * support - sum(ordered[:h], Fraction(0)), n)
        certificate = base + linear + Fraction(lipschitz * delta_sq * h * h, 2 * n * n)
        sensitivity = Fraction(2 * gradient_diameter, n) + Fraction(
            lipschitz * h * delta_sq, n * n
        )
        q = max(Fraction(0), -certificate / sensitivity)
        best_q = max(best_q, q)
        intervals = []
        for j in range(2):
            lower = summary[j] + Fraction(
                h * domain_min[j] - sum(coordinate_order[j][-h:], Fraction(0)), n
            )
            upper = summary[j] + Fraction(
                h * domain_max[j] - sum(coordinate_order[j][:h], Fraction(0)), n
            )
            intervals.append(RationalInterval(lower, upper))
        margin_interval = scalar_interval_margin(intervals[0], intervals[1], spec, threshold, n)
        box_safe = margin_interval.upper < 0 if label == spec.labels[0] else margin_interval.lower > 0
        if first_taylor_fail is None and certificate >= 0:
            first_taylor_fail = h
        if first_box_fail is None and not box_safe:
            first_box_fail = h
        rows.append(
            {
                "radius": h,
                "certificate": certificate,
                "sensitivity": sensitivity,
                "q": q,
                "box_safe": box_safe,
            }
        )
    taylor_rho = first_taylor_fail if first_taylor_fail is not None else n + 1
    box_rho = first_box_fail if first_box_fail is not None else n + 1
    taylor_dti = max(0, taylor_rho - 1)
    box_dti = max(0, box_rho - 1)
    # The studentized statistic is undefined on zero-variance samples.  Its
    # polynomial margin alone does not detect that singular stratum, so every
    # lower certificate must also be capped by the exact distance to a
    # constant sample.  This is the scalar analogue of the PCC degeneracy cap.
    if spec is STUDENTIZED_SPEC:
        degeneracy_dti = max(0, n - max(counts) - 1)
        taylor_dti = min(taylor_dti, degeneracy_dti)
        box_dti = min(box_dti, degeneracy_dti)
        best_q = min(best_q, Fraction(degeneracy_dti))
    combined = max(best_q, Fraction(box_dti))
    return {
        "label": label,
        "taylor_dti_lower": taylor_dti,
        "box_dti_lower": box_dti,
        "combined_score": combined,
        "rows": rows,
    }


def scalar_state_space(
    n: int, spec: ScalarSpec, threshold: Fraction
) -> tuple[list[tuple[int, ...]], dict[tuple[int, ...], str], dict[tuple[int, ...], int]]:
    states = list(compositions(n, len(SCALAR_DOMAIN)))
    labels = {
        state: scalar_label(expanded_scalars(state), spec, threshold) for state in states
    }
    return states, labels, distance_maps(states, labels)


def scalar_generality_audit(quick: bool) -> tuple[dict[str, object], list[dict[str, object]]]:
    n = 12 if quick else 20
    designs = [
        (VARIANCE_SPEC, Fraction(1, 4)),
        (VARIANCE_SPEC, Fraction(1, 2)),
        (VARIANCE_SPEC, Fraction(3, 4)),
        (STUDENTIZED_SPEC, Fraction(1)),
        (STUDENTIZED_SPEC, Fraction(4)),
        (STUDENTIZED_SPEC, Fraction(9)),
    ]
    if quick:
        designs = designs[::2]
    rows: list[dict[str, object]] = []
    total_states = 0
    releasable_states = 0
    positive_states = 0
    positive_certificates = 0
    interval_checks = 0
    adjacency_checks = 0
    ratios: list[float] = []

    for spec, threshold in designs:
        states, labels, radii = scalar_state_space(n, spec, threshold)
        total_states += len(states)
        profiles: dict[tuple[int, ...], dict[str, object]] = {}
        for state in states:
            if labels[state] not in spec.labels:
                continue
            releasable_states += 1
            exact_dti = max(0, radii[state] - 1)
            profile = scalar_certificate(state, spec, threshold)
            profiles[state] = profile
            score = Fraction(profile["combined_score"])
            if score > exact_dti:
                raise AssertionError((spec.name, threshold, state, score, exact_dti))
            interval_checks += 1
            if exact_dti > 0:
                positive_states += 1
                ratios.append(float(score / exact_dti))
                positive_certificates += score > 0
            rows.append(
                {
                    "statistic": spec.name,
                    "threshold": fraction_bounds(threshold),
                    "counts": list(state),
                    "label": labels[state],
                    "exact_dti": exact_dti,
                    "taylor_dti_lower": profile["taylor_dti_lower"],
                    "box_dti_lower": profile["box_dti_lower"],
                    "combined_score": fraction_bounds(score),
                }
            )

        state_index = {state: index for index, state in enumerate(states)}
        for state in states:
            for neighbor in count_neighbors(state):
                if state_index[state] >= state_index[neighbor]:
                    continue
                left = profiles.get(state)
                right = profiles.get(neighbor)
                if left is not None and right is not None:
                    if abs(Fraction(left["combined_score"]) - Fraction(right["combined_score"])) > 1:
                        raise AssertionError(("scalar combined sensitivity", spec.name, state, neighbor))
                    adjacency_checks += 1
                    if labels[state] == labels[neighbor]:
                        for left_row, right_row in zip(left["rows"], right["rows"]):
                            if abs(Fraction(left_row["certificate"]) - Fraction(right_row["certificate"])) > Fraction(left_row["sensitivity"]):
                                raise AssertionError(("scalar radius sensitivity", spec.name, state, neighbor))
                            if abs(Fraction(left_row["q"]) - Fraction(right_row["q"])) > 1:
                                raise AssertionError(("scalar q sensitivity", spec.name, state, neighbor))

    summary = {
        "n": n,
        "designs": len(designs),
        "complete_histogram_states": total_states,
        "releasable_states": releasable_states,
        "positive_exact_dti_states": positive_states,
        "positive_combined_certificate_states": positive_certificates,
        "dominance_checks": interval_checks,
        "adjacency_checks": adjacency_checks,
        "all_scores_below_exact_dti": True,
        "all_adjacency_checks_passed": True,
        "median_combined_to_exact_ratio_on_positive_dti": statistics.median(ratios),
        "mean_combined_to_exact_ratio_on_positive_dti": statistics.fmean(ratios),
        "positive_certificate_fraction_on_positive_dti": positive_certificates / positive_states,
    }
    return summary, rows


def optimal_selective_release(decision_radius: int, epsilon: float, delta: float) -> float:
    if decision_radius <= 0:
        return 0.0
    value = delta
    if decision_radius == 1:
        return value
    exp_epsilon = math.exp(epsilon)
    for _ in range(1, decision_radius):
        value = min(
            1.0,
            exp_epsilon * value + delta,
            1.0 - math.exp(-epsilon) * (1.0 - value - delta),
        )
    return value


def utility_study(quick: bool) -> tuple[dict[str, object], list[dict[str, object]]]:
    rng = np.random.default_rng(SEED)
    sample_sizes = [20, 40] if quick else [20, 40, 80]
    correlations = [0.0, 0.3, 0.6] if quick else [0.0, 0.2, 0.4, 0.6]
    replicates = 120 if quick else 500
    budgets = [(1.0, 1e-6)] if quick else [
        (0.5, 1e-6),
        (1.0, 1e-6),
        (2.0, 1e-6),
        (0.5, 1e-4),
        (1.0, 1e-4),
        (2.0, 1e-4),
    ]
    rows = []
    dataset_rows = []
    for n in sample_sizes:
        threshold = pcc_critical_value(n)
        states, labels, radii = pcc_state_space(n, threshold)
        del states
        profile_cache: dict[tuple[int, ...], object] = {}
        for correlation in correlations:
            probabilities = np.asarray(
                [
                    (1.0 + correlation) / 4.0,
                    (1.0 - correlation) / 4.0,
                    (1.0 - correlation) / 4.0,
                    (1.0 + correlation) / 4.0,
                ]
            )
            samples = rng.multinomial(n, probabilities, size=replicates)
            evaluated = []
            for counts_array in samples:
                counts = tuple(int(value) for value in counts_array)
                label = labels[counts]
                exact_dti = max(0, radii[counts] - 1)
                if label in {"significant", "nonsignificant"}:
                    if counts not in profile_cache:
                        profile_cache[counts] = certificate_profile(
                            expanded_points(counts, PCC_DOMAIN),
                            threshold,
                            finite_domain=PCC_DOMAIN,
                            maximum_radius=n,
                        )
                    fast_score = float(profile_cache[counts].ptr_score)
                else:
                    fast_score = 0.0
                evaluated.append((label, exact_dti, fast_score))
                dataset_rows.append(
                    {
                        "n": n,
                        "population_correlation": correlation,
                        "counts": list(counts),
                        "sample_label": label,
                        "exact_dti": exact_dti,
                        "fast_score": fast_score,
                    }
                )

            for epsilon, delta in budgets:
                mechanism_probabilities: dict[str, list[float]] = collections.defaultdict(list)
                labels_seen: dict[str, list[str]] = collections.defaultdict(list)
                for label, exact_dti, fast_score in evaluated:
                    decision_radius = exact_dti + 1
                    values = {
                        "fast_certificate_ptr": ptr_release_probability(fast_score, epsilon, delta),
                        "exact_dti_ptr": ptr_release_probability(float(exact_dti), epsilon, delta),
                        "optimal_radial_selective": optimal_selective_release(decision_radius, epsilon, delta),
                        "zero_score_ptr": ptr_release_probability(0.0, epsilon, delta),
                    }
                    if label not in {"significant", "nonsignificant"}:
                        values = {key: 0.0 for key in values}
                    for mechanism, probability in values.items():
                        mechanism_probabilities[mechanism].append(probability)
                        labels_seen[mechanism].append(label)
                for mechanism, probabilities_for_mechanism in mechanism_probabilities.items():
                    array = np.asarray(probabilities_for_mechanism)
                    significant_release = np.asarray(
                        [
                            probability if label == "significant" else 0.0
                            for probability, label in zip(array, labels_seen[mechanism])
                        ]
                    )
                    rows.append(
                        {
                            "n": n,
                            "population_correlation": correlation,
                            "epsilon": epsilon,
                            "delta": delta,
                            "mechanism": mechanism,
                            "mean_release_probability": float(array.mean()),
                            "release_probability_se": float(array.std(ddof=1) / math.sqrt(replicates)),
                            "mean_abstention_probability": float(1.0 - array.mean()),
                            "population_significant_release_probability": float(significant_release.mean()),
                            "population_significant_release_se": float(
                                significant_release.std(ddof=1) / math.sqrt(replicates)
                            ),
                            "sample_significant_fraction": sum(
                                label == "significant" for label in labels_seen[mechanism]
                            )
                            / replicates,
                            "wrong_sample_label_probability": 0.0,
                            "replicates": replicates,
                        }
                    )
    fast_rows = [row for row in rows if row["mechanism"] == "fast_certificate_ptr"]
    summary = {
        "sample_sizes": sample_sizes,
        "population_correlations": correlations,
        "replicates_per_cell": replicates,
        "dataset_replicates": len(dataset_rows),
        "mechanism_budget_rows": len(rows),
        "mechanisms": sorted(set(row["mechanism"] for row in rows)),
        "budgets": [{"epsilon": e, "delta": d} for e, d in budgets],
        "maximum_reported_standard_error": max(
            max(row["release_probability_se"], row["population_significant_release_se"])
            for row in rows
        ),
        "all_fast_scores_below_exact_dti": all(
            row["fast_score"] <= row["exact_dti"] + 1e-12 for row in dataset_rows
        ),
        "mean_fast_to_exact_score_ratio_on_positive_exact_dti": statistics.fmean(
            row["fast_score"] / row["exact_dti"]
            for row in dataset_rows
            if row["exact_dti"] > 0
        ),
        "fast_rows": len(fast_rows),
    }
    return summary, rows


def synthetic_continuous_data(n: int, seed: int, scale: int, domain_factor: float = 1.0) -> tuple[Point, ...]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = 0.35 * x + math.sqrt(1.0 - 0.35**2) * rng.normal(size=n)
    x = np.clip(x / (3.0 * domain_factor), -1.0, 1.0)
    y = np.clip(y / (3.0 * domain_factor), -1.0, 1.0)
    return tuple(
        (
            Fraction(round(float(a) * scale), scale),
            Fraction(round(float(b) * scale), scale),
        )
        for a, b in zip(x, y)
    )


def quantile(values: Sequence[float], probability: float) -> float:
    return float(np.quantile(np.asarray(values), probability))


def runtime_and_domain_study(quick: bool) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    sizes = [100, 1000, 10000] if quick else [100, 1000, 10000, 100000]
    repeats_by_size = {100: 3, 1000: 3, 10000: 2, 100000: 1} if quick else {
        100: 9,
        1000: 7,
        10000: 5,
        100000: 3,
    }
    runtime_rows = []
    for n in sizes:
        data = synthetic_continuous_data(n, SEED + n, 100000)
        base_correlation = abs(correlation_float(data))
        threshold = Fraction(format(min(0.95, base_correlation + 0.05), ".8f"))
        timings = []
        intervals = []
        for _ in range(repeats_by_size[n]):
            started = time.perf_counter()
            profile = certificate_profile(data, threshold)
            timings.append(time.perf_counter() - started)
            intervals.append([profile.dti_lower, profile.dti_upper])
        if len({tuple(value) for value in intervals}) != 1:
            raise AssertionError((n, intervals))
        runtime_rows.append(
            {
                "records": n,
                "repeats": repeats_by_size[n],
                "median_seconds": statistics.median(timings),
                "q1_seconds": quantile(timings, 0.25),
                "q3_seconds": quantile(timings, 0.75),
                "minimum_seconds": min(timings),
                "maximum_seconds": max(timings),
                "certified_dti": intervals[0],
            }
        )

    stress_rows = []
    n_stress = 1000 if quick else 5000
    threshold = Fraction(2, 5)
    for precision_scale in ([100, 10000] if quick else [100, 10000, 1000000, 100000000]):
        data = synthetic_continuous_data(n_stress, SEED + 77, precision_scale)
        started = time.perf_counter()
        profile = certificate_profile(data, threshold)
        stress_rows.append(
            {
                "stress": "fixed_point_scale",
                "value": precision_scale,
                "records": n_stress,
                "certified_dti": [profile.dti_lower, profile.dti_upper],
                "taylor_dti_lower": profile.taylor_dti_lower,
                "box_dti_lower": profile.box_dti_lower,
                "seconds": time.perf_counter() - started,
            }
        )
    for domain_factor in ([1.0, 1.5] if quick else [1.0, 1.25, 1.5, 2.0]):
        data = synthetic_continuous_data(n_stress, SEED + 77, 1000000, domain_factor)
        started = time.perf_counter()
        profile = certificate_profile(data, threshold)
        stress_rows.append(
            {
                "stress": "public_domain_expansion_factor",
                "value": domain_factor,
                "records": n_stress,
                "certified_dti": [profile.dti_lower, profile.dti_upper],
                "taylor_dti_lower": profile.taylor_dti_lower,
                "box_dti_lower": profile.box_dti_lower,
                "seconds": time.perf_counter() - started,
            }
        )
    summary = {
        "largest_n": max(row["records"] for row in runtime_rows),
        "runtime_repetitions": sum(row["repeats"] for row in runtime_rows),
        "largest_n_repetitions": runtime_rows[-1]["repeats"],
        "largest_n_median_seconds": runtime_rows[-1]["median_seconds"],
        "precision_scales": sum(row["stress"] == "fixed_point_scale" for row in stress_rows),
        "domain_factors": sum(row["stress"] == "public_domain_expansion_factor" for row in stress_rows),
    }
    return summary, runtime_rows, stress_rows


def make_validation_figure(
    cases: Sequence[dict[str, object]],
    scalar_rows: Sequence[dict[str, object]],
    runtime_rows: Sequence[dict[str, object]],
    output: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.1))

    axis = axes[0, 0]
    exact = np.asarray([row["exact_dti"] for row in cases], dtype=float)
    lower = np.asarray([row["combined_score"]["float"] for row in cases], dtype=float)
    upper = np.asarray([row["certified_dti"][1] for row in cases], dtype=float)
    axis.vlines(exact, lower, upper, color="#8da0cb", alpha=0.55, linewidth=1.4)
    axis.scatter(exact, lower, color="#1b9e77", s=15, label="combined lower")
    axis.scatter(exact, upper, color="#d95f02", marker="x", s=20, label="witness upper")
    limit = max(exact.max(), upper.max())
    axis.plot([0, limit], [0, limit], color="0.4", linestyle="--", linewidth=1)
    axis.set_xlabel("exact finite-state DTI")
    axis.set_ylabel("certificate or witness")
    axis.set_title("(a) Nontrivial exact DTI strata")
    axis.legend(frameon=False, fontsize=7)

    axis = axes[0, 1]
    methods = ["taylor_dti_lower", "box_dti_lower", "combined_score"]
    labels = ["Taylor", "moment box", "combined"]
    positions = np.arange(len(methods))
    for offset, statistic in zip((-0.17, 0.17), ("variance", "studentized_mean")):
        values = []
        for method in methods:
            ratios = []
            for row in scalar_rows:
                if row["statistic"] != statistic or row["exact_dti"] <= 0:
                    continue
                value = row[method]["float"] if method == "combined_score" else row[method]
                ratios.append(value / row["exact_dti"])
            values.append(statistics.median(ratios))
        axis.bar(positions + offset, values, width=0.32, label=statistic.replace("_", " "))
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("median lower bound / exact DTI")
    axis.set_title("(b) Non-PCC certificate tightness")
    axis.legend(frameon=False, fontsize=7)

    axis = axes[1, 0]
    dti_levels = sorted(set(row["exact_dti"] for row in cases if row["exact_dti"] > 0))
    random_rates = [
        statistics.fmean(
            row["random_attack_success_at_exact_radius"]
            for row in cases
            if row["exact_dti"] == level
        )
        for level in dti_levels
    ]
    greedy_gaps = [
        statistics.fmean(
            (row["greedy_witness_radius"] or 21) - (row["exact_dti"] + 1)
            for row in cases
            if row["exact_dti"] == level
        )
        for level in dti_levels
    ]
    axis.plot(dti_levels, random_rates, marker="o", label="random hit rate at exact radius")
    axis.set_xlabel("exact DTI")
    axis.set_ylabel("random attack success")
    twin = axis.twinx()
    twin.plot(dti_levels, greedy_gaps, marker="s", color="#d95f02", label="greedy excess edits")
    twin.set_ylabel("greedy radius minus exact radius")
    axis.set_title("(c) Heuristic attack controls")
    lines, line_labels = axis.get_legend_handles_labels()
    lines2, line_labels2 = twin.get_legend_handles_labels()
    axis.legend(
        lines + lines2,
        line_labels + line_labels2,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.9,
        fontsize=7,
    )

    axis = axes[1, 1]
    sizes = np.asarray([row["records"] for row in runtime_rows], dtype=float)
    medians = np.asarray([row["median_seconds"] for row in runtime_rows], dtype=float)
    lower_error = medians - np.asarray([row["q1_seconds"] for row in runtime_rows])
    upper_error = np.asarray([row["q3_seconds"] for row in runtime_rows]) - medians
    axis.errorbar(sizes, medians, yerr=np.vstack((lower_error, upper_error)), marker="o", capsize=3)
    reference = medians[0] * sizes * np.log2(sizes) / (sizes[0] * np.log2(sizes[0]))
    axis.plot(sizes, reference, linestyle="--", color="0.5", label=r"$n\log n$ reference")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("records")
    axis.set_ylabel("median wall time (seconds)")
    axis.set_title("(d) Repeated exact-rational scaling")
    axis.legend(frameon=False, fontsize=7)

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(output.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(figure)


def make_utility_figure(
    utility_rows: Sequence[dict[str, object]], stress_rows: Sequence[dict[str, object]], output: Path
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10.2, 3.6))
    axis = axes[0]
    available_n = sorted({int(row["n"]) for row in utility_rows})
    available_budgets = sorted(
        {(float(row["epsilon"]), float(row["delta"])) for row in utility_rows}
    )
    target_n = 80 if 80 in available_n else available_n[-1]
    target_budget = (2.0, 1e-4) if (2.0, 1e-4) in available_budgets else available_budgets[-1]
    target_epsilon, target_delta = target_budget
    mechanisms = [
        "fast_certificate_ptr",
        "exact_dti_ptr",
        "optimal_radial_selective",
        "zero_score_ptr",
    ]
    labels = ["fast PTR", "exact-DTI PTR", "optimal selective", "zero-score PTR"]
    for mechanism, label in zip(mechanisms, labels):
        selected = sorted(
            (
                row
                for row in utility_rows
                if row["n"] == target_n
                and row["epsilon"] == target_epsilon
                and row["delta"] == target_delta
                and row["mechanism"] == mechanism
            ),
            key=lambda row: row["population_correlation"],
        )
        axis.errorbar(
            [row["population_correlation"] for row in selected],
            [row["population_significant_release_probability"] for row in selected],
            yerr=[2 * row["population_significant_release_se"] for row in selected],
            marker="o",
            capsize=2,
            label=label,
        )
    axis.set_xlabel("population correlation")
    axis.set_ylabel("significant-release probability")
    axis.set_ylim(-0.02, 1.02)
    delta_exponent = int(round(math.log10(target_delta)))
    axis.set_title(
        rf"(a) Selective utility ($n={target_n},\epsilon={target_epsilon:g},"
        rf"\delta=10^{{{delta_exponent}}}$)"
    )
    axis.legend(frameon=False, fontsize=7)

    axis = axes[1]
    domain = [row for row in stress_rows if row["stress"] == "public_domain_expansion_factor"]
    precision = [row for row in stress_rows if row["stress"] == "fixed_point_scale"]
    axis.plot(
        [row["value"] for row in domain],
        [row["certified_dti"][0] for row in domain],
        marker="o",
        label="domain: lower",
    )
    axis.plot(
        [row["value"] for row in domain],
        [row["certified_dti"][1] for row in domain],
        marker="x",
        label="domain: upper",
    )
    twin = axis.twiny()
    twin.plot(
        np.arange(len(precision)),
        [row["certified_dti"][0] for row in precision],
        marker="s",
        color="#7570b3",
        linestyle=":",
        label="precision lower",
    )
    twin.plot(
        np.arange(len(precision)),
        [row["certified_dti"][1] for row in precision],
        marker="x",
        color="#e7298a",
        linestyle=":",
        label="precision upper",
    )
    twin.set_xticks(np.arange(len(precision)), [f"$10^{int(round(math.log10(row['value'])))}$" for row in precision])
    twin.set_xlabel("fixed-point scale")
    axis.set_xlabel("public-domain expansion factor")
    axis.set_ylabel("certified DTI endpoint")
    axis.set_title("(b) Domain and precision stress")
    lines, line_labels = axis.get_legend_handles_labels()
    lines2, line_labels2 = twin.get_legend_handles_labels()
    axis.legend(
        lines + lines2,
        line_labels + line_labels2,
        frameon=True,
        facecolor="white",
        edgecolor="none",
        framealpha=0.9,
        fontsize=7,
    )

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
        default=Path("experiments/results/venue-suite/fast-dti-stress"),
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    pcc_summary, pcc_cases = exhaustive_pcc_audit(args.quick)
    scalar_summary_result, scalar_rows = scalar_generality_audit(args.quick)
    utility_summary, utility_rows = utility_study(args.quick)
    runtime_summary, runtime_rows, stress_rows = runtime_and_domain_study(args.quick)
    make_validation_figure(
        pcc_cases, scalar_rows, runtime_rows, args.output / "fast_dti_adversarial_validation"
    )
    make_utility_figure(
        utility_rows, stress_rows, args.output / "fast_dti_selective_utility"
    )

    artifact = {
        "schema_version": 1,
        "seed": SEED,
        "design": {
            "pcc_exact_domain": [[int(x), int(y)] for x, y in PCC_DOMAIN],
            "scalar_exact_domain": [int(value) for value in SCALAR_DOMAIN],
            "exact_state_distance": "half L1 distance between count histograms",
            "stratification": "deterministic quantiles within (label, exact DTI) strata",
            "random_attack_trials_per_case": 2000,
            "utility_error_bars": "two Monte Carlo standard errors across sampled datasets",
            "timing_error_bars": "interquartile range across fresh repeated calls",
        },
        "pcc_exhaustive": {"summary": pcc_summary, "stratified_cases": pcc_cases},
        "non_pcc": {"summary": scalar_summary_result, "states": scalar_rows},
        "selective_utility": {"summary": utility_summary, "rows": utility_rows},
        "runtime_and_domain": {
            "summary": runtime_summary,
            "runtime_rows": runtime_rows,
            "stress_rows": stress_rows,
        },
        "total_seconds": time.perf_counter() - started,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "scipy": version("scipy"),
        },
    }
    (args.output / "fast_dti_stress.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.output / "environment.json").write_text(
        json.dumps(artifact["environment"], indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "pcc": pcc_summary,
                "non_pcc": scalar_summary_result,
                "utility": utility_summary,
                "runtime": runtime_summary,
                "total_seconds": artifact["total_seconds"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
