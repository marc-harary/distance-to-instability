#!/usr/bin/env python3
"""Sorted-score curvature certificates for Pearson decision stability.

The deterministic core uses exact rational arithmetic on a declared fixed-point
dataset.  Floating point is used only for data generation, timing, plotting,
and simulated PTR release probabilities.  Every safety comparison in the
certificate and every small-instance exhaustive check is exact.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
import random
import time
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from plot_style import apply_paper_style
from real_data_robustness import (
    load_auto_mpg,
    load_concrete_slump,
    load_nhanes,
    load_penguins,
    load_wine,
)


SEED = 20261120
Point = tuple[Fraction, Fraction]
Feature = tuple[Fraction, Fraction, Fraction, Fraction, Fraction]
apply_paper_style()


@dataclass(frozen=True)
class CertificateProfile:
    label: str
    threshold: Fraction
    rho_lower: int
    rho_upper: int
    dti_lower: int
    dti_upper: int
    ptr_score: Fraction
    ptr_radius: int
    box_dti_lower: int
    taylor_dti_lower: int
    degeneracy_radius: int
    witness_radius: int | None
    upper_witness: dict[str, object]
    rows: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class RationalInterval:
    lower: Fraction
    upper: Fraction

    def __post_init__(self) -> None:
        if self.lower > self.upper:
            raise ValueError((self.lower, self.upper))

    def __add__(self, other: "RationalInterval") -> "RationalInterval":
        return RationalInterval(self.lower + other.lower, self.upper + other.upper)

    def __sub__(self, other: "RationalInterval") -> "RationalInterval":
        return RationalInterval(self.lower - other.upper, self.upper - other.lower)

    def __mul__(self, other: "RationalInterval") -> "RationalInterval":
        products = (
            self.lower * other.lower,
            self.lower * other.upper,
            self.upper * other.lower,
            self.upper * other.upper,
        )
        return RationalInterval(min(products), max(products))

    def scale(self, value: Fraction) -> "RationalInterval":
        if value >= 0:
            return RationalInterval(value * self.lower, value * self.upper)
        return RationalInterval(value * self.upper, value * self.lower)

    def square(self) -> "RationalInterval":
        if self.lower <= 0 <= self.upper:
            return RationalInterval(Fraction(0), max(self.lower * self.lower, self.upper * self.upper))
        values = (self.lower * self.lower, self.upper * self.upper)
        return RationalInterval(min(values), max(values))

    def intersect(self, lower: Fraction, upper: Fraction) -> "RationalInterval":
        return RationalInterval(max(self.lower, lower), min(self.upper, upper))


def feature(point: Point) -> Feature:
    x, y = point
    return x, y, x * x, y * y, x * y


def add_feature(a: Feature, b: Feature) -> Feature:
    return tuple(x + y for x, y in zip(a, b))  # type: ignore[return-value]


def sub_feature(a: Feature, b: Feature) -> Feature:
    return tuple(x - y for x, y in zip(a, b))  # type: ignore[return-value]


def scale_feature(c: Fraction, a: Feature) -> Feature:
    return tuple(c * x for x in a)  # type: ignore[return-value]


def dot(a: Sequence[Fraction], b: Sequence[Fraction]) -> Fraction:
    return sum((x * y for x, y in zip(a, b)), Fraction(0))


def mean_summary(data: Sequence[Point]) -> Feature:
    total: Feature = (Fraction(0),) * 5  # type: ignore[assignment]
    for point in data:
        total = add_feature(total, feature(point))
    return scale_feature(Fraction(1, len(data)), total)


def variance_components(summary: Feature) -> tuple[Fraction, Fraction, Fraction]:
    mx, my, mxx, myy, mxy = summary
    return mxx - mx * mx, myy - my * my, mxy - mx * my


def squared_pcc_margin(summary: Feature, threshold: Fraction) -> Fraction:
    vx, vy, covariance = variance_components(summary)
    return covariance * covariance - threshold * threshold * vx * vy


def decision_label(summary: Feature, threshold: Fraction) -> str:
    vx, vy, _ = variance_components(summary)
    if vx == 0 or vy == 0:
        return "undefined"
    margin = squared_pcc_margin(summary, threshold)
    if margin > 0:
        return "significant"
    if margin < 0:
        return "nonsignificant"
    return "boundary"


def oriented_margin(summary: Feature, threshold: Fraction, label: str) -> Fraction:
    value = squared_pcc_margin(summary, threshold)
    if label == "nonsignificant":
        return value
    if label == "significant":
        return -value
    raise ValueError("the fast certificate starts from a strict, defined decision")


def margin_gradient(summary: Feature, threshold: Fraction, label: str) -> Feature:
    mx, my, mxx, myy, mxy = summary
    vx, vy, covariance = variance_components(summary)
    t2 = threshold * threshold
    gradient: Feature = (
        -2 * my * covariance + 2 * t2 * mx * vy,
        -2 * mx * covariance + 2 * t2 * my * vx,
        -t2 * vy,
        -t2 * vx,
        2 * covariance,
    )
    if label == "significant":
        return scale_feature(Fraction(-1), gradient)
    if label == "nonsignificant":
        return gradient
    raise ValueError(label)


def quadratic_value(coefficients: Feature, point: Point) -> Fraction:
    return dot(coefficients, feature(point))


def box_quadratic_support(coefficients: Feature) -> tuple[Fraction, Point]:
    """Exact maximum of a quadratic score on the normalized box [-1,1]^2."""

    gx, gy, gxx, gyy, gxy = coefficients
    lo, hi = Fraction(-1), Fraction(1)
    candidates: set[Point] = {
        (lo, lo),
        (lo, hi),
        (hi, lo),
        (hi, hi),
    }

    # Horizontal edges: optimize the scalar quadratic in x.
    if gxx < 0:
        for y in (lo, hi):
            x = -(gx + gxy * y) / (2 * gxx)
            if lo <= x <= hi:
                candidates.add((x, y))

    # Vertical edges: optimize the scalar quadratic in y.
    if gyy < 0:
        for x in (lo, hi):
            y = -(gy + gxy * x) / (2 * gyy)
            if lo <= y <= hi:
                candidates.add((x, y))

    # The unique interior stationary point when the Hessian is nonsingular.
    determinant = 4 * gxx * gyy - gxy * gxy
    if determinant != 0:
        x = (-2 * gyy * gx + gxy * gy) / determinant
        y = (-2 * gxx * gy + gxy * gx) / determinant
        if lo <= x <= hi and lo <= y <= hi:
            candidates.add((x, y))

    return max((quadratic_value(coefficients, point), point) for point in candidates)


def finite_support(coefficients: Feature, domain: Sequence[Point]) -> tuple[Fraction, Point]:
    return max((quadratic_value(coefficients, point), point) for point in domain)


def finite_feature_diameter_sq(domain: Sequence[Point]) -> Fraction:
    best = Fraction(0)
    features = [feature(point) for point in domain]
    for left, right in itertools.combinations(features, 2):
        distance = sum((a - b) * (a - b) for a, b in zip(left, right))
        best = max(best, distance)
    return best


def ceil_sqrt_fraction(value: Fraction) -> int:
    if value < 0:
        raise ValueError(value)
    guess = math.isqrt((value.numerator + value.denominator - 1) // value.denominator)
    while Fraction(guess * guess) < value:
        guess += 1
    while guess > 0 and Fraction((guess - 1) * (guess - 1)) >= value:
        guess -= 1
    return guess


def degeneracy_radius(data: Sequence[Point]) -> int:
    n = len(data)
    x_max = max(Counter(point[0] for point in data).values())
    y_max = max(Counter(point[1] for point in data).values())
    return min(n - x_max, n - y_max)


def degeneracy_witness(
    data: Sequence[Point], finite_domain: Sequence[Point] | None
) -> dict[str, object]:
    """Return a compact, deterministically replayable zero-variance witness."""

    n = len(data)
    candidates: list[tuple[int, int, Fraction]] = []
    for coordinate in (0, 1):
        counts = Counter(point[coordinate] for point in data)
        maximum = max(counts.values())
        target = min(value for value, count in counts.items() if count == maximum)
        candidates.append((n - maximum, coordinate, target))
    radius, coordinate, target = min(candidates)
    changed_indices = [index for index, point in enumerate(data) if point[coordinate] != target]
    if finite_domain is None:
        replacements = [
            (target, data[index][1]) if coordinate == 0 else (data[index][0], target)
            for index in changed_indices
        ]
        rule = "set the selected coordinate to the modal value and preserve the other coordinate"
    else:
        target_points = sorted(point for point in finite_domain if point[coordinate] == target)
        if not target_points:
            raise AssertionError((coordinate, target, finite_domain))
        replacement = target_points[0]
        replacements = [replacement for _ in changed_indices]
        rule = "replace each nonmodal record by the lexicographically first domain point on the target slice"
    return {
        "kind": "zero_variance",
        "radius": radius,
        "coordinate": "x" if coordinate == 0 else "y",
        "target": fraction_bounds(target),
        "changed_indices": changed_indices,
        "replacement_points": [
            [fraction_bounds(point[0]), fraction_bounds(point[1])] for point in replacements
        ],
        "rule": rule,
        "result_label": "undefined",
    }


def global_certificate_constants(delta_sq: Fraction) -> tuple[Fraction, int, int]:
    """Return (Delta^2, L, ceil(G Delta)) for the PCC polynomial margin.

    On the normalized box and for 0 < threshold < 1, ||grad H||^2 <= 38 and
    ||Hess H||_op <= 16.  The same constants remain valid on a finite subset.
    """

    return delta_sq, 16, ceil_sqrt_fraction(38 * delta_sq)


def pcc_margin_interval(summary_box: Sequence[RationalInterval], threshold: Fraction) -> RationalInterval:
    mx, my, mxx, myy, mxy = summary_box
    vx = (mxx - mx.square()).intersect(Fraction(0), Fraction(1))
    vy = (myy - my.square()).intersect(Fraction(0), Fraction(1))
    covariance = (mxy - (mx * my)).intersect(Fraction(-1), Fraction(1))
    return covariance.square() - (vx * vy).scale(threshold * threshold)


def certificate_profile(
    data: Sequence[Point],
    threshold: Fraction,
    *,
    finite_domain: Sequence[Point] | None = None,
    maximum_radius: int | None = None,
) -> CertificateProfile:
    n = len(data)
    if not (0 < threshold < 1):
        raise ValueError("threshold must lie strictly between zero and one")
    summary = mean_summary(data)
    label = decision_label(summary, threshold)
    if label not in {"significant", "nonsignificant"}:
        raise ValueError(f"starting decision is {label}")

    gradient = margin_gradient(summary, threshold, label)
    h0 = oriented_margin(summary, threshold, label)
    if h0 >= 0:
        raise AssertionError("orientation must be strictly negative at the input")

    if finite_domain is None:
        support_value, support_point = box_quadratic_support(gradient)
        # A simple exact coordinate-range bound for psi(x,y) on [-1,1]^2.
        delta_sq = Fraction(14)
    else:
        support_value, support_point = finite_support(gradient, finite_domain)
        delta_sq = finite_feature_diameter_sq(finite_domain)

    delta_sq, lipschitz_gradient, gradient_diameter = global_certificate_constants(delta_sq)
    scores = [dot(gradient, feature(point)) for point in data]
    ordering = sorted(range(n), key=lambda index: scores[index])

    if finite_domain is None:
        domain_feature_min: Feature = (
            Fraction(-1), Fraction(-1), Fraction(0), Fraction(0), Fraction(-1)
        )
        domain_feature_max: Feature = (
            Fraction(1), Fraction(1), Fraction(1), Fraction(1), Fraction(1)
        )
    else:
        domain_features = [feature(point) for point in finite_domain]
        domain_feature_min = tuple(min(values) for values in zip(*domain_features))  # type: ignore[assignment]
        domain_feature_max = tuple(max(values) for values in zip(*domain_features))  # type: ignore[assignment]

    coordinate_prefix_small: list[list[Fraction]] = []
    coordinate_prefix_large: list[list[Fraction]] = []
    data_features = [feature(point) for point in data]
    for coordinate in range(5):
        values = sorted(row[coordinate] for row in data_features)
        small = [Fraction(0)]
        large = [Fraction(0)]
        for value in values:
            small.append(small[-1] + value)
        for value in reversed(values):
            large.append(large[-1] + value)
        coordinate_prefix_small.append(small)
        coordinate_prefix_large.append(large)

    prefix_scores = [Fraction(0)]
    prefix_features: list[Feature] = [(Fraction(0),) * 5]  # type: ignore[list-item]
    for index in ordering:
        prefix_scores.append(prefix_scores[-1] + scores[index])
        prefix_features.append(add_feature(prefix_features[-1], feature(data[index])))

    limit = n if maximum_radius is None else min(n, maximum_radius)
    support_feature = feature(support_point)
    rows: list[dict[str, object]] = []
    first_uncertified: int | None = None
    first_box_uncertified: int | None = None
    first_witness: int | None = None
    linear_upper_witness: dict[str, object] | None = None
    best_ptr_score = Fraction(0)
    best_ptr_radius = 1

    for h in range(1, limit + 1):
        linear_gain = Fraction(h * support_value - prefix_scores[h], n)
        remainder = Fraction(lipschitz_gradient * h * h, 2 * n * n) * delta_sq
        certificate = h0 + linear_gain + remainder
        sensitivity = (
            Fraction(2 * gradient_diameter, n)
            + Fraction(lipschitz_gradient * h, n * n) * delta_sq
        )
        if sensitivity <= 0:
            raise AssertionError("nonconstant PCC margin must have positive certificate sensitivity")
        ptr_score = max(Fraction(0), -certificate / sensitivity)
        if ptr_score > best_ptr_score:
            best_ptr_score = ptr_score
            best_ptr_radius = h

        witness_shift = sub_feature(
            scale_feature(Fraction(h), support_feature),
            prefix_features[h],
        )
        witness_summary = add_feature(summary, scale_feature(Fraction(1, n), witness_shift))
        witness_margin = oriented_margin(witness_summary, threshold, label)

        summary_box: list[RationalInterval] = []
        for coordinate in range(5):
            lower = summary[coordinate] + Fraction(
                h * domain_feature_min[coordinate] - coordinate_prefix_large[coordinate][h], n
            )
            upper = summary[coordinate] + Fraction(
                h * domain_feature_max[coordinate] - coordinate_prefix_small[coordinate][h], n
            )
            summary_box.append(RationalInterval(lower, upper))
        margin_box = pcc_margin_interval(summary_box, threshold)
        box_safe = margin_box.upper < 0 if label == "nonsignificant" else margin_box.lower > 0

        if first_uncertified is None and certificate >= 0:
            first_uncertified = h
        if first_box_uncertified is None and not box_safe:
            first_box_uncertified = h
        if first_witness is None and witness_margin >= 0:
            first_witness = h
            changed_indices = ordering[:h]
            linear_upper_witness = {
                "kind": "common_score_linear",
                "radius": h,
                "changed_indices": changed_indices,
                "removed_points": [
                    [fraction_bounds(data[index][0]), fraction_bounds(data[index][1])]
                    for index in changed_indices
                ],
                "replacement_point": [
                    fraction_bounds(support_point[0]),
                    fraction_bounds(support_point[1]),
                ],
                "result_label": decision_label(witness_summary, threshold),
                "oriented_margin": fraction_bounds(witness_margin),
            }

        rows.append(
            {
                "radius": h,
                "certificate": certificate,
                "witness_margin": witness_margin,
                "sensitivity": sensitivity,
                "ptr_score": ptr_score,
                "box_margin_lower": margin_box.lower,
                "box_margin_upper": margin_box.upper,
                "box_safe": box_safe,
            }
        )

    degeneracy_upper_witness = degeneracy_witness(data, finite_domain)
    nu = int(degeneracy_upper_witness["radius"])
    if first_uncertified is None:
        # If the requested scan stops before a failure, retain the one-sided result.
        rho_lower = limit + 1
    else:
        rho_lower = first_uncertified
    if first_box_uncertified is None:
        box_rho_lower = limit + 1
    else:
        box_rho_lower = first_box_uncertified
    taylor_rho_lower = rho_lower
    rho_lower = max(rho_lower, box_rho_lower)
    rho_upper = min(value for value in (first_witness, nu) if value is not None)
    if rho_lower > rho_upper and limit >= rho_upper:
        raise AssertionError((rho_lower, rho_upper, "certificate cannot exclude a real witness"))

    box_ptr_score = Fraction(max(0, box_rho_lower - 1))
    if box_ptr_score > best_ptr_score:
        best_ptr_score = box_ptr_score
        # The box score certifies every radius below its first possible
        # crossing, so this is the largest certified radius it contributes.
        best_ptr_radius = max(0, box_rho_lower - 1)

    if first_witness is not None and first_witness <= nu:
        if linear_upper_witness is None:
            raise AssertionError("missing serialized linear witness")
        upper_witness = linear_upper_witness
    else:
        upper_witness = degeneracy_upper_witness

    return CertificateProfile(
        label=label,
        threshold=threshold,
        rho_lower=rho_lower,
        rho_upper=rho_upper,
        dti_lower=max(0, rho_lower - 1),
        dti_upper=max(0, rho_upper - 1),
        ptr_score=best_ptr_score,
        ptr_radius=best_ptr_radius,
        box_dti_lower=max(0, box_rho_lower - 1),
        taylor_dti_lower=max(0, taylor_rho_lower - 1),
        degeneracy_radius=nu,
        witness_radius=first_witness,
        upper_witness=upper_witness,
        rows=tuple(rows),
    )


def exhaustive_finite_profile(
    data: Sequence[Point], threshold: Fraction, domain: Sequence[Point], maximum_radius: int
) -> tuple[int | None, dict[int, Fraction]]:
    """Exact decision radius and exact oriented maxima on a finite alphabet."""

    summary = mean_summary(data)
    label = decision_label(summary, threshold)
    if label not in {"significant", "nonsignificant"}:
        raise ValueError(label)
    n = len(data)
    layer_maxima: dict[int, Fraction] = {0: oriented_margin(summary, threshold, label)}
    for h in range(1, maximum_radius + 1):
        best: Fraction | None = None
        for indices in itertools.combinations(range(n), h):
            removed: Feature = (Fraction(0),) * 5  # type: ignore[assignment]
            for index in indices:
                removed = add_feature(removed, feature(data[index]))
            for replacements in itertools.product(domain, repeat=h):
                added: Feature = (Fraction(0),) * 5  # type: ignore[assignment]
                for point in replacements:
                    added = add_feature(added, feature(point))
                changed = add_feature(summary, scale_feature(Fraction(1, n), sub_feature(added, removed)))
                value = oriented_margin(changed, threshold, label)
                if best is None or value > best:
                    best = value
        if best is None:
            raise AssertionError(h)
        layer_maxima[h] = best
        if best >= 0:
            return h, layer_maxima
    return None, layer_maxima


def fraction_bounds(value: Fraction, digits: int = 12) -> dict[str, object]:
    quantum = Decimal(1).scaleb(-digits)
    numerator = Decimal(value.numerator)
    denominator = Decimal(value.denominator)
    with localcontext() as context:
        context.prec = max(50, digits + 25)
        context.rounding = ROUND_FLOOR
        lower = (numerator / denominator).quantize(quantum)
    with localcontext() as context:
        context.prec = max(50, digits + 25)
        context.rounding = ROUND_CEILING
        upper = (numerator / denominator).quantize(quantum)
    return {
        "numerator": value.numerator,
        "denominator": value.denominator,
        "decimal_lower": format(lower, "f"),
        "decimal_upper": format(upper, "f"),
        "float": float(value),
    }


def quantized_point(x: float, y: float, bounds: tuple[float, float, float, float], scale: int) -> Point:
    xlo, xhi, ylo, yhi = bounds
    x_clipped = min(xhi, max(xlo, float(x)))
    y_clipped = min(yhi, max(ylo, float(y)))
    x_normalized = 2.0 * (x_clipped - xlo) / (xhi - xlo) - 1.0
    y_normalized = 2.0 * (y_clipped - ylo) / (yhi - ylo) - 1.0
    return Fraction(round(x_normalized * scale), scale), Fraction(round(y_normalized * scale), scale)


def correlation_float(data: Sequence[Point]) -> float:
    summary = mean_summary(data)
    vx, vy, covariance = variance_components(summary)
    if vx <= 0 or vy <= 0:
        return math.nan
    return float(covariance) / math.sqrt(float(vx * vy))


def pcc_critical_value(n: int, alpha: float = 0.05) -> Fraction:
    critical_t = float(stats.t.ppf(1.0 - alpha / 2.0, n - 2))
    critical_r = math.sqrt(critical_t * critical_t / (critical_t * critical_t + n - 2))
    return Fraction(format(critical_r, ".12f"))


def exact_small_suite(quick: bool) -> tuple[list[dict[str, object]], dict[str, object]]:
    rng = random.Random(SEED)
    domain: tuple[Point, ...] = tuple(
        (Fraction(x), Fraction(y))
        for x, y in [
            (-1, -1),
            (-1, 0),
            (-1, 1),
            (0, -1),
            (0, 0),
            (0, 1),
            (1, -1),
            (1, 0),
            (1, 1),
        ]
    )
    target_cases = 12 if quick else 30
    cases: list[dict[str, object]] = []
    sensitivity_checks = 0
    combined_score_sensitivity_checks = 0
    maximum_sensitivity_ratio = 0.0
    attempts = 0
    while len(cases) < target_cases and attempts < 2000:
        attempts += 1
        data = tuple(rng.choice(domain) for _ in range(7))
        threshold = rng.choice((Fraction(1, 3), Fraction(1, 2), Fraction(2, 3)))
        label = decision_label(mean_summary(data), threshold)
        if label not in {"significant", "nonsignificant"}:
            continue
        exact_radius, maxima = exhaustive_finite_profile(data, threshold, domain, 3)
        if exact_radius is None:
            continue
        profile = certificate_profile(data, threshold, finite_domain=domain, maximum_radius=3)
        if not (profile.rho_lower <= exact_radius <= profile.rho_upper):
            raise AssertionError((profile, exact_radius))
        for row in profile.rows:
            h = int(row["radius"])
            if h in maxima and Fraction(row["certificate"]) < maxima[h]:
                raise AssertionError((h, row["certificate"], maxima[h]))
        if profile.ptr_score > exact_radius - 1:
            raise AssertionError((profile.ptr_score, exact_radius - 1))

        # Audit the explicit same-label sensitivity bound on random neighbors.
        for _ in range(4):
            index = rng.randrange(len(data))
            neighbor = list(data)
            neighbor[index] = rng.choice(domain)
            neighbor = tuple(neighbor)
            if decision_label(mean_summary(neighbor), threshold) != label:
                continue
            other = certificate_profile(neighbor, threshold, finite_domain=domain, maximum_radius=3)
            for left, right in zip(profile.rows, other.rows):
                bound = Fraction(left["sensitivity"])
                difference = abs(Fraction(left["certificate"]) - Fraction(right["certificate"]))
                if difference > bound:
                    raise AssertionError((difference, bound))
                sensitivity_checks += 1
                if bound > 0:
                    maximum_sensitivity_ratio = max(maximum_sensitivity_ratio, float(difference / bound))
            if abs(profile.ptr_score - other.ptr_score) > 1:
                raise AssertionError((profile.ptr_score, other.ptr_score))
            combined_score_sensitivity_checks += 1

        cases.append(
            {
                "case": len(cases),
                "label": label,
                "threshold": fraction_bounds(threshold),
                "exact_decision_radius": exact_radius,
                "exact_dti": exact_radius - 1,
                "certified_decision_radius": [profile.rho_lower, profile.rho_upper],
                "certified_dti": [profile.dti_lower, profile.dti_upper],
                "box_dti_lower": profile.box_dti_lower,
                "taylor_dti_lower": profile.taylor_dti_lower,
                "ptr_score": fraction_bounds(profile.ptr_score),
                "upper_witness": profile.upper_witness,
                "certificate_contains_exact": True,
            }
        )

    if len(cases) != target_cases:
        raise RuntimeError(f"generated only {len(cases)} exact cases")
    return cases, {
        "cases": len(cases),
        "all_intervals_contain_exact_dti": True,
        "all_radius_certificates_dominate_exact_maxima": True,
        "all_ptr_scores_below_exact_dti": True,
        "same_label_sensitivity_checks": sensitivity_checks,
        "combined_score_sensitivity_checks": combined_score_sensitivity_checks,
        "maximum_observed_sensitivity_to_bound_ratio": maximum_sensitivity_ratio,
    }


PUBLIC_BOUNDS = {
    "penguins": (150.0, 250.0, 2500.0, 6500.0),
    "auto_mpg": (40.0, 250.0, 5.0, 50.0),
    "wine": (8.0, 15.0, 0.0, 10.0),
    "concrete_slump": (100.0, 300.0, 0.0, 35.0),
    "nhanes": (10.0, 80.0, 70.0, 240.0),
}


def real_data_suite(cache: Path, quick: bool) -> list[dict[str, object]]:
    loaders = [load_penguins, load_auto_mpg, load_wine, load_concrete_slump]
    if not quick:
        loaders.append(load_nhanes)
    output: list[dict[str, object]] = []
    for loader in loaders:
        dataset = loader(cache)
        scale = 1_000_000
        data = tuple(
            quantized_point(x, y, PUBLIC_BOUNDS[dataset.key], scale)
            for x, y in zip(dataset.x, dataset.y)
        )
        threshold = pcc_critical_value(len(data))
        started = time.perf_counter()
        profile = certificate_profile(data, threshold)
        elapsed = time.perf_counter() - started
        clipped = sum(
            1
            for x, y in zip(dataset.x, dataset.y)
            if not (
                PUBLIC_BOUNDS[dataset.key][0] <= x <= PUBLIC_BOUNDS[dataset.key][1]
                and PUBLIC_BOUNDS[dataset.key][2] <= y <= PUBLIC_BOUNDS[dataset.key][3]
            )
        )
        output.append(
            {
                "key": dataset.key,
                "label": dataset.label,
                "source": dataset.source,
                "records": len(data),
                "public_bounds": PUBLIC_BOUNDS[dataset.key],
                "winsorized_records": clipped,
                "fixed_point_scale": scale,
                "correlation": correlation_float(data),
                "critical_abs_correlation": fraction_bounds(threshold),
                "base_decision": profile.label,
                "certified_decision_radius": [profile.rho_lower, profile.rho_upper],
                "certified_dti": [profile.dti_lower, profile.dti_upper],
                "interval_width": profile.dti_upper - profile.dti_lower,
                "box_dti_lower": profile.box_dti_lower,
                "taylor_dti_lower": profile.taylor_dti_lower,
                "ptr_score": fraction_bounds(profile.ptr_score),
                "ptr_radius": profile.ptr_radius,
                "degeneracy_radius": profile.degeneracy_radius,
                "linear_witness_radius": profile.witness_radius,
                "runtime_seconds": elapsed,
            }
        )
    return output


def scaling_suite(quick: bool) -> list[dict[str, object]]:
    rng = np.random.default_rng(SEED)
    sizes = [100, 1_000, 10_000] if quick else [100, 1_000, 10_000, 100_000]
    rows: list[dict[str, object]] = []
    for n in sizes:
        x = rng.normal(size=n)
        y = 0.3 * x + math.sqrt(1.0 - 0.3**2) * rng.normal(size=n)
        x = np.clip(x / 3.0, -1.0, 1.0)
        y = np.clip(y / 3.0, -1.0, 1.0)
        scale = 100_000
        data = tuple(
            (Fraction(round(float(a) * scale), scale), Fraction(round(float(b) * scale), scale))
            for a, b in zip(x, y)
        )
        base_r = abs(correlation_float(data))
        threshold = Fraction(format(min(0.95, base_r + 0.05), ".8f"))
        started = time.perf_counter()
        profile = certificate_profile(data, threshold)
        elapsed = time.perf_counter() - started
        rows.append(
            {
                "records": n,
                "correlation": base_r,
                "threshold": float(threshold),
                "certified_dti": [profile.dti_lower, profile.dti_upper],
                "interval_width": profile.dti_upper - profile.dti_lower,
                "box_dti_lower": profile.box_dti_lower,
                "taylor_dti_lower": profile.taylor_dti_lower,
                "ptr_score": float(profile.ptr_score),
                "runtime_seconds": elapsed,
            }
        )
    return rows


def ptr_release_probability(score: float, epsilon: float, delta: float) -> float:
    exponent = epsilon * score - math.log(1.0 / delta)
    if exponent <= 0:
        return 0.5 * math.exp(exponent)
    return 1.0 - 0.5 * math.exp(-exponent)


def make_figure(
    exact_cases: Sequence[dict[str, object]],
    real_rows: Sequence[dict[str, object]],
    scaling_rows: Sequence[dict[str, object]],
    output: Path,
) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(10.2, 7.0))

    axis = axes[0, 0]
    exact = np.asarray([row["exact_dti"] for row in exact_cases], dtype=float)
    lower = np.asarray([row["certified_dti"][0] for row in exact_cases], dtype=float)
    upper = np.asarray([row["certified_dti"][1] for row in exact_cases], dtype=float)
    axis.errorbar(
        exact,
        (lower + upper) / 2,
        yerr=np.vstack(((lower + upper) / 2 - lower, upper - (lower + upper) / 2)),
        fmt="o",
        color="#365c8d",
        ecolor="#8da0cb",
        capsize=3,
        markersize=4,
    )
    limit = max(3.0, float(max(upper.max(), exact.max())))
    axis.plot([0, limit], [0, limit], color="0.45", linestyle="--", linewidth=1)
    axis.set_xlabel("exact finite-alphabet DTI")
    axis.set_ylabel("certified DTI interval")
    axis.set_title("(a) Exact small-instance coverage")

    axis = axes[0, 1]
    labels = [str(row["label"]) for row in real_rows]
    y_positions = np.arange(len(labels))
    low = np.asarray([row["certified_dti"][0] for row in real_rows], dtype=float)
    high = np.asarray([row["certified_dti"][1] for row in real_rows], dtype=float)
    axis.hlines(y_positions, low, high, color="#8da0cb", linewidth=5)
    axis.scatter(low, y_positions, color="#1b9e77", marker="|", s=120, label="certified lower")
    axis.scatter(high, y_positions, color="#d95f02", marker="|", s=120, label="witness upper")
    axis.set_yticks(y_positions, labels)
    axis.set_xlabel("replacement DTI")
    axis.set_title("(b) Public-data certificates")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[1, 0]
    sizes = np.asarray([row["records"] for row in scaling_rows], dtype=float)
    runtimes = np.asarray([row["runtime_seconds"] for row in scaling_rows], dtype=float)
    axis.loglog(sizes, runtimes, color="#7570b3", marker="o")
    reference = runtimes[0] * (sizes * np.log2(sizes)) / (sizes[0] * np.log2(sizes[0]))
    axis.loglog(sizes, reference, color="0.55", linestyle="--", label=r"$n\log n$ reference")
    axis.set_xlabel("records")
    axis.set_ylabel("wall time (seconds)")
    axis.set_title("(c) Exact-rational prototype scaling")
    axis.legend(frameon=False, fontsize=8)

    axis = axes[1, 1]
    epsilon_grid = np.asarray([0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    delta = 1e-6
    for row in real_rows:
        score = float(row["ptr_score"]["float"])
        probabilities = [ptr_release_probability(score, epsilon, delta) for epsilon in epsilon_grid]
        axis.plot(epsilon_grid, probabilities, marker="o", markersize=3, label=str(row["label"]))
    axis.set_xscale("log", base=2)
    axis.set_ylim(-0.02, 1.02)
    axis.set_xlabel(r"privacy budget $\epsilon$")
    axis.set_ylabel("PTR release probability")
    axis.set_title(r"(d) Certified PTR utility ($\delta=10^{-6}$)")
    axis.legend(frameon=False, fontsize=7, ncol=2)

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        figure.savefig(output.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/venue-suite/fast-dti-certificate"),
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    exact_cases, exact_summary = exact_small_suite(args.quick)
    real_rows = real_data_suite(args.cache, args.quick)
    scaling_rows = scaling_suite(args.quick)
    make_figure(exact_cases, real_rows, scaling_rows, args.output / "fast_dti_certificate")

    release_grid = []
    for row in real_rows:
        for epsilon in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            release_grid.append(
                {
                    "dataset": row["key"],
                    "epsilon": epsilon,
                    "delta": 1e-6,
                    "release_probability": ptr_release_probability(
                        float(row["ptr_score"]["float"]), epsilon, 1e-6
                    ),
                }
            )

    artifact = {
        "schema_version": 1,
        "seed": SEED,
        "method": {
            "summary": "exact-rational sorted-score Taylor and adjacency-coherent moment-box certificates",
            "record_domain": "publicly normalized and winsorized [-1,1]^2",
            "pcc_margin": "covariance^2 - threshold^2 variance_x variance_y",
            "global_gradient_norm_squared_bound": 38,
            "global_hessian_operator_norm_bound": 16,
            "box_feature_diameter_squared_bound": 14,
            "box_certificate_sensitivity": "48/n + 224h/n^2",
            "ptr_score": "maximum of the normalized Taylor score and the moment-box outer DTI; globally 1-Lipschitz",
            "rounding": "all safety comparisons are exact rational; displayed decimals are directed outward",
            "undefined_convention": "zero variance and exact threshold equality are nonreleasable boundary states",
        },
        "exact_validation": {"summary": exact_summary, "cases": exact_cases},
        "real_data": real_rows,
        "scaling": scaling_rows,
        "ptr_release_grid": release_grid,
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": version("scipy"),
            "matplotlib": matplotlib.__version__,
        },
    }
    (args.output / "fast_dti_certificate.json").write_text(json.dumps(artifact, indent=2) + "\n")
    (args.output / "environment.json").write_text(
        json.dumps(artifact["environment"], indent=2) + "\n"
    )
    print(json.dumps({
        "exact": exact_summary,
        "real_datasets": len(real_rows),
        "largest_n": max(row["records"] for row in scaling_rows),
        "largest_runtime_seconds": max(row["runtime_seconds"] for row in scaling_rows),
    }, indent=2))


if __name__ == "__main__":
    main()
