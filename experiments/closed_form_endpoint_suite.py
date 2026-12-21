#!/usr/bin/env python3
"""Exact endpoint anchors for statistics with closed-form addition layers.

This suite is deliberately independent of floating-point optimization.  It
uses ``fractions.Fraction`` to certify bounded-addition endpoints for the mean
and centered sum of squares, exhaustively checks the endpoint constructions,
and embeds the exact one-record PCC certificate.  The resulting JSON is meant
to be the first artifact checked in every cloud run: numerical and relaxed
solvers should agree with these anchors whenever they specialize to the same
instances.
"""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import random
import time
from fractions import Fraction
from pathlib import Path

from certified_pcc_endpoint import build_certificate


SEED = 20261118
LOWER = Fraction(-1)
UPPER = Fraction(1)


def fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def centered_sum_squares(values: tuple[Fraction, ...]) -> Fraction:
    if not values:
        return Fraction()
    mean = sum(values, Fraction()) / len(values)
    return sum(((value - mean) ** 2 for value in values), Fraction())


def mean_addition_bounds(
    values: tuple[Fraction, ...], q: int
) -> tuple[Fraction, Fraction]:
    if q < 0:
        raise ValueError("q must be nonnegative")
    mass = len(values) + q
    if mass == 0:
        raise ValueError("the combined dataset must be nonempty")
    total = sum(values, Fraction())
    return (total + q * LOWER) / mass, (total + q * UPPER) / mass


def variance_addition_bounds(
    values: tuple[Fraction, ...], q: int
) -> tuple[Fraction, Fraction, int]:
    """Return exact min/max combined centered SS and a maximizing endpoint count."""
    if not values:
        raise ValueError("the retained dataset must be nonempty")
    if q < 0:
        raise ValueError("q must be nonnegative")
    retained_ss = centered_sum_squares(values)
    if q == 0:
        return retained_ss, retained_ss, 0
    m = len(values)
    retained_mean = sum(values, Fraction()) / m
    candidates: list[tuple[Fraction, int]] = []
    for upper_count in range(q + 1):
        lower_count = q - upper_count
        batch_mean = (upper_count * UPPER + lower_count * LOWER) / q
        within = Fraction(upper_count * lower_count, q) * (UPPER - LOWER) ** 2
        merge = Fraction(m * q, m + q) * (batch_mean - retained_mean) ** 2
        candidates.append((retained_ss + within + merge, upper_count))
    maximum, maximizing_count = max(candidates)
    # The retained mean lies in the box, so q coincident additions at that mean
    # attain the lower endpoint exactly.
    return retained_ss, maximum, maximizing_count


def verify_mean_case(values: tuple[Fraction, ...], q: int) -> dict[str, str | int]:
    low, high = mean_addition_bounds(values, q)
    constructed_low = sum(values + (LOWER,) * q, Fraction()) / (len(values) + q)
    constructed_high = sum(values + (UPPER,) * q, Fraction()) / (len(values) + q)
    assert constructed_low == low
    assert constructed_high == high
    return {
        "retained_count": len(values),
        "q": q,
        "minimum": fraction_text(low),
        "maximum": fraction_text(high),
    }


def verify_variance_case(values: tuple[Fraction, ...], q: int) -> dict[str, str | int]:
    low, high, maximizing_count = variance_addition_bounds(values, q)
    retained_mean = sum(values, Fraction()) / len(values)
    constructed_low = centered_sum_squares(values + (retained_mean,) * q)
    assert constructed_low == low

    endpoint_values = []
    for additions in itertools.product((LOWER, UPPER), repeat=q):
        endpoint_values.append(centered_sum_squares(values + additions))
    assert max(endpoint_values) == high
    return {
        "retained_count": len(values),
        "q": q,
        "minimum_centered_ss": fraction_text(low),
        "maximum_centered_ss": fraction_text(high),
        "maximizing_upper_endpoint_count": maximizing_count,
    }


def random_rational_dataset(rng: random.Random, count: int) -> tuple[Fraction, ...]:
    denominator = rng.choice((2, 3, 4, 5, 8))
    return tuple(
        Fraction(rng.randint(-denominator, denominator), denominator)
        for _ in range(count)
    )


def build_suite(seed: int = SEED) -> dict[str, object]:
    rng = random.Random(seed)
    mean_cases: list[dict[str, str | int]] = []
    variance_cases: list[dict[str, str | int]] = []
    started = time.perf_counter()
    for _ in range(200):
        values = random_rational_dataset(rng, rng.randint(3, 12))
        q = rng.randint(1, 8)
        mean_cases.append(verify_mean_case(values, q))
        variance_cases.append(verify_variance_case(values, q))

    pcc = build_certificate()
    assert pcc["minimum"]["correlation"] == "-sqrt(3/136)"
    assert pcc["maximum"]["correlation"] == "sqrt(19/28)"
    return {
        "schema_version": 1,
        "seed": seed,
        "arithmetic": "Python Fraction; no floating-point comparisons",
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "summary": {
            "mean_certificates": len(mean_cases),
            "variance_certificates": len(variance_cases),
            "pcc_candidates": pcc["coverage"]["candidate_count"],
            "all_exact_checks_passed": True,
        },
        "mean_cases": mean_cases,
        "variance_cases": variance_cases,
        "pcc_certificate": pcc,
        "seconds": time.perf_counter() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/venue-suite/closed_form_endpoints.json"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    result = build_suite(args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
