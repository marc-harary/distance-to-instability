#!/usr/bin/env sage -python
"""Certified comparison of exact statistic endpoints with test boundaries.

The module joins an exact rational or real-algebraic statistic endpoint to the
Arb tail functions in ``validated_distribution_boundaries.py``.  It never
decides from a midpoint: at each precision it evaluates the endpoint as a real
ball, propagates that ball through the tail function, and returns a strict
comparison only when the complete output ball lies on one side of ``alpha``.

For a reachable statistic interval [L,U] and a decreasing upper-tail map, the
public ``classify_reachable_interval`` function returns one of

* ``all_significant``: tail(L) < alpha;
* ``all_nonsignificant``: tail(U) > alpha;
* ``crosses_boundary``: tail(L) > alpha > tail(U); or
* ``boundary_equal_or_unresolved``.

The last state is deliberate.  It covers exact boundary equality and the case
where the declared precision budget is insufficient; neither is silently
rounded into a decision.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

HERE = Path(__file__).resolve()
EXPERIMENTS = HERE.parents[2]
if str(EXPERIMENTS) not in sys.path:
    sys.path.insert(0, str(EXPERIMENTS))

from sage.all import AA, QQ, PolynomialRing, RealBallField

from validated_distribution_boundaries import (
    chi_square_upper_tail,
    f_upper_tail,
    normal_two_sided_tail,
    student_t_two_sided_tail,
)


Tail = Callable[[object, object], object]


def rational_text(value: object) -> str:
    value = QQ(value)
    if value.denominator() == 1:
        return str(value.numerator())
    return f"{value.numerator()}/{value.denominator()}"


@dataclass(frozen=True)
class ExactEndpoint:
    """A rational or real-algebraic endpoint with arbitrarily refinable balls."""

    value: object
    source: str

    @classmethod
    def rational(cls, value: object) -> "ExactEndpoint":
        return cls(QQ(value), "rational")

    @classmethod
    def algebraic_root(
        cls,
        polynomial: str,
        isolating_interval: tuple[object, object],
    ) -> "ExactEndpoint":
        ring = PolynomialRing(QQ, "x")
        parsed = ring(polynomial)
        low, high = map(QQ, isolating_interval)
        roots = [root for root, _ in parsed.roots(ring=AA) if low <= root <= high]
        if len(roots) != 1:
            raise ValueError(
                "isolating interval must contain exactly one real root; "
                f"found {len(roots)}"
            )
        return cls(roots[0], "real-algebraic")

    def ball(self, precision: int):
        return RealBallField(precision)(self.value)

    def record(self) -> dict[str, object]:
        if self.source == "rational":
            return {"kind": self.source, "value": rational_text(self.value)}
        value = AA(self.value)
        return {
            "kind": self.source,
            "decimal_interval": str(value),
            "minimal_polynomial": str(value.minpoly()),
        }


def default_precisions() -> tuple[int, ...]:
    return (96, 192, 384, 768, 1536, 3072)


def compare_tail_at_endpoint(
    tail: Tail,
    endpoint: ExactEndpoint,
    alpha: object,
    precisions: Iterable[int] = default_precisions(),
) -> dict[str, object]:
    """Certify ``tail(endpoint)`` relative to ``alpha`` or return unresolved."""

    alpha = QQ(alpha)
    attempts = []
    for precision in precisions:
        precision = int(precision)
        if precision < 32:
            raise ValueError("ball precision must be at least 32 bits")
        field = RealBallField(precision)
        endpoint_ball = field(endpoint.value)
        if endpoint_ball.lower() < 0:
            raise ValueError("certified test-statistic endpoints must be nonnegative")
        tail_ball = tail(endpoint_ball, field)
        alpha_ball = field(alpha)
        attempt = {
            "precision_bits": precision,
            "endpoint_ball": str(endpoint_ball),
            "tail_ball": str(tail_ball),
            "tail_lower": str(tail_ball.lower()),
            "tail_upper": str(tail_ball.upper()),
        }
        attempts.append(attempt)
        if tail_ball.upper() < alpha_ball.lower():
            return {
                "relation": "tail_below_alpha",
                "certified": True,
                "endpoint": endpoint.record(),
                "alpha": rational_text(alpha),
                "attempts": attempts,
            }
        if tail_ball.lower() > alpha_ball.upper():
            return {
                "relation": "tail_above_alpha",
                "certified": True,
                "endpoint": endpoint.record(),
                "alpha": rational_text(alpha),
                "attempts": attempts,
            }
    return {
        "relation": "boundary_equal_or_unresolved",
        "certified": False,
        "endpoint": endpoint.record(),
        "alpha": rational_text(alpha),
        "attempts": attempts,
    }


def classify_reachable_interval(
    tail: Tail,
    lower: ExactEndpoint,
    upper: ExactEndpoint,
    alpha: object,
    precisions: Iterable[int] = default_precisions(),
) -> dict[str, object]:
    """Classify a nonnegative reachable interval for a decreasing tail map."""

    if AA(lower.value) > AA(upper.value):
        raise ValueError("reachable interval endpoints are reversed")
    precisions = tuple(precisions)
    lower_result = compare_tail_at_endpoint(tail, lower, alpha, precisions)
    upper_result = compare_tail_at_endpoint(tail, upper, alpha, precisions)
    low_relation = lower_result["relation"]
    high_relation = upper_result["relation"]
    if low_relation == "tail_below_alpha":
        classification = "all_significant"
        certified = True
    elif high_relation == "tail_above_alpha":
        classification = "all_nonsignificant"
        certified = True
    elif (
        low_relation == "tail_above_alpha"
        and high_relation == "tail_below_alpha"
    ):
        classification = "crosses_boundary"
        certified = True
    else:
        classification = "boundary_equal_or_unresolved"
        certified = False
    return {
        "classification": classification,
        "certified": certified,
        "alpha": rational_text(alpha),
        "lower": lower_result,
        "upper": upper_result,
    }


def tail_from_case(case: dict[str, object]) -> Tail:
    name = case["name"]
    parameters = case["parameters"]
    if name == "two-sided normal":
        return lambda point, field: normal_two_sided_tail(point, field)
    if name == "two-sided Student t":
        degrees = int(parameters["degrees_of_freedom"])
        return lambda point, field: student_t_two_sided_tail(
            point, degrees, field
        )
    if name == "chi-square upper tail":
        degrees = int(parameters["degrees_of_freedom"])
        return lambda point, field: chi_square_upper_tail(point, degrees, field)
    if name == "F upper tail":
        numerator = int(parameters["numerator_degrees_of_freedom"])
        denominator = int(parameters["denominator_degrees_of_freedom"])
        return lambda point, field: f_upper_tail(
            point, numerator, denominator, field
        )
    raise ValueError(f"unsupported certified distribution case: {name}")


def synthetic_equality_tail(point, field):
    return field(1) / (field(1) + field(point))


def exercise_pipeline(cutoffs: dict[str, object]) -> dict[str, object]:
    cutoff_checks = []
    for case in cutoffs["cases"]:
        tail = tail_from_case(case)
        alpha = QQ(case["upper_tail_probability"])
        low_text, high_text = case["quantile_interval"]
        low = ExactEndpoint.rational(QQ(low_text))
        high = ExactEndpoint.rational(QQ(high_text))
        low_comparison = compare_tail_at_endpoint(tail, low, alpha)
        high_comparison = compare_tail_at_endpoint(tail, high, alpha)
        interval = classify_reachable_interval(tail, low, high, alpha)
        if low_comparison["relation"] != "tail_above_alpha":
            raise AssertionError("lower cutoff endpoint was not certified above alpha")
        if high_comparison["relation"] != "tail_below_alpha":
            raise AssertionError("upper cutoff endpoint was not certified below alpha")
        if interval["classification"] != "crosses_boundary":
            raise AssertionError("cutoff bracket was not certified to cross")
        cutoff_checks.append(
            {
                "name": case["name"],
                "parameters": case["parameters"],
                "alpha": rational_text(alpha),
                "lower_relation": low_comparison["relation"],
                "upper_relation": high_comparison["relation"],
                "interval_classification": interval["classification"],
                "comparison_precision_bits": max(
                    low_comparison["attempts"][-1]["precision_bits"],
                    high_comparison["attempts"][-1]["precision_bits"],
                ),
            }
        )

    algebraic_examples = []
    examples = [
        (
            "normal at sqrt(2)",
            lambda point, field: normal_two_sided_tail(point, field),
            "x^2 - 2",
            (QQ(1), QQ(2)),
        ),
        (
            "Student t(10) at sqrt(5)",
            lambda point, field: student_t_two_sided_tail(point, 10, field),
            "x^2 - 5",
            (QQ(2), QQ(3)),
        ),
        (
            "chi-square(2) at sqrt(2)",
            lambda point, field: chi_square_upper_tail(point, 2, field),
            "x^2 - 2",
            (QQ(1), QQ(2)),
        ),
        (
            "F(2,10) at sqrt(5)",
            lambda point, field: f_upper_tail(point, 2, 10, field),
            "x^2 - 5",
            (QQ(2), QQ(3)),
        ),
    ]
    for name, tail, polynomial, interval in examples:
        endpoint = ExactEndpoint.algebraic_root(polynomial, interval)
        result = compare_tail_at_endpoint(tail, endpoint, QQ((1, 20)))
        if not result["certified"]:
            raise AssertionError(f"algebraic example did not separate: {name}")
        algebraic_examples.append(
            {
                "name": name,
                "relation": result["relation"],
                "endpoint": result["endpoint"],
                "precision_bits": result["attempts"][-1]["precision_bits"],
            }
        )

    equality = compare_tail_at_endpoint(
        synthetic_equality_tail,
        ExactEndpoint.rational(1),
        QQ((1, 2)),
        (64, 128, 256, 512),
    )
    if equality["relation"] != "boundary_equal_or_unresolved":
        raise AssertionError("exact equality was incorrectly classified")

    return {
        "schema_version": 1,
        "guarantee": (
            "strict decisions use complete Arb enclosures; equality or an "
            "exhausted precision budget returns an explicit unresolved state"
        ),
        "summary": {
            "cutoff_cases": len(cutoff_checks),
            "strict_endpoint_comparisons": 2 * len(cutoff_checks),
            "certified_crossing_intervals": sum(
                row["interval_classification"] == "crosses_boundary"
                for row in cutoff_checks
            ),
            "real_algebraic_examples": len(algebraic_examples),
            "real_algebraic_examples_certified": len(algebraic_examples),
            "exact_equality_returned_unresolved": True,
            "maximum_precision_bits": max(
                row["comparison_precision_bits"] for row in cutoff_checks
            ),
        },
        "cutoff_checks": cutoff_checks,
        "real_algebraic_examples": algebraic_examples,
        "equality_check": equality,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cutoffs",
        type=Path,
        default=Path(
            "experiments/results/venue-suite/validated-distributions/"
            "validated_distribution_boundaries.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "experiments/research/certified-boundaries/"
            "certified_endpoint_comparison.json"
        ),
    )
    args = parser.parse_args()
    results = exercise_pipeline(json.loads(args.cutoffs.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
