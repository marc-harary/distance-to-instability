#!/usr/bin/env python3
"""Certified normal, chi-square, Student-t, and low-df F boundaries.

Run with Sage.  All special-function evaluations use Arb real-ball arithmetic.
Quantiles are isolated by monotone bisection with exact dyadic endpoints; a
comparison is accepted only when the complete Arb ball lies on one side of the
target probability.  The Student-t implementation evaluates its regularized
incomplete beta expression by an exact half-step recurrence.  The F cases
cover numerator degrees of freedom one and two, which include coefficient and
two-predictor OLS tests.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sage.all import QQ, RealBallField


def rational_text(value) -> str:
    value = QQ(value)
    return str(value.numerator()) if value.denominator() == 1 else f"{value.numerator()}/{value.denominator()}"


def ball_record(ball) -> dict[str, str]:
    return {
        "ball": str(ball),
        "lower": str(ball.lower()),
        "upper": str(ball.upper()),
    }


def beta_x_a_half(x, a, field):
    """Return B_x(a,1/2) for positive integer or half-integer a."""
    a = QQ(a)
    half = QQ((1, 2))
    if a.denominator() not in (1, 2) or a < half:
        raise ValueError("a must be a positive integer or half-integer")
    one = field(1)
    if a.denominator() == 1:
        current = QQ(1)
        value = 2 * (one - (one - x).sqrt())
    else:
        current = half
        value = 2 * x.sqrt().arcsin()
    while current < a:
        if current.denominator() == 1:
            power = x ** int(current)
        else:
            power = (x ** int(current - half)) * x.sqrt()
        value = (
            field(current) / field(current + half) * value
            - power * (one - x).sqrt() / field(current + half)
        )
        current += 1
    return value


def student_t_two_sided_tail(value, degrees, field):
    degrees = int(degrees)
    t = abs(field(value))
    x = field(degrees) / (field(degrees) + t * t)
    a = QQ((degrees, 2))
    return beta_x_a_half(x, a, field) / field(a).beta(field(QQ((1, 2))))


def normal_two_sided_tail(value, field):
    argument = abs(field(value)) / field(2).sqrt()
    return field(1) - argument.erf()


def chi_square_upper_tail(value, degrees, field):
    shape = field(QQ((int(degrees), 2)))
    return shape.gamma_inc(field(value) / 2) / shape.gamma()


def f_upper_tail(value, numerator_df, denominator_df, field):
    numerator_df = int(numerator_df)
    denominator_df = int(denominator_df)
    statistic = field(value)
    if numerator_df == 1:
        return student_t_two_sided_tail(statistic.sqrt(), denominator_df, field)
    if numerator_df == 2:
        ratio = field(denominator_df) / (
            field(denominator_df) + 2 * statistic
        )
        exponent = QQ((denominator_df, 2))
        if exponent.denominator() == 1:
            return ratio ** int(exponent)
        return (ratio ** int(exponent - QQ((1, 2)))) * ratio.sqrt()
    raise ValueError("certified F implementation currently supports numerator df 1 or 2")


def compare_tail(tail, point, target, precision=192) -> int:
    """Return +1 if tail(point)>target and -1 if it is smaller."""
    target = QQ(target)
    for bits in (precision, 2 * precision, 4 * precision, 8 * precision):
        field = RealBallField(bits)
        enclosure = tail(field(QQ(point)), field)
        target_real = field(target)
        if enclosure.lower() > target_real.upper():
            return 1
        if enclosure.upper() < target_real.lower():
            return -1
    raise ArithmeticError("ball comparison did not separate at maximum precision")


def isolate_quantile(tail, target, steps=90) -> tuple[object, object]:
    target = QQ(target)
    low = QQ(0)
    high = QQ(1)
    while compare_tail(tail, high, target) > 0:
        high *= 2
    for _ in range(steps):
        middle = (low + high) / 2
        comparison = compare_tail(tail, middle, target)
        if comparison > 0:
            low = middle
        else:
            high = middle
    if compare_tail(tail, low, target) <= 0 or compare_tail(tail, high, target) >= 0:
        raise AssertionError("invalid quantile bracket")
    return low, high


def certificate(name, parameters, tail, alpha, steps) -> dict[str, object]:
    low, high = isolate_quantile(tail, alpha, steps)
    field = RealBallField(256)
    low_tail = tail(field(low), field)
    high_tail = tail(field(high), field)
    return {
        "name": name,
        "parameters": parameters,
        "upper_tail_probability": rational_text(alpha),
        "quantile_interval": [rational_text(low), rational_text(high)],
        "interval_width": rational_text(high - low),
        "decimal_interval": [str(field(low)), str(field(high))],
        "tail_at_lower_endpoint": ball_record(low_tail),
        "tail_at_upper_endpoint": ball_record(high_tail),
        "certified_order": "tail(lower)>alpha>tail(upper)",
    }


def run(steps: int) -> dict[str, object]:
    cases = []
    for alpha in (QQ((1, 20)), QQ((1, 100))):
        cases.append(
            certificate(
                "two-sided normal",
                {},
                lambda point, field: normal_two_sided_tail(point, field),
                alpha,
                steps,
            )
        )
        for degrees in (5, 10, 30):
            cases.append(
                certificate(
                    "two-sided Student t",
                    {"degrees_of_freedom": degrees},
                    lambda point, field, degrees=degrees: student_t_two_sided_tail(
                        point, degrees, field
                    ),
                    alpha,
                    steps,
                )
            )
        for degrees in (1, 2, 5, 10):
            cases.append(
                certificate(
                    "chi-square upper tail",
                    {"degrees_of_freedom": degrees},
                    lambda point, field, degrees=degrees: chi_square_upper_tail(
                        point, degrees, field
                    ),
                    alpha,
                    steps,
                )
            )
        for numerator, denominator in ((1, 5), (1, 10), (2, 5), (2, 10), (2, 30)):
            cases.append(
                certificate(
                    "F upper tail",
                    {
                        "numerator_degrees_of_freedom": numerator,
                        "denominator_degrees_of_freedom": denominator,
                    },
                    lambda point, field, numerator=numerator, denominator=denominator: f_upper_tail(
                        point, numerator, denominator, field
                    ),
                    alpha,
                    steps,
                )
            )
    return {
        "schema_version": 1,
        "arithmetic": "Sage RealBallField (Arb) with exact dyadic bisection endpoints",
        "guarantee": "every reported quantile interval is a directed-rounding enclosure",
        "bisection_steps": steps,
        "summary": {
            "certificates": len(cases),
            "normal": sum(case["name"] == "two-sided normal" for case in cases),
            "student_t": sum(case["name"] == "two-sided Student t" for case in cases),
            "chi_square": sum(case["name"] == "chi-square upper tail" for case in cases),
            "f": sum(case["name"] == "F upper tail" for case in cases),
            "all_order_checks_passed": all(
                case["certified_order"] == "tail(lower)>alpha>tail(upper)"
                for case in cases
            ),
        },
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/venue-results/validated-distributions/validated_distribution_boundaries.json"),
    )
    parser.add_argument("--steps", type=int, default=90)
    args = parser.parse_args()
    results = run(args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
