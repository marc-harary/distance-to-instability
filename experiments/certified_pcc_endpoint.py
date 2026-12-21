#!/usr/bin/env python3
"""Produce a dependency-free exact certificate for one PCC addition problem.

The instance has rational data, a rational box, and one added record.  The
four corners and the admissible stationary point on each edge are enumerated
with ``fractions.Fraction``.  Candidate correlations are compared without
floating point by their signs and squared rational values.  Decimal intervals
are display-only rational isolating intervals; they are not used to choose the
endpoints.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from functools import cmp_to_key
from math import isqrt
from pathlib import Path


Point = tuple[Fraction, Fraction]

DATA: tuple[Point, ...] = (
    (Fraction(-1), Fraction(-1)),
    (Fraction(-1), Fraction(0)),
    (Fraction(-1, 2), Fraction(0)),
    (Fraction(0), Fraction(1)),
    (Fraction(-1, 2), Fraction(1)),
)
BOX = (Fraction(-1), Fraction(1), Fraction(-1), Fraction(1))


def fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def point_json(point: Point) -> list[str]:
    return [fraction_text(point[0]), fraction_text(point[1])]


def centered_moments(points: tuple[Point, ...]) -> tuple[Fraction, ...]:
    count = len(points)
    mean_x = sum((point[0] for point in points), Fraction()) / count
    mean_y = sum((point[1] for point in points), Fraction()) / count
    q_x = sum(((point[0] - mean_x) ** 2 for point in points), Fraction())
    q_y = sum(((point[1] - mean_y) ** 2 for point in points), Fraction())
    q_xy = sum(
        ((point[0] - mean_x) * (point[1] - mean_y) for point in points),
        Fraction(),
    )
    return mean_x, mean_y, q_x, q_y, q_xy


def candidate_score(point: Point) -> dict[str, object]:
    _, _, q_x, q_y, q_xy = centered_moments(DATA + (point,))
    squared = q_xy * q_xy / (q_x * q_y)
    sign = 1 if q_xy > 0 else -1 if q_xy < 0 else 0
    return {
        "point": point,
        "q_x": q_x,
        "q_y": q_y,
        "q_xy": q_xy,
        "sign": sign,
        "squared_correlation": squared,
    }


def compare_scores(left: dict[str, object], right: dict[str, object]) -> int:
    left_sign = int(left["sign"])
    right_sign = int(right["sign"])
    if left_sign != right_sign:
        return -1 if left_sign < right_sign else 1
    if left_sign == 0:
        return 0
    left_squared = left["squared_correlation"]
    right_squared = right["squared_correlation"]
    assert isinstance(left_squared, Fraction) and isinstance(right_squared, Fraction)
    ordinary = (left_squared > right_squared) - (left_squared < right_squared)
    return ordinary if left_sign > 0 else -ordinary


def sqrt_interval(value: Fraction, digits: int = 12) -> tuple[Fraction, Fraction]:
    numerator_root = isqrt(value.numerator)
    denominator_root = isqrt(value.denominator)
    if numerator_root**2 == value.numerator and denominator_root**2 == value.denominator:
        exact = Fraction(numerator_root, denominator_root)
        return exact, exact
    scale = 10**digits
    lower_numerator = isqrt(value.numerator * scale * scale // value.denominator)
    while Fraction((lower_numerator + 1) ** 2, scale * scale) <= value:
        lower_numerator += 1
    while Fraction(lower_numerator**2, scale * scale) > value:
        lower_numerator -= 1
    return Fraction(lower_numerator, scale), Fraction(lower_numerator + 1, scale)


def signed_interval(sign: int, squared: Fraction) -> tuple[Fraction, Fraction]:
    low, high = sqrt_interval(squared)
    if sign < 0:
        return -high, -low
    if sign == 0:
        return Fraction(), Fraction()
    return low, high


def correlation_expression(sign: int, squared: Fraction) -> str:
    if sign == 0:
        return "0"
    prefix = "-" if sign < 0 else ""
    return f"{prefix}sqrt({fraction_text(squared)})"


def enumerate_candidates() -> list[dict[str, object]]:
    x_low, x_high, y_low, y_high = BOX
    mean_x, mean_y, q_x, q_y, q_xy = centered_moments(DATA)
    assert q_x > 0 and q_y > 0 and q_xy != 0 and q_xy * q_xy < q_x * q_y

    labelled: dict[Point, list[str]] = {}

    def add(label: str, point: Point) -> None:
        labelled.setdefault(point, []).append(label)

    for x_label, x in (("left", x_low), ("right", x_high)):
        for y_label, y in (("bottom", y_low), ("top", y_high)):
            add(f"corner:{x_label}-{y_label}", (x, y))

    # On a horizontal edge, d r / d x = 0 reduces exactly to
    # (y-mean_y) Q_x - Q_xy (x-mean_x) = 0.  The vertical formula is symmetric.
    for label, y in (("edge:bottom", y_low), ("edge:top", y_high)):
        x = mean_x + q_x * (y - mean_y) / q_xy
        if x_low <= x <= x_high:
            add(label, (x, y))
    for label, x in (("edge:left", x_low), ("edge:right", x_high)):
        y = mean_y + q_y * (x - mean_x) / q_xy
        if y_low <= y <= y_high:
            add(label, (x, y))

    candidates: list[dict[str, object]] = []
    for point, labels in labelled.items():
        score = candidate_score(point)
        score["labels"] = labels
        candidates.append(score)
    return sorted(candidates, key=cmp_to_key(compare_scores))


def score_json(score: dict[str, object]) -> dict[str, object]:
    squared = score["squared_correlation"]
    assert isinstance(squared, Fraction)
    sign = int(score["sign"])
    low, high = signed_interval(sign, squared)
    return {
        "labels": score["labels"],
        "point": point_json(score["point"]),
        "q_x": fraction_text(score["q_x"]),
        "q_y": fraction_text(score["q_y"]),
        "q_xy": fraction_text(score["q_xy"]),
        "correlation": correlation_expression(sign, squared),
        "squared_correlation": fraction_text(squared),
        "isolating_interval": [fraction_text(low), fraction_text(high)],
    }


def build_certificate() -> dict[str, object]:
    candidates = enumerate_candidates()
    minimum = candidates[0]
    maximum = candidates[-1]
    maximum_ties = [candidate for candidate in candidates if compare_scores(candidate, maximum) == 0]

    assert len(candidates) == 6
    assert minimum["point"] == (Fraction(1), Fraction(-1))
    assert minimum["squared_correlation"] == Fraction(3, 136)
    assert int(minimum["sign"]) == -1
    assert {candidate["point"] for candidate in maximum_ties} == {
        (Fraction(-1), Fraction(-9, 11)),
        (Fraction(-1, 11), Fraction(1)),
    }
    assert maximum["squared_correlation"] == Fraction(19, 28)
    assert int(maximum["sign"]) == 1

    mean_x, mean_y, q_x, q_y, q_xy = centered_moments(DATA)
    return {
        "schema_version": 1,
        "claim": "exact one-record PCC addition endpoints on a rational box",
        "arithmetic": "Python Fraction; endpoint ordering uses signs and rational squared correlations",
        "data": [point_json(point) for point in DATA],
        "box": [fraction_text(value) for value in BOX],
        "base_moments": {
            "mean_x": fraction_text(mean_x),
            "mean_y": fraction_text(mean_y),
            "q_x": fraction_text(q_x),
            "q_y": fraction_text(q_y),
            "q_xy": fraction_text(q_xy),
        },
        "coverage": {
            "corners": 4,
            "admissible_edge_stationary_points": 2,
            "interior_candidate": "excluded by the mean-saddle identity",
            "candidate_count": len(candidates),
        },
        "ordered_candidates": [score_json(candidate) for candidate in candidates],
        "minimum": score_json(minimum),
        "maximum": score_json(maximum),
        "maximum_realizers": [score_json(candidate) for candidate in maximum_ties],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/certified-pcc/certified_pcc_endpoint.json"),
    )
    args = parser.parse_args()
    certificate = build_certificate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(certificate, indent=2) + "\n")
    print(
        "Certified PCC endpoints:",
        certificate["minimum"]["correlation"],
        certificate["maximum"]["correlation"],
    )


if __name__ == "__main__":
    main()
