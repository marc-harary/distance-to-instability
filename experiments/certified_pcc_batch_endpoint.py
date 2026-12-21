#!/usr/bin/env sage -python
"""Certify a genuine two-record PCC addition problem with exact algebra.

Run with::

    sage -python experiments/certified_pcc_batch_endpoint.py

The certificate enumerates all 36 multiplicity patterns over the four box
corners and four edge labels supplied by boundary localization.  For each
pattern it enumerates every boundary/interior stratum, solves the resulting
stationarity system over the real algebraic numbers, and compares all
candidate correlations exactly.  No floating-point value is used to select an
endpoint.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from sage.all import AA, QQ, PolynomialRing, QuadraticField, sqrt


DATA = (
    (QQ(-1), QQ(-1)),
    (QQ(-1), QQ(0)),
    (-QQ(1) / 2, QQ(0)),
    (QQ(0), QQ(1)),
    (-QQ(1) / 2, QQ(1)),
)
LABELS = ("LB", "LT", "RB", "RT", "L", "R", "B", "T")
EDGE_LABELS = frozenset(("L", "R", "B", "T"))


def point(label: str, edge_value=None):
    return {
        "LB": (QQ(-1), QQ(-1)),
        "LT": (QQ(-1), QQ(1)),
        "RB": (QQ(1), QQ(-1)),
        "RT": (QQ(1), QQ(1)),
        "L": (QQ(-1), edge_value),
        "R": (QQ(1), edge_value),
        "B": (edge_value, QQ(-1)),
        "T": (edge_value, QQ(1)),
    }[label]


def active_edges(pattern: tuple[str, str]) -> list[str]:
    output: list[str] = []
    for label in pattern:
        if label in EDGE_LABELS and label not in output:
            output.append(label)
    return output


def endpoint_system(
    pattern: tuple[str, str], boundary: dict[str, object]
):
    active = active_edges(pattern)
    free = [label for label in active if label not in boundary]
    if free:
        ring = PolynomialRing(
            QQ,
            names=tuple(f"u{index}" for index in range(len(free))),
            order="lex",
        )
        generators = list(ring.gens())
    else:
        ring = QQ
        generators = []
    values = dict(boundary)
    values.update({label: generators[index] for index, label in enumerate(free)})
    points = list(DATA) + [point(label, values.get(label)) for label in pattern]
    count = QQ(len(points))
    sum_x = sum(x for x, _ in points)
    sum_y = sum(y for _, y in points)
    sum_xx = sum(x * x for x, _ in points)
    sum_yy = sum(y * y for _, y in points)
    sum_xy = sum(x * y for x, y in points)
    q_x = ring(count * sum_xx - sum_x * sum_x)
    q_y = ring(count * sum_yy - sum_y * sum_y)
    q_xy = ring(count * sum_xy - sum_x * sum_y)
    stationarity = []
    for variable in generators:
        stationarity.append(
            ring(
                2 * q_xy.derivative(variable) * q_x * q_y
                - q_xy
                * (
                    q_x.derivative(variable) * q_y
                    + q_x * q_y.derivative(variable)
                )
            )
        )
    return free, values, ring, q_x, q_y, q_xy, stationarity


def real_solutions(free, values, ring, stationarity):
    if not free:
        return [{}]
    if len(free) == 1:
        polynomial = stationarity[0]
        if polynomial == 0:
            raise RuntimeError("positive-dimensional stationary branch")
        variable = values[free[0]]
        return [
            {variable: root}
            for root, _multiplicity in polynomial.roots(ring=AA)
        ]
    ideal = ring.ideal(stationarity)
    if ideal.dimension() != 0:
        raise RuntimeError("positive-dimensional stationary branch")
    return ideal.variety(ring=AA)


def algebraic_text(value) -> str:
    return str(AA(value))


def algebraic_record(candidate: dict[str, object]) -> dict[str, object]:
    value = candidate["correlation"]
    coordinates = candidate["coordinates"]
    return {
        "pattern": list(candidate["pattern"]),
        "edge_coordinates": {
            label: algebraic_text(coordinate)
            for label, coordinate in sorted(coordinates.items())
        },
        "correlation_decimal_interval": algebraic_text(value),
        "correlation_minimal_polynomial": str(value.minpoly()),
    }


def enumerate_candidates() -> tuple[list[dict[str, object]], int]:
    candidates: list[dict[str, object]] = []
    strata = 0
    for pattern in itertools.combinations_with_replacement(LABELS, 2):
        active = active_edges(pattern)
        # -1 and +1 are edge boundaries; 0 marks a free interior coordinate.
        for status in itertools.product((-1, 0, 1), repeat=len(active)):
            strata += 1
            boundary = {
                label: QQ(value)
                for label, value in zip(active, status)
                if value != 0
            }
            free, values, ring, q_x, q_y, q_xy, stationarity = endpoint_system(
                pattern, boundary
            )
            for solution in real_solutions(
                free, values, ring, stationarity
            ):
                coordinates = dict(boundary)
                valid = True
                for label in free:
                    coordinate = solution[values[label]]
                    if not (-1 < coordinate < 1):
                        valid = False
                        break
                    coordinates[label] = coordinate
                if not valid:
                    continue
                if free:
                    substitution = {
                        values[label]: coordinates[label] for label in free
                    }
                    x_value = AA(q_x.subs(substitution))
                    y_value = AA(q_y.subs(substitution))
                    xy_value = AA(q_xy.subs(substitution))
                else:
                    x_value = AA(q_x)
                    y_value = AA(q_y)
                    xy_value = AA(q_xy)
                if x_value <= 0 or y_value <= 0:
                    raise RuntimeError("retained nondegeneracy was lost")
                correlation = xy_value / sqrt(x_value * y_value)
                candidates.append(
                    {
                        "pattern": pattern,
                        "coordinates": coordinates,
                        "correlation": correlation,
                    }
                )
    return candidates, strata


def build_certificate() -> dict[str, object]:
    candidates, strata = enumerate_candidates()
    minimum = min(candidates, key=lambda row: row["correlation"])
    maximum = max(candidates, key=lambda row: row["correlation"])

    field = QuadraticField(21, "s")
    s = field.gen()
    maximum_top_x = (s - 5) / 4
    maximum_left_y = (3 - s) / 2
    maximum_value = (4 + s) / 10
    minimum_value = -sqrt(QQ(529) / 4148)

    assert len(tuple(itertools.combinations_with_replacement(LABELS, 2))) == 36
    assert len(candidates) == 89
    assert minimum["pattern"] == ("RB", "RB")
    assert minimum["correlation"] == AA(minimum_value)
    assert maximum["pattern"] == ("L", "T")
    assert maximum["coordinates"]["L"] == AA(maximum_left_y)
    assert maximum["coordinates"]["T"] == AA(maximum_top_x)
    assert maximum["correlation"] == AA(maximum_value)

    # Verify the winning interior-edge stationarity equations symbolically in
    # Q(sqrt(21)), independently of the AA candidate ordering.
    free, values, _ring, _q_x, _q_y, _q_xy, stationarity = endpoint_system(
        ("L", "T"), {}
    )
    substitution = {
        values["L"]: maximum_left_y,
        values["T"]: maximum_top_x,
    }
    assert free == ["L", "T"]
    assert all(polynomial.subs(substitution) == 0 for polynomial in stationarity)

    return {
        "schema_version": 1,
        "claim": "exact two-record PCC addition endpoints on a rational box",
        "arithmetic": (
            "Sage real-algebraic root isolation and exact comparisons; decimal "
            "intervals are display only"
        ),
        "data": [[str(x), str(y)] for x, y in DATA],
        "box": ["-1", "1", "-1", "1"],
        "batch_size": 2,
        "coverage": {
            "support_labels": list(LABELS),
            "multiplicity_patterns": 36,
            "boundary_and_interior_strata": strata,
            "stationary_candidates_with_duplicates": len(candidates),
            "positive_dimensional_unresolved_branches": 0,
        },
        "minimum": {
            **algebraic_record(minimum),
            "exact_correlation": "-sqrt(529/4148)",
            "realizing_batch": [["1", "-1"], ["1", "-1"]],
        },
        "maximum": {
            **algebraic_record(maximum),
            "exact_correlation": "(4+sqrt(21))/10",
            "realizing_batch": [
                ["-1", "(3-sqrt(21))/2"],
                ["(sqrt(21)-5)/4", "1"],
            ],
            "coordinate_minimal_polynomials": {
                "left_edge_y": "x^2-3*x-3",
                "top_edge_x": "4*x^2+10*x+1",
            },
            "stationarity_checked_in": "Q(sqrt(21))",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "experiments/results/certified-pcc/certified_pcc_batch_endpoint.json"
        ),
    )
    args = parser.parse_args()
    certificate = build_certificate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(certificate, indent=2) + "\n")
    print(
        "Certified two-record PCC endpoints:",
        certificate["minimum"]["exact_correlation"],
        certificate["maximum"]["exact_correlation"],
    )


if __name__ == "__main__":
    main()
