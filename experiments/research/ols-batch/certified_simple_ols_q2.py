#!/usr/bin/env sage -python
"""Exact two-record replacement endpoints for simple OLS coefficients.

The fitted model has an intercept and one slope.  Two records are removed and
two records are added from [-1,1]^2.  Conditional on the two added predictors,
both fitted coefficients are affine in the two added responses, so a global
endpoint has response vector in {-1,1}^2.  On each of those four response
faces this script enumerates every predictor-box corner, every real algebraic
edge-stationary point, and every real algebraic interior stationary point.

The declared rational dataset has positive retained predictor variance after
every two-record removal.  Sage real-algebraic comparison therefore orders all
candidates without a floating-point optimization decision.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from sage.all import AA, QQ, PolynomialRing


DATA = (
    (QQ(-1), QQ(-1)),
    (-QQ(2) / 3, -QQ(1) / 2),
    (-QQ(1) / 3, QQ(1) / 5),
    (QQ(1) / 5, -QQ(1) / 4),
    (QQ(3) / 5, QQ(4) / 5),
    (QQ(1), QQ(1) / 3),
)


def coefficient_polynomials(retained, responses, coefficient):
    ring = PolynomialRing(QQ, names=("u", "v"), order="lex")
    u, v = ring.gens()
    records = list(retained) + [(u, QQ(responses[0])), (v, QQ(responses[1]))]
    count = QQ(len(records))
    sx = sum(row[0] for row in records)
    sy = sum(row[1] for row in records)
    sxx = sum(row[0] * row[0] for row in records)
    sxy = sum(row[0] * row[1] for row in records)
    gram = ring(count * sxx - sx * sx)
    cross = ring(count * sxy - sx * sy)
    if coefficient == "slope":
        numerator = cross
        denominator = gram
    elif coefficient == "intercept":
        numerator = ring(sy * gram - sx * cross)
        denominator = ring(count * gram)
    else:
        raise ValueError(coefficient)
    stationarity = tuple(
        ring(
            numerator.derivative(variable) * denominator
            - numerator * denominator.derivative(variable)
        )
        for variable in (u, v)
    )
    return ring, numerator, denominator, stationarity


def retained_variance_positive(retained):
    count = QQ(len(retained))
    sx = sum(row[0] for row in retained)
    return count * sum(row[0] ** 2 for row in retained) - sx * sx > 0


def candidate(value, removed, responses, predictors, stratum):
    return {
        "value": AA(value),
        "removed": tuple(removed),
        "responses": tuple(responses),
        "predictors": tuple(AA(entry) for entry in predictors),
        "stratum": stratum,
    }


def enumerate_response_face(retained, removed, responses, coefficient):
    ring, numerator, denominator, (du, dv) = coefficient_polynomials(
        retained, responses, coefficient
    )
    u, v = ring.gens()
    candidates = []
    coverage = {
        "corners": 0,
        "edge_roots": 0,
        "flat_edges": 0,
        "interior_roots": 0,
        "positive_dimensional_interior_branches": 0,
    }

    def add(u_value, v_value, stratum):
        denominator_value = AA(denominator(u=u_value, v=v_value))
        if denominator_value <= 0:
            raise AssertionError("the OLS denominator lost positivity")
        value = AA(numerator(u=u_value, v=v_value)) / denominator_value
        candidates.append(
            candidate(value, removed, responses, (u_value, v_value), stratum)
        )

    for u_value, v_value in itertools.product((QQ(-1), QQ(1)), repeat=2):
        add(u_value, v_value, "corner")
        coverage["corners"] += 1

    for fixed_name, fixed_value, derivative, free_name in (
        ("u", QQ(-1), dv, "v"),
        ("u", QQ(1), dv, "v"),
        ("v", QQ(-1), du, "u"),
        ("v", QQ(1), du, "u"),
    ):
        polynomial = ring(derivative(**{fixed_name: fixed_value})).univariate_polynomial()
        if polynomial == 0:
            # The rational objective is constant on this edge because its
            # positive denominator makes the cleared derivative exact.  Its
            # endpoint value is already represented by both edge corners.
            coverage["flat_edges"] += 1
            continue
        for root, _multiplicity in polynomial.roots(ring=AA):
            if -1 < root < 1:
                if free_name == "v":
                    add(fixed_value, root, "vertical edge")
                else:
                    add(root, fixed_value, "horizontal edge")
                coverage["edge_roots"] += 1

    ideal = ring.ideal((du, dv))
    if ideal.dimension() != 0:
        coverage["positive_dimensional_interior_branches"] += 1
        raise RuntimeError(
            "declared instance produced a positive-dimensional interior branch"
        )
    for solution in ideal.variety(ring=AA):
        u_value, v_value = solution[u], solution[v]
        if -1 < u_value < 1 and -1 < v_value < 1:
            add(u_value, v_value, "interior")
            coverage["interior_roots"] += 1
    return candidates, coverage


def algebraic_record(row):
    value = row["value"]
    return {
        "value_decimal_interval": str(value),
        "value_minimal_polynomial": str(value.minpoly()),
        "removed": list(row["removed"]),
        "added": [
            [str(predictor), str(response)]
            for predictor, response in zip(row["predictors"], row["responses"])
        ],
        "added_predictor_minimal_polynomials": [
            str(predictor.minpoly()) for predictor in row["predictors"]
        ],
        "stratum": row["stratum"],
    }


def build_certificate():
    endpoints = []
    total = {
        "corners": 0,
        "edge_roots": 0,
        "flat_edges": 0,
        "interior_roots": 0,
        "positive_dimensional_interior_branches": 0,
    }
    removal_pairs = list(itertools.combinations(range(len(DATA)), 2))
    for coefficient in ("intercept", "slope"):
        coefficient_candidates = []
        for removed in removal_pairs:
            removed_set = set(removed)
            retained = tuple(
                record for index, record in enumerate(DATA) if index not in removed_set
            )
            if not retained_variance_positive(retained):
                raise AssertionError("a retained predictor stratum is singular")
            for responses in itertools.product((-1, 1), repeat=2):
                face_candidates, coverage = enumerate_response_face(
                    retained, removed, responses, coefficient
                )
                coefficient_candidates.extend(face_candidates)
                for key, value in coverage.items():
                    total[key] += value
        minimum = min(coefficient_candidates, key=lambda row: row["value"])
        maximum = max(coefficient_candidates, key=lambda row: row["value"])
        endpoints.append(
            {
                "coefficient": coefficient,
                "stationary_candidates_with_duplicates": len(coefficient_candidates),
                "minimum": algebraic_record(minimum),
                "maximum": algebraic_record(maximum),
            }
        )
    return {
        "schema_version": 1,
        "claim": "exact q=2 replacement endpoints for the intercept and slope of simple OLS",
        "domain": "each added (predictor,response) record lies in [-1,1]^2",
        "arithmetic": "Sage real-algebraic root isolation and exact comparison",
        "data": [[str(value) for value in row] for row in DATA],
        "coverage": {
            "batch_size": 2,
            "removal_pairs": len(removal_pairs),
            "response_vertices_per_removal": 4,
            "coefficient_queries": 2,
            "predictor_strata": "all corners, all edge stationary roots, and all interior stationary roots",
            **total,
        },
        "coefficients": endpoints,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "experiments/research/ols-batch/certified_simple_ols_q2.json"
        ),
    )
    args = parser.parse_args()
    result = build_certificate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["coverage"], indent=2))
    for row in result["coefficients"]:
        print(
            row["coefficient"],
            row["minimum"]["value_decimal_interval"],
            row["maximum"]["value_decimal_interval"],
        )


if __name__ == "__main__":
    main()
