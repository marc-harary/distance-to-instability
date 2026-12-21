#!/usr/bin/env sage -python
"""Exact one-record replacement endpoints for two-predictor OLS coefficients.

The regression contains an intercept and two predictors.  For every possible
removed record, the retained predictor Gram matrix is positive definite.  The
Sherman--Morrison formula implies that, conditional on the added predictors,
each coefficient is affine in the added response; hence a global endpoint has
response ``-1`` or ``1``.  On each response face this script enumerates every
predictor-box corner, every real algebraic edge-stationary point, and every
real algebraic interior stationary point.  Sage orders the candidates in the
real-algebraic field, so no floating-point decision enters the certificate.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

from sage.all import AA, QQ, PolynomialRing


DATA = (
    (QQ(-1), QQ(-1), QQ(-1)),
    (QQ(-1), QQ(1), -QQ(1) / 3),
    (-QQ(1) / 2, QQ(0), -QQ(1) / 2),
    (QQ(0), QQ(-1), QQ(1) / 3),
    (QQ(1) / 2, QQ(1), QQ(2) / 3),
    (QQ(1), QQ(0), QQ(1)),
)


def ols_polynomials(retained, response_face, coefficient):
    ring = PolynomialRing(QQ, names=("u", "v"), order="lex")
    u, v = ring.gens()
    records = list(retained) + [(u, v, QQ(response_face))]
    count = QQ(len(records))
    sx = sum(row[0] for row in records)
    sz = sum(row[1] for row in records)
    sy = sum(row[2] for row in records)
    sxx = sum(row[0] * row[0] for row in records)
    szz = sum(row[1] * row[1] for row in records)
    sxz = sum(row[0] * row[1] for row in records)
    sxy = sum(row[0] * row[2] for row in records)
    szy = sum(row[1] * row[2] for row in records)
    g11 = ring(count * sxx - sx * sx)
    g22 = ring(count * szz - sz * sz)
    g12 = ring(count * sxz - sx * sz)
    c1 = ring(count * sxy - sx * sy)
    c2 = ring(count * szy - sz * sy)
    denominator = ring(g11 * g22 - g12 * g12)
    numerators = (ring(c1 * g22 - c2 * g12), ring(c2 * g11 - c1 * g12))
    numerator = numerators[coefficient]
    stationarity = tuple(
        ring(numerator.derivative(variable) * denominator - numerator * denominator.derivative(variable))
        for variable in (u, v)
    )
    return ring, numerator, denominator, stationarity


def candidate_record(value, removed, response, u_value, v_value, stratum):
    value = AA(value)
    return {
        "value": value,
        "removed": removed,
        "added": (AA(u_value), AA(v_value), AA(response)),
        "stratum": stratum,
    }


def enumerate_face(retained, removed, response, coefficient):
    ring, numerator, denominator, (du, dv) = ols_polynomials(
        retained, response, coefficient
    )
    u, v = ring.gens()
    candidates = []
    branches = {"corners": 0, "edge_roots": 0, "interior_roots": 0}

    def add(u_value, v_value, stratum):
        denominator_value = AA(denominator(u=u_value, v=v_value))
        if denominator_value <= 0:
            raise AssertionError("predictor Gram determinant lost positivity")
        value = AA(numerator(u=u_value, v=v_value)) / denominator_value
        candidates.append(
            candidate_record(value, removed, response, u_value, v_value, stratum)
        )

    for u_value, v_value in itertools.product((QQ(-1), QQ(1)), repeat=2):
        add(u_value, v_value, "corner")
        branches["corners"] += 1

    for u_value in (QQ(-1), QQ(1)):
        polynomial = ring(dv(u=u_value)).univariate_polynomial()
        if polynomial == 0:
            raise RuntimeError("positive-dimensional vertical-edge branch")
        for root, _multiplicity in polynomial.roots(ring=AA):
            if -1 < root < 1:
                add(u_value, root, "vertical edge")
                branches["edge_roots"] += 1
    for v_value in (QQ(-1), QQ(1)):
        polynomial = ring(du(v=v_value)).univariate_polynomial()
        if polynomial == 0:
            raise RuntimeError("positive-dimensional horizontal-edge branch")
        for root, _multiplicity in polynomial.roots(ring=AA):
            if -1 < root < 1:
                add(root, v_value, "horizontal edge")
                branches["edge_roots"] += 1

    ideal = ring.ideal((du, dv))
    if ideal.dimension() != 0:
        raise RuntimeError("positive-dimensional interior stationary branch")
    for solution in ideal.variety(ring=AA):
        u_value, v_value = solution[u], solution[v]
        if -1 < u_value < 1 and -1 < v_value < 1:
            add(u_value, v_value, "interior")
            branches["interior_roots"] += 1
    return candidates, branches


def algebraic_record(candidate):
    value = candidate["value"]
    return {
        "value_decimal_interval": str(value),
        "value_minimal_polynomial": str(value.minpoly()),
        "removed": int(candidate["removed"]),
        "added": [str(coordinate) for coordinate in candidate["added"]],
        "added_minimal_polynomials": [str(coordinate.minpoly()) for coordinate in candidate["added"]],
        "stratum": candidate["stratum"],
    }


def retained_gram_positive(retained):
    count = QQ(len(retained))
    sx = sum(row[0] for row in retained)
    sz = sum(row[1] for row in retained)
    g11 = count * sum(row[0] ** 2 for row in retained) - sx * sx
    g22 = count * sum(row[1] ** 2 for row in retained) - sz * sz
    g12 = count * sum(row[0] * row[1] for row in retained) - sx * sz
    return g11 > 0 and g11 * g22 - g12 * g12 > 0


def build_certificate():
    outputs = []
    total_branches = {"corners": 0, "edge_roots": 0, "interior_roots": 0}
    for coefficient in (0, 1):
        candidates = []
        for removed in range(len(DATA)):
            retained = DATA[:removed] + DATA[removed + 1 :]
            if not retained_gram_positive(retained):
                raise AssertionError("declared instance has a singular retained Gram matrix")
            for response in (-1, 1):
                face_candidates, branches = enumerate_face(
                    retained, removed, response, coefficient
                )
                candidates.extend(face_candidates)
                for key, value in branches.items():
                    total_branches[key] += value
        minimum = min(candidates, key=lambda row: row["value"])
        maximum = max(candidates, key=lambda row: row["value"])
        outputs.append(
            {
                "coefficient": coefficient + 1,
                "stationary_candidates_with_duplicates": len(candidates),
                "minimum": algebraic_record(minimum),
                "maximum": algebraic_record(maximum),
            }
        )
    return {
        "schema_version": 1,
        "claim": "exact one-record replacement endpoints for both coefficients of intercept-plus-two-predictor OLS",
        "domain": "continuous box [-1,1]^3",
        "arithmetic": "Sage real-algebraic root isolation and exact comparison",
        "data": [[str(value) for value in row] for row in DATA],
        "coverage": {
            "removal_choices": len(DATA),
            "response_faces_per_removal": 2,
            "predictor_strata": "all corners, edge stationary roots, and interior stationary roots",
            "positive_dimensional_unresolved_branches": 0,
            **total_branches,
        },
        "coefficients": outputs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/venue-results/certified-ols/certified_ols_coefficient.json"),
    )
    args = parser.parse_args()
    certificate = build_certificate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(certificate, indent=2) + "\n")
    print(json.dumps(certificate["coverage"], indent=2))
    for row in certificate["coefficients"]:
        print("beta", row["coefficient"], row["minimum"]["value_decimal_interval"], row["maximum"]["value_decimal_interval"])


if __name__ == "__main__":
    main()
