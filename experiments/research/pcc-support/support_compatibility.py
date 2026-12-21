#!/usr/bin/env python3
"""Exact first-order compatibility audit for PCC addition support.

After centering and standardizing the final dataset, an added record has
coordinates ``(u,v)`` in ``[-a,b] x [-c,d]`` and the PCC slice derivatives
have the signs of

    D_x = v - rho*u,    D_y = u - rho*v.

This script enumerates rational boxes and correlations and constructs every
corner or stationary-edge label satisfying the local-maximum normal-cone
conditions.  The analytic proof shows that these labels split into two
mutually exclusive triples, so at most two can occur.  The grid is a
regression test for the sign bookkeeping; it is not substituted for the
proof.
"""

from __future__ import annotations

import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path


def compatible_labels(
    a: Fraction,
    b: Fraction,
    c: Fraction,
    d: Fraction,
    rho: Fraction,
) -> tuple[str, ...]:
    """Return all localized labels compatible with a local PCC maximum."""

    def dx(u: Fraction, v: Fraction) -> Fraction:
        return v - rho * u

    def dy(u: Fraction, v: Fraction) -> Fraction:
        return u - rho * v

    labels: list[str] = []
    corners = {
        "LB": (-a, -c, "lower", "lower"),
        "LT": (-a, d, "lower", "upper"),
        "RB": (b, -c, "upper", "lower"),
        "RT": (b, d, "upper", "upper"),
    }
    for label, (u, v, x_side, y_side) in corners.items():
        x_ok = dx(u, v) <= 0 if x_side == "lower" else dx(u, v) >= 0
        y_ok = dy(u, v) <= 0 if y_side == "lower" else dy(u, v) >= 0
        if x_ok and y_ok:
            labels.append(label)

    if rho:
        edge_candidates = {
            "B": (-c / rho, -c, "y-lower"),
            "T": (d / rho, d, "y-upper"),
            "L": (-a, -a / rho, "x-lower"),
            "R": (b, b / rho, "x-upper"),
        }
        for label, (u, v, side) in edge_candidates.items():
            if side.startswith("y-"):
                in_relative_interior = -a < u < b
            else:
                in_relative_interior = -c < v < d
            if not in_relative_interior:
                continue
            if side == "y-lower" and dy(u, v) <= 0:
                labels.append(label)
            elif side == "y-upper" and dy(u, v) >= 0:
                labels.append(label)
            elif side == "x-lower" and dx(u, v) <= 0:
                labels.append(label)
            elif side == "x-upper" and dx(u, v) >= 0:
                labels.append(label)
    return tuple(labels)


def run() -> dict[str, object]:
    distances = tuple(Fraction(value, 4) for value in range(1, 9))
    correlations = tuple(Fraction(value, 8) for value in range(-7, 8))
    maximum = 0
    maximizing_examples: list[dict[str, object]] = []
    observed_sets: set[tuple[str, ...]] = set()
    cases = 0
    for a, b, c, d, rho in itertools.product(
        distances, distances, distances, distances, correlations
    ):
        cases += 1
        labels = compatible_labels(a, b, c, d, rho)
        observed_sets.add(labels)
        if len(labels) > maximum:
            maximum = len(labels)
            maximizing_examples = []
        if len(labels) == maximum and len(maximizing_examples) < 12:
            maximizing_examples.append(
                {
                    "box_distances": [str(a), str(b), str(c), str(d)],
                    "rho": str(rho),
                    "labels": list(labels),
                }
            )
        if len(labels) > 2:
            raise AssertionError((a, b, c, d, rho, labels))
    return {
        "schema_version": 1,
        "arithmetic": "fractions.Fraction; every comparison exact",
        "claim_tested": (
            "the first-order localized candidate set for a nonperfect PCC "
            "addition maximum has cardinality at most two"
        ),
        "grid": {
            "positive_boundary_distances": [str(value) for value in distances],
            "correlations": [str(value) for value in correlations],
            "cases": cases,
        },
        "maximum_compatible_labels": maximum,
        "distinct_compatible_label_sets": len(observed_sets),
        "observed_label_sets": [list(labels) for labels in sorted(observed_sets)],
        "maximizing_examples": maximizing_examples,
        "all_checks_passed": maximum <= 2,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "experiments/research/pcc-support/support_compatibility.json"
        ),
    )
    args = parser.parse_args()
    results = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({key: results[key] for key in (
        "grid", "maximum_compatible_labels", "distinct_compatible_label_sets",
        "all_checks_passed",
    )}, indent=2))


if __name__ == "__main__":
    main()
