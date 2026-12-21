#!/usr/bin/env python3
"""Independent floating-point cross-check of the exact q=2 OLS certificate."""

from __future__ import annotations

import argparse
import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import differential_evolution


DATA = np.asarray(
    [
        (-1, -1),
        (-2 / 3, -1 / 2),
        (-1 / 3, 1 / 5),
        (1 / 5, -1 / 4),
        (3 / 5, 4 / 5),
        (1, 1 / 3),
    ],
    dtype=float,
)


def ols_coefficients(records: np.ndarray) -> tuple[float, float]:
    design = np.column_stack((np.ones(len(records)), records[:, 0]))
    coefficients = np.linalg.solve(design.T @ design, design.T @ records[:, 1])
    return float(coefficients[0]), float(coefficients[1])


def parse_approximate(value: str) -> float:
    if value.endswith("?"):
        return float(value[:-1])
    return float(Fraction(value))


def numerical_endpoints(seed: int) -> dict[str, object]:
    endpoints = {
        "intercept": [float("inf"), float("-inf")],
        "slope": [float("inf"), float("-inf")],
    }
    optimizations = 0
    for removed in itertools.combinations(range(len(DATA)), 2):
        retained = np.delete(DATA, removed, axis=0)
        for responses in itertools.product((-1.0, 1.0), repeat=2):
            for coefficient_index, coefficient in enumerate(("intercept", "slope")):
                def objective(predictors: np.ndarray) -> float:
                    added = np.asarray(
                        ((predictors[0], responses[0]), (predictors[1], responses[1]))
                    )
                    return ols_coefficients(np.vstack((retained, added)))[coefficient_index]

                low = differential_evolution(
                    objective,
                    bounds=((-1.0, 1.0), (-1.0, 1.0)),
                    seed=seed + optimizations,
                    polish=True,
                    tol=1e-11,
                    atol=1e-12,
                ).fun
                high = -differential_evolution(
                    lambda predictors: -objective(predictors),
                    bounds=((-1.0, 1.0), (-1.0, 1.0)),
                    seed=seed + 1000 + optimizations,
                    polish=True,
                    tol=1e-11,
                    atol=1e-12,
                ).fun
                endpoints[coefficient][0] = min(endpoints[coefficient][0], low)
                endpoints[coefficient][1] = max(endpoints[coefficient][1], high)
                optimizations += 1
    return {"endpoints": endpoints, "optimizations": optimizations}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--certificate",
        type=Path,
        default=Path(
            "experiments/research/ols-batch/certified_simple_ols_q2.json"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/research/ols-batch/q2_numerical_crosscheck.json"),
    )
    parser.add_argument("--seed", type=int, default=20261121)
    args = parser.parse_args()
    certificate = json.loads(args.certificate.read_text())
    numerical = numerical_endpoints(args.seed)
    exact = {
        row["coefficient"]: [
            parse_approximate(row["minimum"]["value_decimal_interval"]),
            parse_approximate(row["maximum"]["value_decimal_interval"]),
        ]
        for row in certificate["coefficients"]
    }
    errors = {
        coefficient: [
            abs(numerical["endpoints"][coefficient][side] - exact[coefficient][side])
            for side in (0, 1)
        ]
        for coefficient in exact
    }
    output = {
        "schema_version": 1,
        "seed": args.seed,
        "method": "independent SciPy differential evolution on every removal and response vertex",
        "optimizations": numerical["optimizations"],
        "exact_endpoint_approximations": exact,
        "numerical_endpoints": numerical["endpoints"],
        "absolute_errors": errors,
        "maximum_absolute_error": max(max(values) for values in errors.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
