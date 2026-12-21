"""Compare exact-radius selective release with two Laplace PTR thresholds."""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.stats import laplace, multinomial

from fast_dti_certificate import pcc_critical_value
from fast_dti_stress import compositions, distance_maps, optimal_selective_release


def critical_labels(states: list[tuple[int, ...]], threshold: Fraction) -> dict[tuple[int, ...], str]:
    """Compare squared Pearson correlation to a rational cutoff on a 2x2 table."""
    labels = {}
    for state in states:
        a, b, c, d = state
        denominator = (a + b) * (c + d) * (a + c) * (b + d)
        determinant = a * d - b * c
        margin = (determinant * threshold.denominator) ** 2 - denominator * threshold.numerator**2
        if denominator == 0:
            label = "undefined"
        elif margin == 0:
            label = "boundary"
        else:
            label = "significant" if margin > 0 else "nonsignificant"
        labels[state] = label
    return labels


def comparison(n: int, correlations: list[float], budgets: list[dict]) -> list[dict]:
    states = list(compositions(n, 4))
    labels = critical_labels(states, pcc_critical_value(n))
    radii = distance_maps(states, labels)
    radius = np.array([radii[s] for s in states])
    defined = np.array([labels[s] in {"significant", "nonsignificant"} for s in states])
    support = np.arange(radius.max() + 1)
    rows = []
    for correlation in correlations:
        same, different = (1 + correlation) / 4, (1 - correlation) / 4
        mass = multinomial.pmf(states, n, [same, different, different, same])
        if not math.isclose(mass.sum(), 1.0, rel_tol=1e-11):
            raise ValueError("Multinomial probabilities do not sum to one")
        # Exceptional states always abstain. Keep their mass in the denominator.
        weights = np.bincount(radius[defined], weights=mass[defined], minlength=len(support))
        for budget in budgets:
            eps, delta = budget["epsilon"], budget["delta"]
            ordinary = laplace.sf(math.log(1 / delta) - eps * (support - 1))
            calibrated = laplace.sf(math.log(1 / (2 * delta)) - eps * (support - 1))
            optimal = [optimal_selective_release(int(r), eps, delta) for r in support]
            if np.any(calibrated[1:] > np.array(optimal[1:]) + 1e-12):
                raise ValueError("Laplace coverage exceeds the pointwise bound")
            rows.append({
                "n": n, "correlation": correlation, "epsilon": eps, "delta": delta,
                "laplace": float(weights @ ordinary),
                "calibrated_laplace": float(weights @ calibrated),
                "optimal": float(weights @ optimal),
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, default=Path(__file__).resolve().parent /
                        "results/venue-suite/fast-dti-stress/fast_dti_stress.json")
    parser.add_argument("--output", type=Path, default=Path("experiments/results/radial_laplace.json"))
    args = parser.parse_args()
    design = json.loads(args.design.read_text())["selective_utility"]["summary"]
    rows = []
    for n in design["sample_sizes"]:
        rows.extend(comparison(n, design["population_correlations"], design["budgets"]))
    gaps = [100 * (row["optimal"] - row["calibrated_laplace"]) for row in rows]
    result = {
        "cells": len(rows),
        "cells_with_positive_gain": sum(g > 1e-10 for g in gaps),
        "median_gain_percentage_points": float(np.median(gaps)),
        "maximum_gain_percentage_points": max(gaps),
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
