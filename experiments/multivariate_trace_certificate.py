#!/usr/bin/env python3
"""Exact projected-convex certificates for two-dimensional total scatter.

For z in [-1,1]^2, use the additive feature psi(z)=(z, ||z||^2).
The continuous added-feature hull is

    q conv psi([-1,1]^2)
      = {(a,b): a in [-q,q]^2, ||a||^2/q <= b <= 2q}.

The script constructs the projected retained-state polytope exactly from all
fixed-cardinality subsets.  Its supporting planes and every active-set solve
use Fraction arithmetic.  The upper certificate is the exact maximum of a
piecewise concave quadratic over that polytope; the true equal-weight endpoint
is computed independently by enumerating corner-count batches.  No floating
point value is used to select or compare certificate candidates.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
import json
import math
import random
from fractions import Fraction
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import apply_paper_style


SEED = 20261120
Point2 = tuple[Fraction, Fraction]
State3 = tuple[Fraction, Fraction, Fraction]
Constraint = tuple[tuple[Fraction, Fraction, Fraction], Fraction]


apply_paper_style()


def fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def json_default(value: object) -> object:
    if isinstance(value, Fraction):
        return fraction_text(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(type(value).__name__)


def dot(left: Iterable[Fraction], right: Iterable[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(left, right)), Fraction())


def cross3(left: State3, right: State3) -> State3:
    return (
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    )


def subtract3(left: State3, right: State3) -> State3:
    return tuple(a - b for a, b in zip(left, right))  # type: ignore[return-value]


def normalize_plane(normal: State3, offset: Fraction) -> tuple[int, int, int, int]:
    denominators = [value.denominator for value in (*normal, offset)]
    scale = math.lcm(*denominators)
    integers = [int(value * scale) for value in (*normal, offset)]
    divisor = math.gcd(*[abs(value) for value in integers if value])
    integers = [value // divisor for value in integers]
    return tuple(integers)  # type: ignore[return-value]


def exact_facets(points: Iterable[State3]) -> list[Constraint]:
    """Enumerate every supporting plane of a full-dimensional rational hull."""
    unique = sorted(set(points))
    if len(unique) < 4:
        raise ValueError("the projected state must contain at least four points")
    planes: dict[tuple[int, int, int, int], Constraint] = {}
    for first, second, third in itertools.combinations(unique, 3):
        normal = cross3(subtract3(second, first), subtract3(third, first))
        if normal == (0, 0, 0):
            continue
        offset = -dot(normal, first)
        signs = [dot(normal, point) + offset for point in unique]
        if all(value <= 0 for value in signs):
            oriented_normal, oriented_offset = normal, offset
        elif all(value >= 0 for value in signs):
            oriented_normal = tuple(-value for value in normal)  # type: ignore[assignment]
            oriented_offset = -offset
        else:
            continue
        key = normalize_plane(oriented_normal, oriented_offset)
        if key not in planes:
            integer_normal = tuple(Fraction(value) for value in key[:3])
            planes[key] = (integer_normal, Fraction(-key[3]))  # a dot x <= -offset
    constraints = list(planes.values())
    if not constraints:
        raise ValueError("failed to construct a full-dimensional projected hull")
    for point in unique:
        if not all(dot(normal, point) <= bound for normal, bound in constraints):
            raise AssertionError("invalid projected-hull facet")
    return constraints


def solve_linear(matrix: list[list[Fraction]], rhs: list[Fraction]) -> list[Fraction] | None:
    """Solve a square rational system, returning None when it is singular."""
    size = len(rhs)
    augmented = [row[:] + [value] for row, value in zip(matrix, rhs)]
    for column in range(size):
        pivot = next((row for row in range(column, size) if augmented[row][column]), None)
        if pivot is None:
            return None
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        pivot_value = augmented[column][column]
        augmented[column] = [value / pivot_value for value in augmented[column]]
        for row in range(size):
            if row == column:
                continue
            factor = augmented[row][column]
            if factor:
                augmented[row] = [
                    value - factor * pivot_entry
                    for value, pivot_entry in zip(augmented[row], augmented[column])
                ]
    return [augmented[row][-1] for row in range(size)]


def cell_constraints(q_value: int, x_region: int, y_region: int) -> list[Constraint]:
    output: list[Constraint] = []
    for coordinate, region in enumerate((x_region, y_region)):
        positive = [Fraction(), Fraction(), Fraction()]
        positive[coordinate] = Fraction(1)
        negative = [-value for value in positive]
        if region == -1:
            output.append((tuple(positive), Fraction(-q_value)))
        elif region == 0:
            output.append((tuple(positive), Fraction(q_value)))
            output.append((tuple(negative), Fraction(q_value)))
        else:
            output.append((tuple(negative), Fraction(-q_value)))
    return output


def quadratic_for_cell(
    q_value: int, n: int, x_region: int, y_region: int
) -> tuple[list[list[Fraction]], list[Fraction], Fraction]:
    hessian = [[Fraction() for _ in range(3)] for _ in range(3)]
    gradient = [Fraction(), Fraction(), Fraction(1)]
    constant = Fraction(2 * q_value)
    for coordinate, region in enumerate((x_region, y_region)):
        if region == 0:
            continue
        boundary = Fraction(q_value if region > 0 else -q_value)
        hessian[coordinate][coordinate] = Fraction(-2, n)
        gradient[coordinate] = Fraction(2, n) * boundary
        constant -= boundary * boundary / n
    return hessian, gradient, constant


def quadratic_value(
    point: State3,
    hessian: list[list[Fraction]],
    gradient: list[Fraction],
    constant: Fraction,
) -> Fraction:
    quadratic = sum(
        point[i] * hessian[i][j] * point[j]
        for i in range(3)
        for j in range(3)
    ) / 2
    return quadratic + dot(gradient, point) + constant


def kkt_candidate(
    hessian: list[list[Fraction]],
    gradient: list[Fraction],
    active: tuple[Constraint, ...],
) -> State3 | None:
    count = len(active)
    size = 3 + count
    matrix = [[Fraction() for _ in range(size)] for _ in range(size)]
    rhs = [Fraction() for _ in range(size)]
    for i in range(3):
        for j in range(3):
            matrix[i][j] = hessian[i][j]
        rhs[i] = -gradient[i]
    for index, (normal, bound) in enumerate(active):
        for coordinate in range(3):
            matrix[coordinate][3 + index] = -normal[coordinate]
            matrix[3 + index][coordinate] = normal[coordinate]
        rhs[3 + index] = bound
    solution = solve_linear(matrix, rhs)
    if solution is None:
        return None
    return tuple(solution[:3])  # type: ignore[return-value]


def maximize_outer(points: list[State3], facets: list[Constraint], q_value: int, n: int) -> dict[str, object]:
    best: tuple[Fraction, State3, tuple[int, int], int] | None = None
    systems = 0
    candidates = 0
    for regions in itertools.product((-1, 0, 1), repeat=2):
        constraints = facets + cell_constraints(q_value, *regions)
        hessian, gradient, constant = quadratic_for_cell(q_value, n, *regions)
        for active_count in range(1, 4):
            for active_indices in itertools.combinations(range(len(constraints)), active_count):
                systems += 1
                active = tuple(constraints[index] for index in active_indices)
                point = kkt_candidate(hessian, gradient, active)
                if point is None:
                    continue
                if not all(dot(normal, point) <= bound for normal, bound in constraints):
                    continue
                candidates += 1
                value = quadratic_value(point, hessian, gradient, constant)
                if best is None or value > best[0]:
                    best = (value, point, regions, active_count)
    if best is None:
        raise AssertionError("no feasible exact active-set candidate")
    return {
        "value": best[0],
        "point": best[1],
        "regions": list(best[2]),
        "active_constraints": best[3],
        "systems": systems,
        "feasible_candidates": candidates,
    }


def centered_trace(records: tuple[Point2, ...]) -> Fraction:
    if not records:
        return Fraction()
    count = len(records)
    sums = [sum((point[j] for point in records), Fraction()) for j in range(2)]
    squares = sum((point[0] ** 2 + point[1] ** 2 for point in records), Fraction())
    return squares - sum(value * value for value in sums) / count


def retained_states(records: tuple[Point2, ...], q_value: int) -> list[tuple[State3, tuple[int, ...], tuple[Point2, ...]]]:
    output = []
    for removed in itertools.combinations(range(len(records)), q_value):
        removed_set = set(removed)
        retained = tuple(point for index, point in enumerate(records) if index not in removed_set)
        sx = sum((point[0] for point in retained), Fraction())
        sy = sum((point[1] for point in retained), Fraction())
        second = sum((point[0] ** 2 + point[1] ** 2 for point in retained), Fraction())
        output.append(((sx, sy, second), removed, retained))
    return output


def compositions(total: int, parts: int) -> Iterable[tuple[int, ...]]:
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for tail in compositions(total - first, parts - 1):
            yield (first, *tail)


def actual_endpoints(records: tuple[Point2, ...], q_value: int) -> dict[str, object]:
    corners: tuple[Point2, ...] = (
        (Fraction(-1), Fraction(-1)),
        (Fraction(-1), Fraction(1)),
        (Fraction(1), Fraction(-1)),
        (Fraction(1), Fraction(1)),
    )
    minimum: tuple[Fraction, tuple[int, ...], Point2] | None = None
    maximum: tuple[Fraction, tuple[int, ...], tuple[int, ...]] | None = None
    for _, removed, retained in retained_states(records, q_value):
        mean = tuple(
            sum((point[j] for point in retained), Fraction()) / len(retained)
            for j in range(2)
        )
        low = centered_trace(retained)
        if minimum is None or low < minimum[0]:
            minimum = (low, removed, mean)  # q copies of retained mean
        for counts in compositions(q_value, 4):
            addition = tuple(
                corner
                for corner, count in zip(corners, counts)
                for _ in range(count)
            )
            value = centered_trace(retained + addition)
            if maximum is None or value > maximum[0]:
                maximum = (value, removed, counts)
    assert minimum is not None and maximum is not None
    return {"minimum": minimum, "maximum": maximum}


def certify(records: tuple[Point2, ...], q_value: int) -> dict[str, object]:
    states = retained_states(records, q_value)
    points = [state for state, _, _ in states]
    facets = exact_facets(points)
    outer = maximize_outer(points, facets, q_value, len(records))
    actual = actual_endpoints(records, q_value)
    actual_low, low_removed, low_added = actual["minimum"]
    actual_high, high_removed, high_counts = actual["maximum"]
    outer_high = outer["value"]
    if not actual_low <= actual_high <= outer_high:
        raise AssertionError("multivariate outer containment failed")
    return {
        "n": len(records),
        "q": q_value,
        "records": [[fraction_text(value) for value in point] for point in records],
        "retained_states": len(states),
        "unique_projected_states": len(set(points)),
        "projected_facets": len(facets),
        "actual": {
            "minimum": fraction_text(actual_low),
            "maximum": fraction_text(actual_high),
            "minimum_removed": list(low_removed),
            "minimum_added_location": [fraction_text(value) for value in low_added],
            "maximum_removed": list(high_removed),
            "maximum_corner_counts": list(high_counts),
        },
        "convex_certificate": {
            "minimum": fraction_text(actual_low),
            "maximum": fraction_text(outer_high),
            "maximum_projected_state": [fraction_text(value) for value in outer["point"]],
            "maximum_regions": outer["regions"],
            "maximum_active_constraints": outer["active_constraints"],
            "active_set_systems": outer["systems"],
            "feasible_candidates": outer["feasible_candidates"],
        },
        "containment": actual_high <= outer_high,
        "minimum_is_exact": True,
        "upper_gap": fraction_text(outer_high - actual_high),
        "upper_gap_float": float(outer_high - actual_high),
        "actual_maximum_float": float(actual_high),
        "convex_maximum_float": float(outer_high),
    }


def dataset(rng: random.Random, count: int, denominator: int = 5) -> tuple[Point2, ...]:
    while True:
        points = tuple(
            (
                Fraction(rng.randint(-denominator, denominator), denominator),
                Fraction(rng.randint(-denominator, denominator), denominator),
            )
            for _ in range(count)
        )
        # Genericity check for a full-dimensional q=1 projected hull.
        try:
            exact_facets([state for state, _, _ in retained_states(points, 1)])
        except ValueError:
            continue
        return points


def certify_task(task: tuple[int, tuple[Point2, ...], int]) -> dict[str, object]:
    dataset_id, records, q_value = task
    case = certify(records, q_value)
    case["dataset_id"] = dataset_id
    return case


def run(quick: bool, jobs: int = 1) -> dict[str, object]:
    rng = random.Random(SEED + 31)
    datasets = [
        (
            (Fraction(-1), Fraction(-1)),
            (Fraction(-1), Fraction(1)),
            (Fraction(0), Fraction(0)),
            (Fraction(1), Fraction(-1)),
            (Fraction(1), Fraction(1)),
            (Fraction(1, 2), Fraction(-1, 2)),
        )
    ]
    for _ in range(2 if quick else 9):
        datasets.append(dataset(rng, rng.randint(6, 8)))
    tasks = []
    for dataset_id, records in enumerate(datasets):
        for q_value in range(1, min(2 if quick else 3, len(records) - 3) + 1):
            tasks.append((dataset_id, records, q_value))
    if jobs == 1:
        cases = [certify_task(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            cases = list(pool.map(certify_task, tasks))
    gaps = np.asarray([case["upper_gap_float"] for case in cases])
    return {
        "schema_version": 1,
        "seed": SEED + 31,
        "status": "exact rational projected-convex certificate for two-dimensional total scatter",
        "domain": "continuous box [-1,1]^2",
        "feature_map": "psi(z)=(z_1,z_2,z_1^2+z_2^2)",
        "summary": {
            "datasets": len(datasets),
            "radius_cases": len(cases),
            "containment_checks": sum(bool(case["containment"]) for case in cases),
            "exact_lower_endpoint_checks": sum(bool(case["minimum_is_exact"]) for case in cases),
            "tight_upper_fraction": float(np.mean(gaps == 0)),
            "median_upper_gap": float(np.median(gaps)),
            "maximum_upper_gap": float(np.max(gaps)),
            "active_set_systems": sum(
                int(case["convex_certificate"]["active_set_systems"]) for case in cases
            ),
        },
        "cases": cases,
    }


def plot(results: dict[str, object], output: Path) -> None:
    cases = results["cases"]
    actual = np.asarray([case["actual_maximum_float"] for case in cases])
    outer = np.asarray([case["convex_maximum_float"] for case in cases])
    radii = np.asarray([case["q"] for case in cases])
    gaps = outer - actual
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.0))
    scatter = axes[0].scatter(actual, outer, c=radii, cmap="viridis", s=34)
    limit = max(float(np.max(actual)), float(np.max(outer))) * 1.03
    axes[0].plot([0, limit], [0, limit], "--", color="#666666", lw=1)
    axes[0].set_xlabel("exact replacement maximum")
    axes[0].set_ylabel("exact convex upper certificate")
    axes[0].set_title("(a) Two-dimensional containment")
    fig.colorbar(scatter, ax=axes[0], label="radius q", fraction=0.05)
    axes[1].scatter(radii, gaps, color="#315f97", alpha=0.7)
    axes[1].axhline(0, color="#666666", ls="--", lw=1)
    axes[1].set_xticks(sorted(set(radii.tolist())))
    axes[1].set_xlabel("replacement radius q")
    axes[1].set_ylabel("certified upper gap")
    axes[1].set_title("(b) Price of convexification")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("experiments/venue-results/multivariate-trace"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--postprocess-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "multivariate_trace_certificate.json"
    if args.postprocess_only:
        results = json.loads(result_path.read_text())
    else:
        if args.jobs < 1:
            parser.error("--jobs must be positive")
        results = run(args.quick, args.jobs)
        result_path.write_text(json.dumps(results, indent=2, default=json_default) + "\n")
    plot(results, args.output / "multivariate_trace_certificate")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
