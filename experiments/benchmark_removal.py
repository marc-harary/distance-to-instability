#!/usr/bin/env python3
"""Empirical checks for the exact lattice removal layer.

The benchmark compares exhaustive subset enumeration with the five-moment
reachability dynamic program, then measures how the reachable-state output and
running time scale on several synthetic integer-data families.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import platform
import random
import statistics
import time
from pathlib import Path
from typing import Iterable, Sequence

Point = tuple[int, int]
Moment = tuple[int, int, int, int, int]


def lift(point: Point) -> Moment:
    x, y = point
    return x, y, x * x, y * y, x * y


def add_moments(left: Moment, right: Moment) -> Moment:
    return tuple(a + b for a, b in zip(left, right))  # type: ignore[return-value]


def subtract_moments(left: Moment, right: Moment) -> Moment:
    return tuple(a - b for a, b in zip(left, right))  # type: ignore[return-value]


def total_moment(data: Sequence[Point]) -> Moment:
    total: Moment = (0, 0, 0, 0, 0)
    for point in data:
        total = add_moments(total, lift(point))
    return total


def correlation(count: int, moment: Moment) -> float | None:
    if count < 2:
        return None
    sx, sy, sxx, syy, sxy = moment
    qx = count * sxx - sx * sx
    qy = count * syy - sy * sy
    if qx <= 0 or qy <= 0:
        return None
    qxy = count * sxy - sx * sy
    return qxy / math.sqrt(qx * qy)


def endpoints(count: int, retained: Iterable[Moment]) -> tuple[float, float] | None:
    values = [value for moment in retained if (value := correlation(count, moment)) is not None]
    if not values:
        return None
    return min(values), max(values)


def exhaustive_endpoints(data: Sequence[Point], k: int) -> list[dict[str, object]]:
    total = total_moment(data)
    lifted = [lift(point) for point in data]
    output: list[dict[str, object]] = []
    for q in range(k + 1):
        retained: list[Moment] = []
        for indices in itertools.combinations(range(len(data)), q):
            removed: Moment = (0, 0, 0, 0, 0)
            for index in indices:
                removed = add_moments(removed, lifted[index])
            retained.append(subtract_moments(total, removed))
        output.append(
            {
                "q": q,
                "subset_count": math.comb(len(data), q),
                "distinct_removed_states": len(set(subtract_moments(total, item) for item in retained)),
                "endpoints": endpoints(len(data) - q, retained),
            }
        )
    return output


def reachable_states(data: Sequence[Point], k: int) -> list[set[Moment]]:
    states: list[set[Moment]] = [set() for _ in range(k + 1)]
    states[0].add((0, 0, 0, 0, 0))
    for seen, point in enumerate(data, start=1):
        item = lift(point)
        for q in range(min(k, seen), 0, -1):
            states[q].update(add_moments(previous, item) for previous in states[q - 1])
    return states


def dp_endpoints(data: Sequence[Point], k: int) -> tuple[list[dict[str, object]], float]:
    started = time.perf_counter()
    states = reachable_states(data, k)
    elapsed = time.perf_counter() - started
    total = total_moment(data)
    output: list[dict[str, object]] = []
    for q, removed_states in enumerate(states):
        retained = (subtract_moments(total, removed) for removed in removed_states)
        output.append(
            {
                "q": q,
                "state_count": len(removed_states),
                "endpoints": endpoints(len(data) - q, retained),
            }
        )
    return output, elapsed


def nondegenerate_random_data(rng: random.Random, n: int, bound: int) -> list[Point]:
    while True:
        data = [(rng.randint(-bound, bound), rng.randint(-bound, bound)) for _ in range(n)]
        if correlation(n, total_moment(data)) is not None:
            return data


def endpoint_error(left: object, right: object) -> float:
    if left is None or right is None:
        return 0.0 if left == right else math.inf
    left_pair = tuple(left)  # type: ignore[arg-type]
    right_pair = tuple(right)  # type: ignore[arg-type]
    return max(abs(float(a) - float(b)) for a, b in zip(left_pair, right_pair))


def validation_suite(seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    cases: list[dict[str, object]] = []
    maximum_error = 0.0
    all_state_counts_match = True
    for n in (10, 12, 14, 16):
        for trial in range(6):
            data = nondegenerate_random_data(rng, n, bound=3)
            exhaustive_started = time.perf_counter()
            exhaustive = exhaustive_endpoints(data, k=4)
            exhaustive_seconds = time.perf_counter() - exhaustive_started
            dynamic, dp_seconds = dp_endpoints(data, k=4)
            errors = [
                endpoint_error(exact["endpoints"], reached["endpoints"])
                for exact, reached in zip(exhaustive, dynamic)
            ]
            counts_match = all(
                exact["distinct_removed_states"] == reached["state_count"]
                for exact, reached in zip(exhaustive, dynamic)
            )
            maximum_error = max(maximum_error, max(errors))
            all_state_counts_match = all_state_counts_match and counts_match
            cases.append(
                {
                    "n": n,
                    "trial": trial,
                    "endpoint_max_abs_error": max(errors),
                    "state_counts_match": counts_match,
                    "exhaustive_seconds": exhaustive_seconds,
                    "dp_seconds": dp_seconds,
                    "speedup": exhaustive_seconds / dp_seconds if dp_seconds else math.inf,
                    "q4_subsets": exhaustive[4]["subset_count"],
                    "q4_states": dynamic[4]["state_count"],
                }
            )
    return {
        "case_count": len(cases),
        "maximum_endpoint_abs_error": maximum_error,
        "all_state_counts_match": all_state_counts_match,
        "median_speedup": statistics.median(float(case["speedup"]) for case in cases),
        "cases": cases,
    }


def repeated_alphabet_scaling(seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed + 1)
    alphabet = [(x, y) for x in (-2, 0, 2) for y in (-2, 0, 2)]
    output: list[dict[str, object]] = []
    for n in (32, 64, 128, 256, 512, 1024):
        data = [rng.choice(alphabet) for _ in range(n)]
        dynamic, elapsed = dp_endpoints(data, k=4)
        output.append(
            {
                "n": n,
                "k": 4,
                "alphabet_size": len(alphabet),
                "seconds": elapsed,
                "state_counts": [item["state_count"] for item in dynamic],
            }
        )
    return output


def output_sensitive_scaling(seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed + 2)
    output: list[dict[str, object]] = []
    for n in (16, 20, 24, 28, 32, 36):
        data = nondegenerate_random_data(rng, n, bound=10_000)
        dynamic, elapsed = dp_endpoints(data, k=4)
        output.append(
            {
                "n": n,
                "k": 4,
                "coordinate_bound": 10_000,
                "seconds": elapsed,
                "state_counts": [item["state_count"] for item in dynamic],
                "q4_subset_count": math.comb(n, 4),
                "q4_collision_ratio": float(dynamic[4]["state_count"]) / math.comb(n, 4),
            }
        )
    return output


def numeric_range_scaling(seed: int) -> list[dict[str, object]]:
    rng = random.Random(seed + 3)
    output: list[dict[str, object]] = []
    for bound in (1, 2, 4, 8, 16, 64):
        data = nondegenerate_random_data(rng, n=32, bound=bound)
        dynamic, elapsed = dp_endpoints(data, k=4)
        output.append(
            {
                "n": 32,
                "k": 4,
                "coordinate_bound": bound,
                "seconds": elapsed,
                "state_counts": [item["state_count"] for item in dynamic],
                "q4_subset_count": math.comb(32, 4),
                "q4_collision_ratio": float(dynamic[4]["state_count"]) / math.comb(32, 4),
            }
        )
    return output


def machine_metadata() -> dict[str, object]:
    memory_kib = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                memory_kib = int(line.split()[1])
                break
    except OSError:
        pass
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "logical_cpus": os.cpu_count(),
        "memory_kib": memory_kib,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    started = time.perf_counter()
    result = {
        "schema_version": 1,
        "seed": args.seed,
        "machine": machine_metadata(),
        "validation": validation_suite(args.seed),
        "repeated_alphabet_scaling": repeated_alphabet_scaling(args.seed),
        "output_sensitive_scaling": output_sensitive_scaling(args.seed),
        "numeric_range_scaling": numeric_range_scaling(args.seed),
    }
    result["total_seconds"] = time.perf_counter() - started
    encoded = json.dumps(result, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
