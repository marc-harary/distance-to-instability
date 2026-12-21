#!/usr/bin/env python3
"""Exact edit-ball reachability for bounded-width interaction statistics.

The statistic is an integer-valued finite-range pairwise model

    F(x) = sum_i h_i(x_i) + sum_{i-j in E} J_ij(x_i,x_j),

where every edge joins variables at distance at most ``width`` in the supplied
order.  Dynamic programming keeps only the last ``width`` labels, the exact
Hamming edit count, and the reachable statistic values.  This is a concrete
path-decomposition implementation of the bounded-treewidth extension in the
monograph.  Exhaustive enumeration independently checks every small case.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import apply_paper_style


SEED = 20261120
ALPHABET = (-1, 1)

apply_paper_style()


def make_instance(n: int, width: int, rng: random.Random) -> dict[str, object]:
    observed = tuple(rng.choice(ALPHABET) for _ in range(n))
    fields = tuple(rng.randint(-3, 3) for _ in range(n))
    couplings = {
        (left, right): rng.randint(-2, 2)
        for right in range(n)
        for left in range(max(0, right - width), right)
    }
    return {
        "n": n,
        "width": width,
        "observed": observed,
        "fields": fields,
        "couplings": couplings,
    }


def statistic(instance: dict[str, object], labels: tuple[int, ...]) -> int:
    fields = instance["fields"]
    couplings = instance["couplings"]
    value = sum(field * label for field, label in zip(fields, labels))
    value += sum(weight * labels[left] * labels[right] for (left, right), weight in couplings.items())
    return int(value)


def exact_reachability(instance: dict[str, object], max_edits: int) -> tuple[list[set[int]], list[int]]:
    """Return exact-radius reachable values and layer state counts."""
    n = int(instance["n"])
    width = int(instance["width"])
    observed = instance["observed"]
    fields = instance["fields"]
    couplings = instance["couplings"]
    # (trailing labels, edits) -> attainable partial scores
    states: dict[tuple[tuple[int, ...], int], set[int]] = {}
    layer_counts = []
    for index in range(n):
        updated: dict[tuple[tuple[int, ...], int], set[int]] = defaultdict(set)
        for label in ALPHABET:
            edit = int(label != observed[index])
            unary = fields[index] * label
            if index == 0:
                if edit <= max_edits:
                    updated[((label,), edit)].add(unary)
                continue
            for (trailing, prior_edits), values in states.items():
                edits = prior_edits + edit
                if edits > max_edits:
                    continue
                increment = unary
                start = index - len(trailing)
                for offset, previous in enumerate(trailing):
                    left = start + offset
                    increment += couplings.get((left, index), 0) * previous * label
                new_trailing = (trailing + (label,))[-width:]
                updated[(new_trailing, edits)].update(value + increment for value in values)
        states = dict(updated)
        layer_counts.append(sum(len(values) for values in states.values()))
    reachable = [set() for _ in range(max_edits + 1)]
    for (_, edits), values in states.items():
        reachable[edits].update(values)
    return reachable, layer_counts


def brute_reachability(instance: dict[str, object], max_edits: int) -> list[set[int]]:
    observed = instance["observed"]
    reachable = [set() for _ in range(max_edits + 1)]
    for labels in itertools.product(ALPHABET, repeat=len(observed)):
        edits = sum(left != right for left, right in zip(labels, observed))
        if edits <= max_edits:
            reachable[edits].add(statistic(instance, labels))
    return reachable


def first_threshold_crossing(reachable: list[set[int]], baseline: int) -> tuple[int | None, int]:
    """First radius that can reverse the sign decision, with one witness value."""
    baseline_sign = baseline >= 0
    cumulative: set[int] = set()
    for radius, values in enumerate(reachable):
        cumulative.update(values)
        witnesses = sorted(value for value in cumulative if (value >= 0) != baseline_sign)
        if witnesses:
            return radius, witnesses[0]
    return None, baseline


def run(quick: bool) -> dict[str, object]:
    rng = random.Random(SEED + 47)
    validation = []
    validation_ns = (8, 10) if quick else (8, 10, 12, 14)
    for width in (1, 2, 3):
        for n in validation_ns:
            if width >= n:
                continue
            instance = make_instance(n, width, rng)
            max_edits = min(4, n)
            reachable, layer_counts = exact_reachability(instance, max_edits)
            brute = brute_reachability(instance, max_edits)
            if reachable != brute:
                raise AssertionError("bounded-width DP disagrees with exhaustive enumeration")
            baseline = statistic(instance, instance["observed"])
            radius, witness = first_threshold_crossing(reachable, baseline)
            validation.append(
                {
                    "n": n,
                    "treewidth": width,
                    "max_edits": max_edits,
                    "reachable_values": sum(len(values) for values in reachable),
                    "maximum_layer_states": max(layer_counts),
                    "baseline": baseline,
                    "first_sign_change_radius": radius,
                    "sign_change_witness": witness,
                    "exhaustive_match": True,
                }
            )

    scaling = []
    sizes = (32, 64) if quick else (32, 64, 128, 256, 512)
    widths = (1, 2) if quick else (1, 2, 3, 4)
    for width in widths:
        for n in sizes:
            instance = make_instance(n, width, rng)
            started = time.perf_counter()
            reachable, layer_counts = exact_reachability(instance, 5)
            elapsed = time.perf_counter() - started
            baseline = statistic(instance, instance["observed"])
            radius, _ = first_threshold_crossing(reachable, baseline)
            scaling.append(
                {
                    "n": n,
                    "treewidth": width,
                    "alphabet_size": len(ALPHABET),
                    "max_edits": 5,
                    "seconds": elapsed,
                    "reachable_values": sum(len(values) for values in reachable),
                    "maximum_layer_states": max(layer_counts),
                    "first_sign_change_radius": radius,
                }
            )
    return {
        "schema_version": 1,
        "seed": SEED + 47,
        "model": "integer pairwise statistic on a power-of-path interaction graph",
        "guarantee": "exact Hamming-ball reachability by path-decomposition dynamic programming",
        "summary": {
            "exhaustive_checks": len(validation),
            "exhaustive_matches": sum(row["exhaustive_match"] for row in validation),
            "scaling_cases": len(scaling),
            "largest_n": max(row["n"] for row in scaling),
            "largest_treewidth": max(row["treewidth"] for row in scaling),
        },
        "validation": validation,
        "scaling": scaling,
    }


def plot(results: dict[str, object], stem: Path) -> None:
    rows = results["scaling"]
    fig, axes = plt.subplots(1, 2, figsize=(9.7, 3.9))
    for width in sorted({row["treewidth"] for row in rows}):
        selected = [row for row in rows if row["treewidth"] == width]
        axes[0].plot(
            [row["n"] for row in selected],
            [row["seconds"] for row in selected],
            marker="o",
            label=fr"$w={width}$",
        )
        axes[1].plot(
            [row["n"] for row in selected],
            [row["maximum_layer_states"] for row in selected],
            marker="o",
            label=fr"$w={width}$",
        )
    axes[0].set_title("(a) Exact message-passing time")
    axes[0].set_xlabel("variables n")
    axes[0].set_ylabel("wall time (seconds)")
    axes[0].set_yscale("log")
    axes[1].set_title("(b) Reachable message states")
    axes[1].set_xlabel("variables n")
    axes[1].set_ylabel("maximum stored score states")
    axes[1].set_yscale("log")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/venue-results/interaction-treewidth"),
    )
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--postprocess-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_path = args.output / "interaction_treewidth.json"
    if args.postprocess_only:
        results = json.loads(result_path.read_text())
    else:
        results = run(args.quick)
        result_path.write_text(json.dumps(results, indent=2) + "\n")
    plot(results, args.output / "interaction_treewidth")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
