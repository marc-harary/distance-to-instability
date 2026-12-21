#!/usr/bin/env python3
"""Exact additive lifts for dense finite-rank interaction statistics.

For an exponent tuple ``a=(a_1,...,a_d)``, let the symmetric kernel be

    h_a(x_1,...,x_d) = (1/d!) sum_sigma prod_j x_j^{a_{sigma(j)}}.

The complete U-statistic sum over all d-subsets is recovered from additive
power sums by Möbius inversion on the partition lattice:

    sum_{i_1<...<i_d} h_a(x_{i_1},...,x_{i_d})
      = (1/d!) sum_pi mu(pi) prod_{B in pi} p_{sum_{j in B} a_j},

where p_r=sum_i x_i^r and
mu(pi)=prod_B (-1)^(|B|-1)(|B|-1)!.

The script verifies the identity in exact rational arithmetic and compares an
edit-ball dynamic program on the lifted power sums with exhaustive relabeling.
It then scales the exact DP for a dense mixture of pair, triple, and quadruple
interactions.  No floating-point value enters a reachability decision.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import time
from fractions import Fraction
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_style import apply_paper_style


SEED = 20261120 + 83
Term = tuple[Fraction, tuple[int, ...]]


apply_paper_style()


def set_partitions(size: int) -> list[tuple[tuple[int, ...], ...]]:
    """Return each partition of range(size) once, in canonical block order."""
    if size == 0:
        return [tuple()]
    partitions: list[tuple[tuple[int, ...], ...]] = [((0,),)]
    for item in range(1, size):
        expanded: list[tuple[tuple[int, ...], ...]] = []
        for partition in partitions:
            for index in range(len(partition)):
                blocks = list(partition)
                blocks[index] = blocks[index] + (item,)
                expanded.append(tuple(blocks))
            expanded.append(partition + ((item,),))
        partitions = expanded
    return partitions


def partition_mobius(partition: tuple[tuple[int, ...], ...]) -> int:
    value = 1
    for block in partition:
        value *= (-1) ** (len(block) - 1) * math.factorial(len(block) - 1)
    return value


def required_powers(terms: Iterable[Term]) -> tuple[int, ...]:
    powers: set[int] = set()
    for _coefficient, exponents in terms:
        for partition in set_partitions(len(exponents)):
            for block in partition:
                powers.add(sum(exponents[index] for index in block))
    return tuple(sorted(powers))


def power_sums(records: Iterable[int], powers: tuple[int, ...]) -> dict[int, int]:
    values = tuple(records)
    return {power: sum(value**power for value in values) for power in powers}


def lifted_term(power_sum: dict[int, int], exponents: tuple[int, ...]) -> Fraction:
    total = 0
    for partition in set_partitions(len(exponents)):
        contribution = partition_mobius(partition)
        for block in partition:
            contribution *= power_sum[sum(exponents[index] for index in block)]
        total += contribution
    return Fraction(total, math.factorial(len(exponents)))


def lifted_statistic_from_sums(power_sum: dict[int, int], terms: tuple[Term, ...]) -> Fraction:
    return sum(
        (coefficient * lifted_term(power_sum, exponents) for coefficient, exponents in terms),
        Fraction(),
    )


def lifted_statistic(records: tuple[int, ...], terms: tuple[Term, ...]) -> Fraction:
    powers = required_powers(terms)
    return lifted_statistic_from_sums(power_sums(records, powers), terms)


def symmetric_tensor(values: tuple[int, ...], exponents: tuple[int, ...]) -> Fraction:
    total = 0
    for permutation in itertools.permutations(exponents):
        product = 1
        for value, exponent in zip(values, permutation):
            product *= value**exponent
        total += product
    return Fraction(total, math.factorial(len(exponents)))


def direct_statistic(records: tuple[int, ...], terms: tuple[Term, ...]) -> Fraction:
    total = Fraction()
    for coefficient, exponents in terms:
        for indices in itertools.combinations(range(len(records)), len(exponents)):
            values = tuple(records[index] for index in indices)
            total += coefficient * symmetric_tensor(values, exponents)
    return total


def lifted_edit_ball(
    observed: tuple[int, ...],
    alphabet: tuple[int, ...],
    maximum_edits: int,
    terms: tuple[Term, ...],
) -> dict[str, object]:
    powers = required_powers(terms)
    states: dict[tuple[int, tuple[int, ...]], tuple[int, ...]] = {(0, (0,) * len(powers)): tuple()}
    maximum_layer_states = 1
    for original in observed:
        next_states: dict[tuple[int, tuple[int, ...]], tuple[int, ...]] = {}
        for (edits, summary), witness in states.items():
            for replacement in alphabet:
                new_edits = edits + int(replacement != original)
                if new_edits > maximum_edits:
                    continue
                new_summary = tuple(
                    summary[index] + replacement**power
                    for index, power in enumerate(powers)
                )
                next_states.setdefault((new_edits, new_summary), witness + (replacement,))
        states = next_states
        maximum_layer_states = max(maximum_layer_states, len(states))
    values_by_radius: list[set[Fraction]] = []
    witnesses: dict[tuple[int, Fraction], tuple[int, ...]] = {}
    for radius in range(maximum_edits + 1):
        values: set[Fraction] = set()
        for (edits, summary), witness in states.items():
            if edits > radius:
                continue
            moment_map = dict(zip(powers, summary))
            value = lifted_statistic_from_sums(moment_map, terms)
            values.add(value)
            witnesses.setdefault((radius, value), witness)
        values_by_radius.append(values)
    return {
        "powers": powers,
        "terminal_summary_states": len(states),
        "maximum_layer_states": maximum_layer_states,
        "values_by_radius": values_by_radius,
        "witnesses": witnesses,
    }


def exhaustive_edit_ball(
    observed: tuple[int, ...],
    alphabet: tuple[int, ...],
    maximum_edits: int,
    terms: tuple[Term, ...],
) -> list[set[Fraction]]:
    values = [set() for _ in range(maximum_edits + 1)]
    for candidate in itertools.product(alphabet, repeat=len(observed)):
        distance = sum(left != right for left, right in zip(observed, candidate))
        if distance > maximum_edits:
            continue
        statistic = direct_statistic(candidate, terms)
        for radius in range(distance, maximum_edits + 1):
            values[radius].add(statistic)
    return values


def fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def run(quick: bool) -> dict[str, object]:
    rng = random.Random(SEED)
    alphabet = (-1, 0, 1)
    families: tuple[tuple[str, tuple[Term, ...]], ...] = (
        ("pair", ((Fraction(3, 2), (1, 2)),)),
        ("triple", ((Fraction(-2, 3), (1, 1, 2)),)),
        ("quadruple", ((Fraction(5, 4), (1, 1, 1, 1)),)),
        (
            "mixed",
            (
                (Fraction(3, 2), (1, 2)),
                (Fraction(-2, 3), (1, 1, 2)),
                (Fraction(5, 4), (1, 1, 1, 1)),
            ),
        ),
    )
    identity_checks = []
    for family, terms in families:
        for case_index in range(2 if quick else 8):
            n = rng.randint(4, 6 if quick else 8)
            records = tuple(rng.choice(alphabet) for _ in range(n))
            direct = direct_statistic(records, terms)
            lifted = lifted_statistic(records, terms)
            identity_checks.append(
                {
                    "family": family,
                    "case": case_index,
                    "n": n,
                    "records": list(records),
                    "direct": fraction_text(direct),
                    "lifted": fraction_text(lifted),
                    "match": direct == lifted,
                }
            )
    if not all(row["match"] for row in identity_checks):
        raise AssertionError("partition-lattice lift failed")

    reachability_checks = []
    mixed_terms = dict(families)["mixed"]
    for case_index in range(3 if quick else 12):
        n = rng.randint(4, 5 if quick else 7)
        observed = tuple(rng.choice(alphabet) for _ in range(n))
        maximum_edits = 1 if quick else 2
        lifted = lifted_edit_ball(observed, alphabet, maximum_edits, mixed_terms)
        exhaustive = exhaustive_edit_ball(observed, alphabet, maximum_edits, mixed_terms)
        lifted_values = lifted["values_by_radius"]
        match = all(left == right for left, right in zip(lifted_values, exhaustive))
        reachability_checks.append(
            {
                "case": case_index,
                "n": n,
                "observed": list(observed),
                "maximum_edits": maximum_edits,
                "powers": list(lifted["powers"]),
                "terminal_summary_states": lifted["terminal_summary_states"],
                "maximum_layer_states": lifted["maximum_layer_states"],
                "reachable_values": [len(values) for values in lifted_values],
                "match": match,
            }
        )
    if not all(row["match"] for row in reachability_checks):
        raise AssertionError("lifted edit-ball reachability failed")

    scaling = []
    sizes = (32, 64) if quick else (32, 64, 128, 256, 512, 1024)
    for n in sizes:
        observed = tuple(alphabet[index % len(alphabet)] for index in range(n))
        started = time.perf_counter()
        lifted = lifted_edit_ball(observed, alphabet, 3, mixed_terms)
        elapsed = time.perf_counter() - started
        values = lifted["values_by_radius"][-1]
        scaling.append(
            {
                "n": n,
                "maximum_edits": 3,
                "seconds": elapsed,
                "terminal_summary_states": lifted["terminal_summary_states"],
                "maximum_layer_states": lifted["maximum_layer_states"],
                "reachable_dense_statistic_values": len(values),
                "minimum": fraction_text(min(values)),
                "maximum": fraction_text(max(values)),
            }
        )
    return {
        "schema_version": 1,
        "seed": SEED,
        "guarantee": "exact partition-lattice additive lift and exact finite-alphabet edit-ball reachability",
        "kernel_families": [family for family, _terms in families],
        "mixed_terms": [
            {"coefficient": fraction_text(coefficient), "exponents": list(exponents)}
            for coefficient, exponents in mixed_terms
        ],
        "summary": {
            "identity_checks": len(identity_checks),
            "identity_matches": sum(bool(row["match"]) for row in identity_checks),
            "reachability_checks": len(reachability_checks),
            "reachability_matches": sum(bool(row["match"]) for row in reachability_checks),
            "largest_n": max(row["n"] for row in scaling),
            "maximum_interaction_order": 4,
            "required_power_sums": list(required_powers(mixed_terms)),
        },
        "identity_validation": identity_checks,
        "reachability_validation": reachability_checks,
        "scaling": scaling,
    }


def plot(results: dict[str, object], output: Path) -> None:
    scaling = results["scaling"]
    n = np.asarray([row["n"] for row in scaling])
    states = np.asarray([row["maximum_layer_states"] for row in scaling])
    values = np.asarray([row["reachable_dense_statistic_values"] for row in scaling])
    seconds = np.asarray([row["seconds"] for row in scaling])
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    axes[0].plot(n, states, "o-", label="lifted summary states")
    axes[0].plot(n, values, "s-", label="dense statistic values")
    axes[0].set_yscale("log")
    axes[0].set_xlabel("records n")
    axes[0].set_ylabel("reachable states")
    axes[0].set_title("(a) Dense interactions through additive moments")
    axes[0].legend(frameon=False)
    axes[1].plot(n, seconds, "o-", color="#aa2e25")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("records n")
    axes[1].set_ylabel("wall time (seconds)")
    axes[1].set_title("(b) Exact radius-three dynamic program")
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
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/research/finite-rank-interactions"),
    )
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = run(args.quick)
    result_path = args.output / "finite_rank_interactions.json"
    result_path.write_text(json.dumps(results, indent=2) + "\n")
    plot(results, args.output / "finite_rank_interactions")
    print(json.dumps(results["summary"], indent=2))


if __name__ == "__main__":
    main()
