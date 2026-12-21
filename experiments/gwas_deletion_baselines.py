"""Compare uniform and greedy deletion searches at the two audited HapMap loci."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from deletion_profile import combination_chunks, correlation_from_moments, critical_correlation, lift
from gwas_hapmap import load_hapmap


def compare_searches(
    x: np.ndarray, y: np.ndarray, alpha: float, radius: int, significant: bool
) -> dict:
    rows = lift(x, y)
    n = len(rows)
    total = rows.sum(axis=0)
    base_r = correlation_from_moments(n, total)[0]
    if bool(abs(base_r) >= critical_correlation(n, alpha)) != significant:
        raise ValueError("Baseline decision disagrees with the archived genome scan")

    layers = []
    for q in range(1, radius + 1):
        cutoff = critical_correlation(n - q, alpha)
        reversals = tested = 0
        for removed in combination_chunks(n, q, 60_000):
            r = correlation_from_moments(n - q, total - rows[removed].sum(axis=1))
            if not np.isfinite(r).all():
                raise ValueError("An audited subset has an undefined correlation")
            tested += len(r)
            reversals += int(np.count_nonzero((np.abs(r) >= cutoff) != significant))
        if tested != math.comb(n, q) or bool(reversals) != (q == radius):
            raise ValueError("Enumeration disagrees with the archived first reversal radius")
        layers.append(dict(deletions=q, subsets=tested, reversals=reversals))

    # Each step chooses the largest movement toward the opposite decision.
    # argmin and argmax break ties by the original complete-case row order.
    remaining = np.arange(n)
    retained = total.copy()
    for q in range(1, radius + 1):
        candidates = np.abs(correlation_from_moments(n - q, retained - rows[remaining]))
        best = int(np.argmin(candidates) if significant else np.argmax(candidates))
        chosen = remaining[best]
        if bool(candidates[best] >= critical_correlation(n - q, alpha)) != significant:
            break
        retained -= rows[chosen]
        remaining = np.delete(remaining, best)
    else:
        q = None

    p = layers[-1]["reversals"] / layers[-1]["subsets"]
    draws = 1000
    success = 1.0 if p == 1 else -math.expm1(draws * math.log1p(-p))
    return {
        "n": n,
        "layers": layers,
        "greedy_witness_size": q,
        "uniform_independent_draws": draws,
        "uniform_success_probability": success,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/gwas"),
                        help="Directory containing the genome scan and receiving the baseline results")
    args = parser.parse_args()
    scan = json.loads((args.output / "gwas_results.json").read_text())
    markers, genotypes, phenotype = load_hapmap(args.cache)
    loci = {}
    for marker in scan["selected"]:
        snp = marker["snp"]
        column = genotypes[:, markers.index[markers["snp"] == snp].item()]
        present = np.isfinite(column)
        loci[snp] = compare_searches(
            column[present], phenotype[present], scan["bonferroni_alpha"],
            marker["profile"]["dti"], marker["profile"]["base_significant"],
        )
    (args.output / "deletion_baselines.json").write_text(json.dumps(loci, indent=2) + "\n")


if __name__ == "__main__":
    main()
