"""Single-marker local perturbation on the public HapMap tutorial data."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

from deletion_profile import critical_correlation
from gwas_bounded_edits import TRAIT_BOUNDS
from gwas_hapmap import load_hapmap


EPSILONS = (0.25, 0.5, 1, 2, 4, 8)
REPETITIONS = 20_000
SEED = 20261212


def local_reports(x, y, epsilon, rng, size):
    """Randomize both coordinates independently with half the participant budget each."""
    low, high = TRAIT_BOUNDS
    half = epsilon / 2
    shape = (size, len(x))
    keep = math.exp(half) / (math.exp(half) + 2)
    other = (x + rng.integers(1, 3, size=shape)) % 3
    dosage = np.where(rng.random(shape) < keep, x, other)
    noisy_trait = y + rng.laplace(0, (high - low) / half, size=shape)
    return dosage, np.clip(noisy_trait, low, high)


def simulate(x, y, epsilon, cutoff, rng):
    n = len(x)
    if not np.isin(x, (0, 1, 2)).all() or not np.isfinite(y).all():
        raise ValueError("The local channel requires complete participant pairs")
    y = np.clip(y, *TRAIT_BOUNDS)
    critical = critical_correlation(n, cutoff)
    significant = undefined = 0
    for start in range(0, REPETITIONS, 500):
        size = min(500, REPETITIONS - start)
        dose, trait = local_reports(x, y, epsilon, rng, size)
        dx = dose - dose.mean(axis=1, keepdims=True)
        dy = trait - trait.mean(axis=1, keepdims=True)
        denominator = np.sqrt((dx**2).sum(axis=1) * (dy**2).sum(axis=1))
        valid = denominator > 0
        significant += int(np.sum(valid & (np.abs((dx * dy).sum(axis=1)) >= critical * denominator)))
        undefined += int(np.sum(~valid))
    interval = binomtest(significant, REPETITIONS).proportion_ci(confidence_level=0.95)
    return {
        "epsilon": epsilon, "runs": REPETITIONS, "significant": significant,
        "nonsignificant": REPETITIONS - significant - undefined, "abstain": undefined,
        "significant_rate_ci95": [float(interval.low), float(interval.high)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/gwas"))
    args = parser.parse_args()
    scan = json.loads((args.output / "gwas_results.json").read_text())
    markers, genotypes, y = load_hapmap(args.cache)
    loci = {}
    for marker in scan["selected"]:
        snp = marker["snp"]
        index = markers.index[markers["snp"] == snp].item()
        x = genotypes[:, index]
        if not np.isfinite(x).all() or len(x) != marker["n"]:
            raise ValueError("The fixed-cohort audit requires a dosage for every participant")
        x = x.astype(int)
        loci[snp] = {
            "n": len(x), "empirical_significant": marker["profile"]["base_significant"],
            "rows": [
                simulate(x, y, eps, scan["bonferroni_alpha"],
                         np.random.default_rng(np.random.SeedSequence([SEED, index, i])))
                for i, eps in enumerate(EPSILONS)
            ],
        }
    result = {"seed": SEED, "trait_bounds": TRAIT_BOUNDS, "cutoff": scan["bonferroni_alpha"],
              "scope": "separate fixed-marker queries of the complete public tutorial cohort",
              "privacy": "pure epsilon local DP per participant per query, split equally across coordinates",
              "loci": loci}
    (args.output / "local_inputs.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
