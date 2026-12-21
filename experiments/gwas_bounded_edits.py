"""Smallest bounded insertion and replacement reversals at the two audited markers."""

import argparse
import json
from itertools import combinations_with_replacement, product
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

from gwas_hapmap import load_hapmap


DOSAGES = (0, 1, 2)
TRAIT_BOUNDS = (0.0, 12.0)


def single_additions(x, y):
    """Include the endpoints, zeros and stationary values of |r| on each dosage segment."""
    n = len(x)
    mx, my = x.mean(), y.mean()
    sxy = np.dot(x - mx, y - my)
    syy = np.dot(y - my, y - my)
    c = n / (n + 1)
    for dose in DOSAGES:
        a = dose - mx
        candidates = set(TRAIT_BOUNDS)
        if a != 0:
            candidates.add(my - sxy / (c * a))
        if sxy != 0:
            candidates.add(my + a * syy / sxy)
        for trait in sorted(candidates):
            if TRAIT_BOUNDS[0] <= trait <= TRAIT_BOUNDS[1]:
                yield (dose, float(trait))


def audit(x, y, alpha, significant):
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("The locus needs positive baseline variances")
    if not np.isin(x, DOSAGES).all() or y.min() < TRAIT_BOUNDS[0] or y.max() > TRAIT_BOUNDS[1]:
        raise ValueError("Observed record lies outside the declared edit domain")
    if (pearsonr(x, y).pvalue <= alpha) != significant:
        raise ValueError("Baseline decision disagrees with the archived scan")

    def evaluate(added, removed=None):
        retained_x = x if removed is None else np.delete(x, removed)
        retained_y = y if removed is None else np.delete(y, removed)
        xs, ys = zip(*added)
        p = float(pearsonr(np.append(retained_x, xs), np.append(retained_y, ys)).pvalue)
        return {"added": added, "p_value": p}

    def reverses(edit):
        return (edit["p_value"] <= alpha) != significant

    single = [evaluate([point]) for point in single_additions(x, y)]
    corners = list(product(DOSAGES, TRAIT_BOUNDS))
    insertion = next((w for w in single if reverses(w)), None)
    if insertion is None:
        # One insertion was excluded on the full continuous domain. One witness
        # among endpoint pairs suffices for the matching upper bound of two.
        pairs = (evaluate(pair) for pair in combinations_with_replacement(corners, 2))
        insertion = next((w for w in pairs if reverses(w)), None)
    replacements = (evaluate([point], i) for i in range(len(x)) for point in corners)
    replacement = next((w for w in replacements if reverses(w)), None)
    if insertion is None or replacement is None:
        raise ValueError("Search did not establish both minimum radii for this locus")
    return {
        "one_insertion_p_range": [min(w["p_value"] for w in single), max(w["p_value"] for w in single)],
        "insertion_radius": len(insertion["added"]), "insertion_witness": insertion,
        "replacement_radius": 1, "replacement_witness": replacement,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/gwas"))
    args = parser.parse_args()
    scan = json.loads((args.output / "gwas_results.json").read_text())
    markers, genotypes, phenotype = load_hapmap(args.cache)
    result = {"dosages": DOSAGES, "trait_range": TRAIT_BOUNDS, "cutoff": scan["bonferroni_alpha"], "loci": {}}
    for marker in scan["selected"]:
        snp = marker["snp"]
        column = genotypes[:, markers.index[markers["snp"] == snp].item()].astype(float)
        present = np.isfinite(column)
        result["loci"][snp] = audit(
            column[present], phenotype[present], result["cutoff"], marker["profile"]["base_significant"]
        )
    (args.output / "bounded_edits.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
