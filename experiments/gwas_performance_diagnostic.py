"""Isolate the effects of the test cutoff, local noise and the replacement radius."""

import argparse
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import laplace, multinomial

from deletion_profile import critical_correlation
from fast_dti_stress import compositions, distance_maps
from gwas_local_inputs import EPSILONS, REPETITIONS, SEED, local_reports
from gwas_hapmap import TARGET_SNP, load_hapmap
from gwas_bounded_edits import TRAIT_BOUNDS
from radial_laplace_comparison import critical_labels


def correlation(x, y):
    dx = x - x.mean(axis=-1, keepdims=True)
    dy = y - y.mean(axis=-1, keepdims=True)
    denom = np.sqrt((dx**2).sum(axis=-1) * (dy**2).sum(axis=-1))
    return np.divide((dx * dy).sum(axis=-1), denom, out=np.full_like(denom, np.nan), where=denom > 0)


def local_diagnostic(x, y, index, cutoffs):
    # Fix the genotypes and fit the synthetic trait to the observed signal and scatter.
    design = np.column_stack((np.ones(len(x)), x))
    intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    fitted = intercept + slope * x
    residual_sd = np.sqrt(np.sum((y - fitted)**2) / (len(x) - 2))
    fixed_rng = np.random.default_rng(np.random.SeedSequence([SEED, index, EPSILONS.index(8)]))
    trait_rng = np.random.default_rng(SEED)
    simulated_noise_rng = np.random.default_rng(SEED + 1)
    draws = {k: [] for k in ("dosage_only", "trait_only", "both", "simulated_raw", "simulated_private")}
    for start in range(0, REPETITIONS, 500):
        size = min(500, REPETITIONS - start)
        dose, trait = local_reports(x, y, 8, fixed_rng, size)
        draws["dosage_only"].append(correlation(dose, y))
        draws["trait_only"].append(correlation(x, trait))
        draws["both"].append(correlation(dose, trait))
        simulated = np.clip(fitted + trait_rng.normal(0, residual_sd, (size, len(x))), *TRAIT_BOUNDS)
        sim_dose, sim_trait = local_reports(x, simulated, 8, simulated_noise_rng, size)
        draws["simulated_raw"].append(correlation(x, simulated))
        draws["simulated_private"].append(correlation(sim_dose, sim_trait))
    values = {k: np.concatenate(parts) for k, parts in draws.items()}
    if any(not np.isfinite(r).all() for r in values.values()):
        raise ValueError("Undefined correlations require separate denominators")
    rows = []
    for alpha in cutoffs:
        threshold = critical_correlation(len(x), alpha)
        positive = np.abs(values["simulated_raw"]) >= threshold
        rows.append({
            "alpha": alpha, "critical_abs_r": threshold,
            "observed_positive_reports": {
                k: int(np.sum(np.abs(values[k]) >= threshold)) for k in ("both", "dosage_only", "trait_only")
            },
            "simulated_original_positives": int(positive.sum()),
            "simulated_recovered_positives": int(np.sum(positive & (np.abs(values["simulated_private"]) >= threshold))),
        })
    return {
        "epsilon": 8, "runs_per_design": REPETITIONS, "n": len(x),
        "trait_sd": y.std(ddof=1), "observed_r": float(correlation(x, y)),
        "synthetic_trait_fit": {"intercept": intercept, "slope": slope, "residual_sd": residual_sd},
        "median_correlations": {k: float(np.median(r)) for k, r in values.items()}, "rows": rows,
    }


def central_sign_diagnostic(cutoffs):
    # Match the archived n=80, population correlation 0.6 four-point experiment.
    states = list(compositions(80, 4))
    mass = multinomial.pmf(states, 80, [0.4, 0.1, 0.1, 0.4])
    rows = []
    for alpha in cutoffs:
        threshold = Fraction(format(critical_correlation(80, alpha), ".12f"))
        labels = critical_labels(states, threshold)
        radii = distance_maps(states, labels)
        scores = np.array([radii[s] - 1 for s in states])
        defined = np.array([labels[s] in {"significant", "nonsignificant"} for s in states])
        release = laplace.sf(math.log(1 / (2e-4)) - 2 * scores)
        rows.append({"alpha": alpha, "coverage": float(mass @ (release * defined))})
    return {"n": 80, "population_correlation": 0.6, "epsilon": 2, "delta": 1e-4, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument("--results", type=Path, default=Path("experiments/results"))
    args = parser.parse_args()
    out = args.results / "gwas"
    scan = json.loads((out / "gwas_results.json").read_text())
    markers, genotypes, y = load_hapmap(args.cache)
    index = markers.index[markers["snp"] == TARGET_SNP].item()
    cutoffs = [0.05, scan["bonferroni_alpha"], 5e-8]
    x = genotypes[:, index]
    if not np.isfinite(x).all():
        raise ValueError("Incomplete genotype data for the selected marker")
    local = local_diagnostic(x.astype(int), y, index, cutoffs)
    reference = json.loads((out / "local_inputs.json").read_text())["loci"][TARGET_SNP]["rows"]
    if local["rows"][1]["observed_positive_reports"]["both"] != next(r["significant"] for r in reference if r["epsilon"] == 8):
        raise ValueError("The fixed-cohort replay disagrees with the archived results")
    variance = json.loads((args.results / "venue-suite/privacy/expanded_privacy_utility.json").read_text())
    radii = Counter(
        p["radii"]["0.05"]["radius"] or "above_five" for c in variance["cells"] for p in c["profiles"]
    )
    result = {"marker": TARGET_SNP, "local": local, "central_signs": central_sign_diagnostic(cutoffs),
              "variance_reversal_radius_counts_at_alpha_0.05": dict(radii)}
    (out / "performance_diagnostic.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
