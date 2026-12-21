"""Summarize the full-replacement variance benchmark for the short paper."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import fmean


METHODS = ("Laplace PTR", "randomized response", "naive p-value Laplace")
DEFAULT_INPUT = Path(__file__).resolve().parent / "results/venue-suite/privacy/expanded_privacy_utility.json"

def small_sample_frontier(benchmark: dict) -> dict:
    """Bound total expected answers, granting a certain answer to every censored case."""
    from expanded_privacy_utility import optimal_selective_probability, ptr_probability

    eps, delta, alpha = 2, 1e-4, 0.05
    cap = benchmark["design"]["maximum_radius"]
    counts = Counter()
    expected = public_n_expected = 0.0
    for cell in benchmark["cells"]:
        radii = Counter(p["radii"][str(alpha)]["radius"] for p in cell["profiles"])
        counts.update(radii)
        for radius, count in radii.items():
            capped = cap + 1 if radius is None else radius
            expected += count * ptr_probability(capped, eps, delta)
            public_n_expected += count * ptr_probability(capped, eps, 1/cell["n"]**2)
    censored = counts.pop(None, 0)
    upper = censored + sum(count * optimal_selective_probability(radius, eps, delta)
                           for radius, count in counts.items())
    return {"epsilon": eps, "delta": delta, "alpha": alpha, "exact_radii": dict(sorted(counts.items())),
            "censored": censored, "expected_ptr_answers": expected, "selectively_correct_upper": upper,
            "coverage_delta_inverse_n_squared": public_n_expected/(sum(counts.values())+censored)}


def tabulate(benchmark: dict, *, alpha: float = 0.05, delta: float = 1e-4) -> list[dict]:
    design = benchmark["design"]
    expected = {(n, factor) for n in design["n"] for factor in design["standard_deviation_factors"]}
    # Match the equal weighting of design cells used for the mechanism rates.
    positive = fmean(
        fmean(p["radii"][str(alpha)]["base_decision"] for p in cell["profiles"])
        for cell in benchmark["cells"]
    )
    reports = []
    for eps in design["epsilons"]:
        rows = [r for r in benchmark["rows"]
                if (r["epsilon"], r["delta"], r["alpha"]) == (eps, delta, alpha)]
        metrics = {}
        for method in METHODS:
            cells = [r for r in rows if r["mechanism"] == method]
            if len(cells) != len(expected) or {(r["n"], r["sd_factor"]) for r in cells} != expected:
                raise ValueError(f"Unpaired design for {method} at epsilon {eps}")
            metrics[method] = {
                "coverage": fmean(1 - r["abstention_probability"] for r in cells),
                "wrong": fmean(r["oracle_disagreement_probability"] for r in cells),
            }
        ptr = metrics[METHODS[0]]
        if ptr["wrong"] != 0 or any(metrics[m]["coverage"] != 1 for m in METHODS[1:]):
            raise ValueError("Release contracts disagree with the benchmark design")
        for method in METHODS:
            item = metrics[method]
            reject = fmean(r["reject_probability"] for r in rows if r["mechanism"] == method)
            if method == "Laplace PTR":
                tp, tn = reject, item["coverage"] - reject
                fp = fn = 0.0
                abstain_positive, abstain_negative = positive - tp, (1 - positive) - tn
            else:
                # Always-answer rules have wrong = FP + FN and reject = TP + FP.
                tp = (positive + reject - item["wrong"]) / 2
                fp, fn = reject - tp, positive - tp
                tn = (1 - positive) - fp
                abstain_positive = abstain_negative = 0.0
            item["outcome_mass"] = {
                "true_positive": tp, "false_negative": fn, "positive_abstention": abstain_positive,
                "false_positive": fp, "true_negative": tn, "negative_abstention": abstain_negative,
            }
            item["positive_yield"] = tp / positive
            item["negative_yield"] = tn / (1 - positive)
            # A discovery is a released positive. A positive abstention is a
            # missed discovery for recall and F1, but is not a negative report.
            item["discovery_precision"] = tp / (tp + fp) if tp + fp else None
            f1_denominator = 2 * tp + fp + fn + abstain_positive
            item["discovery_f1"] = 2 * tp / f1_denominator if f1_denominator else None
            answered_f1_denominator = 2 * tp + fp + fn
            item["recall_given_answer"] = tp / (tp + fn) if tp + fn else None
            item["f1_given_answer"] = 2 * tp / answered_f1_denominator if answered_f1_denominator else None
            item["error_given_answer"] = item["wrong"] / item["coverage"] if item["coverage"] else None
            if min(item["outcome_mass"].values()) < -1e-12:
                raise ValueError(f"Invalid joint outcome probabilities for {method}")
        crossovers = {m: metrics[m]["wrong"] / (1 - ptr["coverage"]) for m in METHODS[1:]}
        reports.append({"epsilon": eps, "delta": delta, "alpha": alpha,
                        "metrics": metrics, "abstention_loss_crossover": crossovers})
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--format", choices=("json", "csv"), default="json")
    parser.add_argument("--full-grid", action="store_true", help="Include all archived alpha and delta values")
    parser.add_argument("--release-bound", action="store_true", help="Print the small-sample optimality comparison")
    args = parser.parse_args()
    benchmark = json.loads(args.input.read_text())
    if args.release_bound:
        print(json.dumps(small_sample_frontier(benchmark), indent=2))
        sys.exit(0)
    if args.full_grid:
        design = benchmark["design"]
        reports = [row for alpha in design["alphas"] for delta in design["deltas"]
                   for row in tabulate(benchmark, alpha=alpha, delta=delta)]
    else:
        reports = tabulate(benchmark)
    if args.format == "json":
        print(json.dumps(reports, indent=2))
    else:
        sizes = [len(c["profiles"]) for c in benchmark["cells"]]
        if len(set(sizes)) != 1:
            raise ValueError("Expected-count export requires equally sized design cells")
        total = sum(sizes)
        writer = None
        for report in reports:
            for method, item in report["metrics"].items():
                row = {"epsilon": report["epsilon"], "delta": report["delta"], "alpha": report["alpha"],
                       "mechanism": method, "datasets": total}
                row.update({f"expected_{key}": mass * total for key, mass in item["outcome_mass"].items()})
                row.update(precision=item["discovery_precision"], recall=item["positive_yield"],
                           f1=item["discovery_f1"], coverage=item["coverage"],
                           expected_answered=total * item["coverage"],
                           recall_given_answer=item["recall_given_answer"], f1_given_answer=item["f1_given_answer"])
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
