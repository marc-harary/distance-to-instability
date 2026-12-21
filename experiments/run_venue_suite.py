#!/usr/bin/env python3
"""Run the monograph's modular extended empirical suite."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=EXPERIMENTS / "venue-results",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=EXPERIMENTS / "results" / "additive-stress" / "additive_stress_results.json",
        help="Criteo/HMDA count-state artifact",
    )
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--privacy-replicates", type=int, default=2000)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    run(
        [
            sys.executable,
            str(EXPERIMENTS / "capture_environment.py"),
            "--output",
            str(args.output / "environment.json"),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "closed_form_endpoint_suite.py"),
            "--output",
            str(args.output / "closed-form" / "closed_form_endpoints.json"),
        ]
    )
    continuous = [
        sys.executable,
        str(EXPERIMENTS / "expanded_continuous_validation.py"),
        "--workers",
        str(args.workers),
        "--output",
        str(args.output / "continuous"),
    ]
    if args.quick:
        continuous.append("--quick")
    run(continuous)

    global_ols = [
        sys.executable,
        str(EXPERIMENTS / "global_certificate_ols.py"),
        "--output",
        str(args.output / "global-ols"),
    ]
    if args.quick:
        global_ols.append("--quick")
    run(global_ols)

    multivariate = [
        sys.executable,
        str(EXPERIMENTS / "multivariate_trace_certificate.py"),
        "--jobs",
        str(args.workers),
        "--output",
        str(args.output / "multivariate-trace"),
    ]
    if args.quick:
        multivariate.append("--quick")
    run(multivariate)

    interaction = [
        sys.executable,
        str(EXPERIMENTS / "interaction_treewidth.py"),
        "--output",
        str(args.output / "interaction-treewidth"),
    ]
    if args.quick:
        interaction.append("--quick")
    run(interaction)

    finite_rank = [
        sys.executable,
        str(EXPERIMENTS / "finite_rank_interactions.py"),
        "--output",
        str(args.output / "finite-rank-interactions"),
    ]
    if args.quick:
        finite_rank.append("--quick")
    run(finite_rank)

    fast_dti = [
        sys.executable,
        str(EXPERIMENTS / "fast_dti_certificate.py"),
        "--cache",
        str(EXPERIMENTS / "data-cache"),
        "--output",
        str(args.output / "fast-dti-certificate"),
    ]
    if args.quick:
        fast_dti.append("--quick")
    run(fast_dti)

    fast_dti_stress = [
        sys.executable,
        str(EXPERIMENTS / "fast_dti_stress.py"),
        "--output",
        str(args.output / "fast-dti-stress"),
    ]
    if args.quick:
        fast_dti_stress.append("--quick")
    run(fast_dti_stress)

    bayesian_dti = [
        sys.executable,
        str(EXPERIMENTS / "bayesian_dti.py"),
        "--output",
        str(args.output / "bayesian-dti"),
    ]
    if args.quick:
        bayesian_dti.append("--quick")
    run(bayesian_dti)

    matched_privacy = [
        sys.executable,
        str(EXPERIMENTS / "matched_privacy_benchmark.py"),
        "--output",
        str(args.output / "matched-privacy"),
    ]
    if args.quick:
        matched_privacy.append("--quick")
    run(matched_privacy)

    matched_regression = [
        sys.executable,
        str(EXPERIMENTS / "matched_privacy_regression.py"),
        "--output",
        str(args.output / "matched-regression"),
    ]
    if args.quick:
        matched_regression.append("--quick")
    run(matched_regression)
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "research" / "pcc-support" / "support_compatibility.py"),
            "--output",
            str(args.output / "pcc-two-support" / "support_compatibility.json"),
        ]
    )

    ols_baselines = [
        sys.executable,
        str(EXPERIMENTS / "ols_baseline_comparison.py"),
        "--cache",
        str(EXPERIMENTS / "data-cache"),
        "--output",
        str(args.output / "ols-baselines"),
    ]
    if args.quick:
        ols_baselines.append("--quick")
    run(ols_baselines)

    sage = shutil.which("sage")
    if sage is None:
        raise RuntimeError("Sage is required for the exact OLS and validated-boundary packages")
    run(
        [
            sage,
            "-python",
            str(EXPERIMENTS / "certified_ols_coefficient.py"),
            "--output",
            str(args.output / "certified-ols" / "certified_ols_coefficient.json"),
        ]
    )
    run(
        [
            sage,
            "-python",
            str(EXPERIMENTS / "validated_distribution_boundaries.py"),
            "--steps",
            "60" if args.quick else "90",
            "--output",
            str(args.output / "validated-distributions" / "validated_distribution_boundaries.json"),
        ]
    )
    run(
        [
            sage,
            "-python",
            str(EXPERIMENTS / "research" / "pcc-support" / "sharpness_certificate.py"),
            "--output",
            str(args.output / "pcc-two-support" / "sharpness_certificate.json"),
        ]
    )
    ols_q2_certificate = args.output / "ols-batch-q2" / "certified_simple_ols_q2.json"
    run(
        [
            sage,
            "-python",
            str(EXPERIMENTS / "research" / "ols-batch" / "certified_simple_ols_q2.py"),
            "--output",
            str(ols_q2_certificate),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "research" / "ols-batch" / "validate_simple_ols_q2.py"),
            "--certificate",
            str(ols_q2_certificate),
            "--output",
            str(args.output / "ols-batch-q2" / "q2_numerical_crosscheck.json"),
        ]
    )
    run(
        [
            sage,
            "-python",
            str(EXPERIMENTS / "research" / "certified-boundaries" / "certified_endpoint_comparison.py"),
            "--cutoffs",
            str(args.output / "validated-distributions" / "validated_distribution_boundaries.json"),
            "--output",
            str(args.output / "certified-boundaries" / "certified_endpoint_comparison.json"),
        ]
    )

    privacy = [
        sys.executable,
        str(EXPERIMENTS / "expanded_privacy_utility.py"),
        "--workers",
        str(args.workers),
        "--replicates",
        str(args.privacy_replicates),
        "--output",
        str(args.output / "privacy"),
    ]
    if args.quick:
        privacy.append("--quick")
    run(privacy)

    run(
        [
            sys.executable,
            str(EXPERIMENTS / "categorical_full_replacement.py"),
            "--source",
            str(args.source),
            "--maximum-radius",
            "10" if args.quick else "60",
            "--output",
            str(args.output / "categorical-replacement"),
        ]
    )
    print(f"Venue suite completed: {args.output}")


if __name__ == "__main__":
    main()
