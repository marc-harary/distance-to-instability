#!/usr/bin/env python3
"""Single entry point for validation, experiments, proofs, and the paper build."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"


def run(
    command: list[str], *, cwd: Path = ROOT, environment: dict[str, str] | None = None
) -> None:
    print("+", " ".join(str(part) for part in command), flush=True)
    subprocess.run(command, cwd=cwd, check=True, env=environment)


def require_empty_or_resume(output: Path, resume: bool) -> None:
    if output.exists() and any(output.iterdir()) and not resume:
        raise SystemExit(
            f"{output} is not empty. Choose another --output or pass --resume to reuse it."
        )
    output.mkdir(parents=True, exist_ok=True)


def validate_benchmark(path: Path) -> None:
    data = json.loads(path.read_text())
    validation = data["validation"]
    failures = []
    if data["seed"] != 20261114:
        failures.append("seed differs")
    if validation["case_count"] != 24:
        failures.append("validation case count differs")
    if not validation["all_state_counts_match"]:
        failures.append("reachable-state counts differ")
    if validation["maximum_endpoint_abs_error"] != 0.0:
        failures.append("endpoint error is nonzero")
    if data["repeated_alphabet_scaling"][-1]["state_counts"][4] != 471:
        failures.append("repeated-alphabet saturation differs")
    if failures:
        raise SystemExit("quick validation failed: " + "; ".join(failures))
    print("OK: quick benchmark reproduced all exact invariants")


def capture(output: Path) -> None:
    run([sys.executable, str(EXPERIMENTS / "capture_environment.py"), "--output", str(output / "environment.json")])


def quick(output: Path, resume: bool) -> None:
    require_empty_or_resume(output, resume)
    capture(output)
    benchmark = output / "removal-quick.json"
    run([sys.executable, str(EXPERIMENTS / "benchmark_removal.py"), "--output", str(benchmark)])
    validate_benchmark(benchmark)
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "certified_pcc_endpoint.py"),
            "--output",
            str(output / "certified-pcc.json"),
        ]
    )


def full(output: Path, cache: Path, resume: bool) -> None:
    require_empty_or_resume(output, resume)
    capture(output)
    raw = output / "removal-raw"
    raw.mkdir(parents=True, exist_ok=True)
    for run_number in range(1, 6):
        run(
            [
                sys.executable,
                str(EXPERIMENTS / "benchmark_removal.py"),
                "--output",
                str(raw / f"removal-run{run_number}.json"),
            ]
        )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "plot_removal_benchmark.py"),
            "--input",
            str(raw / "removal-run*.json"),
            "--output",
            str(output / "removal_scaling"),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "real_data_robustness.py"),
            "--cache",
            str(cache),
            "--output",
            str(output / "real-data"),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "gwas_hapmap.py"),
            "--cache",
            str(cache),
            "--output",
            str(output / "gwas"),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "gwas_deletion_baselines.py"),
            "--cache",
            str(cache),
            "--output",
            str(output / "gwas"),
        ]
    )
    run([sys.executable, str(EXPERIMENTS / "gwas_bounded_edits.py"),
         "--cache", str(cache), "--output", str(output / "gwas")])
    run([sys.executable, str(EXPERIMENTS / "gwas_local_inputs.py"),
         "--cache", str(cache), "--output", str(output / "gwas")])
    run([sys.executable, str(EXPERIMENTS / "radial_laplace_comparison.py"),
         "--output", str(output / "radial_laplace.json")])
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "additive_stress.py"),
            "--cache",
            str(cache / "cross-domain"),
            "--output",
            str(output / "additive-stress"),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "family_atlas.py"),
            "--cache",
            str(cache),
            "--output",
            str(output / "family-atlas"),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "certified_pcc_endpoint.py"),
            "--output",
            str(output / "certified-pcc" / "certified_pcc_endpoint.json"),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "tightness_validation.py"),
            "--output",
            str(output / "tightness"),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "full_replacement_validation.py"),
            "--output",
            str(output / "full-replacement"),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "oracle_applications.py"),
            "--source",
            str(output / "additive-stress" / "additive_stress_results.json"),
            "--output",
            str(output / "oracle-applications"),
        ]
    )
    run(
        [sys.executable, str(EXPERIMENTS / "cohort_scale.py"),
         "--cache", str(cache), "--out", str(output / "cohort-scale")],
        environment={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "hash_inputs.py"),
            "--cache",
            str(cache),
            "--output",
            str(output / "input-checksums.sha256"),
        ]
    )
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "verify_results.py"),
            "--results",
            str(output),
            "--skip-checksums",
        ]
    )


def verify() -> None:
    run([sys.executable, str(EXPERIMENTS / "verify_results.py")])


def certificates(output: Path, resume: bool) -> None:
    require_empty_or_resume(output, resume)
    certificate_dir = output / "certified-pcc"
    certificate_dir.mkdir(parents=True, exist_ok=True)
    run(
        [
            sys.executable,
            str(EXPERIMENTS / "certified_pcc_endpoint.py"),
            "--output",
            str(certificate_dir / "certified_pcc_endpoint.json"),
        ]
    )
    sage = shutil.which("sage")
    if sage is None:
        raise SystemExit(
            "SageMath is required for the exact two-record PCC certificate"
        )
    run(
        [
            sage,
            "-python",
            str(EXPERIMENTS / "certified_pcc_batch_endpoint.py"),
            "--output",
            str(certificate_dir / "certified_pcc_batch_endpoint.json"),
        ]
    )


def proofs() -> None:
    if shutil.which("lake") is None:
        raise SystemExit("lake is not installed; install elan/Lean and rerun `make proofs`")
    run(["lake", "build"], cwd=ROOT / "formalization")


def paper() -> None:
    if shutil.which("latexmk") is None:
        raise SystemExit("latexmk is not installed; install a TeX distribution and rerun `make paper`")
    environment = os.environ.copy()
    (ROOT / "output/pdf").mkdir(parents=True, exist_ok=True)
    (ROOT / "output/pdf").mkdir(parents=True, exist_ok=True)
    environment["SOURCE_DATE_EPOCH"] = "1794960000"
    environment["FORCE_SOURCE_DATE"] = "1"
    run(
        ["latexmk", "-g", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "-outdir=../output/pdf", "distance_to_instability.tex"],
        cwd=ROOT / "paper",
        environment=environment,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""modes:
  verify  check all committed scientific invariants and SHA-256 hashes
  quick   run the dependency-free exact-lattice validation (about seconds)
  full    rerun all public-data experiments into a new ignored directory
  certificates  execute the exact one- and two-record PCC certificates
  proofs  compile the pinned Lean development
  paper   compile the LaTeX manuscript
  all     verify artifacts, run quick validation, compile proofs and paper
""",
    )
    parser.add_argument(
        "mode",
        choices=("verify", "quick", "full", "certificates", "proofs", "paper", "all"),
    )
    parser.add_argument("--output", type=Path, default=EXPERIMENTS / "reproduced-results")
    parser.add_argument("--cache", type=Path, default=EXPERIMENTS / "data-cache")
    parser.add_argument("--resume", action="store_true", help="reuse a nonempty output directory")
    args = parser.parse_args()

    if args.mode == "verify":
        verify()
    elif args.mode == "quick":
        quick(args.output, args.resume)
    elif args.mode == "full":
        full(args.output, args.cache, args.resume)
    elif args.mode == "certificates":
        certificates(args.output, args.resume)
    elif args.mode == "proofs":
        proofs()
    elif args.mode == "paper":
        paper()
    else:
        verify()
        quick(args.output, args.resume)
        proofs()
        paper()


if __name__ == "__main__":
    main()
