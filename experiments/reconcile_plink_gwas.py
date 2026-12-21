#!/usr/bin/env python3
"""Reconcile the frozen PLINK tutorial GWAS with Pearson/OLS calculations.

This script requires a PLINK 1.9 binary path.  It verifies and extracts the
frozen tutorial archive, runs PLINK's raw quantitative-trait association and
adjustment outputs, independently recomputes Pearson/one-predictor OLS tests,
and checks both against the committed GWAS scan without changing that scan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import tempfile
import zipfile
from pathlib import Path

from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE_SHA256 = "ece80a18bb9418318dc41e6e2afbf80fc386bbb51809c75f35f1238385b84c70"
ARCHIVE_URL = (
    "https://web.archive.org/web/20220408071012id_/"
    "https://zzz.bwh.harvard.edu/plink/hapmap1.zip"
)
EXPECTED_FILES = {
    "hapmap1.map": "440cb432168a87b99735eebbee4d758579304e41f123cc1a1c668db75236c6c4",
    "hapmap1.ped": "fa46e439946f330790298636f1e89d68932d65453f60564663dc59a258de5d5d",
    "pop.phe": "59f1cd6480b9e63b88f8ce2439b795ecf955e06233491444f13da96e3284c268",
    "qt.phe": "ac89a91a2e32197e0a5ce75e0dc21db594a9c023d95538c3c168aa413e3c5288",
}
TARGETS = ("rs2222162", "rs219746")
LEGACY_ADJUSTED_P = {"rs2222162": 9.083e-11, "rs219746": 1.581e-7}


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def require_digest(path: Path, expected: str) -> None:
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual}; expected {expected}")


def parse_plink_table(path: Path) -> dict[str, dict[str, float | int]]:
    lines = path.read_text().splitlines()
    header = lines[0].split()
    rows: dict[str, dict[str, float | int]] = {}
    for raw in lines[1:]:
        fields = raw.split()
        if not fields:
            continue
        values = dict(zip(header, fields))
        snp = values["SNP"]
        if snp not in TARGETS:
            continue
        rows[snp] = {
            "n": int(values["NMISS"]),
            "beta": float(values["BETA"]),
            "standard_error": float(values["SE"]),
            "r_squared": float(values["R2"]),
            "t": float(values["T"]),
            "p": float(values["P"]),
        }
    if set(rows) != set(TARGETS):
        raise ValueError(f"PLINK output is missing target variants: {set(TARGETS) - set(rows)}")
    return rows


def independent_tests(directory: Path) -> dict[str, dict[str, float | int]]:
    markers = [line.split()[1] for line in (directory / "hapmap1.map").read_text().splitlines()]
    positions = {snp: markers.index(snp) for snp in TARGETS}
    phenotypes = {
        (fields[0], fields[1]): float(fields[2])
        for fields in (line.split() for line in (directory / "qt.phe").read_text().splitlines())
    }
    pairs: dict[str, list[tuple[float, float]]] = {snp: [] for snp in TARGETS}
    with (directory / "hapmap1.ped").open() as source:
        for raw in source:
            fields = raw.split()
            phenotype = phenotypes[(fields[0], fields[1])]
            alleles = fields[6:]
            for snp, index in positions.items():
                first, second = alleles[2 * index : 2 * index + 2]
                if "0" in (first, second):
                    continue
                dosage = float((first == "2") + (second == "2"))
                pairs[snp].append((dosage, phenotype))

    results: dict[str, dict[str, float | int]] = {}
    for snp, observations in pairs.items():
        x = [row[0] for row in observations]
        y = [row[1] for row in observations]
        n = len(x)
        mean_x = sum(x) / n
        mean_y = sum(y) / n
        sxx = sum((value - mean_x) ** 2 for value in x)
        syy = sum((value - mean_y) ** 2 for value in y)
        sxy = sum((a - mean_x) * (b - mean_y) for a, b in zip(x, y))
        correlation = sxy / math.sqrt(sxx * syy)
        statistic = correlation * math.sqrt((n - 2) / (1 - correlation * correlation))
        pvalue = float(2 * stats.t.sf(abs(statistic), n - 2))
        results[snp] = {
            "n": n,
            "dosage_allele_code": 2,
            "correlation": correlation,
            "t": statistic,
            "p": pvalue,
            "ols_slope": sxy / sxx,
        }
    return results


def committed_scan(path: Path) -> dict[str, dict[str, float | int]]:
    data = json.loads(path.read_text())
    return {
        row["snp"]: {
            "n": row["n"],
            "correlation": row["correlation"],
            "p": row["pvalue"],
        }
        for row in data["selected"]
        if row["snp"] in TARGETS
    }


def assert_agreement(
    plink: dict[str, dict[str, float | int]],
    independent: dict[str, dict[str, float | int]],
    pipeline: dict[str, dict[str, float | int]],
) -> None:
    for snp in TARGETS:
        if plink[snp]["n"] != independent[snp]["n"] or pipeline[snp]["n"] != independent[snp]["n"]:
            raise ValueError(f"sample-count disagreement for {snp}")
        if not math.isclose(abs(float(plink[snp]["t"])), abs(float(independent[snp]["t"])), rel_tol=2e-4):
            raise ValueError(f"PLINK/Pearson t disagreement for {snp}")
        if not math.isclose(float(plink[snp]["p"]), float(independent[snp]["p"]), rel_tol=5e-4):
            raise ValueError(f"PLINK/Pearson p disagreement for {snp}")
        if not math.isclose(float(pipeline[snp]["correlation"]), float(independent[snp]["correlation"]), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"pipeline/Pearson correlation disagreement for {snp}")
        if not math.isclose(float(pipeline[snp]["p"]), float(independent[snp]["p"]), rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError(f"pipeline/Pearson p disagreement for {snp}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plink", type=Path, required=True, help="path to the PLINK v1.9.0 binary")
    parser.add_argument(
        "--archive",
        type=Path,
        default=ROOT / "experiments" / "data-cache" / "hapmap1.zip",
    )
    parser.add_argument(
        "--pipeline-results",
        type=Path,
        default=ROOT / "experiments" / "results" / "gwas" / "gwas_results.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments" / "results" / "gwas" / "plink_reconciliation.json",
    )
    args = parser.parse_args()

    require_digest(args.archive, ARCHIVE_SHA256)
    plink_binary = args.plink.resolve()
    version_run = subprocess.run(
        [str(plink_binary), "--version"], check=True, capture_output=True, text=True
    )
    version = next(line for line in (version_run.stdout + version_run.stderr).splitlines() if line.strip())
    if "PLINK v1.9.0" not in version or "27 Sep 2026" not in version:
        raise ValueError(f"unexpected PLINK version: {version}")

    with tempfile.TemporaryDirectory(prefix="plink-gwas-reconciliation-") as raw_temp:
        temporary = Path(raw_temp)
        data_dir = temporary / "hapmap1"
        data_dir.mkdir()
        with zipfile.ZipFile(args.archive) as bundle:
            bundle.extractall(data_dir)
        for name, expected in EXPECTED_FILES.items():
            require_digest(data_dir / name, expected)

        prefix = data_dir / "hapmap1"
        output_prefix = temporary / "quant1"
        command = [
            str(plink_binary),
            "--file", str(prefix),
            "--assoc",
            "--adjust",
            "--pheno", str(data_dir / "qt.phe"),
            "--out", str(output_prefix),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        qassoc = output_prefix.with_suffix(".qassoc")
        adjusted = output_prefix.with_suffix(".qassoc.adjusted")
        plink_rows = parse_plink_table(qassoc)
        independent = independent_tests(data_dir)
        pipeline = committed_scan(args.pipeline_results)
        assert_agreement(plink_rows, independent, pipeline)

        artifact = {
            "schema_version": 1,
            "claim_id": "GWAS-RECON-01",
            "status": "resolved",
            "reconciled_on": "2026-11-18",
            "source": {
                "archive_url": ARCHIVE_URL,
                "archive_sha256": ARCHIVE_SHA256,
                "extracted_sha256": EXPECTED_FILES,
                "tutorial_url": "https://zzz.bwh.harvard.edu/plink/dist/plink-doc-1.07.pdf",
                "legacy_changelog_url": "https://zzz.nyspi.org/plink/changelog.shtml",
                "source_access_date": "2026-11-18",
            },
            "plink": {
                "version": version,
                "binary_sha256": digest(plink_binary),
                "command": "plink --file hapmap1 --assoc --adjust --pheno qt.phe --out quant1",
                "qassoc_sha256": digest(qassoc),
                "qassoc_adjusted_sha256": digest(adjusted),
                "variants": plink_rows,
            },
            "independent_pearson_ols": independent,
            "committed_pipeline": pipeline,
            "legacy_tutorial_adjusted_file": {
                "file": "quant1.qassoc.adjust",
                "reported_unadjusted_p": LEGACY_ADJUSTED_P,
                "explanation": "The official PLINK 1.07 changelog records: Fixed bug in --adjust with quantitative trait --assoc.",
            },
            "conclusion": (
                "Current raw PLINK qassoc, independent Pearson/OLS, and the committed pipeline agree. "
                "Regression signs may reverse with allele orientation. The legacy adjusted-file example is not used."
            ),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n")
    print(f"wrote resolved PLINK reconciliation to {args.output}")


if __name__ == "__main__":
    main()
