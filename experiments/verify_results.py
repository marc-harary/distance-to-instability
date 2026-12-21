#!/usr/bin/env python3
"""Check committed or freshly reproduced artifacts against scientific invariants."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from ptr_baseline_table import tabulate


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_RELATIVE = "experiments/venue_suite_registry.json"
CLAIM_EVIDENCE_RELATIVE = "experiments/claim_evidence.json"
FIGURE_REGISTRY_RELATIVE = "experiments/figure_registry.json"
THEOREM_REGISTRY_RELATIVE = "formalization/theorem_registry.json"
MANUSCRIPT_RELATIVE = "paper/distance_to_instability.tex"
SHORT_MANUSCRIPT_RELATIVE = "paper/short_theory_paper.tex"
PLINK_RECONCILIATION_RELATIVE = "experiments/results/gwas/plink_reconciliation.json"
PLINK_RECONCILIATION_SCRIPT_RELATIVE = "experiments/reconcile_plink_gwas.py"
REQUIRED_REGISTRY_PACKAGES = {
    "baseline-atlas",
    "categorical-replacement",
    "certified-pcc-batch",
    "pcc-two-support",
    "closed-form",
    "continuous",
    "global-ols",
    "interaction-treewidth",
    "finite-rank-interactions",
    "fast-dti-certificate",
    "fast-dti-stress",
    "bayesian-dti",
    "matched-privacy",
    "matched-regression",
    "multivariate-trace",
    "ols-baselines",
    "privacy",
    "certified-ols",
    "ols-batch-q2",
    "validated-distributions",
    "certified-boundaries",
}
REQUIRED_CLAIM_IDS = {
    "ATLAS-01",
    "CATEGORICAL-01",
    "CONTINUOUS-01",
    "CONTROLS-01",
    "EXACT-01",
    "GWAS-01",
    "GWAS-RECON-01",
    "GLOBAL-OLS-01",
    "MULTIVARIATE-TRACE-01",
    "CERTIFIED-OLS-01",
    "OLS-BATCH-Q2-01",
    "PCC-TWO-SUPPORT-01",
    "VALIDATED-DISTRIBUTIONS-01",
    "CERTIFIED-BOUNDARIES-01",
    "TREEWIDTH-01",
    "FINITE-RANK-INTERACTIONS-01",
    "FAST-DTI-01",
    "FAST-DTI-STRESS-01",
    "BAYESIAN-DTI-01",
    "MATCHED-PRIVACY-01",
    "MATCHED-REGRESSION-01",
    "OLS-BASELINES-01",
    "LATTICE-01",
    "ORACLE-01",
    "PRIVACY-01",
    "COHORT-01",
    "REALDATA-01",
    "REPLACEMENT-01",
}
ALLOWED_FORMAL_COVERAGE = {"full", "kernel", "paper-proof"}


class Checks:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: list[str] = []

    def equal(self, label: str, actual: object, expected: object) -> None:
        if actual == expected:
            self.passed += 1
        else:
            self.failures.append(f"{label}: expected {expected!r}, found {actual!r}")

    def close(self, label: str, actual: float, expected: float, tolerance: float = 1e-12) -> None:
        if math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
            self.passed += 1
        else:
            self.failures.append(f"{label}: expected {expected!r}, found {actual!r}")

    def truth(self, label: str, condition: bool) -> None:
        if condition:
            self.passed += 1
        else:
            self.failures.append(label)


def load(path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def verify_removal(results: Path, expected: dict[str, object], checks: Checks) -> None:
    raw = results / "removal-raw"
    runs = sorted(raw.glob("*.json"))
    checks.equal("removal run count", len(runs), expected["runs"])
    for number, path in enumerate(runs, start=1):
        data = load(path)
        validation = data["validation"]
        checks.equal(f"run {number} seed", data["seed"], 20261114)
        checks.equal(
            f"run {number} validation cases",
            validation["case_count"],
            expected["validation_cases_per_run"],
        )
        checks.truth(f"run {number} state counts differ", validation["all_state_counts_match"])
        checks.close(
            f"run {number} endpoint error",
            validation["maximum_endpoint_abs_error"],
            expected["maximum_endpoint_absolute_error"],
        )
        repeated = data["repeated_alphabet_scaling"][-1]
        distinct = data["output_sensitive_scaling"][-1]
        bounded = data["numeric_range_scaling"][-1]
        checks.equal(f"run {number} repeated q4 states", repeated["state_counts"][4], expected["repeated_q4_states"])
        checks.equal(f"run {number} distinct q4 states", distinct["state_counts"][4], expected["near_collision_free_q4_states"])
        checks.equal(f"run {number} distinct q4 subsets", distinct["q4_subset_count"], expected["near_collision_free_q4_subsets"])
        checks.equal(f"run {number} coordinate bound", bounded["coordinate_bound"], expected["largest_coordinate_bound"])
        checks.equal(f"run {number} bounded q4 states", bounded["state_counts"][4], expected["largest_bound_q4_states"])


def verify_real_data(results: Path, expected: dict[str, object], checks: Checks) -> None:
    data = load(results / "real-data" / "real_data_results.json")
    by_key = {row["key"]: row for row in data["datasets"]}
    checks.equal("real-data seed", data["seed"], 20261114)
    for key, target in expected.items():
        row = by_key[key]
        profile = row["canonical_profile"]
        checks.equal(f"{key} n", profile["n"], target["canonical_n"])
        checks.equal(f"{key} DTI", profile["dti"], target["dti"])
        checks.equal(f"{key} censoring", profile["dti_censored_above"], target["censored_above"])
        checks.equal(f"{key} replication count", len(row["replicate_profiles"]), 20)


def verify_gwas(results: Path, expected: dict[str, object], checks: Checks) -> None:
    data = load(results / "gwas" / "gwas_results.json")
    checks.equal("GWAS samples", data["data"]["samples"], expected["samples"])
    checks.equal("GWAS markers", data["data"]["markers"], expected["markers"])
    checks.equal("GWAS defined tests", data["number_of_defined_tests"], expected["defined_tests"])
    checks.equal("GWAS hits", data["significant_markers"], expected["significant_markers"])
    checks.equal("GWAS top-hit rows", len(data["top_hits"]), 20)
    checks.equal(
        "GWAS unstable hits",
        data["significant_markers_unstable_to_one_deletion"],
        expected["unstable_significant_markers_at_one"],
    )
    checks.equal(
        "GWAS unstable nonhits",
        data["nonsignificant_markers_unstable_to_one_deletion"],
        expected["unstable_nonsignificant_markers_at_one"],
    )
    selected = {row["snp"]: row for row in data["selected"]}
    searches = load(results / "gwas" / "deletion_baselines.json")
    edits = load(results / "gwas" / "bounded_edits.json")
    local = load(results / "gwas" / "local_inputs.json")
    checks.equal("GWAS bounded edit cutoff", edits["cutoff"], data["bonferroni_alpha"])
    checks.equal("GWAS local cutoff", local["cutoff"], edits["cutoff"])
    checks.equal("GWAS local trait range", local["trait_bounds"], edits["trait_range"])
    for snp, target in expected["selected"].items():
        profile = selected[snp]["profile"]
        reports = local["loci"][snp]
        checks.equal(f"{snp} local empirical label", reports["empirical_significant"], profile["base_significant"])
        checks.equal(f"{snp} local budgets", [r["epsilon"] for r in reports["rows"]], [0.25, 0.5, 1, 2, 4, 8])
        for row in reports["rows"]:
            checks.equal(f"{snp} local runs", row["runs"], 20_000)
            checks.equal(f"{snp} local output counts", sum(row[k] for k in ("significant", "nonsignificant", "abstain")), row["runs"])
            low, high = row["significant_rate_ci95"]
            checks.truth(f"{snp} local interval", low <= row["significant"] / row["runs"] <= high)
        checks.equal(f"{snp} DTI", profile["dti"], target["dti"])
        checks.equal(f"{snp} decision", profile["base_significant"], target["base_significant"])
        search = searches[snp]
        bounded = edits["loci"][snp]
        for operation in ("insertion", "replacement"):
            checks.equal(f"{snp} {operation} radius", bounded[f"{operation}_radius"],
                         target[f"{operation}_radius"])
            p = bounded[f"{operation}_witness"]["p_value"]
            checks.truth(f"{snp} {operation} witness label", (p <= edits["cutoff"]) != target["base_significant"])
        layers = search["layers"]
        checks.equal(f"{snp} searched radii", [l["deletions"] for l in layers],
                     list(range(1, target["dti"] + 1)))
        checks.equal(f"{snp} earlier reversals", sum(l["reversals"] for l in layers[:-1]), 0)
        checks.equal(f"{snp} first-radius reversals", layers[-1]["reversals"],
                     target["first_radius_reversals"])
        checks.equal(f"{snp} greedy witness size", search["greedy_witness_size"],
                     target["dti"])

    reconciliation = load(results / "gwas" / "plink_reconciliation.json")
    checks.equal("PLINK reconciliation schema", reconciliation["schema_version"], 1)
    checks.equal("PLINK reconciliation claim ID", reconciliation["claim_id"], "GWAS-RECON-01")
    checks.equal("PLINK reconciliation status", reconciliation["status"], "resolved")
    checks.equal(
        "PLINK tutorial archive SHA-256",
        reconciliation["source"]["archive_sha256"],
        "ece80a18bb9418318dc41e6e2afbf80fc386bbb51809c75f35f1238385b84c70",
    )
    checks.equal(
        "PLINK reconciliation version",
        reconciliation["plink"]["version"],
        "PLINK v1.9.0 64-bit (27 Sep 2026)",
    )
    expected_plink = {
        "rs2222162": (89, 6.481, 5.273e-09),
        "rs219746": (89, 5.243, 1.095e-06),
    }
    for snp, (sample_count, absolute_t, pvalue) in expected_plink.items():
        plink = reconciliation["plink"]["variants"][snp]
        independent = reconciliation["independent_pearson_ols"][snp]
        pipeline = reconciliation["committed_pipeline"][snp]
        checks.equal(f"PLINK reconciliation {snp} n", plink["n"], sample_count)
        checks.close(f"PLINK reconciliation {snp} |t|", abs(plink["t"]), absolute_t, tolerance=5e-4)
        checks.close(f"PLINK reconciliation {snp} p", plink["p"], pvalue, tolerance=1e-9)
        checks.close(
            f"PLINK/Pearson reconciliation {snp} |t|",
            abs(plink["t"]),
            abs(independent["t"]),
            tolerance=5e-4,
        )
        checks.close(
            f"PLINK/Pearson reconciliation {snp} p",
            plink["p"],
            independent["p"],
            tolerance=5e-4,
        )
        checks.close(
            f"reconciliation/committed GWAS {snp} p",
            pipeline["p"],
            selected[snp]["pvalue"],
        )
    checks.truth(
        "PLINK legacy discrepancy has no changelog explanation",
        "Fixed bug in --adjust with quantitative trait --assoc"
        in reconciliation["legacy_tutorial_adjusted_file"]["explanation"],
    )


def first_flip(profile: list[dict[str, object]], dti: int) -> float:
    return float(next(row["flip_fraction"] for row in profile if row["q"] == dti))


def verify_additive(results: Path, expected: dict[str, object], checks: Checks) -> None:
    data = load(results / "additive-stress" / "additive_stress_results.json")
    checks.equal("additive seed", data["seed"], 20261114)
    for name in ("criteo", "hmda"):
        row = data[name]["canonical"]
        target = expected[name]
        checks.equal(f"{name} n", row["n"], target["n"])
        checks.equal(f"{name} DTI", row["dti"], target["dti"])
        checks.close(f"{name} first flip fraction", first_flip(row["profile"], row["dti"]), target["first_flip_fraction"])
        checks.equal(f"{name} replications", len(data[name]["replications"]), target["replications"])
    checks.equal("Criteo full n", data["criteo"]["full_n"], expected["criteo"]["full_n"])
    checks.equal("Criteo source hash", data["criteo"]["sha256"], expected["criteo"]["sha256"])
    finance = data["finance"]
    target = expected["finance"]
    checks.equal("finance selected industry", finance["selected_industry"], target["industry"])
    row = finance["profiles"][target["industry"]]
    checks.equal("finance n", row["n"], target["n"])
    checks.equal("finance DTI", row["dti"], target["dti"])
    checks.close("finance first flip fraction", first_flip(row["profile"], row["dti"]), target["first_flip_fraction"])
    checks.equal("finance profile count", len(finance["profiles"]), target["profiles"])
    checks.equal("finance replications", len(finance["replications"]), target["replications"])
    graph = data["graph_obstruction"]
    checks.equal("graph nodes", graph["nodes"], expected["graph"]["nodes"])
    checks.equal("graph edges", graph["edges"], expected["graph"]["edges"])
    checks.truth(
        "graph dense-ego overcount is not reproduced",
        all(row["dense_ego_overcount"] == expected["graph"]["dense_ego_overcount"] for row in graph["rows"] if row["k"] >= 2),
    )
    controlled = expected["controlled"]
    stress = data["stress"]
    for key, count in controlled.items():
        checks.equal(f"controlled {key} rows", len(stress[key]), count)
    checks.equal("method-comparison domains", sorted(data["method_comparisons"]), ["Criteo", "Finance", "HMDA"])
    for name, comparison in data["method_comparisons"].items():
        checks.truth(
            f"{name} optimal selective frontier dominates PTR",
            all(
                row["optimal_selective_release"] + 1e-15 >= row["ptr_correct_release"]
                for row in comparison["privacy_grid"]
            ),
        )


def verify_family_atlas(results: Path, expected: dict[str, object], checks: Checks) -> None:
    data = load(results / "family-atlas" / "family_atlas_results.json")
    checks.equal("family-atlas seed", data["seed"], expected["seed"])
    synthetic = data["synthetic"]
    checks.equal(
        "family deterministic profile count",
        len(synthetic["deterministic"]),
        expected["deterministic_profiles"],
    )
    checks.equal(
        "family sampling profile count",
        len(synthetic["simulations"]),
        expected["sampling_profiles"],
    )
    families = {row["family"] for row in synthetic["deterministic"]}
    checks.equal(
        "family names",
        sorted(families),
        ["anova", "correlation", "hotelling", "mean_t", "proportion", "variance"],
    )
    cases = {row["key"]: row for row in data["real_data"]["cases"]}
    for key, target in expected["real_data"].items():
        profile = cases[key]["profile"]
        checks.equal(f"{key} n", profile["n"], target["n"])
        checks.equal(f"{key} DTI", profile["dti"], target["dti"])
        checks.equal(f"{key} censoring", profile["censored_above"], target["censored_above"])
    privacy = data["privacy"]
    checks.equal("family privacy row count", len(privacy["rows"]), expected["privacy_rows"])
    checks.truth(
        "family optimal selective frontier dominates PTR",
        all(
            row["mean_optimal_selective_release"] + 1e-15 >= row["mean_ptr_release"]
            for row in privacy["rows"]
        ),
    )
    final_compactness = data["compactness"]["rows"][-1]
    checks.truth("compactness mean range did not expand", final_compactness["mean_max"] > 4)
    checks.truth("compactness variance did not diverge", final_compactness["variance_max"] > 100)
    checks.truth("positive PCC witness did not approach one", final_compactness["pcc_positive_witness"] > 0.999)
    checks.truth("negative PCC witness did not approach minus one", final_compactness["pcc_negative_witness"] < -0.999)


def verify_tightness(results: Path, expected: dict[str, object], checks: Checks) -> None:
    data = load(results / "tightness" / "tightness_results.json")
    checks.equal("tightness seed", data["seed"], expected["seed"])
    kkt = data["kkt"]
    target = expected["kkt"]
    checks.equal("KKT datasets", kkt["summary"]["datasets"], target["datasets"])
    checks.equal("KKT endpoints", kkt["summary"]["endpoints"], target["endpoints"])
    checks.close(
        "KKT tight endpoint fraction",
        kkt["summary"]["endpoint_tight_fraction"],
        target["endpoint_tight_fraction"],
        tolerance=0.03,
    )
    checks.close(
        "KKT decision-radius agreement",
        kkt["summary"]["dti_agreement_fraction"],
        target["dti_agreement_fraction"],
        tolerance=0.05,
    )
    checks.close(
        "KKT maximum gap",
        kkt["summary"]["maximum_absolute_gap"],
        target["maximum_absolute_gap"],
        tolerance=0.005,
    )
    counterexample = kkt["constructed_counterexample"]
    checks.equal("counterexample exact crossing", counterexample["exact_crossing"], False)
    checks.equal("counterexample relaxed crossing", counterexample["relaxed_crossing"], True)
    addition = data["addition"]
    target = expected["addition"]
    checks.equal("addition endpoints", addition["summary"]["endpoints"], target["endpoints"])
    checks.close(
        "addition matched fraction",
        addition["summary"]["matched_fraction"],
        target["matched_fraction"],
        tolerance=0.01,
    )
    independent_fraction = addition["summary"]["independent_global_search_matched_fraction"]
    checks.truth(
        "addition independent-search match fraction is not a probability",
        0.0 <= independent_fraction <= 1.0,
    )
    checks.equal(
        "addition observed numerical support size",
        addition["summary"]["maximum_selected_support_size"],
        target["maximum_selected_support_size"],
    )
    checks.truth(
        "addition release check exceeds tolerance",
        addition["summary"]["maximum_absolute_discrepancy"]
        <= target["maximum_absolute_discrepancy"],
    )


def verify_full_replacement(results: Path, expected: dict[str, object], checks: Checks) -> None:
    data = load(results / "full-replacement" / "full_replacement_results.json")
    checks.equal("full-replacement seed", data["seed"], expected["seed"])
    pcc = data["pcc"]
    summary = pcc["summary"]
    checks.equal("full-replacement PCC datasets", summary["datasets"], expected["pcc_datasets"])
    checks.equal(
        "full-replacement PCC radius cases",
        summary["radius_cases"],
        expected["pcc_radius_cases"],
    )
    checks.equal(
        "full-replacement endpoint cross-checks",
        summary["endpoint_cross_checks"],
        expected["pcc_endpoint_cross_checks"],
    )
    checks.truth(
        "full-replacement selected support exceeds q",
        summary["maximum_selected_support_size"] <= expected["pcc_maximum_batch_size_for_radii"],
    )
    checks.truth(
        "full-replacement atom-release cross-check exceeds tolerance",
        summary["maximum_absolute_cross_check_gap"]
        <= expected["pcc_maximum_cross_check_gap"],
    )
    checks.truth(
        "full replacement never differs from deletion in the controlled grid",
        summary["replacement_dti_differs_from_deletion_count"] >= 1,
    )

    variance = data["variance_case"]
    checks.equal(
        "variance deletion reversal radius",
        variance["deletion"]["dti"],
        expected["variance_deletion_dti"],
    )
    checks.equal(
        "variance replacement DTI",
        variance["replacement"]["dti"],
        expected["variance_replacement_dti"],
    )
    for row in variance["replacement"]["layers"]:
        checks.truth(
            f"variance p-value envelope at q={row['q']} is invalid",
            0.0 <= row["minimum_pvalue"] <= row["maximum_pvalue"] <= 1.0,
        )

    privacy = data["privacy"]
    checks.equal("full-replacement privacy profiles", len(privacy["samples"]), expected["privacy_profiles"])
    checks.equal("full-replacement privacy rows", len(privacy["rows"]), expected["privacy_rows"])
    checks.truth(
        "full-replacement DTI is missing",
        all(sample["dti"] is not None for sample in privacy["samples"]),
    )
    by_key = {(row["epsilon"], row["mechanism"]): row for row in privacy["rows"]}
    for epsilon in privacy["design"]["epsilon_grid"]:
        optimal = by_key[(epsilon, "optimal selective")]
        ptr = by_key[(epsilon, "Laplace PTR")]
        checks.truth(
            f"optimal selective power below PTR at epsilon={epsilon}",
            optimal["power"] + 1e-15 >= ptr["power"],
        )
        checks.truth(
            f"optimal selective abstention above PTR at epsilon={epsilon}",
            optimal["alternative_abstention_probability"]
            <= ptr["alternative_abstention_probability"] + 1e-15,
        )
    checks.truth(
        "full-replacement privacy metric is not a probability",
        all(
            0.0 <= row[key] <= 1.0
            for row in privacy["rows"]
            for key in (
                "false_positive_probability",
                "power",
                "false_negative_probability",
                "null_abstention_probability",
                "alternative_abstention_probability",
                "mean_wrong_oracle_probability",
            )
        ),
    )


def verify_certified_pcc(results: Path, expected: dict[str, object], checks: Checks) -> None:
    data = load(results / "certified-pcc" / "certified_pcc_endpoint.json")
    checks.equal("certified PCC schema", data["schema_version"], 1)
    checks.equal("certified PCC candidate count", data["coverage"]["candidate_count"], expected["candidate_count"])
    checks.equal("certified PCC minimum", data["minimum"]["correlation"], expected["minimum"])
    checks.equal("certified PCC maximum", data["maximum"]["correlation"], expected["maximum"])
    checks.equal("certified PCC minimum point", data["minimum"]["point"], expected["minimum_point"])
    checks.equal(
        "certified PCC maximum realizers",
        sorted(tuple(row["point"]) for row in data["maximum_realizers"]),
        sorted(tuple(point) for point in expected["maximum_points"]),
    )
    checks.truth(
        "certified PCC endpoint intervals are empty",
        all(len(data[name]["isolating_interval"]) == 2 for name in ("minimum", "maximum")),
    )
    batch = load(results / "certified-pcc" / "certified_pcc_batch_endpoint.json")
    target = expected["batch"]
    checks.equal("certified batch PCC schema", batch["schema_version"], 1)
    checks.equal("certified batch PCC size", batch["batch_size"], target["batch_size"])
    checks.equal(
        "certified batch PCC multiplicity patterns",
        batch["coverage"]["multiplicity_patterns"],
        target["multiplicity_patterns"],
    )
    checks.equal(
        "certified batch PCC strata",
        batch["coverage"]["boundary_and_interior_strata"],
        target["strata"],
    )
    checks.equal(
        "certified batch PCC stationary candidates",
        batch["coverage"]["stationary_candidates_with_duplicates"],
        target["stationary_candidates"],
    )
    checks.equal(
        "certified batch PCC unresolved branches",
        batch["coverage"]["positive_dimensional_unresolved_branches"],
        0,
    )
    for endpoint in ("minimum", "maximum"):
        checks.equal(
            f"certified batch PCC {endpoint}",
            batch[endpoint]["exact_correlation"],
            target[endpoint],
        )
        checks.equal(
            f"certified batch PCC {endpoint} pattern",
            batch[endpoint]["pattern"],
            target[f"{endpoint}_pattern"],
        )


def verify_oracle_applications(results: Path, expected: dict[str, object], checks: Checks) -> None:
    data = load(results / "oracle-applications" / "oracle_applications_results.json")
    checks.equal("oracle-applications seed", data["seed"], expected["seed"])
    checks.equal("oracle application count", len(data["applications"]), expected["applications"])
    by_label = {application["label"]: application for application in data["applications"]}
    for label, targets in expected["queries"].items():
        application = by_label[label]
        queries = {query["key"]: query for query in application["queries"]}
        checks.equal(f"{label} query count", len(queries), len(targets))
        for key, target in targets.items():
            checks.equal(f"{label} {key} DTI", queries[key]["dti"], target)
            if queries[key]["dti"] is not None:
                checks.truth(
                    f"{label} {key} has no witness",
                    queries[key]["first_witness"] is not None,
                )
                checks.truth(
                    f"{label} {key} flip fraction is invalid",
                    0.0 < queries[key]["first_flip_fraction"] <= 1.0,
                )
        reuse = next(row for row in data["downstream"]["reuse"] if row["application"] == label)
        checks.equal(f"{label} shared search multiplier", reuse["search_reuse_factor"], len(targets))
    privacy = data["downstream"]["privacy_rows"]
    checks.equal("oracle privacy row count", len(privacy), expected["privacy_rows"])
    checks.truth(
        "oracle optimal frontier does not dominate PTR",
        all(row["optimal_selective_release"] + 1e-15 >= row["ptr_release"] for row in privacy),
    )
    checks.truth(
        "oracle categorical smooth sensitivity is invalid",
        all(0.0 <= row["categorical_smooth_sensitivity"] <= 1.0 for row in privacy),
    )


def verify_venue_suite(results: Path, expected: dict[str, object], checks: Checks) -> None:
    root = results / "venue-suite"
    closed = load(root / "closed-form" / "closed_form_endpoints.json")
    target = expected["closed_form"]
    for key, value in target.items():
        checks.equal(f"venue closed-form {key}", closed["summary"][key], value)

    continuous = load(root / "continuous" / "expanded_continuous_validation.json")
    relaxation = continuous["relaxation"]["summary"]
    target = expected["continuous"]
    for key in ("datasets", "radius_cases", "endpoints"):
        checks.equal(f"venue continuous {key}", relaxation[key], target[key])
    checks.close(
        "venue continuous tight fraction",
        relaxation["tight_fraction"],
        target["tight_fraction"],
        tolerance=1e-12,
    )
    checks.truth(
        "venue continuous fractional block exceeds theorem bound",
        relaxation["maximum_fractional_coordinates"] <= target["fractional_bound"],
    )
    checks.equal(
        "venue continuous boundary-degenerate endpoints",
        round(relaxation["boundary_degenerate_fraction"] * relaxation["endpoints"]),
        target["boundary_degenerate_endpoints"],
    )
    checks.close(
        "venue continuous maximum nondegenerate gap",
        relaxation["maximum_nondegenerate_gap"],
        target["maximum_nondegenerate_gap"],
        tolerance=1e-12,
    )
    checks.equal(
        "venue continuous stratified rows",
        len(relaxation["stratified"]),
        target["stratified_rows"],
    )
    sweep = continuous["relaxation"]["threshold_sweep"]
    checks.truth(
        "venue threshold-sweep decision-radius agreement is too low",
        min(row["dti_agreement_fraction"] for row in sweep)
        >= target["minimum_threshold_dti_agreement"],
    )
    checks.truth(
        "venue threshold-sweep relaxed-only crossing rate is too high",
        max(row["relaxed_only_crossing_fraction"] for row in sweep)
        <= target["maximum_relaxed_only_crossing_fraction"],
    )
    checks.equal(
        "venue projected geometry cases",
        len(continuous["projected_geometry"]),
        target["projected_geometry_cases"],
    )
    checks.equal(
        "venue degeneracy cases",
        len(continuous["degeneracy"]),
        target["degeneracy_cases"],
    )
    replacement = continuous["replacement"]["summary"]
    checks.equal(
        "venue replacement datasets",
        replacement["datasets"],
        target["replacement_datasets"],
    )
    checks.equal(
        "venue replacement radius cases",
        replacement["radius_cases"],
        target["replacement_radius_cases"],
    )
    checks.truth(
        "venue replacement release-polish gap exceeds tolerance",
        replacement["maximum_release_polish_gap"] <= target["maximum_release_polish_gap"],
    )
    checks.equal(
        "venue replacement observed numerical support size",
        replacement["maximum_support_size"],
        target["observed_maximum_support_size"],
    )

    global_ols = load(root / "global-ols" / "global_certificate_ols.json")
    target = expected["global_ols"]
    certificate = global_ols["global_certificate"]
    certificate_summary = certificate["summary"]
    for key in (
        "datasets",
        "radius_cases",
        "containment_checks",
        "exact_lower_endpoint_checks",
        "fractional_removal_witnesses",
        "fractional_addition_witnesses",
    ):
        checks.equal(
            f"venue global certificate {key}", certificate_summary[key], target[key]
        )
    checks.close(
        "venue global certificate maximum gap",
        certificate_summary["maximum_upper_gap"],
        target["maximum_upper_gap"],
        tolerance=1e-15,
    )
    checks.truth(
        "venue global certificate containment failure",
        all(case["containment"] for case in certificate["cases"]),
    )
    checks.truth(
        "venue global certificate negative upper gap",
        all(case["upper_gap_float"] >= 0.0 for case in certificate["cases"]),
    )
    checks.truth(
        "venue global certificate actual endpoint exceeds outer endpoint",
        all(
            case["actual_maximum_float"] <= case["convex_maximum_float"] + 1e-15
            for case in certificate["cases"]
        ),
    )

    ols = global_ols["ols"]
    ols_summary = ols["summary"]
    for key in (
        "datasets",
        "real_datasets",
        "radius_cases",
        "exhaustive_grid_endpoint_checks",
        "grid_containment_checks_passed",
        "rank_loss_witnesses",
    ):
        checks.equal(f"venue OLS {key}", ols_summary[key], target[f"ols_{key}"])
    checks.truth(
        "venue OLS finite-grid containment failure",
        all(
            row["all_grid_containment_checks_passed"]
            for dataset in ols["datasets"]
            for row in dataset["rows"]
        ),
    )
    singular = next(dataset for dataset in ols["datasets"] if dataset["id"] == "rank_loss_at_two")
    checks.equal(
        "venue OLS rank-loss radius", singular["degeneracy"]["rank_loss_radius"], 2
    )
    checks.truth(
        "venue OLS singular witness is missing",
        any(row["singular_witness"] is not None for row in singular["rows"]),
    )

    privacy = load(root / "privacy" / "expanded_privacy_utility.json")
    table = tabulate(privacy)
    eps2 = next(row for row in table if row["epsilon"] == 2)
    bound = load(ROOT / "experiments/results/ptr_small_sample_bound.json")
    histogram = {str(j): 0 for j in range(1, 6)}
    censored = 0
    for cell in privacy["cells"]:
        for profile in cell["profiles"]:
            radius = profile["radii"]["0.05"]["radius"]
            if radius is None:
                censored += 1
            else:
                histogram[str(radius)] += 1
    checks.equal("first reversals in the variance bound", histogram, bound["exact_radii"])
    checks.equal("unresolved variance radii", censored, bound["censored"])
    checks.close("variance selective upper bound", bound["selectively_correct_upper"], 122.95057580702438)
    checks.close("variance PTR expected answers", bound["expected_ptr_answers"],
                 (censored+sum(histogram.values())) * eps2["metrics"]["Laplace PTR"]["coverage"])
    checks.close("variance PTR with cohort-size delta", bound["coverage_delta_inverse_n_squared"],
                 0.06593245534743107)
    checks.equal("variance PTR table budgets", len(table), 6)
    checks.close("variance PTR table coverage at epsilon two", eps2["metrics"]["Laplace PTR"]["coverage"],
                 0.004459526, tolerance=1e-8)
    checks.close("variance PTR versus noisy p crossover", eps2["abstention_loss_crossover"]["naive p-value Laplace"],
                 0.35122, tolerance=0.0001)
    checks.close("variance PTR positive yield at epsilon two", eps2["metrics"]["Laplace PTR"]["positive_yield"],
                 0.009683166, tolerance=1e-8)
    checks.close("variance PTR negative yield at epsilon two", eps2["metrics"]["Laplace PTR"]["negative_yield"],
                 0.000400133, tolerance=1e-8)
    for delta, coverage in ((1e-6, 0.000054466358), (1e-4, 0.004459526), (1e-3, 0.024406299)):
        row = next(r for r in tabulate(privacy, delta=delta) if r["epsilon"] == 2)
        ptr = row["metrics"]["Laplace PTR"]
        checks.close(f"variance PTR coverage at delta {delta}", ptr["coverage"], coverage, tolerance=1e-8)
        checks.equal(f"variance PTR answered-only F1 at delta {delta}", ptr["f1_given_answer"], 1.0)
    target = expected["privacy"]
    for key in ("profiles", "mechanism_budget_rows", "stability_rows"):
        checks.equal(f"venue privacy {key}", privacy["summary"][key], target[key])
    checks.truth(
        "venue privacy Monte Carlo error exceeds target",
        privacy["summary"]["maximum_reported_reject_se"]
        <= target["maximum_reported_reject_se"],
    )
    checks.truth(
        "venue privacy probability is outside [0,1]",
        all(
            0.0 <= row[key] <= 1.0
            for row in privacy["rows"]
            for key in (
                "reject_probability",
                "abstention_probability",
                "oracle_disagreement_probability",
            )
        ),
    )
    keyed = {
        (
            row["n"], row["sd_factor"], row["alpha"], row["epsilon"],
            row["delta"], row["mechanism"],
        ): row
        for row in privacy["rows"]
    }
    selective_keys = {
        key[:-1]
        for key in keyed
        if key[-1] == "optimal selective"
    }
    checks.truth(
        "venue optimal selective release falls below Laplace PTR",
        all(
            keyed[key + ("optimal selective",)]["abstention_probability"]
            <= keyed[key + ("Laplace PTR",)]["abstention_probability"] + 1e-15
            for key in selective_keys
        ),
    )
    checks.truth(
        "venue selective frontier has wrong-label mass",
        all(
            row["oracle_disagreement_probability"] == 0.0
            for row in privacy["rows"]
            if row["mechanism"] in ("optimal selective", "Laplace PTR")
        ),
    )
    checks.truth(
        "venue nonselective frontier has abstention mass",
        all(
            row["abstention_probability"] == 0.0
            for row in privacy["rows"]
            if row["mechanism"] not in ("optimal selective", "Laplace PTR")
        ),
    )

    categorical = load(
        root / "categorical-replacement" / "categorical_full_replacement.json"
    )
    target = expected["categorical"]
    for key, value in target.items():
        checks.equal(f"venue categorical {key}", categorical["summary"][key], value)
    checks.truth(
        "venue categorical replication has no replacement crossing",
        all(
            row["replacement"]["replacement_radii"]["significance_0.05"] is not None
            for name in ("criteo", "hmda")
            for row in categorical[name]["replications"]
        ),
    )

    trace = load(
        root / "multivariate-trace" / "multivariate_trace_certificate.json"
    )
    target = expected["multivariate_trace"]
    for key in (
        "datasets",
        "radius_cases",
        "containment_checks",
        "exact_lower_endpoint_checks",
        "active_set_systems",
    ):
        checks.equal(f"venue multivariate trace {key}", trace["summary"][key], target[key])
    checks.equal(
        "venue multivariate trace containment completeness",
        trace["summary"]["containment_checks"],
        trace["summary"]["radius_cases"],
    )
    checks.equal(
        "venue multivariate trace exact lower completeness",
        trace["summary"]["exact_lower_endpoint_checks"],
        trace["summary"]["radius_cases"],
    )
    checks.close(
        "venue multivariate trace maximum upper gap",
        trace["summary"]["maximum_upper_gap"],
        target["maximum_upper_gap"],
        tolerance=1e-15,
    )

    certified_ols = load(
        root / "certified-ols" / "certified_ols_coefficient.json"
    )
    target = expected["certified_ols"]
    for key in (
        "removal_choices",
        "response_faces_per_removal",
        "positive_dimensional_unresolved_branches",
        "corners",
        "edge_roots",
        "interior_roots",
    ):
        checks.equal(f"venue certified OLS {key}", certified_ols["coverage"][key], target[key])
    checks.equal("venue certified OLS coefficient count", len(certified_ols["coefficients"]), 2)
    checks.truth(
        "venue certified OLS endpoint lacks an exact minimal polynomial",
        all(
            endpoint["value_minimal_polynomial"]
            for coefficient in certified_ols["coefficients"]
            for endpoint in (coefficient["minimum"], coefficient["maximum"])
        ),
    )

    ols_batch = load(
        root / "ols-batch-q2" / "certified_simple_ols_q2.json"
    )
    ols_batch_crosscheck = load(
        root / "ols-batch-q2" / "q2_numerical_crosscheck.json"
    )
    target = expected["ols_batch_q2"]
    for key in (
        "removal_pairs",
        "response_vertices_per_removal",
        "coefficient_queries",
        "corners",
        "edge_roots",
        "interior_roots",
        "positive_dimensional_interior_branches",
    ):
        checks.equal(f"venue OLS q2 {key}", ols_batch["coverage"][key], target[key])
    checks.equal("venue OLS q2 coefficient count", len(ols_batch["coefficients"]), 2)
    checks.equal(
        "venue OLS q2 numerical optimization count",
        ols_batch_crosscheck["optimizations"],
        target["numerical_optimizations"],
    )
    checks.truth(
        "venue OLS q2 numerical cross-check exceeds tolerance",
        ols_batch_crosscheck["maximum_absolute_error"]
        <= target["maximum_absolute_error"],
    )

    pcc_signs = load(
        root / "pcc-two-support" / "support_compatibility.json"
    )
    pcc_sharpness = load(
        root / "pcc-two-support" / "sharpness_certificate.json"
    )
    target = expected["pcc_two_support"]
    checks.equal("venue PCC support sign cases", pcc_signs["grid"]["cases"], target["sign_cases"])
    checks.equal(
        "venue PCC maximum compatible labels",
        pcc_signs["maximum_compatible_labels"],
        target["maximum_compatible_labels"],
    )
    checks.truth("venue PCC support sign audit failed", pcc_signs["all_checks_passed"])
    for key in ("maximizer_count", "maximum_pattern", "two_support_bound_is_sharp"):
        checks.equal(f"venue PCC sharpness {key}", pcc_sharpness[key], target[key])

    distributions = load(
        root
        / "validated-distributions"
        / "validated_distribution_boundaries.json"
    )
    target = expected["validated_distributions"]
    for key, value in target.items():
        checks.equal(f"venue validated distributions {key}", distributions["summary"][key], value)
    checks.truth(
        "venue validated distribution certificate has an invalid ordering",
        all(
            case["certified_order"] == "tail(lower)>alpha>tail(upper)"
            for case in distributions["cases"]
        ),
    )

    boundary_comparison = load(
        root / "certified-boundaries" / "certified_endpoint_comparison.json"
    )
    target = expected["certified_boundaries"]
    for key, value in target.items():
        checks.equal(
            f"venue certified boundary comparison {key}",
            boundary_comparison["summary"][key],
            value,
        )

    interactions = load(
        root / "interaction-treewidth" / "interaction_treewidth.json"
    )
    target = expected["interaction_treewidth"]
    for key, value in target.items():
        checks.equal(f"venue interaction treewidth {key}", interactions["summary"][key], value)
    checks.equal(
        "venue interaction exhaustive completeness",
        interactions["summary"]["exhaustive_matches"],
        interactions["summary"]["exhaustive_checks"],
    )

    finite_rank = load(
        root / "finite-rank-interactions" / "finite_rank_interactions.json"
    )
    target = expected["finite_rank_interactions"]
    for key, value in target.items():
        checks.equal(
            f"venue finite-rank interactions {key}",
            finite_rank["summary"][key],
            value,
        )

    fast_dti = load(
        root / "fast-dti-certificate" / "fast_dti_certificate.json"
    )
    target = expected["fast_dti_certificate"]
    exact_summary = fast_dti["exact_validation"]["summary"]
    checks.equal("venue fast DTI exact cases", exact_summary["cases"], target["exact_cases"])
    checks.truth(
        "venue fast DTI interval missed an exact case",
        exact_summary["all_intervals_contain_exact_dti"],
    )
    checks.truth(
        "venue fast DTI certificate failed to dominate an exhaustive maximum",
        exact_summary["all_radius_certificates_dominate_exact_maxima"],
    )
    checks.truth(
        "venue fast PTR score exceeded exact DTI",
        exact_summary["all_ptr_scores_below_exact_dti"],
    )
    checks.equal(
        "venue fast DTI sensitivity checks",
        exact_summary["same_label_sensitivity_checks"],
        target["same_label_sensitivity_checks"],
    )
    checks.equal(
        "venue fast DTI combined-score sensitivity checks",
        exact_summary["combined_score_sensitivity_checks"],
        target["combined_score_sensitivity_checks"],
    )
    checks.truth(
        "venue fast DTI sensitivity audit ratio exceeds tolerance",
        exact_summary["maximum_observed_sensitivity_to_bound_ratio"]
        <= target["maximum_sensitivity_ratio"],
    )
    real_rows = {row["key"]: row for row in fast_dti["real_data"]}
    checks.equal("venue fast DTI real dataset count", len(real_rows), target["real_datasets"])
    for key, interval in target["real_dti_intervals"].items():
        checks.equal(
            f"venue fast DTI interval {key}",
            real_rows[key]["certified_dti"],
            interval,
        )
    checks.equal(
        "venue fast DTI largest scaling n",
        max(row["records"] for row in fast_dti["scaling"]),
        target["largest_scaling_n"],
    )

    fast_stress = load(root / "fast-dti-stress" / "fast_dti_stress.json")
    target = expected["fast_dti_stress"]
    pcc = fast_stress["pcc_exhaustive"]["summary"]
    non_pcc = fast_stress["non_pcc"]["summary"]
    utility = fast_stress["selective_utility"]["summary"]
    runtime = fast_stress["runtime_and_domain"]["summary"]
    mappings = {
        "pcc_complete_histogram_states": pcc["complete_histogram_states"],
        "pcc_releasable_states": pcc["releasable_states"],
        "pcc_positive_exact_dti_states": pcc["positive_exact_dti_states"],
        "pcc_positive_combined_certificate_states": pcc["positive_combined_certificate_states"],
        "pcc_interval_containment_checks": pcc["interval_containment_checks"],
        "pcc_radiuswise_sensitivity_checks": pcc["radiuswise_sensitivity_checks"],
        "pcc_combined_sensitivity_checks": pcc["combined_sensitivity_checks"],
        "pcc_box_coherence_inclusions": pcc["box_coherence_inclusions"],
        "pcc_maximum_selected_exact_dti": pcc["maximum_selected_exact_dti"],
        "non_pcc_designs": non_pcc["designs"],
        "non_pcc_releasable_states": non_pcc["releasable_states"],
        "non_pcc_dominance_checks": non_pcc["dominance_checks"],
        "non_pcc_adjacency_checks": non_pcc["adjacency_checks"],
        "utility_dataset_replicates": utility["dataset_replicates"],
        "utility_mechanism_budget_rows": utility["mechanism_budget_rows"],
        "largest_runtime_n": runtime["largest_n"],
        "largest_runtime_repetitions": runtime["largest_n_repetitions"],
        "precision_scales": runtime["precision_scales"],
        "domain_factors": runtime["domain_factors"],
    }
    for key, actual in mappings.items():
        checks.equal(f"venue fast DTI stress {key}", actual, target[key])
    checks.truth(
        "venue fast DTI stress interval containment failed",
        pcc["all_intervals_contained_exact_dti"],
    )
    checks.truth(
        "venue fast DTI stress score dominance failed",
        pcc["all_combined_scores_below_exact_dti"],
    )
    checks.truth(
        "venue non-PCC score dominance failed",
        non_pcc["all_scores_below_exact_dti"],
    )
    checks.truth(
        "venue non-PCC adjacency audit failed",
        non_pcc["all_adjacency_checks_passed"],
    )
    checks.truth(
        "venue utility fast score exceeded exact DTI",
        utility["all_fast_scores_below_exact_dti"],
    )

    bayesian = load(root / "bayesian-dti" / "bayesian_dti.json")
    target = expected["bayesian_dti"]
    bayesian_summary = bayesian["summary"]
    for key in (
        "families",
        "complete_histogram_states",
        "rows",
        "sparse_prior_rows",
        "private_channel_risk_improvements",
    ):
        checks.equal(f"venue Bayesian DTI {key}", bayesian_summary[key], target[key])
    checks.close(
        "venue Bayesian DTI regret-bound violation",
        bayesian_summary["maximum_regret_bound_violation"],
        target["maximum_regret_bound_violation"],
    )
    checks.truth(
        "venue Bayesian DTI privacy claim does not retain worst-case DP",
        "ordinary worst-case" in bayesian["privacy_claim"],
    )
    checks.truth(
        "venue Bayesian DTI fast score dominance failed",
        bayesian_summary["all_fast_scores_below_exact_dti"],
    )
    for index, row in enumerate(bayesian["rows"]):
        checks.truth(
            f"venue Bayesian DTI regret bound failed at row {index}",
            row["fast_oracle_completion_regret"]
            <= row["release_deficit_regret_bound"] + 1e-12,
        )
        checks.truth(
            f"venue Bayesian DTI LP normalization failed at row {index}",
            row["quotient_private_channel"]["maximum_equality_residual"] <= 1e-9,
        )

    matched_privacy = load(
        root / "matched-privacy" / "matched_privacy_benchmark.json"
    )
    target = expected["matched_privacy"]
    matched_summary = matched_privacy["summary"]
    for key in (
        "family_designs",
        "rows",
        "matched_fast_ptr_vs_direct_cells",
        "meaningful_fast_ptr_population_risk_wins",
        "meaningful_direct_population_risk_wins",
        "population_risk_inconclusive_cells",
        "direct_frontier_dominances",
        "fast_ptr_frontier_dominances",
    ):
        checks.equal(f"venue matched privacy {key}", matched_summary[key], target[key])
    checks.close(
        "venue matched privacy ellipsoid sensitivity",
        matched_summary["maximum_ellipsoid_squared_sensitivity"],
        target["maximum_ellipsoid_squared_sensitivity"],
    )
    checks.truth(
        "venue matched privacy direct-risk uncertainty exceeds tolerance",
        matched_summary["maximum_reported_direct_risk_se"]
        <= target["maximum_reported_direct_risk_se"],
    )
    checks.truth(
        "venue matched privacy fast score exceeded exact DTI",
        matched_summary["all_fast_scores_below_exact_dti"],
    )
    checks.truth(
        "venue matched privacy does not claim ordinary worst-case DP",
        "ordinary worst-case" in matched_privacy["privacy_claim"],
    )

    matched_regression = load(
        root / "matched-regression" / "matched_privacy_regression.json"
    )
    target = expected["matched_regression"]
    regression_summary = matched_regression["summary"]
    for key in (
        "family_designs",
        "rows",
        "complete_histogram_states",
        "box_score_adjacency_checks",
        "maximum_box_score_adjacency_difference",
        "matched_cells",
        "meaningful_box_ptr_population_risk_wins",
        "meaningful_direct_population_risk_wins",
        "inconclusive_cells",
    ):
        checks.equal(f"venue matched regression {key}", regression_summary[key], target[key])
    checks.truth(
        "venue matched regression direct-risk uncertainty exceeds tolerance",
        regression_summary["maximum_reported_direct_risk_se"]
        <= target["maximum_reported_direct_risk_se"],
    )
    checks.truth(
        "venue matched regression box score exceeded exact DTI",
        regression_summary["all_box_scores_below_exact_dti"],
    )
    checks.truth(
        "venue matched regression does not claim ordinary worst-case DP",
        "ordinary worst-case" in matched_regression["privacy_claim"],
    )

    ols_baselines = load(
        root / "ols-baselines" / "ols_baseline_comparison.json"
    )
    target = expected["ols_baselines"]
    for key in ("datasets", "profiles", "exact_subsets"):
        checks.equal(f"venue OLS baselines {key}", ols_baselines["summary"][key], target[key])
    for method, value in target["median_normalized_worst_gap"].items():
        checks.close(
            f"venue OLS baselines median gap {method}",
            ols_baselines["summary"]["median_normalized_worst_gap"][method],
            value,
            tolerance=1e-15,
        )


def verify_venue_registry(registry: Path, checks: Checks) -> None:
    data = load(registry)
    checks.equal("venue registry schema", data["schema_version"], 1)
    checks.truth("venue registry purpose is empty", bool(data["purpose"].strip()))
    checks.equal(
        "venue registry empirical claim registry",
        data["empirical_claim_registry"],
        CLAIM_EVIDENCE_RELATIVE,
    )
    packages = data["packages"]
    package_ids = {package["id"] for package in packages}
    checks.equal("venue registry package IDs", package_ids, REQUIRED_REGISTRY_PACKAGES)
    checks.equal("venue registry package IDs are not unique", len(package_ids), len(packages))
    for package in packages:
        package_id = package["id"]
        driver = package["driver"].split()[0]
        checks.truth(
            f"venue registry {package_id} driver is missing",
            (ROOT / "experiments" / driver).is_file(),
        )
        checks.truth(f"venue registry {package_id} claim is empty", bool(package["claim"].strip()))
        checks.truth(f"venue registry {package_id} evidence is empty", bool(package["evidence"]))
        checks.truth(f"venue registry {package_id} status is empty", bool(package["status"].strip()))
        checks.truth(f"venue registry {package_id} venue tags are empty", bool(package["venue_tags"]))


def resolve_json_pointer(document: object, pointer: str) -> object:
    if pointer == "":
        return document
    if not pointer.startswith("/"):
        raise ValueError(f"invalid JSON pointer {pointer!r}")
    current = document
    for raw_token in pointer[1:].split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            current = current[int(token)]
        elif isinstance(current, dict):
            current = current[token]
        else:
            raise TypeError(f"cannot resolve {pointer!r} through scalar")
    return current


def verify_claim_evidence(registry: Path, checks: Checks) -> None:
    data = load(registry)
    checks.equal("claim-evidence schema", data["schema_version"], 1)
    checks.truth("claim-evidence purpose is empty", bool(data["purpose"].strip()))
    checksum_manifest = ROOT / data["input_checksum_manifest"]
    checks.truth("claim-evidence input manifest is missing", checksum_manifest.is_file())
    manifest_entries = {
        line.split(None, 1)[1].strip()
        for line in checksum_manifest.read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    claims = data["claims"]
    claim_ids = {claim["id"] for claim in claims}
    checks.equal("claim-evidence IDs", claim_ids, REQUIRED_CLAIM_IDS)
    checks.equal("claim-evidence IDs are not unique", len(claim_ids), len(claims))
    for claim in claims:
        claim_id = claim["id"]
        checks.truth(f"claim {claim_id} manuscript locator is empty", bool(claim["manuscript_locator"].strip()))
        checks.truth(f"claim {claim_id} driver is missing", (ROOT / claim["driver"]).is_file())
        checks.truth(f"claim {claim_id} environment is missing", (ROOT / claim["environment"]).is_file())
        checks.truth(f"claim {claim_id} evidence is empty", bool(claim["evidence"]))
        if not claim["synthetic"]:
            checks.truth(f"claim {claim_id} has no frozen inputs", bool(claim["input_manifest_entries"]))
        entries = manifest_entries
        if "input_checksum_manifest" in claim:
            entries = {line.split(None, 1)[1].strip() for line in
                       (ROOT / claim["input_checksum_manifest"]).read_text().splitlines() if line.strip()}
        for entry in claim["input_manifest_entries"]:
            checks.truth(f"claim {claim_id} input is not checksum-pinned: {entry}", entry in entries)
        for evidence in claim["evidence"]:
            evidence_path = ROOT / evidence["file"]
            checks.truth(f"claim {claim_id} evidence file is missing: {evidence['file']}", evidence_path.is_file())
            document = load(evidence_path)
            for pointer in evidence["json_pointers"]:
                value = resolve_json_pointer(document, pointer)
                checks.truth(f"claim {claim_id} pointer resolves to null: {pointer}", value is not None)


def verify_figure_registry(registry: Path, checks: Checks) -> None:
    data = load(registry)
    checks.equal("figure registry schema", data["schema_version"], 1)
    checks.truth("figure registry purpose is empty", bool(data["purpose"].strip()))
    manuscript = (ROOT / MANUSCRIPT_RELATIVE).read_text()
    manuscript_labels = {
        token.split("}", 1)[0]
        for token in manuscript.split("\\label{")[1:]
        if token.startswith("fig:")
    }
    figures = data["figures"]
    registry_labels = {figure["label"] for figure in figures}
    checks.equal("figure registry labels", registry_labels, manuscript_labels)
    checks.equal("figure registry labels are not unique", len(registry_labels), len(figures))
    for figure in figures:
        label = figure["label"]
        checks.truth(f"figure {label} source is missing", (ROOT / figure["source"]).is_file())
        anchor = f"\\label{{{label}}}"
        source_note = (
            f"\\figsource{{{figure['source']}}}"
            if figure["kind"] == "inline-tikz"
            else f"\\figrepro{{{figure['source']}}}{{{figure['evidence'][0]}}}"
        )
        tail = manuscript.split(anchor, 1)[1][:600]
        checks.truth(f"figure {label} has no matching manuscript source note", source_note in tail)
        if figure["driver"] is not None:
            checks.truth(f"figure {label} driver is missing", (ROOT / figure["driver"]).is_file())
        checks.truth(f"figure {label} reproduction command is empty", bool(figure["reproduce"].strip()))
        for evidence in figure["evidence"]:
            checks.truth(f"figure {label} evidence is missing: {evidence}", (ROOT / evidence).is_file())
        for output in figure["outputs"]:
            checks.truth(f"figure {label} output is missing: {output}", (ROOT / output).is_file())


def verify_theorem_registry(registry: Path, checks: Checks) -> None:
    data = load(registry)
    checks.equal("theorem registry schema", data["schema_version"], 2)
    checks.truth("theorem registry purpose is empty", bool(data["purpose"].strip()))
    checks.truth("formal root module is missing", (ROOT / data["root_module"]).is_file())
    manuscripts = data["manuscripts"]
    verification_guides = data.get("verification_guides", {})
    default_manuscript = data["default_manuscript"]
    checks.truth(
        "theorem registry default manuscript is unknown",
        default_manuscript in manuscripts,
    )
    manuscript_text = {}
    guide_text = {}
    for manuscript_id, relative in manuscripts.items():
        manuscript_path = ROOT / relative
        checks.truth(
            f"theorem registry manuscript is missing: {manuscript_id}",
            manuscript_path.is_file(),
        )
        if manuscript_path.is_file():
            manuscript_text[manuscript_id] = manuscript_path.read_text()
    for manuscript_id, relative in verification_guides.items():
        guide_path = ROOT / relative
        checks.truth(
            f"theorem registry verification guide has unknown manuscript: {manuscript_id}",
            manuscript_id in manuscripts,
        )
        checks.truth(
            f"theorem registry verification guide is missing: {manuscript_id}",
            guide_path.is_file(),
        )
        if guide_path.is_file():
            guide_text[manuscript_id] = guide_path.read_text()
    results = data["results"]
    result_ids = {result["id"] for result in results}
    checks.equal("theorem registry IDs are not unique", len(result_ids), len(results))
    for result in results:
        result_id = result["id"]
        coverage = result["coverage"]
        manuscript_id = result.get("manuscript", default_manuscript)
        checks.truth(
            f"theorem registry {result_id} has unknown manuscript: {manuscript_id}",
            manuscript_id in manuscript_text,
        )
        manuscript = manuscript_text.get(manuscript_id, "")
        checks.truth(f"theorem registry {result_id} has invalid coverage", coverage in ALLOWED_FORMAL_COVERAGE)
        for locator in result["paper_locator"].split(","):
            checks.truth(
                f"theorem registry {result_id} manuscript locator is missing: {locator}",
                f"\\label{{{locator}}}" in manuscript,
            )
        if coverage == "paper-proof":
            checks.equal(f"paper-only result {result_id} has Lean sources", result["sources"], [])
            checks.equal(f"paper-only result {result_id} has Lean declarations", result["declarations"], [])
            continue
        checks.truth(f"formal result {result_id} has no sources", bool(result["sources"]))
        checks.truth(f"formal result {result_id} has no declarations", bool(result["declarations"]))
        source_text = ""
        for source in result["sources"]:
            source_path = ROOT / source
            checks.truth(f"formal result {result_id} source is missing: {source}", source_path.is_file())
            module = source_path.stem
            checks.truth(
                f"formal result {result_id} has no manuscript or guide Lean link: {source}",
                source in manuscript
                or f"\\leanmodule{{{module}}}" in manuscript
                or source in guide_text.get(manuscript_id, "")
                or source.removeprefix("formalization/") in guide_text.get(manuscript_id, ""),
            )
            if source_path.is_file():
                source_text += source_path.read_text()
        for declaration in result["declarations"]:
            checks.truth(
                f"formal result {result_id} declaration is missing: {declaration}",
                declaration in source_text,
            )


def verify_cohort_scale(results: Path, checks: Checks) -> None:
    folder = results / "cohort-scale"
    run = load(folder / "run.json")
    cert = load(folder / "uk_biobank_radius.json")
    endpoints = cert["endpoints"]
    checks.equal("UK Biobank certificate cohort", cert["n"], run["observed"]["uk_biobank_people"])
    checks.equal("UK Biobank first reversal and DTI", (cert["first_reversal"], cert["distance_to_instability"]),
                 (1272, 1271))
    checks.equal("UK Biobank extremal histogram radii", [row["replacements"] for row in endpoints],
                 [0, 1271, 1272])
    checks.truth("UK Biobank certified two-sided threshold",
                 0 < endpoints[1]["two_sided_p_bounds"][1] < cert["threshold"] < endpoints[2]["two_sided_p_bounds"][0])
    checks.truth("UK Biobank numerical tails inside rational bounds",
                 all(row["two_sided_p_bounds"][0] <= row["p"] <= row["two_sided_p_bounds"][1] for row in endpoints[1:]))
    checks.equal("cohort observed denominators", run["observed"], {
        "uk_biobank_people": 479035, "nhanes_adults": 4935, "maize_lines": 276,
        "maize_input_markers": 3093, "hospital_encounters": 101766, "hospital_distinct_patients": 71518})
    checks.equal("independent simulation cohorts", sum(r["replicates"] for r in run["simulation"]), 12000)
    checks.equal("cohort simulation grid", {(r["family"], r["n"], r["scenario"]) for r in run["simulation"]},
                 {(family, n, scenario) for family in ("variance", "genetic") for n in (100,1000,10000,100000)
                  for scenario in ("null", "fixed_effect", "boundary")})
    with (folder / "observed_tests.csv").open() as stream:
        observed = list(csv.DictReader(stream))
    maize = [r for r in observed if r["family"] == "maize"]
    checks.equal("defined maize markers and hits", (len(maize), sum(r["hit"] == "True" for r in maize)), (2953,128))
    checks.equal("human single-test box radii", {r["name"]: int(r["score"]) for r in observed if r["family"] != "maize"},
                 {"rs7903146_vs_type2_diabetes":128, "BMI_vs_mean_systolic_BP":8,
                  "length_of_stay_vs_30day_readmission":128, "lab_procedures_vs_medications":128})
    with (folder / "mechanism_results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    checks.equal("cohort mechanism budget rows", len(rows), 24*4*15 + 5*3*15)
    for label, fields in (("original hits", ("TP","FN","abstain_positive")),
                          ("original nonhits", ("TN","FP","abstain_negative"))):
        checks.truth("cohort accounting for " + label, all(
            abs(sum(float(r[f]) for f in fields) - (int(r["original_positives"]) if label == "original hits"
                else int(r["cohorts"])-int(r["original_positives"]))) < 1e-7 for r in rows))
    checks.truth("cohort PTR selective correctness", all(float(r["FP"]) == float(r["FN"]) == 0
                 for r in rows if r["mechanism"] == "box_ptr"))
    f1 = {(r["family"],r["mechanism"]): float(r["f1"]) for r in rows if r["scenario"] == "boundary"
          and r["n"] == "100000" and float(r["epsilon"]) == 2 and float(r["delta"]) == 1e-6}
    for key, value in {("variance","box_ptr"):.924, ("genetic","box_ptr"):.786,
                       ("variance","noisy_moments"):.994, ("genetic","noisy_moments"):.974}.items():
        checks.close("near-cutoff F1 " + str(key), f1[key], value, .001)
    for name in ("biobank_local_inputs", "biobank_noisy_histogram"):
        with (folder / (name + ".csv")).open() as stream:
            trials = {float(r["epsilon"]): r for r in csv.DictReader(stream)}
        checks.equal(name + " budgets", set(trials), {.5,1,2,4,8})
        checks.truth(name + " accounts for each trial", all(
            sum(int(r[f]) for f in ("significant","nonsignificant","abstain")) == int(r["repetitions"]) == 20000
            for r in trials.values()))
        if name == "biobank_local_inputs":
            checks.truth("local recovery at epsilon 2 and 4", float(trials[2]["recall"]) < .001 and float(trials[4]["recall"]) > .99)
        else:
            checks.equal("central histogram hit recovery", int(trials[2]["significant"]), 20000)


def verify_manifest(
    manifest: Path,
    checks: Checks,
    required_paths: tuple[str, ...] = (),
) -> None:
    covered_paths: set[str] = set()
    for line_number, raw in enumerate(manifest.read_text().splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        digest, relative = line.split(None, 1)
        relative = relative.strip()
        covered_paths.add(relative)
        path = ROOT / relative
        if not path.exists():
            checks.failures.append(f"manifest line {line_number}: missing {relative}")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        checks.equal(f"checksum {relative}", actual, digest)
    for relative in required_paths:
        checks.truth(f"manifest does not cover {relative}", relative in covered_paths)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "experiments" / "results")
    parser.add_argument("--expected", type=Path, default=ROOT / "experiments" / "expected_results.json")
    parser.add_argument("--manifest", type=Path, default=ROOT / "REPRODUCIBILITY.sha256")
    parser.add_argument("--registry", type=Path, default=ROOT / REGISTRY_RELATIVE)
    parser.add_argument("--claim-evidence", type=Path, default=ROOT / CLAIM_EVIDENCE_RELATIVE)
    parser.add_argument("--figure-registry", type=Path, default=ROOT / FIGURE_REGISTRY_RELATIVE)
    parser.add_argument("--theorem-registry", type=Path, default=ROOT / THEOREM_REGISTRY_RELATIVE)
    parser.add_argument("--skip-checksums", action="store_true", help="for newly generated result directories")
    args = parser.parse_args()

    expected = load(args.expected)
    checks = Checks()
    try:
        verify_removal(args.results, expected["removal"], checks)
        verify_real_data(args.results, expected["real_data"], checks)
        verify_cohort_scale(args.results, checks)
        verify_gwas(args.results, expected["gwas"], checks)
        radial = load(args.results / "radial_laplace.json")
        checks.equal("radial versus calibrated Laplace cells", len(radial["rows"]), 72)
        checks.truth("radial versus calibrated Laplace coverage ordering",
                     all(0 <= r["laplace"] <= r["calibrated_laplace"] < r["optimal"] <= 1
                         for r in radial["rows"]))
        checks.close("radial versus calibrated Laplace maximum gain in percentage points",
                     radial["maximum_gain_percentage_points"], 12.898226, tolerance=1e-6)
        verify_additive(args.results, expected["additive"], checks)
        verify_tightness(args.results, expected["tightness"], checks)
        verify_family_atlas(args.results, expected["family_atlas"], checks)
        verify_certified_pcc(args.results, expected["certified_pcc"], checks)
        verify_full_replacement(args.results, expected["full_replacement"], checks)
        verify_oracle_applications(args.results, expected["oracle_applications"], checks)
        verify_venue_suite(args.results, expected["venue_suite"], checks)
        verify_venue_registry(args.registry, checks)
        verify_claim_evidence(args.claim_evidence, checks)
        verify_figure_registry(args.figure_registry, checks)
        verify_theorem_registry(args.theorem_registry, checks)
        if not args.skip_checksums:
            verify_manifest(
                args.manifest,
                checks,
                required_paths=(
                    REGISTRY_RELATIVE,
                    CLAIM_EVIDENCE_RELATIVE,
                    FIGURE_REGISTRY_RELATIVE,
                    THEOREM_REGISTRY_RELATIVE,
                    MANUSCRIPT_RELATIVE,
                    SHORT_MANUSCRIPT_RELATIVE,
                    PLINK_RECONCILIATION_RELATIVE,
                    PLINK_RECONCILIATION_SCRIPT_RELATIVE,
                ),
            )
    except (FileNotFoundError, KeyError, TypeError, ValueError) as error:
        checks.failures.append(f"artifact structure: {error}")

    if checks.failures:
        print(f"FAILED: {len(checks.failures)} problem(s), {checks.passed} checks passed", file=sys.stderr)
        for failure in checks.failures:
            print(f"  - {failure}", file=sys.stderr)
        raise SystemExit(1)
    print(f"OK: {checks.passed} scientific and integrity checks passed")


if __name__ == "__main__":
    main()
