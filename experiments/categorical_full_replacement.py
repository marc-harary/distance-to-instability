#!/usr/bin/env python3
"""Real-data full-replacement profiles for four-cell categorical statistics.

The input is the committed Criteo/HMDA count-state artifact.  For a four-cell
table, every dataset within replacement radius K has the same total count and
an integer count vector whose half-L1 distance from the observed table is at
most K.  Enumerating those vectors is therefore an exact count-state search;
normal-tail p-values are evaluated in floating point.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from additive_stress import table_statistics
from plot_style import apply_paper_style


MAXIMUM_RADIUS = 60
apply_paper_style()


def replacement_deltas(maximum_radius: int) -> tuple[np.ndarray, np.ndarray]:
    values = np.arange(-maximum_radius, maximum_radius + 1, dtype=np.int16)
    d0, d1, d2 = np.meshgrid(values, values, values, indexing="ij")
    d0 = d0.ravel()
    d1 = d1.ravel()
    d2 = d2.ravel()
    d3 = -(d0 + d1 + d2)
    absolute_sum = np.abs(d0) + np.abs(d1) + np.abs(d2) + np.abs(d3)
    feasible = (absolute_sum <= 2 * maximum_radius) & (absolute_sum % 2 == 0)
    deltas = np.column_stack([d0[feasible], d1[feasible], d2[feasible], d3[feasible]])
    distance = (absolute_sum[feasible] // 2).astype(np.int16)
    order = np.argsort(distance, kind="stable")
    return deltas[order], distance[order]


def evidence_bin(pvalue: np.ndarray) -> np.ndarray:
    return np.digitize(pvalue, np.asarray([0.01, 0.05, 0.10]))


def first_change_distance(labels: np.ndarray, base_label: object, distance: np.ndarray) -> int | None:
    changed = labels != base_label
    if not np.any(changed):
        return None
    return int(np.min(distance[changed]))


def replacement_profile(
    counts: np.ndarray,
    deltas: np.ndarray,
    distance: np.ndarray,
    maximum_radius: int,
) -> dict[str, object]:
    counts = np.asarray(counts, dtype=np.int64)
    candidate = counts[None, :] + deltas
    feasible = np.all(candidate >= 0, axis=1)
    candidate = candidate[feasible]
    candidate_distance = distance[feasible]
    statistics = table_statistics(candidate)
    valid = statistics["valid"]
    candidate = candidate[valid]
    candidate_distance = candidate_distance[valid]
    statistics = {key: value[valid] for key, value in statistics.items()}
    base = table_statistics(counts[None, :])
    base_decision = bool(base["decision"][0])
    base_gap_sign = bool(base["gap"][0] >= 0)
    base_bin = int(evidence_bin(base["pvalue"])[0])
    base_four_fifths = bool(base["risk_ratio"][0] >= 0.8)

    decision_dti = first_change_distance(statistics["decision"], base_decision, candidate_distance)
    sign_dti = first_change_distance(statistics["gap"] >= 0, base_gap_sign, candidate_distance)
    evidence_dti = first_change_distance(evidence_bin(statistics["pvalue"]), base_bin, candidate_distance)
    four_fifths_dti = first_change_distance(
        statistics["risk_ratio"] >= 0.8, base_four_fifths, candidate_distance
    )
    first_decision_witness = None
    if decision_dti is not None:
        index = np.flatnonzero(
            (candidate_distance == decision_dti)
            & (statistics["decision"] != base_decision)
        )[0]
        first_decision_witness = candidate[index].tolist()

    layers = []
    for q in range(maximum_radius + 1):
        selected = candidate_distance <= q
        if not np.any(selected):
            continue
        pvalue = statistics["pvalue"][selected]
        z = statistics["z"][selected]
        gap = statistics["gap"][selected]
        layers.append(
            {
                "q": q,
                "states_in_ball": int(np.sum(selected)),
                "minimum_pvalue": float(np.min(pvalue)),
                "maximum_pvalue": float(np.max(pvalue)),
                "minimum_z": float(np.min(z)),
                "maximum_z": float(np.max(z)),
                "minimum_gap": float(np.min(gap)),
                "maximum_gap": float(np.max(gap)),
            }
        )
    return {
        "counts": counts.tolist(),
        "n": int(counts.sum()),
        "base": {
            "gap": float(base["gap"][0]),
            "risk_ratio": float(base["risk_ratio"][0]),
            "odds_ratio": float(base["odds_ratio"][0]),
            "z": float(base["z"][0]),
            "pvalue": float(base["pvalue"][0]),
            "decision": base_decision,
            "evidence_bin": base_bin,
            "four_fifths": base_four_fifths,
        },
        "replacement_radii": {
            "significance_0.05": decision_dti,
            "effect_sign": sign_dti,
            "evidence_bin": evidence_dti,
            "four_fifths_rule": four_fifths_dti,
        },
        "first_significance_witness_counts": first_decision_witness,
        "right_censored_at": maximum_radius if decision_dti is None else None,
        "layers": layers,
    }


def run_dataset(
    record: dict[str, object],
    deltas: np.ndarray,
    distance: np.ndarray,
    maximum_radius: int,
) -> dict[str, object]:
    canonical = replacement_profile(
        np.asarray(record["canonical"]["counts"], dtype=np.int64),
        deltas,
        distance,
        maximum_radius,
    )
    canonical["deletion_dti"] = record["canonical"].get("dti")
    replications = []
    for replication in record.get("replications", []):
        profile = replacement_profile(
            np.asarray(replication["counts"], dtype=np.int64),
            deltas,
            distance,
            maximum_radius,
        )
        replications.append(
            {
                "replicate": replication.get("replicate"),
                "deletion_dti": replication.get("dti"),
                "replacement": profile,
            }
        )
    return {"canonical": canonical, "replications": replications}


def plot_results(results: dict[str, object], output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4))
    for axis, key, title in (
        (axes[0, 0], "criteo", "Criteo visit lift"),
        (axes[0, 1], "hmda", "HMDA approval audit"),
    ):
        canonical = results[key]["canonical"]
        layers = canonical["layers"]
        q = [row["q"] for row in layers]
        axis.fill_between(
            q,
            [max(row["minimum_pvalue"], 1e-16) for row in layers],
            [max(row["maximum_pvalue"], 1e-16) for row in layers],
            color="#9eb6d8",
            alpha=0.65,
        )
        axis.axhline(0.05, color="#d95f02", ls="--", label="alpha=0.05")
        axis.set_yscale("log")
        axis.set_xlabel("replacement radius")
        axis.set_ylabel("attainable p-value")
        axis.set_title(title)
        axis.legend(fontsize=8)

    labels = []
    deletion = []
    replacement = []
    for key, label in (("criteo", "Criteo"), ("hmda", "HMDA")):
        canonical = results[key]["canonical"]
        labels.append(label)
        deletion.append(
            canonical["deletion_dti"]
            if canonical["deletion_dti"] is not None
            else results["maximum_radius"] + 1
        )
        replacement_radius = canonical["replacement_radii"]["significance_0.05"]
        replacement.append(
            replacement_radius
            if replacement_radius is not None
            else results["maximum_radius"] + 1
        )
    x = np.arange(len(labels))
    width = 0.34
    axes[1, 0].bar(x - width / 2, deletion, width, color="#777777", label="deletion")
    axes[1, 0].bar(x + width / 2, replacement, width, color="#315f97", label="replacement")
    axes[1, 0].set_xticks(x, labels)
    axes[1, 0].set_ylabel("significance-change radius")
    axes[1, 0].set_title("(c) Canonical real-data radii")
    axes[1, 0].legend(fontsize=8)

    for key, marker, label in (("criteo", "o", "Criteo"), ("hmda", "s", "HMDA")):
        rows = results[key]["replications"]
        axes[1, 1].scatter(
            [
                row["deletion_dti"]
                if row["deletion_dti"] is not None
                else results["maximum_radius"] + 1
                for row in rows
            ],
            [
                row["replacement"]["replacement_radii"]["significance_0.05"]
                if row["replacement"]["replacement_radii"]["significance_0.05"] is not None
                else results["maximum_radius"] + 1
                for row in rows
            ],
            marker=marker,
            alpha=0.75,
            label=label,
        )
    limit = results["maximum_radius"] + 2
    axes[1, 1].plot([0, limit], [0, limit], color="#222222", ls="--", lw=0.8)
    axes[1, 1].set_xlim(0, limit)
    axes[1, 1].set_ylim(0, limit)
    axes[1, 1].set_xlabel("deletion radius")
    axes[1, 1].set_ylabel("replacement radius")
    axes[1, 1].set_title("(d) Replication comparison")
    axes[1, 1].legend(fontsize=8)

    for axis in axes.ravel():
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
        "--source",
        type=Path,
        default=Path("experiments/results/additive-stress/additive_stress_results.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/venue-suite/categorical-replacement"),
    )
    parser.add_argument("--maximum-radius", type=int, default=MAXIMUM_RADIUS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    source = json.loads(args.source.read_text())
    deltas, distance = replacement_deltas(args.maximum_radius)
    criteo = run_dataset(source["criteo"], deltas, distance, args.maximum_radius)
    hmda = run_dataset(source["hmda"], deltas, distance, args.maximum_radius)
    results = {
        "schema_version": 1,
        "status": (
            "exact exhaustive four-cell count-state replacement balls; normal-tail p-values "
            "and derived test statistics are floating point"
        ),
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
        },
        "maximum_radius": args.maximum_radius,
        "delta_states": int(len(deltas)),
        "criteo": criteo,
        "hmda": hmda,
        "summary": {
            "canonical_criteo_deletion_dti": criteo["canonical"]["deletion_dti"],
            "canonical_criteo_replacement_dti": criteo["canonical"]["replacement_radii"]["significance_0.05"],
            "canonical_hmda_deletion_dti": hmda["canonical"]["deletion_dti"],
            "canonical_hmda_replacement_dti": hmda["canonical"]["replacement_radii"]["significance_0.05"],
            "replication_profiles": len(criteo["replications"]) + len(hmda["replications"]),
        },
        "wall_seconds": time.perf_counter() - started,
    }
    (args.output / "categorical_full_replacement.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )
    plot_results(results, args.output / "categorical_full_replacement")
    print(json.dumps({"wall_seconds": results["wall_seconds"], **results["summary"]}, indent=2))


if __name__ == "__main__":
    main()
