#!/usr/bin/env python3
"""Expanded continuous-layer, convex-geometry, and replacement diagnostics.

The suite targets the empirical gaps most relevant to algorithm, optimization,
and privacy reviewers.  It compares exhaustive deletion endpoints with the
hypersimplex/KKT relaxation over a wider parameter grid, sweeps decision
thresholds, materializes projected-hypersimplex geometry on small instances,
stress-tests degenerate data, and measures end-to-end PCC replacement scaling.

All PCC optimization in this file is numerical.  Exhaustive subset references
are complete in their declared radius windows, but numerical continuous
solutions are falsification diagnostics rather than global certificates.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import math
import os
import platform
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import ConvexHull

from plot_style import apply_paper_style
from tightness_validation import (
    INTEGRAL_TOL,
    TIGHT_TOL,
    can_flip,
    exact_deletion_endpoints,
    relaxed_endpoint,
    unrestricted_release_polish,
    weighted_pcc,
)


SEED = 20261118
THRESHOLDS = tuple(float(value) for value in np.linspace(0.10, 0.95, 18))
apply_paper_style()


def json_default(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def make_relaxation_dataset(
    n: int,
    target: float,
    geometry: str,
    rng: np.random.Generator,
) -> np.ndarray:
    for _ in range(200):
        unique_n = n if geometry != "duplicates" else max(4, (n + 1) // 2)
        x = rng.normal(size=unique_n)
        noise = rng.normal(size=unique_n)
        y = target * x + math.sqrt(max(0.0, 1 - target * target)) * noise
        points = np.column_stack([x, y])
        points /= max(1.1 * float(np.max(np.abs(points))), 1.0)
        if geometry == "one_decimal":
            points = np.round(points, 1)
        elif geometry == "duplicates":
            index = np.arange(n) % unique_n
            points = points[index]
        if math.isfinite(weighted_pcc(points)):
            return points
    raise RuntimeError("failed to generate a nondegenerate relaxation dataset")


def fractional_count(vector: np.ndarray, tolerance: float = 1e-7) -> int:
    return int(
        np.sum(np.minimum(np.abs(vector), np.abs(1.0 - vector)) > tolerance)
    )


def integrality_diagnostic(
    points: np.ndarray, vector: np.ndarray, relaxed_value: float
) -> dict[str, object]:
    distance = np.minimum(np.abs(vector), np.abs(1.0 - vector))
    snapped = np.rint(vector)
    snapped_value = weighted_pcc(points, 1.0 - snapped)
    snapped_defined = math.isfinite(snapped_value)
    numerical_integral = bool(
        np.max(distance) <= 1e-7
        and snapped_defined
        and abs(float(relaxed_value) - float(snapped_value)) <= TIGHT_TOL
    )
    return {
        "integral": numerical_integral,
        "near_integral": bool(np.max(distance) <= INTEGRAL_TOL),
        "snapped_defined": snapped_defined,
        "snapped_value": float(snapped_value) if snapped_defined else None,
        "snapped_gap": (
            abs(float(relaxed_value) - float(snapped_value)) if snapped_defined else None
        ),
        "boundary_degenerate": bool(np.max(distance) <= INTEGRAL_TOL and not snapped_defined),
        "fractional_count": fractional_count(vector),
        "maximum_integrality_residual": float(np.max(distance)),
    }


def relaxation_worker(spec: tuple[int, float, str, int, int]) -> dict[str, object]:
    n, target, geometry, replicate, seed = spec
    rng = np.random.default_rng(seed)
    points = make_relaxation_dataset(n, target, geometry, rng)
    base = weighted_pcc(points)
    rows: list[dict[str, object]] = []
    for q in range(1, min(5, n - 3) + 1):
        started = time.perf_counter()
        exact = exact_deletion_endpoints(points, q)
        exact_seconds = time.perf_counter() - started
        started = time.perf_counter()
        relaxed_low = relaxed_endpoint(
            points, q, 1, exact["low_subset"], rng, random_starts=5
        )
        relaxed_high = relaxed_endpoint(
            points, q, -1, exact["high_subset"], rng, random_starts=5
        )
        relaxed_seconds = time.perf_counter() - started
        low_gap = max(0.0, float(exact["low"]) - float(relaxed_low["value"]))
        high_gap = max(0.0, float(relaxed_high["value"]) - float(exact["high"]))
        low_integrality = integrality_diagnostic(
            points, np.asarray(relaxed_low["z"]), float(relaxed_low["value"])
        )
        high_integrality = integrality_diagnostic(
            points, np.asarray(relaxed_high["z"]), float(relaxed_high["value"])
        )
        rows.append(
            {
                "q": q,
                "exact_low": exact["low"],
                "exact_high": exact["high"],
                "relaxed_low": relaxed_low["value"],
                "relaxed_high": relaxed_high["value"],
                "low_gap": low_gap,
                "high_gap": high_gap,
                "low_tight": low_gap <= TIGHT_TOL,
                "high_tight": high_gap <= TIGHT_TOL,
                "low_integral": low_integrality["integral"],
                "high_integral": high_integrality["integral"],
                "low_integrality": low_integrality,
                "high_integrality": high_integrality,
                "low_fractional_count": low_integrality["fractional_count"],
                "high_fractional_count": high_integrality["fractional_count"],
                "exact_seconds": exact_seconds,
                "relaxed_seconds": relaxed_seconds,
                "subset_count": math.comb(n, q),
            }
        )
    return {
        "dataset_id": f"n{n}-r{target:.2f}-{geometry}-{replicate}",
        "n": n,
        "target": target,
        "geometry": geometry,
        "replicate": replicate,
        "base_r": base,
        "rows": rows,
    }


def threshold_sweep(datasets: list[dict[str, object]]) -> list[dict[str, object]]:
    output = []
    for tau in THRESHOLDS:
        agreements = []
        false_crossings = []
        conservative_crossings = []
        for dataset in datasets:
            base = float(dataset["base_r"])
            base_decision = abs(base) >= tau
            exact_dti = None
            relaxed_dti = None
            for row in dataset["rows"]:
                exact_flip = can_flip(
                    float(row["exact_low"]),
                    float(row["exact_high"]),
                    base_decision,
                    tau,
                )
                relaxed_flip = can_flip(
                    float(row["relaxed_low"]),
                    float(row["relaxed_high"]),
                    base_decision,
                    tau,
                )
                false_crossings.append(bool(relaxed_flip and not exact_flip))
                conservative_crossings.append(bool(exact_flip and not relaxed_flip))
                if exact_dti is None and exact_flip:
                    exact_dti = int(row["q"])
                if relaxed_dti is None and relaxed_flip:
                    relaxed_dti = int(row["q"])
            agreements.append(exact_dti == relaxed_dti)
        output.append(
            {
                "threshold": tau,
                "dti_agreement_fraction": float(np.mean(agreements)),
                "relaxed_only_crossing_fraction": float(np.mean(false_crossings)),
                "exact_only_crossing_fraction": float(np.mean(conservative_crossings)),
            }
        )
    return output


def moment_features(points: np.ndarray) -> np.ndarray:
    x = points[:, 0]
    y = points[:, 1]
    return np.column_stack([x, y, x * x, y * y, x * y])


def pcc_from_feature_sum(feature_sum: np.ndarray, count: int) -> float:
    sx, sy, sx2, sy2, sxy = (float(value) for value in feature_sum)
    qx = sx2 - sx * sx / count
    qy = sy2 - sy * sy / count
    qxy = sxy - sx * sy / count
    if qx <= 1e-12 or qy <= 1e-12:
        return math.nan
    return float(np.clip(qxy / math.sqrt(qx * qy), -1.0, 1.0))


def projected_geometry_study(seed: int, quick: bool) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    records = []
    n_values = (8,) if quick else (8, 10, 12, 14)
    replicates = 1 if quick else 4
    for n in n_values:
        for replicate in range(replicates):
            points = make_relaxation_dataset(n, 0.5, "full", rng)
            features = moment_features(points)
            total = features.sum(axis=0)
            for q in range(1, min(4, n - 3) + 1):
                subsets = list(itertools.combinations(range(n), q))
                removed = np.asarray([features[list(subset)].sum(axis=0) for subset in subsets])
                centered = removed - removed.mean(axis=0)
                _, singular, right = np.linalg.svd(centered, full_matrices=False)
                tolerance = max(centered.shape) * np.finfo(float).eps * singular[0]
                rank = int(np.sum(singular > tolerance))
                projected = centered @ right[:rank].T
                if rank == 1:
                    vertex_indices = {
                        int(np.argmin(projected[:, 0])),
                        int(np.argmax(projected[:, 0])),
                    }
                    facet_count = 2
                else:
                    hull = ConvexHull(projected, qhull_options="QJ")
                    vertex_indices = set(int(index) for index in hull.vertices)
                    facet_count = int(len(hull.simplices))
                values = np.asarray(
                    [pcc_from_feature_sum(total - row, n - q) for row in removed]
                )
                defined = np.isfinite(values)
                low_index = int(np.nanargmin(values))
                high_index = int(np.nanargmax(values))
                records.append(
                    {
                        "n": n,
                        "q": q,
                        "replicate": replicate,
                        "subset_states": len(subsets),
                        "affine_rank": rank,
                        "vertices": len(vertex_indices),
                        "facets": facet_count,
                        "vertex_fraction": len(vertex_indices) / len(subsets),
                        "defined_fraction": float(np.mean(defined)),
                        "minimum_is_vertex": low_index in vertex_indices,
                        "maximum_is_vertex": high_index in vertex_indices,
                    }
                )
    return records


def degeneracy_study() -> list[dict[str, object]]:
    designs = {
        "two-point-duplicates": np.asarray([[-1.0, -1.0]] * 5 + [[1.0, 1.0]] * 5),
        "antidiagonal-duplicates": np.asarray([[-1.0, 1.0]] * 5 + [[1.0, -1.0]] * 5),
        "near-zero-x-variance": np.column_stack(
            [1e-9 * np.arange(10), np.linspace(-1.0, 1.0, 10)]
        ),
        "categorical-grid": np.asarray(
            [(-1.0, -1.0), (-1.0, 1.0), (1.0, -1.0), (1.0, 1.0)] * 3
        ),
        "one-outlier": np.asarray([[0.0, 0.0]] * 9 + [[1.0, -1.0]]),
    }
    output = []
    for name, points in designs.items():
        base_r = weighted_pcc(points)
        for q in (1, 2):
            values = []
            for subset in itertools.combinations(range(len(points)), q):
                keep = np.ones(len(points), dtype=bool)
                keep[list(subset)] = False
                values.append(weighted_pcc(points[keep]))
            defined = np.asarray([math.isfinite(value) for value in values])
            output.append(
                {
                    "design": name,
                    "q": q,
                    "base_r": float(base_r) if math.isfinite(base_r) else None,
                    "subsets": len(values),
                    "defined_fraction": float(np.mean(defined)),
                    "undefined_subsets": int(np.sum(~defined)),
                    "minimum_defined": float(np.nanmin(values)) if np.any(defined) else None,
                    "maximum_defined": float(np.nanmax(values)) if np.any(defined) else None,
                }
            )
    return output


def replacement_worker(spec: tuple[int, float, int, int]) -> dict[str, object]:
    # Keep the heavier end-to-end experiment imports out of postprocessing.
    from full_replacement_validation import make_pcc_dataset, pcc_component_endpoint

    n, target, replicate, seed = spec
    rng = np.random.default_rng(seed)
    points = make_pcc_dataset(n, target, rng)
    rows = []
    maximum_q = 3 if n <= 8 else 2
    for q in range(1, maximum_q + 1):
        started = time.perf_counter()
        deletion_low = pcc_component_endpoint(points, q, "deletion", 1, rng)
        deletion_high = pcc_component_endpoint(points, q, "deletion", -1, rng)
        replacement_low = pcc_component_endpoint(points, q, "replacement", 1, rng)
        replacement_high = pcc_component_endpoint(points, q, "replacement", -1, rng)
        elapsed = time.perf_counter() - started
        cross_checks = []
        for direction, endpoint in ((1, replacement_low), (-1, replacement_high)):
            released = unrestricted_release_polish(
                np.asarray(endpoint["retained"]),
                np.asarray(endpoint["support"]),
                tuple(endpoint["multiplicities"]),
                direction,
                rng,
            )
            cross_checks.append(abs(float(endpoint["value"]) - float(released["value"])))
        rows.append(
            {
                "q": q,
                "subset_count": math.comb(n, q),
                "deletion_low": deletion_low["value"],
                "deletion_high": deletion_high["value"],
                "replacement_low": replacement_low["value"],
                "replacement_high": replacement_high["value"],
                "low_support_size": replacement_low["support_size"],
                "high_support_size": replacement_high["support_size"],
                "maximum_release_polish_gap": max(cross_checks),
                "seconds": elapsed,
            }
        )
    return {
        "dataset_id": f"n{n}-r{target:.2f}-{replicate}",
        "n": n,
        "target": target,
        "replicate": replicate,
        "base_r": weighted_pcc(points),
        "rows": rows,
    }


def run_parallel(function, specs: list[tuple], workers: int) -> list[dict[str, object]]:
    if workers <= 1:
        return [function(spec) for spec in specs]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(function, specs))


def relaxation_endpoints(
    datasets: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Flatten lower/upper endpoint diagnostics with their design strata."""
    endpoints = []
    for dataset in datasets:
        for row in dataset["rows"]:
            for endpoint in ("low", "high"):
                endpoints.append(
                    {
                        "n": int(dataset["n"]),
                        "geometry": str(dataset["geometry"]),
                        "q": int(row["q"]),
                        "endpoint": endpoint,
                        "gap": float(row[f"{endpoint}_gap"]),
                        "tight": bool(row[f"{endpoint}_tight"]),
                        "integral": bool(row[f"{endpoint}_integral"]),
                        "boundary_degenerate": bool(
                            row[f"{endpoint}_integrality"]["boundary_degenerate"]
                        ),
                        "fractional_count": int(row[f"{endpoint}_fractional_count"]),
                    }
                )
    return endpoints


def summarize_endpoint_group(
    endpoints: list[dict[str, object]],
) -> dict[str, object]:
    gaps = np.asarray([row["gap"] for row in endpoints], dtype=float)
    nondegenerate = [row for row in endpoints if not row["boundary_degenerate"]]
    return {
        "endpoints": len(endpoints),
        "tight_fraction": float(np.mean([row["tight"] for row in endpoints])),
        "integral_fraction": float(np.mean([row["integral"] for row in endpoints])),
        "boundary_degenerate_count": int(
            sum(row["boundary_degenerate"] for row in endpoints)
        ),
        "maximum_gap": float(np.max(gaps)),
        "maximum_nondegenerate_gap": float(
            max((row["gap"] for row in nondegenerate), default=0.0)
        ),
        "p95_gap": float(np.quantile(gaps, 0.95)),
    }


def stratify_relaxation(
    endpoints: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Report tightness by geometry, sample size, and deletion radius."""
    rows = []
    for field in ("geometry", "n", "q"):
        values = sorted({row[field] for row in endpoints}, key=str)
        for value in values:
            group = [row for row in endpoints if row[field] == value]
            rows.append(
                {
                    "stratifier": field,
                    "value": value,
                    **summarize_endpoint_group(group),
                }
            )
    return rows


def summarize_relaxation(datasets: list[dict[str, object]]) -> dict[str, object]:
    endpoints = relaxation_endpoints(datasets)
    aggregate = summarize_endpoint_group(endpoints)
    return {
        "datasets": len(datasets),
        "radius_cases": sum(len(dataset["rows"]) for dataset in datasets),
        **aggregate,
        "boundary_degenerate_fraction": float(
            np.mean([row["boundary_degenerate"] for row in endpoints])
        ),
        "maximum_fractional_coordinates": int(
            max(row["fractional_count"] for row in endpoints)
        ),
        "stratified": stratify_relaxation(endpoints),
    }


def plot_results(results: dict[str, object], output: Path) -> None:
    datasets = results["relaxation"]["datasets"]
    endpoint_rows = []
    for dataset in datasets:
        for row in dataset["rows"]:
            for endpoint in ("low", "high"):
                endpoint_rows.append(
                    {
                        "q": row["q"],
                        "tight": row[f"{endpoint}_tight"],
                        "integral": row[f"{endpoint}_integral"],
                        "gap": row[f"{endpoint}_gap"],
                    }
                )

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.4))
    q_values = sorted({int(row["q"]) for row in endpoint_rows})
    integral_tight = []
    fractional_tight = []
    loose = []
    for q in q_values:
        group = [row for row in endpoint_rows if row["q"] == q]
        integral_tight.append(np.mean([row["tight"] and row["integral"] for row in group]))
        fractional_tight.append(np.mean([row["tight"] and not row["integral"] for row in group]))
        loose.append(np.mean([not row["tight"] for row in group]))
    axes[0, 0].bar(q_values, integral_tight, color="#315f97", label="integral, tight")
    axes[0, 0].bar(q_values, fractional_tight, bottom=integral_tight, color="#8fb8de", label="fractional, tight")
    axes[0, 0].bar(q_values, loose, bottom=np.asarray(integral_tight) + np.asarray(fractional_tight), color="#d95f02", label="loose")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].set_xlabel("deletion radius q")
    axes[0, 0].set_ylabel("fraction of endpoints")
    axes[0, 0].set_title("(a) Relaxation status")
    axes[0, 0].legend(fontsize=8)

    sweep = results["relaxation"]["threshold_sweep"]
    axes[0, 1].plot([row["threshold"] for row in sweep], [row["dti_agreement_fraction"] for row in sweep], color="#1b9e77", label="decision-radius agreement")
    axes[0, 1].plot([row["threshold"] for row in sweep], [row["relaxed_only_crossing_fraction"] for row in sweep], color="#d95f02", label="relaxed-only crossing")
    axes[0, 1].set_ylim(-0.01, 1.01)
    axes[0, 1].set_xlabel("decision threshold")
    axes[0, 1].set_ylabel("fraction")
    axes[0, 1].set_title("(b) Threshold sweep")
    axes[0, 1].legend(fontsize=8)

    geometry = results["projected_geometry"]
    grouped = defaultdict(list)
    for row in geometry:
        grouped[int(row["q"])].append(row)
    gq = sorted(grouped)
    axes[1, 0].plot(gq, [np.mean([row["vertex_fraction"] for row in grouped[q]]) for q in gq], "o-", color="#315f97", label="state vertices")
    axes[1, 0].plot(gq, [np.mean([row["minimum_is_vertex"] and row["maximum_is_vertex"] for row in grouped[q]]) for q in gq], "s--", color="#d95f02", label="both PCC endpoints at vertices")
    axes[1, 0].set_ylim(-0.01, 1.01)
    axes[1, 0].set_xlabel("deletion radius q")
    axes[1, 0].set_ylabel("fraction")
    axes[1, 0].set_title("(c) Projected-hypersimplex geometry")
    axes[1, 0].legend(fontsize=8)

    replacement_rows = [row | {"n": dataset["n"]} for dataset in results["replacement"]["datasets"] for row in dataset["rows"]]
    for q, marker in ((1, "o"), (2, "s"), (3, "^")):
        group = [row for row in replacement_rows if row["q"] == q]
        if group:
            axes[1, 1].scatter([row["subset_count"] for row in group], [row["seconds"] for row in group], marker=marker, alpha=0.75, label=f"q={q}")
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_xlabel("removal subsets")
    axes[1, 1].set_ylabel("replacement endpoint seconds")
    axes[1, 1].set_title("(d) End-to-end PCC scaling")
    axes[1, 1].legend(fontsize=8)

    for axis in axes.ravel():
        axis.grid(alpha=0.2)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_specs(quick: bool) -> tuple[list[tuple], list[tuple]]:
    if quick:
        relaxation_specs = [(8, 0.5, "full", 0, SEED + 1)]
        replacement_specs = [(7, 0.5, 0, SEED + 2)]
        return relaxation_specs, replacement_specs
    relaxation_specs = []
    counter = 0
    for n in (8, 12, 16, 20, 24):
        for target in (0.20, 0.50, 0.80):
            for geometry in ("full", "one_decimal", "duplicates"):
                for replicate in range(3):
                    relaxation_specs.append((n, target, geometry, replicate, SEED + counter))
                    counter += 1
    replacement_specs = []
    for n in (7, 8, 9, 10):
        for target in (0.25, 0.50, 0.75):
            for replicate in range(2):
                replacement_specs.append((n, target, replicate, SEED + 10000 + len(replacement_specs)))
    return relaxation_specs, replacement_specs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/results/venue-suite/continuous"),
    )
    parser.add_argument("--workers", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--postprocess-only",
        action="store_true",
        help="recompute summaries and figures from the committed JSON",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.postprocess_only:
        result_path = args.output / "expanded_continuous_validation.json"
        results = json.loads(result_path.read_text())
        results["relaxation"]["summary"] = summarize_relaxation(
            results["relaxation"]["datasets"]
        )
        result_path.write_text(
            json.dumps(results, indent=2, default=json_default, allow_nan=False) + "\n"
        )
        plot_results(results, args.output / "expanded_continuous_validation")
        print(json.dumps({"postprocess_only": True, **results["relaxation"]["summary"]}, indent=2))
        return
    started = time.perf_counter()
    relaxation_specs, replacement_specs = build_specs(args.quick)
    relaxation_datasets = run_parallel(relaxation_worker, relaxation_specs, args.workers)
    replacement_datasets = run_parallel(replacement_worker, replacement_specs, args.workers)
    replacement_rows = [row for dataset in replacement_datasets for row in dataset["rows"]]
    results = {
        "schema_version": 1,
        "seed": SEED,
        "status": (
            "exhaustive subset references and projected-state enumeration; numerical KKT "
            "and continuous PCC replacement diagnostics, not certified global solves"
        ),
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
            "workers": args.workers,
        },
        "relaxation": {
            "summary": summarize_relaxation(relaxation_datasets),
            "threshold_sweep": threshold_sweep(relaxation_datasets),
            "datasets": relaxation_datasets,
        },
        "projected_geometry": projected_geometry_study(SEED + 20000, args.quick),
        "degeneracy": degeneracy_study(),
        "replacement": {
            "summary": {
                "datasets": len(replacement_datasets),
                "radius_cases": len(replacement_rows),
                "maximum_release_polish_gap": float(
                    max(row["maximum_release_polish_gap"] for row in replacement_rows)
                ),
                "maximum_support_size": int(
                    max(
                        max(row["low_support_size"], row["high_support_size"])
                        for row in replacement_rows
                    )
                ),
                "total_worker_seconds": float(sum(row["seconds"] for row in replacement_rows)),
            },
            "datasets": replacement_datasets,
        },
        "wall_seconds": time.perf_counter() - started,
    }
    result_path = args.output / "expanded_continuous_validation.json"
    result_path.write_text(
        json.dumps(results, indent=2, default=json_default, allow_nan=False) + "\n"
    )
    plot_results(results, args.output / "expanded_continuous_validation")
    print(
        json.dumps(
            {
                "wall_seconds": results["wall_seconds"],
                "relaxation": results["relaxation"]["summary"],
                "replacement": results["replacement"]["summary"],
                "projected_geometry_cases": len(results["projected_geometry"]),
                "degeneracy_cases": len(results["degeneracy"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
