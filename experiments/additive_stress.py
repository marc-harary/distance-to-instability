#!/usr/bin/env python3
"""Cross-domain and controlled stress tests for additive decision statistics.

The script has two roles.  First, it applies one exhaustive deletion engine to
binary contingency-table tests and to a one-sample t test.  Second, it uses
controlled 2x2 tables to compare exact adversarial radii with random deletion,
first-order approximations, and several private decision mechanisms.

Downloaded source data are cached under experiments/data-cache and are not
committed.  Only aggregate results and figures are written to results/.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import itertools
import json
import math
import os
import platform
import subprocess
import time
import urllib.parse
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from plot_style import METHOD_STYLES, apply_paper_style


SEED = 20261114
ALPHA = 0.05
ZCRIT = float(stats.norm.ppf(1 - ALPHA / 2))
apply_paper_style()
CRITEO_URL = (
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/"
    "criteo-research-uplift-v2.1.csv.gz"
)
CRITEO_SHA256 = "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc"
FRENCH_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "10_Industry_Portfolios_Daily_CSV.zip"
)
HMDA_URL = "https://ffiec.cfpb.gov/v2/data-browser-api/view/csv"
FACEBOOK_URL = "https://snap.stanford.edu/data/facebook_combined.txt.gz"


def download(url: str, path: Path, sha256: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"downloading {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "computing-distance-to-instability/1.0"})
        with urllib.request.urlopen(request, timeout=180) as response, path.open("wb") as out:
            while True:
                block = response.read(1024 * 1024)
                if not block:
                    break
                out.write(block)
    if sha256 is not None:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha256:
            raise ValueError(f"checksum mismatch for {path}: {digest}")


def download_with_curl(url: str, path: Path) -> None:
    """Follow data-API redirects that reject urllib's redirected request."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        return
    subprocess.run(
        ["curl", "-sS", "-L", "--fail", "--retry", "3", "-o", str(path), url],
        check=True,
    )


@lru_cache(maxsize=None)
def compositions4(q: int) -> np.ndarray:
    """All nonnegative four-part compositions of q."""
    rows = []
    for a in range(q + 1):
        for b in range(q - a + 1):
            for c in range(q - a - b + 1):
                rows.append((a, b, c, q - a - b - c))
    return np.asarray(rows, dtype=np.int64)


def table_statistics(tables: np.ndarray) -> dict[str, np.ndarray]:
    """Statistics for [control fail, control success, treated fail, treated success]."""
    x = np.asarray(tables, dtype=np.float64)
    a, b, c, d = np.moveaxis(x, -1, 0)
    n0 = a + b
    n1 = c + d
    n = n0 + n1
    with np.errstate(divide="ignore", invalid="ignore"):
        p0 = b / n0
        p1 = d / n1
        gap = p1 - p0
        pooled = (b + d) / n
        se = np.sqrt(pooled * (1 - pooled) * (1 / n0 + 1 / n1))
        z = gap / se
        risk_ratio = p1 / p0
        odds_ratio = (d * a) / (c * b)
    pvalue = 2 * stats.norm.sf(np.abs(z))
    valid = (n0 > 0) & (n1 > 0) & np.isfinite(z)
    return {
        "gap": gap,
        "risk_ratio": risk_ratio,
        "odds_ratio": odds_ratio,
        "z": z,
        "pvalue": pvalue,
        "decision": pvalue <= ALPHA,
        "valid": valid,
    }


def table_profile(counts: np.ndarray, max_q: int) -> dict:
    counts = np.asarray(counts, dtype=np.int64)
    base = table_statistics(counts[None, :])
    base_decision = bool(base["decision"][0])
    result = []
    dti = None
    first_witness = None
    for q in range(max_q + 1):
        removals = compositions4(q)
        feasible = np.all(removals <= counts[None, :], axis=1)
        removals = removals[feasible]
        retained = counts[None, :] - removals
        values = table_statistics(retained)
        valid = values["valid"]
        if not np.any(valid):
            continue
        decisions = values["decision"][valid]
        z = values["z"][valid]
        gap = values["gap"][valid]
        rv = removals[valid]
        flips = decisions != base_decision
        total_subsets = math.comb(int(counts.sum()), q)
        flip_subsets = 0
        if np.any(flips):
            for removal in rv[flips]:
                ways = 1
                for cap, take in zip(counts, removal):
                    ways *= math.comb(int(cap), int(take))
                flip_subsets += ways
            if dti is None:
                dti = q
                first_witness = rv[np.flatnonzero(flips)[0]].tolist()
        result.append(
            {
                "q": q,
                "min_z": float(np.min(z)),
                "max_z": float(np.max(z)),
                "min_gap": float(np.min(gap)),
                "max_gap": float(np.max(gap)),
                "states": int(len(z)),
                "flip_fraction": float(flip_subsets / total_subsets),
            }
        )
    return {
        "counts": counts.tolist(),
        "n": int(counts.sum()),
        "gap": float(base["gap"][0]),
        "risk_ratio": float(base["risk_ratio"][0]),
        "odds_ratio": float(base["odds_ratio"][0]),
        "z": float(base["z"][0]),
        "pvalue": float(base["pvalue"][0]),
        "decision": base_decision,
        "dti": dti,
        "dti_censored_at": None if dti is not None else max_q,
        "first_witness": first_witness,
        "profile": result,
    }


def table_dti(counts: np.ndarray, max_q: int) -> int | None:
    counts = np.asarray(counts, dtype=np.int64)
    base = bool(table_statistics(counts[None, :])["decision"][0])
    for q in range(1, max_q + 1):
        removals = compositions4(q)
        retained = counts[None, :] - removals
        feasible = np.all(retained >= 0, axis=1)
        values = table_statistics(retained[feasible])
        if np.any(values["valid"] & (values["decision"] != base)):
            return q
    return None


def counts_from_binary(treatment: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    return np.asarray(
        [
            np.sum((treatment == 0) & (outcome == 0)),
            np.sum((treatment == 0) & (outcome == 1)),
            np.sum((treatment == 1) & (outcome == 0)),
            np.sum((treatment == 1) & (outcome == 1)),
        ],
        dtype=np.int64,
    )


def priority_sample_criteo(path: Path, size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    best_keys = np.empty(0, dtype=np.float64)
    best_rows = np.empty((0, 2), dtype=np.int8)
    full_counts = np.zeros(4, dtype=np.int64)
    for chunk in pd.read_csv(
        path,
        compression="gzip",
        usecols=["treatment", "visit"],
        chunksize=1_000_000,
    ):
        t = chunk["treatment"].to_numpy(dtype=np.int8)
        y = chunk["visit"].to_numpy(dtype=np.int8)
        full_counts += counts_from_binary(t, y)
        keys = rng.random(len(chunk))
        keep = min(size, len(keys))
        idx = np.argpartition(keys, keep - 1)[:keep]
        candidate_keys = np.concatenate([best_keys, keys[idx]])
        candidate_rows = np.concatenate([best_rows, np.column_stack([t[idx], y[idx]])])
        keep = min(size, len(candidate_keys))
        idx2 = np.argpartition(candidate_keys, keep - 1)[:keep]
        best_keys = candidate_keys[idx2]
        best_rows = candidate_rows[idx2]
    return full_counts, best_rows


def criteo_experiment(cache: Path, seed: int) -> dict:
    path = cache / "criteo-research-uplift-v2.1.csv.gz"
    download(CRITEO_URL, path, CRITEO_SHA256)
    started = time.perf_counter()
    full_counts, pool = priority_sample_criteo(path, 60_000, seed)
    rng = np.random.default_rng(seed + 1)
    canonical_idx = rng.choice(len(pool), size=4096, replace=False)
    canonical_counts = counts_from_binary(pool[canonical_idx, 0], pool[canonical_idx, 1])
    canonical = table_profile(canonical_counts, 30)
    replications = []
    for rep in range(20):
        idx = rng.choice(len(pool), size=4096, replace=False)
        counts = counts_from_binary(pool[idx, 0], pool[idx, 1])
        values = table_statistics(counts[None, :])
        replications.append(
            {
                "replicate": rep,
                "counts": counts.tolist(),
                "pvalue": float(values["pvalue"][0]),
                "decision": bool(values["decision"][0]),
                "dti": table_dti(counts, 30),
            }
        )
    full_values = table_statistics(full_counts[None, :])
    return {
        "source": CRITEO_URL,
        "sha256": CRITEO_SHA256,
        "outcome": "visit",
        "full_counts": full_counts.tolist(),
        "full_n": int(full_counts.sum()),
        "full_gap": float(full_values["gap"][0]),
        "full_pvalue": float(full_values["pvalue"][0]),
        "sample_design": "uniform priority sample, then seeded n=4096 subsamples",
        "canonical": canonical,
        "replications": replications,
        "seconds": time.perf_counter() - started,
    }


def hmda_experiment(cache: Path, seed: int) -> dict:
    query = urllib.parse.urlencode(
        {
            "counties": "17019",
            "years": "2023",
            "actions_taken": "1,2,3",
            "races": "White,Black or African American",
        }
    )
    url = f"{HMDA_URL}?{query}"
    path = cache / "hmda_champaign_2023.csv"
    download_with_curl(url, path)
    frame = pd.read_csv(path, low_memory=False)
    frame = frame[
        frame["derived_race"].isin(["White", "Black or African American"])
        & frame["action_taken"].isin([1, 2, 3])
    ].copy()
    treatment = (frame["derived_race"] == "Black or African American").to_numpy(np.int8)
    outcome = frame["action_taken"].isin([1, 2]).to_numpy(np.int8)
    full_counts = counts_from_binary(treatment, outcome)
    full_profile = table_profile(full_counts, 60)
    rng = np.random.default_rng(seed + 2)
    reps = []
    sample_n = min(512, len(frame))
    for rep in range(20):
        idx = rng.choice(len(frame), size=sample_n, replace=False)
        counts = counts_from_binary(treatment[idx], outcome[idx])
        values = table_statistics(counts[None, :])
        reps.append(
            {
                "replicate": rep,
                "counts": counts.tolist(),
                "pvalue": float(values["pvalue"][0]),
                "decision": bool(values["decision"][0]),
                "dti": table_dti(counts, 30),
            }
        )
    return {
        "source": url,
        "scope": "2023 Champaign County, Illinois; White and Black applicants; approved or denied",
        "interpretation_warning": "descriptive audit, not a causal discrimination estimate",
        "canonical": full_profile,
        "replications": reps,
    }


def parse_french_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        name = next(name for name in archive.namelist() if name.lower().endswith(".csv"))
        text = archive.read(name).decode("latin-1")
    lines = text.splitlines()
    header_index = next(i for i, line in enumerate(lines) if "NoDur" in line and "HiTec" in line)
    header = lines[header_index].lstrip(",").split(",")
    rows = []
    for line in lines[header_index + 1 :]:
        parts = [part.strip() for part in line.split(",")]
        if not parts or len(parts[0]) != 8 or not parts[0].isdigit():
            break
        rows.append(parts)
    frame = pd.DataFrame(rows, columns=["date", *header])
    frame["date"] = pd.to_datetime(frame["date"], format="%Y%m%d")
    for column in header:
        frame[column] = pd.to_numeric(frame[column], errors="coerce") / 100.0
    return frame


@lru_cache(maxsize=None)
def combination_matrix(n: int, q: int) -> np.ndarray:
    if q == 0:
        return np.empty((1, 0), dtype=np.int16)
    return np.asarray(list(itertools.combinations(range(n), q)), dtype=np.int16)


def t_profile(values: np.ndarray, max_q: int) -> dict:
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    total = float(values.sum())
    total2 = float(np.square(values).sum())
    base_t = float(stats.ttest_1samp(values, 0).statistic)
    base_p = float(2 * stats.t.sf(abs(base_t), n - 1))
    base_decision = base_p <= ALPHA
    profile = []
    dti = None
    witness = None
    for q in range(max_q + 1):
        combos = combination_matrix(n, q)
        if q == 0:
            removed = np.zeros(1)
            removed2 = np.zeros(1)
        else:
            removed = values[combos].sum(axis=1)
            removed2 = np.square(values[combos]).sum(axis=1)
        nr = n - q
        sums = total - removed
        sums2 = total2 - removed2
        means = sums / nr
        var = (sums2 - sums * sums / nr) / (nr - 1)
        tvals = means / np.sqrt(var / nr)
        pvals = 2 * stats.t.sf(np.abs(tvals), nr - 1)
        flips = (pvals <= ALPHA) != base_decision
        if dti is None and np.any(flips):
            dti = q
            witness = combos[np.flatnonzero(flips)[0]].astype(int).tolist()
        profile.append(
            {
                "q": q,
                "min_t": float(np.nanmin(tvals)),
                "max_t": float(np.nanmax(tvals)),
                "critical": float(stats.t.ppf(1 - ALPHA / 2, nr - 1)),
                "flip_fraction": float(np.mean(flips)),
                "subsets": int(len(tvals)),
            }
        )
    leave_one = np.asarray([row["min_t"] for row in profile if row["q"] == 1])
    del leave_one
    return {
        "n": n,
        "mean": float(np.mean(values)),
        "t": base_t,
        "pvalue": base_p,
        "decision": base_decision,
        "dti": dti,
        "dti_censored_at": None if dti is not None else max_q,
        "first_witness": witness,
        "profile": profile,
    }


def finance_experiment(cache: Path, seed: int) -> dict:
    path = cache / "10_Industry_Portfolios_Daily_CSV.zip"
    download(FRENCH_URL, path)
    frame = parse_french_zip(path)
    frame = frame[(frame["date"] >= "2015-01-01") & (frame["date"] <= "2024-12-31")]
    industries = [column for column in frame.columns if column != "date"]
    rng = np.random.default_rng(seed + 3)
    canonical_idx = np.sort(rng.choice(len(frame), size=64, replace=False))
    profiles = {}
    for industry in industries:
        profiles[industry] = t_profile(frame.iloc[canonical_idx][industry].to_numpy(), 4)
    selected = min(
        industries,
        key=lambda name: abs(abs(profiles[name]["t"]) - stats.t.ppf(1 - ALPHA / 2, 63)),
    )
    replications = []
    for rep in range(20):
        idx = np.sort(rng.choice(len(frame), size=32, replace=False))
        for industry in industries:
            profile = t_profile(frame.iloc[idx][industry].to_numpy(), 4)
            replications.append(
                {
                    "replicate": rep,
                    "industry": industry,
                    "t": profile["t"],
                    "pvalue": profile["pvalue"],
                    "decision": profile["decision"],
                    "dti": profile["dti"],
                }
            )
    return {
        "source": FRENCH_URL,
        "window": "2015-01-01 through 2024-12-31",
        "test": "two-sided one-sample t test of zero mean daily return",
        "canonical_sample": "seeded uniform sample of 64 common trading days",
        "selected_industry": selected,
        "profiles": profiles,
        "replications": replications,
    }


def graph_obstruction(cache: Path, seed: int) -> dict:
    path = cache / "facebook_combined.txt.gz"
    download(FACEBOOK_URL, path)
    edges = []
    adjacency: dict[int, set[int]] = {}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            u, v = map(int, line.split())
            if u > v:
                u, v = v, u
            edges.append((u, v))
            adjacency.setdefault(u, set()).add(v)
            adjacency.setdefault(v, set()).add(u)
    triangle_counts = np.asarray([len(adjacency[u] & adjacency[v]) for u, v in edges])
    incident: dict[int, list[int]] = {u: [] for u in adjacency}
    for index, (u, v) in enumerate(edges):
        incident[u].append(index)
        incident[v].append(index)
    rng = np.random.default_rng(seed + 4)

    def loss_for(selected: list[int]) -> tuple[int, int]:
        destroyed = set()
        additive = 0
        for index in selected:
            u, v = edges[index]
            common = adjacency[u] & adjacency[v]
            additive += len(common)
            for w in common:
                destroyed.add(tuple(sorted((u, v, w))))
        return additive, len(destroyed)

    rows = []
    order = np.argsort(-triangle_counts)
    for k in [1, 2, 4, 8, 16, 32]:
        random_ratios = []
        for _ in range(100):
            selected = rng.choice(len(edges), size=k, replace=False).tolist()
            additive, exact = loss_for(selected)
            if exact:
                random_ratios.append(additive / exact)
        top_additive, top_exact = loss_for(order[:k].tolist())
        best_ego = (1.0, None, 0, 0)
        for node, candidates in incident.items():
            if len(candidates) < k:
                continue
            selected = sorted(candidates, key=lambda i: triangle_counts[i], reverse=True)[:k]
            ego_additive, ego_exact = loss_for(selected)
            if ego_exact and ego_additive / ego_exact > best_ego[0]:
                best_ego = (ego_additive / ego_exact, node, ego_additive, ego_exact)
        rows.append(
            {
                "k": k,
                "random_median_overcount": float(np.median(random_ratios)),
                "random_max_overcount": float(np.max(random_ratios)),
                "top_edge_overcount": float(top_additive / top_exact),
                "top_additive_prediction": int(top_additive),
                "top_exact_triangles_destroyed": int(top_exact),
                "dense_ego_overcount": float(best_ego[0]),
                "dense_ego_node": best_ego[1],
                "dense_ego_additive_prediction": int(best_ego[2]),
                "dense_ego_exact_triangles_destroyed": int(best_ego[3]),
            }
        )
    return {
        "source": FACEBOOK_URL,
        "nodes": len(adjacency),
        "edges": len(edges),
        "point": "triangle loss is not additive over simultaneously deleted edges",
        "rows": rows,
    }


def laplace_cdf(x: float, scale: float) -> float:
    if x < 0:
        return 0.5 * math.exp(x / scale)
    return 1 - 0.5 * math.exp(-x / scale)


def optimal_selective_probability(rho: int, epsilon: float, delta: float) -> float:
    """Exact pointwise frontier from the paper's DTI recurrence."""
    probability = delta
    multiplier = math.exp(epsilon)
    for _ in range(1, rho):
        probability = min(
            1.0,
            multiplier * probability + delta,
            1 - (1 - probability - delta) / multiplier,
        )
    return probability


def mechanism_metrics(pvalue: float, decision: bool, rho: int, epsilon: float, delta: float) -> dict:
    rr_correct = math.exp(epsilon) / (1 + math.exp(epsilon))
    inverse_correct = 1 / (1 + math.exp(-epsilon * rho / 2))
    margin = ALPHA - pvalue
    if decision:
        pvalue_laplace_correct = laplace_cdf(margin, 1 / epsilon)
    else:
        pvalue_laplace_correct = 1 - laplace_cdf(margin, 1 / epsilon)
    # Test A=rho-1, the distance to an endpoint with nonzero local sensitivity.
    # Releasing when A+Lap(1/eps)>log(1/(2 delta))/eps makes the pass
    # probability at A=0 equal to delta.
    threshold = 1 + math.log(1 / (2 * delta)) / epsilon
    ptr_release = 1 - laplace_cdf(threshold - rho, 1 / epsilon)
    group_delta = delta * math.expm1(epsilon * rho) / math.expm1(epsilon)
    beta = epsilon / (2 * math.log(2 / delta))
    smooth_sensitivity = math.exp(-beta * max(0, rho - 1))
    return {
        "epsilon": epsilon,
        "delta": delta,
        "rr_correct": rr_correct,
        "pvalue_laplace_correct": pvalue_laplace_correct,
        "inverse_correct": inverse_correct,
        "ptr_correct_release": ptr_release,
        "ptr_abstain": 1 - ptr_release,
        "optimal_selective_release": optimal_selective_probability(rho, epsilon, delta),
        "selective_release_upper_bound": min(1.0, group_delta),
        "binary_smooth_sensitivity": smooth_sensitivity,
    }


def controlled_stress(seed: int) -> dict:
    rng = np.random.default_rng(seed + 5)
    scenarios = []
    # These are exact integer tables, not draws, so n and effect can be varied independently.
    for n in [64, 128, 256, 512]:
        for effect in [0.0, 0.04, 0.08, 0.12, 0.16]:
            n0 = n // 2
            n1 = n - n0
            p0 = 0.20
            p1 = p0 + effect
            b = int(round(n0 * p0))
            d = int(round(n1 * p1))
            counts = np.asarray([n0 - b, b, n1 - d, d])
            values = table_statistics(counts[None, :])
            rho = table_dti(counts, 40)
            scenarios.append(
                {
                    "n": n,
                    "effect": effect,
                    "counts": counts.tolist(),
                    "pvalue": float(values["pvalue"][0]),
                    "decision": bool(values["decision"][0]),
                    "dti": rho,
                }
            )

    simulations = []
    for n in [64, 128, 256, 512]:
        for effect in [0.0, 0.08, 0.16]:
            for replicate in range(200):
                n0 = n // 2
                n1 = n - n0
                b = int(rng.binomial(n0, 0.20))
                d = int(rng.binomial(n1, 0.20 + effect))
                counts = np.asarray([n0 - b, b, n1 - d, d])
                values = table_statistics(counts[None, :])
                rho = table_dti(counts, 30)
                simulations.append(
                    {
                        "n": n,
                        "effect": effect,
                        "replicate": replicate,
                        "pvalue": float(values["pvalue"][0]),
                        "decision": bool(values["decision"][0]),
                        "dti": rho,
                    }
                )

    mechanism_grid = []
    for rho in range(1, 31):
        for epsilon in [0.25, 0.5, 1.0, 2.0, 4.0]:
            row = mechanism_metrics(0.01, True, rho, epsilon, 1e-6)
            mechanism_grid.append({"rho": rho, **row})
    return {
        "integer_scenarios": scenarios,
        "binomial_simulations": simulations,
        "mechanism_grid": mechanism_grid,
    }


def linearization_error(profile: dict, low: str, high: str, base: float) -> dict:
    rows = profile["profile"]
    one = next(row for row in rows if row["q"] == 1)
    errors = []
    for row in rows:
        q = row["q"]
        predicted_low = base + q * (one[low] - base)
        predicted_high = base + q * (one[high] - base)
        errors.append(max(abs(predicted_low - row[low]), abs(predicted_high - row[high])))
    return {
        "max_endpoint_error": float(max(errors)),
        "errors_by_q": [float(value) for value in errors],
    }


def method_comparisons(results: dict) -> dict:
    finance = results["finance"]
    examples = {
        "Criteo": results["criteo"]["canonical"],
        "HMDA": results["hmda"]["canonical"],
        "Finance": finance["profiles"][finance["selected_industry"]],
    }
    output = {}
    for label, profile in examples.items():
        rho = profile["dti"]
        if rho is None:
            continue
        flip_row = next(row for row in profile["profile"] if row["q"] == rho)
        flip_probability = flip_row["flip_fraction"]
        if flip_probability <= 0:
            trials95 = None
        elif flip_probability >= 1:
            trials95 = 1
        else:
            trials95 = math.ceil(math.log(0.05) / math.log1p(-flip_probability))
        stat_low, stat_high, base = (
            ("min_t", "max_t", profile["t"])
            if label == "Finance"
            else ("min_z", "max_z", profile["z"])
        )
        rows = []
        for epsilon in np.linspace(0.1, 4.0, 40):
            rows.append(
                mechanism_metrics(
                    profile["pvalue"],
                    profile["decision"],
                    rho,
                    float(epsilon),
                    1e-6,
                )
            )
        output[label] = {
            "rho": rho,
            "pvalue": profile["pvalue"],
            "decision": profile["decision"],
            "adversarial_flip_fraction_at_rho": flip_probability,
            "uniform_random_trials_for_95pct_detection": trials95,
            "first_order": linearization_error(profile, stat_low, stat_high, base),
            "privacy_grid": rows,
        }
    return output


def profile_arrays(profile: dict, low: str, high: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rows = profile["profile"]
    return (
        np.asarray([row["q"] for row in rows]),
        np.asarray([row[low] for row in rows]),
        np.asarray([row[high] for row in rows]),
    )


def plot_cross_domain(results: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.45))
    panels = [
        (axes[0], results["criteo"]["canonical"], "Criteo visit lift", "min_z", "max_z"),
        (axes[1], results["hmda"]["canonical"], "HMDA approval gap", "min_z", "max_z"),
    ]
    for ax, profile, title, low, high in panels:
        q, lo, hi = profile_arrays(profile, low, high)
        ax.fill_between(q, lo, hi, color="#9eb6d8", alpha=0.55)
        ax.plot(q, lo, "o-", color="#315f97", ms=3)
        ax.plot(q, hi, "o-", color="#315f97", ms=3)
        ax.axhline(ZCRIT, color="#d95f02", ls="--")
        ax.axhline(-ZCRIT, color="#d95f02", ls="--")
        if profile["dti"] is not None:
            ax.axvline(profile["dti"], color="#1b9e77", ls=":")
        ax.set_title(title)
        ax.set_xlabel("records deleted, q")
        ax.set_ylabel("two-proportion z")
        ax.grid(alpha=0.2)

    finance = results["finance"]
    selected = finance["selected_industry"]
    profile = finance["profiles"][selected]
    q, lo, hi = profile_arrays(profile, "min_t", "max_t")
    critical = np.asarray([row["critical"] for row in profile["profile"]])
    axes[2].fill_between(q, lo, hi, color="#cab2d6", alpha=0.6)
    axes[2].plot(q, lo, "o-", color="#6a51a3", ms=3)
    axes[2].plot(q, hi, "o-", color="#6a51a3", ms=3)
    axes[2].plot(q, critical, "--", color="#d95f02")
    axes[2].plot(q, -critical, "--", color="#d95f02")
    if profile["dti"] is not None:
        axes[2].axvline(profile["dti"], color="#1b9e77", ls=":")
    axes[2].set_title(f"Industry-return t test ({selected})")
    axes[2].set_xlabel("trading days deleted, q")
    axes[2].set_ylabel("one-sample t statistic")
    axes[2].grid(alpha=0.2)
    fig.suptitle(
        "Exhaustively enumerated deletion decision regions beyond Pearson correlation",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_stress(results: dict, output: Path) -> None:
    stress = results["stress"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))

    scenario = pd.DataFrame(stress["integer_scenarios"])
    pivot = scenario.pivot(index="n", columns="effect", values="dti")
    image = axes[0, 0].imshow(pivot.to_numpy(), aspect="auto", cmap="viridis_r")
    axes[0, 0].set_xticks(range(len(pivot.columns)), [f"{x:.2f}" for x in pivot.columns])
    axes[0, 0].set_yticks(range(len(pivot.index)), pivot.index)
    axes[0, 0].set_xlabel("risk-difference signal")
    axes[0, 0].set_ylabel("sample size, n")
    axes[0, 0].set_title("Deletion reversal radius")
    fig.colorbar(image, ax=axes[0, 0], fraction=0.046)

    grid = pd.DataFrame(stress["mechanism_grid"])
    chosen = grid[grid["epsilon"] == 1.0]
    axes[0, 1].plot(
        chosen["rho"],
        chosen["rr_correct"],
        label="randomized response",
        **METHOD_STYLES["randomized_response"],
    )
    axes[0, 1].plot(
        chosen["rho"],
        chosen["inverse_correct"],
        label="inverse sensitivity",
        **METHOD_STYLES["inverse_sensitivity"],
    )
    axes[0, 1].plot(
        chosen["rho"],
        chosen["ptr_correct_release"],
        label="Laplace-style schedule",
        **METHOD_STYLES["laplace_schedule"],
    )
    axes[0, 1].plot(
        chosen["rho"],
        chosen["optimal_selective_release"],
        label="pointwise radial schedule",
        **METHOD_STYLES["pointwise_schedule"],
    )
    axes[0, 1].set_ylim(-0.02, 1.02)
    axes[0, 1].set_xlabel("supplied deletion radius, ρ")
    axes[0, 1].set_ylabel("probability")
    axes[0, 1].set_title(r"Release schedules ($\varepsilon=1,\delta=10^{-6}$)")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.2)

    simulations = pd.DataFrame(stress["binomial_simulations"])
    grouped = simulations.groupby(["n", "effect"])["decision"].mean().reset_index()
    for effect, group in grouped.groupby("effect"):
        axes[1, 0].plot(group["n"], group["decision"], "o-", label=f"effect={effect:.2f}")
    axes[1, 0].axhline(ALPHA, color="black", ls=":", label="α=0.05")
    axes[1, 0].set_xlabel("sample size, n")
    axes[1, 0].set_ylabel("nonprivate rejection rate")
    axes[1, 0].set_title("Null calibration and power (200 draws/cell)")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.2)

    examples = [
        ("Criteo", results["criteo"]["canonical"]),
        ("HMDA", results["hmda"]["canonical"]),
    ]
    finance = results["finance"]
    examples.append(("Finance", finance["profiles"][finance["selected_industry"]]))
    labels, probs = [], []
    for label, profile in examples:
        rho = profile["dti"]
        if rho is None:
            continue
        row = next(item for item in profile["profile"] if item["q"] == rho)
        labels.append(label)
        probs.append(row["flip_fraction"])
    axes[1, 1].bar(labels, probs, color=["#1b9e77", "#d95f02", "#7570b3"][: len(labels)])
    axes[1, 1].set_yscale("log")
    axes[1, 1].set_ylabel("fraction of radius-ρ subsets that flip")
    axes[1, 1].set_title("Why random deletion misses the adversary")
    axes[1, 1].grid(axis="y", alpha=0.2)

    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_graph_obstruction(results: dict, output: Path) -> None:
    rows = pd.DataFrame(results["graph_obstruction"]["rows"])
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    ax.plot(rows["k"], rows["random_median_overcount"], "o-", label="random edge batches")
    ax.plot(rows["k"], rows["top_edge_overcount"], "s-", label="high-triangle edges")
    ax.plot(rows["k"], rows["dense_ego_overcount"], "^-", label="dense ego-star batches")
    ax.axhline(1, color="black", ls=":")
    ax.set_xscale("log", base=2)
    ax.set_xticks(rows["k"], rows["k"])
    ax.set_xlabel("edges deleted, k")
    ax.set_ylabel("sum of one-edge losses / exact triangle loss")
    ax.set_title("A real-network obstruction to naive additivity")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_method_comparison(results: dict, output: Path) -> None:
    comparisons = results["method_comparisons"]
    fig, axes = plt.subplots(1, len(comparisons), figsize=(12.2, 3.45), sharey=True)
    for ax, (label, comparison) in zip(axes, comparisons.items()):
        grid = pd.DataFrame(comparison["privacy_grid"])
        ax.plot(
            grid["epsilon"],
            grid["pvalue_laplace_correct"],
            label="Laplace p-value",
            **METHOD_STYLES["pvalue_laplace"],
        )
        ax.plot(
            grid["epsilon"],
            grid["rr_correct"],
            label="randomized response",
            **METHOD_STYLES["randomized_response"],
        )
        ax.plot(
            grid["epsilon"],
            grid["inverse_correct"],
            label="inverse sensitivity",
            **METHOD_STYLES["inverse_sensitivity"],
        )
        ax.plot(
            grid["epsilon"],
            grid["ptr_correct_release"],
            label="Laplace-style schedule",
            **METHOD_STYLES["laplace_schedule"],
        )
        ax.plot(
            grid["epsilon"],
            grid["optimal_selective_release"],
            label="pointwise radial schedule",
            **METHOD_STYLES["pointwise_schedule"],
        )
        ax.set_title(f"{label} (deletion radius={comparison['rho']})")
        ax.set_xlabel("schedule parameter, ε")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("scheduled correct-release probability")
    axes[-1].legend(fontsize=8, loc="lower right")
    fig.suptitle(r"Decision and release-schedule diagnostics ($\delta=10^{-6}$)", y=1.02)
    fig.tight_layout()
    fig.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache/cross-domain"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/additive-stress"))
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = {
        "seed": args.seed,
        "alpha": ALPHA,
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
        },
        "criteo": criteo_experiment(args.cache, args.seed),
        "hmda": hmda_experiment(args.cache, args.seed),
        "finance": finance_experiment(args.cache, args.seed),
        "graph_obstruction": graph_obstruction(args.cache, args.seed),
        "stress": controlled_stress(args.seed),
    }
    results["method_comparisons"] = method_comparisons(results)
    results["total_seconds"] = time.perf_counter() - started
    with (args.output / "additive_stress_results.json").open("w") as handle:
        json.dump(results, handle, indent=2, allow_nan=False)
    plot_cross_domain(results, args.output / "cross_domain_profiles")
    plot_stress(results, args.output / "controlled_stress")
    plot_graph_obstruction(results, args.output / "graph_obstruction")
    plot_method_comparison(results, args.output / "method_comparison")
    print(json.dumps({"total_seconds": results["total_seconds"]}, indent=2))


if __name__ == "__main__":
    main()
