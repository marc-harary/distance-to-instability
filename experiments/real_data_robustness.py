#!/usr/bin/env python3
"""Exhaustively enumerated deletion profiles on public real-world datasets."""

from __future__ import annotations

import argparse
import io
import json
import math
import platform
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deletion_profile import exact_deletion_profile, p_value
from plot_style import apply_paper_style


SEED = 20261114
ALPHA = 0.05
apply_paper_style()


@dataclass
class Dataset:
    key: str
    label: str
    x_label: str
    y_label: str
    x: np.ndarray
    y: np.ndarray
    source: str


def download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    request = urllib.request.Request(url, headers={"User-Agent": "distance-to-instability/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        destination.write_bytes(response.read())
    return destination


def finite_pair(frame: pd.DataFrame, x: str, y: str) -> tuple[np.ndarray, np.ndarray]:
    values = frame[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    return values[x].to_numpy(float), values[y].to_numpy(float)


def load_penguins(cache: Path) -> Dataset:
    path = download(
        "https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv",
        cache / "penguins.csv",
    )
    frame = pd.read_csv(path)
    x, y = finite_pair(frame, "flipper_length_mm", "body_mass_g")
    return Dataset(
        "penguins",
        "Palmer penguins",
        "flipper length (mm)",
        "body mass (g)",
        x,
        y,
        "Horst, Hill, and Gorman (2020), doi:10.5281/zenodo.3960218",
    )


def load_auto_mpg(cache: Path) -> Dataset:
    archive = download(
        "https://archive.ics.uci.edu/static/public/9/auto+mpg.zip",
        cache / "auto-mpg.zip",
    )
    with zipfile.ZipFile(archive) as bundle:
        raw = bundle.read("auto-mpg.data")
    rows = []
    for line in raw.decode("ascii").splitlines():
        fields = line.split()
        rows.append({"mpg": fields[0], "horsepower": fields[3]})
    frame = pd.DataFrame(rows).replace("?", np.nan)
    x, y = finite_pair(frame, "horsepower", "mpg")
    return Dataset(
        "auto_mpg",
        "Auto MPG",
        "horsepower",
        "miles per gallon",
        x,
        y,
        "Quinlan (1993), UCI Auto MPG, doi:10.24432/C5859H",
    )


def load_wine(cache: Path) -> Dataset:
    archive = download(
        "https://archive.ics.uci.edu/static/public/186/wine+quality.zip",
        cache / "wine-quality.zip",
    )
    with zipfile.ZipFile(archive) as bundle:
        raw = bundle.read("winequality-red.csv")
    frame = pd.read_csv(io.BytesIO(raw), sep=";")
    x, y = finite_pair(frame, "alcohol", "quality")
    return Dataset(
        "wine",
        "Wine quality",
        "alcohol (% vol.)",
        "quality score",
        x,
        y,
        "Cortez et al. (2009), UCI Wine Quality, doi:10.24432/C56S3T",
    )


def load_concrete_slump(cache: Path) -> Dataset:
    archive = download(
        "https://archive.ics.uci.edu/static/public/182/concrete+slump+test.zip",
        cache / "concrete-slump.zip",
    )
    with zipfile.ZipFile(archive) as bundle:
        raw = bundle.read("slump_test.data")
    frame = pd.read_csv(io.BytesIO(raw))
    x, y = finite_pair(frame, "Water", "SLUMP(cm)")
    return Dataset(
        "concrete_slump",
        "Concrete slump",
        "water (kg/m^3)",
        "slump (cm)",
        x,
        y,
        "Yeh (2007), UCI Concrete Slump Test, doi:10.24432/C5FG7D",
    )


def load_nhanes(cache: Path) -> Dataset:
    base = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles"
    body_path = download(f"{base}/BMX_J.XPT", cache / "BMX_J.XPT")
    bp_path = download(f"{base}/BPX_J.XPT", cache / "BPX_J.XPT")
    demo_path = download(f"{base}/DEMO_J.XPT", cache / "DEMO_J.XPT")
    body = pd.read_sas(body_path, format="xport")[["SEQN", "BMXBMI"]]
    bp = pd.read_sas(bp_path, format="xport")
    systolic_columns = [column for column in ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4") if column in bp]
    bp = bp[["SEQN", *systolic_columns]].copy()
    bp["mean_systolic"] = bp[systolic_columns].mean(axis=1)
    demo = pd.read_sas(demo_path, format="xport")[["SEQN", "RIDAGEYR"]]
    frame = body.merge(bp[["SEQN", "mean_systolic"]], on="SEQN").merge(demo, on="SEQN")
    frame = frame[frame["RIDAGEYR"] >= 20]
    x, y = finite_pair(frame, "BMXBMI", "mean_systolic")
    return Dataset(
        "nhanes",
        "NHANES adults",
        "body-mass index",
        "mean systolic BP (mm Hg)",
        x,
        y,
        "CDC/NCHS NHANES 2017-2018 body measures and blood pressure",
    )


def json_default(value: object) -> object:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def make_envelope_figure(results: list[dict[str, object]], output: Path) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(10.0, 5.8), sharex=True, sharey=True)
    flat = axes.ravel()
    for axis, result in zip(flat, results):
        profile = result["canonical_profile"]
        layers = profile["layers"]
        q = np.asarray([layer["q"] for layer in layers])
        low = np.asarray([layer["minimum_r"] for layer in layers])
        high = np.asarray([layer["maximum_r"] for layer in layers])
        threshold = np.asarray([layer["critical_abs_r"] for layer in layers])
        axis.fill_between(q, low, high, color="#8da0cb", alpha=0.35, label="attainable interval")
        axis.plot(q, low, color="#365c8d", marker="o", markersize=3)
        axis.plot(q, high, color="#365c8d", marker="o", markersize=3)
        axis.plot(q, threshold, color="#d95f02", linestyle="--", linewidth=1.1)
        axis.plot(q, -threshold, color="#d95f02", linestyle="--", linewidth=1.1)
        axis.axhline(0.0, color="0.75", linewidth=0.7)
        dti = profile["dti"]
        if dti is not None:
            axis.axvline(dti, color="#1b9e77", linestyle=":", linewidth=1.4)
        axis.set_title(f"{result['label']}  (r={profile['base_r']:.2f})")
        axis.set_xticks(range(6))
        axis.set_ylim(-1.02, 1.02)
    flat[-1].axis("off")
    axes[1, 0].set_xlabel("records removed, q")
    axes[1, 1].set_xlabel("records removed, q")
    axes[0, 0].set_ylabel("Pearson correlation")
    axes[1, 0].set_ylabel("Pearson correlation")
    handles = [
        plt.Line2D(
            [0],
            [0],
            color="#365c8d",
            marker="o",
            label="exhaustively enumerated deletion endpoints",
        ),
        plt.Line2D([0], [0], color="#d95f02", linestyle="--", label="p=0.05 threshold"),
        plt.Line2D([0], [0], color="#1b9e77", linestyle=":", label="first decision reversal"),
    ]
    flat[-1].legend(handles=handles, loc="center", frameon=False)
    figure.tight_layout()
    for suffix in ("pdf", "png"):
        figure.savefig(output.with_suffix(f".{suffix}"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def make_dti_figure(results: list[dict[str, object]], output: Path) -> None:
    labels = [result["label"] for result in results]
    categories = ["1", "2", "3", "4", ">4"]
    counts = np.zeros((len(results), len(categories)), dtype=int)
    for row, result in enumerate(results):
        for replicate in result["replicate_profiles"]:
            dti = replicate["dti"]
            counts[row, 4 if dti is None else min(int(dti) - 1, 4)] += 1
    fractions = counts / counts.sum(axis=1, keepdims=True)
    colors = ["#d73027", "#fc8d59", "#fee08b", "#91cf60", "#1a9850"]
    figure, axis = plt.subplots(figsize=(8.5, 3.2))
    left = np.zeros(len(results))
    for column, category in enumerate(categories):
        axis.barh(labels, fractions[:, column], left=left, color=colors[column], label=category)
        left += fractions[:, column]
    axis.set_xlim(0, 1)
    axis.set_xlabel("fraction of 20 seeded n=32 subsamples", labelpad=7)
    axis.set_title("Exhaustive-search deletion distance to a p=0.05 decision reversal")
    axis.legend(title="DTI", ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
    figure.subplots_adjust(left=0.19, right=0.98, top=0.84, bottom=0.31)
    for suffix in ("pdf", "png"):
        figure.savefig(output.with_suffix(f".{suffix}"), dpi=220, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/real-data"))
    parser.add_argument("--canonical-n", type=int, default=64)
    parser.add_argument("--canonical-k", type=int, default=5)
    parser.add_argument("--replicate-n", type=int, default=32)
    parser.add_argument("--replicate-k", type=int, default=4)
    parser.add_argument("--replicates", type=int, default=20)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    datasets = [
        load_penguins(args.cache),
        load_auto_mpg(args.cache),
        load_wine(args.cache),
        load_concrete_slump(args.cache),
        load_nhanes(args.cache),
    ]
    results: list[dict[str, object]] = []
    for dataset_number, dataset in enumerate(datasets):
        rng = np.random.default_rng(SEED + 1000 * dataset_number)
        full_r = float(np.corrcoef(dataset.x, dataset.y)[0, 1])
        canonical_indices = rng.choice(len(dataset.x), args.canonical_n, replace=False)
        canonical = exact_deletion_profile(
            dataset.x[canonical_indices],
            dataset.y[canonical_indices],
            args.canonical_k,
            track_indices=False,
            alpha=ALPHA,
        )
        replicates: list[dict[str, object]] = []
        for replicate in range(args.replicates):
            indices = rng.choice(len(dataset.x), args.replicate_n, replace=False)
            profile = exact_deletion_profile(
                dataset.x[indices],
                dataset.y[indices],
                args.replicate_k,
                alpha=ALPHA,
                track_indices=False,
            )
            replicates.append(
                {
                    "replicate": replicate,
                    "base_r": profile["base_r"],
                    "base_p": profile["base_p"],
                    "base_significant": profile["base_significant"],
                    "dti": profile["dti"],
                    "dti_censored_above": profile["dti_censored_above"],
                }
            )
        result = {
            "key": dataset.key,
            "label": dataset.label,
            "x_label": dataset.x_label,
            "y_label": dataset.y_label,
            "source": dataset.source,
            "full_n": len(dataset.x),
            "full_r": full_r,
            "full_p": float(p_value(full_r, len(dataset.x))),
            "canonical_profile": canonical,
            "replicate_profiles": replicates,
        }
        results.append(result)
        print(
            f"{dataset.label}: full n={len(dataset.x)}, r={full_r:.4f}; "
            f"sample r={canonical['base_r']:.4f}, DTI={canonical['dti'] or f'>{args.canonical_k}'}",
            flush=True,
        )

    payload = {
        "schema_version": 1,
        "seed": SEED,
        "alpha": ALPHA,
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "design": {
            "canonical_n": args.canonical_n,
            "canonical_k": args.canonical_k,
            "replicate_n": args.replicate_n,
            "replicate_k": args.replicate_k,
            "replicates": args.replicates,
        },
        "datasets": results,
    }
    (args.output / "real_data_results.json").write_text(
        json.dumps(payload, indent=2, default=json_default) + "\n"
    )

    rows = []
    for result in results:
        profile = result["canonical_profile"]
        for layer in profile["layers"]:
            rows.append(
                {
                    "dataset": result["key"],
                    "label": result["label"],
                    "q": layer["q"],
                    "minimum_r": layer["minimum_r"],
                    "maximum_r": layer["maximum_r"],
                    "minimum_abs_r": layer["minimum_abs_r"],
                    "maximum_abs_r": layer["maximum_abs_r"],
                    "critical_abs_r": layer["critical_abs_r"],
                    "dti": profile["dti"],
                }
            )
    pd.DataFrame(rows).to_csv(args.output / "real_data_envelopes.csv", index=False)
    make_envelope_figure(results, args.output / "real_data_envelopes")
    make_dti_figure(results, args.output / "real_data_dti")


if __name__ == "__main__":
    main()
