#!/usr/bin/env python3
"""GWAS-style robustness study on the public PLINK HapMap tutorial data.

The 89 genotypes are real HapMap genotypes. The quantitative phenotype is the
simulated teaching phenotype supplied with the PLINK tutorial; it depends on
population, noise, and rs2222162. This is a methodological example, not a
biomedical finding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special

from deletion_profile import critical_correlation, exact_deletion_profile
from plot_style import apply_paper_style


DATA_URL = (
    "https://web.archive.org/web/20220408071012id_/"
    "https://zzz.bwh.harvard.edu/plink/hapmap1.zip"
)
DATA_SHA256 = "ece80a18bb9418318dc41e6e2afbf80fc386bbb51809c75f35f1238385b84c70"
TARGET_SNP = "rs2222162"
FAMILYWISE_ALPHA = 0.05
apply_paper_style()


def download_archive(cache: Path) -> Path:
    destination = cache / "hapmap1.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        request = urllib.request.Request(DATA_URL, headers={"User-Agent": "distance-to-instability/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            destination.write_bytes(response.read())
    actual = hashlib.sha256(destination.read_bytes()).hexdigest()
    if actual != DATA_SHA256:
        raise ValueError(
            f"unexpected PLINK tutorial archive SHA-256: {actual}; expected {DATA_SHA256}"
        )
    return destination


def extract_data(cache: Path) -> Path:
    archive = download_archive(cache)
    target = cache / "hapmap1"
    expected = ["hapmap1.map", "hapmap1.ped", "qt.phe", "pop.phe"]
    if not all((target / name).exists() for name in expected):
        target.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(target)
    return target


def load_hapmap(cache: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    directory = extract_data(cache)
    markers = pd.read_csv(
        directory / "hapmap1.map",
        sep=r"\s+",
        names=["chromosome", "snp", "centimorgan", "position"],
    )
    phenotypes: dict[tuple[str, str], float] = {}
    with (directory / "qt.phe").open() as source:
        for line in source:
            fields = line.split()
            phenotypes[(fields[0], fields[1])] = float(fields[2])

    rows: list[np.ndarray] = []
    values: list[float] = []
    with (directory / "hapmap1.ped").open("rb") as source:
        for raw_line in source:
            fields = raw_line.split(maxsplit=6)
            family = fields[0].decode("ascii")
            individual = fields[1].decode("ascii")
            alleles = np.fromstring(fields[6].decode("ascii"), sep=" ", dtype=np.int8)
            if alleles.size != 2 * len(markers):
                raise ValueError("PED row does not match MAP marker count")
            first = alleles[0::2]
            second = alleles[1::2]
            dosage = (first == 2).astype(np.float32) + (second == 2).astype(np.float32)
            dosage[(first == 0) | (second == 0)] = np.nan
            rows.append(dosage)
            values.append(phenotypes[(family, individual)])
    return markers, np.vstack(rows), np.asarray(values, dtype=float)


def genome_scan(genotypes: np.ndarray, phenotype: np.ndarray) -> dict[str, np.ndarray]:
    valid = np.isfinite(genotypes)
    values = np.nan_to_num(genotypes, nan=0.0).astype(float)
    count = valid.sum(axis=0).astype(float)
    sx = values.sum(axis=0)
    sy = valid.T @ phenotype
    sxx = (values * values).sum(axis=0)
    syy = valid.T @ (phenotype * phenotype)
    sxy = values.T @ phenotype
    qx = count * sxx - sx * sx
    qy = count * syy - sy * sy
    qxy = count * sxy - sx * sy
    correlation = np.full(genotypes.shape[1], np.nan)
    good = (count >= 3) & (qx > 0.0) & (qy > 0.0)
    correlation[good] = np.clip(qxy[good] / np.sqrt(qx[good] * qy[good]), -1.0, 1.0)
    statistic = np.full(genotypes.shape[1], np.nan)
    statistic[good] = np.abs(correlation[good]) * np.sqrt(
        (count[good] - 2.0) / np.maximum(1.0 - correlation[good] ** 2, 1e-300)
    )
    pvalue = np.full(genotypes.shape[1], np.nan)
    pvalue[good] = 2.0 * special.stdtr(count[good] - 2.0, -statistic[good])
    return {
        "valid": valid,
        "values": values,
        "count": count,
        "sx": sx,
        "sy": sy,
        "sxx": sxx,
        "syy": syy,
        "sxy": sxy,
        "correlation": correlation,
        "pvalue": pvalue,
    }


def one_deletion_instability(
    scan: dict[str, np.ndarray], phenotype: np.ndarray, alpha: float
) -> np.ndarray:
    base = scan["pvalue"] <= alpha
    unstable = np.zeros(base.shape, dtype=bool)
    valid = scan["valid"]
    values = scan["values"]
    for row, y in enumerate(phenotype):
        present = valid[row]
        count = scan["count"] - present
        x = values[row]
        sx = scan["sx"] - x
        sy = scan["sy"] - present * y
        sxx = scan["sxx"] - x * x
        syy = scan["syy"] - present * y * y
        sxy = scan["sxy"] - x * y
        qx = count * sxx - sx * sx
        qy = count * syy - sy * sy
        qxy = count * sxy - sx * sy
        good = (count >= 3) & (qx > 0.0) & (qy > 0.0)
        correlation = np.full(base.shape, np.nan)
        correlation[good] = np.clip(qxy[good] / np.sqrt(qx[good] * qy[good]), -1.0, 1.0)
        threshold = np.full(base.shape, np.inf)
        counts = np.unique(count[good].astype(int))
        for sample_count in counts:
            threshold[count == sample_count] = critical_correlation(sample_count, alpha)
        decision = np.abs(correlation) >= threshold
        unstable |= good & (decision != base)
    return unstable


def selected_profile(arguments: tuple[np.ndarray, np.ndarray, int, float]) -> dict[str, object]:
    x, y, max_k, alpha = arguments
    return exact_deletion_profile(x, y, max_k, alpha=alpha, chunk_size=125_000, track_indices=False)


def make_manhattan(
    markers: pd.DataFrame,
    pvalues: np.ndarray,
    target_index: int,
    borderline_index: int,
    alpha: float,
    output: Path,
) -> None:
    chromosome = markers["chromosome"].to_numpy(int)
    logp = -np.log10(np.maximum(pvalues, np.nextafter(0.0, 1.0)))
    figure, axis = plt.subplots(figsize=(10.0, 3.6))
    midpoint_ticks = []
    midpoint_labels = []
    offset = 0
    positions = np.empty(len(markers), dtype=float)
    for number in sorted(np.unique(chromosome)):
        indices = np.flatnonzero(chromosome == number)
        positions[indices] = offset + np.arange(len(indices))
        color = "#365c8d" if number % 2 else "#7aa6c2"
        axis.scatter(positions[indices], logp[indices], s=3.0, color=color, rasterized=True)
        midpoint_ticks.append(offset + (len(indices) - 1) / 2)
        midpoint_labels.append(str(number))
        offset += len(indices) + 250
    axis.axhline(-math.log10(alpha), color="#d95f02", linestyle="--", linewidth=1.1)
    axis.scatter(
        [positions[target_index]],
        [logp[target_index]],
        s=42,
        marker="*",
        color="#e7298a",
        edgecolor="black",
        linewidth=0.4,
        zorder=5,
        label=TARGET_SNP,
    )
    axis.scatter(
        [positions[borderline_index]],
        [logp[borderline_index]],
        s=25,
        marker="D",
        color="#1b9e77",
        edgecolor="black",
        linewidth=0.4,
        zorder=5,
        label="nearest threshold",
    )
    axis.set_xticks(midpoint_ticks, midpoint_labels)
    axis.set_xlabel("chromosome")
    axis.set_ylabel(r"$-\log_{10}(p)$")
    axis.set_title("PLINK HapMap tutorial quantitative-trait scan")
    axis.legend(frameon=False, loc="upper right")
    figure.tight_layout()
    for suffix in ("pdf", "png"):
        figure.savefig(output.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(figure)


def make_profile_figure(selected: list[dict[str, object]], output: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True)
    for axis, item in zip(axes, selected):
        profile = item["profile"]
        layers = profile["layers"]
        q = np.asarray([layer["q"] for layer in layers])
        low = np.asarray([layer["minimum_r"] for layer in layers])
        high = np.asarray([layer["maximum_r"] for layer in layers])
        threshold = np.asarray([layer["critical_abs_r"] for layer in layers])
        axis.fill_between(q, low, high, color="#8da0cb", alpha=0.4)
        axis.plot(q, low, color="#365c8d", marker="o", markersize=3)
        axis.plot(q, high, color="#365c8d", marker="o", markersize=3)
        axis.plot(q, threshold, color="#d95f02", linestyle="--")
        axis.plot(q, -threshold, color="#d95f02", linestyle="--")
        if profile["dti"] is not None:
            axis.axvline(profile["dti"], color="#1b9e77", linestyle=":", linewidth=1.5)
        axis.axhline(0.0, color="0.75", linewidth=0.7)
        axis.set_title(f"{item['snp']}  (p={item['pvalue']:.2g})")
        axis.set_xlabel("records removed, q")
        axis.set_xticks(q)
        axis.set_ylim(-1.0, 1.0)
    axes[0].set_ylabel("genotype–phenotype correlation")
    figure.suptitle(
        "Exhaustively enumerated deletion envelopes at the Bonferroni threshold",
        y=1.02,
    )
    figure.tight_layout()
    for suffix in ("pdf", "png"):
        figure.savefig(output.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(figure)


def make_ptr_bound_figure(selected: list[dict[str, object]], output: Path) -> None:
    rho = np.arange(1, 31)
    delta = 1e-6
    figure, axis = plt.subplots(figsize=(6.6, 3.3))
    for epsilon, color in zip((0.25, 0.5, 1.0), ("#7570b3", "#1b9e77", "#d95f02")):
        group_delta = delta * np.expm1(epsilon * rho) / np.expm1(epsilon)
        axis.plot(rho, np.minimum(group_delta, 1.0), color=color, label=fr"$\epsilon={epsilon}$")
    for item, marker, color in zip(selected, ("*", "D"), ("#e7298a", "#1b9e77")):
        dti = item["profile"]["dti"]
        x = 6 if dti is None else dti
        y = min(delta * math.expm1(x) / math.expm1(1.0), 1.0)
        label = f"{item['snp']} DTI >5" if dti is None else f"{item['snp']} DTI={dti}"
        axis.scatter([x], [y], marker=marker, s=45, color=color, edgecolor="black", linewidth=0.4, label=label)
    axis.set_yscale("log")
    axis.set_ylim(1e-6, 1.2)
    axis.set_xlim(1, 30)
    axis.set_xlabel(r"distance to instability, $\rho$")
    axis.set_ylabel("upper bound on selectively-correct release")
    axis.set_title(r"Delete-one group-privacy bound ($\delta=10^{-6}$)")
    axis.legend(frameon=False, ncol=2, fontsize=8)
    figure.tight_layout()
    for suffix in ("pdf", "png"):
        figure.savefig(output.with_suffix(f".{suffix}"), dpi=240, bbox_inches="tight")
    plt.close(figure)


def json_default(value: object) -> object:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument("--output", type=Path, default=Path("experiments/results/gwas"))
    parser.add_argument("--max-k", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    markers, genotypes, phenotype = load_hapmap(args.cache)
    scan = genome_scan(genotypes, phenotype)
    pvalues = scan["pvalue"]
    finite = np.isfinite(pvalues)
    alpha = FAMILYWISE_ALPHA / int(finite.sum())
    target_index = int(markers.index[markers["snp"] == TARGET_SNP][0])
    distance = np.full(len(pvalues), np.inf)
    distance[finite] = np.abs(-np.log10(pvalues[finite]) + math.log10(alpha))
    distance[target_index] = np.inf
    borderline_index = int(np.argmin(distance))

    selected_indices = [target_index, borderline_index]
    profile_inputs = []
    profile_metadata = []
    for index in selected_indices:
        present = np.isfinite(genotypes[:, index])
        profile_inputs.append((genotypes[present, index], phenotype[present], args.max_k, alpha))
        profile_metadata.append(
            {
                "index": index,
                "snp": str(markers.iloc[index]["snp"]),
                "chromosome": int(markers.iloc[index]["chromosome"]),
                "position": int(markers.iloc[index]["position"]),
                "n": int(present.sum()),
                "correlation": float(scan["correlation"][index]),
                "pvalue": float(pvalues[index]),
            }
        )
    with ProcessPoolExecutor(max_workers=2) as executor:
        profiles = list(executor.map(selected_profile, profile_inputs))
    selected = [dict(metadata, profile=profile) for metadata, profile in zip(profile_metadata, profiles)]

    unstable = one_deletion_instability(scan, phenotype, alpha)
    significant = pvalues <= alpha
    order = np.argsort(np.where(finite, pvalues, np.inf))[:20]
    top = markers.iloc[order][["chromosome", "snp", "position"]].copy()
    top["n"] = scan["count"][order].astype(int)
    top["r"] = scan["correlation"][order]
    top["pvalue"] = pvalues[order]
    top["one_deletion_unstable"] = unstable[order]
    top.to_csv(args.output / "gwas_top_hits.csv", index=False)

    payload = {
        "schema_version": 1,
        "data": {
            "description": "89 real Asian HapMap genotypes with the PLINK simulated quantitative phenotype",
            "source": "PLINK 1 tutorial (Purcell et al.); archived tutorial bundle",
            "source_url": DATA_URL,
            "samples": len(phenotype),
            "markers": len(markers),
            "phenotype_is_simulated": True,
        },
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
        "familywise_alpha": FAMILYWISE_ALPHA,
        "number_of_defined_tests": int(finite.sum()),
        "bonferroni_alpha": alpha,
        "significant_markers": int(significant.sum()),
        "significant_markers_unstable_to_one_deletion": int((significant & unstable).sum()),
        "nonsignificant_markers_unstable_to_one_deletion": int(((~significant) & unstable & finite).sum()),
        "selected": selected,
        "top_hits": top.to_dict(orient="records"),
    }
    (args.output / "gwas_results.json").write_text(
        json.dumps(payload, indent=2, default=json_default) + "\n"
    )
    make_manhattan(markers, pvalues, target_index, borderline_index, alpha, args.output / "gwas_manhattan")
    make_profile_figure(selected, args.output / "gwas_deletion_profiles")
    make_ptr_bound_figure(selected, args.output / "gwas_ptr_bound")
    print(
        f"{len(phenotype)} samples, {len(markers)} markers, "
        f"{significant.sum()} genome-wide hits; target p={pvalues[target_index]:.3g}; "
        f"borderline={markers.iloc[borderline_index]['snp']} p={pvalues[borderline_index]:.3g}",
        flush=True,
    )


if __name__ == "__main__":
    main()
