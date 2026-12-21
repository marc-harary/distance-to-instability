"""Cohort-size benchmark for bounded replacement using the sorted moment box."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import platform
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import special, stats
from scipy.optimize import brentq
from uk_biobank_snp_radius import COUNTS, radius_certificate


SEED = 20261212
CAP = 128
MOMENT_DRAWS = 256
# Replacement L1 diameters on [-1,1] and [-1,1]^2. See the benchmark README.
MOMENT_DIAMETER = {"variance": 9/4, "genetic": 16/3}
SIZES = (100, 1000, 10_000, 100_000)
EPSILONS = (0.5, 1, 2, 4, 8)
DELTAS = (1e-8, 1e-6, 1e-4)
# Lehrer and Rheinstein (2021), Table 2. Columns are CC, CT, TT.
# Rows are no diabetes and type 2 diabetes. The 1,024 type 1 cases are excluded.
BIOBANK_COUNTS = np.array(COUNTS)
CDC = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"
GAPIT = "https://raw.githubusercontent.com/jiabowang/GAPIT/ddf839ada45b668d821a8e324d477f7fc54a6e71/Documents/"
INPUTS = {
    "BMX_J.XPT": (CDC, "8d675e42d8826ac98714b2c3dd4c5138a5e353fb4424f7eff5e6db4a01ce838a"),
    "BPX_J.XPT": (CDC, "f98f1d9a4c18173e715c749b4294f6f1525140d5ad5751316bb17cc038fb3423"),
    "DEMO_J.XPT": (CDC, "c0b46e0345ea19404928656277c8b0d10b0cca348a9b2fe4fc3c67e8b7ee73ec"),
    "mdp_numeric.txt": (GAPIT, "55f294919d7d460af6e60c3d9ae934decbec2e82a8fa44d32254c63bf1194dd5"),
    "mdp_traits.txt": (GAPIT, "644ead8d53f237d2576e30cf686c434c04cb3687c3379fb7468074a16d2b8ebd"),
    "diabetes130.zip": ("https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip",
                        "f82ac129da2ddd2299391ff6fbae3a6a58b3edcf59ac9d7bd480c00fe453112a"),
}


def acquire(cache):
    cache.mkdir(exist_ok=True, parents=True)
    for name, (url, digest) in INPUTS.items():
        path = cache / name
        if not path.exists():
            address = url + name if url.endswith("/") else url
            with urllib.request.urlopen(address, timeout=120) as response:
                path.write_bytes(response.read())
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Source checksum mismatch for {name}")


def normalize(a, low, high):
    return (np.clip(a, low, high) - low) * (2 / (high - low)) - 1


def box(v, lower, upper):
    """Radius-h moment sums in O(n + K log K), via partial sorting at both ends."""
    n, k = len(v), min(len(v), CAP)
    part = np.partition(v, [k-1, n-k])
    small = np.r_[0., np.cumsum(np.sort(part[:k]))]
    large = np.r_[0., np.cumsum(np.sort(part[n-k:])[::-1])]
    h = np.arange(k+1)
    return ((v.sum() - large + h*lower)/n, (v.sum() - small + h*upper)/n)


def square(lo, hi):
    return np.maximum(np.maximum(lo, -hi), 0)**2, np.maximum(lo**2, hi**2)


def variance_box(x):
    mean = box(x, -1, 1)
    small, large = square(*mean)
    second = box(x*x, 0, 1)
    return mean, (np.maximum(second[0]-large, 0), np.maximum(second[1]-small, 0))


def last_safe(safe):
    bad = np.flatnonzero(~safe)
    return max(int(bad[0])-1, 0) if bad.size else len(safe)-1


def variance_profile(x, alpha, null_variance=0.12):
    n = len(x)
    lo, hi = variance_box(x)[1]
    low, high = stats.chi2.ppf([alpha/2, 1-alpha/2], n-1) * (null_variance/n)
    variance = np.var(x)
    p = min(1., 2*min(special.chdtr(n-1, n*variance/null_variance), special.chdtrc(n-1, n*variance/null_variance)))
    label = bool(p <= alpha)
    safe = ((hi <= low) | (lo >= high)) if label else ((lo > low) & (hi < high))
    return float(p), label, last_safe(safe)


def corr_profile(x, y, alpha):
    n = len(x)
    mx, vx = variance_box(x)
    my, vy = variance_box(y)
    xy = box(x*y, -1, 1)
    prod = np.stack([a*b for a in mx for b in my])
    covlo, covhi = square(xy[0]-prod.max(axis=0), xy[1]-prod.min(axis=0))
    r = np.corrcoef(x, y)[0, 1]
    if not np.isfinite(r):
        return None, None, 0
    tcrit = stats.t.isf(alpha/2, n-2)
    rcrit2 = tcrit**2/(n-2+tcrit**2)
    p = float(special.betainc((n-2)/2, 0.5, max(0., 1-r*r)))
    label = p <= alpha
    safe = ((covlo >= rcrit2*vx[1]*vy[1]) if label else (covhi < rcrit2*vx[0]*vy[0]))
    return p, label, last_safe(safe & (vx[0] > 0) & (vy[0] > 0))


def clipped_variance(sd):
    z = 1/sd
    tail = special.ndtr(-z)
    return sd**2*(1 - 2*(z*math.exp(-z*z/2)/math.sqrt(2*math.pi)+tail)) + 2*tail


def noisy_moment_probabilities(x, y, alpha, noise):
    n = len(x)
    features = [x.sum(), x @ x]
    if y is not None:
        features += [y.sum(), y @ y, x @ y]
    family = "variance" if y is None else "genetic"
    # Shared Monte Carlo draws couple budget comparisons within a dataset.
    released = np.asarray(features) + noise[None, :, :] * (MOMENT_DIAMETER[family]/np.asarray(EPSILONS))[:, None, None]
    vx = np.maximum(released[:, :, 1] - released[:, :, 0]**2/n, 0)
    if y is None:
        low, high = .12*stats.chi2.ppf([alpha/2, 1-alpha/2], n-1)
        hits = (vx <= low) | (vx >= high)
    else:
        vy = np.maximum(released[:, :, 3] - released[:, :, 2]**2/n, 0)
        cov = released[:, :, 4] - released[:, :, 0]*released[:, :, 2]/n
        critical = stats.t.isf(alpha/2, n-2)
        hits = (vx > 0) & (vy > 0) & (cov**2 >= vx*vy*critical**2/(n-2+critical**2))
    return hits.mean(axis=1)


def simulate(task):
    family, n, scenario, reps = task
    family_id = int(family == "genetic")
    rng = np.random.default_rng(np.random.SeedSequence([SEED, family_id, n, scenario]))
    private_rng = np.random.default_rng(np.random.SeedSequence([SEED, 5, family_id, n, scenario]))
    alpha = 5e-8 if family_id else 0.05
    names = ("null", "fixed_effect", "boundary")
    # For the local alternatives tune a *population parameter*, before seeing any sample.
    if family == "variance":
        target = [0.12, 0.12*1.2**2, 0.12*stats.chi2.isf(alpha/2, n-1)/(n-1)][scenario]
        parameter = brentq(lambda sd: clipped_variance(sd)-target, 0.1, 1.)
    else:
        tcrit = stats.t.isf(alpha/2, n-2)
        parameter = [0., 0.05, tcrit/math.sqrt(n-2+tcrit*tcrit)][scenario]
    profiles = []
    private_probabilities = []
    for _ in range(reps):
        noise = rng.standard_normal(n)
        if family == "variance":
            x, y = np.clip(parameter*noise, -1, 1), None
            profile = variance_profile(x, alpha)
        else:
            dosage = rng.binomial(2, 0.3, n)
            trait = parameter*(dosage-0.6)/math.sqrt(0.42) + math.sqrt(1-parameter**2)*noise
            x, y = dosage.astype(float)-1, normalize(trait, -4, 4)
            profile = corr_profile(x, y, alpha)
        profiles.append(profile)
        draws = private_rng.laplace(size=(MOMENT_DRAWS, 5 if family_id else 2))
        private_probabilities.append(noisy_moment_probabilities(x, y, alpha, draws))
    return dict(family=family, n=n, scenario=names[scenario], alpha=alpha,
                generating_parameter=parameter, profiles=profiles, noisy_moments=np.asarray(private_probabilities))


def mechanism_rows(family, scenario, n, alpha, profiles, noisy_moments=None):
    valid = [p for p in profiles if p[1] is not None]
    if len(valid) != len(profiles):
        raise ValueError("Undefined original tests require a separate accounting convention")
    pv, labels, scores = zip(*valid)
    pv, hit, scores = np.array(pv), np.array(labels, dtype=bool), np.array(scores)
    rows = []
    for index, eps in enumerate(EPSILONS):
        for delta in DELTAS:
            coverage = stats.laplace.sf(math.log(1/(2*delta)) - eps*scores)
            flip = special.expit(-eps)
            mechanisms = [
                ("box_ptr", hit*coverage, 1-coverage),
                ("randomized_response", np.where(hit, 1-flip, flip), np.zeros(len(hit))),
                ("noisy_p", stats.laplace.cdf(eps*(alpha-pv)), np.zeros(len(hit))),
            ]
            if noisy_moments is not None:
                mechanisms.append(("noisy_moments", noisy_moments[:, index], np.zeros(len(hit))))
            for name, positive, abstain in mechanisms:
                negative = coverage*(~hit) if name == "box_ptr" else 1-positive
                tp, fp = positive[hit].sum(), positive[~hit].sum()
                fn, tn = negative[hit].sum(), negative[~hit].sum()
                ap, an = abstain[hit].sum(), abstain[~hit].sum()
                denom = 2*tp+fp+fn+ap
                rows.append(dict(family=family, scenario=scenario, n=n, alpha=alpha, epsilon=eps, delta=delta,
                                 mechanism=name, cohorts=len(hit), original_positives=int(hit.sum()),
                                 TP=tp, FP=fp, TN=tn, FN=fn, abstain_positive=ap, abstain_negative=an,
                                 coverage=(tp+fp+tn+fn)/len(hit),
                                 coverage_se=(abstain.std(ddof=1)/math.sqrt(len(hit)) if family in ("variance","genetic") else None),
                                 recall=tp/hit.sum() if hit.any() else None, f1=2*tp/denom if denom else None))
    return rows


def real_profiles(cache):
    with zipfile.ZipFile(cache / "diabetes130.zip") as z, z.open("diabetic_data.csv") as source:
        encounters = pd.read_csv(source, usecols=["encounter_id", "patient_nbr", "time_in_hospital",
                                                 "readmitted", "num_lab_procedures", "num_medications"])
    patients = encounters.sort_values("encounter_id").drop_duplicates("patient_nbr")
    tests = []
    def record(family, name, x, y, alpha):
        p, label, score = corr_profile(np.asarray(x, float), np.asarray(y, float), alpha)
        tests.append(dict(family=family, name=name, n=len(x), alpha=alpha, p=p, hit=label, score=score))
    record("hospital", "length_of_stay_vs_30day_readmission", normalize(patients.time_in_hospital, 1, 14),
           2*(patients.readmitted == "<30").astype(float)-1, 0.05)
    record("hospital", "lab_procedures_vs_medications", normalize(patients.num_lab_procedures, 0, 150),
           normalize(patients.num_medications, 0, 100), 0.05)
    def nhanes(name):
        return pd.read_sas(cache / (name+"_J.XPT")).set_index("SEQN", verify_integrity=True)
    nh = nhanes("DEMO")[["RIDAGEYR"]].join(nhanes("BMX")[["BMXBMI"]])
    bp = nhanes("BPX")
    nh = nh.join(bp[[f"BPXSY{i}" for i in range(1, 5)]].mean(axis=1).rename("sbp"))
    nh = nh.loc[nh.RIDAGEYR >= 20].dropna()
    record("nhanes", "BMI_vs_mean_systolic_BP", normalize(nh.BMXBMI, 10, 80), normalize(nh.sbp, 50, 250), 0.05)
    dose = np.repeat(np.tile([-1., 0., 1.], 2), BIOBANK_COUNTS.ravel())
    diagnosis = np.repeat([-1., 1.], BIOBANK_COUNTS.sum(axis=1))
    record("uk_biobank", "rs7903146_vs_type2_diabetes", dose, diagnosis, 5e-8)
    geno = pd.read_csv(cache/"mdp_numeric.txt", sep="\t", dtype={"taxa":str}).set_index("taxa",verify_integrity=True)
    traits = pd.read_csv(cache/"mdp_traits.txt", sep="\t", dtype={"Taxa":str}).set_index("Taxa",verify_integrity=True)
    cohort = geno.join(traits[["dpoll"]], how="inner").dropna(subset=["dpoll"])
    y = normalize(cohort.dpoll.to_numpy(), 30, 120)
    markers = cohort[geno.columns]
    if not np.isfinite(markers.to_numpy()).all() or not np.isin(markers.to_numpy(), [0,1,2]).all():
        raise ValueError("Unexpected dosage in GAPIT's supplied numeric genotype matrix")
    for snp in markers:
        x = markers[snp].to_numpy(float)-1
        if np.ptp(x) > 0:
            record("maize", snp, x, y, 0.05/len(geno.columns))
    return tests, dict(hospital_encounters=len(encounters), hospital_distinct_patients=len(patients),
                       nhanes_adults=len(nh), uk_biobank_people=len(dose), maize_lines=len(cohort),
                       maize_input_markers=len(geno.columns))


def biobank_hits(tables):
    """Recompute the two-sided dosage trend test from each perturbed table."""
    n = tables.sum(axis=(1, 2))
    critical_t = stats.t.isf(5e-8/2, n-2)
    critical = critical_t/np.sqrt(n-2+critical_t**2)
    alleles = tables.sum(axis=1)
    sx = alleles[:, 1] + 2*alleles[:, 2]
    sy = tables[:, 1, :].sum(axis=1)
    sxx = alleles[:, 1] + 4*alleles[:, 2]
    sxy = tables[:, 1, 1] + 2*tables[:, 1, 2]
    correlation = (sxy - sx*sy/n)/np.sqrt((sxx - sx*sx/n)*(sy - sy*sy/n))
    return int((np.abs(correlation) >= critical).sum()), int((~np.isfinite(correlation)).sum())


def biobank_row(eps, tables):
    reps = len(tables)
    hits, undefined = biobank_hits(tables)
    interval = stats.binomtest(hits, reps).proportion_ci()
    return dict(epsilon=eps, repetitions=reps, significant=hits, nonsignificant=reps-hits-undefined,
                abstain=undefined, recall=hits/reps, mc95_low=interval.low, mc95_high=interval.high)


def local_biobank(reps=20_000):
    """Same law as independent row-level reports, sampled in six multinomials."""
    rows = []
    for index, eps in enumerate(EPSILONS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 3, index]))
        exp_half = math.exp(eps/2)
        tables = np.zeros((reps, 2, 3), dtype=np.int64)
        for case, allele in np.ndindex(2, 3):
            px = np.full(3, 1/(2+exp_half))
            px[allele] *= exp_half
            py = np.full(2, 1/(1+exp_half))
            py[case] *= exp_half
            probs = np.outer(py, px).ravel()
            tables += rng.multinomial(BIOBANK_COUNTS[case,allele], probs, size=reps).reshape(-1,2,3)
        rows.append(biobank_row(eps, tables))
    return rows


def central_biobank_histogram(reps=20_000):
    """Six-cell histogram with replacement L1 sensitivity two and public cohort size."""
    rows = []
    for index, eps in enumerate(EPSILONS):
        rng = np.random.default_rng(np.random.SeedSequence([SEED, 4, index]))
        tables = np.maximum(BIOBANK_COUNTS + rng.laplace(0, 2/eps, size=(reps, 2, 3)), 0)
        tables *= BIOBANK_COUNTS.sum()/tables.sum(axis=(1, 2), keepdims=True)
        rows.append(biobank_row(eps, tables))
    return rows


def validate_small():
    """Independently check small exact variance layers and ternary PCC replacement balls."""
    from expanded_privacy_utility import replacement_profile_window
    rng = np.random.default_rng(SEED+1)
    checks = 0
    for _ in range(24):
        x = rng.uniform(-1, 1, 9)
        _, _, score = variance_profile(x, .05)
        reference = replacement_profile_window(x, 5)
        lower, upper = variance_box(x)[1]
        for layer in reference["layers"]:
            q = layer["q"]
            if len(x)*lower[q] > layer["minimum_centered_ss"]+1e-10 or len(x)*upper[q]+1e-10 < layer["maximum_centered_ss"]:
                raise AssertionError("Box missed an exact variance endpoint")
            checks += 1
        exact = reference["radii"]["0.05"]["radius"]
        if exact is not None and score >= exact:
            raise AssertionError("Box exceeded exact variance DTI")
        checks += 1
    grid = list(itertools.product((-1,0,1), repeat=2))
    for _ in range(20):
        x, y = rng.integers(-1, 2, (2, 9)).astype(float)
        _, label, score = corr_profile(x, y, .05)
        for q in (1, 2):
            if q > score:
                break
            for ids in itertools.combinations(range(len(x)), q):
                for added in itertools.product(grid, repeat=q):
                    u, v = x.copy(), y.copy()
                    u[list(ids)], v[list(ids)] = np.asarray(added).T
                    if np.ptp(u) == 0 or np.ptp(v) == 0 or (stats.pearsonr(u,v)[1] <= .05) != label:
                        raise AssertionError("Box certified an invalid PCC layer")
                    checks += 1
    return checks


def plot_scale(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), sharey=True)
    symbols = [("box_ptr", "DTI-based PTR", "#164c79", "o"),
               ("randomized_response", "Randomized response", "#bd4e00", "s"),
               ("noisy_moments", "Noisy moments", "#14805e", "D"),
               ("noisy_p", "Noisy p-value", "#666666", "^")]
    for ax, (family, title) in zip(axes, (("variance", "Variance test"), ("genetic", "Single-marker test"))):
        for method, label, color, marker in symbols:
            series = [r for r in rows if r["family"] == family and r["scenario"] == "boundary"
                      and r["epsilon"] == 2 and r["delta"] == 1e-6 and r["mechanism"] == method]
            ax.plot([r["n"] for r in series], [r["f1"] for r in series], marker=marker,
                    markersize=4, color=color, label=label)
        ax.set(xscale="log", xticks=SIZES, xlabel="Participants per cohort", title=title, ylim=(-0.03, 1.03))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.23)
    axes[0].set_ylabel("Discovery F1")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(bottom=.33, wspace=.13, left=.09, right=.98, top=.88)
    fig.savefig(path, metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def dump_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("experiments/data-cache"))
    parser.add_argument("--out", type=Path, default=Path("experiments/results/cohort-scale"))
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--replicates", type=int, default=500)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out/"uk_biobank_radius.json").write_text(json.dumps(radius_certificate(), indent=2)+"\n")
    acquire(args.cache)
    validations = validate_small()
    real, design = real_profiles(args.cache)
    dump_csv(args.out/"observed_tests.csv", real)
    dump_csv(args.out/"biobank_local_inputs.csv", local_biobank())
    dump_csv(args.out/"biobank_noisy_histogram.csv", central_biobank_histogram())
    rows = []
    for test in real:
        if test["family"] != "maize":
            rows.extend(mechanism_rows(test["family"],test["name"],test["n"],test["alpha"],
                                       [(test["p"],test["hit"],test["score"])]))
    maize = [r for r in real if r["family"] == "maize"]
    rows.extend(mechanism_rows("maize","all_defined_markers",maize[0]["n"],maize[0]["alpha"],
                               [(r["p"],r["hit"],r["score"]) for r in maize]))
    tasks = [(f,n,s,args.replicates) for f in ("variance","genetic") for n in SIZES for s in range(3)]
    start = time.perf_counter()
    summary = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for cell in pool.map(simulate, tasks, chunksize=1):
            profiles = cell.pop("profiles")
            noisy_moments = cell.pop("noisy_moments")
            rows.extend(mechanism_rows(cell["family"], cell["scenario"], cell["n"], cell["alpha"], profiles, noisy_moments))
            cell["replicates"] = len(profiles)
            cell["median_box_score"] = float(np.median([p[2] for p in profiles]))
            summary.append(cell)
            print(cell["family"],cell["n"],cell["scenario"],flush=True)
    dump_csv(args.out/"mechanism_results.csv", rows)
    plot_scale(rows, args.out/"boundary_f1.pdf")
    (args.out/"run.json").write_text(json.dumps(dict(seed=SEED, cap=CAP, workers=args.workers, validation_checks=validations,
        observed=design, simulation=summary, elapsed_simulation_seconds=time.perf_counter()-start,
        platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
        scipy=scipy.__version__, pandas=pd.__version__), indent=2)+"\n")


if __name__ == "__main__":
    main()
