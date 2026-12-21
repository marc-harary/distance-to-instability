# GCP removal-layer benchmark

Run on 2026-11-14 on a Google Cloud `e2-standard-4` VM (4 logical CPUs,
16 GB RAM, Debian 12, Python 3.11.2). Each reported time is the median of five
fresh Python processes with the fixed seed `20261114`. The complete benchmark
took a median of 1.205 seconds per process.

## Exactness check

For each run, 24 integer datasets with sizes 10, 12, 14, and 16 were tested at
removal radius 4. Exhaustive enumeration and five-moment reachability returned
the same number of distinct removed-moment states at every layer and exactly
the same minimum and maximum defined Pearson correlations.

| Quantity | Result |
|---|---:|
| Seeded datasets per run | 24 |
| Runs | 5 |
| Maximum endpoint absolute error | 0 |
| State-count mismatches | 0 |
| Median of the per-run median speedups | 6.57x |

The speedup compares this unoptimized Python reachability implementation with
direct subset enumeration on the small validation instances. It is not a
parallel speedup measurement.

## Fixed nine-point alphabet

The data were sampled with replacement from
`{-2,0,2} x {-2,0,2}`. Repetition causes many subsets to share the same lifted
five-moment sum.

| n | reachable states at q=4 | median seconds |
|---:|---:|---:|
| 32 | 369 | 0.002377 |
| 64 | 471 | 0.006896 |
| 128 | 471 | 0.017170 |
| 256 | 471 | 0.035370 |
| 512 | 471 | 0.072250 |
| 1024 | 471 | 0.147622 |

At `n=1024`, the complete state counts for layers `q=0,...,4` were
`[1, 9, 45, 163, 471]`. Thus the fourth layer remains tiny despite the
astronomical number of indexed four-subsets. The roughly linear time after
saturation reflects scanning the input while carrying a bounded state set.

## Near collision-free moment sums

Points were sampled from `[-10000,10000]^2`. In these seeded instances every
four-subset had a distinct lifted-moment sum, so the output itself grew as
`binom(n,4)`.

| n | reachable states at q=4 | `binom(n,4)` | median seconds |
|---:|---:|---:|---:|
| 16 | 1,820 | 1,820 | 0.002180 |
| 20 | 4,845 | 4,845 | 0.005247 |
| 24 | 10,626 | 10,626 | 0.010821 |
| 28 | 20,475 | 20,475 | 0.025093 |
| 32 | 35,960 | 35,960 | 0.038982 |
| 36 | 58,905 | 58,905 | 0.061565 |

This is the natural obstruction to compression: when lifted subset sums do
not collide, an explicit reachability algorithm must represent every attainable
state. The experiment supports an output-sensitive rather than a uniformly
small-state runtime claim.

## Coordinate-range effect

At fixed `n=32` and radius 4, increasing the integer coordinate range reduced
moment-sum collisions until all four-subsets became distinct.

| coordinate bound | reachable states at q=4 | collision ratio | median seconds |
|---:|---:|---:|---:|
| 1 | 401 | 0.0112 | 0.003060 |
| 2 | 6,954 | 0.1934 | 0.015782 |
| 4 | 16,415 | 0.4565 | 0.017413 |
| 8 | 28,217 | 0.7847 | 0.029541 |
| 16 | 31,900 | 0.8871 | 0.030668 |
| 64 | 35,960 | 1.0000 | 0.035265 |

## Interpretation and limits

These tests validate the discrete removal/reachability layer used to compute
radius-k attainable Pearson-correlation endpoints: retaining a subset is fully
described by its count and five additive moments, and deduplicating attainable
removed-moment sums preserves the exact endpoints. They also expose the two
important empirical regimes: substantial compression for repeated or bounded
alphabets, and worst-case output growth when subset sums are collision-free.

The code is a serial CPython prototype. The measurements do not by themselves
establish the paper's parallel-complexity claims, the continuous KKT
enumeration, or the addition/replacement characterization.
