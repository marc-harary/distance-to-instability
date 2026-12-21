"""Replacement radius of the unadjusted rs7903146 dosage test.

Input: Lehrer and Rheinstein (2021), Table 2, doi:10.1016/j.banm.2021.09.001.
Run with Python 3 and scipy. A participant can be replaced by any of six
(diagnosis, dosage) cells, with fixed n. Cells are ordered by diagnosis
(no diabetes, type 2), then by dosage (CC, TC, TT). The test is Pearson's
two-sided t reference at 5e-8. No covariate adjustment is used.

Proof of the minimizing edit: extend the six-cell histogram to probabilities.
On zero-sum changes the derivative of correlation in direction v is
sum(v_i * score_i) / sqrt(Vx*Vy), where the scores below use population
covariance C and variances Vx,Vy. For every histogram within K replacements,
including fractional edits, a feature mean changes by at most K*range/n.
Exact rational interval arithmetic proves that TT case is the unique largest
score and CC case the unique smallest throughout this convex neighborhood.

Couple any h replacements to the feasible endpoint consisting of h TT-case
to CC-case moves. Along their interpolation, each positive mass removed from
any alternative source can instead be removed from the largest-score cell,
and each added mass can instead go to the smallest-score cell. The derivative
toward this endpoint is nonpositive throughout, so this endpoint minimizes
signed correlation. It decreases with h and stays positive through K, hence
also minimizes absolute correlation. Rational bounds on the Student tails
certify the crossing. SciPy supplies the displayed p-values only.
"""

import json
from fractions import Fraction
from itertools import product
from math import isqrt, sqrt

from scipy.stats import t


COUNTS = ((230399, 184076, 36801), (11942, 12644, 3173))
CELL_COUNTS = COUNTS[0] + COUNTS[1]
STATES = tuple(product((-1, 1), (-1, 0, 1)))  # (diagnosis, centered dosage)
N = sum(CELL_COUNTS)
K = 1272
ALPHA = 5e-8


def add(a, b):
    return a[0] + b[0], a[1] + b[1]


def subtract(a, b):
    return a[0] - b[1], a[1] - b[0]


def multiply(a, b):
    products = [left * right for left in a for right in b]
    return min(products), max(products)


def square(a):
    ends = [value**2 for value in a]
    return (0 if a[0] <= 0 <= a[1] else min(ends)), max(ends)


def divide(a, b):
    assert b[0] > 0
    return multiply(a, (Fraction(1) / b[1], Fraction(1) / b[0]))


def mean_interval(feature):
    values = [feature(x, y) for y, x in STATES]
    center = Fraction(sum(c * v for c, v in zip(CELL_COUNTS, values)), N)
    radius = Fraction(K * (max(values) - min(values)), N)
    return center - radius, center + radius


def check_score_order():
    mx = mean_interval(lambda x, y: x)
    my = mean_interval(lambda x, y: y)
    vx = subtract(mean_interval(lambda x, y: x*x), square(mx))
    vy = subtract((1, 1), square(my))
    cov = subtract(mean_interval(lambda x, y: x*y), multiply(mx, my))
    wx = divide(cov, multiply((2, 2), vx))
    wy = divide(cov, multiply((2, 2), vy))
    scores = []
    for y, x in STATES:
        u, v = subtract((x, x), mx), subtract((y, y), my)
        correction = add(multiply(wx, square(u)), multiply(wy, square(v)))
        scores.append(subtract(multiply(u, v), correction))
    assert all(scores[5][0] > scores[i][1] for i in range(5))
    assert all(scores[3][1] < scores[i][0] for i in range(6) if i != 3)


def worst_squared_correlation(h):
    counts = list(CELL_COUNTS)
    assert 0 <= h <= K <= counts[5]
    counts[5] -= h
    counts[3] += h
    sx = sum(c*x for c, (y, x) in zip(counts, STATES))
    sy = sum(c*y for c, (y, x) in zip(counts, STATES))
    sxx = sum(c*x*x for c, (y, x) in zip(counts, STATES))
    sxy = sum(c*x*y for c, (y, x) in zip(counts, STATES))
    covariance = N*sxy - sx*sy
    assert covariance > 0
    return Fraction(covariance**2, (N*sxx - sx*sx)*(N*N - sy*sy))


def student_tail_bounds(t2):
    """Enclose the two-sided tail by integration by parts using rational arithmetic."""
    nu = N - 2
    # q(t) = (1 + t^2/nu)^(-(nu-1)/2) has an integer exponent here.
    # Fixed-denominator intervals keep repeated squaring small.
    assert nu % 2 == 1
    scale = 10**32
    def outward(bounds):
        lo, hi = bounds
        return Fraction(lo*scale // 1, scale), Fraction(-(-hi*scale // 1), scale)

    power = (nu-1)//2
    base = Fraction(nu) / (nu+t2)
    factor = outward((base, base))
    q = (Fraction(1), Fraction(1))
    while power:
        if power % 2:
            q = outward(multiply(q, factor))
        factor = outward(multiply(factor, factor))
        power //= 2

    t_floor = isqrt(t2*scale**2 // 1)
    t_interval = (Fraction(t_floor, scale), Fraction(t_floor+1, scale))
    # Wendel's gamma-ratio bounds give sqrt(nu/(nu+1))/sqrt(2*pi)
    # <= c_nu <= 1/sqrt(2*pi) for the Student density normalizer.
    assert nu >= 1000
    normalizer = (Fraction(398,1000), Fraction(400,1000))
    a = Fraction(nu, nu-1)
    leading = divide(multiply((2*a, 2*a), multiply(normalizer, q)), t_interval)
    # For I = integral_t^infty (1+x^2/nu)^(-(nu+1)/2) dx, integration
    # by parts gives I = a*q(t)/t - a*integral_t^infty q(x)/x^2 dx.
    # The latter integral is between zero and (1/t^2+1/nu)*I.
    return leading[0] / (1+a*(1/t2+Fraction(1,nu))), leading[1]


def radius_certificate():
    check_score_order()
    rows = []
    for h in (0, K-1, K):
        r2 = worst_squared_correlation(h)
        t2 = (N-2)*r2/(1-r2)
        p = float(2*t.sf(sqrt(t2), N-2))
        row = {"replacements": h, "r": sqrt(r2), "p": p}
        if h:
            lo, hi = student_tail_bounds(t2)
            cutoff = Fraction(1, 20_000_000)
            if h == K-1:
                assert hi < cutoff
            else:
                assert lo > cutoff
            row["two_sided_p_bounds"] = [float(lo), float(hi)]
        rows.append(row)
    return {"n": N, "threshold": ALPHA, "first_reversal": K, "distance_to_instability": K-1,
            "removed": "TT, type 2 diabetes", "added": "CC, type 2 diabetes", "endpoints": rows}


if __name__ == "__main__":
    print(json.dumps(radius_certificate(), indent=2))
