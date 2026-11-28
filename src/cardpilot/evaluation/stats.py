"""Statistics for the benchmark.

* :func:`wilson_interval`: CI for an accuracy.
* :func:`mcnemar_exact`: paired binary comparison of two arms on the same questions.
* :func:`holm_adjust`: family-wise correction over the planned comparisons.
* :func:`paired_bootstrap_diff`, :func:`bootstrap_mean`: CIs for tokens, latency, accuracy gaps.
* :func:`cluster_robust_mean`, :func:`cluster_robust_paired_diff`: SEs that respect templated
  (non-independent) items, clustered by template or source document, CR1-corrected.
* :func:`agreement`: Cohen's κ and Scott's π (judge vs human), with bootstrap CIs.
* :func:`mcnemar_power`, :func:`min_detectable_difference`: the power statement.

Everything is deterministic: bootstraps take an explicit ``seed`` (NumPy ``PCG64``).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy import stats as sps

FloatArray = NDArray[np.float64]


def _z(confidence: float) -> float:
    """Two-sided standard-normal quantile: z such that P(|Z| ≤ z) = confidence."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    return NormalDist().inv_cdf(1 - (1 - confidence) / 2)


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    confidence: float

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    @property
    def width(self) -> float:
        return self.high - self.low


# ---------------------------------------------------------------------------------------------
# Proportions
# ---------------------------------------------------------------------------------------------


def wilson_interval(successes: int, n: int, confidence: float = 0.95) -> Interval:
    """Wilson score interval (Wilson 1927; Agresti & Coull 1998).

    With p̂ = x/n and z the two-sided normal quantile::

        centre = (p̂ + z²/2n) / (1 + z²/n)
        half   = z / (1 + z²/n) · √(p̂(1 − p̂)/n + z²/4n²)

    Unlike the Wald interval it stays inside [0, 1] and keeps near-nominal coverage at small n
    and extreme p̂. ``estimate`` is p̂ (not the centre).
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be in [0, n]")
    z = _z(confidence)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z / denom * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    # Exact algebra puts the bounds at 0 / 1 for x = 0 / n and around p̂ otherwise; clamp so
    # floating-point rounding cannot break that.
    low = 0.0 if successes == 0 else min(p, max(0.0, centre - half))
    high = 1.0 if successes == n else max(p, min(1.0, centre + half))
    return Interval(p, low, high, confidence)


# ---------------------------------------------------------------------------------------------
# Paired binary outcomes: exact McNemar, Holm
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class McNemarResult:
    b: int  # A correct, B wrong
    c: int  # A wrong, B correct
    p_value: float

    @property
    def n_discordant(self) -> int:
        return self.b + self.c


def _binom_half_cdf(k: int, n: int) -> float:
    """P(X ≤ k) for X ~ Binomial(n, 1/2), exactly (integer arithmetic, then one division)."""
    if k < 0:
        return 0.0
    return sum(math.comb(n, i) for i in range(min(k, n) + 1)) / (1 << n)


def mcnemar_exact_counts(b: int, c: int) -> McNemarResult:
    """Exact McNemar test from the discordant counts.

    Under H0 (equal accuracy) b | b + c ~ Binomial(b + c, 1/2); the two-sided p-value is
    min(1, 2 · P(X ≤ min(b, c))), the same as ``scipy.stats.binomtest(b, b + c).pvalue`` and
    ``statsmodels``' ``mcnemar(exact=True)``. No discordant pairs → p = 1.
    """
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n = b + c
    p = 1.0 if n == 0 else min(1.0, 2 * _binom_half_cdf(min(b, c), n))
    return McNemarResult(b, c, p)


def mcnemar_exact(a_correct: Sequence[bool], b_correct: Sequence[bool]) -> McNemarResult:
    """Exact McNemar test for two arms scored on the same items (paired by position)."""
    if len(a_correct) != len(b_correct):
        raise ValueError("length mismatch")
    b = sum(bool(x) and not bool(y) for x, y in zip(a_correct, b_correct, strict=True))
    c = sum(not bool(x) and bool(y) for x, y in zip(a_correct, b_correct, strict=True))
    return mcnemar_exact_counts(b, c)


def holm_adjust(pvalues: Sequence[float]) -> list[float]:
    """Holm–Bonferroni step-down adjusted p-values (Holm 1979), in the input order.

    Sort ascending p₍₁₎ ≤ … ≤ p₍ₘ₎; p̃₍ᵢ₎ = max_{j ≤ i} min(1, (m − j + 1) · p₍ⱼ₎). Reject H₍ᵢ₎
    at family-wise level α iff p̃₍ᵢ₎ ≤ α. Matches ``statsmodels`` ``multipletests(…, "holm")``.
    """
    m = len(pvalues)
    if any(not 0 <= p <= 1 for p in pvalues):
        raise ValueError("p-values must be in [0, 1]")
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


# ---------------------------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float  # the statistic on the original sample
    low: float
    high: float
    se: float  # standard deviation of the bootstrap distribution
    confidence: float
    n_resamples: int
    seed: int

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


def _as_float_array(values: Sequence[float] | FloatArray) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("need a non-empty 1-D sample")
    return arr


def _bootstrap_means(
    values: FloatArray, n_resamples: int, seed: int, chunk: int = 2000
) -> FloatArray:
    """Means of ``n_resamples`` with-replacement resamples (seeded, chunked to bound memory)."""
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    rng = np.random.Generator(np.random.PCG64(seed))
    n = values.size
    out = np.empty(n_resamples, dtype=np.float64)
    for start in range(0, n_resamples, chunk):
        stop = min(start + chunk, n_resamples)
        idx = rng.integers(0, n, size=(stop - start, n))
        out[start:stop] = values[idx].mean(axis=1)
    return out


def _percentile_result(
    estimate: float, draws: FloatArray, confidence: float, seed: int
) -> BootstrapResult:
    alpha = 1 - confidence
    low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return BootstrapResult(
        estimate=estimate,
        low=float(low),
        high=float(high),
        se=float(draws.std(ddof=1)) if draws.size > 1 else 0.0,
        confidence=confidence,
        n_resamples=int(draws.size),
        seed=seed,
    )


def bootstrap_mean(
    values: Sequence[float] | FloatArray,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile bootstrap CI for a mean (Efron & Tibshirani 1993, ch. 13)."""
    _z(confidence)
    arr = _as_float_array(values)
    draws = _bootstrap_means(arr, n_resamples, seed)
    return _percentile_result(float(arr.mean()), draws, confidence, seed)


def paired_bootstrap_diff(
    a: Sequence[float] | FloatArray,
    b: Sequence[float] | FloatArray,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapResult:
    """Paired percentile bootstrap CI for mean(a − b).

    Items (pairs) are resampled together, so the correlation between arms on the same question
    is kept (the variance reduction of pairing). Pass 0/1 values for an accuracy difference, or
    tokens / latency for a cost difference.
    """
    _z(confidence)
    xa, xb = _as_float_array(a), _as_float_array(b)
    if xa.size != xb.size:
        raise ValueError("length mismatch")
    diff = xa - xb
    draws = _bootstrap_means(diff, n_resamples, seed)
    return _percentile_result(float(diff.mean()), draws, confidence, seed)


# ---------------------------------------------------------------------------------------------
# Cluster-robust standard errors
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ClusterResult:
    estimate: float
    se: float  # CR1 cluster-robust standard error
    low: float
    high: float
    confidence: float
    n: int
    n_clusters: int
    df: int  # G − 1, the degrees of freedom of the t reference distribution
    naive_se: float  # iid standard error s/√n, for comparison
    dist: Literal["t", "normal"]

    @property
    def design_effect(self) -> float:
        """(clustered SE / naive SE)²: how much clustering inflates the variance."""
        return (self.se / self.naive_se) ** 2 if self.naive_se else math.nan

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


def cluster_robust_mean(
    values: Sequence[float] | FloatArray,
    clusters: Sequence[Hashable],
    *,
    confidence: float = 0.95,
    dist: Literal["t", "normal"] = "t",
) -> ClusterResult:
    """Mean with a cluster-robust (CR1) standard error.

    This is OLS of y on a constant with the Liang–Zeger sandwich variance. With residuals
    eᵢ = yᵢ − ȳ, cluster sums S_g = Σ_{i∈g} eᵢ, n items, G clusters and k = 1 regressor::

        V̂_CR1 = G/(G − 1) · (n − 1)/(n − k) · Σ_g S_g² / n²,   SE = √V̂

    identical to ``statsmodels`` ``OLS(y, 1).fit(cov_type="cluster")`` (whose default CR1
    correction is exactly this factor). The CI uses t with G − 1 degrees of freedom by default
    (Cameron & Miller 2015, §VI; Stata's convention), or the normal (statsmodels' default).
    See Miller (2024, arXiv 2411.00640) for why eval SEs should be clustered.
    """
    z_or_t_conf = _z(confidence)
    y = _as_float_array(values)
    if len(clusters) != y.size:
        raise ValueError("length mismatch")
    groups: dict[Hashable, int] = {}
    codes = np.fromiter((groups.setdefault(g, len(groups)) for g in clusters), dtype=np.int64)
    n, n_groups, k = y.size, len(groups), 1
    if n_groups < 2:
        raise ValueError("need at least two clusters")
    mean = float(y.mean())
    resid = y - mean
    sums = np.bincount(codes, weights=resid, minlength=n_groups)
    correction = n_groups / (n_groups - 1) * (n - 1) / (n - k)
    se = math.sqrt(correction * float(np.sum(sums**2)) / n**2)
    naive_se = float(y.std(ddof=1)) / math.sqrt(n) if n > 1 else 0.0
    df = n_groups - 1
    crit = float(sps.t.ppf(1 - (1 - confidence) / 2, df)) if dist == "t" else z_or_t_conf
    return ClusterResult(
        estimate=mean,
        se=se,
        low=mean - crit * se,
        high=mean + crit * se,
        confidence=confidence,
        n=n,
        n_clusters=n_groups,
        df=df,
        naive_se=naive_se,
        dist=dist,
    )


def cluster_robust_paired_diff(
    a: Sequence[float] | FloatArray,
    b: Sequence[float] | FloatArray,
    clusters: Sequence[Hashable],
    *,
    confidence: float = 0.95,
    dist: Literal["t", "normal"] = "t",
) -> ClusterResult:
    """Cluster-robust CI for mean(a − b) over paired items (e.g. 0/1 correctness of two arms):
    :func:`cluster_robust_mean` of the per-item differences dᵢ = aᵢ − bᵢ."""
    xa, xb = _as_float_array(a), _as_float_array(b)
    if xa.size != xb.size:
        raise ValueError("length mismatch")
    return cluster_robust_mean(xa - xb, clusters, confidence=confidence, dist=dist)


# ---------------------------------------------------------------------------------------------
# Inter-rater agreement
# ---------------------------------------------------------------------------------------------


def _codes(
    r1: Sequence[str], r2: Sequence[str]
) -> tuple[NDArray[np.int64], NDArray[np.int64], int]:
    if len(r1) != len(r2):
        raise ValueError("length mismatch")
    if not r1:
        raise ValueError("no rated items")
    labels = sorted(set(r1) | set(r2))
    index = {label: i for i, label in enumerate(labels)}
    c1 = np.array([index[x] for x in r1], dtype=np.int64)
    c2 = np.array([index[x] for x in r2], dtype=np.int64)
    return c1, c2, len(labels)


def _chance_corrected(
    c1: NDArray[np.int64], c2: NDArray[np.int64], n_labels: int
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """(p_o, κ, π) for rows of label codes (2-D: one resample per row; 1-D: one sample).

    p_o = share of agreeing items; Cohen: p_e = Σ_k p₁ₖ p₂ₖ (each rater's own marginals);
    Scott: p_e = Σ_k ((p₁ₖ + p₂ₖ)/2)² (pooled marginals); statistic = (p_o − p_e)/(1 − p_e),
    NaN when p_e = 1 (both raters used one and the same label throughout).
    """
    c1, c2 = np.atleast_2d(c1), np.atleast_2d(c2)
    po = (c1 == c2).mean(axis=1)
    pe_cohen = np.zeros(c1.shape[0])
    pe_scott = np.zeros(c1.shape[0])
    for k in range(n_labels):
        p1, p2 = (c1 == k).mean(axis=1), (c2 == k).mean(axis=1)
        pe_cohen += p1 * p2
        pe_scott += ((p1 + p2) / 2) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = np.where(pe_cohen < 1, (po - pe_cohen) / (1 - pe_cohen), np.nan)
        pi = np.where(pe_scott < 1, (po - pe_scott) / (1 - pe_scott), np.nan)
    return po, kappa, pi


def percent_agreement(r1: Sequence[str], r2: Sequence[str]) -> float:
    c1, c2, _ = _codes(r1, r2)
    return float((c1 == c2).mean())


def cohens_kappa(r1: Sequence[str], r2: Sequence[str]) -> float:
    """Cohen's κ (Cohen 1960) for two raters over nominal labels; NaN when undefined."""
    c1, c2, n_labels = _codes(r1, r2)
    return float(_chance_corrected(c1, c2, n_labels)[1][0])


def scotts_pi(r1: Sequence[str], r2: Sequence[str]) -> float:
    """Scott's π (Scott 1955): like κ but chance agreement from the pooled label distribution.
    For two raters it equals Fleiss' κ."""
    c1, c2, n_labels = _codes(r1, r2)
    return float(_chance_corrected(c1, c2, n_labels)[2][0])


@dataclass(frozen=True)
class AgreementResult:
    n: int  # items compared (after exclusions)
    n_excluded: int  # items where either rater used an excluded label (e.g. "unsure")
    labels: tuple[str, ...]
    percent_agreement: Interval  # Wilson CI
    kappa: Interval  # percentile bootstrap CI
    pi: Interval  # percentile bootstrap CI
    n_resamples: int
    n_valid_resamples: int  # resamples where κ and π were defined (p_e < 1)
    seed: int


def agreement(
    r1: Sequence[str],
    r2: Sequence[str],
    *,
    exclude: Sequence[str] = ("unsure",),
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> AgreementResult:
    """Two-rater agreement over nominal labels (e.g. correct / partial / incorrect).

    Items where either rater chose a label in ``exclude`` are dropped first. Reports percent
    agreement (Wilson CI), Cohen's κ and Scott's π, each with a seeded percentile bootstrap CI
    over items (resamples where the statistic is undefined are skipped and counted).
    Raw agreement overstates chance-corrected agreement, hence both.
    """
    _z(confidence)
    if n_resamples < 1:
        raise ValueError("n_resamples must be >= 1")
    if len(r1) != len(r2):
        raise ValueError("length mismatch")
    skip = set(exclude)
    kept = [(x, y) for x, y in zip(r1, r2, strict=True) if x not in skip and y not in skip]
    if not kept:
        raise ValueError("no items left after exclusions")
    k1 = [x for x, _ in kept]
    k2 = [y for _, y in kept]
    c1, c2, n_labels = _codes(k1, k2)
    n = c1.size
    _, kappa, pi = _chance_corrected(c1, c2, n_labels)

    rng = np.random.Generator(np.random.PCG64(seed))
    idx = rng.integers(0, n, size=(n_resamples, n))
    _, boot_kappa, boot_pi = _chance_corrected(c1[idx], c2[idx], n_labels)
    valid = ~(np.isnan(boot_kappa) | np.isnan(boot_pi))
    alpha = 1 - confidence

    def interval(estimate: float, draws: FloatArray) -> Interval:
        if not draws.size:
            return Interval(estimate, math.nan, math.nan, confidence)
        low, high = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
        return Interval(estimate, float(low), float(high), confidence)

    agree = int(np.sum(c1 == c2))
    return AgreementResult(
        n=n,
        n_excluded=len(r1) - n,
        labels=tuple(sorted(set(k1) | set(k2))),
        percent_agreement=wilson_interval(agree, n, confidence),
        kappa=interval(float(kappa[0]), boot_kappa[valid]),
        pi=interval(float(pi[0]), boot_pi[valid]),
        n_resamples=n_resamples,
        n_valid_resamples=int(valid.sum()),
        seed=seed,
    )


# ---------------------------------------------------------------------------------------------
# Power for paired binary comparisons
# ---------------------------------------------------------------------------------------------


def _check_power_args(n: int, discordance: float, delta: float, alpha: float) -> None:
    if n < 1:
        raise ValueError("n must be >= 1")
    if not 0 < discordance <= 1:
        raise ValueError("discordance must be in (0, 1]")
    if not 0 <= delta <= discordance:
        raise ValueError("need 0 <= delta <= discordance")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")


@functools.lru_cache(maxsize=64)
def _critical_counts(n: int, alpha: float) -> tuple[int, ...]:
    """For each d = 0…n, the largest k with 2·P(X ≤ k) ≤ α under X ~ Bin(d, 1/2) (−1 if none):
    the exact McNemar test with d discordant pairs rejects iff min(b, d − b) ≤ k."""
    out: list[int] = []
    for d in range(n + 1):
        total, cum, crit = 1 << d, 0, -1
        for k in range(d // 2 + 1):
            cum += math.comb(d, k)
            if 2 * cum > alpha * total:
                break
            crit = k
        out.append(crit)
    return tuple(out)


def mcnemar_power(
    n: int,
    discordance: float,
    delta: float,
    *,
    alpha: float = 0.05,
    method: Literal["normal", "exact"] = "normal",
) -> float:
    """Power of a two-sided McNemar test for n pairs.

    ``discordance`` ψ = p₁₀ + p₀₁ is the share of questions the two arms disagree on; ``delta``
    δ = p₁₀ − p₀₁ is the accuracy difference. ``normal``: Connor (1987),
    power = Φ((δ√n − z_{α/2}√ψ) / √(ψ − δ²)). ``exact``: the exact conditional test's power,
    summing over the discordant count D ~ Bin(n, ψ) and b | D ~ Bin(D, (ψ + δ)/2ψ), rejecting
    when 2 · P(X ≤ min(b, D − b)) ≤ α under Bin(D, 1/2).
    """
    _check_power_args(n, discordance, delta, alpha)
    psi = discordance
    if method == "normal":
        denom = math.sqrt(max(psi - delta * delta, 1e-300))
        z_alpha = NormalDist().inv_cdf(1 - alpha / 2)
        return NormalDist().cdf((delta * math.sqrt(n) - z_alpha * math.sqrt(psi)) / denom)
    d = np.arange(n + 1)
    crit = np.array(_critical_counts(n, alpha))
    q = (psi + delta) / (2 * psi)
    reject = np.where(crit >= 0, sps.binom.cdf(crit, d, q) + sps.binom.sf(d - crit - 1, d, q), 0.0)
    return float(np.sum(sps.binom.pmf(d, n, psi) * reject))


def min_detectable_difference(
    n: int,
    discordance: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    method: Literal["normal", "exact"] = "normal",
    tol: float = 1e-6,
) -> float:
    """Smallest accuracy difference δ a two-sided McNemar test detects with the given power,
    for n paired questions and discordance rate ψ (bisection on :func:`mcnemar_power`, which
    increases in δ). Raises if even δ = ψ (all disagreements one way) is underpowered.

    E.g. n = 250, ψ = 0.20–0.30, α = 0.05, 80% power → δ ≈ 8–10 pp.
    """
    if not 0 < power < 1:
        raise ValueError("power must be in (0, 1)")
    _check_power_args(n, discordance, 0.0, alpha)
    if mcnemar_power(n, discordance, discordance, alpha=alpha, method=method) < power:
        raise ValueError("no difference up to the discordance rate reaches that power")
    lo, hi = 0.0, discordance
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if mcnemar_power(n, discordance, mid, alpha=alpha, method=method) >= power:
            hi = mid
        else:
            lo = mid
    return hi
