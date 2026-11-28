"""Statistics: hand-computed examples, properties, and scipy/statsmodels/sklearn checks."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
import statsmodels.api as sm
from scipy.stats import binomtest
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.contingency_tables import mcnemar as sm_mcnemar
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

from cardpilot.evaluation.stats import (
    agreement,
    bootstrap_mean,
    cluster_robust_mean,
    cluster_robust_paired_diff,
    cohens_kappa,
    holm_adjust,
    mcnemar_exact,
    mcnemar_exact_counts,
    mcnemar_power,
    min_detectable_difference,
    paired_bootstrap_diff,
    percent_agreement,
    scotts_pi,
    wilson_interval,
)

# ---------------------------------------------------------------------------------------------
# Wilson
# ---------------------------------------------------------------------------------------------


def test_wilson_45_of_50_by_hand() -> None:
    # p̂ = 0.9, z = 1.959964: centre = (0.9 + z²/100)/(1 + z²/50) = 0.871462,
    # half = z/(1 + z²/50)·√(0.09/50 + z²/10⁴) = 0.085064.
    ci = wilson_interval(45, 50)
    assert ci.estimate == 0.9
    assert ci.low == pytest.approx(0.786398, abs=1e-6)
    assert ci.high == pytest.approx(0.956524, abs=1e-6)


@pytest.mark.parametrize(("x", "n"), [(0, 10), (10, 10), (1, 3), (45, 50), (120, 250), (7, 41)])
@pytest.mark.parametrize("confidence", [0.9, 0.95, 0.99])
def test_wilson_matches_statsmodels(x: int, n: int, confidence: float) -> None:
    ci = wilson_interval(x, n, confidence)
    low, high = proportion_confint(x, n, alpha=1 - confidence, method="wilson")
    assert ci.low == pytest.approx(low, abs=1e-12)
    assert ci.high == pytest.approx(high, abs=1e-12)
    assert 0.0 <= ci.low <= ci.estimate <= ci.high <= 1.0


def test_wilson_rejects_bad_input() -> None:
    with pytest.raises(ValueError, match="positive"):
        wilson_interval(0, 0)
    with pytest.raises(ValueError, match="successes"):
        wilson_interval(6, 5)
    with pytest.raises(ValueError, match="confidence"):
        wilson_interval(1, 5, 1.0)


# ---------------------------------------------------------------------------------------------
# McNemar and Holm
# ---------------------------------------------------------------------------------------------


def test_mcnemar_b10_c2_by_hand() -> None:
    # P(X ≤ 2 | n=12, ½) = (1 + 12 + 66)/4096 = 79/4096; p = 2 · 79/4096 = 0.03857421875.
    result = mcnemar_exact_counts(10, 2)
    assert (result.b, result.c, result.n_discordant) == (10, 2, 12)
    assert result.p_value == 79 / 2048
    assert mcnemar_exact_counts(0, 0).p_value == 1.0
    assert mcnemar_exact_counts(3, 3).p_value == 1.0


def test_mcnemar_from_paired_outcomes() -> None:
    a = [True] * 30 + [True] * 10 + [False] * 2 + [False] * 8
    b = [True] * 30 + [False] * 10 + [True] * 2 + [False] * 8
    result = mcnemar_exact(a, b)
    assert (result.b, result.c) == (10, 2)
    assert result.p_value == pytest.approx(0.03857421875)
    with pytest.raises(ValueError, match="length"):
        mcnemar_exact([True], [True, False])


@pytest.mark.parametrize(("b", "c"), [(10, 2), (0, 5), (7, 7), (25, 11), (1, 0), (60, 40)])
def test_mcnemar_matches_scipy_and_statsmodels(b: int, c: int) -> None:
    p = mcnemar_exact_counts(b, c).p_value
    assert p == pytest.approx(binomtest(b, b + c, 0.5).pvalue, rel=1e-12)
    table = [[50, b], [c, 30]]
    assert p == pytest.approx(sm_mcnemar(table, exact=True).pvalue, rel=1e-12)


def test_holm_known_vector() -> None:
    # Sorted: 0.005·4 = 0.02, 0.01·3 = 0.03, 0.03·2 = 0.06, max(0.04·1, 0.06) = 0.06.
    assert holm_adjust([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert holm_adjust([]) == []
    assert holm_adjust([0.6, 0.9]) == [1.0, 1.0]
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        holm_adjust([1.5])


def test_holm_properties_and_statsmodels() -> None:
    rng = random.Random(11)
    for trial in range(300):
        m = rng.randint(1, 12)
        raw = [rng.random() ** rng.choice([1, 3]) for _ in range(m)]
        adjusted = holm_adjust(raw)
        assert all(a >= r for a, r in zip(adjusted, raw, strict=True))
        assert all(a <= 1.0 for a in adjusted)
        order = sorted(range(m), key=lambda i: raw[i])
        ranked = [adjusted[i] for i in order]
        assert ranked == sorted(ranked)  # monotone in the raw p-values
        if trial < 15:  # statsmodels' multipletests is slow (~25 ms a call here)
            expected = multipletests(raw, method="holm")[1]
            assert adjusted == pytest.approx(list(expected), abs=1e-12)


# ---------------------------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------------------------


def test_paired_bootstrap_is_seeded_and_contains_estimate() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(1000, 200, size=120)
    b = a - 50 + rng.normal(0, 30, size=120)  # strongly paired, true gap 50
    first = paired_bootstrap_diff(a, b, n_resamples=4000, seed=5)
    again = paired_bootstrap_diff(a, b, n_resamples=4000, seed=5)
    other = paired_bootstrap_diff(a, b, n_resamples=4000, seed=6)
    assert first == again
    assert first != other
    assert first.estimate == pytest.approx(float(np.mean(a - b)))
    assert first.contains(first.estimate)
    # The bootstrap SE approximates the analytic SE of a mean difference, sd(d)/√n.
    analytic = float(np.std(a - b, ddof=1) / math.sqrt(a.size))
    assert first.se == pytest.approx(analytic, rel=0.1)
    # Pairing helps: the unpaired spread of a and b is far larger than that of a − b.
    assert first.high - first.low < 0.2 * (bootstrap_mean(a, seed=1).high - bootstrap_mean(a).low)


def test_paired_bootstrap_accuracy_difference() -> None:
    a = [1.0] * 40 + [1.0] * 10 + [0.0] * 2 + [0.0] * 8
    b = [1.0] * 40 + [0.0] * 10 + [1.0] * 2 + [0.0] * 8
    result = paired_bootstrap_diff(a, b, n_resamples=5000, seed=0)
    assert result.estimate == pytest.approx(8 / 60)
    assert 0 < result.low < result.estimate < result.high
    with pytest.raises(ValueError, match="length"):
        paired_bootstrap_diff([1.0], [1.0, 0.0])
    with pytest.raises(ValueError, match="non-empty"):
        bootstrap_mean([])


# ---------------------------------------------------------------------------------------------
# Cluster-robust SEs
# ---------------------------------------------------------------------------------------------


def _statsmodels_cluster(y: np.ndarray, groups: np.ndarray, use_t: bool) -> tuple[float, ...]:
    fit = sm.OLS(y, np.ones(y.size)).fit(
        cov_type="cluster", cov_kwds={"groups": groups}, use_t=use_t
    )
    low, high = fit.conf_int()[0]
    return float(fit.params[0]), float(fit.bse[0]), float(low), float(high)


@pytest.mark.parametrize("seed", range(5))
def test_cluster_mean_matches_statsmodels(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n_groups = int(rng.integers(5, 40))
    groups = rng.integers(0, n_groups, size=250)
    effect = rng.normal(0, 0.15, size=n_groups)
    y = (rng.random(250) < np.clip(0.6 + effect[groups], 0, 1)).astype(float)
    labels = [f"template-{g}" for g in groups]  # arbitrary hashable keys
    t_result = cluster_robust_mean(y, labels)
    mean, se, low, high = _statsmodels_cluster(y, groups, use_t=True)
    assert t_result.estimate == pytest.approx(mean)
    assert t_result.se == pytest.approx(se, rel=1e-10)
    assert t_result.df == len(set(groups)) - 1
    assert (t_result.low, t_result.high) == pytest.approx((low, high), rel=1e-10)
    z_result = cluster_robust_mean(y, labels, dist="normal")
    _, _, z_low, z_high = _statsmodels_cluster(y, groups, use_t=False)
    assert (z_result.low, z_result.high) == pytest.approx((z_low, z_high), rel=1e-10)
    assert t_result.contains(t_result.estimate)


def test_cluster_se_by_hand_and_design_effect() -> None:
    # Two clusters, y = [1, 1, 0, 0]: ȳ = ½, cluster residual sums ±1,
    # V = G/(G−1) · Σ S_g² / n² = 2 · 2 / 16 = ¼ → SE = ½.
    result = cluster_robust_mean([1.0, 1.0, 0.0, 0.0], ["a", "a", "b", "b"])
    assert result.se == pytest.approx(0.5)
    assert result.naive_se == pytest.approx(math.sqrt(1 / 3) / 2)
    assert result.design_effect > 1  # perfectly clustered outcomes inflate the variance
    # Singleton clusters: CR1 = n/(n−1) · Σe²/n² = s²/n, the iid SE.
    y = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    singleton = cluster_robust_mean(y, list(range(6)))
    assert singleton.se == pytest.approx(singleton.naive_se)
    with pytest.raises(ValueError, match="two clusters"):
        cluster_robust_mean([1.0, 0.0], ["a", "a"])


def test_cluster_paired_diff_matches_statsmodels() -> None:
    rng = np.random.default_rng(42)
    groups = rng.integers(0, 20, size=200)
    a = (rng.random(200) < 0.7).astype(float)
    b = np.where(rng.random(200) < 0.85, a, 1 - a)
    result = cluster_robust_paired_diff(a, b, list(groups))
    mean, se, low, high = _statsmodels_cluster(a - b, groups, use_t=True)
    assert result.estimate == pytest.approx(mean)
    assert result.se == pytest.approx(se, rel=1e-10)
    assert (result.low, result.high) == pytest.approx((low, high), rel=1e-10)


# ---------------------------------------------------------------------------------------------
# Agreement
# ---------------------------------------------------------------------------------------------

# 2×2 table: (c, c) 20, (c, i) 5, (i, c) 10, (i, i) 15.
R1 = ["c"] * 20 + ["c"] * 5 + ["i"] * 10 + ["i"] * 15
R2 = ["c"] * 20 + ["i"] * 5 + ["c"] * 10 + ["i"] * 15


def test_kappa_pi_by_hand() -> None:
    # p_o = 0.7. Cohen p_e = 0.5·0.6 + 0.5·0.4 = 0.5 → κ = 0.4.
    # Scott pooled (0.55, 0.45): p_e = 0.505 → π = 0.195/0.495 = 0.393939…
    assert percent_agreement(R1, R2) == pytest.approx(0.7)
    assert cohens_kappa(R1, R2) == pytest.approx(0.4)
    assert scotts_pi(R1, R2) == pytest.approx(0.195 / 0.495)
    assert math.isnan(cohens_kappa(["c", "c"], ["c", "c"]))  # undefined: p_e = 1


def test_kappa_pi_match_sklearn_and_fleiss() -> None:
    rng = random.Random(5)
    labels = ["c", "p", "i"]
    for _ in range(100):
        n = rng.randint(10, 80)
        r1 = [rng.choice(labels) for _ in range(n)]
        r2 = [x if rng.random() < 0.6 else rng.choice(labels) for x in r1]
        assert cohens_kappa(r1, r2) == pytest.approx(cohen_kappa_score(r1, r2), abs=1e-12)
        table, _ = aggregate_raters(np.array([r1, r2]).T)
        assert scotts_pi(r1, r2) == pytest.approx(fleiss_kappa(table, method="fleiss"), abs=1e-12)


def test_agreement_excludes_unsure_and_bootstraps() -> None:
    r1 = [*R1, "unsure", "c"]
    r2 = [*R2, "c", "unsure"]
    result = agreement(r1, r2, n_resamples=3000, seed=1)
    assert result.n == 50
    assert result.n_excluded == 2
    assert result.labels == ("c", "i")
    assert result.kappa.estimate == pytest.approx(0.4)
    assert result.pi.estimate == pytest.approx(0.195 / 0.495)
    assert result.kappa.low < 0.4 < result.kappa.high
    assert result.pi.low < result.pi.estimate < result.pi.high
    assert result.percent_agreement.estimate == pytest.approx(0.7)
    assert result.n_valid_resamples == 3000
    assert agreement(r1, r2, n_resamples=3000, seed=1) == result
    assert agreement(r1, r2, n_resamples=3000, seed=2) != result
    with pytest.raises(ValueError, match="exclusions"):
        agreement(["unsure"], ["c"])


# ---------------------------------------------------------------------------------------------
# Power
# ---------------------------------------------------------------------------------------------


def test_power_statement_n250() -> None:
    # n ≈ 250 paired questions → ~80% power for 8–10 pp.
    for psi in (0.2, 0.25, 0.3):
        mdd = min_detectable_difference(250, psi)
        assert 0.075 < mdd < 0.10
        assert mcnemar_power(250, psi, mdd) == pytest.approx(0.8, abs=1e-4)
        exact = min_detectable_difference(250, psi, method="exact")
        assert abs(exact - mdd) < 0.01  # the exact test needs only slightly more
    assert min_detectable_difference(250, 0.2) == pytest.approx(0.0789, abs=5e-4)


def test_power_monotone_and_bounds() -> None:
    deltas = [0.0, 0.02, 0.05, 0.08, 0.12, 0.2]
    for method in ("normal", "exact"):
        powers = [mcnemar_power(250, 0.2, d, method=method) for d in deltas]
        assert powers == sorted(powers)
        assert powers[0] <= 0.05 + 1e-9  # size at most α under H0 (exact test is conservative)
    with pytest.raises(ValueError, match="delta"):
        mcnemar_power(100, 0.1, 0.2)
    with pytest.raises(ValueError, match="reaches"):
        min_detectable_difference(10, 0.05)


def test_exact_power_matches_simulation() -> None:
    n, psi, delta, alpha = 120, 0.25, 0.1, 0.05
    rng = np.random.default_rng(9)
    p10, p01 = (psi + delta) / 2, (psi - delta) / 2
    draws = rng.multinomial(n, [p10, p01, 1 - psi], size=4000)
    rejected = [mcnemar_exact_counts(int(b), int(c)).p_value <= alpha for b, c, _ in draws]
    simulated = float(np.mean(rejected))
    assert mcnemar_power(n, psi, delta, alpha=alpha, method="exact") == pytest.approx(
        simulated, abs=0.025
    )
