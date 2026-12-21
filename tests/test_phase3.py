"""Unit tests for the Phase 3 survey-inference code.

Most tests use tiny designs whose variance has a closed form, so the code is checked
against mathematics rather than against itself.
"""
import numpy as np
import pytest
from scipy import stats

from nhanes_sleep_bp import config, data, inference, survey as sv, wstats as ws


def _design(n_strata=4, psu_per=2, per_psu=6, seed=0):
    rng = np.random.default_rng(seed)
    strata, psu = [], []
    for h in range(n_strata):
        for j in range(psu_per):
            strata += [h + 1] * per_psu
            psu += [j + 1] * per_psu
    n = len(strata)
    return np.array(strata), np.array(psu), rng.uniform(0.5, 3, n), rng.normal(120, 15, n)


def test_srs_special_case_gives_textbook_variance():
    """Every person is their own PSU in one stratum, equal weights -> Var(mean) = s^2 / n."""
    y = np.random.default_rng(1).normal(size=40)
    D = sv.Design(np.ones(40), np.ones(40), np.arange(40))
    assert D.mean(y).var == pytest.approx(y.var(ddof=1) / 40)
    assert D.df == 39


def test_one_stratum_equal_clusters_equals_variance_of_cluster_means():
    """One stratum, m equal-size PSUs, equal weights: Var(mean) = s^2(PSU means) / m."""
    rng = np.random.default_rng(2)
    m, b = 6, 10
    y = rng.normal(size=m * b)
    psu = np.repeat(np.arange(m), b)
    D = sv.Design(np.ones(m * b), np.ones(m * b), psu)
    cm = y.reshape(m, b).mean(axis=1)
    assert D.mean(y).var == pytest.approx(cm.var(ddof=1) / m)
    assert D.df == m - 1


def test_domain_estimate_equals_subset_weighted_mean():
    strata, psu, w, y = _design()
    dom = y > 120
    D = sv.Design(w, strata, psu)
    assert D.mean(y, dom).value == pytest.approx(ws.mean(y[dom], w[dom]))


def test_difference_variance_uses_covariance():
    """Var(A - B) from joint linearization equals var(A) + var(B) - 2 cov(A, B)."""
    strata, psu, w, y = _design()
    D = sv.Design(w, strata, psu)
    a, b = D.mean(y, y > 120), D.mean(y, y <= 120)
    V = D.cov(np.column_stack([a.infl, b.infl]))
    assert (a - b).var == pytest.approx(V[0, 0] + V[1, 1] - 2 * V[0, 1])


def test_jackknife_and_taylor_agree_for_a_mean():
    strata, psu, w, y = _design(n_strata=8, per_psu=15, seed=3)
    D = sv.Design(w, strata, psu)
    Wj, scale = D.jackknife_weights()
    se_jk = sv.jackknife_se(sv.rep_mean(y, None, Wj), D.mean(y).value, scale)
    assert se_jk == pytest.approx(D.mean(y).se, rel=0.03)


def test_rao_wu_keeps_one_psu_per_stratum_and_is_unbiased():
    strata, psu, w, y = _design(n_strata=5)
    D = sv.Design(w, strata, psu)
    W = D.rao_wu_weights(4000, np.random.default_rng(4))
    # each replicate keeps exactly one of the two PSUs of every stratum, with doubled weights
    factors = W / w[:, None]
    assert set(np.unique(np.round(factors, 9))) == {0.0, 2.0}
    assert (W.mean(axis=1) / w) == pytest.approx(np.ones(len(w)), abs=0.08)
    th = sv.rep_mean(y, None, W)
    assert th.std(ddof=1) == pytest.approx(D.mean(y).se, rel=0.08)


def test_wald_with_one_contrast_is_squared_t():
    strata, psu, w, y = _design(n_strata=6, per_psu=10, seed=5)
    D = sv.Design(w, strata, psu)
    diff = D.mean(y, y > 120) - D.mean(y, y <= 120)
    res = D.wald([diff])
    assert res["F"] == pytest.approx(diff.t_stat() ** 2)
    assert res["p"] == pytest.approx(diff.p_value())


def test_log_and_ratio_delta_method():
    """SE of log(pA / pB) from ratio().log() equals the difference of log() contributions."""
    strata, psu, w, y = _design(seed=6)
    D = sv.Design(w, strata, psu)
    ind = (y > 120).astype(float)
    g = np.arange(len(y)) % 2 == 0                      # two domains that both contain events
    a, b = D.mean(ind, g), D.mean(ind, ~g)
    assert a.ratio(b).log().se == pytest.approx((a.log() - b.log()).se)


def test_korn_graubard_reduces_to_clopper_pearson_for_srs():
    """With an SRS design (df = n - 1, DEFF = 1) the KG interval is the exact binomial interval."""
    rng = np.random.default_rng(7)
    n = 200
    y = (rng.random(n) < 0.3).astype(float)
    D = sv.Design(np.ones(n), np.ones(n), np.arange(n))
    est = D.mean(y)
    est_var_srs = est.value * (1 - est.value) / (n - 1)       # Var from the design is p(1-p)/(n-1)
    assert est.var == pytest.approx(est_var_srs, rel=1e-9)
    lo, hi = sv.korn_graubard_ci(est, n)
    x = est.value * n
    # n_eff = n (n-1)/n * ... is capped at n; compare with CP at the capped effective size
    n_eff = min(est.value * (1 - est.value) / est.var, n)
    cp_lo = stats.beta.ppf(0.025, est.value * n_eff, n_eff - est.value * n_eff + 1)
    assert lo == pytest.approx(cp_lo)
    assert lo < est.value < hi
    assert abs(x - round(x)) < 1e-9


def test_logit_ci_stays_inside_unit_interval():
    strata, psu, w, _ = _design(seed=8)
    y = np.zeros(len(w)); y[:2] = 1
    D = sv.Design(w, strata, psu)
    lo, hi = sv.logit_ci(D.mean(y))
    assert 0 < lo < D.mean(y).value < hi < 1


def test_holm_adjustment():
    assert inference.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert inference.holm([0.5]) == pytest.approx([0.5])


def test_welch_anova_two_groups_equals_welch_t_squared():
    rng = np.random.default_rng(9)
    g1, g2 = rng.normal(0, 1, 40), rng.normal(0.5, 2, 60)
    F, df1, df2, p = inference.welch_anova([g1, g2])
    t = stats.ttest_ind(g1, g2, equal_var=False)
    assert F == pytest.approx(t.statistic ** 2)
    assert df2 == pytest.approx(t.df)
    assert p == pytest.approx(t.pvalue)


def test_weighted_quantile_matches_phase1_rule():
    rng = np.random.default_rng(10)
    x, w = rng.normal(size=200), rng.uniform(0.5, 2, 200)
    for q in (0.25, 0.5, 0.9):
        assert sv.weighted_quantile(x, q, w) == pytest.approx(ws.quantile(x, q, w))


def test_holm_family_of_planned_tests_is_two():
    assert inference.PAIRS[:2] == [(config.SLEEP_LABELS[0], config.SLEEP_LABELS[1]),
                                   (config.SLEEP_LABELS[2], config.SLEEP_LABELS[1])]


RAW = [config.DATA_RAW / f for f in ("DEMO_L.xpt", "BPXO_L.xpt", "SLQ_L.xpt", "BPQ_L.xpt", "BMX_L.xpt", "SMQ_L.xpt")]


@pytest.mark.skipif(not all(p.exists() for p in RAW), reason="raw NHANES files not downloaded")
def test_headline_numbers_match_phases_1_and_2():
    raw = data.load_raw()
    merged, _ = data.merge_files(raw)
    a, _ = data.analytic_flow(data.derive_variables(merged))
    a = a.reset_index(drop=True)
    assert len(a) == 5736
    D = sv.Design(a["wt_mec"], a["strata"], a["psu"])
    assert (D.n_strata, D.n_cluster, D.df) == (15, 30, 15)
    assert D.mean(a["htn"].to_numpy(float)).value == pytest.approx(0.4898, abs=5e-4)
    assert D.mean(a["sbp"].to_numpy(float)).value == pytest.approx(121.275, abs=5e-3)
