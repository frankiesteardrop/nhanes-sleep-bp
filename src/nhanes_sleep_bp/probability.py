"""Phase 2: probability, conditional probability and probability distributions.

Every probability is an *empirical* probability: the chance that one adult,
drawn at random, has the event. Drawing from the analytic sample gives the
unweighted version; drawing in proportion to the survey weight (i.e. from the
population the sample represents) gives the weighted version.
"""
import math

import numpy as np
import pandas as pd

from . import config
from . import wstats as ws

N_BINOM = 20              # size of each equal-size subsample (requirement A2)
N_REPEAT = 500            # re-partitions used to stabilise the dispersion ratio


def _save(df, name):
    config.TABLE_DIR2.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLE_DIR2 / f"{name}.csv", index=False)
    return df


def events(a):
    """Indicator (0/1) columns for the events used throughout Phase 2."""
    e = pd.DataFrame(index=a.index)
    e["H"] = a["htn"]                                           # hypertension
    e["S"] = (a["sleep_cat"] == config.SLEEP_LABELS[0]).astype(float)   # short sleep
    e["R"] = (a["sleep_cat"] == config.SLEEP_LABELS[1]).astype(float)   # recommended
    e["L"] = (a["sleep_cat"] == config.SLEEP_LABELS[2]).astype(float)   # long sleep
    e["T"] = (a["sbp"] >= config.HTN_SBP).astype(float)         # measured SBP >= 130
    e["W"] = (a["sex"] == "Women").astype(float)
    return e


def p(x, w=None):
    """Empirical probability of an indicator (unweighted, or weighted if w is given)."""
    return ws.mean(x, w)


# --------------------------------------------------------------------------
# Tasks 2-4: marginal, joint, conditional probabilities and independence
# --------------------------------------------------------------------------
def joint_table(a, e):
    """2 x 3 table: hypertension by sleep category, as counts and probabilities."""
    rows = []
    w = a["wt_mec"]
    for cat, key in zip(config.SLEEP_LABELS, ["S", "R", "L"]):
        for h in (1, 0):
            both = e[key] * (e["H"] == h)
            rows.append({"sleep_cat": cat, "htn": h, "n": int(both.sum()),
                         "p_joint": p(both), "p_joint_w": p(both, w),
                         "p_product": p(e[key]) * p(e["H"] == h),
                         "p_product_w": p(e[key], w) * p(e["H"] == h, w)})
    return _save(pd.DataFrame(rows), "t1_joint_htn_sleep")


def conditional(a, e):
    """P(H | group) for sleep, sex, age group and age x sex (requirement A1)."""
    w = a["wt_mec"]
    groups = [("All adults", pd.Series(True, index=a.index))]
    groups += [(f"Sleep: {c}", a["sleep_cat"] == c) for c in config.SLEEP_LABELS]
    groups += [(f"Sex: {s}", a["sex"] == s) for s in ["Men", "Women"]]
    groups += [(f"Age: {g}", a["age_group"] == g) for g in config.AGE_LABELS]
    groups += [(f"Age x sex: {g}, {s}", (a["age_group"] == g) & (a["sex"] == s))
               for g in config.AGE_LABELS for s in ["Men", "Women"]]
    rows = []
    for label, m in groups:
        rows.append({"group": label, "n": int(m.sum()), "n_htn": int(e.loc[m, "H"].sum()),
                     "p_group": p(m.astype(float)), "p_group_w": p(m.astype(float), w),
                     "p_htn": p(e.loc[m, "H"]), "p_htn_w": p(e.loc[m, "H"], w[m]),
                     "p_t": p(e.loc[m, "T"]), "p_t_w": p(e.loc[m, "T"], w[m])})
    return _save(pd.DataFrame(rows), "t2_conditional_probabilities")


def independence(a, e):
    """Compare P(H and C) with P(H)P(C), overall and within age groups (weighted)."""
    rows = []
    strata = [("All ages", a.index)] + [(g, a.index[a["age_group"] == g]) for g in config.AGE_LABELS]
    for sname, idx in strata:
        w = a.loc[idx, "wt_mec"]
        ph = p(e.loc[idx, "H"], w)
        for cat, key in zip(config.SLEEP_LABELS, ["S", "R", "L"]):
            pc = p(e.loc[idx, key], w)
            pj = p(e.loc[idx, key] * e.loc[idx, "H"], w)
            rows.append({"age_stratum": sname, "sleep_cat": cat, "p_h": ph, "p_c": pc,
                         "p_joint": pj, "p_product": ph * pc, "p_h_given_c": pj / pc,
                         "ratio": (pj / pc) / ph})
    # a pair that should look independent: sex and sleep category
    w = a["wt_mec"]
    for cat, key in zip(config.SLEEP_LABELS, ["S", "R", "L"]):
        pw, pc = p(e["W"], w), p(e[key], w)
        pj = p(e["W"] * e[key], w)
        rows.append({"age_stratum": "Sex (women) x sleep", "sleep_cat": cat, "p_h": pw, "p_c": pc,
                     "p_joint": pj, "p_product": pw * pc, "p_h_given_c": pj / pc, "ratio": (pj / pc) / pw})
    return _save(pd.DataFrame(rows), "t3_independence")


def total_probability(a, e):
    """Law of total probability, P(H) = sum_g P(H|g) P(g), with sample vs population age mix.

    It explains requirement A4: the weighted and unweighted P(H) differ mostly
    because the age mix P(g) differs, not because P(H|g) differs.
    """
    w = a["wt_mec"]
    rows = []
    for g in config.AGE_LABELS:
        m = a["age_group"] == g
        rows.append({"age_group": g, "p_g": p(m.astype(float)), "p_g_w": p(m.astype(float), w),
                     "p_h_g": p(e.loc[m, "H"]), "p_h_g_w": p(e.loc[m, "H"], w[m])})
    t = pd.DataFrame(rows)
    summary = {
        "p_h": p(e["H"]), "p_h_w": p(e["H"], w),
        "sample_mix_sample_rates": float((t["p_g"] * t["p_h_g"]).sum()),
        "pop_mix_sample_rates": float((t["p_g_w"] * t["p_h_g"]).sum()),
        "pop_mix_pop_rates": float((t["p_g_w"] * t["p_h_g_w"]).sum()),
    }
    _save(t, "t4_total_probability_age")
    return t, summary


def weights_vs_frequency(a, e):
    """Requirement A4: the same probabilities with and without the survey weight."""
    w = a["wt_mec"]
    items = [("P(H)", e["H"], None), ("P(T): SBP >= 130", e["T"], None),
             ("P(S): short sleep", e["S"], None), ("P(L): long sleep", e["L"], None),
             ("P(age 60+)", (a["age"] >= 60).astype(float), None),
             ("P(H | S)", e["H"], e["S"] == 1), ("P(H | R)", e["H"], e["R"] == 1),
             ("P(H | L)", e["H"], e["L"] == 1), ("P(S | H)", e["S"], e["H"] == 1)]
    rows = []
    for label, x, cond in items:
        m = pd.Series(True, index=a.index) if cond is None else cond
        rows.append({"probability": label, "unweighted": p(x[m]), "weighted": p(x[m], w[m])})
    t = pd.DataFrame(rows)
    t["difference"] = t["weighted"] - t["unweighted"]
    return _save(t, "t5_weighted_vs_unweighted")


# --------------------------------------------------------------------------
# Task 5 / A2: binomial model for the count of adults with SBP >= 130
# --------------------------------------------------------------------------
def binom_pmf(k, n, prob):
    return math.comb(n, k) * prob ** k * (1 - prob) ** (n - k)


def _blocks(groups, rng, n=N_BINOM):
    """Shuffle each group of row positions and cut it into disjoint blocks of n people.

    Returns an array of shape (number of blocks, n); leftover people are unused.
    """
    out = []
    for pos in groups:
        pos = rng.permutation(pos)
        m = len(pos) // n
        out.append(pos[:m * n].reshape(m, n))
    return np.vstack(out)


def binomial_check(a, e, seed=config.RANDOM_SEED):
    """Count K = #(SBP >= 130) in subsamples of 20 built in three ways.

    random   : people drawn at random from the whole sample   -> binomial expected
    by PSU   : all 20 from the same primary sampling unit      -> clustering
    by age   : all 20 from the same age group                  -> p not constant
    """
    t = e["T"].to_numpy()
    rowpos = pd.Series(np.arange(len(a)), index=a.index)
    psu_key = a["strata"].astype(str) + "-" + a["psu"].astype(str)
    groups = {
        "random": [rowpos.to_numpy()],
        "same PSU": [rowpos[g.index].to_numpy() for _, g in a.groupby(psu_key)],
        "same age group": [rowpos[g.index].to_numpy() for _, g in a.groupby("age_group", observed=True)],
    }
    p_hat = float(t.mean())
    rng = np.random.default_rng(seed)
    rows, counts = [], {}
    for name, grp in groups.items():
        ratios, first = [], None
        for r in range(N_REPEAT):
            ks = t[_blocks(grp, rng)].sum(axis=1)
            ratios.append(ks.var(ddof=1) / (N_BINOM * p_hat * (1 - p_hat)))
            if first is None:
                first = ks
        counts[name] = first
        rows.append({"scheme": name, "n_per_subsample": N_BINOM, "n_subsamples": len(first),
                     "p_hat": p_hat, "mean_k": first.mean(), "var_k": first.var(ddof=1),
                     "binom_mean": N_BINOM * p_hat, "binom_var": N_BINOM * p_hat * (1 - p_hat),
                     "dispersion": float(np.mean(ratios)),
                     "dispersion_lo": float(np.percentile(ratios, 2.5)),
                     "dispersion_hi": float(np.percentile(ratios, 97.5))})
    summary = _save(pd.DataFrame(rows), "t6_binomial_check")

    k = np.arange(N_BINOM + 1)
    pmf = pd.DataFrame({"k": k, "binomial": [binom_pmf(int(x), N_BINOM, p_hat) for x in k]})
    for name, ks in counts.items():
        pmf[name] = [np.mean(ks == x) for x in k]
    _save(pmf, "t7_binomial_pmf")

    # within each age group, K should follow its own binomial
    within = []
    for g, sub in a.groupby("age_group", observed=True):
        pg = float(e.loc[sub.index, "T"].mean())
        ks = t[_blocks([rowpos[sub.index].to_numpy()], rng)].sum(axis=1)
        within.append({"age_group": g, "p_hat": pg, "n_subsamples": len(ks), "mean_k": ks.mean(),
                       "var_k": ks.var(ddof=1), "binom_var": N_BINOM * pg * (1 - pg),
                       "dispersion": ks.var(ddof=1) / (N_BINOM * pg * (1 - pg))})
    _save(pd.DataFrame(within), "t8_binomial_within_age")
    return summary, pmf, counts, pd.DataFrame(within)


# --------------------------------------------------------------------------
# Task 6 / A3: shape of the SBP distribution and the normal approximation
# --------------------------------------------------------------------------
def _norm_cdf(z):
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def normal_check(a):
    rows, tails = [], []
    variables = {"SBP (mmHg)": a["sbp"], "log SBP": np.log(a["sbp"]), "DBP (mmHg)": a["dbp"],
                 "BMI (kg/m2)": a["bmi"].dropna()}
    for name, x in variables.items():
        x = x.to_numpy(float)
        mu, sd = x.mean(), x.std(ddof=1)
        z = (x - mu) / sd
        q1, q3 = np.percentile(x, [25, 75])
        iqr = q3 - q1
        rows.append({"variable": name, "n": len(x), "mean": mu, "sd": sd, "median": float(np.median(x)),
                     "skewness": float(np.mean(z ** 3)), "excess_kurtosis": float(np.mean(z ** 4) - 3),
                     "within_1sd": np.mean(np.abs(z) < 1), "within_2sd": np.mean(np.abs(z) < 2),
                     "within_3sd": np.mean(np.abs(z) < 3),
                     "outliers_1_5iqr": int(np.sum((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr))),
                     "outliers_3iqr": int(np.sum((x < q1 - 3 * iqr) | (x > q3 + 3 * iqr)))})
    x = a["sbp"].to_numpy(float)
    mu, sd = x.mean(), x.std(ddof=1)
    lx = np.log(x)
    lmu, lsd = lx.mean(), lx.std(ddof=1)
    for c in [100, 120, 130, 140, 160, 180]:
        tails.append({"threshold": c, "empirical": float(np.mean(x >= c)),
                      "normal": 1 - _norm_cdf((c - mu) / sd),
                      "lognormal": 1 - _norm_cdf((math.log(c) - lmu) / lsd)})
    return _save(pd.DataFrame(rows), "t9_normal_shape"), _save(pd.DataFrame(tails), "t10_tail_probabilities")


# --------------------------------------------------------------------------
# Task 7: expected value and variance
# --------------------------------------------------------------------------
def expectations(a, e):
    w = a["wt_mec"]
    pmf = a["sleep_wd"].value_counts(normalize=True).sort_index()
    y, py = pmf.index.to_numpy(float), pmf.to_numpy(float)
    ey = float(np.sum(y * py))                      # E[Y] = sum y p(y)
    vy = float(np.sum((y - ey) ** 2 * py))          # Var[Y] = sum (y - E[Y])^2 p(y)
    ph = p(e["H"])
    rows = [
        {"variable": "Y = weekday sleep hours (discrete, SLD012)", "unit": "h",
         "expected": ey, "variance": vy, "sd": math.sqrt(vy),
         "expected_w": ws.mean(a["sleep_wd"], w), "sd_w": ws.sd(a["sleep_wd"], w)},
        {"variable": "I_H = 1 if hypertensive (Bernoulli)", "unit": "-",
         "expected": ph, "variance": ph * (1 - ph), "sd": math.sqrt(ph * (1 - ph)),
         "expected_w": p(e["H"], w), "sd_w": math.sqrt(p(e["H"], w) * (1 - p(e["H"], w)))},
        {"variable": "X = systolic BP (continuous)", "unit": "mmHg",
         "expected": a["sbp"].mean(), "variance": a["sbp"].var(ddof=0), "sd": a["sbp"].std(ddof=0),
         "expected_w": ws.mean(a["sbp"], w), "sd_w": ws.sd(a["sbp"], w)},
        {"variable": "K = #(SBP >= 130) among 20 (binomial)", "unit": "people",
         "expected": N_BINOM * p(e["T"]), "variance": N_BINOM * p(e["T"]) * (1 - p(e["T"])),
         "sd": math.sqrt(N_BINOM * p(e["T"]) * (1 - p(e["T"]))), "expected_w": np.nan, "sd_w": np.nan},
    ]
    pmf_t = pd.DataFrame({"y": pmf.index, "p": pmf.values})
    _save(pmf_t, "t11_sleep_pmf")
    return _save(pd.DataFrame(rows), "t12_expectation_variance"), pmf_t


# --------------------------------------------------------------------------
# Task 8: two random variables and covariance
# --------------------------------------------------------------------------
def covariances(a):
    w = a["wt_mec"]

    def wcov(x, y, ww):
        ok = x.notna() & y.notna()
        x, y, ww = x[ok], y[ok], ww[ok]
        mx, my = np.average(x, weights=ww), np.average(y, weights=ww)
        return float(np.average((x - mx) * (y - my), weights=ww))

    pairs = [("sbp", "age", "mmHg x years"), ("sbp", "sleep_avg", "mmHg x hours"),
             ("sbp", "bmi", "mmHg x kg/m2"), ("sbp", "dbp", "mmHg^2"), ("sleep_avg", "age", "hours x years")]
    rows = []
    for x, y, unit in pairs:
        ok = a[x].notna() & a[y].notna()
        rows.append({"x": x, "y": y, "unit": unit, "n": int(ok.sum()),
                     "cov": float(np.cov(a.loc[ok, x], a.loc[ok, y])[0, 1]),
                     "cov_w": wcov(a[x], a[y], w),
                     "sd_x": float(a.loc[ok, x].std()), "sd_y": float(a.loc[ok, y].std())})
    t = pd.DataFrame(rows)
    # Var(X - Y) = Var X + Var Y - 2 Cov(X, Y): pulse pressure = SBP - DBP
    vs, vd = a["sbp"].var(), a["dbp"].var()
    c = float(np.cov(a["sbp"], a["dbp"])[0, 1])
    pp = {"var_sbp": vs, "var_dbp": vd, "cov": c, "formula": vs + vd - 2 * c,
          "direct": float((a["sbp"] - a["dbp"]).var()), "mean_pp": float((a["sbp"] - a["dbp"]).mean())}
    return _save(t, "t13_covariance"), pp


# --------------------------------------------------------------------------
# Task 9: Bayes' theorem
# --------------------------------------------------------------------------
def bayes(a, e):
    w = a["wt_mec"]
    rows = []
    for key, cat in zip(["S", "R", "L"], config.SLEEP_LABELS):
        for lab, ww in [("unweighted", None), ("weighted", w)]:
            pc, ph = p(e[key], ww), p(e["H"], ww)
            m = e[key] == 1
            ph_c = p(e.loc[m, "H"], None if ww is None else ww[m])
            hm = e["H"] == 1
            direct = p(e.loc[hm, key], None if ww is None else ww[hm])
            rows.append({"sleep_cat": cat, "version": lab, "p_c": pc, "p_h_given_c": ph_c, "p_h": ph,
                         "bayes_p_c_given_h": ph_c * pc / ph, "direct_p_c_given_h": direct})
    return _save(pd.DataFrame(rows), "t14_bayes")


def run_all(a):
    e = events(a)
    out = {"events": e}
    out["joint"] = joint_table(a, e)
    out["cond"] = conditional(a, e)
    out["indep"] = independence(a, e)
    out["total"], out["total_summary"] = total_probability(a, e)
    out["wvf"] = weights_vs_frequency(a, e)
    out["binom"], out["binom_pmf"], out["binom_counts"], out["binom_within"] = binomial_check(a, e)
    out["normal"], out["tails"] = normal_check(a)
    out["expect"], out["sleep_pmf"] = expectations(a, e)
    out["cov"], out["pp"] = covariances(a)
    out["bayes"] = bayes(a, e)
    return out
