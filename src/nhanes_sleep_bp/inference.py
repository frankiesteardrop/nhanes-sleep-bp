"""Phase 3: sampling distributions, estimation, confidence intervals and tests.

Main analyses are *design-based* (weights + strata + PSUs, see survey.py). The
classical textbook versions (simple random sample, unweighted) are computed beside
them to show what the complex design changes. Every table is also saved as CSV.
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import config
from . import survey as sv
from . import wstats as ws

S, R, L = config.SLEEP_LABELS
PAIRS = [(S, R), (L, R), (L, S)]           # contrasts; the first two are the planned ones
OUTCOMES = {"sbp": "Mean systolic BP (mmHg)", "htn": "Hypertension prevalence"}


def _save(df, name):
    config.TABLE_DIR3.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLE_DIR3 / f"{name}.csv", index=False)
    return df


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def _domains(a):
    return {c: (a["sleep_cat"] == c).to_numpy() for c in config.SLEEP_LABELS}


# --------------------------------------------------------------------------
# Tasks 1 and A1: population estimates with design-based intervals
# --------------------------------------------------------------------------
def population_estimates(a, D):
    dom = _domains(a)
    groups = [("All adults", None)] + [(c, dom[c]) for c in config.SLEEP_LABELS]
    rows = []
    for label, m in groups:
        for var in ("sbp", "htn"):
            y = a[var].to_numpy(float)
            e = D.mean(y, m)
            n = D.n_in(y, m)
            xs = y[(np.ones(len(y), bool) if m is None else m) & ~np.isnan(y)]
            u_mean, u_sd = xs.mean(), xs.std(ddof=1)
            u_se = u_sd / np.sqrt(n)
            tcrit = stats.t.ppf(0.975, n - 1)
            lo, hi = e.ci()
            w = a["wt_mec"].to_numpy(float)[(np.ones(len(y), bool) if m is None else m) & ~np.isnan(y)]
            # weighted estimate, standard error that ignores strata/PSUs
            naive_w_se = float(np.sqrt(np.sum(w ** 2 * (xs - e.value) ** 2)) / w.sum())
            s2w = D.weighted_sd(y, m) ** 2
            row = {"group": label, "outcome": var, "n": n, "estimate": e.value, "se": e.se,
                   "ci_lo": lo, "ci_hi": hi, "cv_pct": 100 * e.se / e.value,
                   "unw_estimate": u_mean, "unw_se": u_se,
                   "unw_ci_lo": u_mean - tcrit * u_se, "unw_ci_hi": u_mean + tcrit * u_se,
                   "naive_w_se": naive_w_se, "deff": e.var / (s2w / n),
                   "n_eff": n / (e.var / (s2w / n)), "kish": ws.kish_deff(w)}
            if var == "htn":
                row["logit_lo"], row["logit_hi"] = sv.logit_ci(e)
                row["kg_lo"], row["kg_hi"] = sv.korn_graubard_ci(e, n)
            rows.append(row)
    return _save(pd.DataFrame(rows), "t2_population_estimates")


# --------------------------------------------------------------------------
# Task 2: sampling distribution and standard error by simulation
# --------------------------------------------------------------------------
def sampling_distribution(a, D, rng):
    """Draw simple random samples (with replacement) from the *population the NHANES
    sample represents* (people drawn with probability proportional to their weight)."""
    w = a["wt_mec"].to_numpy(float)
    pr = w / w.sum()
    sbp, htn = a["sbp"].to_numpy(float), a["htn"].to_numpy(float)
    mu, sigma = ws.mean(sbp, w), ws.sd(sbp, w)
    p_pop = ws.mean(htn, w)
    rows, store = [], {}
    for n in config.SIM_SIZES:
        idx = rng.choice(len(a), size=(config.SIM_REPS, n), p=pr)
        means = sbp[idx].mean(axis=1)
        props = htn[idx].mean(axis=1)
        store[n] = means
        rows.append({"n": n, "sd_mean_sim": means.std(ddof=1), "se_theory": sigma / np.sqrt(n),
                     "mean_of_means": means.mean(), "skew_means": stats.skew(means),
                     "sd_prop_sim": props.std(ddof=1), "se_prop_theory": np.sqrt(p_pop * (1 - p_pop) / n),
                     "mean_of_props": props.mean(),
                     "cover_mean": float(np.mean(np.abs(means - mu) <= 1.96 * sigma / np.sqrt(n)))})
    t = pd.DataFrame(rows)
    t.attrs.update(mu=mu, sigma=sigma, p_pop=p_pop, skew_pop=float(stats.skew(sbp)))
    _save(t, "t3_sampling_distribution")
    return t, store


# --------------------------------------------------------------------------
# Tasks 4-6, 9 and A2: two-group comparisons (planned and exploratory)
# --------------------------------------------------------------------------
def cohen_d(D, y, g1, g2):
    """Standardised mean difference: weighted mean difference / pooled weighted SD."""
    n1, n2 = D.n_in(y, g1), D.n_in(y, g2)
    s1, s2 = D.weighted_sd(y, g1), D.weighted_sd(y, g2)
    sp = np.sqrt(((n1 - 1) * s1 ** 2 + (n2 - 1) * s2 ** 2) / (n1 + n2 - 2))
    return (D.mean(y, g1).value - D.mean(y, g2).value) / sp, sp


def _cohen_h(p1, p2):
    return 2 * np.arcsin(np.sqrt(p1)) - 2 * np.arcsin(np.sqrt(p2))


def compare_groups(a, D, dom=None, label="All adults", save=True, outcomes=("sbp", "htn")):
    """Short vs recommended, long vs recommended, long vs short, for SBP and hypertension."""
    dom = _domains(a) if dom is None else dom
    rows = []
    for var in outcomes:
        y = a[var].to_numpy(float)
        for g1, g2 in PAIRS:
            m1, m2 = dom[g1], dom[g2]
            diff = D.mean(y, m1) - D.mean(y, m2)
            lo, hi = diff.ci()
            x1, x2 = y[m1 & ~np.isnan(y)], y[m2 & ~np.isnan(y)]
            r = {"stratum": label, "outcome": var, "g1": g1, "g2": g2,
                 "n1": len(x1), "n2": len(x2), "est1": D.mean(y, m1).value, "est2": D.mean(y, m2).value,
                 "diff": diff.value, "se": diff.se, "ci_lo": lo, "ci_hi": hi,
                 "t": diff.t_stat(), "p": diff.p_value(), "unw_diff": x1.mean() - x2.mean()}
            if var == "sbp":
                tt = stats.ttest_ind(x1, x2, equal_var=False)
                se_u = np.sqrt(x1.var(ddof=1) / len(x1) + x2.var(ddof=1) / len(x2))
                tc = stats.t.ppf(0.975, tt.df)
                r.update(unw_se=se_u, unw_ci_lo=r["unw_diff"] - tc * se_u, unw_ci_hi=r["unw_diff"] + tc * se_u,
                         unw_stat=tt.statistic, unw_p=tt.pvalue)
                d, sp = cohen_d(D, y, m1, m2)
                r.update(effect=d, effect_lo=lo / sp, effect_hi=hi / sp, pooled_sd=sp, effect_name="Cohen d")
            else:
                p1, p2 = x1.mean(), x2.mean()
                pp = np.concatenate([x1, x2]).mean()
                se_pool = np.sqrt(pp * (1 - pp) * (1 / len(x1) + 1 / len(x2)))
                se_u = np.sqrt(p1 * (1 - p1) / len(x1) + p2 * (1 - p2) / len(x2))
                z = (p1 - p2) / se_pool
                r.update(unw_se=se_u, unw_ci_lo=(p1 - p2) - 1.96 * se_u, unw_ci_hi=(p1 - p2) + 1.96 * se_u,
                         unw_stat=z, unw_p=float(2 * stats.norm.sf(abs(z))))
                e1, e2 = D.mean(y, m1), D.mean(y, m2)
                r.update(effect=_cohen_h(e1.value, e2.value), effect_name="Cohen h")
                pr_ = e1.ratio(e2).log()
                plo, phi = pr_.ci()
                r.update(pr=e1.value / e2.value, pr_lo=np.exp(plo), pr_hi=np.exp(phi), pr_p=pr_.p_value())
                orr = e1.logit() - e2.logit()
                olo, ohi = orr.ci()
                r.update(or_=np.exp(orr.value), or_lo=np.exp(olo), or_hi=np.exp(ohi))
            rows.append(r)
    t = pd.DataFrame(rows)
    # Holm adjustment across the three pairwise contrasts of each outcome
    t["p_holm"] = np.nan
    t["unw_p_holm"] = np.nan
    for var in outcomes:
        i = t.index[t["outcome"] == var]
        t.loc[i, "p_holm"] = holm(t.loc[i, "p"])
        t.loc[i, "unw_p_holm"] = holm(t.loc[i, "unw_p"])
    t["p_holm_primary"] = np.nan
    prim = t.index[(t["g1"] == S) & (t["g2"] == R)]
    if len(prim) == 2:                         # planned family: SBP and hypertension, short vs recommended
        t.loc[prim, "p_holm_primary"] = holm(t.loc[prim, "p"])
    if save:
        _save(t, "t5_two_group_comparisons")
    return t


# --------------------------------------------------------------------------
# Tasks 8-9 and A3: one-way ANOVA, three or more groups
# --------------------------------------------------------------------------
def welch_anova(groups):
    k = len(groups)
    n = np.array([len(g) for g in groups], float)
    m = np.array([g.mean() for g in groups])
    v = np.array([g.var(ddof=1) for g in groups])
    w = n / v
    mw = np.sum(w * m) / w.sum()
    a_ = np.sum(w * (m - mw) ** 2) / (k - 1)
    lam = np.sum((1 - w / w.sum()) ** 2 / (n - 1))
    b_ = 1 + 2 * (k - 2) / (k ** 2 - 1) * lam
    F = a_ / b_
    df2 = (k ** 2 - 1) / (3 * lam)
    return F, k - 1, df2, float(stats.f.sf(F, k - 1, df2))


def anova(a, D):
    dom = _domains(a)
    sbp = a["sbp"].to_numpy(float)
    groups = [sbp[dom[c]] for c in config.SLEEP_LABELS]
    allx = np.concatenate(groups)
    N, k = len(allx), len(groups)
    grand = allx.mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    msb, msw = ssb / (k - 1), ssw / (N - k)
    F = msb / msw
    out = {"N": N, "k": k, "ssb": ssb, "ssw": ssw, "sst": ssb + ssw, "msb": msb, "msw": msw, "F": F,
           "df1": k - 1, "df2": N - k, "p": float(stats.f.sf(F, k - 1, N - k)),
           "eta2": ssb / (ssb + ssw), "omega2": (ssb - (k - 1) * msw) / (ssb + ssw + msw)}
    out["welch_F"], _, out["welch_df2"], out["welch_p"] = welch_anova(groups)
    out["levene_stat"], out["levene_p"] = stats.levene(*groups, center="median")
    out["kruskal_stat"], out["kruskal_p"] = stats.kruskal(*groups)
    out["sds"] = [float(g.std(ddof=1)) for g in groups]
    out["ns"] = [len(g) for g in groups]
    out["skew_resid"] = float(stats.skew(np.concatenate([g - g.mean() for g in groups])))
    out["kurt_resid"] = float(stats.kurtosis(np.concatenate([g - g.mean() for g in groups])))
    lg = [np.log(g) for g in groups]
    Fl, pl = stats.f_oneway(*lg)
    out["log_F"], out["log_p"] = float(Fl), float(pl)
    out["log_skew_resid"] = float(stats.skew(np.concatenate([g - g.mean() for g in lg])))
    tk = stats.tukey_hsd(*groups)
    out["tukey"] = [{"g1": config.SLEEP_LABELS[i], "g2": config.SLEEP_LABELS[j],
                     "diff": float(groups[i].mean() - groups[j].mean()),
                     "p": float(tk.pvalue[i, j]),
                     "lo": float(tk.confidence_interval().low[i, j]), "hi": float(tk.confidence_interval().high[i, j])}
                    for i, j in [(0, 1), (2, 1), (2, 0)]]
    # design-based: weighted R^2 and Wald test of the two contrasts (S - R, L - R)
    w = a["wt_mec"].to_numpy(float)
    gm = ws.mean(sbp, w)
    ssb_w = sum(w[dom[c]].sum() * (ws.mean(sbp[dom[c]], w[dom[c]]) - gm) ** 2 for c in config.SLEEP_LABELS)
    sst_w = np.sum(w * (sbp - gm) ** 2)
    out["eta2_w"] = float(ssb_w / sst_w)
    res = {}
    for var in ("sbp", "htn"):
        y = a[var].to_numpy(float)
        res[var] = D.wald([D.mean(y, dom[S]) - D.mean(y, dom[R]), D.mean(y, dom[L]) - D.mean(y, dom[R])])
    out["wald"] = res
    return out


# --------------------------------------------------------------------------
# Task 7 and Phase-3 B: bootstrap versus standard intervals
# --------------------------------------------------------------------------
def bootstrap_analysis(a, D, rng):
    dom = _domains(a)
    sbp, htn = a["sbp"].to_numpy(float), a["htn"].to_numpy(float)
    w = a["wt_mec"].to_numpy(float)
    Wb = D.rao_wu_weights(config.N_BOOT, rng)
    Wj, scale = D.jackknife_weights()
    t_crit = stats.t.ppf(0.975, D.df)
    rows, reps = [], {}

    def add(name, est, th, jk, std_ci, std_label):
        lo, hi = sv.bootstrap_ci(th)
        se_b = float(np.std(th, ddof=1))
        rows.append({"quantity": name, "estimate": est, "standard_method": std_label,
                     "std_lo": std_ci[0], "std_hi": std_ci[1],
                     "boot_se": se_b, "boot_pct_lo": lo, "boot_pct_hi": hi,
                     "boot_t_lo": est - t_crit * se_b, "boot_t_hi": est + t_crit * se_b,
                     "jk_se": jk, "jk_lo": est - t_crit * jk, "jk_hi": est + t_crit * jk})
        reps[name] = th

    # 1. prevalence ratio, short vs recommended (asymmetric: ratio scale)
    e1, e2 = D.mean(htn, dom[S]), D.mean(htn, dom[R])
    pr = e1.ratio(e2).log()
    lo, hi = pr.ci()
    th = sv.rep_mean(htn, dom[S], Wb) / sv.rep_mean(htn, dom[R], Wb)
    thj = sv.rep_mean(htn, dom[S], Wj) / sv.rep_mean(htn, dom[R], Wj)
    jk = sv.jackknife_se(np.log(thj), pr.value, scale)
    est = e1.value / e2.value
    add("Prevalence ratio, short vs recommended", est, th, jk * est, (np.exp(lo), np.exp(hi)),
        "Taylor, log scale")
    rows[-1].update(jk_lo=float(np.exp(pr.value - t_crit * jk)), jk_hi=float(np.exp(pr.value + t_crit * jk)))
    # 2. weighted median SBP (no simple analytic interval)
    med = sv.weighted_quantile(sbp, 0.5, w)
    th = sv.rep_quantile(sbp, None, Wb)
    thj = sv.rep_quantile(sbp, None, Wj)
    add("Median SBP, all adults (mmHg)", med, th, sv.jackknife_se(thj, med, scale), (np.nan, np.nan), "none (analytic)")
    # 3. difference in medians, short vs recommended
    ms, mr = sv.weighted_quantile(sbp[dom[S]], 0.5, w[dom[S]]), sv.weighted_quantile(sbp[dom[R]], 0.5, w[dom[R]])
    th = sv.rep_quantile(sbp, dom[S], Wb) - sv.rep_quantile(sbp, dom[R], Wb)
    thj = sv.rep_quantile(sbp, dom[S], Wj) - sv.rep_quantile(sbp, dom[R], Wj)
    add("Median SBP difference, short - recommended (mmHg)", ms - mr, th, sv.jackknife_se(thj, ms - mr, scale),
        (np.nan, np.nan), "none (analytic)")
    # 4. mean difference (symmetric, standard method works: bootstrap should agree)
    dm = D.mean(sbp, dom[S]) - D.mean(sbp, dom[R])
    th = sv.rep_mean(sbp, dom[S], Wb) - sv.rep_mean(sbp, dom[R], Wb)
    thj = sv.rep_mean(sbp, dom[S], Wj) - sv.rep_mean(sbp, dom[R], Wj)
    add("Mean SBP difference, short - recommended (mmHg)", dm.value, th, sv.jackknife_se(thj, dm.value, scale),
        dm.ci(), "Taylor, t(15)")
    # 5. Cohen d (standardised effect size)
    d0, sp = cohen_d(D, sbp, dom[S], dom[R])
    th = (sv.rep_mean(sbp, dom[S], Wb) - sv.rep_mean(sbp, dom[R], Wb)) / sp
    thj = (sv.rep_mean(sbp, dom[S], Wj) - sv.rep_mean(sbp, dom[R], Wj)) / sp
    add("Cohen d, SBP short vs recommended", d0, th, sv.jackknife_se(thj, d0, scale),
        (dm.ci()[0] / sp, dm.ci()[1] / sp), "Taylor / pooled SD")
    # 6. Odds ratio
    o = e1.logit() - e2.logit()
    lo, hi = o.ci()
    pS, pR = sv.rep_mean(htn, dom[S], Wb), sv.rep_mean(htn, dom[R], Wb)
    th = (pS / (1 - pS)) / (pR / (1 - pR))
    pSj, pRj = sv.rep_mean(htn, dom[S], Wj), sv.rep_mean(htn, dom[R], Wj)
    jk = sv.jackknife_se(np.log((pSj / (1 - pSj)) / (pRj / (1 - pRj))), o.value, scale)
    add("Odds ratio, short vs recommended", float(np.exp(o.value)), th, jk * np.exp(o.value),
        (np.exp(lo), np.exp(hi)), "Taylor, log scale")
    rows[-1].update(jk_lo=float(np.exp(o.value - t_crit * jk)), jk_hi=float(np.exp(o.value + t_crit * jk)))
    t = pd.DataFrame(rows)
    _save(t, "t8_bootstrap_vs_standard")
    overall_sbp = sv.rep_mean(sbp, None, Wb)
    pairs = {}
    for var, y in (("sbp", sbp), ("htn", htn)):
        for g in (S, L):
            th_ = sv.rep_mean(y, dom[g], Wb) - sv.rep_mean(y, dom[R], Wb)
            pairs[(var, g)] = sv.bootstrap_ci(th_)
    # variance validation table: Taylor vs jackknife vs Rao-Wu
    val = []
    for lab, m in [("All adults", None), (S, dom[S]), (R, dom[R]), (L, dom[L])]:
        for var, y in (("sbp", sbp), ("htn", htn)):
            e = D.mean(y, m)
            val.append({"group": lab, "outcome": var, "estimate": e.value, "se_taylor": e.se,
                        "se_jackknife": sv.jackknife_se(sv.rep_mean(y, m, Wj), e.value, scale),
                        "se_bootstrap": float(np.std(sv.rep_mean(y, m, Wb), ddof=1))})
    for var, y in (("sbp", sbp), ("htn", htn)):
        e = D.mean(y, dom[S]) - D.mean(y, dom[R])
        val.append({"group": "Short - Recommended", "outcome": var, "estimate": e.value, "se_taylor": e.se,
                    "se_jackknife": sv.jackknife_se(sv.rep_mean(y, dom[S], Wj) - sv.rep_mean(y, dom[R], Wj), e.value, scale),
                    "se_bootstrap": float(np.std(sv.rep_mean(y, dom[S], Wb) - sv.rep_mean(y, dom[R], Wb), ddof=1))})
    val = pd.DataFrame(val)
    val["ratio_jk"] = val["se_jackknife"] / val["se_taylor"]
    val["ratio_boot"] = val["se_bootstrap"] / val["se_taylor"]
    _save(val, "t12_variance_validation")
    # iid (naive) bootstrap of individuals, ignoring weights and clusters, for the mean difference
    x1, x2 = sbp[dom[S]], sbp[dom[R]]
    bi = np.array([rng.choice(x1, len(x1)).mean() - rng.choice(x2, len(x2)).mean() for _ in range(2000)])
    naive = {"se": float(bi.std(ddof=1)), "lo": float(np.quantile(bi, 0.025)), "hi": float(np.quantile(bi, 0.975)),
             "est": float(x1.mean() - x2.mean())}
    return t, val, reps, naive, overall_sbp, pairs


# --------------------------------------------------------------------------
# Subgroups (planned: medication; descriptive: age) and a paired example
# --------------------------------------------------------------------------
def subgroup_comparisons(a, D):
    rows = []
    strata = [("Medication: not taking", (a["bp_med"] == 0).to_numpy()),
              ("Medication: taking", (a["bp_med"] == 1).to_numpy())]
    strata += [(f"Age: {g}", (a["age_group"] == g).to_numpy()) for g in config.AGE_LABELS]
    for name, m in strata:
        dom = {c: _domains(a)[c] & m for c in config.SLEEP_LABELS}
        t = compare_groups(a, D, dom, name, save=False,
                           outcomes=("sbp",) if name.startswith("Medication") else ("sbp", "htn"))
        t = t[t["g2"] == R]                           # short vs recommended, long vs recommended
        # hypertension is *defined* to include medication use, so inside the "taking" stratum it
        # is 1 for everybody and has no variance: the medication strata are analysed for SBP only
        rows.append(t)
    t = pd.concat(rows, ignore_index=True).drop(columns=["p_holm_primary"])   # family of 2 only exists for the whole sample
    return _save(t, "t9_subgroup_comparisons")


def paired_example(a, D):
    """Weekend minus weekday sleep: the same person measured twice, so the data are paired."""
    wd, we = a["sleep_wd"].to_numpy(float), a["sleep_we"].to_numpy(float)
    dlt = we - wd
    paired = D.mean(dlt)
    # wrong: treat the two columns as independent groups (add the two variances, no covariance)
    e_wd, e_we = D.mean(wd), D.mean(we)
    se_wrong = float(np.sqrt(e_wd.var + e_we.var))
    r = float(np.corrcoef(wd, we)[0, 1])
    lo, hi = paired.ci()
    return {"mean_wd": e_wd.value, "mean_we": e_we.value, "diff": paired.value, "se_paired": paired.se,
            "ci_lo": lo, "ci_hi": hi, "p": paired.p_value(), "se_independent": se_wrong, "corr": r,
            "sd_diff": D.weighted_sd(dlt), "dz": paired.value / D.weighted_sd(dlt)}


def save_report_tables(o):
    """CSV versions of the report tables that are not produced elsewhere (tests, ANOVA, post-hoc, paired)."""
    cmp_, an, pa, df = o["cmp"], o["anova"], o["paired"], o["design"].df
    # ---- T1-T7 summary --------------------------------------------------
    rows = []

    def two_group(tid, role, outcome, g1, g2):
        r = cmp_[(cmp_.outcome == outcome) & (cmp_.g1 == g1) & (cmp_.g2 == g2)].iloc[0]
        rows.append({"test": tid, "role": role, "outcome": outcome, "contrast": f"{g1} - {g2}",
                     "estimate": r["diff"], "se": r["se"], "ci_lo": r["ci_lo"], "ci_hi": r["ci_hi"],
                     "statistic_name": f"t({df})", "statistic": r["t"], "df1": df, "df2": np.nan, "p": r["p"],
                     "p_holm_two_main_tests": r["p_holm_primary"], "effect_name": r["effect_name"],
                     "effect": r["effect"], "p_unweighted_classical": r["unw_p"],
                     "decision_alpha_0.05": "reject H0" if r["p"] < config.ALPHA else "fail to reject H0"})

    two_group("T1", "primary", "sbp", S, R)
    two_group("T2", "primary", "htn", S, R)
    two_group("T3", "exploratory", "sbp", L, R)
    two_group("T4", "exploratory", "htn", L, R)
    for tid, var in (("T5", "sbp"), ("T6", "htn")):
        w = an["wald"][var]
        rows.append({"test": tid, "role": "secondary", "outcome": var, "contrast": "overall, 3 sleep groups (design-based Wald)",
                     "statistic_name": "F", "statistic": w["F"], "df1": w["df1"], "df2": w["df2"], "p": w["p"],
                     "decision_alpha_0.05": "reject H0" if w["p"] < config.ALPHA else "fail to reject H0"})
    rows.append({"test": "T7", "role": "demonstration (paired)", "outcome": "weekend - weekday sleep (h)",
                 "contrast": "paired difference", "estimate": pa["diff"], "se": pa["se_paired"], "ci_lo": pa["ci_lo"],
                 "ci_hi": pa["ci_hi"], "statistic_name": f"t({df})", "statistic": pa["diff"] / pa["se_paired"],
                 "df1": df, "p": pa["p"], "effect_name": "dz", "effect": pa["dz"],
                 "decision_alpha_0.05": "reject H0" if pa["p"] < config.ALPHA else "fail to reject H0"})
    _save(pd.DataFrame(rows), "t10_hypothesis_tests_T1_T7")
    # ---- overall tests for three groups ---------------------------------
    a_rows = [("Classical one-way ANOVA (unweighted, independent)", "sbp", "F", an["F"], an["df1"], an["df2"], an["p"]),
              ("Welch ANOVA", "sbp", "F", an["welch_F"], an["df1"], an["welch_df2"], an["welch_p"]),
              ("Classical ANOVA on log(SBP)", "sbp", "F", an["log_F"], an["df1"], an["df2"], an["log_p"]),
              ("Kruskal-Wallis", "sbp", "H", an["kruskal_stat"], an["df1"], np.nan, an["kruskal_p"]),
              ("Levene (centre = median)", "sbp", "W", an["levene_stat"], np.nan, np.nan, an["levene_p"])]
    for var in ("sbp", "htn"):
        w = an["wald"][var]
        a_rows.append(("Design-based Wald test (2 contrasts, Korn-Graubard F)", var, "F", w["F"], w["df1"], w["df2"], w["p"]))
    t = pd.DataFrame(a_rows, columns=["method", "outcome", "statistic_name", "statistic", "df1", "df2", "p"])
    for name, val in (("eta2 (sample)", an["eta2"]), ("omega2 (sample)", an["omega2"]), ("R2 (weighted)", an["eta2_w"])):
        t.loc[len(t)] = [f"Effect size: {name}", "sbp", name, val, np.nan, np.nan, np.nan]
    _save(t, "t11_anova_overall_tests")
    # ---- where is the difference: Tukey vs design-based Holm contrasts -------
    pw = []
    for tk in an["tukey"]:
        r = cmp_[(cmp_.outcome == "sbp") & (cmp_.g1 == tk["g1"]) & (cmp_.g2 == tk["g2"])].iloc[0]
        pw.append({"g1": tk["g1"], "g2": tk["g2"], "tukey_diff": tk["diff"], "tukey_ci_lo": tk["lo"], "tukey_ci_hi": tk["hi"],
                   "tukey_p": tk["p"], "design_diff": r["diff"], "design_ci_lo": r["ci_lo"], "design_ci_hi": r["ci_hi"],
                   "design_p": r["p"], "design_p_holm_3_contrasts": r["p_holm"]})
    _save(pd.DataFrame(pw), "t13_pairwise_tukey_vs_design_holm")
    _save(pd.DataFrame([pa]), "t14_paired_example")


def run_all(a, seed=config.RANDOM_SEED):
    a = a.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    D = sv.Design(a["wt_mec"], a["strata"], a["psu"])
    o = {"design": D}
    o["est"] = population_estimates(a, D)
    o["sim"], o["sim_store"] = sampling_distribution(a, D, rng)
    o["cmp"] = compare_groups(a, D)
    o["anova"] = anova(a, D)
    (o["boot"], o["val"], o["boot_reps"], o["naive_boot"],
     o["rep_overall_sbp"], o["boot_pairs"]) = bootstrap_analysis(a, D, rng)
    o["sub"] = subgroup_comparisons(a, D)
    o["paired"] = paired_example(a, D)
    save_report_tables(o)
    return o
