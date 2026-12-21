"""Phase 3 figures (sampling, estimation, inference). Same style and palette as Phases 1-2."""
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from . import config
from .figures import AXIS, C1, C2, C3, GRID, INK, INK2, MUTED, SLEEP_COLORS  # noqa: F401  (sets style)

S, R, L = config.SLEEP_LABELS
SHORT = {S: "Short (<7 h)", R: "Recommended (7-<9 h)", L: "Long (>=9 h)"}
DESIGN_C, CLASSIC_C, BOOT_C = C1, MUTED, C2


def _save(fig, name):
    config.FIG_DIR3.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR3 / f"{name}.svg")
    fig.savefig(config.FIG_DIR3 / f"{name}.png", dpi=200)
    plt.close(fig)
    return name


def fig_sampling(o):
    sim, store, D = o["sim"], o["sim_store"], o["design"]
    est = o["est"].set_index(["group", "outcome"])
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), gridspec_kw={"width_ratios": [1.25, 1, 1.1]})
    ax = axes[0]
    mu = sim.attrs["mu"]
    for n, col in zip([25, 100, 400], [C3, C2, C1]):
        ax.hist(store[n], bins=70, density=True, histtype="stepfilled", alpha=0.45, color=col,
                label=f"n = {n}  (SD = {store[n].std(ddof=1):.2f})")
    ax.axvline(mu, color=INK, lw=1, ls="--")
    ax.set_xlabel("Sample mean of SBP (mmHg)"); ax.set_ylabel("Density")
    ax.set_title("A. Sampling distribution of the mean", loc="left"); ax.legend(frameon=False, fontsize=7.5)
    ax = axes[1]
    ns = np.linspace(20, 6000, 200)
    ax.plot(ns, sim.attrs["sigma"] / np.sqrt(ns), color=INK2, lw=1.4, label=r"theory $\sigma/\sqrt{n}$ (SRS)")
    ax.scatter(sim["n"], sim["sd_mean_sim"], color=C1, zorder=3, s=26, label="simulation (SRS)")
    e = est.loc[("All adults", "sbp")]
    ax.scatter([5736], [e["se"]], color=C2, marker="D", s=34, zorder=4, label="NHANES design SE (real)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Sample size n (log scale)"); ax.set_ylabel("Standard error of the mean (mmHg)")
    ax.set_title("B. SE shrinks like 1/sqrt(n)", loc="left"); ax.legend(frameon=False, fontsize=7.2)
    ax = axes[2]
    reps = o["boot_reps"]["Mean SBP difference, short - recommended (mmHg)"]
    # replicate distribution of the overall mean: recompute cheaply from stored design weights
    th = o["rep_overall_sbp"]
    ax.hist(th, bins=50, density=True, color=C1, alpha=0.45)
    xs = np.linspace(th.min(), th.max(), 200)
    ax.plot(xs, stats.norm.pdf(xs, e["estimate"], e["se"]), color=INK, lw=1.4, label="Normal, Taylor SE")
    ax.axvline(e["estimate"], color=INK, ls="--", lw=1)
    ax.set_xlabel("Weighted mean SBP in a Rao-Wu replicate (mmHg)"); ax.set_ylabel("Density")
    ax.set_title("C. Sampling distribution under the real design", loc="left"); ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return _save(fig, "p3_fig01_sampling")


def fig_deff(o):
    est = o["est"]
    rows = est.copy()
    rows["label"] = rows["group"].map(lambda g: g if g == "All adults" else SHORT.get(g, g)) + \
        np.where(rows["outcome"] == "sbp", "  |  SBP", "  |  HTN")
    rows = rows.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    y = np.arange(len(rows))
    ax.hlines(y, 1.0, rows["se"] / rows["unw_se"], color=GRID, lw=2)
    ax.scatter(rows["naive_w_se"] / rows["unw_se"], y, color=C3, s=34, label="weighted, ignoring strata/PSU", zorder=3)
    ax.scatter(rows["se"] / rows["unw_se"], y, color=C1, s=40, label="design-based (weights + strata + PSU)", zorder=4)
    ax.axvline(1, color=INK, lw=1, ls="--")
    ax.set_yticks(y); ax.set_yticklabels(rows["label"], fontsize=8)
    ax.set_xlabel("Standard error relative to the textbook SRS standard error  (1 = no change)")
    ax.set_title("What the complex design does to the uncertainty", loc="left")
    ax.set_xlim(0.95, 2.2)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    return _save(fig, "p3_fig02_design_effect")


def fig_estimates(o):
    est = o["est"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    for ax, var, ttl, scale, unit in [(axes[0], "sbp", "A. Mean systolic BP", 1, "mmHg"),
                                      (axes[1], "htn", "B. Hypertension prevalence", 100, "%")]:
        d = est[est["outcome"] == var].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        for yi, r in zip(y, d.itertuples()):
            ax.plot([r.ci_lo * scale, r.ci_hi * scale], [yi + 0.12] * 2, color=C1, lw=2.4)
            ax.scatter(r.estimate * scale, yi + 0.12, color=C1, s=36, zorder=3)
            ax.plot([r.unw_ci_lo * scale, r.unw_ci_hi * scale], [yi - 0.12] * 2, color=MUTED, lw=2.4)
            ax.scatter(r.unw_estimate * scale, yi - 0.12, color=MUTED, s=30, marker="s", zorder=3)
            ax.text(r.ci_hi * scale + (0.3 if var == "sbp" else 0.5), yi + 0.12,
                    f"{r.estimate * scale:.1f} [{r.ci_lo * scale:.1f}, {r.ci_hi * scale:.1f}]", va="center", fontsize=7.5, color=INK2)
        ax.set_yticks(y); ax.set_yticklabels(["All adults"] + [SHORT[c] for c in config.SLEEP_LABELS], fontsize=8)
        ax.set_xlabel(f"Estimate ({unit}) with 95% CI"); ax.set_title(ttl, loc="left")
        ax.set_ylim(-0.7, len(d) - 0.3)
        ax.set_xlim(ax.get_xlim()[0], ax.get_xlim()[1] + (6 if var == "sbp" else 14))
    axes[0].plot([], [], color=C1, lw=2.4, marker="o", label="design-based, weighted (population)")
    axes[0].plot([], [], color=MUTED, lw=2.4, marker="s", label="textbook, unweighted (sample only)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(fig, "p3_fig03_estimates")


def fig_forest(o):
    cmp = o["cmp"]
    boot = o["boot_pairs"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))
    for ax, var, scale, unit, ttl in [(axes[0], "sbp", 1, "mmHg", "A. Difference in mean SBP"),
                                      (axes[1], "htn", 100, "percentage points", "B. Difference in hypertension prevalence")]:
        d = cmp[(cmp["outcome"] == var) & (cmp["g2"] == R)].reset_index(drop=True)
        y = np.arange(len(d))[::-1]
        for yi, r in zip(y, d.itertuples()):
            b = boot[(var, r.g1)]
            for off, lo, hi, est, col, mk in [(0.22, r.ci_lo, r.ci_hi, r.diff, DESIGN_C, "o"),
                                              (0.0, b[0], b[1], r.diff, BOOT_C, "D"),
                                              (-0.22, r.unw_ci_lo, r.unw_ci_hi, r.unw_diff, CLASSIC_C, "s")]:
                ax.plot([lo * scale, hi * scale], [yi + off] * 2, color=col, lw=2.2)
                ax.scatter(est * scale, yi + off, color=col, marker=mk, s=28, zorder=3)
        ax.axvline(0, color=INK, lw=1, ls="--")
        ax.set_yticks(y); ax.set_yticklabels([f"{SHORT[g]}\nvs recommended" for g in d["g1"]], fontsize=8)
        ax.set_xlabel(f"Difference ({unit}), 95% CI"); ax.set_title(ttl, loc="left")
        ax.set_ylim(-0.6, len(d) - 0.4)
    axes[0].plot([], [], color=DESIGN_C, marker="o", lw=2.2, label="design-based Taylor, t(15)")
    axes[0].plot([], [], color=BOOT_C, marker="D", lw=2.2, label="Rao-Wu PSU bootstrap (percentile)")
    axes[0].plot([], [], color=CLASSIC_C, marker="s", lw=2.2, label="textbook Welch / z (unweighted, iid)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return _save(fig, "p3_fig04_difference_forest")


def fig_pvalue(o):
    cmp = o["cmp"].set_index(["outcome", "g1", "g2"])
    df = o["design"].df
    tobs = {"SBP, short vs rec.": cmp.loc[("sbp", S, R), "t"], "Hypertension, short vs rec.": cmp.loc[("htn", S, R), "t"]}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    x = np.linspace(-4.2, 4.2, 600)
    crit = stats.t.ppf(0.975, df)
    for ax, (name, t) in zip(axes, tobs.items()):
        ax.plot(x, stats.t.pdf(x, df), color=INK, lw=1.4)
        for sgn in (1, -1):
            xs = np.linspace(abs(t), 4.2, 100) * sgn
            ax.fill_between(xs, stats.t.pdf(xs, df), color=C2, alpha=0.55)
        ax.axvline(t, color=C2, lw=1.4)
        ax.axvline(crit, color=MUTED, lw=1, ls="--"); ax.axvline(-crit, color=MUTED, lw=1, ls="--")
        p = 2 * stats.t.sf(abs(t), df)
        ax.set_title(f"{name}:  t = {t:.2f}, p = {p:.3f}", loc="left", fontsize=9.5)
        ax.set_xlabel(f"t statistic under H0 (t distribution, {df} df)")
        ax.set_ylim(0, 0.5)
        ax.text(-4.1, 0.49, "dashed: critical values (alpha = 0.05)\nsolid orange: observed t; shaded: p-value area",
                fontsize=7, color=INK2, va="top")
    axes[0].set_ylabel("Density under H0")
    fig.tight_layout()
    return _save(fig, "p3_fig05_pvalue")


def fig_bootstrap(o):
    reps, tab = o["boot_reps"], o["boot"].set_index("quantity")
    names = ["Prevalence ratio, short vs recommended", "Median SBP difference, short - recommended (mmHg)",
             "Cohen d, SBP short vs recommended"]
    ttl = ["A. Prevalence ratio (HTN), short / recommended", "B. Median SBP difference (mmHg)", "C. Cohen d (SBP)"]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5))
    for ax, nm, tt in zip(axes, names, ttl):
        r = tab.loc[nm]
        ax.hist(reps[nm], bins=45, color=BOOT_C, alpha=0.45, density=True)
        ax.axvline(r["estimate"], color=INK, lw=1.2)
        for v in (r["boot_pct_lo"], r["boot_pct_hi"]):
            ax.axvline(v, color=BOOT_C, lw=1.6)
        if not np.isnan(r["std_lo"]):
            for v in (r["std_lo"], r["std_hi"]):
                ax.axvline(v, color=DESIGN_C, lw=1.6, ls="--")
        ax.set_title(tt, loc="left", fontsize=9.5); ax.set_yticks([]); ax.set_xlabel("Replicate estimate")
    axes[0].plot([], [], color=BOOT_C, lw=1.6, label="bootstrap 95% percentile")
    axes[0].plot([], [], color=DESIGN_C, lw=1.6, ls="--", label="standard (Taylor) 95% CI")
    axes[0].legend(frameon=False, fontsize=7.3, loc="upper left")
    fig.tight_layout()
    return _save(fig, "p3_fig06_bootstrap")


def fig_anova(a, o):
    dom = {c: (a["sleep_cat"] == c).to_numpy() for c in config.SLEEP_LABELS}
    sbp = a["sbp"].to_numpy(float)
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7))
    res = np.concatenate([sbp[dom[c]] - sbp[dom[c]].mean() for c in config.SLEEP_LABELS])
    lres = np.concatenate([np.log(sbp[dom[c]]) - np.log(sbp[dom[c]]).mean() for c in config.SLEEP_LABELS])
    for ax, r, ttl, lab in [(axes[0], res, "A. Q-Q plot, ANOVA residuals (SBP)", "Sample quantiles (mmHg)"),
                            (axes[1], lres, "B. Q-Q plot, residuals of log(SBP)", "Sample quantiles (log units)")]:
        (osm, osr), (sl, ic, _) = stats.probplot(r, dist="norm")
        ax.scatter(osm, osr, s=4, color=C1, alpha=0.5)
        ax.plot(osm, sl * osm + ic, color=INK, lw=1)
        ax.set_xlabel("Theoretical normal quantiles"); ax.set_ylabel(lab); ax.set_title(ttl, loc="left", fontsize=9.5)
    ax = axes[2]
    data = [sbp[dom[c]] for c in config.SLEEP_LABELS]
    bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.55, showfliers=False)
    for patch, c in zip(bp["boxes"], config.SLEEP_LABELS):
        patch.set(facecolor=SLEEP_COLORS[c], alpha=0.45, edgecolor=INK2)
    for med in bp["medians"]:
        med.set(color=INK)
    ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["Short", "Recommended", "Long"], fontsize=8)
    for i, g in enumerate(data, 1):
        ax.text(i, 61, f"SD {g.std(ddof=1):.1f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_ylabel("SBP (mmHg)"); ax.set_title(f"C. Spread by group (Levene p = {o['anova']['levene_p']:.4f})", loc="left", fontsize=9.5)
    fig.tight_layout()
    return _save(fig, "p3_fig07_anova_assumptions")


def fig_effect(o):
    cmp = o["cmp"]
    d = cmp[cmp["outcome"] == "sbp"].reset_index(drop=True)
    labels = [f"{SHORT[r.g1].split(' (')[0]} vs {SHORT[r.g2].split(' (')[0].lower()}" for r in d.itertuples()]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    y = np.arange(len(d))[::-1]
    ax.axvspan(-0.2, 0.2, color=GRID, alpha=0.55)
    for yi, r in zip(y, d.itertuples()):
        ax.plot([r.effect_lo, r.effect_hi], [yi, yi], color=C1, lw=2.4)
        ax.scatter(r.effect, yi, color=C1, s=36, zorder=3)
    ax.axvline(0, color=INK, ls="--", lw=1)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(-0.32, 0.32)
    ax.set_xlabel("Cohen d (design-based 95% CI)"); ax.set_title("A. Effect size; grey band = |d| < 0.2 (trivial)", loc="left", fontsize=9.5)
    ax = axes[1]
    x = np.arange(len(d))
    ax.bar(x - 0.18, -np.log10(d["unw_p"]), 0.34, color=MUTED, label="textbook (unweighted)")
    ax.bar(x + 0.18, -np.log10(d["p"]), 0.34, color=C1, label="design-based")
    ax.axhline(-np.log10(0.05), color=C2, ls="--", lw=1.2)
    ax.text(len(d) - 0.55, -np.log10(0.05) + 0.1, "p = 0.05", color=C2, fontsize=7.5, ha="right")
    ax.set_xticks(x); ax.set_xticklabels([l.replace(" vs ", "\nvs ") for l in labels], fontsize=7.5)
    ax.set_ylabel(r"$-\log_{10}$ p-value"); ax.set_title("B. Same data, different p-values", loc="left", fontsize=9.5)
    ax.legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    return _save(fig, "p3_fig08_effect_size")


def fig_subgroups(o):
    sub = o["sub"]
    sub = sub[sub["outcome"] == "sbp"]
    strata = list(dict.fromkeys(sub["stratum"]))
    fig, ax = plt.subplots(figsize=(8.8, 3.9))
    ypos = np.arange(len(strata))[::-1]
    for yi, s in zip(ypos, strata):
        for off, g, col in [(0.16, S, SLEEP_COLORS[S]), (-0.16, L, SLEEP_COLORS[L])]:
            r = sub[(sub["stratum"] == s) & (sub["g1"] == g)].iloc[0]
            ax.plot([r["ci_lo"], r["ci_hi"]], [yi + off] * 2, color=col, lw=2.2)
            ax.scatter(r["diff"], yi + off, color=col, s=28, zorder=3)
    ax.axvline(0, color=INK, ls="--", lw=1)
    ax.set_yticks(ypos)
    ax.set_yticklabels([s.replace("Medication: not taking", "No BP medication").replace("Medication: taking", "Taking BP medication")
                        .replace("Age: ", "Age ") for s in strata], fontsize=8)
    ax.set_xlabel("Difference in mean SBP vs recommended sleep (mmHg), 95% CI")
    ax.plot([], [], color=SLEEP_COLORS[S], lw=2.2, marker="o", label="short vs recommended")
    ax.plot([], [], color=SLEEP_COLORS[L], lw=2.2, marker="o", label="long vs recommended")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2)
    ax.set_title("Subgroup differences (exploratory; no multiplicity adjustment)", loc="left")
    fig.tight_layout()
    return _save(fig, "p3_fig09_subgroups")


def fig_paired(a, o):
    p = o["paired"]
    d = (a["sleep_we"] - a["sleep_wd"]).to_numpy(float)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    bins = np.arange(-6.25, 6.5, 0.5)
    ax.hist(d, bins=bins, color=C1, alpha=0.55)
    ax.axvline(0, color=INK, ls="--", lw=1); ax.axvline(p["diff"], color=C2, lw=1.6)
    ax.set_xlabel("Weekend minus weekday sleep, same person (hours)"); ax.set_ylabel("Persons")
    ax.set_title("A. Within-person differences", loc="left", fontsize=9.5)
    ax = axes[1]
    ax.bar([0, 1], [p["se_paired"], p["se_independent"]], color=[C1, MUTED], width=0.55)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["paired\n(correct)", "treated as two\nindependent groups"], fontsize=8)
    for i, v in enumerate([p["se_paired"], p["se_independent"]]):
        ax.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Standard error of the mean difference (h)")
    ax.set_title(f"B. Pairing (r = {p['corr']:.2f}) shrinks the SE", loc="left", fontsize=9.5)
    fig.tight_layout()
    return _save(fig, "p3_fig10_paired")


def make_all(a, o):
    fig_sampling(o); fig_deff(o); fig_estimates(o); fig_forest(o); fig_pvalue(o)
    fig_bootstrap(o); fig_anova(a, o); fig_effect(o); fig_subgroups(o); fig_paired(a, o)
