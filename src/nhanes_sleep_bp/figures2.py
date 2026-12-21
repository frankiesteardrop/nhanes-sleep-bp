"""Phase 2 figures (probability and distributions). Same style and palette as Phase 1."""
from statistics import NormalDist

import matplotlib.pyplot as plt
import numpy as np

from . import config
from .figures import AXIS, C1, C2, C3, GRID, INK, INK2, MUTED, SLEEP_COLORS, _box  # noqa: F401  (sets style)


def _save(fig, name):
    config.FIG_DIR2.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR2 / f"{name}.svg")
    fig.savefig(config.FIG_DIR2 / f"{name}.png", dpi=200)
    plt.close(fig)
    return name


def fig_tree(cond):
    """Probability tree: sleep category -> hypertension (weighted)."""
    c = cond.set_index("group")
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    _box(ax, 0.07, 0.5, 0.11, 0.12, "Adult\n(random)", fc="#f6f6f4", ec=AXIS)
    ys = [0.83, 0.5, 0.17]
    short = ["Short (<7 h)", "Recommended\n(7 to <9 h)", "Long (>=9 h)"]
    for y, cat, lab in zip(ys, config.SLEEP_LABELS, short):
        r = c.loc[f"Sleep: {cat}"]
        ax.plot([0.125, 0.33], [0.5, y], color=SLEEP_COLORS[cat], lw=2)
        ax.text(0.22, (0.5 + y) / 2 + 0.035, f"P = {r['p_group_w']:.3f}", fontsize=8, color=INK2, ha="center")
        _box(ax, 0.42, y, 0.17, 0.12, lab, fc="#f6f6f4", ec=SLEEP_COLORS[cat], fs=8)
        for dy, hlab, ph in [(0.075, "H", r["p_htn_w"]), (-0.075, "not H", 1 - r["p_htn_w"])]:
            ax.plot([0.505, 0.64], [y, y + dy], color=MUTED, lw=1)
            ax.text(0.57, y + dy * 0.55 + (0.022 if dy > 0 else -0.04), f"{ph:.3f}", fontsize=7.5, color=INK2,
                    ha="center")
            joint = r["p_group_w"] * ph
            ax.text(0.655, y + dy, f"{hlab}:  P(joint) = {r['p_group_w']:.3f} x {ph:.3f} = {joint:.3f}",
                    fontsize=7.8, va="center", color=INK)
    ax.set_title("Probability tree, weighted (population) probabilities; H = hypertension", loc="left")
    return _save(fig, "p2_fig01_tree")


def fig_conditional(cond):
    c = cond.set_index("group")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axes[0]
    rows = [f"Sleep: {s}" for s in config.SLEEP_LABELS] + ["Sex: Men", "Sex: Women"] + \
           [f"Age: {g}" for g in config.AGE_LABELS]
    rows = rows[::-1]
    y = np.arange(len(rows))
    ax.hlines(y, c.loc[rows, "p_htn"], c.loc[rows, "p_htn_w"], color=AXIS, lw=2)
    ax.scatter(c.loc[rows, "p_htn"], y, s=42, color=C1, edgecolor="white", lw=1.5, zorder=3, label="Sample (unweighted)")
    ax.scatter(c.loc[rows, "p_htn_w"], y, s=42, color=C2, edgecolor="white", lw=1.5, zorder=3, label="Population (weighted)")
    ax.axvline(c.loc["All adults", "p_htn_w"], color=INK2, lw=0.8, ls=":")
    ax.text(c.loc["All adults", "p_htn_w"] - 0.01, -0.45, "P(H), weighted", fontsize=7.5, color=INK2, ha="right")
    ax.set_yticks(y, [r.split(": ", 1)[1] for r in rows]); ax.set_xlim(0, 0.8)
    ax.set_xlabel("P(hypertension | group)"); ax.grid(axis="y", visible=False)
    ax.set_title("A. Conditional probability of hypertension"); ax.legend(fontsize=7.5, loc="lower right")

    ax = axes[1]
    x = np.arange(len(config.AGE_LABELS))
    for j, (sex, col) in enumerate([("Men", C1), ("Women", C2)]):
        v = [c.loc[f"Age x sex: {g}, {sex}", "p_htn_w"] for g in config.AGE_LABELS]
        ax.bar(x + (j - 0.5) * 0.36, v, 0.34, color=col, label=sex)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * 0.36, vi + 0.015, f"{vi:.2f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(x, config.AGE_LABELS); ax.set_xlabel("Age group (years)"); ax.set_ylim(0, 1)
    ax.set_ylabel("P(hypertension | age, sex), weighted"); ax.set_title("B. By age group and sex")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return _save(fig, "p2_fig02_conditional")


def fig_independence(indep):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    strata = ["All ages"] + config.AGE_LABELS
    x = np.arange(len(strata))
    for j, cat in enumerate(config.SLEEP_LABELS):
        v = [indep[(indep["age_stratum"] == s) & (indep["sleep_cat"] == cat)]["ratio"].iloc[0] for s in strata]
        ax.scatter(x + (j - 1) * 0.18, v, s=50, color=SLEEP_COLORS[cat], edgecolor="white", lw=1.5, zorder=3, label=cat)
        ax.vlines(x + (j - 1) * 0.18, 1, v, color=SLEEP_COLORS[cat], lw=1.5)
    ax.axhline(1, color=INK, lw=1, label="Independence: P(H | C) = P(H)")
    ax.set_xticks(x, strata); ax.set_xlabel("Age stratum (years)")
    ax.set_ylabel("P(H | sleep category) / P(H)"); ax.set_ylim(0.8, 1.55)
    ax.set_title("Departure from independence of hypertension and sleep (weighted)")
    ax.legend(fontsize=7.5, loc="upper right")
    return _save(fig, "p2_fig03_independence")


def fig_binomial(pmf, summary):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), sharey=True)
    s = summary.set_index("scheme")
    titles = {"random": "A. Random subsamples", "same PSU": "B. All 20 from one PSU",
              "same age group": "C. All 20 from one age group"}
    for ax, (name, title) in zip(axes, titles.items()):
        ax.bar(pmf["k"], pmf[name], width=0.7, color=C1, alpha=0.85, label="Observed share of subsamples")
        ax.plot(pmf["k"], pmf["binomial"], color=C2, lw=2, marker="o", ms=4, label="Binomial(20, p)")
        r = s.loc[name]
        ax.text(0.97, 0.95, f"subsamples = {int(r['n_subsamples'])}\nvar(K) = {r['var_k']:.2f}\n"
                            f"binomial var = {r['binom_var']:.2f}\nratio = {r['dispersion']:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)
        ax.set_title(title); ax.set_xlabel("K = number with SBP >= 130 among 20"); ax.set_xlim(-0.6, 16.6)
        ax.set_xticks(range(0, 17, 2))
    axes[0].set_ylabel("Probability / share of subsamples")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return _save(fig, "p2_fig04_binomial")


def fig_normal(a):
    x = a["sbp"].to_numpy(float)
    mu, sd = x.mean(), x.std(ddof=1)
    lx = np.log(x)
    lmu, lsd = lx.mean(), lx.std(ddof=1)
    nd = NormalDist()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    ax = axes[0]
    ax.hist(x, bins=np.arange(65, 222.5, 5), density=True, color=C1, alpha=0.8, rwidth=0.9, label="SBP (sample)")
    g = np.linspace(65, 220, 400)
    ax.plot(g, np.exp(-0.5 * ((g - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), color=C2, lw=2,
            label=f"Normal({mu:.0f}, {sd:.0f}^2)")
    ax.plot(g, np.exp(-0.5 * ((np.log(g) - lmu) / lsd) ** 2) / (g * lsd * np.sqrt(2 * np.pi)), color=C3, lw=2,
            label="Lognormal")
    ax.set_xlabel("Systolic blood pressure (mmHg)"); ax.set_ylabel("Density")
    ax.set_title("A. Histogram with fitted curves"); ax.legend(fontsize=7.5)

    for ax, v, title, unit in [(axes[1], x, "B. Normal Q-Q plot: SBP", "SBP (mmHg)"),
                               (axes[2], lx, "C. Normal Q-Q plot: log SBP", "log SBP")]:
        v = np.sort(v)
        n = len(v)
        theo = np.array([nd.inv_cdf((i - 0.5) / n) for i in range(1, n + 1)])
        ax.scatter(theo, v, s=4, color=C1, alpha=0.5, edgecolor="none")
        m, s_ = v.mean(), v.std(ddof=1)
        ax.plot([-4, 4], [m - 4 * s_, m + 4 * s_], color=C2, lw=1.5, label="Line for a normal distribution")
        ax.set_xlabel("Theoretical standard-normal quantile"); ax.set_ylabel(f"Observed {unit}")
        ax.set_title(title); ax.set_xlim(-4, 4); ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    return _save(fig, "p2_fig05_normal")


def fig_expectation(pmf, ey, sdy):
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.bar(pmf["y"], pmf["p"], width=0.38, color=C1)
    ax.axvline(ey, color=C2, lw=2)
    ax.axvspan(ey - sdy, ey + sdy, color=C2, alpha=0.08)
    ax.text(ey + 0.12, pmf["p"].max() * 0.98, f"E[Y] = {ey:.2f} h", color=INK, fontsize=8, va="top")
    ax.text(ey + sdy + 0.12, pmf["p"].max() * 0.75, f"E[Y] +/- SD\n({ey - sdy:.2f} to {ey + sdy:.2f})", color=INK2, fontsize=7.5)
    ax.set_xticks(range(2, 15)); ax.set_xticklabels(["<3"] + [str(i) for i in range(3, 14)] + [">=14"])
    ax.set_xlabel("Y = reported weekday sleep (hours)"); ax.set_ylabel("p(y) = P(Y = y)")
    ax.set_title("Probability distribution of weekday sleep with its expected value")
    return _save(fig, "p2_fig06_expectation")


def fig_covariance(a, cov):
    c = cov.set_index(["x", "y"])
    rng = np.random.default_rng(config.RANDOM_SEED)
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    specs = [("age", "Age (years)", "A. SBP and age"), ("sleep_avg", "Habitual sleep (h/day)", "B. SBP and habitual sleep"),
             ("dbp", "Diastolic BP (mmHg)", "C. SBP and DBP")]
    for ax, (v, lab, title) in zip(axes, specs):
        xv = a[v].to_numpy(float)
        jitter = rng.uniform(-0.4, 0.4, len(xv)) if v == "age" else (rng.uniform(-0.06, 0.06, len(xv)) if v == "sleep_avg" else 0)
        ax.scatter(xv + jitter, a["sbp"], s=3, color=C1, alpha=0.25, edgecolor="none")
        ax.axhline(a["sbp"].mean(), color=MUTED, lw=0.8); ax.axvline(np.nanmean(xv), color=MUTED, lw=0.8)
        r = c.loc[("sbp", v)]
        ax.text(0.03, 0.97, f"Cov = {r['cov']:.2f}\n({r['unit']})", transform=ax.transAxes, va="top", fontsize=8,
                color=INK, bbox=dict(fc="white", ec="none", alpha=0.8))
        ax.set_xlabel(lab); ax.set_title(title)
    axes[0].set_ylabel("Systolic BP (mmHg)")
    fig.suptitle("Two random variables: scatter plots and covariance (grey lines = means)", x=0.01, ha="left",
                 fontsize=10, weight="bold")
    fig.tight_layout()
    return _save(fig, "p2_fig07_covariance")


def make_all(a, o):
    fig_tree(o["cond"])
    fig_conditional(o["cond"])
    fig_independence(o["indep"])
    fig_binomial(o["binom_pmf"], o["binom"])
    fig_normal(a)
    e = o["expect"].iloc[0]
    fig_expectation(o["sleep_pmf"], e["expected"], e["sd"])
    fig_covariance(a, o["cov"])
