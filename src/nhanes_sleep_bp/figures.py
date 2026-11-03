"""All Phase 1 figures. Each is saved as SVG (report) and PNG (repository)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Patch

from . import config
from . import wstats as ws

# Colour-blind-validated categorical slots (blue, orange, aqua) and neutral inks
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SLEEP_COLORS = dict(zip(config.SLEEP_LABELS, [C1, C2, C3]))

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "legend.frameon": False, "figure.dpi": 110, "savefig.bbox": "tight", "svg.fonttype": "path",
})


def _save(fig, name):
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIG_DIR / f"{name}.svg")
    fig.savefig(config.FIG_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    return name


def _box(ax, x, y, w, h, text, fc="#f4f7fc", ec=C1, fs=8.5, weight="normal"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.015",
                                fc=fc, ec=ec, lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=INK, weight=weight, linespacing=1.35)


def _arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1, shrinkA=0, shrinkB=0))


# --------------------------------------------------------------------------
def fig_flow(flow):
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    n = len(flow)
    ys = np.linspace(0.95, 0.06, n)
    for i, row in flow.iterrows():
        label = f"{row['step']}\nn = {row['n_remaining']:,}"
        final = i == n - 1
        _box(ax, 0.33, ys[i], 0.56, 0.085, label, fc="#e8f1fc" if final else "#f6f6f4",
             ec=C1 if final else AXIS, weight="bold" if final else "normal")
        if i > 0:
            _arrow(ax, 0.33, ys[i - 1] - 0.0425, 0.33, ys[i] + 0.0425)
            mid = (ys[i - 1] + ys[i]) / 2
            ax.plot([0.33, 0.66], [mid, mid], color=MUTED, lw=0.8)
            _box(ax, 0.82, mid, 0.32, 0.05, f"Excluded: {row['n_excluded']:,}", fc="#fff6f1", ec=C2, fs=8)
    ax.set_title("Construction of the analytic population, NHANES Aug 2021-Aug 2023", loc="left")
    return _save(fig, "fig01_flow")


def fig_structure(merge_report):
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.text(0.02, 0.97, "A. Four-stage probability sample", weight="bold", fontsize=9.5, va="top")
    stages = ["U.S. civilian non-institutionalized\npopulation (~327 million)",
              "15 masked variance strata\n(SDMVSTRA)", "2 PSUs per stratum = 30 PSUs\n(counties; SDMVPSU)",
              "Segments -> households", "Persons (SEQN)\noversampled by age group"]
    ys = np.linspace(0.84, 0.12, len(stages))
    for i, s in enumerate(stages):
        _box(ax, 0.2, ys[i], 0.34, 0.11, s, fs=8)
        if i:
            _arrow(ax, 0.2, ys[i - 1] - 0.055, 0.2, ys[i] + 0.055)

    ax.text(0.44, 0.97, "B. One row per person; files linked by SEQN", weight="bold", fontsize=9.5, va="top")
    _box(ax, 0.58, 0.5, 0.2, 0.17, "DEMO_L\n11,933 persons\n(weights, strata, PSU)", fc="#e8f1fc", ec=C1, fs=8)
    others = merge_report[merge_report["file"] != "DEMO_L"].reset_index(drop=True)
    oy = np.linspace(0.85, 0.15, len(others))
    for i, r in others.iterrows():
        _box(ax, 0.88, oy[i], 0.2, 0.1, f"{r['file']}\n{r['rows']:,} rows", fc="#f6f6f4", ec=AXIS, fs=8)
        ax.plot([0.68, 0.78], [0.5, oy[i]], color=MUTED, lw=0.8)
    ax.text(0.73, 0.06, "left join on SEQN, one-to-one", ha="center", fontsize=8, color=INK2, style="italic")
    ax.text(0.58, 0.27, "BPXO_L: 3 readings per person\n(wide format) -> 1 mean per person", ha="center",
            fontsize=7.5, color=INK2)
    return _save(fig, "fig02_structure")


def fig_weights(a, rr):
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.5, 1, 1]})
    r = rr[rr["age"] != "All Ages"]
    ax = axes[0]
    adult = r["age"].str.match(r"^(20|30|40|50)")
    ax.bar(range(len(r)), r["screened_per_million"], color=np.where(adult, C1, C2), width=0.7)
    ax.axhline(rr.loc[rr["age"] == "All Ages", "screened_per_million"].iloc[0], color=INK2, lw=0.8, ls="--")
    ax.set_xticks(range(len(r)), r["age"].str.replace(" years", "").str.replace(" year", ""), rotation=60, ha="right")
    ax.set_ylabel("Persons screened per million population")
    ax.set_title("A. Sampling intensity by age group")
    ax.text(7, rr["screened_per_million"].iloc[0] + 3, "all ages: 69", ha="center", fontsize=7.5, color=INK2)
    ax.legend(handles=[Patch(color=C1, label="Adults 20-59"), Patch(color=C2, label="Other ages (oversampled)")],
              loc="upper center", fontsize=7.5, ncol=2, bbox_to_anchor=(0.5, -0.32))

    ax = axes[1]
    g = a.groupby("age_group", observed=True)
    samp = 100 * g.size() / len(a)
    pop = 100 * g["wt_mec"].sum() / a["wt_mec"].sum()
    x = np.arange(len(samp))
    ax.bar(x - 0.18, samp, 0.34, color=C1, label="Share of sample")
    ax.bar(x + 0.18, pop, 0.34, color=C2, label="Share of population (weighted)")
    ax.set_xticks(x, [f"{l}" for l in samp.index]); ax.set_xlabel("Age group (years)")
    ax.set_ylabel("Percent of analytic sample"); ax.set_title("B. Sample vs population")
    ax.legend(loc="upper center", fontsize=7.5, bbox_to_anchor=(0.5, -0.22))

    ax = axes[2]
    data = [a.loc[a["age_group"] == l, "wt_mec"] / 1000 for l in config.AGE_LABELS]
    bp = ax.boxplot(data, tick_labels=config.AGE_LABELS, widths=0.45, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, lw=1.2))
    for p in bp["boxes"]:
        p.set(facecolor="#e8f1fc", edgecolor=C1)
    ax.set_ylabel("MEC weight (thousand persons represented)")
    ax.set_xlabel("Age group (years)"); ax.set_title("C. Weight per participant")
    fig.tight_layout()
    return _save(fig, "fig03_weights")


def fig_sbp(a):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bins = np.arange(65, 222.5, 5)
    ax.hist(a["sbp"], bins=bins, weights=np.full(len(a), 100 / len(a)), color=C1, alpha=0.85,
            rwidth=0.9, label="Sample (unweighted)")
    ax.hist(a["sbp"], bins=bins, weights=100 * a["wt_mec"] / a["wt_mec"].sum(), histtype="step",
            color=C2, lw=2, label="Population estimate (weighted)")
    for t, lab in [(120, "120"), (130, "130"), (140, "140")]:
        ax.axvline(t, color=INK2, lw=0.8, ls=":")
        ax.text(t + 0.8, ax.get_ylim()[1] * 0.97, lab, fontsize=7.5, color=INK2, va="top")
    ax.set_xlabel("Systolic blood pressure, mean of up to 3 readings (mmHg)")
    ax.set_ylabel("Percent of adults per 5-mmHg bin")
    ax.set_title(f"Distribution of systolic blood pressure (n = {len(a):,})")
    ax.legend(loc="upper right", fontsize=8, bbox_to_anchor=(1, 0.85))
    return _save(fig, "fig04_sbp_distribution")


def fig_sleep(a):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    vc = a["sleep_wd"].value_counts(normalize=True).sort_index() * 100
    whole = (vc.index % 1 == 0)
    ax.bar(vc.index[whole], vc[whole], width=0.38, color=C1, label="Whole hour")
    ax.bar(vc.index[~whole], vc[~whole], width=0.38, color=C2, label="Half hour")
    ax.set_xticks(range(2, 15)); ax.set_xticklabels(["<3"] + [str(i) for i in range(3, 14)] + [">=14"])
    ax.set_xlabel("Reported sleep on weekdays/workdays, SLD012 (hours)")
    ax.set_ylabel("Percent of adults"); ax.set_title("A. Weekday sleep: heaping at whole hours")
    ax.legend(fontsize=8)

    ax = axes[1]
    bins = np.arange(2, 14.51, 0.5)
    for lo, hi, lab in zip(config.SLEEP_BINS[:-1], config.SLEEP_BINS[1:], config.SLEEP_LABELS):
        s = a.loc[(a["sleep_avg"] >= lo) & (a["sleep_avg"] < hi), "sleep_avg"]
        ax.hist(s, bins=bins, weights=np.full(len(s), 100 / len(a)), color=SLEEP_COLORS[lab],
                rwidth=0.85, label=lab)
    for c in (7, 9):
        ax.axvline(c, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("Habitual sleep = (5 x weekday + 2 x weekend) / 7 (hours/day)")
    ax.set_ylabel("Percent of adults per 30-min bin"); ax.set_title("B. Habitual sleep and categories")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, "fig05_sleep_distribution")


def fig_weighted_vs_unweighted(freq):
    keep = {"age_group": None, "sex": ["Women"], "race": None, "sleep_cat": None,
            "htn": ["Yes"], "bp_med": ["Yes"], "bmi_cat": ["Obesity (>=30)"]}
    rows = []
    for var, levels in keep.items():
        sub = freq[(freq["var"] == var) & (freq["level"] != "Missing")]
        if levels:
            sub = sub[sub["level"].isin(levels)]
        rows.append(sub)
    t = pd.concat(rows).iloc[::-1].reset_index(drop=True)
    names = {"htn": "Hypertension", "bp_med": "On BP medication", "sex": "Sex: ", "age_group": "Age ",
             "race": "", "sleep_cat": "Sleep: ", "bmi_cat": "BMI: "}
    labels = [("Hypertension" if v == "htn" else "On BP medication" if v == "bp_med" else names[v] + l)
              for v, l in zip(t["var"], t["level"])]
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    y = np.arange(len(t))
    ax.hlines(y, t["pct_unweighted"], t["pct_weighted"], color=AXIS, lw=2)
    ax.scatter(t["pct_unweighted"], y, s=42, color=C1, zorder=3, edgecolor="white", lw=1.5, label="Sample (unweighted)")
    ax.scatter(t["pct_weighted"], y, s=42, color=C2, zorder=3, edgecolor="white", lw=1.5, label="Population (weighted)")
    ax.set_yticks(y, labels); ax.set_xlabel("Percent of adults")
    ax.set_xlim(0, 75); ax.grid(axis="y", visible=False)
    ax.set_title("Unweighted vs weighted percentages, analytic sample")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, "fig06_weighted_vs_unweighted")


def fig_sbp_by_sleep(a):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9), sharey=True)
    for ax, (med, title) in zip(axes, [(0, "A. Not taking BP medication"), (1, "B. Taking BP medication")]):
        sub = a[a["bp_med"] == med]
        data = [sub.loc[sub["sleep_cat"] == c, "sbp"] for c in config.SLEEP_LABELS]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True,
                        medianprops=dict(color=INK, lw=1.3),
                        flierprops=dict(marker="o", ms=2, mfc=MUTED, mec="none", alpha=0.5))
        for p, c in zip(bp["boxes"], config.SLEEP_LABELS):
            p.set(facecolor=SLEEP_COLORS[c], alpha=0.35, edgecolor=SLEEP_COLORS[c])
        wm = [ws.mean(s, sub.loc[s.index, "wt_mec"]) for s in data]
        ax.scatter(range(1, 4), wm, marker="D", s=30, color=INK, zorder=4, label="Weighted mean")
        ax.set_xticks(range(1, 4), [f"{c.split(' (')[0]}\n({c.split(' (')[1]}\nn = {len(s):,}"
                                    for c, s in zip(config.SLEEP_LABELS, data)], fontsize=8)
        ax.set_title(title)
    axes[0].set_ylabel("Systolic blood pressure (mmHg)")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Systolic BP by habitual sleep category (box = Q1-Q3, line = median)", x=0.01, ha="left",
                 fontsize=10, weight="bold")
    fig.tight_layout()
    return _save(fig, "fig07_sbp_by_sleep")


def fig_htn_by_sleep_age(cmp, a):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    t = cmp[cmp["age_stratum"] != "All ages"]
    x = np.arange(len(config.AGE_LABELS))
    for j, c in enumerate(config.SLEEP_LABELS):
        v = t[t["sleep_cat"] == c].set_index("age_stratum").loc[config.AGE_LABELS, "htn_pct_w"]
        ax.bar(x + (j - 1) * 0.26, v, 0.24, color=SLEEP_COLORS[c], label=c)
    ax.set_xticks(x, config.AGE_LABELS); ax.set_xlabel("Age group (years)")
    ax.set_ylabel("Weighted % with hypertension"); ax.set_ylim(0, 100)
    ax.set_title("A. Hypertension by sleep within age groups"); ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[1]
    b = pd.cut(a["sleep_avg"], [0, 5, 6, 7, 8, 9, 10, 24], right=False,
               labels=["<5", "5-", "6-", "7-", "8-", "9-", ">=10"])
    g = pd.DataFrame({"b": b, "sbp": a["sbp"], "w": a["wt_mec"]}).groupby("b", observed=True)
    m = g.apply(lambda s: ws.mean(s["sbp"], s["w"]), include_groups=False)
    n = g.size()
    ax.plot(range(len(m)), m.values, color=C1, lw=2, zorder=2)
    ax.scatter(range(len(m)), m.values, s=n.values / 6, color=C1, edgecolor="white", lw=1.5, zorder=3)
    for i, (mv, nv) in enumerate(zip(m.values, n.values)):
        ax.text(i, mv + 0.6, f"n={nv}", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(range(len(m)), m.index); ax.set_xlabel("Habitual sleep (hours/day; '7-' = 7 to <8)")
    ax.set_ylabel("Weighted mean SBP (mmHg)"); ax.set_title("B. Mean SBP across 1-hour sleep bins")
    ax.set_ylim(115, 130)
    ax.text(0.01, 0.02, "y-axis does not start at 0: differences are a few mmHg", transform=ax.transAxes,
            fontsize=7, color=INK2)
    fig.tight_layout()
    return _save(fig, "fig08_htn_sbp_by_sleep")


def fig_missingness(miss):
    t = miss.sort_values("pct_missing")
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    ax.barh(t["variable"], t["pct_missing"], color=C1, height=0.55)
    for y, (p, n) in enumerate(zip(t["pct_missing"], t["n_missing"])):
        ax.text(p + 0.2, y, f"{p:.1f}% (n={n})", va="center", fontsize=7.5, color=INK2)
    ax.set_xlabel(f"Percent missing among examined, non-pregnant adults 20+ (n = {t['denominator'].iloc[0]:,})")
    ax.set_xlim(0, max(16, t["pct_missing"].max() + 4)); ax.grid(axis="y", visible=False)
    ax.set_title("Missing data by variable before the completeness criteria")
    return _save(fig, "fig09_missingness")
