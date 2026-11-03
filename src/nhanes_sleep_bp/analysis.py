"""Descriptive tables for Phase 1. Every table is also written to CSV."""
import numpy as np
import pandas as pd

from . import config
from . import wstats as ws

CATEGORICAL = {
    "sex": "Sex", "age_group": "Age group (years)", "race": "Race and Hispanic origin",
    "education": "Education", "pir_cat": "Family income-to-poverty ratio",
    "smoking": "Smoking status", "bmi_cat": "BMI category (kg/m2)",
    "sleep_cat": "Habitual sleep category", "bp_cat": "Measured BP category",
    "bp_med": "Taking antihypertensive medication", "htn": "Hypertension (ACC/AHA 2017)",
}
QUANTITATIVE = {
    "sbp": ("Systolic BP", "mmHg"), "dbp": ("Diastolic BP", "mmHg"),
    "sleep_avg": ("Habitual sleep (weekly average)", "h/day"),
    "sleep_wd": ("Sleep, weekdays/workdays", "h/day"), "sleep_we": ("Sleep, weekends", "h/day"),
    "age": ("Age", "years"), "bmi": ("Body mass index", "kg/m2"),
    "waist": ("Waist circumference", "cm"), "pir": ("Income-to-poverty ratio", "ratio"),
}


def _save(df, name):
    config.TABLE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.TABLE_DIR / f"{name}.csv", index=False)
    return df


def frequency_tables(a):
    rows = []
    for var, label in CATEGORICAL.items():
        s = a[var]
        if var in ("bp_med", "htn"):
            s = s.map({0.0: "No", 1.0: "Yes"})
            s = pd.Categorical(s, ["No", "Yes"])
        s = pd.Series(s, index=a.index)
        counts = s.value_counts(sort=False, dropna=False)
        pu = ws.proportions(s)
        pw = ws.proportions(s, a["wt_mec"])
        for level in list(counts.index):
            missing = pd.isna(level)
            rows.append({
                "variable": label, "var": var, "level": "Missing" if missing else str(level),
                "n": int(counts[level]),
                "pct_unweighted": np.nan if missing else pu.get(level, np.nan),
                "pct_weighted": np.nan if missing else pw.get(level, np.nan),
            })
    out = pd.DataFrame(rows)
    out = out[~((out["level"] == "Missing") & (out["n"] == 0))]
    return _save(out, "t5_frequency_tables")


def quantitative_summary(a):
    rows = []
    for var, (label, unit) in QUANTITATIVE.items():
        u = ws.summary(a[var])
        w = ws.summary(a[var], a["wt_mec"])
        rows.append({"variable": label, "var": var, "unit": unit,
                     "missing": int(a[var].isna().sum()), **u,
                     "skewness": ws.skewness(a[var]),
                     "w_mean": w["mean"], "w_sd": w["sd"], "w_median": w["median"],
                     "w_q1": w["q1"], "w_q3": w["q3"]})
    return _save(pd.DataFrame(rows), "t6_quantitative_summary")


def raw_vs_weighted(a):
    """Requirement A3: the same statistic with and without sample weights."""
    w = a["wt_mec"]
    items = [
        ("Mean systolic BP (mmHg)", a["sbp"], "mean"),
        ("Mean diastolic BP (mmHg)", a["dbp"], "mean"),
        ("Mean habitual sleep (h/day)", a["sleep_avg"], "mean"),
        ("Mean age (years)", a["age"], "mean"),
        ("Mean BMI (kg/m2)", a["bmi"], "mean"),
        ("Hypertension (%)", a["htn"], "pct"),
        ("Taking BP medication (%)", a["bp_med"], "pct"),
        ("Short sleep < 7 h (%)", (a["sleep_cat"] == config.SLEEP_LABELS[0]).astype(float), "pct"),
        ("Long sleep >= 9 h (%)", (a["sleep_cat"] == config.SLEEP_LABELS[2]).astype(float), "pct"),
        ("Obesity, BMI >= 30 (%)", a["obese"], "pct"),
        ("Aged 60+ (%)", (a["age"] >= 60).astype(float), "pct"),
        ("Women (%)", (a["sex"] == "Women").astype(float), "pct"),
        ("Non-Hispanic White (%)", (a["race"] == "Non-Hispanic White").astype(float), "pct"),
    ]
    rows = []
    for label, x, kind in items:
        k = 100 if kind == "pct" else 1
        u, wt = k * ws.mean(x), k * ws.mean(x, w)
        rows.append({"statistic": label, "kind": kind, "unweighted": u, "weighted": wt,
                     "difference": wt - u})
    return _save(pd.DataFrame(rows), "t7_raw_vs_weighted")


def weights_by_age(a):
    g = a.groupby("age_group", observed=True)
    out = pd.DataFrame({
        "n": g.size(),
        "sample_pct": 100 * g.size() / len(a),
        "population_millions": g["wt_mec"].sum() / 1e6,
        "population_pct": 100 * g["wt_mec"].sum() / a["wt_mec"].sum(),
        "median_weight": g["wt_mec"].median(),
        "mean_weight": g["wt_mec"].mean(),
    }).reset_index()
    return _save(out, "t8_weights_by_age")


def response_rates():
    """Screened / interviewed / examined counts by age (CDC response-rate table)."""
    x = pd.read_excel(config.DATA_EXTERNAL / "response_rates_2021_2023.xlsx", header=None)
    block = x.iloc[4:17, [2, 3, 4, 5, 6, 7, 8]]
    block.columns = ["age", "population", "screened", "interviewed", "rr_interview",
                     "examined", "rr_exam"]
    block = block.reset_index(drop=True)
    for c in block.columns[1:]:
        block[c] = pd.to_numeric(block[c])
    block["screened_per_million"] = block["screened"] / (block["population"] / 1e6)
    return _save(block, "t9_response_rates")


def compare_by_sleep(a):
    """Task 9: purely descriptive comparison of BP across sleep categories."""
    rows = []
    strata = [("All ages", a)] + [(g, a[a["age_group"] == g]) for g in config.AGE_LABELS]
    for sname, sub in strata:
        for cat in config.SLEEP_LABELS:
            s = sub[sub["sleep_cat"] == cat]
            u = ws.summary(s["sbp"])
            rows.append({
                "age_stratum": sname, "sleep_cat": cat, "n": len(s),
                "pct_of_stratum_w": 100 * s["wt_mec"].sum() / sub["wt_mec"].sum(),
                "sbp_mean": u["mean"], "sbp_sd": u["sd"], "sbp_median": u["median"],
                "sbp_q1": u["q1"], "sbp_q3": u["q3"],
                "sbp_mean_w": ws.mean(s["sbp"], s["wt_mec"]),
                "htn_pct": 100 * ws.mean(s["htn"]),
                "htn_pct_w": 100 * ws.mean(s["htn"], s["wt_mec"]),
                "age_mean_w": ws.mean(s["age"], s["wt_mec"]),
                "bmi_mean_w": ws.mean(s["bmi"], s["wt_mec"]),
                "med_pct_w": 100 * ws.mean(s["bp_med"], s["wt_mec"]),
                "women_pct_w": 100 * ws.mean((s["sex"] == "Women").astype(float), s["wt_mec"]),
            })
    return _save(pd.DataFrame(rows), "t10_bp_by_sleep")


def compare_by_sleep_med(a):
    rows = []
    for med, sub in a.groupby("bp_med"):
        for cat in config.SLEEP_LABELS:
            s = sub[sub["sleep_cat"] == cat]
            rows.append({"bp_med": int(med), "sleep_cat": cat, "n": len(s),
                         "sbp_mean_w": ws.mean(s["sbp"], s["wt_mec"]),
                         "sbp_median": ws.quantile(s["sbp"], 0.5)})
    return _save(pd.DataFrame(rows), "t11_sbp_by_sleep_and_medication")


def validation(d):
    """Re-create two published NCHS estimates with the same pipeline."""
    rows = []
    h = d[(d["age"] >= 18) & ~d["pregnant"] & ((d["n_sbp"] > 0) | (d["n_dbp"] > 0))]
    h = h[h["htn"].notna()]
    rows.append(("Hypertension, adults 18+ (%)", len(h), ws.mean(h["htn"], h["wt_mec"]) * 100,
                 config.NCHS_HTN["total"], config.NCHS_HTN["n"], "NCHS Data Brief 511"))
    for sex, key in [("Men", "men"), ("Women", "women")]:
        s = h[h["sex"] == sex]
        rows.append((f"Hypertension, {sex.lower()} 18+ (%)", len(s), ws.mean(s["htn"], s["wt_mec"]) * 100,
                     config.NCHS_HTN[key], None, "NCHS Data Brief 511"))
    for lo, hi, key in [(18, 40, "18-39"), (40, 60, "40-59"), (60, 200, "60+")]:
        s = h[(h["age"] >= lo) & (h["age"] < hi)]
        rows.append((f"Hypertension, ages {key} (%)", len(s), ws.mean(s["htn"], s["wt_mec"]) * 100,
                     config.NCHS_HTN[key], None, "NCHS Data Brief 511"))
    o = d[(d["age"] >= 20) & (d["exam_status"] == 2) & ~d["pregnant"] & d["bmi"].notna()]
    rows.append(("Obesity, adults 20+ (%)", len(o), ws.mean(o["obese"], o["wt_mec"]) * 100,
                 config.NCHS_OBESITY["obesity"], config.NCHS_OBESITY["n"], "NCHS Data Brief 508"))
    rows.append(("Severe obesity, adults 20+ (%)", len(o), ws.mean(o["severe_obese"], o["wt_mec"]) * 100,
                 config.NCHS_OBESITY["severe"], None, "NCHS Data Brief 508"))
    out = pd.DataFrame(rows, columns=["estimate", "n_ours", "ours", "published", "n_published", "source"])
    out["difference"] = out["ours"] - out["published"]
    return _save(out, "t12_validation_vs_nchs")


def missingness(d):
    ex = d[(d["age"] >= 20) & (d["exam_status"] == 2) & ~d["pregnant"]]
    labels = {"sbp": "Systolic BP", "dbp": "Diastolic BP", "sleep_wd": "Sleep, weekdays",
              "sleep_we": "Sleep, weekends", "bp_med": "BP medication status", "bmi": "BMI",
              "waist": "Waist circumference", "education": "Education",
              "pir": "Income-to-poverty ratio", "smoking": "Smoking status"}
    out = pd.DataFrame({"variable": list(labels.values()), "var": list(labels),
                        "n_missing": [int(ex[v].isna().sum()) for v in labels]})
    out["pct_missing"] = 100 * out["n_missing"] / len(ex)
    out["denominator"] = len(ex)
    return _save(out.sort_values("pct_missing", ascending=False), "t4_missingness")
