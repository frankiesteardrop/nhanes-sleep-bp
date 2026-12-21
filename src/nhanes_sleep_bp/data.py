"""Load, merge, recode and filter the NHANES files.

Pipeline:  load_raw()  ->  merge_files()  ->  derive_variables()  ->  analytic_flow()
Each step is pure (returns new objects) so it can be re-run and unit-tested.
"""
import numpy as np
import pandas as pd

from . import config


# --------------------------------------------------------------------------
# 1. Load and merge (requirement A1)
# --------------------------------------------------------------------------
def load_raw():
    """Read every SAS transport (.xpt) file listed in config.FILES."""
    raw = {}
    for name in config.FILES:
        df = pd.read_sas(config.DATA_RAW / f"{name}.xpt", format="xport", encoding="utf-8")
        df["SEQN"] = df["SEQN"].astype("int64")
        raw[name] = df
    return raw


def merge_files(raw):
    """Left-join every component onto DEMO_L by the common key SEQN.

    DEMO_L contains every sampled participant, so it is the spine; each other
    file holds at most one row per SEQN (checked), so the join is one-to-one
    and can never duplicate a person.
    """
    demo = raw["DEMO_L"]
    rows = []
    merged = demo.copy()
    for name, df in raw.items():
        n_rows, n_unique = len(df), df["SEQN"].nunique()
        if n_rows != n_unique:
            raise ValueError(f"{name}: SEQN is not unique ({n_rows} rows, {n_unique} ids)")
        in_demo = df["SEQN"].isin(demo["SEQN"]).sum()
        if name != "DEMO_L":
            merged = merged.merge(df, on="SEQN", how="left", validate="one_to_one")
        rows.append({
            "file": name, "component": config.FILES[name][0],
            "description": config.FILES[name][1], "eligible": config.FILES[name][2],
            "rows": n_rows, "unique_seqn": n_unique, "matched_in_demo": int(in_demo),
            "rows_after_merge": len(merged),
        })
    report = pd.DataFrame(rows)
    if len(merged) != len(demo):
        raise ValueError("merge changed the number of participants")
    return merged, report


# --------------------------------------------------------------------------
# 2. Recodes and derived variables (tasks 4-5)
# --------------------------------------------------------------------------
def _clean_codes(s, missing_codes):
    """Set NHANES 'Refused' / 'Don't know' codes to missing."""
    return s.where(~s.isin(missing_codes))


def _hhmm_to_hours(s):
    t = pd.to_datetime(s.where(s.str.match(r"^\d{2}:\d{2}$", na=False)), format="%H:%M", errors="coerce")
    return t.dt.hour + t.dt.minute / 60


def derive_variables(m):
    d = pd.DataFrame({"SEQN": m["SEQN"]})

    # design variables
    d["exam_status"] = m["RIDSTATR"]
    d["wt_mec"] = m["WTMEC2YR"]
    d["wt_int"] = m["WTINT2YR"]
    d["strata"] = m["SDMVSTRA"].astype(int)
    d["psu"] = m["SDMVPSU"].astype(int)

    # demographics
    d["age"] = m["RIDAGEYR"]
    d["age_topcoded"] = m["RIDAGEYR"].eq(config.AGE_TOPCODE)
    d["age_group"] = pd.cut(m["RIDAGEYR"], config.AGE_BINS, right=False, labels=config.AGE_LABELS)
    d["sex"] = m["RIAGENDR"].map(config.SEX_LABELS)
    d["race"] = m["RIDRETH3"].map(config.RACE_LABELS)
    d["education"] = _clean_codes(m["DMDEDUC2"], [7, 9]).map(config.EDUC_LABELS)
    d["pir"] = m["INDFMPIR"]
    d["pir_cat"] = pd.cut(m["INDFMPIR"], config.PIR_BINS, right=False, labels=config.PIR_LABELS)
    d["pregnant"] = m["RIDEXPRG"].eq(1)          # released only for women 20-44

    # blood pressure: mean of all available oscillometric readings (NCHS rule)
    sys_cols, dia_cols = ["BPXOSY1", "BPXOSY2", "BPXOSY3"], ["BPXODI1", "BPXODI2", "BPXODI3"]
    d["n_sbp"] = m[sys_cols].notna().sum(axis=1)
    d["n_dbp"] = m[dia_cols].notna().sum(axis=1)
    d["sbp"] = m[sys_cols].mean(axis=1)
    d["dbp"] = m[dia_cols].mean(axis=1)
    d["sbp1"], d["sbp2"], d["sbp3"] = (m[c] for c in sys_cols)
    d["sbp_range"] = m[sys_cols].max(axis=1) - m[sys_cols].min(axis=1)
    d["sbp_le_dbp_any"] = (m[sys_cols].values <= m[dia_cols].values).any(axis=1)

    # antihypertensive medication: BPQ150 is asked only if BPQ020 == 1 (skip pattern)
    bpq020 = _clean_codes(m["BPQ020"], [7, 9])
    bpq150 = _clean_codes(m["BPQ150"], [7, 9])
    med = pd.Series(np.nan, index=m.index)
    med[bpq020.eq(2)] = 0                        # never told -> structurally not on treatment
    med[bpq020.eq(1) & bpq150.eq(2)] = 0
    med[bpq020.eq(1) & bpq150.eq(1)] = 1
    d["bp_med"] = med
    d["told_htn"] = bpq020.map({1: 1.0, 2: 0.0})

    # hypertension, 2017 ACC/AHA definition as implemented by NCHS (Data Brief 511)
    has_bp = (d["n_sbp"] > 0) & (d["n_dbp"] > 0)
    high = (d["sbp"] >= config.HTN_SBP) | (d["dbp"] >= config.HTN_DBP)
    htn = pd.Series(np.nan, index=m.index)
    htn[has_bp] = 0
    htn[high | bpq150.eq(1)] = 1
    d["htn"] = htn
    # measured-BP category (ignores treatment)
    cat = pd.Series(pd.NA, index=m.index, dtype="object")
    s, di = d["sbp"], d["dbp"]
    cat[has_bp & (s < 120) & (di < 80)] = "Normal"
    cat[has_bp & s.between(120, 130, inclusive="left") & (di < 80)] = "Elevated"
    cat[has_bp & (s.between(130, 140, inclusive="left") | di.between(80, 90, inclusive="left"))] = "Stage 1"
    cat[has_bp & ((s >= 140) | (di >= 90))] = "Stage 2"
    d["bp_cat"] = pd.Categorical(cat, ["Normal", "Elevated", "Stage 1", "Stage 2"], ordered=True)

    # sleep: weekday (SLD012), weekend (SLD013) and habitual weekly average
    d["sleep_wd"], d["sleep_we"] = m["SLD012"], m["SLD013"]
    d["sleep_avg"] = (5 * m["SLD012"] + 2 * m["SLD013"]) / 7
    d["sleep_cat"] = pd.cut(d["sleep_avg"], config.SLEEP_BINS, right=False,
                            labels=config.SLEEP_LABELS)
    d["sleep_wd_cat"] = pd.cut(d["sleep_wd"], config.SLEEP_BINS, right=False,
                               labels=config.SLEEP_LABELS)
    d["sleep_censored"] = (m[["SLD012", "SLD013"]].isin([config.SLEEP_BOTTOM_CODE,
                                                          config.SLEEP_TOP_CODE])).any(axis=1)
    # recompute weekday hours from reported clock times (consistency check)
    bed, wake = _hhmm_to_hours(m["SLQ300"].astype("string")), _hhmm_to_hours(m["SLQ310"].astype("string"))
    # NCHS rounds to the nearest half hour with halves rounded up (7.25 h -> 7.5 h)
    d["sleep_wd_from_times"] = np.floor(((wake - bed) % 24) * 2 + 0.5) / 2

    # body measures
    d["bmi"], d["waist"] = m["BMXBMI"], m["BMXWAIST"]
    d["bmi_cat"] = pd.cut(m["BMXBMI"], config.BMI_BINS, right=False, labels=config.BMI_LABELS)
    d["obese"] = (m["BMXBMI"] >= 30).astype(float).where(m["BMXBMI"].notna())
    d["severe_obese"] = (m["BMXBMI"] >= 40).astype(float).where(m["BMXBMI"].notna())

    # smoking: SMQ040 is asked only of ever-smokers (SMQ020 == 1)
    smq020 = _clean_codes(m["SMQ020"], [7, 9])
    smq040 = _clean_codes(m["SMQ040"], [7, 9])
    smoke = pd.Series(pd.NA, index=m.index, dtype="object")
    smoke[smq020.eq(2)] = "Never"
    smoke[smq020.eq(1) & smq040.eq(3)] = "Former"
    smoke[smq020.eq(1) & smq040.isin([1, 2])] = "Current"
    d["smoking"] = pd.Categorical(smoke, config.SMOKE_LABELS)

    for col in ["sex", "race", "education"]:
        order = {"sex": list(config.SEX_LABELS.values()),
                 "race": list(config.RACE_LABELS.values()),
                 "education": list(config.EDUC_LABELS.values())}[col]
        d[col] = pd.Categorical(d[col], order, ordered=(col == "education"))
    return d


# --------------------------------------------------------------------------
# 3. Analytic population (requirement A4)
# --------------------------------------------------------------------------
STEPS = [
    ("All participants in DEMO_L", None),
    ("Aged 20 years or older", lambda d: d["age"] >= config.MIN_AGE),
    ("Examined in the MEC (RIDSTATR = 2)", lambda d: d["exam_status"] == 2),
    ("Not pregnant at exam (RIDEXPRG != 1)", lambda d: ~d["pregnant"]),
    (">= 1 valid systolic and diastolic reading", lambda d: (d["n_sbp"] > 0) & (d["n_dbp"] > 0)),
    ("Weekday and weekend sleep hours reported", lambda d: d["sleep_wd"].notna() & d["sleep_we"].notna()),
    ("Antihypertensive medication status known", lambda d: d["bp_med"].notna()),
]


def analytic_flow(d):
    keep = pd.Series(True, index=d.index)
    rows = []
    for label, rule in STEPS:
        before = int(keep.sum())
        if rule is not None:
            keep &= rule(d)
        after = int(keep.sum())
        rows.append({"step": label, "n_remaining": after,
                     "n_excluded": before - after if rule is not None else 0})
    return d[keep].copy(), pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 4. Data-quality screening (task 5)
# --------------------------------------------------------------------------
def quality_checks(raw, merged, d, analytic):
    """Return a table of checks: what was looked for, how many, the decision."""
    ex = d[(d["age"] >= 20) & (d["exam_status"] == 2) & ~d["pregnant"]]
    a = analytic
    m = merged.set_index("SEQN").loc[ex["SEQN"]]
    rows = []

    def add(check, variable, count, denom, decision):
        rows.append({"check": check, "variable": variable, "count": int(count),
                     "denominator": int(denom), "decision": decision})

    dup = sum(len(df) - df["SEQN"].nunique() for df in raw.values())
    add("Duplicate records (same SEQN twice in a file)", "SEQN (all files)", dup,
        sum(len(df) for df in raw.values()), "none found; one row = one person")
    add("Refused / don't know", "BPQ020", m["BPQ020"].isin([7, 9]).sum(), len(m), "set to missing")
    add("Refused / don't know", "BPQ150", m["BPQ150"].isin([7, 9]).sum(), len(m), "set to missing")
    add("Skip pattern: BPQ150 blank because BPQ020 = No", "BPQ150",
        (m["BPQ020"].eq(2) & m["BPQ150"].isna()).sum(), len(m), "recoded to 'not on medication' (not missing)")
    add("Skip-pattern violation: BPQ150 answered but BPQ020 != Yes", "BPQ150",
        (m["BPQ150"].notna() & m["BPQ020"].ne(1)).sum(), len(m), "none found")
    add("Refused / don't know", "DMDEDUC2", m["DMDEDUC2"].isin([7, 9]).sum(), len(m), "set to missing")
    add("Refused / don't know", "SMQ020 / SMQ040",
        (m["SMQ020"].isin([7, 9]) | m["SMQ040"].isin([7, 9])).sum(), len(m), "set to missing")
    add("Refused / don't know clock times", "SLQ300 / SLQ310",
        (m["SLQ300"].isin(["77777", "99999"]) | m["SLQ310"].isin(["77777", "99999"])).sum(), len(m),
        "sleep hours missing for these persons; excluded by flow step 6")
    add("Bottom-coded sleep (value 2 = '< 3 h')", "SLD012 / SLD013",
        (m[["SLD012", "SLD013"]] == 2).any(axis=1).sum(), len(m), "kept as 2 h; category 'Short' is unaffected")
    add("Top-coded sleep (value 14 = '>= 14 h')", "SLD012 / SLD013",
        (m[["SLD012", "SLD013"]] == 14).any(axis=1).sum(), len(m), "kept as 14 h; category 'Long' is unaffected")
    agree = (a["sleep_wd_from_times"] == a["sleep_wd"])[a["sleep_wd_from_times"].notna()]
    add("SLD012 differs from hours recomputed from SLQ300/SLQ310", "SLD012",
        (~agree).sum(), len(agree), "0 expected: NCHS derivation reproduced; keep SLD012")
    add("Age top-coded at 80 (= 80 or older)", "RIDAGEYR", a["age_topcoded"].sum(), len(a),
        "kept; mean age slightly understated; use age groups")
    add("Income-to-poverty ratio missing", "INDFMPIR", a["pir"].isna().sum(), len(a),
        "kept (covariate only); reported as its own category")
    add("Income-to-poverty ratio top-coded at 5", "INDFMPIR", (a["pir"] == 5).sum(), len(a), "kept")
    add("Only one or two of the three BP readings", "BPXOSY1-3", (a["n_sbp"] < 3).sum(), len(a),
        "mean of available readings (NCHS rule)")
    add("Systolic <= diastolic in any reading", "BPXOSY/BPXODI", a["sbp_le_dbp_any"].sum(), len(a),
        "none found (device edit rule)")
    add(f"SBP readings differ by > {config.BP_READING_DIFF_FLAG} mmHg within person", "BPXOSY1-3",
        (a["sbp_range"] > config.BP_READING_DIFF_FLAG).sum(), len(a), "flagged, kept (plausible variability)")
    add(f"BMI < {config.BMI_FLAG_LOW} or > {config.BMI_FLAG_HIGH} kg/m2", "BMXBMI",
        ((a["bmi"] < config.BMI_FLAG_LOW) | (a["bmi"] > config.BMI_FLAG_HIGH)).sum(), len(a),
        "flagged, kept (measured by trained staff)")
    add("Pregnancy code present for a man", "RIDEXPRG", (m["RIDEXPRG"].notna() & m["RIAGENDR"].eq(1)).sum(),
        len(m), "none found")
    return pd.DataFrame(rows)
