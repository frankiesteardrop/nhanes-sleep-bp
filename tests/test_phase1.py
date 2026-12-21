"""Unit tests: weighted statistics and the recodes that drive the analytic sample."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nhanes_sleep_bp import data, wstats  # noqa: E402


def test_weighted_mean_equals_replication():
    # weight 3 on a value is the same as repeating it three times
    assert wstats.mean([1, 2], [3, 1]) == pytest.approx(np.mean([1, 1, 1, 2]))


def test_unweighted_median_is_textbook_median():
    assert wstats.quantile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)
    assert wstats.quantile([5, 1, 3], 0.5) == pytest.approx(3)


def test_unweighted_sd_uses_n_minus_1():
    x = [2, 4, 4, 4, 5, 5, 7, 9]
    assert wstats.sd(x) == pytest.approx(np.std(x, ddof=1))


def test_weighted_proportions_sum_to_100():
    p = wstats.proportions(pd.Series(["a", "b", "a"]), [1, 2, 1])
    assert p.sum() == pytest.approx(100)
    assert p["a"] == pytest.approx(50)


def test_kish_deff_is_one_for_equal_weights():
    assert wstats.kish_deff([5, 5, 5]) == pytest.approx(1)


def _fake_merged(**over):
    base = dict(SEQN=[1], RIDSTATR=[2], WTMEC2YR=[1000.0], WTINT2YR=[1000.0], SDMVSTRA=[173],
                SDMVPSU=[1], RIDAGEYR=[45], RIAGENDR=[1], RIDRETH3=[3], DMDEDUC2=[5], INDFMPIR=[2.0],
                RIDEXPRG=[np.nan], BPXOSY1=[120.0], BPXOSY2=[124.0], BPXOSY3=[np.nan],
                BPXODI1=[70.0], BPXODI2=[72.0], BPXODI3=[np.nan], BPQ020=[2], BPQ150=[np.nan],
                SLD012=[6.5], SLD013=[8.0], SLQ300=["23:00"], SLQ310=["05:30"],
                BMXBMI=[31.0], BMXWAIST=[100.0], SMQ020=[2], SMQ040=[np.nan])
    base.update(over)
    return pd.DataFrame(base)


def test_bp_mean_uses_available_readings_and_skip_pattern_means_no_medication():
    d = data.derive_variables(_fake_merged())
    assert d.loc[0, "sbp"] == pytest.approx(122)       # mean of two readings
    assert d.loc[0, "bp_med"] == 0                      # BPQ020 = No -> not on treatment
    assert d.loc[0, "htn"] == 0                         # 122/71 and untreated
    assert d.loc[0, "smoking"] == "Never"


def test_hypertension_from_medication_even_with_normal_bp():
    d = data.derive_variables(_fake_merged(BPQ020=[1], BPQ150=[1]))
    assert d.loc[0, "htn"] == 1


def test_sleep_average_category_and_clock_time_rule():
    d = data.derive_variables(_fake_merged())
    assert d.loc[0, "sleep_avg"] == pytest.approx((5 * 6.5 + 2 * 8) / 7)
    assert d.loc[0, "sleep_cat"] == "Short (<7 h)"
    assert d.loc[0, "sleep_wd_from_times"] == 6.5       # 23:00 -> 05:30


def test_refused_code_becomes_missing():
    d = data.derive_variables(_fake_merged(BPQ020=[9]))
    assert np.isnan(d.loc[0, "bp_med"])
