"""Unit tests for the Phase 2 probability code, on small hand-checkable data."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nhanes_sleep_bp import config, probability as pr  # noqa: E402

S, R, L = config.SLEEP_LABELS


@pytest.fixture(autouse=True)
def _tables_to_tmp(tmp_path, monkeypatch):
    """Keep the toy tables out of reports/phase2/tables."""
    monkeypatch.setattr(config, "TABLE_DIR2", tmp_path)


def _toy():
    # 4 short sleepers (2 hypertensive), 4 recommended (1), 2 long (2); one heavy weight
    sleep = [S] * 4 + [R] * 4 + [L] * 2
    htn = [1, 1, 0, 0, 1, 0, 0, 0, 1, 1]
    return pd.DataFrame({
        "sleep_cat": pd.Categorical(sleep, config.SLEEP_LABELS), "htn": np.array(htn, float),
        "sbp": [140, 135, 120, 110, 131, 100, 115, 118, 150, 125], "sex": ["Men", "Women"] * 5,
        "age_group": pd.Categorical(["20-39"] * 5 + ["60+"] * 5, config.AGE_LABELS),
        "wt_mec": [1, 1, 1, 1, 1, 1, 1, 1, 1, 3.0],
    })


def test_binomial_pmf_sums_to_one_and_has_mean_np():
    n, p = 20, 0.3
    pmf = np.array([pr.binom_pmf(k, n, p) for k in range(n + 1)])
    assert pmf.sum() == pytest.approx(1)
    assert (np.arange(n + 1) * pmf).sum() == pytest.approx(n * p)


def test_conditional_and_joint_probabilities():
    a = _toy()
    e = pr.events(a)
    assert pr.p(e["H"]) == pytest.approx(5 / 10)
    assert pr.p(e.loc[e["S"] == 1, "H"]) == pytest.approx(2 / 4)       # P(H | S)
    assert pr.p(e["S"] * e["H"]) == pytest.approx(2 / 10)              # P(S and H)
    assert pr.p(e["H"], a["wt_mec"]) == pytest.approx(7 / 12)          # weighted P(H)


def test_bayes_matches_direct_count():
    a = _toy()
    b = pr.bayes(a, pr.events(a))
    assert np.allclose(b["bayes_p_c_given_h"], b["direct_p_c_given_h"])


def test_total_probability_reproduces_both_versions():
    a = _toy()
    t, s = pr.total_probability(a, pr.events(a))
    assert s["sample_mix_sample_rates"] == pytest.approx(s["p_h"])
    assert s["pop_mix_pop_rates"] == pytest.approx(s["p_h_w"])
