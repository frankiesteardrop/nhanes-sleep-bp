"""Unweighted and survey-weighted descriptive statistics.

Phase 1 needs point estimates only. A weighted mean is sum(w*x)/sum(w): each
person counts for the number of people in the population they represent.
Standard errors that respect strata/PSUs are deferred to Phase 3.
"""
import numpy as np
import pandas as pd


def _clean(x, w=None):
    x = np.asarray(x, dtype=float)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=float)
    ok = ~np.isnan(x) & ~np.isnan(w)
    return x[ok], w[ok]


def mean(x, w=None):
    x, w = _clean(x, w)
    return float(np.sum(w * x) / np.sum(w))


def sd(x, w=None):
    """SD with the usual n-1 divisor when unweighted; weighted version uses sum(w)."""
    x, w = _clean(x, w)
    if np.all(w == 1):
        return float(np.std(x, ddof=1))
    mu = np.sum(w * x) / np.sum(w)
    return float(np.sqrt(np.sum(w * (x - mu) ** 2) / np.sum(w)))


def quantile(x, q, w=None):
    """Quantile from centred cumulative weights with linear interpolation.

    With equal weights the median equals the textbook median (average of the
    two middle values when n is even), so weighted and unweighted results are
    computed by the same rule and differ only because of the weights.
    """
    x, w = _clean(x, w)
    order = np.argsort(x, kind="mergesort")
    x, w = x[order], w[order]
    cw = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return np.interp(q, cw, x)


def skewness(x):
    x, _ = _clean(x)
    n = len(x)
    m = x.mean()
    g1 = np.mean((x - m) ** 3) / np.mean((x - m) ** 2) ** 1.5
    return float(g1 * np.sqrt(n * (n - 1)) / (n - 2))


def proportions(cat, w=None, dropna=True):
    """Percent distribution of a categorical series (optionally weighted)."""
    s = pd.Series(cat).reset_index(drop=True)
    ww = pd.Series(np.ones(len(s)) if w is None else np.asarray(w, float))
    if dropna:
        keep = s.notna()
        s, ww = s[keep], ww[keep]
    tot = ww.groupby(s, observed=False).sum()
    return 100 * tot / tot.sum()


def kish_deff(w):
    """Kish's design effect due to unequal weighting: n*sum(w^2)/sum(w)^2."""
    w = np.asarray(w, float)
    return float(len(w) * np.sum(w ** 2) / np.sum(w) ** 2)


def summary(x, w=None):
    """Center and spread of one quantitative variable."""
    xs, ws = _clean(x, w)
    q1, med, q3 = quantile(xs, [0.25, 0.5, 0.75], ws)
    return {"n": len(xs), "mean": mean(xs, ws), "sd": sd(xs, ws), "median": med,
            "q1": q1, "q3": q3, "iqr": q3 - q1, "min": float(xs.min()), "max": float(xs.max())}
