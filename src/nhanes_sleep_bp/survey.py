"""Design-based inference for the NHANES complex sample (Phase 3).

NHANES is a stratified, multistage cluster sample. In the public files the design
is summarised by three variables: the exam weight ``WTMEC2YR``, the stratum
``SDMVSTRA`` (15 strata) and the primary sampling unit ``SDMVPSU`` (2 PSUs per
stratum = 30 clusters). This module turns them into point estimates, standard
errors, confidence intervals and tests that respect that design.

Three ideas are used (all taught at the level of the course; details in the report):

1. **Point estimate.** A weighted mean (or proportion) is  sum(w*y) / sum(w).
2. **Taylor linearization (main method).** Any estimate is written as a *sum over
   people of a small "influence" contribution*. Adding these contributions up inside
   each PSU gives one number per cluster; the variance is then the spread of the
   cluster totals around their stratum mean:

       Var = sum_h  n_h/(n_h - 1)  *  sum_j (u_hj - mean_h u)^2

   (h = stratum, j = PSU, u_hj = sum of the contributions of the people in PSU hj).
   This is the "ultimate cluster / with-replacement" formula used by the survey
   packages recommended by NCHS.
3. **Replicate methods (checks and bootstrap).** Delete-one-PSU jackknife and the
   Rao-Wu rescaled bootstrap re-weight the sample by dropping or duplicating whole
   PSUs, so the unit that is resampled is the cluster, never the individual.

Subpopulations (for example "short sleepers") are always analysed by giving the
people outside the subpopulation a contribution of zero and *keeping the whole
design*. Dropping those people before computing variances would change the number
of PSUs per stratum and give wrong standard errors.

Degrees of freedom for t critical values: number of PSUs - number of strata
(30 - 15 = 15), as recommended by NCHS for NHANES.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# Estimates carrying their linearized contributions
# --------------------------------------------------------------------------
@dataclass
class Est:
    """A point estimate together with its per-person linearized contributions.

    ``infl[i]`` is the first-order contribution of person *i* to the error of the
    estimate, i.e. estimate - truth ~ sum_i infl[i]. Because contributions add,
    differences, ratios and logs of estimates are handled by the delta method just
    by combining their contribution vectors.
    """
    value: float
    infl: np.ndarray
    design: "Design"

    # --- standard error, interval, test ------------------------------------
    @property
    def var(self):
        return float(self.design.cov(self.infl[:, None])[0, 0])

    @property
    def se(self):
        return float(np.sqrt(self.var))

    def ci(self, level=0.95, df=None):
        df = self.design.df if df is None else df
        t = stats.t.ppf(0.5 + level / 2, df)
        return self.value - t * self.se, self.value + t * self.se

    def t_stat(self, null=0.0):
        return (self.value - null) / self.se

    def p_value(self, null=0.0, df=None):
        """Two-sided p-value from a t distribution with the design degrees of freedom."""
        df = self.design.df if df is None else df
        return float(2 * stats.t.sf(abs(self.t_stat(null)), df))

    # --- algebra (delta method) ---------------------------------------------
    def __sub__(self, o):
        return Est(self.value - o.value, self.infl - o.infl, self.design)

    def __add__(self, o):
        return Est(self.value + o.value, self.infl + o.infl, self.design)

    def scale(self, c):
        return Est(self.value * c, self.infl * c, self.design)

    def log(self):
        return Est(float(np.log(self.value)), self.infl / self.value, self.design)

    def logit(self):
        p = self.value
        return Est(float(np.log(p / (1 - p))), self.infl / (p * (1 - p)), self.design)

    def ratio(self, o):
        """Ratio of two estimates, e.g. a prevalence ratio."""
        r = self.value / o.value
        return Est(r, (self.infl - r * o.infl) / o.value, self.design)


# --------------------------------------------------------------------------
# The design
# --------------------------------------------------------------------------
class Design:
    """Strata, PSUs and weights of a stratified cluster sample."""

    def __init__(self, weights, strata, psu):
        self.w = np.asarray(weights, float)
        strata, psu = np.asarray(strata), np.asarray(psu)
        codes, uniques = pd.MultiIndex.from_arrays([strata, psu]).factorize()
        self.cluster = np.asarray(codes)                       # cluster id of each person (0..C-1)
        self.n_cluster = len(uniques)
        s_codes, _ = pd.factorize(np.asarray(uniques.get_level_values(0)))
        self.stratum_of_cluster = np.asarray(s_codes)
        self.n_strata = int(self.stratum_of_cluster.max()) + 1
        self.n_h = np.bincount(self.stratum_of_cluster)         # PSUs per stratum
        if (self.n_h < 2).any():
            raise ValueError("a stratum has a single PSU (lonely PSU): variance not estimable")
        self.df = self.n_cluster - self.n_strata
        self.n = len(self.w)

    # --- variance machinery --------------------------------------------------
    def cluster_totals(self, U):
        """Sum the contributions U (n x k) within each PSU -> (C x k)."""
        U = np.asarray(U, float)
        out = np.zeros((self.n_cluster, U.shape[1]))
        for j in range(U.shape[1]):
            out[:, j] = np.bincount(self.cluster, weights=U[:, j], minlength=self.n_cluster)
        return out

    def cov(self, U):
        """Design covariance matrix of the totals of the contribution columns of U."""
        T = self.cluster_totals(U)
        stratum_mean = np.zeros((self.n_strata, T.shape[1]))
        np.add.at(stratum_mean, self.stratum_of_cluster, T)
        stratum_mean /= self.n_h[:, None]
        D = T - stratum_mean[self.stratum_of_cluster]
        f = (self.n_h / (self.n_h - 1.0))[self.stratum_of_cluster]
        return (D * f[:, None]).T @ D

    # --- estimators ----------------------------------------------------------
    def _domain(self, y, domain):
        ok = ~np.isnan(y)
        return ok if domain is None else (np.asarray(domain, bool) & ok)

    def mean(self, y, domain=None):
        """Weighted mean (or proportion, if y is 0/1) in a domain, with linearization."""
        y = np.asarray(y, float)
        d = self._domain(y, domain)
        wd = self.w * d
        tot = wd.sum()
        yy = np.where(d, y, 0.0)
        m = (wd * yy).sum() / tot
        return Est(float(m), wd * (yy - m) / tot, self)

    def weighted_sd(self, y, domain=None):
        y = np.asarray(y, float)
        d = self._domain(y, domain)
        wd = self.w * d
        m = (wd * np.where(d, y, 0)).sum() / wd.sum()
        return float(np.sqrt((wd * np.where(d, y - m, 0) ** 2).sum() / wd.sum()))

    def n_in(self, y, domain=None):
        return int(self._domain(np.asarray(y, float), domain).sum())

    def wald(self, ests):
        """Wald test that every estimate in ``ests`` equals zero (e.g. several contrasts).

        Returns chi-square-type statistic W = theta' V^-1 theta and the adjusted F
        (Korn & Graubard 1990): F = (d - k + 1) / (d k) * W  ~  F(k, d - k + 1),
        with d = design degrees of freedom and k = number of contrasts.
        """
        theta = np.array([e.value for e in ests])
        V = self.cov(np.column_stack([e.infl for e in ests]))
        W = float(theta @ np.linalg.solve(V, theta))
        k, d = len(ests), self.df
        F = (d - k + 1) / (d * k) * W
        return {"W": W, "F": float(F), "df1": k, "df2": d - k + 1,
                "p": float(stats.f.sf(F, k, d - k + 1)), "V": V, "theta": theta}

    # --- replicate weights ------------------------------------------------------
    def jackknife_weights(self):
        """Delete-one-PSU jackknife (JKn): one replicate per PSU. Returns (W, scale)."""
        W = np.tile(self.w[:, None], (1, self.n_cluster))
        scale = np.empty(self.n_cluster)
        for c in range(self.n_cluster):
            h = self.stratum_of_cluster[c]
            in_h = self.stratum_of_cluster[self.cluster] == h
            W[in_h, c] *= self.n_h[h] / (self.n_h[h] - 1.0)
            W[self.cluster == c, c] = 0.0
            scale[c] = (self.n_h[h] - 1.0) / self.n_h[h]
        return W, scale

    def rao_wu_weights(self, B, rng):
        """Rao-Wu (1988) rescaled bootstrap weights, resampling PSUs within strata.

        In each stratum, m_h = n_h - 1 PSUs are drawn with replacement; a PSU drawn
        r times gets its weights multiplied by n_h/m_h * r (others by 0). With 2 PSUs
        per stratum this means: keep one randomly chosen PSU per stratum and double
        its weights. Returns an (n x B) weight matrix.
        """
        counts = np.zeros((self.n_cluster, B))
        for h in range(self.n_strata):
            members = np.flatnonzero(self.stratum_of_cluster == h)
            n_h = len(members)
            m_h = n_h - 1
            draws = rng.integers(0, n_h, size=(m_h, B))
            for j in range(n_h):
                counts[members[j]] = (draws == j).sum(axis=0) * (n_h / m_h)
        return self.w[:, None] * counts[self.cluster]


# --------------------------------------------------------------------------
# Statistics evaluated with a matrix of replicate weights
# --------------------------------------------------------------------------
def rep_mean(y, domain, Wrep):
    """Weighted mean in a domain for every column of the replicate-weight matrix."""
    y = np.asarray(y, float)
    d = (np.asarray(domain, bool) if domain is not None else np.ones(len(y), bool)) & ~np.isnan(y)
    Wd = Wrep[d]
    return (Wd * y[d, None]).sum(axis=0) / Wd.sum(axis=0)


def weighted_quantile(x, q, w):
    """Weighted quantile (same rule as Phase 1: centred cumulative weights, linear interpolation)."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    keep = ~np.isnan(x) & (w > 0)
    x, w = x[keep], w[keep]
    order = np.argsort(x, kind="mergesort")
    x, w = x[order], w[order]
    cw = (np.cumsum(w) - 0.5 * w) / w.sum()
    return float(np.interp(q, cw, x))


def rep_quantile(y, domain, Wrep, q=0.5):
    """Weighted quantile in a domain for every replicate-weight column."""
    y = np.asarray(y, float)
    d = (np.asarray(domain, bool) if domain is not None else np.ones(len(y), bool)) & ~np.isnan(y)
    yd, Wd = y[d], Wrep[d]
    order = np.argsort(yd, kind="mergesort")
    yd, Wd = yd[order], Wd[order]
    out = np.empty(Wd.shape[1])
    for b in range(Wd.shape[1]):
        w = Wd[:, b]
        pos = w > 0
        cw = (np.cumsum(w[pos]) - 0.5 * w[pos]) / w[pos].sum()
        out[b] = np.interp(q, cw, yd[pos])
    return out


def jackknife_se(theta_reps, theta, scale):
    """JKn standard error: sqrt( sum_r scale_r (theta_r - theta)^2 )."""
    return float(np.sqrt(np.sum(scale * (np.asarray(theta_reps) - theta) ** 2)))


def bootstrap_ci(theta_reps, level=0.95):
    """Percentile interval from replicate estimates."""
    a = (1 - level) / 2
    return tuple(np.quantile(theta_reps, [a, 1 - a]))


# --------------------------------------------------------------------------
# Interval variants for a proportion
# --------------------------------------------------------------------------
def logit_ci(est, level=0.95):
    """CI for a proportion built on the logit scale and back-transformed (stays inside 0-1)."""
    lg = est.logit()
    t = stats.t.ppf(0.5 + level / 2, est.design.df)
    lo, hi = lg.value - t * lg.se, lg.value + t * lg.se
    return 1 / (1 + np.exp(-lo)), 1 / (1 + np.exp(-hi))


def korn_graubard_ci(est, n, level=0.95):
    """Korn-Graubard (1998) interval, the NCHS standard for proportions.

    Uses an *effective sample size* n_eff = p(1-p) / Var (the size of a simple random sample
    that would give the same variance), reduced by (t_{n-1}/t_{df})^2 for the small number of
    design degrees of freedom, and the exact (Clopper-Pearson) beta formula.
    """
    p, v, df = est.value, est.var, est.design.df
    a = 1 - level
    n_eff = p * (1 - p) / v                      # = n / DEFF
    n_eff *= (stats.t.ppf(1 - a / 2, n - 1) / stats.t.ppf(1 - a / 2, df)) ** 2
    n_eff = min(n_eff, n)
    x = p * n_eff
    lo = stats.beta.ppf(a / 2, x, n_eff - x + 1) if x > 0 else 0.0
    hi = stats.beta.ppf(1 - a / 2, x + 1, n_eff - x) if x < n_eff else 1.0
    return float(lo), float(hi)
