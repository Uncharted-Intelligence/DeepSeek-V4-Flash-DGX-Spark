# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Uncharted Intelligence
"""Summary statistics for benchmark samples."""

import math
import statistics

try:
    from scipy import stats as _scipy_stats
except ImportError:
    _scipy_stats = None

_NORMAL_Z95 = 1.959963984540054


def _betacf(a, b, x):
    """Evaluate the continued fraction for the regularized incomplete beta I_x(a, b)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    d = 1.0 / (tiny if abs(d) < tiny else d)
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + aa * d
            d = tiny if abs(d) < tiny else d
            c = 1.0 + aa / c
            c = tiny if abs(c) < tiny else c
            d = 1.0 / d
            delta = d * c
            h *= delta
        if abs(delta - 1.0) <= 1e-15:
            break
    return h


def _student_t_two_sided_tail(df, t):
    """Exact two-sided Student-t tail P(|T_df| >= t) = I_{df/(df+t^2)}(df/2, 1/2)."""
    a = 0.5 * df
    t2 = t * t
    denom = df + t2
    x, y = df / denom, t2 / denom
    if a > 100.0:
        # Asymptotic ln(Gamma(a + 1/2) / Gamma(a)) avoids cancellation in lgamma differences for large df.
        log_ratio = (
            0.5 * math.log(a)
            + math.log1p(-1.0 / (8.0 * a) + 1.0 / (128.0 * a * a) + 5.0 / (1024.0 * a * a * a))
            - 0.5 * math.log(math.pi)
        )
    else:
        log_ratio = math.lgamma(a + 0.5) - math.lgamma(a) - 0.5 * math.log(math.pi)
    front = math.exp(log_ratio + a * math.log1p(-y) + 0.5 * math.log(y))
    if x < (a + 1.0) / (a + 2.5):
        return front * _betacf(a, 0.5, x) / a
    return 1.0 - front * _betacf(0.5, a, y) / 0.5


def _t_crit_95_stdlib(df):
    """Pure-Python fallback for the two-sided 95% Student-t critical value (df >= 1)."""
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df}")
    if df >= 1e9:
        return _NORMAL_Z95 + (_NORMAL_Z95 ** 3 + _NORMAL_Z95) / (4.0 * df)
    lo, hi = 1.9, 13.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _student_t_two_sided_tail(df, mid) > 0.05:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def t_crit_95(df):
    """Two-sided 95% Student-t critical value t_{0.975, df} for df >= 1."""
    if df < 1:
        raise ValueError(f"degrees of freedom must be >= 1, got {df}")
    if _scipy_stats is not None:
        return float(_scipy_stats.t.ppf(0.975, df))
    return _t_crit_95_stdlib(df)


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def percentile(vals, q):
    """Nearest-rank percentile (q in 0..100), or None for no values."""
    v = sorted(x for x in vals if finite(x))
    return v[max(0, math.ceil(q / 100 * len(v)) - 1)] if v else None


def summary(vals):
    """{mean, median, sd, ci95, n, min, max} of the finite values (sample sd, half-width of the 95 % interval of
    the mean), or None when there are none."""
    v = [x for x in vals if finite(x)]
    if not v:
        return None
    n, mean = len(v), statistics.fmean(v)
    sd = ci95 = None
    if n > 1:
        sd = statistics.stdev(v)
        ci95 = t_crit_95(n - 1) * sd / math.sqrt(n)
    out = {"mean": mean, "median": statistics.median(v), "sd": sd, "ci95": ci95, "n": n, "min": min(v), "max": max(v)}
    return {k: round(x, 3) if isinstance(x, float) else x for k, x in out.items()}
