from math import exp, expm1, fsum, isclose, isfinite, log, sqrt, ulp
from statistics import variance
from scipy.stats import t
from ccw_d90_reporting import ARMS


def _require(valid):
    if not valid:
        raise ValueError("Mortality E-value aggregate reconciliation failed.")


def log_rr_moments(cells):
    """Delta variance of log(risk_E/risk_H) for the two clones of each original."""
    early, hold, diff = (cells[k] for k in (*ARMS, "risk_difference"))
    p, q = early["point"], hold["point"]
    _require(
        all(isfinite(x) and 0 < x <= 1 for x in (p, q))
        and isclose(diff["point"], p - q, rel_tol=0, abs_tol=2e-12)
    )
    ve, vh, vd = (c["variance"] for c in (early, hold, diff))
    _require(all(isfinite(v) and v >= 0 for v in (ve, vh, vd)))
    covariance = fsum((ve, vh, -vd)) / 2
    # A covariance reconstructed from a paired difference must be positive semidefinite.
    tolerance = 64 * ulp(max(ve, vh, vd))
    _require(abs(covariance) <= sqrt(ve) * sqrt(vh) + tolerance)
    terms = (ve / (p * p), vh / (q * q), -2 * covariance / (p * q))
    result = fsum(terms)
    _require(isfinite(result) and result >= -64 * ulp(max(map(abs, terms))))
    return log(p) - log(q), max(0.0, result)


def evalue(log_ratio):
    """Protective effects are inverted on the RR scale. RR=1 yields E=1."""
    strength = exp(abs(log_ratio))
    return strength + sqrt(strength * expm1(abs(log_ratio)))


def pooled_log_rr(fits, horizon):
    rows = [f["by_horizon"][str(horizon)] for f in fits]
    if any(c[k]["point"] is None or c[k]["point"] <= 0 for c in rows for k in ARMS):
        return {"status": "undefined_log_risk_ratio"}
    estimates = [log_rr_moments(c) for c in rows]
    values, variances = zip(*estimates, strict=True)
    m = len(fits)
    mean = fsum(values) / m
    within = fsum(variances) / m
    between = variance(values)
    total = within + (1 + 1 / m) * between
    result = {
        "risk_ratio": exp(mean),
        "evalue_point": evalue(mean),
        "within_log_variance": within,
        "between_log_variance": between,
    }
    if within <= 0 or not isfinite(total):
        return {**result, "status": "degenerate_cluster_variance"}
    complete_df = fits[0]["clusters"] - 1
    observed_df = complete_df * (complete_df + 1) / (complete_df + 3) * within / total
    missing_fraction = (1 + 1 / m) * between / total
    df = 1 / (1 / observed_df + missing_fraction**2 / (m - 1))
    radius = float(t.ppf(0.975, df)) * sqrt(total)
    _require(isfinite(radius))
    lower, upper = mean - radius, mean + radius
    nearest = max(lower, min(0.0, upper))
    return {
        **result,
        "status": "supported",
        "interval95": [exp(lower), exp(upper)],
        "nearest_null_risk_ratio": exp(nearest),
        "evalue_nearest_null": evalue(nearest),
        "log_standard_error": sqrt(total),
        "degrees_of_freedom": df,
    }
