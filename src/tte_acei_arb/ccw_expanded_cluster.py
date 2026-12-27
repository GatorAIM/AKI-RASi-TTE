import math
import numpy as np
from scipy.special import expit, logit
from scipy.stats import t

ARMS = ("early_rasi", "withhold_rasi")


def arm_influence(endpoints, weights, horizons, risks):
    """Derivative of each horizon risk w.r.t. each person's empirical multiplicity.

    The parent estimator has already verified dates and weights. Reconcile the
    derivative's point value to that estimator and respect its support masks.
    No per-person contribution is serialized.
    """
    n = len(endpoints)
    horizons = tuple(horizons)
    weights = np.asarray(weights)
    if not n or weights.shape != (n, max(horizons)):
        raise ValueError("Unexpected person-day weight dimensions.")
    target = np.array([ep["target"] or 0 for ep in endpoints])
    competitor = np.array([ep["competing"] or 0 for ep in endpoints])
    last = np.array(
        [
            min(ep["last"], (ep["start"] or 367) - 1, ep["target"] or 366, ep["competing"] or 366)
            for ep in endpoints
        ]
    )
    d_survival = np.zeros(n)
    d_risk = np.zeros(n)
    survival, risk = 1.0, 0.0
    by_horizon = {}
    # Days with only censoring have zero hazard and zero hazard derivative.
    event_days = {int(day) for day in np.union1d(target, competitor) if 0 < day <= max(horizons)}
    for day in sorted(event_days | set(horizons)):
        if day in event_days:
            active = last >= day
            w = weights[:, day - 1]
            denom = float(w[active].sum())
            if denom <= 0 or not math.isfinite(denom):
                raise ValueError("Invalid event-day risk set.")
            event = active & (target == day)
            any_event = event | (active & (competitor == day))
            ht = float(w[event].sum()) / denom
            ha = float(w[any_event].sum()) / denom
            # d(w_events/w_risk) under a common multiplicity for this person's days.
            scale = w / denom
            d_risk += ht * d_survival + survival * scale * (event - active * ht)
            d_survival = (1 - ha) * d_survival - survival * scale * (any_event - active * ha)
            risk += survival * ht
            survival *= max(0.0, 1.0 - ha)
        if day in horizons:
            point = risks[str(day)]
            if point is not None and (
                not math.isclose(point, risk, abs_tol=2e-12, rel_tol=2e-12)
                or not np.isfinite(d_risk).all()
            ):
                raise ValueError("Cluster and reference risks do not reconcile.")
            by_horizon[str(day)] = None if point is None else d_risk.copy()
    return by_horizon


def within_imputation(keys, endpoints, matrices, arms, horizons):
    """Calculate variances of each arm and their paired difference on the same roster."""
    n = len(keys)
    if len(set(keys)) != n or any(set(endpoints[a]) != set(keys) for a in ARMS):
        raise ValueError("Unmatched original-person clusters.")
    contribution = {}
    for arm in ARMS:
        contribution[arm] = arm_influence(
            [endpoints[arm][k] for k in keys], matrices[arm], horizons, arms[arm]["horizon_risks"]
        )
    summary = {}
    for h in map(str, horizons):
        estimates = {a: arms[a]["horizon_risks"][h] for a in ARMS}
        vectors = {a: contribution[a][h] for a in ARMS}
        early, hold = (vectors[a] for a in ARMS)
        paired = early is not None and hold is not None
        estimates["risk_difference"] = estimates[ARMS[0]] - estimates[ARMS[1]] if paired else None
        vectors["risk_difference"] = early - hold if paired else None
        cells = {}
        for metric, vector in vectors.items():
            var = None
            if vector is not None and n > 1:
                centered = vector - vector.mean()
                var = float(centered @ centered) * n / (n - 1)
            cells[metric] = {"point": estimates[metric], "variance": var}
        summary[h] = cells
    return {"clusters": n, "by_horizon": summary}


def rubin_variance(points, variances, n):
    """Variance and Barnard–Rubin df on the original scale for one scalar contrast."""
    m = len(points)
    if (
        m < 2
        or len(variances) != m
        or n < 2
        or any(v is None or not math.isfinite(v) or v < 0 for v in variances)
    ):
        raise ValueError("Invalid complete-data variance.")
    within = math.fsum(variances) / m
    between_scaled = (1.0 + 1.0 / m) * float(np.var(points, ddof=1))
    total = within + between_scaled
    if within <= 0 or not math.isfinite(total) or total <= 0:
        return None
    # Computing the observed-information fraction as W/T avoids cancellation in 1-lambda.
    df_complete = n - 1
    df_observed = ((df_complete + 1) / (df_complete + 3)) * df_complete * within / total
    relative_missing = between_scaled / total
    df = 1.0 / (1.0 / df_observed + relative_missing**2 / (m - 1))
    return {"within": within, "between_scaled": between_scaled, "total": total, "df": df}


def _rubin_interval(points, variances, n, metric, boundary):
    q = None if any(p is None for p in points) else math.fsum(points) / len(points)
    result = {"point": q, "standard_error": None, "interval95": None, "reason": None}
    difference = metric == "risk_difference"
    if difference:
        result["P_two_sided"] = None
    if q is None:
        result["reason"] = "point_metric_unsupported"
    elif n < 2:
        result["reason"] = "insufficient_clusters"
    elif boundary:
        result["reason"] = "boundary_risk"
    else:
        pooled = rubin_variance(points, variances, n)
        if pooled is None:
            result["reason"] = "degenerate_cluster_variance"
            return result
        df = pooled["df"]
        se = math.sqrt(pooled["total"])
        radius = float(t.ppf(0.975, df)) * se
        if not math.isfinite(radius):
            result["reason"] = "degenerate_cluster_variance"
            return result
        result["standard_error"] = se
        if difference:
            result["interval95"] = [max(-1.0, q - radius), min(1.0, q + radius)]
            result["P_two_sided"] = float(2.0 * t.sf(abs(q / se), df))
        else:
            center = logit(q)
            half = radius / (q * (1.0 - q))
            result["interval95"] = [float(expit(center - half)), float(expit(center + half))]
    return result


def pool_cluster(fits, horizons, m):
    """Pool aggregate within-imputation variances and across-imputation risks."""
    if len(fits) != m or m < 2 or len({fit["clusters"] for fit in fits}) != 1:
        raise ValueError("Incomplete clustered imputation fits.")
    out = {}
    for h in map(str, horizons):
        estimates = [f["by_horizon"][h] for f in fits]
        boundary = {}
        for arm in ARMS:
            points = [s[arm]["point"] for s in estimates]
            boundary[arm] = all(p == 0 for p in points) or all(p == 1 for p in points)
        boundary["risk_difference"] = any(boundary.values())
        out[h] = {
            k: _rubin_interval(
                [s[k]["point"] for s in estimates],
                [s[k]["variance"] for s in estimates],
                fits[0]["clusters"],
                k,
                boundary[k],
            )
            for k in (*ARMS, "risk_difference")
        }
    return out
