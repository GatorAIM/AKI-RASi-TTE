import numpy as np


def risk_day_ends(endpoints):
    """Last day in the target/competing-event-free risk set, including a terminal event day."""
    return np.asarray(
        [
            min(e["last"], (e["start"] or 367) - 1, e["target"] or 366, e["competing"] or 366)
            for e in endpoints
        ]
    )


def winsorize_risk_days(endpoints, matrix):
    """Replace only active person-day weights; a target or competitor is still at risk on its day."""
    if (
        matrix.ndim != 2
        or matrix.shape[0] != len(endpoints)
        or matrix.shape[1] > 90
        or matrix.dtype.kind != "f"
    ):
        raise ValueError("Unexpected D90 sensitivity matrix.")
    last = risk_day_ends(endpoints)
    daily = []
    quantiles = [0.01, 0.25, 0.50, 0.75, 0.99]
    for day in range(1, matrix.shape[1] + 1):
        active = last >= day
        n = int(active.sum())
        row = {
            "day": day,
            "at_risk": n,
            "cutoffs_p01_p99": None,
            "changed_low": 0,
            "changed_high": 0,
            "quantiles_before": None,
            "quantiles_after": None,
            "ESS_before": None,
            "ESS_after": None,
        }
        daily.append(row)
        if not n:
            continue
        w = matrix[active, day - 1]
        if not np.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Invalid cumulative weights in the active risk set.")
        before = np.quantile(w, quantiles, method="linear")
        lower, upper = before[0], before[-1]
        capped = np.clip(w, lower, upper)
        row.update(
            cutoffs_p01_p99=[float(lower), float(upper)],
            changed_low=int((w < lower).sum()),
            changed_high=int((w > upper).sum()),
            quantiles_before=before.tolist(),
            quantiles_after=np.quantile(capped, quantiles, method="linear").tolist(),
            ESS_before=float(float(w.sum()) ** 2 / np.square(w).sum()),
            ESS_after=float(float(capped.sum()) ** 2 / np.square(capped).sum()),
        )
        matrix[active, day - 1] = capped
    return daily


def _exit_mark(endpoint, clinical_horizon):
    for key in ("target", "competing"):
        if endpoint[key] is not None:
            return key, endpoint[key]
    if endpoint["start"] is not None:
        return "censor_before_event_step", endpoint["start"]
    if endpoint["last"] == clinical_horizon and endpoint["cause"] == "observation_end":
        return None
    return "censor_after_event_step", endpoint["last"]


def compare_daily_order(reference, alternative, days, clinical_horizon):
    """Match clones in memory and count changes of event or censoring day and order."""
    totals = ("event_first", "censor_first", "gained", "lost")
    kinds = ("target", "competing", "censor_before_event_step", "censor_after_event_step")
    ref_ends, alt_ends = risk_day_ends(reference), risk_day_ends(alternative)
    daily = []
    for day in range(1, days + 1):
        daily.append(
            {
                "day": day,
                "event_first_at_risk": int((ref_ends >= day).sum()),
                "censor_first_at_risk": int((alt_ends >= day).sum()),
                "counts": {kind: dict.fromkeys(totals, 0) for kind in kinds},
            }
        )
    for ref, alt in zip(reference, alternative, strict=True):
        a, b = _exit_mark(ref, clinical_horizon), _exit_mark(alt, clinical_horizon)
        for mark, total, changed in ((a, "event_first", "lost"), (b, "censor_first", "gained")):
            if mark is None:
                continue
            kind, day = mark
            if 1 <= day <= days:
                counts = daily[day - 1]["counts"][kind]
                counts[total] += 1
                counts[changed] += int(a != b)
    return daily
