from itertools import groupby
from math import isfinite
from statistics import median
from .medication_audit import AuditInputError


def _ordered(points):
    usable = [point for point in points if point["egfr"] is not None]
    if any(type(p["day"]) is not int or not isfinite(p["egfr"]) or p["egfr"] <= 0 for p in usable):
        raise AuditInputError("Kidney outcome measurements contain invalid dates or eGFR.")
    return sorted(
        usable, key=lambda p: (p["day"], p["second"] if p["second"] is not None else -1, p["egfr"])
    )


def _sustained_pair(
    points, threshold, *, inclusive, separation, confirmation_start=1, final_state=False
):
    ordered = _ordered(points)
    matches = [
        (point["egfr"] <= threshold if inclusive else point["egfr"] < threshold) for point in ordered
    ]
    qualifying, start = [], None
    for i, current in enumerate(ordered):
        if not matches[i] or current["within_day_order_unresolved"]:
            start = None
        elif start is None:
            start = current["day"]
        elif (
            current["day"] - start >= separation
            and current["day"] >= confirmation_start
            and (
                not final_state
                or all(matches[i:])
                and not any(p["within_day_order_unresolved"] for p in ordered[i:])
            )
        ):
            qualifying.append(current["day"])
    return min(qualifying, default=None)


def _chronic_pair(points, threshold, *, low, outpatient_required=True):
    """Two days at least 90 days apart, with no observed opposite result between."""
    start = None
    for point in _ordered(points):
        qualifies = point["egfr"] < threshold if low else point["egfr"] >= threshold
        if point["within_day_order_unresolved"]:
            start = None
        elif not qualifies:
            start = None
        elif outpatient_required and not point["outpatient"]:
            continue
        elif start is None:
            start = point["day"]
        elif point["day"] - start >= 90:
            return point["day"]
    return None


def daily_egfr(points):
    """One eGFR per observed day. Prefer a proven latest value, otherwise use the daily median."""
    result = []
    for day, group in groupby(_ordered(points), key=lambda point: point["day"]):
        items = list(group)
        latest_values = set()
        if all(type(p["second"]) is int and 0 <= p["second"] < 86400 for p in items):
            last = max(p["second"] for p in items)
            latest_values = {p["egfr"] for p in items if p["second"] == last}
        value = latest_values.pop() if len(latest_values) == 1 else median(p["egfr"] for p in items)
        result.append({"day": day, "egfr": value, "second": None, "within_day_order_unresolved": False})
    return result


def classify_kidney_measurements(
    measurements,
    *,
    prior_ckd=False,
    undated_ckd=False,
    prior_failure=False,
    individual_short_term_assessment=False,
    serial_followup=True,
):
    """Return private event confirmation days and fixed-horizon states for one person-trial."""
    baseline = measurements["baseline_egfr"]
    if type(baseline) not in (int, float) or not isfinite(baseline) or baseline <= 0:
        raise AuditInputError("Kidney outcomes require the reconciled CCW baseline eGFR.")
    history, followup = measurements["history"], measurements["followup"]
    ordered_history = _ordered(history)
    historical_low = _chronic_pair(history, 60, low=True, outpatient_required=False) is not None
    sufficient_normal = (
        _chronic_pair(history, 60, low=False, outpatient_required=False) is not None
        and not any(point["egfr"] < 60 for point in ordered_history)
        and not undated_ckd
    )
    if prior_ckd or historical_low:
        stratum = "baseline_ckd"
    elif sufficient_normal:
        stratum = "no_recorded_ckd_with_normal_history"
    else:
        stratum = "baseline_ckd_unassessable"
    failure = (
        prior_failure or _chronic_pair(history, 15, low=True, outpatient_required=False) is not None
    )

    d30_start, d90_start = (16, 61) if individual_short_term_assessment else (23, 76)
    observed = (p for p in followup if p["day"] <= 90)
    day90 = daily_egfr(observed) if individual_short_term_assessment else _ordered(observed)
    late90 = [p for p in day90 if p["day"] >= d90_start]
    confirmed90 = _sustained_pair(
        day90,
        0.75 * baseline,
        inclusive=False,
        separation=28,
        confirmation_start=d90_start,
        final_state=True,
    )
    status90 = "no_late_egfr"
    if late90:
        final_day = late90[-1]["day"]
        final_values = [p for p in late90 if p["day"] == final_day]
        if any(p["within_day_order_unresolved"] for p in final_values):
            status90 = "final_day_order_unresolved"
        elif late90[-1]["egfr"] >= 0.75 * baseline:
            status90 = "latest_egfr_at_least_75_percent_of_baseline"
        elif confirmed90 is not None:
            status90 = "confirmed_persistent_dysfunction_at_day90"
        else:
            status90 = "latest_egfr_low_confirmation_unavailable"
    result = {
        "baseline_ckd_stratum": stratum,
        "baseline_kidney_failure_evidence": failure,
        "make90_kidney_status": status90,
        "make90_kidney_positive": status90 == "confirmed_persistent_dysfunction_at_day90",
        "make90_confirmation_day": confirmed90,
        "followup_egfr_days": len({p["day"] for p in followup if p["egfr"] is not None}),
        "outpatient_followup_egfr_days": len(
            {p["day"] for p in followup if p["outpatient"] and p["egfr"] is not None}
        ),
    }
    if serial_followup:
        result.update(
            {
                "incident_ckd_confirmation_day": _chronic_pair(followup, 60, low=True),
                "kidney_failure_confirmation_day": _chronic_pair(followup, 15, low=True),
                "egfr_decline_40_confirmation_day": _sustained_pair(
                    followup, 0.6 * baseline, inclusive=True, separation=28
                ),
            }
        )
    for horizon, lower in ((30, d30_start), (90, d90_start)):
        near = [p for p in day90 if lower <= p["day"] <= horizon]
        if not near:
            state = "no_measurement"
        elif any(p["within_day_order_unresolved"] for p in near if p["day"] == near[-1]["day"]):
            state = "same_day_order_unresolved"
        else:
            state = (
                "latest_egfr_at_least_75_percent_of_baseline"
                if near[-1]["egfr"] >= 0.75 * baseline
                else "latest_egfr_below_75_percent_of_baseline"
            )
        result[f"day{horizon}_measurement_status"] = state
    return result
