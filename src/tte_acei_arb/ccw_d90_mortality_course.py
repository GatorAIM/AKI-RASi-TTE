from math import fsum, isclose, isfinite
from .ccw_expanded_core_scope import EXPANDED_IMPUTATIONS
from .ccw_secondary_bootstrap import ARMS


def _check(condition):
    if not condition:
        raise ValueError("Mortality course did not reconcile with the registered point fit.")


def collect_daily(fits, index, order, fit):
    _check(order == "event_first" and index == len(fits) + 1)
    result = {}
    for arm in ARMS:
        daily = fit["by_strategy"][arm]["daily_weighted_AJ"]["daily_counts"][:90]
        _check(len(daily) == 90)
        series = []
        prior_risk = 0.0
        for day, d in enumerate(daily, 1):
            risk = d["target_CIF"]
            _check(d["day"] == day and d["competing_events"] == 0)
            _check(
                risk is None
                or (
                    prior_risk is not None
                    and isfinite(risk)
                    and prior_risk <= risk + 1e-12
                    and 0 <= risk <= 1
                )
            )
            _check(type(d["at_risk_clones"]) is int and 0 <= d["target_events"] <= d["at_risk_clones"])
            _check(d["ESS"] is None or 0 < d["ESS"] <= d["at_risk_clones"] + 1e-6)
            series.append((risk, d["at_risk_clones"], d["target_events"], d["ESS"]))
            prior_risk = risk
        result[arm] = series
    fits.append(result)


def _mean(values):
    return None if any(v is None for v in values) else fsum(values) / len(values)


def _common_count(values):
    _check(len(set(values)) == 1)
    return values[0]


def _difference(values):
    a, b = (values[k] for k in ARMS)
    return a - b if a is not None and b is not None else None


def summarize_course(fits, reference):
    """Pool each imputation's conditional risk after D7; all arms use their own survivors."""
    _check(len(fits) == EXPANDED_IMPUTATIONS)
    for h in (30, 90):
        for arm in ARMS:
            value = _mean([f[arm][h - 1][0] for f in fits])
            expected = reference["event_first"][str(h)][arm]
            _check(
                value is None
                and expected is None
                or value is not None
                and expected is not None
                and isclose(value, expected, rel_tol=0.0, abs_tol=1e-12)
            )
    rows = []
    for day in range(1, 91):
        arms = {}
        for arm in ARMS:
            cells = [f[arm][day - 1] for f in fits]
            ess = [c[3] for c in cells]
            arms[arm] = {
                "risk": _mean([c[0] for c in cells]),
                "at_risk": _common_count([c[1] for c in cells]),
                "target_events": _common_count([c[2] for c in cells]),
                "ess_range": None if None in ess else [min(ess), max(ess)],
            }
        rows.append(
            {
                "day": day,
                "arms": arms,
                "risk_difference": _difference({k: v["risk"] for k, v in arms.items()}),
            }
        )
    landmark = []
    for h in (30, 90):
        arms = {}
        for arm in ARMS:
            conditional = []
            for f in fits:
                r7, rh = f[arm][6][0], f[arm][h - 1][0]
                conditional.append(None if None in (r7, rh) or r7 >= 1 else (rh - r7) / (1 - r7))
            arms[arm] = {
                "risk": _mean(conditional),
                "at_risk_start_D8": rows[7]["arms"][arm]["at_risk"],
                "target_events_D8_to_horizon": sum(d["arms"][arm]["target_events"] for d in rows[7:h]),
                "horizon_ESS_range": rows[h - 1]["arms"][arm]["ess_range"],
            }
        landmark.append(
            {
                "day": h,
                "arms": arms,
                "risk_difference": _difference({k: v["risk"] for k, v in arms.items()}),
            }
        )
    return {
        "day_zero": "risk_0_by_definition_before_D1_entry",
        "daily": rows,
        "landmark": landmark,
        "landmark_start": "start_D8_after_survival_through_D7",
        "target": "weighted_risk_conditional_on_survival_under_each_original_strategy",
        "paired_D1_cohort_causal_landmark_contrast_identified": False,
        "uncertainty_estimated_for_daily_or_landmark_comparisons": False,
    }
