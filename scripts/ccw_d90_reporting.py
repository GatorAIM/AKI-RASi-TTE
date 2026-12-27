import math
from ccw_rebuilt_inference_table import INVENTORY, METRICS
from tte_acei_arb.ccw_expanded_core_scope import EXPANDED_IMPUTATIONS

ARMS = ("early_rasi", "withhold_rasi")
ARM_LABELS = {"early_rasi": "early", "withhold_rasi": "withholding"}
QUANTILES = ("P1", "P25", "P50", "P75", "P99")
MIN_ESS = 100
MIN_TARGET_EVENTS = 10


def _require(condition):
    if not condition:
        raise ValueError("Invalid D90 reporting aggregate.")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _span(value):
    if value is not None:
        _require(
            isinstance(value, (list, tuple))
            and len(value) == 2
            and all(_number(v) for v in value)
            and 0 <= value[0] <= value[1]
        )
        return list(value)
    return None


def _count(value):
    _require(value is None or type(value) is int and value >= 0)
    return value


def _arm(aggregate, day):
    cell = aggregate.get("horizons", {}).get(str(day), {})
    n = _count(cell.get("at_risk_on_day"))
    ess = _span(cell.get("ESS_min_max_across_MI"))
    number_with_ess = _count(cell.get("imputations_with_ESS"))
    if number_with_ess is not None:
        _require(number_with_ess <= EXPANDED_IMPUTATIONS)
        _require((number_with_ess == 0) == (ess is None))
    if ess is not None and n is not None:
        _require(n > 0 and ess[1] <= n + 1e-7)
    # In archived CCI fits the risk set was identical in all five imputations.
    # The AJ fitter requires positive finite weights, so nonempty N has ESS in each.
    complete_ess = (
        number_with_ess == EXPANDED_IMPUTATIONS
        if number_with_ess is not None
        else n is not None and n > 0 and ess is not None
    )
    quantiles = {
        q: _span(aggregate.get("weight_quantiles_min_max_across_MI", {}).get(q)) for q in QUANTILES
    }
    legacy_p99 = _span(aggregate.get("P99_weight_min_max_across_MI"))
    if quantiles["P99"] is None:
        quantiles["P99"] = legacy_p99
    elif legacy_p99 is not None:
        _require(quantiles["P99"] == legacy_p99)
    return {
        "at_risk": n,
        "ess": ess,
        "ess_complete": complete_ess,
        "target_events": _count(cell.get("target_events_since_previous_horizon")),
        "competing_events": _count(cell.get("competing_events_since_previous_horizon")),
        "p99": quantiles["P99"],
        "weight_quantiles": quantiles,
    }


def _support(arms):
    failures = []
    gaps = []
    for name, arm in arms.items():
        who = ARM_LABELS[name]
        if arm["at_risk"] == 0:
            failures.append(f"{who}: empty risk set")
        if arm["ess"] is not None and arm["ess"][0] < MIN_ESS:
            failures.append(f"{who}: minimum ESS <{MIN_ESS}")
        elif not arm["ess_complete"]:
            gaps.append(f"{who}: ESS unavailable in one or more imputations")
        events = arm["target_events"]
        if events is None:
            gaps.append(f"{who}: interval target count unavailable")
        elif events < MIN_TARGET_EVENTS:
            failures.append(f"{who}: interval target events <{MIN_TARGET_EVENTS}")
        if arm["at_risk"] is None:
            gaps.append(f"{who}: horizon risk set unavailable")
    if failures:
        return "insufficient_support", failures + gaps
    if gaps:
        return "support_unavailable", gaps
    return "supported", []


def _metrics(original, publish_inference):
    """A downstream renderer cannot accidentally use intervals or P values after masking."""
    metrics = {}
    for metric in METRICS:
        cell = original.get(metric, {})
        point = cell.get("point")
        interval = cell.get("interval95")
        _require(
            point is None or _number(point) and (-1 if metric == "risk_difference" else 0) <= point <= 1
        )
        if interval is not None:
            _require(
                isinstance(interval, (list, tuple))
                and len(interval) == 2
                and all(_number(v) for v in interval)
                and interval[0] <= interval[1]
            )
        metrics[metric] = {"point": point, "interval95": interval if publish_inference else None}
        if metric == "risk_difference":
            metrics[metric]["P_two_sided"] = cell.get("P_two_sided") if publish_inference else None
    return metrics


def public_comparison(name, day, d, entry, *, pending_rrt=False):
    """Present a single aggregate horizon under the same post hoc support rule."""
    section = "main" if day <= 90 else "supplement"
    support = (
        {}
        if pending_rrt
        else d.get("reference_weight_support", {}).get("event_first", {}).get("arms", {})
    )
    arms = {a: _arm(support.get(a, {}), day) for a in ARMS}
    baseline_n = _count(d.get("baseline_counts", {}).get("eligible"))
    if baseline_n is not None:
        _require(all(a["at_risk"] is None or a["at_risk"] <= baseline_n for a in arms.values()))
    status, reasons = _support(arms)
    if pending_rrt:
        status, reasons = (
            "awaiting_D90_RRT",
            ["D90 index-stay RRT event and risk-set verification pending"],
        )
    elif status == "supported":
        reasons = [
            f"{k}: {entry[k].get('reason') or 'unavailable estimate or interval'}"
            for k in METRICS
            if entry[k].get("point") is None or entry[k].get("interval95") is None
        ]
        if entry["risk_difference"].get("P_two_sided") is None:
            reasons.append("Paired risk-difference inference unavailable")
        if reasons:
            status = "inference_unavailable"
    previous_days = [h for h in INVENTORY[name] if h < day]
    return {
        "section": section,
        "outcome": name,
        "horizon_days": day,
        "interval_start_day": max(previous_days, default=0) + 1,
        "baseline_n": baseline_n,
        "status": status,
        "reasons": reasons,
        "arms": arms,
        "metrics": _metrics(entry, status == "supported"),
    }
