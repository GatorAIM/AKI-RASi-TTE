from .medication_audit import AuditInputError
from .ccw_rebuilt_inventory import INDEX_CLOCK, OUTPATIENT_CLOCK, REVISED_OBSERVATION_CLOCKS

_COMPOSITES = {"mace", "main_make90"}
_FIXED_NATIVE = {"supporting_egfr_low_d30", "supporting_egfr_low_d90", "persistent_dysfunction_d90"}
_INDEX_ONLY = {
    "inpatient_rrt",
    "safety_blood_pressure",
    "safety_hemodynamic",
    "safety_vasopressor",
    "safety_potassium",
}


def _require(ok):
    if not ok:
        raise AuditInputError("Secondary terminal evidence could not be reconciled.")


def _window_day(day, upper):
    _require(day is None or type(day) is int and day >= 1)
    return day if day is not None and day <= upper else None


def _earliest(*days):
    return min((d for d in days if d is not None), default=None)


def endpoint_opportunity_end(clock, verified_index_day, ambulatory_days, upper):
    """Inclusive nominal opportunity, before any clinical terminal or uncertainty.

    The verified index stay seeds observation at D1. An eligible postdischarge
    visit can renew the next 30 days only if its own day was already covered.
    A lapse ends follow-up. All inputs to this clock are encounter facts.
    """
    _require(clock in (INDEX_CLOCK, OUTPATIENT_CLOCK) and type(upper) is int and 0 <= upper <= 365)
    _require(verified_index_day is None or type(verified_index_day) is int and verified_index_day > 0)
    _require(
        isinstance(ambulatory_days, (list, tuple, set))
        and all(type(day) is int and day > 0 for day in ambulatory_days)
    )
    if verified_index_day is None:
        return 0
    if clock == INDEX_CLOCK:
        return min(upper, verified_index_day)
    end = min(upper, verified_index_day + 30)
    for day in sorted(set(ambulatory_days)):
        if day > end:
            break
        if day > verified_index_day:
            end = min(upper, day + 30)
    return end


def reconcile_secondary_days(row, item, outcome, horizon, upper):
    """Validate typed terminal proof before the endpoint's own observation stop.

    A revised endpoint validates every cause against its own opportunity,
    including a death outside the standalone mortality endpoint's contact window.
    """
    frames = row["person_observation_by_horizon"]
    death_frame = frames[str(horizon)]
    whole = frames["365"]
    death_at_h = _window_day(whole["source_resolved_exact_death_day_after_AKI"], horizon)
    _require(
        death_frame["source_resolved_exact_death_day_after_AKI"] == death_at_h
        and death_frame["exact_death_event"] is (death_at_h is not None)
        and death_frame["observation_end_day_after_AKI"]
        == min(horizon, whole["observation_end_day_after_AKI"])
    )
    death = _window_day(death_at_h, upper)
    clock = REVISED_OBSERVATION_CLOCKS.get(outcome)
    revised = clock is not None and (
        "observation_clock" in item or "rebuilt_selected_death_day_after_AKI" in row
    )
    if revised:
        _require(
            item.get("observation_clock") == clock
            and type(item.get("nominal_opportunity_end_day")) is int
        )
        nominal = endpoint_opportunity_end(
            clock,
            row["rebuilt_verified_index_span_after_AKI"],
            row["rebuilt_independent_ambulatory_days_after_AKI"],
            upper,
        )
        _require(
            nominal == item["nominal_opportunity_end_day"]
            and type(item["observation_end_day"]) is int
            and 0 <= item["observation_end_day"] <= nominal
        )
        upper = item["observation_end_day"]
        death = _window_day(row["rebuilt_selected_death_day_after_AKI"], upper)
        _require(
            all(
                item[k] is None or type(item[k]) is int and 1 <= item[k] <= upper
                for k in (
                    "event_day",
                    "competing_day",
                    "terminal_evidence_day",
                    "first_confirmed_nonfatal_target_day",
                    "confirmed_live_discharge_day",
                )
            )
        )
    else:
        _require("observation_clock" not in item and "nominal_opportunity_end_day" not in item)
    nonfatal = _window_day(item["first_confirmed_nonfatal_target_day"], upper)
    live = _window_day(item["confirmed_live_discharge_day"], upper)
    native = _window_day(item.get("confirmed_native_intervention_day"), upper)
    _require(item.get("confirmed_native_intervention_day") is None or outcome in _FIXED_NATIVE)
    if outcome in _INDEX_ONLY:
        roster = row["index_roster"]
        discharge = roster["discharge_day"]
        _require(type(discharge) is int and discharge > roster["AKI_day"])
        rel = discharge - roster["AKI_day"]
        _require(nonfatal is None or nonfatal <= rel)
        fact = row.get("full_index_live_exit_evidence") or {}
        confirmed = (
            fact.get("strict_full_INDEX_live_exit_confirmed") is True
            and fact.get("live_exit_contact_accepted") is True
        )
        if confirmed:
            _require(fact.get("discharge_day") == discharge)
        _require(live == (_window_day(rel, upper) if confirmed else None))
        death = _window_day(death, rel)
        # Index observation cannot extend after discharge. Earlier endpoints can
        # still be supplied in a record with a later nominal observation end.
        if item["observation_end_day"] > rel:
            _require(confirmed and live == rel)
    else:
        _require(item["confirmed_live_discharge_day"] is None)
    if outcome == "mortality":
        _require(item["first_confirmed_nonfatal_target_day"] is None)
        target, competing, competing_kind = death, None, None
    elif outcome in _COMPOSITES:
        target, competing, competing_kind = _earliest(nonfatal, death), None, None
    else:
        target = nonfatal
        competing = _earliest(death, live, native)
        competing_kind = None
        if competing is not None:
            competing_kind = (
                "death"
                if competing == death
                else "live_discharge"
                if competing == live
                else "native_intervention"
            )
    _require(
        _window_day(item["event_day"], upper) == target
        and _window_day(item["competing_day"], upper) == competing
        and item["competing_kind"] == competing_kind
    )
    terminal = _earliest(target, competing)
    order = item["target_death_order"]
    if target is not None and target == competing:
        if competing_kind == "live_discharge":
            _require(order == "target_before")
        else:
            _require(order in ("target_before", "death_before", "unclear"))
        kind = {"target_before": "target", "death_before": competing_kind, "unclear": "unclear"}[order]
    else:
        _require(order == "not_same_day")
        kind = None if terminal is None else ("target" if terminal == target else competing_kind)
    _require(
        _window_day(item["terminal_evidence_day"], upper) == terminal
        and item["terminal_evidence_kind"] == kind
    )
    for arm, timing in item["terminal_treatment_order"].items():
        dose = row["original_source_pair"][arm]["first_qualifying_dose_day_after_AKI"]
        _require((timing != "not_same_day") == (terminal is not None and terminal == dose))
    for name, known in item["terminal_history_observed"].items():
        if known is not None:
            _require(terminal in (1, 2) and name in ("H1", "H2") and (name == "H1" or terminal == 2))
    return target, competing
