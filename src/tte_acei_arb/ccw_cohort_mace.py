from collections import Counter
from .ccw_cohort_d30_audit import mortality_eligible
from .ccw_rebuilt_calendar import followup_days
from .ccw_cohort_strategy import strategy_event_status
from .ccw_exposure import EARLY_RASI, WITHHOLD_RASI
from .medication_audit import AuditInputError
from .unadjusted_primary_death import MORTALITY_FOLLOWUP_DAYS

_GROUPS = ("overall", EARLY_RASI, WITHHOLD_RASI)
_NONFATAL = ("mi", "stroke", "heart_failure")
_COMPONENTS = ("death", *_NONFATAL)
_NO_DOCUMENTATION = "no_documented_mace"
_DOCUMENTED = "documented_event"


def _empty_group():
    return {
        "denominator": 0,
        "events": Counter(dict.fromkeys(("mace", *_COMPONENTS), 0)),
        "first_components": Counter(dict.fromkeys((*_COMPONENTS, "same_day_tie"), 0)),
        "status_counts": Counter(),
    }


def _record_group(group, events, no_event_status):
    group["denominator"] += 1
    if not events:
        group["status_counts"][no_event_status] += 1
        return
    group["status_counts"]["documented_mace"] += 1
    group["events"]["mace"] += 1
    group["events"].update(events.keys())
    first_day = min(events.values())
    first_components = [name for name, day in events.items() if day == first_day]
    label = first_components[0] if len(first_components) == 1 else "same_day_tie"
    group["first_components"][label] += 1


def summarize_mace_events(inputs, context, nonfatal):
    """Use one earliest day per component and count only compatible dated events in each arm."""
    if inputs.deaths.keys() != inputs.cohort.keys():
        raise AuditInputError("MACE mortality roster does not match the person-trial roster.")
    keys = {stay[0] for stay in inputs.cohort.values()}
    if len(keys) != len(inputs.cohort) or not nonfatal.keys() <= keys:
        raise AuditInputError("MACE readmission keys do not match the source cohort.")
    windows = {str(h): {g: _empty_group() for g in _GROUPS} for h in MORTALITY_FOLLOWUP_DAYS}
    after_death = Counter(dict.fromkeys(_NONFATAL, 0))
    excluded = Counter()
    for patient, stay in inputs.cohort.items():
        key, _, _, _, discharge, d0, _ = stay
        death = inputs.deaths[patient]
        dates = nonfatal.get(key, {})
        if not dates.keys() <= set(_NONFATAL) or any(
            type(d) is not int or not 1 <= d <= 365 or d0 + d <= discharge for d in dates.values()
        ):
            raise AuditInputError("MACE component or readmission day disagrees with the linked stay.")
        if not mortality_eligible(stay, death):
            excluded["undated_or_preentry_death"] += 1
            continue
        calendar_days = followup_days(d0, 365)
        if not calendar_days:
            excluded["no_calendar_day_at_entry"] += 1
            continue
        death_offset = None if death.day is None else death.day - d0
        valid_events = {name: day for name, day in dates.items() if day <= calendar_days}
        if death_offset is not None and death_offset <= calendar_days:
            after_death.update(name for name, day in valid_events.items() if day > death_offset)
            valid_events = {name: day for name, day in valid_events.items() if day <= death_offset}
            valid_events["death"] = death_offset

        by_group = {"overall": valid_events}
        uncertain_tie_days = {}
        for arm in (EARLY_RASI, WITHHOLD_RASI):
            by_group[arm] = {}
            uncertain_tie_days[arm] = []
            for name, day in valid_events.items():
                status = strategy_event_status(
                    context, patient, arm, "death" if name == "death" else "nonfatal", day
                )
                if status == _DOCUMENTED:
                    by_group[arm][name] = day
                elif status == "same_day_treatment_order_unresolved":
                    uncertain_tie_days[arm].append(day)
        for h in MORTALITY_FOLLOWUP_DAYS:
            observed_end = min(h, calendar_days)
            for group, days in by_group.items():
                events = {name: day for name, day in days.items() if day <= observed_end}
                no_event_status = "administratively_censored" if observed_end < h else _NO_DOCUMENTATION
                if not events and group != "overall":
                    status = strategy_event_status(context, patient, group, "assessment", observed_end)
                    if any(day <= observed_end for day in uncertain_tie_days[group]):
                        no_event_status = "same_day_treatment_order_unresolved"
                    elif status != _DOCUMENTED:
                        no_event_status = status
                _record_group(windows[str(h)][group], events, no_event_status)
    return {
        "windows": windows,
        "exclusions": dict(excluded),
        "person_trials_with_nonfatal_component_after_selected_death_by_component": dict(after_death),
        "complete_event_capture_verified": False,
        "treatment_or_observation_weights_applied": False,
    }
