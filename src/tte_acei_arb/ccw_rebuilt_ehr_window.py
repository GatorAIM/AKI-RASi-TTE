from copy import deepcopy
from datetime import date
from .ccw_rebuilt_calendar import ADMINISTRATIVE_END, followup_days


def ehr_window_end(contacts, index_end, *, clinical_end, extension, horizon):
    """Compute a common-cap window without looking at death, including the last observed day."""
    if type(clinical_end) is not int or type(horizon) is not int or horizon not in (30, 90, 180, 365):
        raise ValueError("An independently specified clinical end and a study horizon are required.")
    if type(extension) is not int or extension not in (0, 30, 90):
        raise ValueError("Choose a prespecified EHR window extension.")
    if index_end is not None and (type(index_end) is not int or index_end <= 0):
        raise ValueError("A verified post-entry inpatient span is required when supplied.")
    if set(contacts) != {"SCr_specimen", "acute_admission"}:
        raise ValueError("Supply both validated contact streams.")
    last = 0
    for days in contacts.values():
        for day in days:
            if type(day) is not int or day < 0:
                raise ValueError("Invalid contact day.")
            if day <= clinical_end:
                last = max(last, day)
    if index_end is not None and clinical_end >= 1:
        last = max(last, min(index_end, clinical_end))
    if clinical_end < 1 or last == 0:
        return 0
    return min(horizon, clinical_end, last + extension)


def classify_ehr_death(selected_death, window_end):
    """Assign an earliest dated outcome after computing the same end for everyone."""
    if type(window_end) is not int or not 0 <= window_end <= 365:
        raise ValueError("Invalid EHR window end.")
    if selected_death is not None and (type(selected_death) is not int or selected_death < 1):
        raise ValueError("Apply the rebuilt entry death exclusion before follow-up.")
    event = selected_death if selected_death is not None and selected_death <= window_end else None
    return {
        "window_end": window_end,
        "event_day": event,
        "analysis_exit_day": event if event is not None else window_end,
    }


def prepare_rebuilt_mortality_rows(
    rows, strategy_evidence, *, observation, covered_through_ordinal=None
):
    """Build calendar-bounded person observation before MI.

    Inputs are D1-eligible originals with approved earliest dates and strategy decisions.
    Normalize JSON object keys to positive integer IDs before this call. Each
    evidence object must carry its own matching integer person_trial_id.
    Registry mode requires a registry-adjudicated event reconciled with the
    four-source earliest day within the observed window. EHR mode uses
    independent contacts, a verified index span and the prespecified 30 days.
    The administrative date is fixed in code, regardless of the coverage end.
    """
    assumed = observation == "symmetric_EHR_k30_investigator_end"
    if assumed:
        if covered_through_ordinal is not None:
            raise ValueError("The investigator-end analysis uses the fixed study date.")
        covered_through_ordinal = ADMINISTRATIVE_END.toordinal()
    elif observation not in ("registry_verified", "symmetric_EHR_k30_verified"):
        raise ValueError("Unknown observation method.")
    if (
        type(covered_through_ordinal) is not int
        or not 1 <= covered_through_ordinal <= date.max.toordinal()
    ):
        raise ValueError("Invalid independently established coverage end.")
    rows = list(rows)
    ids = [row["person_trial_id"] for row in rows]
    if (
        not all(type(key) is int and key > 0 for key in ids)
        or len(set(ids)) != len(ids)
        or set(ids) != set(strategy_evidence)
        or not all(type(key) is int for key in strategy_evidence)
    ):
        raise ValueError("The frame and observation evidence must match one to one.")
    output = []
    after_cap = 0
    after_coverage = 0
    for original in rows:
        key = original["person_trial_id"]
        evidence = strategy_evidence[key]
        identity = evidence.get("person_trial_id")
        if type(identity) is not int or identity != key:
            raise ValueError("Observation evidence has no matching integer person-trial identity.")
        d0 = original["index_roster"]["AKI_day"]
        if followup_days(d0, 365) == 0:
            after_cap += 1
            continue
        coverage_day = min(covered_through_ordinal, ADMINISTRATIVE_END.toordinal()) - d0
        if coverage_day < 1:
            after_coverage += 1
            continue
        row = deepcopy(original)
        person = {}
        selected = evidence["selected_death_day_after_AKI"]
        if observation == "registry_verified":
            full_end = min(365, coverage_day)
            registry_day = evidence["selected_registry_death_day_after_AKI"]
            registry_event = classify_ehr_death(registry_day, full_end)["event_day"]
            if registry_event != classify_ehr_death(selected, full_end)["event_day"]:
                raise ValueError(
                    "Reconcile registry outcomes with four-source deaths before inference."
                )
            selected = registry_day
        for h in (30, 90, 180, 365):
            if observation == "registry_verified":
                end = min(h, coverage_day)
            else:
                end = ehr_window_end(
                    evidence["validated_contact_days_after_AKI"],
                    evidence["verified_index_coverage_end_after_AKI"],
                    clinical_end=coverage_day,
                    extension=30,
                    horizon=h,
                )
            outcome = classify_ehr_death(selected, end)
            event = outcome["event_day"]
            reason = (
                "event"
                if event is not None
                else "horizon_end"
                if end == h
                else "administrative_calendar_end"
                if end == followup_days(d0, h)
                else "coverage_end"
                if end == coverage_day
                else "loss"
            )
            person[str(h)] = {
                "nominal_window_end_day_after_AKI": end,
                "source_resolved_exact_death_day_after_AKI": event,
                "observation_end_day_after_AKI": outcome["analysis_exit_day"],
                "exact_death_event": event is not None,
                "death_timing_unresolved": False,
                "observation_end_reason": reason,
            }
        row["person_observation_by_horizon"] = person
        row["administrative_end_inclusive"] = ADMINISTRATIVE_END.isoformat()
        row["mortality_observation_method"] = observation
        row["mortality_coverage_end_ordinal"] = covered_through_ordinal
        end = person["365"]["observation_end_day_after_AKI"]
        row["zero_followup_at_D1_start"] = end == 0
        row["source_actual_D2_decision_candidate"] = row["risk_set_memberships"][
            "actual_D2_decision_candidate"
        ]
        if end < 2:
            row["risk_set_memberships"]["actual_D2_decision_candidate"] = False
        output.append(row)
    return output, {
        "source_person_trials": len(rows),
        "entered_calendar_and_coverage": len(output),
        "no_D1_before_inclusive_calendar_end": after_cap,
        "no_D1_with_source_coverage": after_coverage,
        "administrative_end_inclusive": ADMINISTRATIVE_END.isoformat(),
        "observation": observation,
        "coverage_end_basis": "investigator_assumption"
        if assumed
        else "independently_verified_by_caller",
    }
