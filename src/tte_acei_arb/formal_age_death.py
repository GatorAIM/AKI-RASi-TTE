from calendar import monthrange
from datetime import date
from .medication_audit import clean

ADULT_ELIGIBLE = "eligible"
ADULT_UNDERAGE = "underage"
ADULT_UNRESOLVED = "unresolved"
DEATH_ON_D0 = "death_on_D0"
DEATH_BEFORE_D0 = "death_before_D0"
DEATH_TIMING_UNRESOLVED = "death_timing_unresolved"
NO_DEATH_THROUGH_D0_EVIDENCE = "no_death_at_or_before_D0_evidence"
_MAX_DAY = date.max.toordinal()


def adult_status_at_d0(birth_dates, aki_day):
    """Use a concordant date of birth to calculate completed years at D0."""
    if type(aki_day) is not int or not 1 <= aki_day <= _MAX_DAY:
        return ADULT_UNRESOLVED
    observed = set(birth_dates)
    if len(observed) != 1:
        return ADULT_UNRESOLVED
    birth = next(iter(observed))
    onset = date.fromordinal(aki_day)
    if type(birth) is not date or birth > onset:
        return ADULT_UNRESOLVED
    age = onset.year - birth.year - ((onset.month, onset.day) < (birth.month, birth.day))
    return ADULT_ELIGIBLE if age >= 18 else ADULT_UNDERAGE


ENTRY_DEATH_RULE_VERSION = "pre_D0_upper_bound_v2"
LEGACY_ENTRY_DEATH_RULE_VERSION = "pre_D0_lower_bound_v1_comparison_only"
PRECISION_EXACT = "exact_N"
PRECISION_DAY_IMPUTED = "day_imputed_D"
PRECISION_MONTH_IMPUTED = "month_imputed_B_or_M"
PRECISION_UNKNOWN = "unknown_flag_recorded_day"
RETAINED_NO_DEATH_RECORD = "no_usable_death_record"
RETAINED_EXACT_AFTER_D0 = "exact_death_after_D0"
RETAINED_IMPRECISE_AFTER_D0 = "imprecise_interval_entirely_after_D0"
RETAINED_IMPRECISE_SPANS_D0 = "imprecise_interval_spans_D0"
RETAINED_UNKNOWN_FLAG_AFTER_D0 = "unknown_flag_recorded_after_D0"
RETAINED_MULTIPLE_NOT_EXCLUDED = "multiple_records_not_excluded_at_entry"


def death_record_interval(day, flag):
    """Return bounds used by the entry screen, not an outcome date estimate.

    D (day imputed) spans the recorded month; B or M spans the recorded year.
    A flag outside N/D/B/M (NI, UN, OT, missing) has unverified precision; for
    the entry screen its recorded day is used as written rather than allowing
    the unknown flag alone to exclude a person whose death is dated after D0.
    Its equal bounds are an entry-screen proxy, not verified exact precision;
    downstream outcome and strategy uncertainty rules must retain that flag.
    """
    if type(day) is not int or not 1 <= day <= _MAX_DAY:
        raise ValueError("The entry death screen requires a valid ordinal day.")
    flag = clean(flag).upper()
    recorded = date.fromordinal(day)
    if flag == "D":
        last = monthrange(recorded.year, recorded.month)[1]
        return (
            recorded.replace(day=1).toordinal(),
            recorded.replace(day=last).toordinal(),
            PRECISION_DAY_IMPUTED,
        )
    if flag in {"B", "M"}:
        return (
            date(recorded.year, 1, 1).toordinal(),
            date(recorded.year, 12, 31).toordinal(),
            PRECISION_MONTH_IMPUTED,
        )
    if flag == "N":
        return day, day, PRECISION_EXACT
    return day, day, PRECISION_UNKNOWN


def _usable_records(death_rows):
    return {
        (day, clean(flag).upper())
        for day, flag in death_rows
        if type(day) is int and 1 <= day <= _MAX_DAY
    }


def death_status_at_d0(death_rows, aki_day):
    """Screen evidence of death by D0 without excluding later dates by flag.

    A record blocks entry when its entry-screen upper bound is on or before
    D0. A month or year interval extending past D0 is retained by this screen;
    this does not establish survival at D1 or adjudicate its death date.
    Index-stay boundaries, live contacts, contradictions and later event or
    strategy uncertainty are evaluated independently downstream. Unknown
    precision uses the recorded day for this screen only, never as an exact
    outcome date.
    """
    if type(aki_day) is not int or not 1 <= aki_day <= _MAX_DAY:
        return DEATH_TIMING_UNRESOLVED
    records = _usable_records(death_rows)
    if not records:
        return NO_DEATH_THROUGH_D0_EVIDENCE
    if len(records) == 1:
        day, flag = next(iter(records))
        if flag == "N":
            if day == aki_day:
                return DEATH_ON_D0
            if day < aki_day:
                return DEATH_BEFORE_D0
            return NO_DEATH_THROUGH_D0_EVIDENCE
    if any(death_record_interval(day, flag)[1] <= aki_day for day, flag in records):
        return DEATH_TIMING_UNRESOLVED
    return NO_DEATH_THROUGH_D0_EVIDENCE


def retained_death_evidence_category(death_rows, aki_day):
    """Describe retained evidence without claiming precise post-D0 survival."""
    records = _usable_records(death_rows)
    if death_status_at_d0(records, aki_day) != NO_DEATH_THROUGH_D0_EVIDENCE:
        raise ValueError("The retained death profile requires a retained entry screen.")
    if not records:
        return RETAINED_NO_DEATH_RECORD
    if len(records) > 1:
        return RETAINED_MULTIPLE_NOT_EXCLUDED
    day, flag = next(iter(records))
    lower, _, precision = death_record_interval(day, flag)
    if precision == PRECISION_EXACT:
        return RETAINED_EXACT_AFTER_D0
    if precision == PRECISION_UNKNOWN:
        return RETAINED_UNKNOWN_FLAG_AFTER_D0
    return RETAINED_IMPRECISE_SPANS_D0 if lower <= aki_day else RETAINED_IMPRECISE_AFTER_D0


def legacy_death_status_at_d0_for_audit(death_rows, aki_day):
    """Replay the fddd974 date screen for aggregate comparison, never eligibility."""
    if type(aki_day) is not int or not 1 <= aki_day <= _MAX_DAY:
        return DEATH_TIMING_UNRESOLVED
    records = _usable_records(death_rows)
    if not records:
        return NO_DEATH_THROUGH_D0_EVIDENCE
    if len(records) == 1:
        day, flag = next(iter(records))
        if flag == "N":
            return (
                DEATH_ON_D0
                if day == aki_day
                else DEATH_BEFORE_D0
                if day < aki_day
                else NO_DEATH_THROUGH_D0_EVIDENCE
            )
    for day, flag in records:
        recorded = date.fromordinal(day)
        if flag == "D":
            lower = recorded.replace(day=1).toordinal()
        elif flag in {"B", "M"}:
            lower = date(recorded.year, 1, 1).toordinal()
        elif flag == "N":
            lower = day
        else:
            return DEATH_TIMING_UNRESOLVED
        if lower <= aki_day:
            return DEATH_TIMING_UNRESOLVED
    return NO_DEATH_THROUGH_D0_EVIDENCE


def legacy_timing_exclusion_profile(cohort, deaths, legacy_status, corrected_status):
    """Count the old unresolved-death gate by normalized flag and recorded-day lag.

    Cohort has already passed the adult gate. Cell person counts can overlap;
    record counts are person-specific distinct normalized (day, flag) pairs,
    not physical rows or globally deduplicated dates.
    A recorded day difference is not an adjudicated actual death-time interval.
    """
    from collections import Counter

    selected = {
        patient: stay
        for patient, stay in cohort.items()
        if legacy_status[stay[0]][1] == DEATH_TIMING_UNRESOLVED
    }
    records, people = Counter(), Counter()
    no_usable = 0
    for patient, stay in selected.items():
        usable = _usable_records(deaths.get(patient, ()))
        no_usable += not usable
        cells = set()
        for day, flag in usable:
            flag_group = (
                flag
                if flag in {"N", "D", "B", "M", "NI", "UN", "OT"}
                else ("MISSING_OR_UNKNOWN" if flag in {"", "UNKNOWN"} else "OTHER")
            )
            delta = day - stay[5]
            lag = (
                "before_D0"
                if delta < 0
                else "D0"
                if delta == 0
                else "D1_D2"
                if delta <= 2
                else "D3_D30"
                if delta <= 30
                else "D31_D90"
                if delta <= 90
                else "D91_D180"
                if delta <= 180
                else "D181_D365"
                if delta <= 365
                else "D366_or_later"
            )
            records[flag_group, lag] += 1
            cells.add((flag_group, lag))
        people.update(cells)
    retained = sum(
        corrected_status[stay[0]][1] == NO_DEATH_THROUGH_D0_EVIDENCE for stay in selected.values()
    )
    return {
        "legacy_rule_version": LEGACY_ENTRY_DEATH_RULE_VERSION,
        "legacy_rule_used_for_eligibility": False,
        "legacy_timing_unresolved_adult_person_trials": len(selected),
        "retained_by_corrected_death_gate": retained,
        "still_excluded_by_corrected_death_gate": len(selected) - retained,
        "person_trials_without_usable_death_record": no_usable,
        "cell_person_counts_can_overlap": True,
        "record_count_unit": "person_specific_distinct_normalized_day_flag",
        "lag_is_recorded_day_minus_D0_not_confirmed_death_time": True,
        "cells": [
            {
                "imputation_flag_group": flag,
                "recorded_day_lag": lag,
                "person_trials": people[flag, lag],
                "distinct_normalized_death_records": count,
            }
            for (flag, lag), count in sorted(records.items())
        ],
    }
