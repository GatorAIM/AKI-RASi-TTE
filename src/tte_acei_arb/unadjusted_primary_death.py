from collections.abc import Iterable
from datetime import date
from typing import NamedTuple
from .enrollment_strategy import _Discharge
from .medication_audit import clean


def documented_death_status(followup_days):
    return f"documented_death_D1_D{followup_days}"


def observed_alive_status(followup_days):
    return f"observed_alive_beyond_D{followup_days}"


MORTALITY_FOLLOWUP_DAYS = (30, 90, 180, 365)
DOCUMENTED_DEATH = documented_death_status(30)
UNRESOLVED = "death_timing_unresolved"
NO_EVIDENCE = "no_death_or_survival_evidence"
_MAX_DAY = date.max.toordinal()


class DeathEvidence(NamedTuple):
    status: str
    documented_day: int | None
    source: str


def _valid_day(day):
    return type(day) is int and 1 <= day <= _MAX_DAY


def _dated_death(day, d0, source, followup_days):
    if day <= d0:
        return DeathEvidence(UNRESOLVED, None, "death_at_or_before_D0")
    status = (
        documented_death_status(followup_days)
        if day <= d0 + followup_days
        else observed_alive_status(followup_days)
    )
    return DeathEvidence(status, day, source)


def classify_unadjusted_death(
    d0: int,
    discharge_day: int | None,
    index_fact: _Discharge | None,
    death_rows: Iterable[tuple[int | None, str | None]],
    *,
    followup_days: int = 30,
) -> DeathEvidence:
    """Apply calendar-day evidence rules to a single formal cohort member.

    Duplicate DEATH records may agree on one non-imputed date. A date with
    any imputation or unknown flag, or conflicting dates, stays unresolved.
    An E/EX index discharge can date death when DEATH has no usable date.
    A single mortality indicator needs a DEATH date on that discharge day.
    An alive discharge can precede death on the same calendar day and is
    positive survival evidence only if it is strictly after the follow-up window.
    """
    if type(followup_days) is not int or followup_days not in MORTALITY_FOLLOWUP_DAYS:
        raise ValueError("Use a 30-, 90-, 180-, or 365-day follow-up window.")
    if not _valid_day(d0) or d0 + followup_days > _MAX_DAY:
        return DeathEvidence(UNRESOLVED, None, "invalid_anchor")
    if not _valid_day(discharge_day):
        discharge_day = None

    records = {(day, clean(flag).upper()) for day, flag in death_rows if _valid_day(day)}
    index_expired = index_fact is not None and index_fact.disposition == "E"
    index_status_expired = index_fact is not None and index_fact.status == "EX"
    index_mortality = index_expired or index_status_expired
    index_confirmed_death = index_expired and index_status_expired
    index_live_discharge = (
        index_fact is not None and index_fact.disposition == "A" and not index_status_expired
    )

    if records:
        day, flag = next(iter(records))
        if len(records) != 1 or flag != "N":
            return DeathEvidence(UNRESOLVED, None, "DEATH_unresolved")
        if (index_mortality and day != discharge_day) or (
            index_live_discharge and discharge_day is not None and day < discharge_day
        ):
            return DeathEvidence(UNRESOLVED, None, "DEATH_INDEX_conflict")
        return _dated_death(
            day, d0, "DEATH_and_INDEX" if index_confirmed_death else "DEATH", followup_days
        )

    if index_confirmed_death and discharge_day is not None:
        return _dated_death(discharge_day, d0, "INDEX", followup_days)
    if index_mortality:
        return DeathEvidence(UNRESOLVED, None, "INDEX_unresolved")
    if index_live_discharge and discharge_day is not None and discharge_day > d0 + followup_days:
        return DeathEvidence(observed_alive_status(followup_days), None, "INDEX")
    return DeathEvidence(NO_EVIDENCE, None, "none")
