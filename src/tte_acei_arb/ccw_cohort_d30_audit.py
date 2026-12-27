from dataclasses import dataclass
from datetime import date

AUDIT_DATE = date(2026, 11, 29)
DEATH_SOURCES = ("death", "demographics", "index_encounters", "readmissions")


@dataclass(frozen=True)
class ResolvedDeath:
    """Private person-level evidence. Only counts derived from this object may be published."""

    day: int | None
    accepted_day_count: int
    first_by_source: dict
    future_source_count: int
    undated_confirmation: tuple


def resolve_deaths(cohort, source_days_by_role, confirmation_by_type, audit_day):
    """Choose one earliest plausible day across the four reviewed sources for each person."""
    if set(source_days_by_role) != set(DEATH_SOURCES):
        raise ValueError("unexpected death sources")
    resolved = {}
    for patient in cohort:
        dates = set()
        first_by_source = {}
        future_count = 0
        for role in DEATH_SOURCES:
            reported = source_days_by_role[role].get(patient, ())
            valid = {day for day in reported if 1 <= day <= audit_day}
            future_count += any(day > audit_day for day in reported)
            if valid:
                dates.update(valid)
                first_by_source[role] = min(valid)
        confirmation = tuple(e for e, people in confirmation_by_type.items() if patient in people)
        resolved[patient] = ResolvedDeath(
            min(dates, default=None),
            len(dates),
            first_by_source,
            future_count,
            confirmation if not dates else (),
        )
    return resolved


def mortality_eligible(stay, death):
    if death.day is None:
        return not death.undated_confirmation
    return death.day > stay[5]
