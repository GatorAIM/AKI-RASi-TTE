from calendar import monthrange
from datetime import date
from typing import NamedTuple
from .medication_audit import AuditInputError, clean
from .unadjusted_primary_death import DOCUMENTED_DEATH, UNRESOLVED

COMPATIBLE = "strategy_compatible"
CENSORED = "artificial_censor"
DEATH = "death"
UNKNOWN = "unresolved"
EARLY_RASI = "early_rasi"
WITHHOLD_RASI = "withhold_rasi"
_QUALIFYING_CODES = {"code_only", "code_and_name_agree"}


class CloneEndpoint(NamedTuple):
    status: str
    day: int | None
    reason: str


class Exposure(NamedTuple):
    early_rasi: CloneEndpoint
    withhold_rasi: CloneEndpoint
    first_qualifying_dose_day: int | None
    grace_end_day: int
    grace_end_kind: str
    first_incomplete_amed_day: int | None


def _grace_end(t0, discharge, index, death_day):
    if discharge >= t0 + 2:
        return t0 + 2, "D3_start"
    if index is not None and index.disposition == "A" and index.status not in {"EX", "IP"}:
        return discharge, "live_discharge_date"
    if (
        index is not None
        and death_day == discharge
        and (index.disposition == "E" or index.status == "EX")
    ):
        return t0 + 2, "D3_start"
    return discharge, "index_discharge_boundary_unresolved"


def _possible_death_day(t0, last_day, discharge, index, death, rows):
    """Return the earliest day when contradictory or imputed dates could matter."""
    if death.status != UNRESOLVED:
        return None
    possible = []
    if rows is None and death.source.startswith("DEATH"):
        possible.append(t0)
    for day, flag in rows or ():
        if type(day) is not int or not 1 <= day <= date.max.toordinal():
            continue
        flag = clean(flag).upper()
        recorded = date.fromordinal(day)
        if flag == "N":
            lower = upper = day
        elif flag == "D":
            lower = recorded.replace(day=1).toordinal()
            upper = recorded.replace(day=monthrange(recorded.year, recorded.month)[1]).toordinal()
        elif flag in {"B", "M"}:
            lower = date(recorded.year, 1, 1).toordinal()
            upper = date(recorded.year, 12, 31).toordinal()
        else:
            lower, upper = t0, last_day
        if lower <= last_day and upper >= t0:
            possible.append(max(t0, lower))
    if (
        index is not None
        and t0 <= discharge <= last_day
        and (index.disposition == "E" or index.status == "EX")
    ):
        possible.append(discharge)
    return min(possible, default=None)


def _dose_days(t0, last_day, records, unlinked_days):
    dose_days, witnesses = set(), set()
    uncertain = {
        t0 if day is None else day for day in unlinked_days if day is None or t0 <= day <= last_day
    }
    for record_id, variants in records.items():
        consistent = record_id is not None and len(variants) == 1
        for day, ingredient, status, possible_target in variants:
            if day is not None and not t0 <= day <= last_day:
                continue
            if consistent and day is not None:
                witnesses.add(day)
                if ingredient is not None and status in _QUALIFYING_CODES:
                    dose_days.add(day)
                    continue
            if ingredient is not None or possible_target:
                uncertain.add(t0 if day is None else day)
    missing_days = set(range(t0, last_day + 1)) - witnesses
    return (min(dose_days, default=None), min(uncertain, default=None), min(missing_days, default=None))


def _hold_endpoint(first_dose, early_death, grace_day, grace_kind, issues):
    # On a known dose day another ambiguous drug cannot move the censor to
    # an earlier day. A possible death or discharge can change its order.
    blocking = [
        (day, reason)
        for day, reason in issues
        if day != first_dose or reason != "AMED_identity_or_link_unresolved"
    ]
    interrupt_day, reason = min(blocking, default=(None, None))
    if first_dose is not None and (interrupt_day is None or first_dose < interrupt_day):
        if first_dose == early_death:
            return CloneEndpoint(UNKNOWN, first_dose, "same_day_death_and_RASi_order_unresolved")
        return CloneEndpoint(CENSORED, first_dose, "recorded_RASi_administration")
    if interrupt_day is not None:
        return CloneEndpoint(UNKNOWN, interrupt_day, reason)
    if early_death is not None:
        return CloneEndpoint(DEATH, early_death, "documented_early_death")
    return CloneEndpoint(COMPATIBLE, grace_day, grace_kind)


def _early_endpoint(first_dose, early_death, possible_death, grace_day, grace_kind, issues):
    if possible_death is not None:
        return CloneEndpoint(UNKNOWN, possible_death, "early_death_timing_unresolved")
    if early_death is not None:
        if grace_kind == "live_discharge_date" and grace_day == early_death:
            if first_dose is None or first_dose == early_death:
                return CloneEndpoint(
                    UNKNOWN, early_death, "same_day_death_and_live_discharge_order_unresolved"
                )
        if grace_kind == "index_discharge_boundary_unresolved" and grace_day == early_death:
            if first_dose is None or first_dose == early_death:
                return CloneEndpoint(UNKNOWN, early_death, grace_kind)
        return CloneEndpoint(DEATH, early_death, "documented_early_death")
    if first_dose is not None:
        return CloneEndpoint(COMPATIBLE, grace_day, "recorded_RASi_administration")
    if issues:
        interrupt_day, reason = min(issues)
        return CloneEndpoint(UNKNOWN, interrupt_day, reason)
    return CloneEndpoint(CENSORED, grace_day, "window_ended_without_RASi")


def classify_ccw_exposure(stay, index, death, records, unlinked_days=(), *, death_rows=None):
    """Track known artificial censoring, early events, and evidence gaps separately.

    An exact-link dose on a documented live discharge date is in the daily
    window. A dose on the death date alone cannot establish whether the
    withholding clone deviated before death. An unknown AMED day affects the
    withholding clone even when a later dose is confirmed.
    """
    _, _, _, _, discharge, d0, _ = stay
    t0 = d0 + 1
    if not t0 <= discharge or t0 + 2 > date.max.toordinal():
        raise AuditInputError("CCW requires an eligible calendar-day anchor within the index stay.")
    death_day = death.documented_day if death.status == DOCUMENTED_DEATH else None
    grace_day, grace_kind = _grace_end(t0, discharge, index, death_day)
    last_day = grace_day - (grace_kind == "D3_start")
    early_death = death_day if death_day is not None and t0 <= death_day <= last_day else None
    possible_death = _possible_death_day(t0, last_day, discharge, index, death, death_rows)
    last_observable_day = min(day for day in (last_day, early_death, possible_death) if day is not None)
    first_dose, unresolved, missing = _dose_days(t0, last_observable_day, records, unlinked_days)
    issues = []
    if grace_kind == "index_discharge_boundary_unresolved" and grace_day <= last_observable_day:
        issues.append((grace_day, grace_kind))
        if first_dose == grace_day:
            first_dose = None
    if unresolved is not None:
        issues.append((unresolved, "AMED_identity_or_link_unresolved"))
    if missing is not None:
        issues.append((missing, "daily_AMED_evidence_incomplete"))
    if possible_death is not None:
        issues.append((possible_death, "early_death_timing_unresolved"))
    early = _early_endpoint(first_dose, early_death, possible_death, grace_day, grace_kind, issues)
    hold = _hold_endpoint(first_dose, early_death, grace_day, grace_kind, issues)
    return Exposure(early, hold, first_dose, grace_day, grace_kind, missing)
