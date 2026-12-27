from dataclasses import dataclass
from .ccw_exposure import CENSORED, COMPATIBLE, DEATH, EARLY_RASI, UNKNOWN, WITHHOLD_RASI
from .medication_audit import AuditInputError
from .unadjusted_primary_death import DOCUMENTED_DEATH


@dataclass(frozen=True)
class StrategyStop:
    day: int
    reason: str
    # A same-day ordering proof applies only to the selected death, never to a nonfatal event.
    death_order: str | None = None


def _strategy_stops(stay, exposure, selected, old_hold):
    d0 = stay[5]
    first = exposure.first_qualifying_dose_day
    live1 = exposure.grace_end_kind == "live_discharge_date" and exposure.grace_end_day == d0 + 1
    early = exposure.early_rasi
    early_stop = None
    if not live1 and first is None and early.status != DEATH:
        if early.status == CENSORED:
            early_stop = StrategyStop(3, "strategy_deviation")
        elif early.status == UNKNOWN:
            # Every D1/D2 action is compatible before the early-policy deadline.
            early_stop = StrategyStop(3, "treatment_history_unresolved")
        else:
            raise AuditInputError("Unexpected early-policy state.")
    hold = exposure.withhold_rasi
    hold_stop = None
    if hold.status not in (CENSORED, UNKNOWN, DEATH, COMPATIBLE):
        raise AuditInputError("Unexpected withholding state.")
    if hold.status in (CENSORED, UNKNOWN):
        if hold.day is None or hold.day - d0 not in (1, 2):
            raise AuditInputError("Invalid withholding boundary.")
        day = hold.day - d0
        if hold.status == CENSORED or hold.reason == "same_day_death_and_RASi_order_unresolved":
            proof = None
            if (
                old_hold is not None
                and selected == hold.day
                and old_hold["mortality_evidence"] == DOCUMENTED_DEATH
                and old_hold["first_qualifying_dose_day_after_AKI"] == day
                and old_hold["death_or_later_survival_day_after_AKI"] == day
                and old_hold["stop_or_grace_end_day_after_AKI"] == day
            ):
                if (
                    old_hold["grace_disposition"] == CENSORED
                    and old_hold["stop_reason"] == "recorded_RASi_administration"
                ):
                    proof = "dose_first"
                elif old_hold["grace_disposition"] == DEATH:
                    proof = "death_first"
            hold_stop = StrategyStop(day, "strategy_deviation", proof)
        else:
            hold_stop = StrategyStop(day, "treatment_history_unresolved")
    return {EARLY_RASI: early_stop, WITHHOLD_RASI: hold_stop}


def strategy_event_status(context, patient, arm, category, day):
    """Check compatibility on an AKI-relative day. Assessment is at the end of the day."""
    if (
        type(day) is not int
        or not 1 <= day <= 365
        or category not in {"death", "assessment", "nonfatal"}
    ):
        raise AuditInputError("Invalid descriptive outcome event day or type.")
    stop = context[patient][arm]
    if stop is None or day < stop.day:
        return "documented_event"
    if (
        day == stop.day
        and arm == WITHHOLD_RASI
        and stop.reason == "strategy_deviation"
        and category != "assessment"
    ):
        if category == "death" and stop.death_order is not None:
            return "documented_event" if stop.death_order == "death_first" else "strategy_deviation"
        return "same_day_treatment_order_unresolved"
    return stop.reason
