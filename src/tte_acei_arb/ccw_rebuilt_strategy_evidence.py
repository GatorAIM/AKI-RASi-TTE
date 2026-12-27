from dataclasses import asdict
from .ccw_cohort_d30_audit import AUDIT_DATE
from .ccw_exposure import DEATH, EARLY_RASI, UNKNOWN, WITHHOLD_RASI
from .ccw_rebuilt_observation import clinical_support
from .medication_audit import AuditInputError

ARMS = (EARLY_RASI, WITHHOLD_RASI)


def _decision_evidence(stay, selected_day, contacts, index, exp, stops, *, span_verified):
    key, _, _, _, _, d0, _ = stay
    death = None if selected_day is None else selected_day - d0
    if death is not None and death <= 0:
        raise AuditInputError("Pre-entry death on D1 roster.")
    dose = None if exp.first_qualifying_dose_day is None else exp.first_qualifying_dose_day - d0
    gap = None if exp.first_incomplete_amed_day is None else exp.first_incomplete_amed_day - d0
    if any(value not in (None, 1, 2) for value in (dose, gap)) or (
        death is not None and dose and dose > death
    ):
        raise AuditInputError("Treatment day outside the observable grace window.")
    hold = exp.withhold_rasi
    hold_day = hold.day - d0
    if dose == 1:
        a1 = "recorded_D1_dose"
    elif gap == 1 or hold.status == UNKNOWN and hold_day == 1:
        a1 = "D1_history_unresolved"
    elif hold.status == DEATH and hold_day == 1:
        a1 = "D1_history_unresolved_before_death"
    else:
        a1 = "assessable_no_D1_dose"
    observed_d1 = a1 in ("recorded_D1_dose", "assessable_no_D1_dose")

    support = clinical_support(
        stay, index, contacts, AUDIT_DATE.toordinal(), span_verified=span_verified
    )
    witnesses = [
        day for name, day in support.items() if name != "index_inpatient_coverage" and day is not None
    ]
    last_witness = max(witnesses, default=None)
    coverage = max((day for day in support.values() if day is not None), default=None)

    def alive_at_start(day):
        # A death on an observed decision day ends that day in the accepted
        # order. A subsequent death cannot retrospectively extend coverage.
        if death is not None and death < day:
            return False
        return True if coverage is not None and coverage >= day else None

    alive2, alive3 = alive_at_start(2), alive_at_start(3)
    span_end = support["index_inpatient_coverage"]
    inpatient2 = None if span_end is None else span_end >= 2
    live1 = support["confirmed_live_index_exit"] == 1
    if death == 1:
        branch = "death_D1"
    elif dose == 1:
        branch = "initiated_D1"
    elif live1:
        branch = "live_discharge_D1"
    elif inpatient2 is None:
        branch = "D2_index_hospitalization_unresolved"
    elif not inpatient2:
        branch = "D1_exit_unresolved"
    elif alive2 is not True:
        branch = "D2_vital_status_unresolved"
    elif not observed_d1:
        branch = "D1_history_unresolved"
    else:
        branch = "actual_D2_decision"
    actual2 = branch == "actual_D2_decision"
    # The first qualifying dose and first unresolved withholding boundary suffice
    # on this population: D1 is observed and no D1 dose was recorded.
    observed_d2 = None
    if actual2:
        observed_d2 = dose == 2 or (gap != 2 and not (hold.status == UNKNOWN and hold_day <= 2))
    # Treatment observation for D3 (including D1 coarsening) and observed
    # clinical follow-up are distinct from compatibility in the descriptive table.
    early_d3 = alive3 is True and not live1
    if early_d3 and dose != 1 and inpatient2 is not True:
        early_d3 = None
    return {
        "person_trial_id": key,
        "selected_death_day_after_AKI": death,
        "first_qualifying_dose_day_after_AKI": dose,
        "first_incomplete_AMED_day_after_AKI": gap,
        "first_withholding_disposition": {
            "day": hold_day,
            "status": hold.status,
            "reason": hold.reason,
        },
        # A later certified data end can fall between two contacts. The scalar
        # maximum alone could not recover the last contact inside that boundary.
        "validated_contact_days_after_AKI": {
            role: sorted(set(contacts[role])) for role in ("SCr_specimen", "acute_admission")
        },
        "verified_index_coverage_end_after_AKI": support["index_inpatient_coverage"],
        "last_independent_living_witness_day_after_AKI": last_witness,
        "last_independent_coverage_day_after_AKI": coverage,
        "living_evidence_after_selected_death": death is not None
        and last_witness is not None
        and last_witness > death,
        "D1_live_discharge": live1,
        "D2_in_index_hospital_at_start": inpatient2,
        "D2_alive_at_start": alive2,
        "D3_alive_at_start": alive3,
        "D1_evidence": a1,
        "D2_branch": branch,
        "actual_D2_candidate": actual2,
        "O1_observed": observed_d1,
        "O2_observed_when_required": observed_d2,
        "EARLY_D3_history_required": early_d3,
        "EARLY_D3_D1_history_coarsened": early_d3 and not observed_d1,
        "EARLY_D2_initiation_factor_candidate": early_d3 and actual2 and observed_d2 is True,
        "strategy_stops": {arm: asdict(stops[arm]) if stops[arm] is not None else None for arm in ARMS},
    }
