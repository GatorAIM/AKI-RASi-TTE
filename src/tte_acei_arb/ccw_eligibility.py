from collections import Counter
from dataclasses import dataclass, replace
from datetime import date
from .enrollment_strategy import _Discharge
from .formal_age_death import (
    ADULT_ELIGIBLE,
    ADULT_UNDERAGE,
    DEATH_BEFORE_D0,
    DEATH_ON_D0,
    DEATH_TIMING_UNRESOLVED,
    ENTRY_DEATH_RULE_VERSION,
    NO_DEATH_THROUGH_D0_EVIDENCE,
    retained_death_evidence_category,
    legacy_timing_exclusion_profile,
)
from .formal_egfr import AT_LEAST_30, BELOW_30
from .formal_entry_audit import _age_and_death_counts
from .medication_audit import AuditInputError
from .unadjusted_primary_death import DeathEvidence

_MAX_DAY = date.max.toordinal()


@dataclass(frozen=True)
class CCWEligibility:
    """In-process linked evidence. Publish only flow, exclusions and diagnostics."""

    cohort: dict
    characteristics: dict[int, dict]
    index_by_stay: dict[int, _Discharge]
    death_evidence_by_stay: dict[int, DeathEvidence]
    death_dates: dict[str, set[tuple[int, str]]]
    code_maps: dict
    flow: list[dict]
    exclusions: dict[str, dict[str, int]]
    diagnostics: dict


def _d1_boundary(stay, index, death_rows):
    _, _, _, _, discharge, d0, _ = stay
    if discharge <= d0:
        return "discharged_before_D1"
    if index is None:
        return "index_boundary_unresolved"
    if discharge > d0 + 1:
        return None
    # A documented live or expired discharge, or a concordant exact death,
    # supports being hospitalized on D1 at calendar-day resolution.
    if (
        index.disposition == "A"
        and index.status != "EX"
        or (index.disposition, index.status) == ("E", "EX")
        or death_rows == {(d0 + 1, "N")}
    ):
        return None
    return "index_boundary_unresolved"


def _eligibility_steps(
    rows, births, deaths, index, egfr, raw_count, index_total, *, include_entry_diagnostics=False
):
    """Apply sequential day-zero eligibility without consulting D1–D2 doses."""
    cohort = {}
    keys = set()
    for row in rows:
        patient, key, source, encounter, admit, discharge, d0, _ = row[:8]
        if (
            not patient
            or not source
            or not encounter
            or patient in cohort
            or type(key) is not int
            or key <= 0
            or key in keys
            or any(type(day) is not int for day in (admit, d0, discharge))
            or not 1 <= admit <= d0 <= discharge <= _MAX_DAY
            or d0 + 30 > _MAX_DAY
        ):
            raise AuditInputError("A protocol AKI index anchor is invalid or duplicated.")
        cohort[patient] = row[1:8]
        keys.add(key)
    if not raw_count >= index_total >= len(cohort) or keys != egfr.keys():
        raise AuditInputError("The person-trial denominators do not reconcile to the protocol anchors.")
    _, status = _age_and_death_counts(cohort, births, deaths, index)
    # Diagnostic replay only: the corrected status above remains the sole
    # classifier used by the actual eligibility gates.
    legacy_status = None
    if include_entry_diagnostics:
        _, legacy_status = _age_and_death_counts(cohort, births, deaths, index, legacy_comparison=True)

    flow = [
        {"key": "v3_index", "person_trials": raw_count},
        {"key": "analyzable_index", "person_trials": index_total},
        {"key": "observed_aki", "person_trials": len(cohort)},
    ]
    exclusions = {
        "analyzable_index": {"not_analyzable": raw_count - index_total},
        "observed_aki": {"no_observed_dynamic_aki": index_total - len(cohort)},
    }
    entry_death_screen = None

    def age_reason(_, stay):
        age, _ = status[stay[0]]
        if age == ADULT_ELIGIBLE:
            return None
        return "age_under_18" if age == ADULT_UNDERAGE else "age_unresolved"

    def death_reason(_, stay):
        _, death = status[stay[0]]
        return None if death == NO_DEATH_THROUGH_D0_EVIDENCE else death

    def renal_reason(_, stay):
        renal = egfr[stay[0]].status
        if renal == AT_LEAST_30:
            return None
        return "baseline_egfr_below_30" if renal == BELOW_30 else "baseline_egfr_missing"

    steps = (
        ("adult", ("age_under_18", "age_unresolved"), age_reason),
        (
            "death_at_or_before_D0",
            (DEATH_ON_D0, DEATH_BEFORE_D0, DEATH_TIMING_UNRESOLVED),
            death_reason,
        ),
        (
            "in_hospital_D1",
            ("discharged_before_D1", "index_boundary_unresolved"),
            lambda patient, stay: _d1_boundary(stay, index.get(stay[0]), deaths.get(patient, set())),
        ),
        ("baseline_egfr", ("baseline_egfr_below_30", "baseline_egfr_missing"), renal_reason),
    )
    for stage, reasons, screen in steps:
        excluded = dict.fromkeys(reasons, 0)
        retained = {}
        for patient, stay in cohort.items():
            reason = screen(patient, stay)
            if reason is None:
                retained[patient] = stay
            else:
                excluded[reason] += 1
        if stage == "death_at_or_before_D0":
            entry_death_screen = {
                "stage": "after_adult_before_D1_renal_and_medication_gates",
                "screened_adult_person_trials": len(cohort),
                "retained_adult_person_trials": len(retained),
                "excluded_adult_person_trials": sum(excluded.values()),
                "excluded_by_reason": dict(excluded),
                "retained_post_D0_death_evidence": dict(
                    sorted(
                        Counter(
                            retained_death_evidence_category(deaths.get(patient, ()), stay[5])
                            for patient, stay in retained.items()
                        ).items()
                    )
                ),
            }
            if include_entry_diagnostics:
                entry_death_screen["legacy_timing_exclusions_comparison"] = (
                    legacy_timing_exclusion_profile(cohort, deaths, legacy_status, status)
                )
        cohort = retained
        flow.append({"key": stage, "person_trials": len(cohort)})
        exclusions[stage] = excluded
    if include_entry_diagnostics:
        return (
            cohort,
            flow,
            exclusions,
            {
                "entry_death_rule_version": ENTRY_DEATH_RULE_VERSION,
                "entry_death_screen": entry_death_screen,
            },
        )
    return cohort, flow, exclusions


def _append_gate(eligibility, retained_keys, stage, reason):
    existing = {stay[0] for stay in eligibility.cohort.values()}
    if not retained_keys <= existing or stage in eligibility.exclusions:
        raise AuditInputError("The CCW eligibility gate does not reconcile to the prior person-trials.")
    cohort = {patient: stay for patient, stay in eligibility.cohort.items() if stay[0] in retained_keys}
    return replace(
        eligibility,
        cohort=cohort,
        characteristics={key: eligibility.characteristics[key] for key in retained_keys},
        index_by_stay={key: eligibility.index_by_stay[key] for key in retained_keys},
        death_evidence_by_stay={key: eligibility.death_evidence_by_stay[key] for key in retained_keys},
        death_dates={
            patient: eligibility.death_dates[patient]
            for patient in cohort
            if patient in eligibility.death_dates
        },
        flow=[*eligibility.flow, {"key": stage, "person_trials": len(cohort)}],
        exclusions={**eligibility.exclusions, stage: {reason: len(existing) - len(cohort)}},
    )


def finish_ccw_eligibility(preliminary, pressor_stay_keys):
    """Apply only the D0 IV vasopressor gate from the combined AMED scan."""
    if preliminary.flow[-1]["key"] != "d0_sbp":
        raise AuditInputError("The D0 pressor gate requires the preceding D0 SBP gate.")
    existing = {stay[0] for stay in preliminary.cohort.values()}
    if not pressor_stay_keys <= existing:
        raise AuditInputError("The D0 pressor scan returned person-trials outside the eligible input.")
    return _append_gate(preliminary, existing - pressor_stay_keys, "d0_pressor", "d0_iv_vasopressor")
