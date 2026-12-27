from collections import Counter
from .formal_age_death import (
    DEATH_BEFORE_D0,
    DEATH_ON_D0,
    DEATH_TIMING_UNRESOLVED,
    ENTRY_DEATH_RULE_VERSION,
    LEGACY_ENTRY_DEATH_RULE_VERSION,
    NO_DEATH_THROUGH_D0_EVIDENCE,
    adult_status_at_d0,
    legacy_death_status_at_d0_for_audit,
    death_status_at_d0,
    retained_death_evidence_category,
)


def _age_and_death_counts(cohort, births, deaths, index, *, legacy_comparison=False):
    age_counts, death_counts, joint, index_counts = Counter(), Counter(), Counter(), Counter()
    retained_evidence = Counter()
    entry_by_stay = {}
    for patient, stay in cohort.items():
        key, _, _, _, discharge_day, d0, _ = stay
        age_status = adult_status_at_d0(births.get(patient, ()), d0)
        classifier = legacy_death_status_at_d0_for_audit if legacy_comparison else death_status_at_d0
        date_status = classifier(deaths.get(patient, ()), d0)
        state = date_status
        fact = index.get(key)
        if date_status == DEATH_ON_D0:
            index_counts["death_table_D0_evidence"] += 1
        if fact is not None and discharge_day == d0:
            both_expired = (fact.disposition, fact.status) == ("E", "EX")
            if both_expired:
                index_counts["index_D0_expired_both_fields"] += 1
                dates = deaths.get(patient, ())
                if date_status == DEATH_ON_D0 or not dates:
                    state = DEATH_ON_D0
                else:
                    state = DEATH_TIMING_UNRESOLVED
                    index_counts["index_D0_expired_with_nonconcordant_death_evidence"] += 1
            elif fact.disposition == "E" or fact.status == "EX":
                index_counts["index_D0_expired_one_field_only"] += 1
                if date_status not in (DEATH_ON_D0, DEATH_BEFORE_D0):
                    state = DEATH_TIMING_UNRESOLVED
        if (
            date_status == DEATH_ON_D0
            and fact is not None
            and discharge_day > d0
            and (fact.disposition == "A" or (fact.disposition, fact.status) == ("E", "EX"))
        ):
            state = DEATH_TIMING_UNRESOLVED
            index_counts["death_table_D0_with_nonconcordant_index_discharge"] += 1
        if state == NO_DEATH_THROUGH_D0_EVIDENCE:
            retained_evidence[retained_death_evidence_category(deaths.get(patient, ()), d0)] += 1
        age_counts[age_status] += 1
        death_counts[state] += 1
        joint[age_status, state] += 1
        entry_by_stay[key] = (age_status, state)
    findings = {
        "candidate_index_stays": len(cohort),
        "adult_status_at_D0": dict(sorted(age_counts.items())),
        "death_status_at_or_before_D0": dict(sorted(death_counts.items())),
        "death_source_comparison": dict(sorted(index_counts.items())),
        "entry_death_rule_version": (
            LEGACY_ENTRY_DEATH_RULE_VERSION if legacy_comparison else ENTRY_DEATH_RULE_VERSION
        ),
        "retained_post_D0_death_evidence": dict(sorted(retained_evidence.items())),
        "joint_age_and_death": [
            {"adult_status": age, "death_status": death, "index_stays": count}
            for (age, death), count in sorted(joint.items())
        ],
    }
    return findings, entry_by_stay
