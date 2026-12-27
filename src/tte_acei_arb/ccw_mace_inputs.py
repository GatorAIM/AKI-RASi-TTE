from collections import Counter, defaultdict
from datetime import date
from .medication_audit import AuditInputError
from .phenotype_mace import _link_readmissions
from .unadjusted_primary_death import MORTALITY_FOLLOWUP_DAYS

_COMPONENTS = {
    "acute_mi_family_other": "mi",
    "subsequent_acute_mi_family": "mi",
    "mi_icd9_initial_episode": "mi",
    "mi_icd9_episode_unspecified": "mi",
    "cerebral_infarction": "stroke",
    "nontraumatic_subarachnoid_hemorrhage": "stroke",
    "nontraumatic_intracerebral_hemorrhage": "stroke",
    "heart_failure": "heart_failure",
}


def _linked_events(connection, cohort, confirmation_end):
    connection.execute("""CREATE TEMP TABLE _ccw_mace_cohort (
        patient VARCHAR, stay_key BIGINT, source VARCHAR, index_encounter VARCHAR,
        index_admit DATE, index_discharge DATE, d0 DATE)""")
    connection.executemany(
        "INSERT INTO _ccw_mace_cohort VALUES (?, ?, ?, ?, ?, ?, ?)",
        [
            (
                patient,
                key,
                source,
                encounter,
                date.fromordinal(admit),
                date.fromordinal(discharge),
                date.fromordinal(d0),
            )
            for patient, (key, source, encounter, admit, discharge, d0, _) in cohort.items()
        ],
    )
    matched = connection.execute("""SELECT count(*) FROM _ccw_mace_cohort c WHERE EXISTS (
        SELECT 1 FROM mace_index i WHERE i.patient = c.patient AND i.source = c.source
          AND i.encounter = c.index_encounter AND i.admit_date = c.index_admit
          AND i.discharge_date = c.index_discharge)""").fetchone()[0]
    if matched != len(cohort):
        raise AuditInputError("The MACE INDEX facts do not reconcile to the existing CCW anchors.")

    _link_readmissions(connection)
    connection.execute("""CREATE TEMP TABLE _ccw_mace_readmissions AS
        SELECT r.* EXCLUDE(link_status),
               CASE WHEN EXISTS (SELECT 1 FROM mace_readmission invalid
                  WHERE invalid.invalid_discharge
                    AND (invalid.patient, invalid.source, invalid.index_encounter, invalid.encounter)
                        = (r.patient, r.source, r.index_encounter, r.encounter))
                    THEN 'malformed_readmission_discharge_date' ELSE r.link_status END AS link_status,
               c.stay_key, r.admit_date - c.d0 AS relative_day,
               r.admit_date > c.index_discharge AS strictly_after_discharge
        FROM _mace_linked_readmissions r
        JOIN _ccw_mace_cohort c USING (patient, source, index_encounter)""")
    link_counts = dict(
        connection.execute("""SELECT link_status, count(*)
        FROM _ccw_mace_readmissions GROUP BY link_status ORDER BY link_status""").fetchall()
    )
    connection.execute(
        """CREATE TEMP TABLE _ccw_mace_candidate_readmissions AS
        SELECT * FROM _ccw_mace_readmissions
        WHERE link_status = 'candidate_after_recorded_live_discharge'
          AND strictly_after_discharge AND relative_day BETWEEN 1 AND 365
          AND (?::DATE IS NULL OR admit_date <= ?::DATE)""",
        [confirmation_end, confirmation_end],
    )
    readmissions = connection.execute("""SELECT relative_day, transfer_field_unknown, discharge_date IS NULL
        FROM _ccw_mace_candidate_readmissions""").fetchall()
    dx_families = connection.execute(
        """SELECT r.stay_key, r.relative_day, d.family,
            bool_or(d.pdx IN ('P','S') AND d.dx_source IN ('FI','DI')) AS qualifying_diagnosis,
            bool_or(d.pdx IN ('P','S') AND d.dx_source IN ('FI','DI')
                AND (?::DATE IS NULL OR coalesce(d.dx_date, r.discharge_date) <= ?::DATE)) AS within_calendar
        FROM _ccw_mace_candidate_readmissions r JOIN mace_dx d USING (patient, source, encounter)
        WHERE d.admit_date = r.admit_date
          AND (d.dx_date IS NULL OR (d.dx_date >= r.admit_date
            AND (r.discharge_date IS NULL OR d.dx_date <= r.discharge_date)))
        GROUP BY r.stay_key, r.encounter, r.relative_day, d.family""",
        [confirmation_end, confirmation_end],
    ).fetchall()

    events = defaultdict(dict)
    for stay_key, day, family, _, within_calendar in dx_families:
        if within_calendar and family in _COMPONENTS:
            component = _COMPONENTS[family]
            events[stay_key][component] = min(day, events[stay_key].get(component, day))

    windows = {}
    for horizon in MORTALITY_FOLLOWUP_DAYS:
        within = [item for item in readmissions if item[0] <= horizon]
        windows[str(horizon)] = {
            "eligible_readmission_pairs": len(within),
            "pairs_with_unknown_transfer_fields": sum(unknown for _, unknown, _ in within),
            "pairs_with_missing_discharge_date": sum(missing_date for _, _, missing_date in within),
            "excluded_diagnosis_family_pairs": dict(
                sorted(
                    Counter(
                        family
                        for _, day, family, _, _ in dx_families
                        if day <= horizon and family not in _COMPONENTS
                    ).items()
                )
            ),
            "core_family_pairs_without_p_or_s_and_fi_or_di": dict(
                sorted(
                    Counter(
                        family
                        for _, day, family, supported, _ in dx_families
                        if day <= horizon and family in _COMPONENTS and not supported
                    ).items()
                )
            ),
        }
        if confirmation_end is not None:
            windows[str(horizon)]["core_family_pairs_without_confirmation_by_calendar_end"] = sum(
                1
                for _, day, family, supported, within_calendar in dx_families
                if day <= horizon and family in _COMPONENTS and supported and not within_calendar
            )
    same_day = connection.execute("""SELECT count(*) FROM _ccw_mace_readmissions
        WHERE link_status = 'candidate_after_recorded_live_discharge' AND NOT strictly_after_discharge
          AND relative_day BETWEEN 1 AND 365""").fetchone()[0]
    return dict(events), {
        "linked_readmission_status_counts": link_counts,
        "windows": windows,
        "otherwise_eligible_same_day_pairs_not_counted_through_D365": same_day,
    }
