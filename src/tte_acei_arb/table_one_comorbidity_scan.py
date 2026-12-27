from collections import Counter
from collections.abc import Mapping
import re
from .medication_audit import AuditInputError

LOOKBACK_DAYS = 365
_MAX_DAY = 3652059
_ICD9_SHAPE = r"(?:[0-9]{3,5}|V[0-9]{2,4}|E[0-9]{3,4})"
_ICD10_SHAPE = r"[A-Z][0-9][A-Z0-9][A-Z0-9]{0,4}"
_CODE_SHAPES = {"09": _ICD9_SHAPE, "10": _ICD10_SHAPE}


def _code_rows(code_sets):
    if not isinstance(code_sets, Mapping) or not code_sets:
        raise AuditInputError(
            "Baseline comorbidity ascertainment requires audited diagnosis code sets."
        )
    rows = []
    for condition, entries in code_sets.items():
        if not isinstance(condition, str) or not condition or not entries:
            raise AuditInputError("A baseline comorbidity code set is empty or invalid.")
        for entry in entries:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise AuditInputError("A baseline comorbidity reference code or vocabulary is invalid.")
            vocabulary, code = entry
            shape = _CODE_SHAPES.get(vocabulary)
            if shape is None or not isinstance(code, str) or not re.fullmatch(shape, code):
                raise AuditInputError("A baseline comorbidity reference code or vocabulary is invalid.")
            rows.append((condition, vocabulary, code))
    return sorted(rows)


def scan_baseline_comorbidities(connection, cohort, code_sets, *, include_index=False, as_of_d0=False):
    """Return positive condition keys, record opportunity, and aggregate quality.

    Each condition requires one eligible inpatient encounter or ambulatory
    evidence on two distinct days. An ambulatory encounter may contribute only
    one day. If its dated rows give conflicting days, that encounter is excluded
    from ascertainment. With include_index, the validated index stay is an
    inpatient encounter. Its linked records can lack a diagnosis date. With
    as_of_d0, only diagnoses dated through the person's AKI onset day inform
    encounter consistency, record opportunity and baseline disease status.
    """
    reference = _code_rows(code_sets)
    if not cohort:
        return {}, set(), {"lookback_days": LOOKBACK_DAYS, "person_trials": 0}
    roster = [
        (
            patient,
            stay[0],
            stay[1],
            stay[2],
            stay[3],
            stay[4] if include_index else None,
            stay[5] if as_of_d0 else None,
        )
        for patient, stay in cohort.items()
    ]
    if len({row[1] for row in roster}) != len(roster) or any(
        not patient
        or not source
        or not encounter
        or type(admit) is not int
        or not 1 <= admit <= _MAX_DAY
        or (include_index and (type(discharge) is not int or not admit <= discharge <= _MAX_DAY))
        or (as_of_d0 and (type(cutoff) is not int or not admit <= cutoff <= _MAX_DAY))
        for patient, _, source, encounter, admit, discharge, cutoff in roster
    ):
        raise AuditInputError("Baseline comorbidity ascertainment requires unique and dated CCW stays.")

    connection.execute(
        """CREATE OR REPLACE TEMP TABLE _table_one_dx_status AS
        WITH cohort AS (
            SELECT unnest(?::VARCHAR[]) AS patient, unnest(?::BIGINT[]) AS stay_key,
                   unnest(?::VARCHAR[]) AS index_source, unnest(?::VARCHAR[]) AS index_encounter,
                   unnest(?::INTEGER[]) AS index_admit_day, unnest(?::INTEGER[]) AS index_discharge_day,
                   unnest(?::INTEGER[]) AS baseline_cutoff
        ), dated AS (
            SELECT c.stay_key, c.index_source, c.index_encounter, c.index_admit_day, c.index_discharge_day,
                   d.source, d.encounter, d.admit_day, d.event_day AS diagnosis_day, d.code_type, d.code,
                   CASE WHEN d.enc_type IN ('IP', 'EI') THEN 'inpatient'
                        WHEN d.enc_type IN ('AV', 'OA') THEN 'ambulatory' END AS setting
            FROM rough_dx d JOIN cohort c USING(patient)
            WHERE c.baseline_cutoff IS NULL OR d.event_day <= c.baseline_cutoff
        )
        SELECT stay_key, source, encounter, setting, code_type, code, diagnosis_day,
               CASE WHEN ? AND source = index_source AND encounter = index_encounter THEN
                         CASE WHEN admit_day IS NOT NULL AND admit_day <> index_admit_day
                                THEN 'index_admission_date_mismatch'
                              WHEN diagnosis_day IS NOT NULL AND
                                   diagnosis_day NOT BETWEEN index_admit_day AND index_discharge_day
                                THEN 'index_diagnosis_date_outside_stay'
                              ELSE 'within_index_hospitalization' END
                    WHEN setting IS NULL THEN 'unsupported_setting'
                    WHEN source IS NULL OR trim(source) = '' OR encounter IS NULL OR trim(encounter) = ''
                        THEN 'missing_encounter_key'
                    WHEN source = index_source AND encounter = index_encounter THEN 'index_encounter'
                    WHEN (diagnosis_day IS NOT NULL AND diagnosis_day NOT BETWEEN 1 AND ?)
                         OR (admit_day IS NOT NULL AND admit_day NOT BETWEEN 1 AND ?) THEN 'invalid_date'
                    WHEN diagnosis_day < admit_day THEN 'diagnosis_before_encounter_admission'
                    WHEN diagnosis_day IS NULL AND admit_day BETWEEN index_admit_day - ? AND index_admit_day - 1
                        THEN 'no_usable_dx_date_within_admission_lookback'
                    WHEN diagnosis_day IS NULL THEN 'no_usable_date'
                    WHEN diagnosis_day < index_admit_day - ? THEN 'before_lookback'
                    WHEN diagnosis_day >= index_admit_day THEN 'on_or_after_index_admission'
                    ELSE 'within_lookback' END AS status,
               coalesce((code_type = '09' AND regexp_full_match(code, ?))
                     OR (code_type = '10' AND regexp_full_match(code, ?)), false) AS valid_icd
        FROM dated""",
        [
            *map(list, zip(*roster, strict=True)),
            include_index,
            _MAX_DAY,
            _MAX_DAY,
            LOOKBACK_DAYS,
            LOOKBACK_DAYS,
            _ICD9_SHAPE,
            _ICD10_SHAPE,
        ],
    )

    connection.execute("""CREATE OR REPLACE TEMP TABLE _table_one_dx_eligible AS
        WITH encounter_checks AS (
            SELECT stay_key, source, encounter, count(DISTINCT setting) > 1 AS mixed_setting,
                   count(DISTINCT diagnosis_day) FILTER (WHERE setting = 'ambulatory') > 1 AS mixed_ambulatory_days
            FROM _table_one_dx_status
            WHERE status IN ('within_lookback', 'before_lookback', 'on_or_after_index_admission')
            GROUP BY stay_key, source, encounter
        )
        SELECT d.*, e.mixed_setting, e.mixed_ambulatory_days
        FROM _table_one_dx_status d JOIN encounter_checks e USING(stay_key, source, encounter)
        WHERE d.status = 'within_lookback'""")

    diagnostics = {
        "lookback_days": LOOKBACK_DAYS,
        "person_trials": len(roster),
        "diagnosis_rows_by_status": dict(
            connection.execute("""SELECT status, count(*) FROM _table_one_dx_status
            GROUP BY status ORDER BY status""").fetchall()
        ),
        "within_lookback_rows_with_invalid_icd_shape_or_vocabulary": connection.execute("""
            SELECT count(*) FROM _table_one_dx_eligible WHERE NOT valid_icd""").fetchone()[0],
        "within_lookback_rows_with_conflicting_encounter_setting": connection.execute("""
            SELECT count(*) FROM _table_one_dx_eligible WHERE mixed_setting""").fetchone()[0],
        "within_lookback_rows_with_conflicting_ambulatory_encounter_days": connection.execute("""
            SELECT count(*) FROM _table_one_dx_eligible WHERE mixed_ambulatory_days""").fetchone()[0],
    }
    connection.execute("""CREATE OR REPLACE TEMP TABLE _table_one_dx_observed AS
        SELECT stay_key, setting, code_type, code, diagnosis_day, false AS is_index
        FROM _table_one_dx_eligible WHERE valid_icd AND NOT mixed_setting AND NOT mixed_ambulatory_days
        UNION ALL
        SELECT stay_key, 'inpatient', code_type, code, diagnosis_day, true AS is_index
        FROM _table_one_dx_status WHERE status = 'within_index_hospitalization' AND valid_icd""")
    diagnostics["eligible_icd_diagnosis_rows_by_setting"] = dict(
        connection.execute("""
        SELECT setting, count(*) FROM _table_one_dx_observed GROUP BY setting ORDER BY setting""").fetchall()
    )
    opportunity, prior_opportunity, index_opportunity = set(), set(), set()
    for key, has_prior, has_index in connection.execute("""
            SELECT stay_key, bool_or(NOT is_index), bool_or(is_index)
            FROM _table_one_dx_observed GROUP BY stay_key""").fetchall():
        opportunity.add(key)
        if has_prior:
            prior_opportunity.add(key)
        if has_index:
            index_opportunity.add(key)
    diagnostics["person_trials_with_diagnosis_record_opportunity"] = len(opportunity)

    connection.execute(
        """CREATE OR REPLACE TEMP TABLE _table_one_dx_matches AS
        WITH reference AS (
            SELECT unnest(?::VARCHAR[]) AS condition, unnest(?::VARCHAR[]) AS code_type, unnest(?::VARCHAR[]) AS code
        )
        SELECT DISTINCT stay_key, condition, setting, diagnosis_day, code_type, code, is_index
        FROM _table_one_dx_observed JOIN reference USING(code_type, code)""",
        [*map(list, zip(*reference, strict=True))],
    )

    positives, new_by_condition = {}, Counter(dict.fromkeys(code_sets, 0))
    for key, condition, prior_positive, index_positive in connection.execute("""
            SELECT stay_key, condition,
                   bool_or(setting = 'inpatient' AND NOT is_index) OR count(DISTINCT diagnosis_day)
                       FILTER (WHERE setting = 'ambulatory') >= 2 AS prior_positive,
                   bool_or(is_index) AS index_positive
            FROM _table_one_dx_matches GROUP BY stay_key, condition
            HAVING prior_positive OR index_positive""").fetchall():
        positives.setdefault(key, set()).add(condition)
        if index_positive and not prior_positive:
            new_by_condition[condition] += 1
    if include_index:
        missing_dx_date, incompatible_setting, invalid_codes = connection.execute("""
            SELECT count(*) FILTER (WHERE valid_icd AND diagnosis_day IS NULL),
                   count(*) FILTER (WHERE valid_icd AND setting IS DISTINCT FROM 'inpatient'),
                   count(*) FILTER (WHERE NOT valid_icd)
            FROM _table_one_dx_status WHERE status = 'within_index_hospitalization'""").fetchone()
        diagnostics["index_hospitalization"] = {
            "person_trials_with_eligible_index_diagnoses": len(index_opportunity),
            "person_trials_with_eligible_prior_diagnoses": len(prior_opportunity),
            "new_person_trials_with_eligible_diagnoses": len(index_opportunity - prior_opportunity),
            "newly_qualifying_person_trials_by_condition": dict(new_by_condition),
            "eligible_rows_without_usable_diagnosis_date": missing_dx_date,
            "eligible_rows_without_recorded_inpatient_setting": incompatible_setting,
            "linked_in_stay_rows_with_invalid_icd_shape_or_vocabulary": invalid_codes,
        }
    matched_codes = {condition: {} for condition in sorted(code_sets)}
    for condition, vocabulary, code, n in connection.execute("""
            SELECT condition, code_type, code, count(DISTINCT stay_key)
            FROM _table_one_dx_matches GROUP BY condition, code_type, code ORDER BY condition, code_type, code""").fetchall():
        matched_codes[condition].setdefault(vocabulary, {})[code] = n
    diagnostics["matched_reference_codes_by_condition_and_vocabulary"] = matched_codes
    return positives, opportunity, diagnostics
