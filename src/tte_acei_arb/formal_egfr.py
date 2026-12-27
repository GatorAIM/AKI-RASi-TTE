from datetime import date
from math import isfinite
from typing import NamedTuple
from .medication_audit import AuditInputError
from .rough_renal import _age, _egfr

BELOW_30 = "below_30"
AT_LEAST_30 = "at_least_30"
UNRESOLVED = "unresolved"
_MAX_DAY = date.max.toordinal()


class BaselineEgfr(NamedTuple):
    status: str
    value: float | None


def classify_baseline_egfr(value):
    """Apply the threshold to the unrounded result."""
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        return BaselineEgfr(UNRESOLVED, None)
    return BaselineEgfr(BELOW_30 if value < 30 else AT_LEAST_30, value)


def formal_baseline_egfr(connection, rows):
    """Evaluate (stay_key, patient, admission ordinal, baseline SCr mg/dL) rows.

    Inputs use the protocol's upstream baseline value and validated rough_demo
    table. Sex and DOB are reconciled by patient. Return private stay-keyed
    results, including unresolved rows with missing or conflicting evidence.
    """
    stay_keys, patients, admit_days, creatinines = [], [], [], []
    seen = set()
    for key, patient, admit_day, scr in rows:
        if (
            type(key) is not int
            or not 1 <= key <= 2**63 - 1
            or key in seen
            or not isinstance(patient, str)
            or not patient.strip()
        ):
            raise AuditInputError("Baseline eGFR requires unique stay keys and available patient IDs.")
        seen.add(key)
        stay_keys.append(key)
        patients.append(patient)
        admit_days.append(admit_day if type(admit_day) is int and 1 <= admit_day <= _MAX_DAY else None)
        creatinines.append(scr if type(scr) in (int, float) else None)
    if not stay_keys:
        return {}

    age = _age("admit_day", "birth_day")
    egfr = _egfr("baseline_scr", "admission_age", "sex")
    values = connection.execute(
        f"""
        WITH candidates AS (
            SELECT unnest(?::BIGINT[]) AS stay_key, unnest(?::VARCHAR[]) AS patient,
                unnest(?::INTEGER[]) AS admit_day, unnest(?::DOUBLE[]) AS baseline_scr
        ), demo AS (
            SELECT patient, CASE WHEN birth_day BETWEEN 1 AND {_MAX_DAY} THEN birth_day END AS birth_day,
                CASE WHEN upper(trim(sex)) NOT IN ('', 'NI', 'UN') THEN upper(trim(sex)) END AS sex
            FROM rough_demo WHERE patient IN (SELECT patient FROM candidates)
        ), demographics AS (
            SELECT patient, CASE WHEN count(DISTINCT birth_day) = 1 THEN min(birth_day) END AS birth_day,
                CASE WHEN count(DISTINCT sex) = 1 THEN min(sex) END AS sex
            FROM demo GROUP BY patient
        ), ages AS (
            SELECT stay_key, baseline_scr, sex, {age} AS admission_age
            FROM candidates LEFT JOIN demographics USING (patient)
        )
        SELECT stay_key, {egfr} AS baseline_egfr FROM ages
    """,
        [stay_keys, patients, admit_days, creatinines],
    ).fetchall()
    return {key: classify_baseline_egfr(value) for key, value in values}
