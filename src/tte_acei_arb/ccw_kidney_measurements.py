from collections import Counter, defaultdict
from collections.abc import Mapping
from datetime import date
from math import isfinite
from .medication_audit import AuditInputError
from .rough_renal import _age, _egfr

_MAX_DAY = date.max.toordinal()
_FOLLOWUP_END = 365


def _positive(value):
    return value if type(value) in (int, float) and isfinite(value) and value > 0 else None


def scan_ccw_kidney_measurements(connection, cohort, characteristics):
    """Return private stay-keyed points plus aggregate extraction diagnostics.

    Point days are offsets from D0. History includes admission minus 365 through
    minus 1, and follow-up includes D1 through D365. Exact diagnosis encounter
    context establishes outpatient status only when every dated encounter row
    agrees on an AV/OA type and its admission date equals the specimen date.
    Missing outpatient evidence remains a separate context. Native-kidney
    dialysis and transplant restrictions are applied by the caller.
    """
    if not isinstance(cohort, Mapping) or not isinstance(characteristics, Mapping):
        raise AuditInputError(
            "CCW kidney measurements require a reconciled cohort and baseline mapping."
        )
    roster = []
    seen = set()
    for patient, stay in cohort.items():
        if not isinstance(stay, (tuple, list)) or len(stay) != 7:
            raise AuditInputError("CCW kidney measurements require valid saved index stays.")
        key, source, encounter, admit, discharge, d0, _ = stay
        if (
            type(key) is not int
            or not 1 <= key <= 2**63 - 1
            or key in seen
            or not isinstance(patient, str)
            or not patient.strip()
            or not isinstance(source, str)
            or not source.strip()
            or not isinstance(encounter, str)
            or not encounter.strip()
            or any(type(day) is not int for day in (admit, discharge, d0))
            or not 1 <= admit <= d0 < discharge <= _MAX_DAY
            or d0 + _FOLLOWUP_END > _MAX_DAY
        ):
            raise AuditInputError("CCW kidney measurements require unique and dated saved index stays.")
        seen.add(key)
        roster.append((patient, key, source, encounter, admit, discharge, d0))
    if set(characteristics) != seen or any(
        not isinstance(v, Mapping) for v in characteristics.values()
    ):
        raise AuditInputError("CCW kidney baseline characteristics do not match the saved cohort.")
    by_stay = {
        key: {
            "history": [],
            "followup": [],
            "baseline_scr": _positive(characteristics[key].get("baseline_scr")),
            "baseline_egfr": _positive(characteristics[key].get("baseline_egfr")),
        }
        for key in seen
    }
    diagnostics = {
        "person_trials": len(seen),
        "history_admission_days": [-365, -1],
        "followup_days_after_AKI": [1, 365],
        "egfr_equation": "2021_CKD_EPI_creatinine_race_free",
        "native_kidney_procedure_exclusions_applied": False,
    }
    if not roster:
        diagnostics["points"] = {}
        return by_stay, diagnostics

    connection.execute(
        """CREATE OR REPLACE TEMP TABLE _ccw_km_roster AS
        SELECT unnest(?::VARCHAR[]) AS patient, unnest(?::BIGINT[]) AS stay_key,
            unnest(?::VARCHAR[]) AS index_source, unnest(?::VARCHAR[]) AS index_encounter,
            unnest(?::INTEGER[]) AS admit_day, unnest(?::INTEGER[]) AS discharge_day,
            unnest(?::INTEGER[]) AS d0
        """,
        [*map(list, zip(*roster, strict=True))],
    )
    connection.execute("""CREATE OR REPLACE TEMP TABLE _ccw_km_records AS
        SELECT DISTINCT c.stay_key, c.patient, c.index_source, c.index_encounter,
            c.admit_day, c.discharge_day, c.d0, s.source, s.encounter, s.day, s.second,
            s.value, s.loinc, nullif(trim(s.record_key), '') AS record_key
        FROM rough_scr s JOIN _ccw_km_roster c USING(patient)""")
    connection.execute("""CREATE OR REPLACE TEMP TABLE _ccw_km_valid AS
        WITH identities AS (
            SELECT patient, source, record_key,
                count(DISTINCT ROW(encounter, day, second, value, loinc)) AS variants
            FROM _ccw_km_records WHERE record_key IS NOT NULL GROUP BY patient, source, record_key
        )
        SELECT r.*, coalesce(i.variants > 1, false) AS record_conflict,
            CASE WHEN r.day BETWEEN r.admit_day - 365 AND r.admit_day - 1 THEN 'history'
                 WHEN r.day BETWEEN r.d0 + 1 AND r.d0 + 365 THEN 'followup' END AS period,
            coalesce(r.day BETWEEN 1 AND 3652059 AND r.value BETWEEN 0.1 AND 30 AND isfinite(r.value)
                AND r.loinc IN ('2160-0', '14682-9'), false) AS valid_scr
        FROM _ccw_km_records r LEFT JOIN identities i ON r.patient = i.patient
            AND r.source IS NOT DISTINCT FROM i.source AND r.record_key = i.record_key""")
    diagnostics["records"] = dict(
        zip(
            (
                "distinct_selected_patient_records",
                "conflicting_record_identity_rows",
                "invalid_normalized_scr_rows",
                "outside_measurement_windows_rows",
                "missing_or_invalid_clock_rows",
            ),
            connection.execute("""
        SELECT count(*), count(*) FILTER (WHERE record_conflict), count(*) FILTER (WHERE NOT valid_scr),
            count(*) FILTER (WHERE period IS NULL),
            count(*) FILTER (WHERE valid_scr AND period IS NOT NULL AND NOT record_conflict
                AND (second IS NULL OR second NOT BETWEEN 0 AND 86399))
        FROM _ccw_km_valid""").fetchone(),
            strict=True,
        )
    )
    connection.execute("""CREATE OR REPLACE TEMP TABLE _ccw_km_context AS
        WITH keys AS (
            SELECT DISTINCT patient, source, encounter FROM _ccw_km_valid
            WHERE valid_scr AND period IS NOT NULL AND NOT record_conflict
                AND source IS NOT NULL AND trim(source) <> ''
                AND encounter IS NOT NULL AND trim(encounter) <> ''
        )
        SELECT d.patient, d.source, d.encounter,
            CASE WHEN count(DISTINCT d.enc_type) = 1 AND count(d.enc_type) = count(*)
                 THEN min(d.enc_type) END AS enc_type,
            CASE WHEN count(DISTINCT d.admit_day) = 1 AND count(d.admit_day) = count(*)
                 THEN min(d.admit_day) END AS encounter_day
        FROM rough_dx d JOIN keys USING(patient, source, encounter)
        GROUP BY d.patient, d.source, d.encounter""")
    # Demographic reconciliation mirrors the formal eGFR eligibility screen.
    age = _age("day", "birth_day")
    egfr = _egfr("value", "measurement_age", "sex")
    connection.execute(f"""CREATE OR REPLACE TEMP TABLE _ccw_km_points AS
        WITH raw_demo AS (
            SELECT d.patient, CASE WHEN birth_day BETWEEN 1 AND {_MAX_DAY} THEN birth_day END AS birth_day,
                CASE WHEN upper(trim(sex)) NOT IN ('', 'NI', 'UN') THEN upper(trim(sex)) END AS sex
            FROM rough_demo d JOIN _ccw_km_roster c USING(patient)
        ), demographics AS (
            SELECT patient, CASE WHEN count(DISTINCT birth_day) = 1 THEN min(birth_day) END AS birth_day,
                CASE WHEN count(DISTINCT sex) = 1 THEN min(sex) END AS sex
            FROM raw_demo GROUP BY patient
        ), records AS (
            SELECT r.stay_key, r.patient, r.d0, r.day, r.period, r.value,
                CASE WHEN r.second BETWEEN 0 AND 86399 THEN r.second END AS second,
                CASE WHEN r.source = r.index_source AND r.encounter = r.index_encounter THEN 'other'
                     WHEN d.enc_type IN ('AV','OA') AND d.encounter_day = r.day THEN 'outpatient'
                     WHEN d.enc_type IN ('AH','ED','EI','HH','IC','IP','IS','NH','OS','RH','TH')
                          AND d.encounter_day IS NOT NULL THEN 'other'
                     ELSE 'unresolved' END AS context
            FROM _ccw_km_valid r LEFT JOIN _ccw_km_context d USING(patient, source, encounter)
            WHERE r.valid_scr AND r.period IS NOT NULL AND NOT r.record_conflict
        ), points AS (
            SELECT stay_key, patient, d0, day, second, period, value,
                CASE WHEN count(DISTINCT context) = 1 THEN min(context) ELSE 'mixed' END AS context
            FROM records GROUP BY stay_key, patient, d0, day, second, period, value
        ), ages AS (
            SELECT p.*, d.birth_day, d.sex, {age} AS measurement_age
            FROM points p LEFT JOIN demographics d USING(patient)
        ), filtration AS (
            SELECT *, {egfr} AS raw_egfr FROM ages
        )
        SELECT * EXCLUDE(raw_egfr), CASE WHEN isfinite(raw_egfr) AND raw_egfr > 0 THEN raw_egfr END AS egfr
        FROM filtration""")
    counts, same_day = Counter(), defaultdict(list)
    cursor = connection.execute("""SELECT stay_key, period, day - d0, second, value, egfr, context
        FROM _ccw_km_points ORDER BY stay_key, day, second NULLS LAST, value""")
    while batch := cursor.fetchmany(20_000):
        for key, period, day, second, scr, filtration, context in batch:
            point = {
                "day": day,
                "second": second,
                "scr": scr,
                "egfr": filtration,
                "outpatient": context == "outpatient",
                "context": context,
                "within_day_order_unresolved": False,
            }
            by_stay[key][period].append(point)
            same_day[key, period, day].append(point)
            counts[f"{period}_points"] += 1
            counts[f"{period}_{context}_points"] += 1
            if filtration is None:
                counts[f"{period}_egfr_unavailable_points"] += 1
    for points in same_day.values():
        values = {p["scr"] for p in points}
        clocks = [p["second"] for p in points]
        if len(values) > 1 and (None in clocks or len(clocks) != len(set(clocks))):
            counts["days_with_unresolved_within_day_order"] += 1
            for point in points:
                point["within_day_order_unresolved"] = True
    for period in ("history", "followup"):
        counts[f"person_trials_with_{period}_scr"] = sum(bool(row[period]) for row in by_stay.values())
        counts[f"person_trials_with_{period}_outpatient_egfr"] = sum(
            any(p["outpatient"] and p["egfr"] is not None for p in row[period])
            for row in by_stay.values()
        )
    diagnostics["points"] = dict(counts)
    return by_stay, diagnostics
