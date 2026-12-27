from collections import Counter
import csv
from . import prior_medication_inputs as medications
from .enrollment_strategy import _reliable_second
from .history_eda import _open_rows
from .medication_audit import clean, missing

_DOSE_FIELDS = (
    "ID",
    "MASKED_SOURCE",
    "ENCOUNTERID",
    "MEDADMINID",
    "MEDADMIN_START_DATE",
    "MEDADMIN_START_TIME",
    "RAW_MEDADMIN_MED_NAME",
    "MEDADMIN_TYPE",
    "MEDADMIN_CODE",
)


def _signature(row, pos):
    """Same normalized dose identity fields as the clinical AMED history covariates."""
    return (
        clean(row[pos["ENCOUNTERID"]]),
        medications._day(row[pos["MEDADMIN_START_DATE"]])[0],
        _reliable_second(row[pos["MEDADMIN_START_TIME"]]),
        clean(row[pos["RAW_MEDADMIN_MED_NAME"]]).casefold(),
        clean(row[pos["MEDADMIN_TYPE"]]).upper(),
        clean(row[pos["MEDADMIN_CODE"]]),
    )


def _candidate_observer(header, maps, candidates, pressors):
    pos = {field: header.index(field) for field in _DOSE_FIELDS}
    pressors.bind(header)
    counts = Counter()

    def identify(codes, counters):
        return medications._amed_codes(codes, counters, maps["RX"], maps["ND"])

    def observe(stay, row):
        key, source, encounter, admit, discharge, aki, admit_second = stay
        day, _ = medications._day(row[pos["MEDADMIN_START_DATE"]])
        if day == aki:
            pressors.observe(stay, row, day)
        if day is None or not admit <= day < aki or day > discharge:
            return
        if (clean(row[pos["MASKED_SOURCE"]]), clean(row[pos["ENCOUNTERID"]])) != (source, encounter):
            return
        if day == admit and medications._admission_minute_exclusion(
            row[pos["MEDADMIN_START_TIME"]], admit_second
        ):
            return
        record_id = clean(row[pos["MEDADMINID"]])
        if missing(record_id) or medications._unreadable(record_id):
            return
        name = row[pos["RAW_MEDADMIN_MED_NAME"]]
        codes = row[pos["MEDADMIN_TYPE"]], row[pos["MEDADMIN_CODE"]]
        if any(medications._unreadable(value) for value in (name, *codes)):
            return
        _, evidence = medications._screen_identity(name, codes, counts, identify)
        if evidence in {"code_only", "code_and_name_agree"}:
            # One person has one index stay and one index source. An identity
            # is tentative until *all* of its source versions are checked.
            candidates.setdefault((key, record_id), _signature(row, pos))

    return observe


def _validated_dose_days(cfg, path, cohort, candidates, expected_rows, progress, *, on_confirmed=None):
    """Check candidate IDs even where a conflicting version is outside the date/encounter window."""
    if not candidates:
        return {}
    candidate_keys = {key for key, _ in candidates}
    by_patient = {person: (s[0], s[1]) for person, s in cohort.items() if s[0] in candidate_keys}
    confirmed, conflicting = set(), set()
    settings = cfg.medication_inputs
    rows = _open_rows(
        path,
        _DOSE_FIELDS,
        settings.get("delimiter", ","),
        settings.get("encoding", "utf-8-sig"),
        "surrogateescape",
    )
    previous_limit = csv.field_size_limit(10 * 1024 * 1024)
    n = 0
    try:
        header = next(rows)
        pos = {field: header.index(field) for field in _DOSE_FIELDS}
        person_i, source_i, id_i = (pos[field] for field in ("ID", "MASKED_SOURCE", "MEDADMINID"))
        for n, row in enumerate(rows, 1):
            if progress and n % medications._PROGRESS_INTERVAL == 0:
                progress("administration identity", {"rows_read": n})
            person = by_patient.get(row[person_i].strip())
            if person is None or row[source_i].strip() != person[1]:
                continue
            ident = (person[0], row[id_i].strip())
            candidate = candidates.get(ident)
            if candidate is None:
                continue
            if _signature(row, pos) == candidate:
                confirmed.add(ident)
            else:
                conflicting.add(ident)
    finally:
        rows.close()
        csv.field_size_limit(previous_limit)
    if n != expected_rows or confirmed != candidates.keys():
        raise ValueError("AMED candidate identity replay does not reconcile.")
    last = {}
    for key, record_id in confirmed - conflicting:
        signature = candidates[key, record_id]
        if on_confirmed is not None:
            on_confirmed(key, signature)
        day = signature[1]
        last[key] = max(day, last.get(key, day))
    return last


def _preadmission_dates(db):
    """Actual dates of qualifying evidence; prescription and dispensing dates do not establish ingestion."""
    records = db.execute("""
        SELECT stay_key, max(record_day), max(record_day) FILTER (WHERE evidence_source = 'amed')
        FROM preadmission_coverage_intervals WHERE in_window GROUP BY stay_key
    """).fetchall()
    pre_last = {key: day for key, day, _ in records}
    original = {
        key
        for (key,) in db.execute(
            "SELECT stay_key FROM preadmission_coverage_by_stay WHERE preadmission_eligible"
        ).fetchall()
    }
    if pre_last.keys() != original or any(day is None for day in pre_last.values()):
        raise ValueError("Eligibility and qualifying preadmission record dates do not reconcile.")
    pre_admin_last = {key: dose for key, _, dose in records if dose is not None}
    return pre_last, pre_admin_last


def eligibility_sets(preadmission, inpatient, blood_pressure_status, iv_pressors):
    """Combine prior exposure pathways and apply the two hemodynamic exclusions.

    Inputs are sets of index stay keys and the day 0 pressure classification by key.
    The pressure classification covers the union of the two exposure pathways.
    """
    combined = set(preadmission) | set(inpatient)
    if combined != set(blood_pressure_status):
        raise ValueError("Day 0 blood pressure classifications must cover the exposure union.")
    low = {
        key
        for key, classification in blood_pressure_status.items()
        if classification == "exclusion_evidence"
    }
    after_sbp = combined - low
    return {"medication": combined, "after_sbp": after_sbp, "final": after_sbp - set(iv_pressors)}
