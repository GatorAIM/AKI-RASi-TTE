from collections import Counter
from collections.abc import Mapping
from datetime import date
import duckdb
from .medication_audit import AuditInputError

_MAX_DAY = date.max.toordinal()
_ICD10_START = date(2015, 10, 1).toordinal()
_PCS_2018_START = date(2017, 10, 1).toordinal()
KIDNEY_PROCEDURE_CODES = (
    ("CH", "90935", "krt", "hemodialysis", 1, _MAX_DAY),
    ("CH", "90937", "krt", "hemodialysis", 1, _MAX_DAY),
    ("CH", "90945", "krt", "non_hd_unspecified", 1, _MAX_DAY),
    ("CH", "90947", "krt", "non_hd_unspecified", 1, _MAX_DAY),
    ("CH", "50360", "transplant", "kidney_transplant", 1, _MAX_DAY),
    ("CH", "50365", "transplant", "kidney_transplant", 1, _MAX_DAY),
    ("09", "3995", "krt", "hemodialysis_or_hemofiltration", 1, _ICD10_START - 1),
    ("09", "5498", "krt", "peritoneal_dialysis", 1, _ICD10_START - 1),
    ("09", "5569", "transplant", "kidney_transplant", 1, _ICD10_START - 1),
    ("10", "3E1M39Z", "krt", "peritoneal_dialysis", _ICD10_START, _MAX_DAY),
    ("10", "5A1D00Z", "krt", "filtration_single_legacy", _ICD10_START, _PCS_2018_START - 1),
    ("10", "5A1D60Z", "krt", "filtration_multiple_legacy", _ICD10_START, _PCS_2018_START - 1),
    ("10", "5A1D70Z", "krt", "filtration_under_6h", _PCS_2018_START, _MAX_DAY),
    ("10", "5A1D80Z", "krt", "filtration_6_to_18h", _PCS_2018_START, _MAX_DAY),
    ("10", "5A1D90Z", "krt", "filtration_over_18h", _PCS_2018_START, _MAX_DAY),
    ("10", "0TY00Z0", "transplant", "right_allogeneic", _ICD10_START, _MAX_DAY),
    ("10", "0TY00Z1", "transplant", "right_syngeneic", _ICD10_START, _MAX_DAY),
    ("10", "0TY00Z2", "transplant", "right_zooplastic", _ICD10_START, _MAX_DAY),
    ("10", "0TY10Z0", "transplant", "left_allogeneic", _ICD10_START, _MAX_DAY),
    ("10", "0TY10Z1", "transplant", "left_syngeneic", _ICD10_START, _MAX_DAY),
    ("10", "0TY10Z2", "transplant", "left_zooplastic", _ICD10_START, _MAX_DAY),
)


def _empty_evidence():
    result = {
        name: set()
        for name in (
            "recorded_krt_days",
            "recorded_transplant_days",
            "pre_t0_krt_days",
            "pre_t0_transplant_days",
        )
    }
    result.update(
        {
            name: False
            for name in (
                "pre_t0_index_krt",
                "pre_t0_other_encounter_krt",
                "pre_t0_transplant",
                "undated_krt",
                "undated_transplant",
                "unresolved_krt_link",
                "unresolved_transplant_link",
                "index_krt_outside_stay",
                "index_transplant_outside_stay",
                "krt_code_date_incompatible",
                "transplant_code_date_incompatible",
                "krt_vocabulary_unresolved",
                "transplant_vocabulary_unresolved",
            )
        }
    )
    result["procedure_records"] = []
    return result


def scan_kidney_procedures(connection, cohort, *, followup_days=365):
    """Return ``(by_stay, diagnostics)`` from the saved, read-only ``rough_px``.

    ``cohort`` maps confirmed global patient ID to the seven-element saved index
    tuple (stay key, source, encounter, admission ordinal, discharge ordinal, D0
    ordinal, admission second). Returned day tuples contain absolute ordinals:
    ``recorded_*_days`` cover D1 through the requested horizon; ``pre_t0_*_days``
    retain all available dated history through D0. Missing source/encounter,
    invalid date, wrong vocabulary, code-date incompatibility, and an exact index
    key with a date outside its stay do not enter those tuples. Each remains
    explicit in flags and ``procedure_records``. A valid procedure at another
    encounter/source is patient-linked evidence; that other stay's boundaries
    are not independently verified here. Inpatient ICD code versions depend on
    discharge date. Version checks use the exact index discharge when linked;
    other encounters use the procedure date as an explicitly unverified proxy.

    ``pre_t0_index_krt`` requires a dated procedure during the exact index stay
    by D0. It does not establish that KRT was for this AKI. No evidence is not a
    verified KRT-negative state, and separated records do not establish 90 days
    of continuous maintenance dialysis. Do not publish ``by_stay``: its keys,
    dates, sources, and encounters are private. ``diagnostics`` is aggregate-only.
    """
    if (
        not isinstance(cohort, Mapping)
        or type(followup_days) is not int
        or not 1 <= followup_days <= 365
    ):
        raise AuditInputError(
            "CCW kidney procedures require a valid saved cohort and horizon up to 365 days."
        )
    roster, seen = [], set()
    for patient, stay in cohort.items():
        if not isinstance(stay, (tuple, list)) or len(stay) != 7:
            raise AuditInputError("CCW kidney procedures require valid saved index stays.")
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
            or d0 + followup_days > _MAX_DAY
        ):
            raise AuditInputError("CCW kidney procedures require unique and dated saved index stays.")
        seen.add(key)
        roster.append((patient, key, source, encounter, admit, discharge, d0))
    by_stay = {key: _empty_evidence() for key in sorted(seen)}
    diagnostics = {
        "person_trials": len(seen),
        "followup_days_after_AKI": [1, followup_days],
        "codebook_entries": len(KIDNEY_PROCEDURE_CODES),
        "code_matching": "exact_normalized_PX_and_PX_TYPE",
        "maintenance_dialysis_continuity_validated": False,
        "absence_of_krt_validated": False,
        "index_aki_indication_validated": False,
        "other_encounter_boundaries_validated": False,
        "other_encounter_code_period_validated": False,
        "code_period_reference": "index_discharge_else_procedure_date_proxy",
        "records": {},
        "person_trials_with_flags": {},
    }
    if not roster:
        return by_stay, diagnostics

    try:
        connection.execute(
            """CREATE OR REPLACE TEMP TABLE _ccw_kp_roster AS
            SELECT unnest(?::VARCHAR[]) AS patient, unnest(?::BIGINT[]) AS stay_key,
                unnest(?::VARCHAR[]) AS index_source, unnest(?::VARCHAR[]) AS index_encounter,
                unnest(?::INTEGER[]) AS admit_day, unnest(?::INTEGER[]) AS discharge_day,
                unnest(?::INTEGER[]) AS d0""",
            [*map(list, zip(*roster, strict=True))],
        )
        connection.execute(
            """CREATE OR REPLACE TEMP TABLE _ccw_kp_codes AS
            SELECT unnest(?::VARCHAR[]) AS code_type, unnest(?::VARCHAR[]) AS code,
                unnest(?::VARCHAR[]) AS family, unnest(?::VARCHAR[]) AS modality,
                unnest(?::INTEGER[]) AS first_day, unnest(?::INTEGER[]) AS last_day""",
            [*map(list, zip(*KIDNEY_PROCEDURE_CODES, strict=True))],
        )
        cursor = connection.execute("""SELECT c.stay_key, c.index_source, c.index_encounter,
                c.admit_day, c.discharge_day, c.d0, p.source, p.encounter,
                p.event_day, p.code_type, b.code, b.code_type, b.family, b.modality,
                b.first_day, b.last_day, count(*) AS copies
            FROM rough_px p JOIN _ccw_kp_roster c USING(patient)
            JOIN _ccw_kp_codes b ON p.code = b.code
            GROUP BY ALL
            ORDER BY c.stay_key, p.event_day NULLS LAST, b.family, b.code,
                p.source NULLS LAST, p.encounter NULLS LAST, p.code_type NULLS LAST""")
        counts = Counter()
        while batch := cursor.fetchmany(20_000):
            for (
                key,
                index_source,
                index_encounter,
                admit,
                discharge,
                d0,
                source,
                encounter,
                day,
                code_type,
                code,
                expected_type,
                family,
                modality,
                first_day,
                last_day,
                copies,
            ) in batch:
                counts["target_code_candidate_rows"] += copies
                counts["distinct_target_code_candidate_records"] += 1
                counts["duplicate_target_candidate_rows"] += copies - 1
                state = by_stay[key]
                problems = []
                valid_day = type(day) is int and 1 <= day <= _MAX_DAY
                exact_index = source == index_source and encounter == index_encounter
                code_period_day = discharge if exact_index else day
                if valid_day and day > d0 + followup_days:
                    counts["dated_candidate_records_after_followup"] += 1
                    continue
                if code_type != expected_type:
                    problems.append("vocabulary_unresolved")
                    state[f"{family}_vocabulary_unresolved"] = True
                if not valid_day:
                    problems.append("missing_or_invalid_procedure_date")
                    state[f"undated_{family}"] = True
                elif not first_day <= code_period_day <= last_day:
                    problems.append("code_date_incompatible")
                    state[f"{family}_code_date_incompatible"] = True
                if (
                    not isinstance(source, str)
                    or not source.strip()
                    or not isinstance(encounter, str)
                    or not encounter.strip()
                ):
                    problems.append("source_or_encounter_unresolved")
                    state[f"unresolved_{family}_link"] = True
                if valid_day and exact_index and not admit <= day <= discharge:
                    problems.append("exact_index_date_outside_stay")
                    state[f"index_{family}_outside_stay"] = True
                status = "supported" if not problems else "unresolved"
                state["procedure_records"].append(
                    {
                        "family": family,
                        "modality": modality,
                        "day": day if valid_day else None,
                        "code_type": code_type,
                        "code": code,
                        "source": source,
                        "encounter": encounter,
                        "exact_index": exact_index,
                        "code_period_reference": "index_discharge"
                        if exact_index
                        else "procedure_date_proxy",
                        "status": status,
                        "issues": tuple(problems),
                    }
                )
                counts[f"{family}_{status}_records"] += 1
                counts.update(problems)
                if problems:
                    continue
                period = "recorded" if day > d0 else "pre_t0"
                state[f"{period}_{family}_days"].add(day)
                counts[f"{family}_{period}_records"] += 1
                if not exact_index:
                    counts[f"{family}_supported_other_encounter_records"] += 1
                if day <= d0:
                    if family == "krt":
                        state["pre_t0_index_krt" if exact_index else "pre_t0_other_encounter_krt"] = (
                            True
                        )
                    else:
                        state["pre_t0_transplant"] = True
    except duckdb.Error:
        raise AuditInputError(
            "CCW kidney procedure evidence could not be read from the saved procedure table."
        ) from None

    for state in by_stay.values():
        for name, value in state.items():
            if isinstance(value, set):
                state[name] = tuple(sorted(value))
        state["procedure_records"] = tuple(state["procedure_records"])
    diagnostics["records"] = dict(sorted(counts.items()))
    diagnostics["person_trials_with_flags"] = {
        name: sum(bool(state[name]) for state in by_stay.values())
        for name in _empty_evidence()
        if name != "procedure_records"
    }
    return by_stay, diagnostics
