from collections import Counter
from datetime import date
import math
from . import ccw_m1_features as m1
from .medication_audit import AuditInputError

BASE_NUMERIC = (
    "age",
    "egfr",
    "days_before_aki",
    "sbp0",
    "k0",
    "scr0",
    "ht",
    "dm",
    "hf",
    "ascvd",
    "dx_opportunity",
    "med0_acei",
    "med0_arb",
    "med0_arni",
    "med0_unknown",
)
BASE_CATEGORICAL = ("sex", "site", "year", "stage")
LAG_NUMERIC = ("sbp1", "k1", "scr1")
MI_TARGET_C0 = ("sbp0", "k0", "scr0")
MI_TARGET_L1 = LAG_NUMERIC


def _require(value, message="Analysis feature inputs do not reconcile; no values logged."):
    if not value:
        raise AuditInputError(message)


def baseline_predictors(records):
    """Select the baseline model for one homogeneous frame or endpoint risk set."""
    records = iter(records)
    first = next(records, {})
    keys = {"eligibility_group", "days_since_rasi_evidence", "cci_no_age", "cci_unassessable"}
    present = keys.intersection(first)
    _require(not present or present == keys)
    expanded_m1 = m1.has_m1(first)
    _require(
        all(keys.intersection(row) == present and m1.has_m1(row) == expanded_m1 for row in records)
    )
    _require(not expanded_m1 or bool(present))
    if present:
        return (
            BASE_NUMERIC
            + ("days_since_rasi_evidence", "cci_no_age", "cci_unassessable")
            + (m1.MEDICATIONS + m1.BASE_CONTINUOUS if expanded_m1 else ()),
            BASE_CATEGORICAL + ("eligibility_group",) + (m1.BASE_CATEGORIES if expanded_m1 else ()),
        )
    return BASE_NUMERIC, BASE_CATEGORICAL


def charlson_model_terms(c0):
    """Use a separate intercept shift for unavailable CCI, keeping documented zero identifiable."""
    # Legacy restricted snapshots have no Charlson module or expanded features.
    from .ccw_charlson import MAX_CCI_NO_AGE

    _require("cci_no_age" in c0)
    score = c0["cci_no_age"]
    _require(score is None or type(score) is int and 0 <= score <= MAX_CCI_NO_AGE)
    return {"cci_no_age": 0 if score is None else score, "cci_unassessable": int(score is None)}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _numeric_value(row, block, name):
    selected = row["selected_numeric_candidates"][block]
    value = selected["candidate_values"][name]
    _require(value is None or _finite(value) and value > 0)
    flags = row[block][f"{name}_{'D0' if block == 'C0' else 'D1'}"]["flags"]
    _require(isinstance(flags, list) and type(selected["without_incompleteness_flags"][name]) is bool)
    incomplete = bool(flags) or not selected["without_incompleteness_flags"][name]
    return None if incomplete else value, bool(incomplete and value is not None)


def _nelson_aalen(rows):
    """Original-person event-first daily H(T), recalculated in each sample."""
    endpoints = {}
    for row in rows:
        person = row["person_observation_by_horizon"]["365"]
        end, event = person["observation_end_day_after_AKI"], person["exact_death_event"]
        _require(
            type(end) is int and 0 <= end <= 365 and type(event) is bool and (not event or end >= 1)
        )
        endpoints[row["person_trial_id"]] = (end, event)
    end_counts = Counter(end for end, _ in endpoints.values())
    event_counts = Counter(end for end, event in endpoints.values() if event)
    hazard, curve, risk = 0.0, {0: 0.0}, len(endpoints) - end_counts[0]
    for day in range(1, 366):
        deaths = event_counts[day]
        _require(deaths <= risk)
        if deaths:
            hazard += deaths / risk
        curve[day] = hazard
        risk -= end_counts[day]
    return {key: curve[end] for key, (end, _) in endpoints.items()}


def _flatten(row, cumulative_hazard):
    c0, roster = row["C0"], row["index_roster"]
    age, egfr, lag = c0["age_D0"], c0["baseline_egfr"], c0["admission_to_AKI_days"]
    _require(
        _finite(age)
        and age >= 18
        and _finite(egfr)
        and egfr > 0
        and type(lag) is int
        and lag >= 0
        and lag == roster["AKI_day"] - roster["admission_day"]
        and c0["recorded_sex"] in {"F", "M"}
        and type(c0["aki_stage"]) is int
        and c0["aki_stage"] in {1, 2, 3}
        and isinstance(c0["index_source"], str)
        and bool(c0["index_source"].strip())
        and c0["index_source"] == roster["source"]
        and type(c0["admission_year"]) is int
        and c0["admission_year"] == date.fromordinal(roster["admission_day"]).year
    )
    dx = c0["diagnosis_documented_preD1"]
    needed = (
        "hypertension",
        "diabetes",
        "heart_failure",
        "ischemic_heart_disease",
        "cerebrovascular_disease",
        "peripheral_arterial_disease",
    )
    _require(
        all(type(dx[k]) is bool for k in needed)
        and type(c0["prior_eligible_diagnosis_record_opportunity"]) is bool
    )
    med = c0["AMED_periods"]["D0"]
    _require(
        isinstance(med["recorded_classes"], list)
        and set(med["recorded_classes"]) <= {"ACEI", "ARB", "ARNI"}
    )
    flat = {
        "age": age,
        "egfr": egfr,
        "days_before_aki": lag,
        "sex": c0["recorded_sex"],
        "site": c0["index_source"],
        "year": c0["admission_year"],
        "stage": c0["aki_stage"],
        "ht": int(dx["hypertension"]),
        "dm": int(dx["diabetes"]),
        "hf": int(dx["heart_failure"]),
        "ascvd": int(any(dx[k] for k in needed[3:])),
        "dx_opportunity": int(c0["prior_eligible_diagnosis_record_opportunity"]),
        **{"med0_" + k.lower(): int(k in med["recorded_classes"]) for k in ("ACEI", "ARB", "ARNI")},
        "med0_unknown": int(
            bool(med["flags"])
            or med["status"]
            in {"no_qualifying_record_unassessable", "no_qualifying_record_no_AMED_witness"}
        ),
    }
    if {"eligibility_group", "days_since_rasi_evidence", "cci_no_age"}.intersection(c0):
        group = c0.get("eligibility_group")
        recency = c0.get("days_since_rasi_evidence")
        _require(
            group in {"prior_only", "both", "inpatient_only"}
            and type(recency) is int
            and recency > 0
            and ((group == "prior_only") == (recency > lag))
        )
        flat.update(
            eligibility_group=group, days_since_rasi_evidence=recency, **charlson_model_terms(c0)
        )
    masked = Counter()
    for block, suffix in (("C0", "0"), ("L1", "1")):
        for source, name in (("BP", "sbp"), ("potassium", "k"), ("SCr", "scr")):
            if block == "L1" and not row["risk_set_memberships"]["actual_D2_decision_candidate"]:
                flat[name + suffix] = None
                continue
            flat[name + suffix], flag = _numeric_value(row, block, source)
            masked[name + suffix] += flag
    if "m1_covariates" in row:
        m1.add_m1(row, flat, lag=row["risk_set_memberships"]["actual_D2_decision_candidate"])
    p = row["person_observation_by_horizon"]["365"]
    state = row["source_A1_recorded_state"]
    _require(
        state
        in {
            "qualifying_D1_record_present",
            "assessable_no_qualifying_D1_record",
            "D1_exposure_unresolved",
            "D1_exposure_unresolved_before_death",
        }
        and type(p["exact_death_event"]) is bool
        and type(p["death_timing_unresolved"]) is bool
    )
    auxiliary = {
        "aux_exact_death_365": int(p["exact_death_event"]),
        "aux_death_timing_uncertain": int(p["death_timing_unresolved"]),
        "aux_nelson_aalen_at_followup": cumulative_hazard,
        "aux_A1_recorded_positive": int(state == "qualifying_D1_record_present"),
        "aux_A1_assessable_negative": int(state == "assessable_no_qualifying_D1_record"),
    }
    if row["risk_set_memberships"]["actual_D2_decision_candidate"]:
        observed = row["O2_history_observed_when_required"]
        first = row["original_source_pair"]["early_rasi"]["first_qualifying_dose_day_after_AKI"]
        _require(
            state == "assessable_no_qualifying_D1_record"
            and type(observed) is bool
            and first in (None, 2)
        )
        auxiliary.update(
            aux_D2_recorded_positive=int(first == 2), aux_D2_history_observed=int(observed)
        )
    return flat, auxiliary, masked
