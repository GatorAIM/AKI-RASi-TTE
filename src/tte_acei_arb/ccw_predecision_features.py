from collections import Counter
from copy import deepcopy
from datetime import date
import math
from .ccw_joint_covariate_readiness import _medication_cache, _numeric_cache
from .ccw_medication_covariates import _validate_cohort
from .ccw_numeric_covariates import _distribution
from .medication_audit import AuditInputError
from .table_one_comorbidity_scan import scan_baseline_comorbidities

_CONDITION_FIELDS = ("prior_eligible", "dated_index_preD1", "dated_after_D0", "undated_index")


def _require(condition, message):
    if not condition:
        raise AuditInputError(message)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _diagnoses(connection, cohort, code_sets, *, prior_as_of_d0=False):
    prior, opportunity, prior_quality = scan_baseline_comorbidities(
        connection, cohort, code_sets, include_index=False, as_of_d0=prior_as_of_d0
    )
    coded = [
        (condition, vocabulary, code)
        for condition, entries in code_sets.items()
        for vocabulary, code in entries
    ]
    connection.execute(
        """CREATE OR REPLACE TEMP TABLE _predecision_dx_codes AS
        SELECT unnest(?::VARCHAR[]) AS condition,unnest(?::VARCHAR[]) AS code_type,unnest(?::VARCHAR[]) AS code""",
        [*map(list, zip(*coded, strict=True))],
    )
    # Identical dated-index/undated-index predicates to readiness schema 3.
    rows = connection.execute("""SELECT c.stay_key,b.condition,
        coalesce(bool_or(d.event_day BETWEEN c.index_admit AND c.d0
            AND (d.admit_day IS NULL OR d.admit_day=c.index_admit)),false),
        coalesce(bool_or(d.event_day>c.d0 AND d.event_day<=c.index_discharge),false),
        bool_or(d.event_day IS NULL),
        coalesce(bool_or(d.event_day=c.d0+1 AND d.event_day<=c.index_discharge
            AND (d.admit_day IS NULL OR d.admit_day=c.index_admit)),false),
        coalesce(bool_or(d.event_day>c.d0+1 AND d.event_day<=c.index_discharge),false)
        FROM rough_dx d JOIN _predecision_roster c USING(patient)
        JOIN _predecision_dx_codes b USING(code_type,code)
        WHERE d.source=c.index_source AND d.encounter=c.index_encounter
        GROUP BY c.stay_key,b.condition""").fetchall()
    index = {
        (key, condition): (pre, after, undated, on_d1, after_d1)
        for key, condition, pre, after, undated, on_d1, after_d1 in rows
    }
    result, unions = {}, []
    for stay in cohort.values():
        key = stay[0]
        result[key] = {"prior_eligible_record_opportunity": key in opportunity, "conditions": {}}
        for condition in sorted(code_sets):
            pre, after, undated, on_d1, after_d1 = index.get(
                (key, condition), (False, False, False, False, False)
            )
            result[key]["conditions"][condition] = dict(
                zip(
                    _CONDITION_FIELDS,
                    (condition in prior.get(key, set()), bool(pre), bool(after), bool(undated)),
                    strict=True,
                )
            )
            result[key]["conditions"][condition].update(
                dated_index_D1=bool(on_d1), dated_after_D1=bool(after_d1)
            )
    for condition in sorted(code_sets):
        partition = Counter(dict.fromkeys(("prior_only", "index_preD1_only", "both", "neither"), 0))
        other = Counter(
            dict.fromkeys(
                (
                    "future_only",
                    "missing_date_only",
                    "future_and_missing_date",
                    "neither_future_nor_missing",
                ),
                0,
            )
        )
        for row in result.values():
            item = row["conditions"][condition]
            p, i, a, u = (item[field] for field in _CONDITION_FIELDS)
            partition[
                "both" if p and i else "prior_only" if p else "index_preD1_only" if i else "neither"
            ] += 1
            if not (p or i):
                other[
                    "future_and_missing_date"
                    if a and u
                    else "future_only"
                    if a
                    else "missing_date_only"
                    if u
                    else "neither_future_nor_missing"
                ] += 1
        unions.append(
            {
                "condition": condition,
                "person_trials": len(cohort),
                **partition,
                "any_temporally_supported": len(cohort) - partition["neither"],
                "among_neither_prior_nor_dated_preD1_index": dict(other),
                "dated_preD1_evidence_is_clinically_verified_baseline": False,
            }
        )
    return result, {
        "prior_or_dated_preD1_index_condition_union": unions,
        "prior_date_status_row_counts": prior_quality["diagnosis_rows_by_status"],
    }


def build_predecision_panel(
    cohort, characteristics, stored, bp_cache, potassium_cache, medication_cache
):
    """Retain candidate evidence without choosing an adjustment or imputation model."""
    _validate_cohort(cohort)
    _require(bool(cohort), "A nonempty saved candidate-panel roster is required.")
    keys = {stay[0] for stay in cohort.values()}
    _numeric_cache(bp_cache, cohort, "blood-pressure")
    _numeric_cache(potassium_cache, cohort, "potassium")
    _medication_cache(medication_cache, cohort)
    _require(
        set(characteristics) == keys
        and all(set(stored[name]) == keys for name in ("demographics", "SCr", "diagnoses")),
        "Saved candidate features do not match the original person-trial roster.",
    )
    private, coverage = {}, {"C0": Counter(), "L1": Counter()}
    numeric_patterns = Counter()
    for patient, stay in cohort.items():
        key, source, encounter, admit, discharge, d0, _ = stay
        baseline = deepcopy(characteristics[key])
        _require(
            all(
                _positive(baseline.get(field))
                for field in ("baseline_scr", "baseline_egfr", "aki_scr", "first_inpatient_scr")
            )
            and type(baseline.get("aki_stage")) is int
            and baseline["aki_stage"] in (1, 2, 3),
            "Saved baseline characteristics are incompatible with the original eligible anchors.",
        )
        demo = deepcopy(stored["demographics"][key])
        dx = stored["diagnoses"][key]
        medication = medication_cache["features_by_stay"][str(key)]["features"]
        bp = bp_cache["features_by_person_trial"][str(key)]["days"]
        potassium = potassium_cache["features_by_person_trial"][str(key)]["days"]
        documented = {
            condition: bool(item["prior_eligible"] or item["dated_index_preD1"])
            for condition, item in dx["conditions"].items()
        }
        c0 = {
            **baseline,
            **demo,
            "index_source": source,
            "admission_year": date.fromordinal(admit).year,
            "AKI_year": date.fromordinal(d0).year,
            "admission_to_AKI_days": d0 - admit,
            "BP_D0": deepcopy(bp["D0"]),
            "potassium_D0": deepcopy(potassium["D0"]),
            "SCr_D0": deepcopy(stored["SCr"][key]["D0"]),
            "AMED_periods": {
                name: deepcopy(medication[name])
                for name in ("prior_Aminus30_Aminus1_AMED", "index_preD1", "D0", "Dminus1")
            },
            "diagnosis_documented_preD1": documented,
            "prior_eligible_diagnosis_record_opportunity": dx["prior_eligible_record_opportunity"],
        }
        l1 = {
            "BP_D1": deepcopy(bp["D1"]),
            "potassium_D1": deepcopy(potassium["D1"]),
            "SCr_D1": deepcopy(stored["SCr"][key]["D1"]),
            "AMED_lag_D1": deepcopy(medication["lag_D1"]),
            "diagnosis_documented_on_D1": {
                condition: item["dated_index_D1"] for condition, item in dx["conditions"].items()
            },
        }
        private[str(key)] = {
            "patient_id": patient,
            "person_trial_id": key,
            "index_roster": {
                "source": source,
                "encounter": encounter,
                "admission_day": admit,
                "discharge_day": discharge,
                "AKI_day": d0,
            },
            "C0": c0,
            "L1": l1,
            "review_only": {
                "diagnosis_timing": deepcopy(dx["conditions"]),
                "undated_or_postD0_diagnoses_are_not_C0_covariates": True,
            },
        }
        available = []
        for label, block in (("C0", c0), ("L1", l1)):
            suffix = "D0" if label == "C0" else "D1"
            for name in ("BP", "potassium", "SCr"):
                item = block[f"{name}_{suffix}"]
                coverage[label][f"{name}_any_measurement"] += item["validated_measurement_facts"] > 0
                coverage[label][f"{name}_latest_available"] += item["latest"] is not None
                available.append(item["latest"] is not None)
        numeric_patterns[tuple(available)] += 1
    public = {
        "person_trials": len(keys),
        "coverage": {name: dict(value) for name, value in coverage.items()},
        "numeric_latest_patterns": [
            {
                "C0_BP": p[0],
                "C0_potassium": p[1],
                "C0_SCr": p[2],
                "L1_BP": p[3],
                "L1_potassium": p[4],
                "L1_SCr": p[5],
                "person_trials": n,
            }
            for p, n in sorted(numeric_patterns.items())
        ],
        "all_original_person_trials_retained": True,
        "C0_ends_at": "D0_end",
        "L1_ends_at": "D1_end",
        "L1_is_not_baseline": True,
        "diagnosis_zero_means_not_documented_not_clinically_absent": True,
        "undated_or_postD0_diagnoses_not_automatically_adjusted": True,
        "D1_diagnosis_evidence_is_candidate_not_automatically_adjusted": True,
        "D1_diagnoses_can_be_post_A1": True,
        "AMED_context_flags_not_globally_masked": True,
        "PMED_DMED_class_history_extracted": False,
        "acute_illness_severity_extracted": False,
        "other_comedications_extracted": False,
        "race_ethnicity_not_in_saved_core_features": True,
        "full_conditional_DAG_adjustment_set_observed": False,
        "model_specification_finalized": False,
        "missing_values_imputed": False,
        "complete_case_exclusions_applied": False,
        "enrollment_exposure_and_outcome_definitions_changed": False,
        "weights_fitted": False,
        "outcomes_estimated": False,
        "patient_features_published": False,
    }
    public["baseline_distributions"] = {
        field: _distribution(
            row["C0"][field]
            for row in private.values()
            if type(row["C0"].get(field)) in (int, float) and math.isfinite(row["C0"][field])
        )
        for field in (
            "age_D0",
            "age_admission",
            "baseline_scr",
            "baseline_egfr",
            "aki_scr",
            "first_inpatient_scr",
        )
    }
    public["recorded_sex_counts"] = dict(
        Counter(row["C0"]["recorded_sex"] or "unavailable_or_conflicting" for row in private.values())
    )
    conditions = next(iter(private.values()))["L1"]["diagnosis_documented_on_D1"]
    public["diagnosis_documented_on_D1_counts"] = {
        condition: sum(row["L1"]["diagnosis_documented_on_D1"][condition] for row in private.values())
        for condition in sorted(conditions)
    }
    public["index_source_count"] = len({stay[1] for stay in cohort.values()})
    public["admission_year_counts"] = dict(
        sorted(Counter(row["C0"]["admission_year"] for row in private.values()).items())
    )
    public["SCr_daily_distributions"] = {
        day: {
            feature: _distribution(
                row["C0" if day == "D0" else "L1"][f"SCr_{day}"][feature]
                for row in private.values()
                if row["C0" if day == "D0" else "L1"][f"SCr_{day}"][feature] is not None
            )
            for feature in ("minimum", "mean", "maximum", "latest")
        }
        for day in ("D0", "D1")
    }
    public["SCr_day_quality_person_trials"] = {
        day: dict(
            Counter(
                flag
                for row in private.values()
                for flag in row["C0" if day == "D0" else "L1"][f"SCr_{day}"]["quality_flags"]
            )
        )
        for day in ("D0", "D1")
    }
    public["SCr_daily_incompleteness_person_trials"] = {
        day: dict(
            Counter(
                flag
                for row in private.values()
                for flag in row["C0" if day == "D0" else "L1"][f"SCr_{day}"]["flags"]
            )
        )
        for day in ("D0", "D1")
    }
    public["SCr_latest_status_counts"] = {
        day: dict(
            Counter(
                row["C0" if day == "D0" else "L1"][f"SCr_{day}"]["latest_status"]
                for row in private.values()
            )
        )
        for day in ("D0", "D1")
    }
    public["medication_recorded_status_counts"] = {
        period: dict(Counter(row["C0"]["AMED_periods"][period]["status"] for row in private.values()))
        for period in ("prior_Aminus30_Aminus1_AMED", "index_preD1", "D0", "Dminus1")
    }
    public["medication_recorded_status_counts"]["lag_D1"] = dict(
        Counter(row["L1"]["AMED_lag_D1"]["status"] for row in private.values())
    )
    return private, public
