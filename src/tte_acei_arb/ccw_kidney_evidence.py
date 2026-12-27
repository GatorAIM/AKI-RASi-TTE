from collections import Counter
from datetime import date
from .ccw_kidney_measurements import scan_ccw_kidney_measurements
from .ccw_kidney_procedures import scan_kidney_procedures
from .ccw_kidney_rules import classify_kidney_measurements
from .medication_audit import AuditInputError

CKD_CODES = {("09", code) for code in ("5851", "5852", "5853", "5854", "5855", "5856", "5859")} | {
    ("10", code)
    for code in ("N181", "N182", "N183", "N1830", "N1831", "N1832", "N184", "N185", "N186", "N189")
}
FAILURE_CODES = {("09", "5855"), ("09", "5856"), ("10", "N185"), ("10", "N186")}


def _diagnoses(connection, cohort, code_sets):
    codes = CKD_CODES if code_sets is None else code_sets.get("chronic_kidney_disease")
    if codes != CKD_CODES:
        raise AuditInputError("Kidney baseline diagnosis codes do not match the audited CKD reference.")
    roster = [(patient, stay[0], stay[1], stay[2], stay[3]) for patient, stay in cohort.items()]
    result = {
        stay[0]: {"prior_ckd": False, "undated_ckd": False, "prior_failure": False}
        for stay in cohort.values()
    }
    counts = Counter()
    if not roster:
        return result, {}
    connection.execute(
        """CREATE OR REPLACE TEMP TABLE _ccw_ke_dx_roster AS
        SELECT unnest(?::VARCHAR[]) AS patient, unnest(?::BIGINT[]) AS stay_key,
            unnest(?::VARCHAR[]) AS index_source, unnest(?::VARCHAR[]) AS index_encounter,
            unnest(?::INTEGER[]) AS index_admit""",
        [*map(list, zip(*roster, strict=True))],
    )
    connection.execute(
        """CREATE OR REPLACE TEMP TABLE _ccw_ke_dx_codes AS
        SELECT unnest(?::VARCHAR[]) AS code_type, unnest(?::VARCHAR[]) AS code""",
        [*map(list, zip(*sorted(codes), strict=True))],
    )
    cursor = connection.execute("""SELECT DISTINCT c.stay_key, c.index_source, c.index_encounter,
        c.index_admit, d.source, d.encounter, d.admit_day, d.event_day, d.code_type, d.code
        FROM rough_dx d JOIN _ccw_ke_dx_roster c USING(patient)
        JOIN _ccw_ke_dx_codes b USING(code_type, code)""")
    while batch := cursor.fetchmany(20000):
        for key, source, encounter, admit, dx_source, dx_encounter, dx_admit, day, kind, code in batch:
            if dx_source == source and dx_encounter == encounter:
                counts["index_diagnoses_not_used_for_baseline"] += 1
            elif dx_admit is not None and dx_admit >= admit:
                # ADMIT_DATE dates the encounter independently of DX_DATE.
                # A known later stay cannot create uncertain preadmission CKD
                # merely because its individual diagnosis date is unavailable.
                counts["known_on_or_after_admission_encounters_not_used"] += 1
            elif day is None or not 1 <= day <= 3652059:
                result[key]["undated_ckd"] = True
                counts["undated_ckd_candidates"] += 1
            elif admit - 365 <= day < admit and (dx_admit is None or dx_admit <= day):
                result[key]["prior_ckd"] = True
                result[key]["prior_failure"] |= (kind, code) in FAILURE_CODES
                counts["preadmission_ckd_diagnoses"] += 1
            else:
                counts["diagnoses_outside_valid_preadmission_window"] += 1
    return result, dict(counts)


def _minimum(*values):
    return min((v for v in values if v is not None), default=None)


def _procedure_unresolved(procedures, d0, horizon, *, baseline_only=False, family=None):
    return any(
        row["status"] != "supported"
        and (family is None or row["family"] == family)
        and (row["day"] is None or row["day"] <= d0 + (0 if baseline_only else horizon))
        for row in procedures["procedure_records"]
    )


def _risk(procedures, rules, d0, *, make=False, stratum=None):
    if make and procedures["pre_t0_index_krt"]:
        return "excluded"
    if not make and rules["baseline_kidney_failure_evidence"]:
        return "excluded"
    if procedures["pre_t0_transplant"]:
        return "excluded" if not make else "unassessable"
    if (
        _procedure_unresolved(procedures, d0, 0, baseline_only=True)
        or procedures["pre_t0_other_encounter_krt"]
    ):
        return "unassessable"
    if stratum and rules["baseline_ckd_stratum"] != stratum:
        return (
            "unassessable"
            if rules["baseline_ckd_stratum"] == "baseline_ckd_unassessable"
            else "excluded"
        )
    return "eligible"


def build_kidney_evidence(
    connection,
    cohort,
    characteristics,
    *,
    code_sets=None,
    followup_end=None,
    model_facts=False,
    individual_short_term_assessment=False,
    include_serial_outcomes=True,
    baseline_ckd_by_stay=None,
):
    """Return private outcome maps and aggregate-only diagnostics for publication.

    The MAKE90 laboratory component is assessed at D90, not backdated to a
    guessed biological onset. Native-kidney labs on/after the first documented
    KRT or transplant are censored because treatment cessation is unavailable.
    Missing procedures are not a confirmed negative, and maintenance dialysis
    lasting 90 days cannot be derived from separated delivery codes.
    """
    if baseline_ckd_by_stay is not None and (
        type(baseline_ckd_by_stay) is not dict or baseline_ckd_by_stay
    ):
        raise AuditInputError("Private baseline stratum output requires an empty mapping.")
    if followup_end is not None and (
        type(followup_end) is not int or not 1 <= followup_end <= date.max.toordinal()
    ):
        raise AuditInputError("Kidney follow-up requires a valid inclusive administrative date.")
    measurements, measure_quality = scan_ccw_kidney_measurements(connection, cohort, characteristics)
    procedures, procedure_quality = scan_kidney_procedures(connection, cohort)
    diagnoses, diagnosis_quality = _diagnoses(connection, cohort, code_sets)
    definitions = (
        ("main_make90", "Documented MAKE90 components", 90, True),
        ("documented_rrt_d90", "Newly recorded RRT procedure by day 90", 90, False),
        ("persistent_dysfunction_d90", "Persistent eGFR reduction at day 90", 90, False),
        (
            "supporting_egfr_low_d30",
            "Latest eGFR below 75% of baseline near day 30 (supporting)",
            30,
            False,
        ),
        (
            "supporting_egfr_low_d90",
            "Latest eGFR below 75% of baseline near day 90 (supporting)",
            90,
            False,
        ),
        ("inpatient_rrt", "Newly recorded index-stay RRT procedure through day 365", 365, False),
    )
    if include_serial_outcomes:
        definitions += (
            (
                "incident_ckd_or_kidney_failure_d365",
                "Incident CKD or supported kidney failure by day 365",
                365,
                False,
            ),
            (
                "ckd_progression_or_kidney_failure_d365",
                "CKD progression or supported kidney failure by day 365",
                365,
                False,
            ),
            (
                "kidney_failure_d365",
                "Laboratory- or transplant-supported kidney failure by day 365",
                365,
                False,
            ),
            ("incident_ckd_d365", "Incident CKD supported by outpatient eGFR", 365, False),
            (
                "egfr_decline_40_d365",
                "Sustained eGFR decline of at least 40% in baseline CKD",
                365,
                False,
            ),
        )
    outcomes = {
        key: {"label": label, "horizon": horizon, "includes_death": death, "by_stay": {}}
        for key, label, horizon, death in definitions
    }
    counts = Counter()
    for patient, stay in cohort.items():
        key, _, _, _, _, d0, _ = stay
        facts, px = measurements[key], procedures[key]
        if followup_end is not None:
            facts = {
                **facts,
                "followup": [point for point in facts["followup"] if d0 + point["day"] <= followup_end],
            }
            px = {
                **px,
                "procedure_records": [
                    row
                    for row in px["procedure_records"]
                    if row["day"] is None or row["day"] <= followup_end
                ],
                "recorded_krt_days": [day for day in px["recorded_krt_days"] if day <= followup_end],
                "recorded_transplant_days": [
                    day for day in px["recorded_transplant_days"] if day <= followup_end
                ],
            }
        unknown_days = [row["day"] for row in px["procedure_records"] if row["status"] != "supported"]
        first_intervention = _minimum(
            *px["pre_t0_krt_days"],
            *px["pre_t0_transplant_days"],
            *px["recorded_krt_days"],
            *px["recorded_transplant_days"],
            *(day for day in unknown_days if day is not None),
        )
        undated_intervention = any(day is None for day in unknown_days)
        native = dict(facts)
        for period in ("history", "followup"):
            native[period] = [
                p
                for p in facts[period]
                if not undated_intervention
                and (first_intervention is None or p["day"] + d0 < first_intervention)
            ]
            counts[f"{period}_points_after_krt_or_transplant_not_used"] += len(facts[period]) - len(
                native[period]
            )
        rules = classify_kidney_measurements(
            native,
            individual_short_term_assessment=individual_short_term_assessment,
            serial_followup=include_serial_outcomes,
            **diagnoses[key],
        )
        for horizon in (30, 90):
            if followup_end is not None and d0 + horizon > followup_end:
                rules[f"day{horizon}_measurement_status"] = "administrative_end_before_fixed_assessment"
                if horizon == 90:
                    rules.update(
                        make90_kidney_positive=False,
                        make90_confirmation_day=None,
                        make90_kidney_status="administrative_end_before_fixed_assessment",
                    )
            elif (
                undated_intervention
                or first_intervention is not None
                and first_intervention <= d0 + horizon
            ):
                rules[f"day{horizon}_measurement_status"] = "krt_or_transplant_before_fixed_assessment"
                if horizon == 90:
                    rules.update(
                        make90_kidney_positive=False,
                        make90_confirmation_day=None,
                        make90_kidney_status="krt_or_transplant_before_fixed_assessment",
                    )
        counts[rules["baseline_ckd_stratum"]] += 1
        if baseline_ckd_by_stay is not None:
            baseline_ckd_by_stay[key] = rules["baseline_ckd_stratum"]
        counts["baseline_kidney_failure_evidence"] += int(rules["baseline_kidney_failure_evidence"])
        for name in ("make90_kidney_status", "day30_measurement_status", "day90_measurement_status"):
            counts[f"{name}/{rules[name]}"] += 1
        for name in ("followup_egfr_days", "outpatient_followup_egfr_days"):
            counts[f"person_trials_with_{name}"] += int(rules[name] > 0)
            counts[f"person_trials_with_at_least_two_{name}"] += int(rules[name] >= 2)

        risk_make = _risk(px, rules, d0, make=True)
        risk_all = _risk(px, rules, d0)
        rrt90 = min((day - d0 for day in px["recorded_krt_days"] if day <= d0 + 90), default=None)
        index_rrt = min(
            (
                row["day"] - d0
                for row in px["procedure_records"]
                if row["family"] == "krt"
                and row["exact_index"]
                and row["status"] == "supported"
                and d0 < row["day"] <= d0 + 365
            ),
            default=None,
        )
        # A normal late result resolves the laboratory component, but it does
        # not certify absence of death or unrecorded RRT in the composite.
        laboratory_assessed = rules["make90_kidney_status"] in (
            "latest_egfr_at_least_75_percent_of_baseline",
            "confirmed_persistent_dysfunction_at_day90",
        )
        events = {
            "main_make90": (
                risk_make,
                _minimum(rrt90, 90 if rules["make90_kidney_positive"] else None),
                False,
            ),
            "documented_rrt_d90": (risk_make, rrt90, False),
            "persistent_dysfunction_d90": (
                risk_make,
                90 if rules["make90_kidney_positive"] else None,
                laboratory_assessed,
            ),
            "inpatient_rrt": (risk_make, index_rrt, False),
        }
        if include_serial_outcomes:
            risk_no_ckd = _risk(px, rules, d0, stratum="no_recorded_ckd_with_normal_history")
            risk_ckd = _risk(px, rules, d0, stratum="baseline_ckd")
            transplant = min((day - d0 for day in px["recorded_transplant_days"]), default=None)
            failure = _minimum(rules["kidney_failure_confirmation_day"], transplant)
            incident, decline = (
                rules["incident_ckd_confirmation_day"],
                rules["egfr_decline_40_confirmation_day"],
            )
            events.update(
                {
                    "incident_ckd_or_kidney_failure_d365": (
                        risk_no_ckd,
                        _minimum(incident, failure),
                        False,
                    ),
                    "ckd_progression_or_kidney_failure_d365": (
                        risk_ckd,
                        _minimum(decline, failure),
                        False,
                    ),
                    "kidney_failure_d365": (risk_all, failure, False),
                    "incident_ckd_d365": (risk_no_ckd, incident, False),
                    "egfr_decline_40_d365": (risk_ckd, decline, False),
                }
            )
        for horizon in (30, 90):
            state = rules[f"day{horizon}_measurement_status"]
            events[f"supporting_egfr_low_d{horizon}"] = (
                risk_all,
                horizon if state == "latest_egfr_below_75_percent_of_baseline" else None,
                state
                in (
                    "latest_egfr_below_75_percent_of_baseline",
                    "latest_egfr_at_least_75_percent_of_baseline",
                ),
            )
        for name, (risk, event, assessed) in events.items():
            if (
                individual_short_term_assessment
                and name
                in ("persistent_dysfunction_d90", "supporting_egfr_low_d30", "supporting_egfr_low_d90")
                and (px["pre_t0_krt_days"] or px["pre_t0_transplant_days"])
            ):
                risk = "excluded"
            outcomes[name]["by_stay"][key] = {
                "risk_set": risk,
                "event_day": event,
                "assessment_complete": bool(assessed),
            }
        if model_facts:
            # These fields are private source evidence used to distinguish missing assessments
            # from termination of the native-kidney pathway. They do not change the phenotype.
            for name in (
                "main_make90",
                "persistent_dysfunction_d90",
                "supporting_egfr_low_d30",
                "supporting_egfr_low_d90",
            ):
                item = outcomes[name]["by_stay"][key]
                h = outcomes[name]["horizon"]
                native_days = [
                    d - d0
                    for d in (*px["recorded_krt_days"], *px["recorded_transplant_days"])
                    if d0 < d <= d0 + h
                ]
                item["confirmed_native_intervention_day"] = min(native_days, default=None)
                item["physiologic_assessment_status"] = (
                    rules["make90_kidney_status"]
                    if name in ("main_make90", "persistent_dysfunction_d90")
                    else rules[f"day{h}_measurement_status"]
                )
                item["lab_assessment_complete"] = (
                    laboratory_assessed if name == "main_make90" else item["assessment_complete"]
                )
                item["lab_assessment_positive"] = (
                    rules["make90_kidney_positive"] if name == "main_make90" else item["event_day"] == h
                )
                item["recorded_rrt_day"] = rrt90 if name == "main_make90" else None
                item["baseline_native_intervention"] = bool(
                    px["pre_t0_krt_days"] or px["pre_t0_transplant_days"]
                )
            if include_serial_outcomes:
                outpatient_days = sorted(
                    {p["day"] for p in native["followup"] if p["outpatient"] and p["egfr"] is not None}
                )
                for name in (
                    "incident_ckd_or_kidney_failure_d365",
                    "ckd_progression_or_kidney_failure_d365",
                    "kidney_failure_d365",
                    "incident_ckd_d365",
                    "egfr_decline_40_d365",
                ):
                    outcomes[name]["by_stay"][key]["outpatient_monitoring_days"] = outpatient_days
        counts["person_trials_with_unresolved_followup_procedure_candidates"] += int(
            _procedure_unresolved(px, d0, 365)
        )
    diagnostics = {
        "measurements": measure_quality,
        "procedures": procedure_quality,
        "diagnoses": diagnosis_quality,
        "ascertainment_counts": dict(sorted(counts.items())),
        "baseline_reference": "saved_enrollment_baseline_SCr_and_eGFR",
        "baseline_diagnosis_timing_version": 2,
        "baseline_diagnosis_encounter_timing": "known_on_or_after_admission_encounters_excluded_before_missing_DX_DATE_review",
        "baseline_ckd_history": "admission_minus_365_to_minus_1; prior_exact_CKD_diagnosis_or_two_eGFR_below_60_at_least_90_days_apart; any_prior_setting",
        "normal_history": "two_prior_eGFR_at_least_60_at_least_90_days_apart_with_no_observed_low_history",
        "native_measurement_policy": "exclude_on_or_after_first_recorded_or_unresolved_candidate_KRT_or_transplant; undated_candidate_blocks_native_assessment; cessation_unavailable",
        "make90_final_state": "low_eGFR_episode_spanning_at_least_28_days_with_confirmation_D76_D90; intermediate_lows_allowed; recovery_restarts_episode; later_recovery_by_D90_cancels_laboratory_component",
        "make90_laboratory_assessment_day": 90,
        "maintenance_dialysis_90_day_pathway_evaluated": False,
        "absence_of_krt_validated": False,
        "complete_kidney_event_capture_validated": False,
        "chronicity_policy": "outpatient_confirming_pair_with_no_observed_intervening_recovery",
    }
    if individual_short_term_assessment:
        diagnostics.update(
            fixed_eGFR_windows_inclusive={"day30": [16, 30], "day90": [61, 90]},
            fixed_eGFR_value="latest_observed_date;latest_unambiguous_time_else_daily_median",
            make90_final_state="daily_eGFR_below_75_percent;28_days_apart;confirmation_D61_D90;"
            "later_daily_recovery_by_D90_cancels_laboratory_component",
        )
    return outcomes, diagnostics
