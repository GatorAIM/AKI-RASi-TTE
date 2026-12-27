from datetime import date
from test_ccw_hospital_opportunity import D0


def row(key, *, required=True, quarantine=False):
    year = date.fromordinal(D0 - 2).year
    c0 = {
        "age_D0": 40 + key % 20,
        "baseline_egfr": 70.0 + key,
        "admission_to_AKI_days": 2,
        "recorded_sex": "F" if key % 2 else "M",
        "aki_stage": key % 3 + 1,
        "index_source": "private-site-A" if key % 2 else "private-site-B",
        "admission_year": year,
        "diagnosis_documented_preD1": {
            "hypertension": bool(key % 2),
            "diabetes": False,
            "heart_failure": bool(key % 3),
            "ischemic_heart_disease": False,
            "cerebrovascular_disease": bool(key % 4),
            "peripheral_arterial_disease": False,
        },
        "prior_eligible_diagnosis_record_opportunity": bool(key % 2),
        "AMED_periods": {
            "D0": {
                "recorded_classes": ["ACEI"] if key % 2 else [],
                "status": "recorded_target" if key % 2 else "no_qualifying_record_no_AMED_witness",
                "flags": [],
            }
        },
    }
    result = {
        "person_trial_id": key,
        "patient_id": "private-person",
        "quarantined": quarantine,
        "zero_followup_at_D1_start": key == 1,
        "C0": c0,
        "L1": {},
        "index_roster": {"source": c0["index_source"], "admission_day": D0 - 2, "AKI_day": D0},
        "risk_set_memberships": {"actual_D2_decision_candidate": required},
        "source_A1_recorded_state": "assessable_no_qualifying_D1_record"
        if required
        else "qualifying_D1_record_present"
        if key % 2
        else "D1_exposure_unresolved",
        "O2_history_observed_when_required": key % 4 != 0 if required else None,
        "original_source_pair": {
            "early_rasi": {
                "first_qualifying_dose_day_after_AKI": 2 if required and key % 3 == 0 else None
            }
        },
        "selected_numeric_candidates": {},
        "person_observation_by_horizon": {
            "365": {
                "observation_end_day_after_AKI": 0 if key == 1 else 30 + key,
                "exact_death_event": key % 7 == 0,
                "death_timing_unresolved": key % 5 == 0,
            }
        },
    }
    for block, suffix in (("C0", "D0"), ("L1", "D1")):
        values = {"BP": 110.0 + key, "potassium": 3.5 + key / 100, "SCr": 1.0 + key / 100}
        if block == "L1":
            values = {k: v + 0.2 for k, v in values.items()}
        result["selected_numeric_candidates"][block] = {
            "candidate_values": values,
            "without_incompleteness_flags": dict.fromkeys(values, True),
        }
        for name in values:
            result[block][f"{name}_{suffix}"] = {"flags": []}
    return result
