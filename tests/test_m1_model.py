from tte_acei_arb import ccw_m1_features as m1


def attach(rows):
    for r in rows:
        k = r["person_trial_id"]
        r["C0"].update(eligibility_group="inpatient_only", days_since_rasi_evidence=1, cci_no_age=k % 8)
        raw = {name: (k + i) % 2 for i, name in enumerate(m1.MEDICATIONS)}
        for lo, b in (("sbp_min_d0", "C0"), ("sbp_min_d1", "L1")):
            avg = r["selected_numeric_candidates"][b]["candidate_values"]["BP"]
            raw[lo] = None if avg is None else avg - k % 6
        raw.update(
            d0_hemoglobin_g_dl=10.0 + k / 10,
            baseline_bmi_kg_m2=25.0 + k % 8,
            d0_sodium=135.0 + k % 7,
            recorded_race=("white", "black", "other", "unavailable")[k % 4],
            poa_dnr="no_matching_code_documented",
            poa_palliative="no_verified_index_diagnosis",
            poa_sepsis="Y_and_N_review" if k % 2 else "Y",
            iv_pressor_d1="route_unknown" if k % 3 else "documented",
            other_oral_med_d1=("documented", "no_documented_candidate", "identity_unknown")[k % 3],
        )
        r["m1_covariates"] = raw
    return rows
