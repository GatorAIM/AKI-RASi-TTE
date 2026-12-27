from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_analysis_features import _numeric_value

RACE_GROUPS = ("race_white", "race_black", "race_other", "race_unavailable")
PARTITIONS = {
    "ascvd": ("ascvd_documented", "ascvd_not_documented"),
    "diabetes": ("diabetes_documented", "diabetes_not_documented"),
    "ckd_dx": ("ckd_dx_documented", "ckd_dx_not_documented"),
    "cci_burden": ("cci_score_0", "cci_score_1_2", "cci_score_ge3", "cci_score_unavailable"),
    "race": RACE_GROUPS,
    "prior_drug_class": (
        "prior_acei_only",
        "prior_arb_only",
        "prior_mixed",
        "prior_arni_only",
        "prior_class_unavailable",
    ),
    "sbp_d0": ("sbp_lt110", "sbp_110_lt140", "sbp_ge140", "sbp_unavailable"),
    "aki_timing": ("community_acquired_AKI", "hospital_acquired_AKI"),
}
COUNT_ONLY = {
    "cci_score_unavailable",
    "race_unavailable",
    "prior_mixed",
    "prior_arni_only",
    "prior_class_unavailable",
    "sbp_unavailable",
}


def prior_class(classes):
    """Exclusive evidence across every qualifying pre-AKI record, not continuous use."""
    if not classes or None in classes:
        return "prior_class_unavailable"
    require(classes <= {"ACEI", "ARB", "ARNI"})
    if len(classes) > 1:
        return "prior_mixed"
    return {"ACEI": "prior_acei_only", "ARB": "prior_arb_only", "ARNI": "prior_arni_only"}[
        next(iter(classes))
    ]


def classify(row, race, ischemic_stroke, drug):
    c0 = row["C0"]
    dx = c0["diagnosis_documented_preD1"]
    require(
        type(ischemic_stroke) is bool
        and all(
            type(dx[k]) is bool
            for k in (
                "ischemic_heart_disease",
                "peripheral_arterial_disease",
                "diabetes",
                "chronic_kidney_disease",
            )
        )
    )
    score = c0["cci_no_age"]
    require(score is None or type(score) is int and score >= 0)
    cci = (
        "cci_score_unavailable"
        if score is None
        else "cci_score_0"
        if score == 0
        else "cci_score_1_2"
        if score <= 2
        else "cci_score_ge3"
    )
    sbp, _ = _numeric_value(row, "C0", "BP")
    bp = (
        "sbp_unavailable"
        if sbp is None
        else "sbp_lt110"
        if sbp < 110
        else "sbp_110_lt140"
        if sbp < 140
        else "sbp_ge140"
    )
    lag = c0["admission_to_AKI_days"]
    require(
        type(lag) is int
        and lag >= 0
        and lag == row["index_roster"]["AKI_day"] - row["index_roster"]["admission_day"]
    )
    require(race in RACE_GROUPS)
    return {
        "ascvd": PARTITIONS["ascvd"][
            0
            if dx["ischemic_heart_disease"] or dx["peripheral_arterial_disease"] or ischemic_stroke
            else 1
        ],
        "diabetes": PARTITIONS["diabetes"][0 if dx["diabetes"] else 1],
        "ckd_dx": PARTITIONS["ckd_dx"][0 if dx["chronic_kidney_disease"] else 1],
        "cci_burden": cci,
        "race": race,
        "prior_drug_class": drug,
        "sbp_d0": bp,
        "aki_timing": "community_acquired_AKI" if lag <= 1 else "hospital_acquired_AKI",
    }


def reconciled_drug_group(row, classes, pre, ward):
    key = row["person_trial_id"]
    group = row["C0"]["eligibility_group"]
    require(
        group in {"prior_only", "inpatient_only", "both"}
        and (key in pre) == (group in {"prior_only", "both"})
        and (key in ward) == (group in {"inpatient_only", "both"})
    )
    stay = row["index_roster"]
    admit, d0 = stay["admission_day"], stay["AKI_day"]
    require(
        (key not in pre or pre[key] < admit)
        and (key not in ward or admit <= ward[key] < d0)
        and d0 - max(source[key] for source in (pre, ward) if key in source)
        == row["C0"]["days_since_rasi_evidence"]
    )
    return prior_class(classes[key])
