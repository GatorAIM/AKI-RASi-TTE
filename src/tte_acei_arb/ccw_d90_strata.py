from math import isfinite
from .ccw_analysis_features import _numeric_value

CCI = ("cci_zero", "cci_positive", "cci_unassessable")
DIAGNOSES = {"hf": "heart_failure", "diabetes": "diabetes"}
CKD_STRATA = ("baseline_ckd", "no_recorded_ckd_with_normal_history", "baseline_ckd_unassessable")
DX_LEVELS = ("documented", "no_documentation_with_prior_dx", "no_documentation_no_prior_dx")
CLINICAL_TOPICS = {
    "aki_stage": tuple(f"aki_stage_{i}" for i in (1, 2, 3)),
    "baseline_ckd": CKD_STRATA,
    **{name: tuple(f"{name}_{level}" for level in DX_LEVELS) for name in DIAGNOSES},
}
MORTALITY_TOPICS = {
    "age_70": ("age_lt70", "age_ge70"),
    "recorded_sex": ("sex_female", "sex_male"),
    "egfr_45": ("egfr_lt45", "egfr_ge45"),
    "potassium_d0": ("potassium_d0_le_5_5", "potassium_d0_gt_5_5", "potassium_d0_unassessable"),
    "malignancy": tuple(f"malignancy_{level}" for level in DX_LEVELS),
}


def cci_group(score):
    if score is None:
        return "cci_unassessable"
    if type(score) is not int or score < 0:
        raise ValueError("Invalid baseline CCI.")
    return "cci_positive" if score else "cci_zero"


def clinical_group(row, topic):
    if topic == "baseline_ckd":
        stratum = row.get("sensitivity_baseline_ckd_stratum")
        if stratum not in CKD_STRATA:
            raise ValueError("Full frozen kidney history classification required for baseline CKD.")
        return stratum
    c0 = row["C0"]
    if topic == "age_70":
        age = c0["age_D0"]
        if type(age) not in (float, int) or not isfinite(age) or age < 18:
            raise ValueError("Invalid qualifying baseline age.")
        return "age_lt70" if age < 70 else "age_ge70"
    if topic == "recorded_sex":
        sex = c0["recorded_sex"]
        if sex not in ("F", "M"):
            raise ValueError("Incompatible recorded sex in frozen eGFR-eligible population.")
        return "sex_female" if sex == "F" else "sex_male"
    if topic == "egfr_45":
        egfr = c0["baseline_egfr"]
        if type(egfr) not in (float, int) or not isfinite(egfr) or egfr < 30:
            raise ValueError("Invalid qualifying baseline eGFR.")
        return "egfr_lt45" if egfr < 45 else "egfr_ge45"
    if topic == "potassium_d0":
        maximum, _ = _numeric_value(row, "C0", "potassium")
        if maximum is None:
            return "potassium_d0_unassessable"
        return "potassium_d0_gt_5_5" if maximum > 5.5 else "potassium_d0_le_5_5"
    if topic == "aki_stage":
        stage = c0["aki_stage"]
        # The locked D0 panel requires a valid stage for every enrolled person.
        if type(stage) is not int or stage not in (1, 2, 3):
            raise ValueError("Invalid qualifying AKI stage.")
        return f"aki_stage_{stage}"
    condition = "malignancy" if topic == "malignancy" else DIAGNOSES[topic]
    documented = c0["diagnosis_documented_preD1"][condition]
    opportunity = c0["prior_eligible_diagnosis_record_opportunity"]
    if type(documented) is not bool or type(opportunity) is not bool:
        raise ValueError("Incompatible baseline diagnosis evidence.")
    if documented:
        return f"{topic}_documented"
    suffix = "with_prior_dx" if opportunity else "no_prior_dx"
    return f"{topic}_no_documentation_{suffix}"
