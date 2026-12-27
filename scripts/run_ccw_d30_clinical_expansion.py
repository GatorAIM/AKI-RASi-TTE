from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_d90_strata import CLINICAL_TOPICS, clinical_group

PARTITIONS = {
    "history": ("original_cohort", "inpatient_only"),
    "aki_stage": ("aki_stage_1", "aki_stage_2_3"),
    "hf": CLINICAL_TOPICS["hf"],
    "malignancy": ("malignancy_documented", "malignancy_no_documentation"),
}


def membership(row, topic):
    if topic == "history":
        evidence = row["C0"]["eligibility_group"]
        require(evidence in ("prior_only", "both", "inpatient_only"))
        return "inpatient_only" if evidence == "inpatient_only" else "original_cohort"
    key = clinical_group(row, topic)
    if topic == "aki_stage" and key in ("aki_stage_2", "aki_stage_3"):
        return "aki_stage_2_3"
    if topic == "malignancy" and key != "malignancy_documented":
        return "malignancy_no_documentation"
    return key
