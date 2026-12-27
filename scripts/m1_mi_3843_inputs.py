from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_analysis_features import MI_TARGET_C0, MI_TARGET_L1
from tte_acei_arb.ccw_m1_features import BASE_CONTINUOUS, LAG_CONTINUOUS

REMOVED = "sbp_min_d1"


def project_groups(d2, c0, lock):
    """Keep the frozen group memberships, categorical contrasts, auxiliaries and row ordering."""
    original_d1 = list(lock["D1_baseline_covariates"])
    original_d2 = list(lock["D2_decision_covariates"])
    require(
        len(set(original_d1)) == len(original_d1) == 38
        and len(set(original_d2)) == len(original_d2) == 44
        and original_d2[:38] == original_d1
        and {"sbp0", "sbp_min_d0"} <= set(original_d1)
        and {"sbp1", REMOVED} <= set(original_d2) - set(original_d1)
    )
    baseline_targets = MI_TARGET_C0 + BASE_CONTINUOUS
    original_targets = baseline_targets + MI_TARGET_L1 + LAG_CONTINUOUS
    require(
        d2["group_name"] == "endpoint_D2_required"
        and c0["group_name"] == "endpoint_C0_only"
        and tuple(d2["targets"]) == original_targets
        and tuple(c0["targets"]) == baseline_targets
        and original_targets.count(REMOVED) == 1
    )
    for group in (d2, c0):
        require(
            len(group["d1_domains"]) == 38
            and set(group["d1_domains"]) == set(original_d1)
            and len(group["d2_domains"]) == 44
            and set(group["d2_domains"]) == set(original_d2)
            and set(group["predictors"]) == set(group["aliases"])
            and {REMOVED}.isdisjoint(group["predictors"])
            and REMOVED not in group["aliases"].values()
            and REMOVED not in group["binary_domains"].values()
        )
    require(
        all("sbp1" not in row and REMOVED not in row for row in c0["inputs"])
        and all({"sbp1", REMOVED} <= row.keys() for row in d2["inputs"])
    )
    revised_targets = tuple(name for name in original_targets if name != REMOVED)
    decision_domains = tuple(name for name in d2["d2_domains"] if name != REMOVED)
    revised_d2 = {
        **d2,
        "d2_domains": decision_domains,
        "targets": revised_targets,
        "inputs": [{k: value for k, value in row.items() if k != REMOVED} for row in d2["inputs"]],
    }
    revised_c0 = {**c0, "d2_domains": tuple(name for name in c0["d2_domains"] if name != REMOVED)}
    manifest = {
        "scope": "mortality_imputation_validation",
        "original_D1_domains": original_d1,
        "original_D2_domains": original_d2,
        "D1_domains": list(original_d1),
        "D2_domains": [name for name in original_d2 if name != REMOVED],
        "original_D2_MI_targets": list(original_targets),
        "D2_MI_targets": list(revised_targets),
        "C0_MI_targets": list(baseline_targets),
        "removed_D2_term": REMOVED,
        "SBP_units": "mm Hg",
        "timing": {"D1": "through_AKI_day_0", "D2": "through_AKI_day_1"},
    }
    return revised_d2, revised_c0, manifest
