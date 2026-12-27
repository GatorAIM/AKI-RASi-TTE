from m1_analysis_rrt import CKD_FIELD
from run_ccw_rebuilt_weighted import require
from tte_acei_arb import ccw_m1_features as m1
from tte_acei_arb.ccw_nie_trials import ACTIONS

NUMERIC = set(m1.BASE_CONTINUOUS + m1.LAG_CONTINUOUS)
MISSING = {
    "sbp_min_d0": ("missing", "incomplete"),
    "sbp_min_d1": ("missing", "incomplete"),
    "baseline_bmi_kg_m2": ("missing",),
    "d0_hemoglobin_g_dl": ("missing",),
    "d0_sodium": ("unavailable",),
}


def extract_fields(private, levels, numerical):
    """Use validated measured values, not the audit's bins; keep timing/record uncertainties."""
    fields = set(m1.FIELDS).intersection(levels)
    require(all(f in numerical and numerical[f].keys() == private.keys() for f in fields & NUMERIC))
    result = {}
    for key, item in private.items():
        out = {}
        for f in fields:
            level = item[f]
            require(level in levels[f])
            if f in NUMERIC:
                value = numerical[f][key]
                require(
                    (value is None) == (level in MISSING[f])
                    and (value is None or type(value) in (int, float) and 0 < value < float("inf"))
                )
                out[f] = value
            elif f in m1.MEDICATIONS:
                out[f] = int(level == "recorded")
            else:
                out[f] = level
        result[key] = out
    return result


def attach_features(rows, supplement):
    from tte_acei_arb.ccw_d90_strata import CKD_STRATA

    require(len(rows) == len(supplement))
    daily = {}
    for row, item in zip(rows, supplement, strict=True):
        key = row["person_trial_id"]
        require(
            key == item["person_trial_id"]
            and key not in daily
            and "m1_covariates" not in row
            and set(item["m1_covariates"]) == set(m1.FIELDS)
            and item["D1"] in ACTIONS
            and item["D2"] in ACTIONS
            and item[CKD_FIELD] in CKD_STRATA
            and row.get(CKD_FIELD, item[CKD_FIELD]) == item[CKD_FIELD]
        )
        row[CKD_FIELD] = item[CKD_FIELD]
        row["m1_covariates"] = item["m1_covariates"]
        daily[key] = {1: item["D1"], 2: item["D2"]}
    return daily
