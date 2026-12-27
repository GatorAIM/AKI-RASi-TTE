from bisect import bisect_right
from math import isfinite
from run_ccw_rebuilt_weighted import require

MEDICATIONS = {
    "d0_statin": "Statins",
    "d0_beta_blocker": "β-Blockers",
    "d0_ccb": "Calcium channel blockers",
    "d0_loop_diuretic": "Loop diuretics",
    "d0_ppi": "Proton pump inhibitors",
    "d0_glucose_lowering": "Glucose-lowering agents",
    "d0_nsaid": "NSAIDs",
}
MED_LEVELS = ("recorded", "not_recorded_assessable", "uncertain", "no_verified_record")
RACE = {
    "race_white": "white",
    "race_black": "black",
    "race_other": "other",
    "race_unavailable": "unavailable",
}
LEVELS = {
    **dict.fromkeys(MEDICATIONS, MED_LEVELS),
    "d0_hemoglobin_g_dl": ("lt10", "10_to_lt12", "ge12", "missing"),
    "baseline_bmi_kg_m2": ("lt18_5", "18_5_to_lt25", "25_to_lt30", "ge30", "missing"),
    "recorded_race": tuple(RACE.values()),
}


def medication_level(history, label):
    """Confirmed administration wins; uncertain identities do not create negatives."""
    if label in history.documented:
        return "recorded"
    if not history.witnessed:
        return "no_verified_record"
    # Drug-class/route ambiguity in a specific known class does not make all
    # seven drugs unknown. A broken identity/date/link can affect any class.
    unassigned_flags = history.flags - {"ambiguous_class_or_route", "insufficient_drug_identity"}
    if label in history.uncertain or unassigned_flags:
        return "uncertain"
    return "not_recorded_assessable"


def measurement_bin(value, cutpoints, levels):
    if value is None:
        return "missing"
    require(type(value) in (float, int) and isfinite(value) and value > 0)
    return levels[bisect_right(cutpoints, value)]


def assemble(keys, histories, extra, races, *, numerical=None):
    require(set(keys) == set(histories) == set(races))
    string_keys = {str(k) for k in keys}
    hgb, bmi = extra["d0_hgb"], extra["baseline_bmi"]
    require(string_keys == set(hgb) == set(bmi))
    result = {}
    for key in keys:
        history = histories[key]
        row = {field: medication_level(history, label) for field, label in MEDICATIONS.items()}
        row["d0_hemoglobin_g_dl"] = measurement_bin(
            hgb[str(key)], (10, 12), LEVELS["d0_hemoglobin_g_dl"]
        )
        row["baseline_bmi_kg_m2"] = measurement_bin(
            bmi[str(key)], (18.5, 25, 30), LEVELS["baseline_bmi_kg_m2"]
        )
        row["recorded_race"] = RACE[races[key]]
        result[key] = row
    if numerical is not None:
        require(not {"d0_hemoglobin_g_dl", "baseline_bmi_kg_m2"}.intersection(numerical))
        numerical.update(
            {
                "d0_hemoglobin_g_dl": {k: hgb[str(k)] for k in keys},
                "baseline_bmi_kg_m2": {k: bmi[str(k)] for k in keys},
            }
        )
    return result
