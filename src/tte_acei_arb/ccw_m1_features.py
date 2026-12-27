from math import isfinite
from .medication_audit import AuditInputError

MEDICATIONS = (
    "d0_statin",
    "d0_beta_blocker",
    "d0_ccb",
    "d0_loop_diuretic",
    "d0_ppi",
    "d0_glucose_lowering",
    "d0_nsaid",
)
BASE_CONTINUOUS = ("d0_hemoglobin_g_dl", "baseline_bmi_kg_m2", "sbp_min_d0", "d0_sodium")
BASE_CATEGORIES = ("recorded_race", "poa_sepsis", "poa_dnr", "poa_palliative")
LAG_CONTINUOUS = ("sbp_min_d1",)
LAG_CATEGORIES = ("iv_pressor_d1", "other_oral_med_d1")
FIELDS = (*MEDICATIONS, *BASE_CONTINUOUS, *BASE_CATEGORIES, *LAG_CONTINUOUS, *LAG_CATEGORIES)
FIELD_SET = frozenset(FIELDS)
MORTALITY_3843 = "_m1_mortality_3843"
REMAINING_3843 = "_m1_remaining_3843"
MORTALITY_FIELDS = FIELD_SET - {"sbp_min_d1"}
SBP_PAIRS = {"sbp_min_d0": "sbp0", "sbp_min_d1": "sbp1"}
POA = {
    "N",
    "U",
    "W",
    "Y",
    "Y_and_N_review",
    "exempt",
    "missing_or_other",
    "mixed_non_Y",
    "no_matching_code_documented",
    "no_verified_index_diagnosis",
}
AMED = {
    "documented",
    "no_documented_candidate",
    "route_unknown",
    "identity_unknown",
    "dose_unknown",
    "link_or_record_uncertain",
    "no_verified_amed",
}


def require(condition):
    if not condition:
        raise AuditInputError(
            "Invalid M1 covariate measurements or model schema; no patient values logged."
        )


def add_m1(row, flat, *, lag):
    """Assign only variables whose observation windows precede the applicable decision."""
    raw = row["m1_covariates"]
    require(isinstance(raw, dict) and raw.keys() == FIELD_SET and "cci_no_age" in flat)
    for name in MEDICATIONS:
        require(type(raw[name]) in (int, bool) and raw[name] in (0, 1))
        flat[name] = int(raw[name])
    for name in BASE_CATEGORIES:
        allowed = {"white", "black", "other", "unavailable"} if name == "recorded_race" else POA
        require(raw[name] in allowed)
        flat[name] = raw[name]
    for name in (*BASE_CONTINUOUS, *LAG_CONTINUOUS):
        value = raw[name] if name in BASE_CONTINUOUS or lag else None
        require(value is None or type(value) in (int, float) and isfinite(value) and value > 0)
        flat[name] = value
    for name in LAG_CATEGORIES:
        value = raw[name] if lag else None
        require(not lag or value in AMED)
        if (
            name == "other_oral_med_d1"
            and value is not None
            and value not in ("documented", "no_documented_candidate")
        ):
            value = "unassessable"
        flat[name] = value
    validate_pairs(flat)


def validate_pairs(features):
    for minimum, average in SBP_PAIRS.items():
        lo, avg = features[minimum], features[average]
        require((lo is None) == (avg is None) and (lo is None or 0 < lo <= avg))


def has_m1(features):
    present = FIELD_SET.intersection(features)
    if MORTALITY_3843 in features:
        require(features[MORTALITY_3843] is True and present == MORTALITY_FIELDS)
    else:
        require(not present or present == FIELD_SET)
    return bool(present)


def lag_domain(features):
    from .ccw_analysis_features import LAG_NUMERIC

    if MORTALITY_3843 in features:
        require(has_m1(features))
        return LAG_NUMERIC, LAG_CATEGORIES
    return (LAG_NUMERIC + LAG_CONTINUOUS, LAG_CATEGORIES) if has_m1(features) else (LAG_NUMERIC, ())


def imputation_targets(features, lag):
    from .ccw_analysis_features import MI_TARGET_C0

    base = MI_TARGET_C0 + (BASE_CONTINUOUS if has_m1(features) else ())
    return base + (lag_domain(features)[0] if lag else ())


def lag_mi_contrasts(flat, keys):
    """D1 drug indicators predict numeric imputations only within the relevant D2 risk set."""
    if not keys or not has_m1(flat[next(iter(keys))]):
        return []
    return [
        (f"mi_lag_cat_{i}", name, value)
        for i, (name, value) in enumerate(
            (name, v) for name in LAG_CATEGORIES for v in sorted({flat[k][name] for k in keys})[1:]
        )
    ]


def assert_m1_rows(rows):
    """Fail closed at a production M1 entry point before a source row can take the legacy route."""
    require(
        len(rows) > 0
        and all(
            isinstance(r.get("m1_covariates"), dict) and r["m1_covariates"].keys() == FIELD_SET
            for r in rows
        )
    )


def paired_sbp_metadata(targets):
    """Describe the conditional scale of both SBP summaries in the imputation model."""
    return {
        "pairs": {a: b for a, b in SBP_PAIRS.items() if a in targets},
        "latent_spread": "sqrt(log(mean/minimum))",
        "minimum_reconstruction": "mean*exp(-spread_squared)",
        "observed_pairs_preserved": True,
    }
