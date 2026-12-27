import re
from plot_ccw_d90_balance import smd
from run_ccw_rebuilt_weighted import require

ARMS = ("early_rasi", "withhold_rasi")
GROUPS = (
    (
        "Demographics and care setting",
        (
            ("age", "Age"),
            ("sex", "Sex"),
            ("recorded_race", "Recorded race"),
            ("baseline_bmi_kg_m2", "Body mass index"),
            ("site", "Health care site"),
            ("year", "Admission year"),
        ),
    ),
    (
        "Kidney function and AKI onset",
        (
            ("egfr", "Baseline eGFR"),
            ("stage", "AKI stage at onset"),
            ("days_before_aki", "Days from admission to AKI"),
        ),
    ),
    (
        "Day 0 hemodynamics and laboratory values",
        (
            ("sbp0", "Mean systolic blood pressure"),
            ("sbp_min_d0", "Minimum systolic blood pressure"),
            ("scr0", "Maximum serum creatinine"),
            ("k0", "Maximum serum potassium"),
            ("d0_sodium", "Median serum sodium"),
            ("d0_hemoglobin_g_dl", "Median hemoglobin"),
        ),
    ),
    (
        "Comorbidities and documentation",
        (
            ("ht", "Hypertension"),
            ("dm", "Diabetes mellitus"),
            ("hf", "Heart failure"),
            ("ascvd", "Atherosclerotic cardiovascular disease"),
            ("cci_no_age", "Age-free Charlson score, if assessable"),
            ("cci_unassessable", "Charlson score unavailable"),
            ("dx_opportunity", "Prior diagnostic records available"),
        ),
    ),
    (
        "Conditions and care goals at admission",
        (
            ("poa_sepsis", "Sepsis"),
            ("poa_dnr", "Do-not-resuscitate status"),
            ("poa_palliative", "Palliative care"),
        ),
    ),
    (
        "RASi exposure through day 0",
        (
            ("eligibility_group", "Source of pre-AKI RASi evidence"),
            ("days_since_rasi_evidence", "Days since last pre-AKI RASi record"),
            ("med0_acei", "Day 0 ACE inhibitor"),
            ("med0_arb", "Day 0 ARB"),
            ("med0_arni", "Day 0 ARNI"),
            ("med0_unknown", "Day 0 administration history uncertain"),
        ),
    ),
    (
        "Concomitant medications on day 0",
        (
            ("d0_statin", "Statins"),
            ("d0_beta_blocker", "β-Blockers"),
            ("d0_ccb", "Calcium channel blockers"),
            ("d0_loop_diuretic", "Loop diuretics"),
            ("d0_ppi", "Proton pump inhibitors"),
            ("d0_glucose_lowering", "Glucose-lowering agents"),
            ("d0_nsaid", "Nonsteroidal anti-inflammatory drugs"),
        ),
    ),
    (
        "Day 1 history for the day 2 decision",
        (
            ("sbp1", "Mean systolic blood pressure"),
            ("scr1", "Maximum serum creatinine"),
            ("k1", "Maximum serum potassium"),
            ("iv_pressor_d1", "Intravenous vasopressor"),
            ("other_oral_med_d1", "Oral medication other than a RASi"),
        ),
    ),
)
DIAGNOSTIC = (
    "change_in_daily_max_SCr_D1_minus_D0_if_applicable",
    "Change in peak creatinine, day 1 minus day 0",
)
DOMAINS = tuple(item for _, group in GROUPS for item in group)
PATTERNS = {
    "eligibility_group": r"eligibility_group_(prior_only|both|inpatient_only)",
    "year": r"year_[1-9][0-9]{3}",
    "stage": r"stage_[123]",
    "sex": r"sex_[FM]",
    "cci_no_age": "cci_score_if_assessable",
    **{
        key: key + "=[a-zA-Z0-9_]+"
        for key in (
            "recorded_race",
            "poa_sepsis",
            "poa_dnr",
            "poa_palliative",
            "iv_pressor_d1",
            "other_oral_med_d1",
        )
    },
}


def summarize_balance(pooled):
    """Collapse all indicators within each domain. Keep only SMDs from the full D3 risk sets."""
    n, counts, cells = pooled["baseline_people_each_arm"], pooled["D3_at_risk"], pooled["variables"]
    require(
        type(n) is int
        and n > 0
        and set(counts) == set(ARMS)
        and all(type(v) is int and 0 <= v <= n for v in counts.values())
    )
    consumed = set()

    def row(item):
        key, label = item
        if key == "site":
            source = [pooled["site_max_abs_SMD"]]
        else:
            names = [k for k in cells if re.fullmatch(PATTERNS.get(key, key), k)]
            require(names or key in ("iv_pressor_d1", "other_oral_med_d1"))
            consumed.update(names)
            source = [cells[k] for k in names]
        result = {"key": key, "label": label}
        for stage, metric in (("before", "unweighted_abs_SMD"), ("after", "weighted_abs_SMD")):
            estimates = [smd(c[metric]) for c in source]
            result[stage] = max((v[0] for v in estimates if v is not None), default=None)
        return result

    rows = [row(item) for item in DOMAINS]
    diagnostic = row(DIAGNOSTIC)
    require(consumed == set(cells) and len(rows) == 43)
    return {
        "D3_at_risk": dict(counts),
        "baseline_people_each_arm": n,
        "imputed_datasets": 5,
        "patient_values_published": False,
        "rows": rows,
        "diagnostic": diagnostic,
        "summary": "Mean absolute SMD across five imputations. Categorical rows use the largest available "
        "indicator mean. Site uses the mean of the within-imputation maxima.",
        "reference": "Unweighted SD at day 1 entry for baseline data and in the applicable day 2 "
        "decision population for day 1 data. Charlson scores use assessable records.",
        "unavailable": [r["key"] for r in rows if r["before"] is None or r["after"] is None],
    }
