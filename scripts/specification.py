"""Covariate domains for the two treatment decisions."""

BASELINE = (
    "age",
    "egfr",
    "days_before_aki",
    "sbp0",
    "k0",
    "scr0",
    "ht",
    "dm",
    "hf",
    "ascvd",
    "dx_opportunity",
    "med0_acei",
    "med0_arb",
    "med0_arni",
    "med0_unknown",
    "days_since_rasi_evidence",
    "cci_no_age",
    "cci_unassessable",
    "sex",
    "site",
    "year",
    "stage",
    "eligibility_group",
    "baseline_bmi_kg_m2",
    "d0_beta_blocker",
    "d0_ccb",
    "d0_glucose_lowering",
    "d0_hemoglobin_g_dl",
    "d0_loop_diuretic",
    "d0_nsaid",
    "d0_ppi",
    "d0_sodium",
    "d0_statin",
    "poa_dnr",
    "poa_palliative",
    "poa_sepsis",
    "recorded_race",
    "sbp_min_d0",
)
DAY_2 = BASELINE + ("sbp1", "k1", "scr1", "iv_pressor_d1", "other_oral_med_d1")


def input_domains():
    """Describe the upstream schema. project_groups removes sbp_min_d1 before fitting."""
    return {
        "D1_baseline_covariates": list(BASELINE),
        "D2_decision_covariates": [*DAY_2, "sbp_min_d1"],
    }
