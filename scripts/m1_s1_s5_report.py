import math
import m1_feasibility_report as audit  # noqa: F401 - also used by the sensitivity reporting interface
from m1_feasibility_report import check

ARMS = ("early_rasi", "withhold_rasi")
DAYS = (30, 90)
GROUPS = ("endpoint_D2_required", "endpoint_C0_only")
DOMAIN_KEYS = (
    "age sex recorded_race baseline_bmi_kg_m2 site year egfr stage days_before_aki sbp0 sbp_min_d0 scr0 k0 "
    "d0_sodium d0_hemoglobin_g_dl ht dm hf ascvd cci_no_age cci_unassessable dx_opportunity poa_sepsis poa_dnr "
    "poa_palliative eligibility_group days_since_rasi_evidence med0_acei med0_arb med0_arni med0_unknown d0_statin "
    "d0_beta_blocker d0_ccb d0_loop_diuretic d0_ppi d0_glucose_lowering d0_nsaid sbp1 scr1 k1 iv_pressor_d1 "
    "other_oral_med_d1"
).split()
MIN_ESS, MIN_EVENTS = 100, 10


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def check_mi(diag):
    check(set(diag) == {"status", "attempts", "max_rhat", "min_bulk_ess", "complete", "passed"})
    status, attempts, rh, ess = (diag[k] for k in ("status", "attempts", "max_rhat", "min_bulk_ess"))
    check(
        status
        in (
            "completed",
            "imputation_failed",
            "no_observed_donors",
            "insufficient_D0_SBP_donors",
            "convergence_needs_review",
        )
        and type(attempts) is int
        and 0 <= attempts <= 10
        and type(diag["complete"]) is bool
        and diag["passed"] is (status == "completed")
    )
    check(all(v is None or number(v) and v > 0 for v in (rh, ess)))
    if status in ("completed", "convergence_needs_review"):
        if not attempts:
            check(status == "completed" and rh is None and ess is None and not diag["complete"])
        else:
            passed = (
                diag["complete"] and rh is not None and ess is not None and rh <= 1.01 and ess >= 400
            )
            check(passed == diag["passed"])
