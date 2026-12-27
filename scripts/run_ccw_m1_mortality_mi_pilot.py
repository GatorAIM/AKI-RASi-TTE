from pathlib import Path
from diagnose_ccw_m1_mi import TARGETS, exceptions, failure_path
from m1_mortality_mi_pilot_report import GROUPS, POLICY, PilotReport
from run_ccw_rebuilt_weighted import require
from tte_acei_arb import ccw_secondary_bootstrap as engine
from tte_acei_arb.ccw_analysis_features import baseline_predictors
from tte_acei_arb.ccw_joint_imputation import PILOT_BINARY_PRIOR, PilotRestorationError
from tte_acei_arb.ccw_joint_mi_bootstrap import _mcmc_metrics
from tte_acei_arb.ccw_joint_mi_diagnostics import (
    PARAMETER_FAMILIES,
    STRICT_BULK_ESS_MINIMUM,
    STRICT_RHAT_MAXIMUM,
)
from tte_acei_arb.ccw_m1_features import assert_m1_rows, lag_domain
from tte_acei_arb.ccw_rebuilt_fits import POINT_SEED

ROOT = Path(__file__).resolve().parents[1]


def convergence(metrics):
    public = _mcmc_metrics(metrics)
    rhat, ess = public["maximum_Rhat"], public["minimum_bulk_ESS"]
    public["strict_target_met"] = (
        public["all_monitored_parameters_have_metrics"]
        and rhat is not None
        and rhat <= STRICT_RHAT_MAXIMUM
        and ess is not None
        and ess >= STRICT_BULK_ESS_MINIMUM
    )
    return public


class Validation:
    def __init__(self):
        self.pressure = PilotReport()
        self.result = {
            "analysis": "M1_mortality_joint_MI_pilot_v1",
            "outcome": "mortality",
            "controls": dict(engine.EXPANDED_CONTROLS),
            "first_group_seed": POINT_SEED,
            "prior": PILOT_BINARY_PRIOR,
            "SBP_reporting": POLICY,
            "clinical_review": "pending_investigator_review",
            "weights_or_outcome_risks_fitted": False,
            "patient_values_published": False,
            "risk_sets": self.pressure.groups,
            "MCMC": {},
            "strict_MI_computational_target_met": None,
            "thresholds": {
                "maximum_Rhat": STRICT_RHAT_MAXIMUM,
                "minimum_bulk_ESS": STRICT_BULK_ESS_MINIMUM,
            },
        }

    def observe(self, group, phase, inputs, draws, quality, columns):
        require(group in GROUPS)
        if phase == "failed":
            item = {"status": "imputation_failed", "path": failure_path(quality, ROOT)}
            for exc in exceptions(quality):
                if isinstance(exc, PilotRestorationError) and exc.target in TARGETS:
                    item["restoration"] = {
                        "target": exc.target,
                        "zero_present": exc.zero_present,
                        "nonfinite_present": exc.nonfinite_present,
                    }
            self.result["MCMC"][group] = item
            return
        self.pressure.observe(group, phase, inputs, draws, quality, columns)
        if phase == "after":
            if not quality["model_fitted"]:
                self.result["MCMC"][group] = {
                    "status": "no_missing_targets_or_empty_group",
                    "strict_target_met": None,
                }
                return
            metrics = quality["mcmc_diagnostics"]
            families = metrics["by_family"]
            require(set(families) <= PARAMETER_FAMILIES)
            self.result["MCMC"][group] = {
                "status": "evaluated",
                **convergence(metrics),
                "by_family": {k: convergence(v) for k, v in sorted(families.items())},
            }

    def run(self, rows, definition, lock):
        require(definition["outcome"] == "mortality")
        assert_m1_rows(rows)
        d1, d2 = lock["D1_baseline_covariates"], lock["D2_decision_covariates"]
        require(len(d1) == len(set(d1)) == 38 and len(d2) == len(set(d2)) == 44 and set(d1) < set(d2))
        self.result["D1_covariates"], self.result["D2_covariates"] = len(d1), len(d2)
        definition = {**definition, "horizons": [30, 90]}
        population = engine.prepare_secondary_population(rows, definition)
        if not population["supported"]:
            self.result["status"] = "mortality_population_unsupported"
            return
        controls = engine.EXPANDED_CONTROLS
        draws, diagnostic = engine.impute_secondary_numeric(
            rows,
            definition,
            seed=POINT_SEED,
            **controls,
            mortality_prior_pilot=True,
            pilot_callback=self.observe,
        )
        require(
            diagnostic["mortality_prior_pilot"] == PILOT_BINARY_PRIOR
            and len(draws) == controls["imputations"]
        )
        # The imputer has already reconciled every completed value with the original records.
        del draws
        selected, flat = engine._selected(rows, population)
        del selected
        numeric, categories = baseline_predictors(flat.values())
        lag_num, lag_cat = lag_domain(next(iter(flat.values())))
        require(
            set(numeric + categories) == set(d1)
            and set(numeric + categories + lag_num + lag_cat) == set(d2)
        )
        checks = engine._quality(diagnostic, rows, population, flat, POINT_SEED, controls)
        require(
            set(self.result["MCMC"]) == set(GROUPS)
            and all(
                self.result["MCMC"][g]["strict_target_met"]
                == checks["by_imputation_population"][g]["strict_target_met"]
                for g in GROUPS
            )
        )
        self.result["strict_MI_computational_target_met"] = checks["strict_MI_computational_target_met"]
        self.result["completed_datasets"] = controls["imputations"]
        self.result["status"] = (
            "completed"
            if self.result["strict_MI_computational_target_met"]
            else "convergence_needs_review"
        )
