from copy import deepcopy
from m1_mortality_3843_fit import D2, C0, M, complete
from m1_mortality_3843_impute import _check_group, _donor_completion, _summary
from m1_mi_3843_d2 import CONTROLS as D2_CONTROLS
from m1_mi_3843_inputs import project_groups
from run_ccw_rebuilt_weighted import require
from tte_acei_arb import ccw_m1_features as m1
from tte_acei_arb.ccw_analysis_features import baseline_predictors
from tte_acei_arb.ccw_joint_imputation import (
    CCWJointImputationError,
    PILOT_BINARY_PRIOR,
    multiple_impute_joint_numeric,
)
from tte_acei_arb.ccw_rebuilt_fits import POINT_SEED
from tte_acei_arb.ccw_secondary_bootstrap import EXPANDED_CONTROLS
from tte_acei_arb.ccw_secondary_bootstrap_review import PROFILES
from tte_acei_arb.ccw_secondary_imputation import _input_frame


def remove_event_weight_means(support):
    """Never publish a subgroup event-weight mean. It can identify a singleton weight."""
    for arm in support["arms"].values():
        for summary in arm["horizons"].values():
            summary.pop("mean_target_event_weight_min_max_across_MI", None)


def schedules(lag):
    """The reviewed control sets, with longer chains only following failed diagnostics."""
    initial = D2_CONTROLS if lag else EXPANDED_CONTROLS
    yield dict(initial)
    for profile in PROFILES:
        controls = {**profile["controls"], "imputations": M}
        if controls["iterations_between"] > initial["iterations_between"]:
            require(all(controls[k] == initial[k] for k in ("imputations", "chains", "site_sd_scale")))
            yield controls


def impute_checked(group, *, seed_offset=0):
    """Return private completed draws and a separate, aggregate-only diagnostic record."""
    rows = group["inputs"]
    lag = group["group_name"] == D2
    require(type(seed_offset) is int and seed_offset >= 0)
    seed = POINT_SEED + int(not lag) + seed_offset
    diag = {
        "status": "needs_review",
        "group": group["group_name"],
        "person_trials": len(rows),
        "model_fitted": False,
        "completed_datasets": 0,
        "strict_target_met": False,
        "MCMC": None,
        "seed": seed,
        "attempts": [],
        "prior": PILOT_BINARY_PRIOR,
        "D0_minimum_method": "conditional_donor",
        "D1_mean_SBP_intercept": "common_across_all_sites" if lag else "not_applicable",
        "patient_values_published": False,
    }
    require(group["group_name"] in (D2, C0))
    if rows:
        _check_group(group)
        require(set(group["binary_domains"]) <= set(group["predictors"]))
    targets = group["targets"]
    if not rows or not any(row[t] is None for row in rows for t in targets):
        return [deepcopy(rows) for _ in range(M)], {
            **diag,
            "strict_target_met": True,
            "completed_datasets": M,
            "status": "completed",
            "observed_values_preserved": True,
            "reason": "no_missing" if rows else "empty_population",
        }
    absent = [t for t in targets if all(r[t] is None for r in rows)]
    if absent:
        return None, {**diag, "status": "no_observed_donors", "targets": list(absent)}
    donors = sum(r["sbp_min_d0"] is not None for r in rows)
    from m1_d0_minimum_donor import NEIGHBORS

    if donors < min(len(rows), NEIGHBORS):
        return None, {**diag, "status": "insufficient_D0_SBP_donors"}
    # Same columns, prior, paired pressure transformation, site structure and seeds as in the primary mortality analysis.
    options = (
        dict(
            review_predictor_names=group["aliases"],
            mortality_d2_43_validation=True,
            pool_d1_mean_sbp_site=True,
        )
        if lag
        else {}
    )
    for controls in schedules(lag):
        require(controls["imputations"] == M)
        diag["controls"] = controls
        try:
            draws, fit = multiple_impute_joint_numeric(
                rows,
                targets,
                group["predictors"],
                cluster_column="site",
                seed=seed,
                m1_measurements=True,
                pilot_binary_predictors=tuple(group["binary_domains"]),
                **options,
                **controls,
            )
        except CCWJointImputationError:
            diag["attempts"].append({"controls": controls, "status": "imputation_failed"})
            return None, {**diag, "status": "imputation_failed"}
        require(
            len(draws) == M
            and fit["model_fitted"] is True
            and fit["seed"] == seed
            and fit["person_trials"] == len(rows)
            and fit["numeric_columns"] == list(targets)
            and fit["mortality_prior_pilot"] == PILOT_BINARY_PRIOR
            and fit["paired_SBP_parameterization"]["pairs"] == {"sbp_min_d0": "sbp0"}
            and all(fit[k] == v for k, v in controls.items())
        )
        if lag:
            pool = fit["site_intercept_pooling"]
            require(
                fit["mortality_d2_43_validation"] is True
                and pool["target"] == "sbp1"
                and pool["scope"] == "all_sites"
                and pool["direct_site_intercept"] == "fixed_zero"
                and pool["residual_covariance"] == "unrestricted"
                and pool["site_random_effect_targets"]
                == [
                    t
                    for t in targets
                    if t != "sbp1" and t not in fit["constant_complete_targets_not_modeled"]
                ]
            )
        else:
            require("site_intercept_pooling" not in fit)
        checks = _summary(fit["mcmc_diagnostics"])
        diag.update(model_fitted=True, MCMC=checks)
        diag["attempts"].append({"controls": controls, "MCMC": checks})
        if checks["strict_target_met"]:
            completed = _donor_completion(group, draws, seed_offset=seed_offset)
            return completed, {
                **diag,
                "status": "completed",
                "strict_target_met": True,
                "completed_datasets": M,
                "observed_values_preserved": True,
            }
    return None, {**diag, "status": "convergence_needs_review"}


def make_groups(rows, definition, lock):
    """Compute fresh auxiliaries and eligibility for this endpoint, including its own D2 population."""
    population, _, flat, _, factory = _input_frame(rows, definition)
    numeric, categories = baseline_predictors(flat.values())
    lag_num, lag_cat = m1.lag_domain(next(iter(flat.values())))
    base = numeric + categories
    full = base + lag_num + lag_cat
    require(
        set(base) == set(lock["D1_baseline_covariates"])
        and set(full) == set(lock["D2_decision_covariates"])
    )
    groups = []
    for lag in (True, False):
        group = factory(lag, mortality_prior_pilot=True, review_parameters=True)
        group.update(d1_domains=base, d2_domains=full)
        groups.append(group)
    d2, c0, _ = project_groups(*groups, lock)
    ids = set(population["actual_D2_ids"])
    require(
        {r["person_trial_id"] for r in d2["inputs"]} == ids
        and {r["person_trial_id"] for r in c0["inputs"]} == set(flat) - ids
        and set(flat) == set(population["eligible_ids"])
    )
    for row in flat.values():
        del row["sbp_min_d1"]
        row[m1.MORTALITY_3843] = True
        row[m1.REMAINING_3843] = True
    lag_num, lag_cat = m1.lag_domain(next(iter(flat.values())))
    require(
        len(base) == 38
        and len(lag_num + lag_cat) == 5
        and all(tuple(group["d2_domains"]) == base + lag_num + lag_cat for group in (d2, c0))
    )
    return flat, {D2: d2, C0: c0}


def complete_endpoint(rows, definition, lock, *, seed_offset=0):
    flat, groups = make_groups(rows, definition, lock)
    draws, diagnostics = {}, {}
    options = {"seed_offset": seed_offset} if seed_offset else {}
    for name, group in groups.items():
        draws[name], diagnostics[name] = impute_checked(group, **options)
        if draws[name] is None:
            return None, diagnostics
        require(diagnostics[name]["strict_target_met"] is True and len(draws[name]) == M)
    return [complete(flat, groups, draws, i) for i in range(M)], diagnostics
