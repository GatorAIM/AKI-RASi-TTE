from math import isfinite
from diagnose_ccw_m1_mi import failure_path
from m1_d0_minimum_donor import MEAN, MINIMUM, donor_minima, donor_seed
import m1_mi_3843_d2 as d2
import m1_mi_c0_holdout as c0
from run_ccw_m1_mortality_mi_pilot import ROOT, convergence
from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_analysis_features import MI_TARGET_C0, MI_TARGET_L1
from tte_acei_arb.ccw_m1_features import BASE_CONTINUOUS, LAG_CATEGORIES
from tte_acei_arb.ccw_joint_imputation import (
    CCWJointImputationError,
    PILOT_BINARY_PRIOR,
    multiple_impute_joint_numeric,
)
from tte_acei_arb.ccw_joint_mi_diagnostics import PARAMETER_FAMILIES
from tte_acei_arb.ccw_rebuilt_fits import POINT_SEED


def _check_group(group):
    early, late = group["d1_domains"], group["d2_domains"]
    targets, predictors = group["targets"], group["predictors"]
    expect = d2.TARGETS if group["group_name"] == d2.GROUP else MI_TARGET_C0 + BASE_CONTINUOUS
    require(
        group["group_name"] in (d2.GROUP, c0.GROUP)
        and tuple(targets) == expect
        and len(early) == len(set(early)) == 38
        and len(late) == len(set(late)) == 43
        and set(late) - set(early) == {*MI_TARGET_L1, *LAG_CATEGORIES}
        and {MEAN, MINIMUM} <= set(early)
        and d2.OMITTED not in late
        and set(predictors) == set(group["aliases"])
        and set(targets).isdisjoint(predictors)
        and d2.OMITTED not in group["aliases"].values()
        and d2.OMITTED not in predictors
    )
    expected_fields = {"person_trial_id", "site", *targets, *predictors}
    rows = group["inputs"]
    require(
        bool(rows)
        and len({row["person_trial_id"] for row in rows}) == len(rows)
        and all(
            row.keys() == expected_fields and (row[MINIMUM] is None) == (row[MEAN] is None)
            for row in rows
        )
    )


def _d2_fit(group):
    # Reuse the exact reviewed pooled-intercept fit. Capture private draws only
    # for downstream completion, never in the public diagnostics.
    draws = []

    def retain(rows, completed):
        require(rows is group["inputs"] and not draws)
        draws.extend(completed)
        return {"status": "captured"}

    fit = d2.run_d2_43(group, pool_d1_mean_sbp_site=True, summarize_verified_draws=retain)
    metrics = fit["MCMC"][d2.GROUP]
    if fit["status"] == "imputation_failed":
        return None, metrics
    require(
        fit["status"] in ("completed", "convergence_needs_review")
        and fit["strict_MI_computational_target_met"] is metrics["strict_target_met"]
        and fit["sbp1_direct_site_intercept"] == "common_across_all_sites"
    )
    return draws, metrics


def _c0_fit(group):
    # Use the C0 validation model without hiding any measured pairs.
    rows = group["inputs"]
    completed, fit = multiple_impute_joint_numeric(
        rows,
        group["targets"],
        group["predictors"],
        cluster_column="site",
        m1_measurements=True,
        pilot_binary_predictors=tuple(group["binary_domains"]),
        seed=POINT_SEED + 1,
        **c0.EXPANDED_CONTROLS,
    )
    require(
        fit["model_fitted"] is True
        and fit["mortality_prior_pilot"] == PILOT_BINARY_PRIOR
        and fit["numeric_columns"] == list(group["targets"])
        and fit["person_trials"] == len(rows)
        and fit["paired_SBP_parameterization"]["pairs"] == {MINIMUM: MEAN}
        and fit["seed"] == POINT_SEED + 1
        and "site_intercept_pooling" not in fit
        and all(fit[k] == v for k, v in c0.EXPANDED_CONTROLS.items())
    )
    return completed, fit["mcmc_diagnostics"]


def _summary(metrics):
    # Filter to fixed metric names even when parameter-level diagnostics exist.
    require(set(metrics["by_family"]) == PARAMETER_FAMILIES)
    overall = convergence(metrics)
    families = {k: convergence(v) for k, v in metrics["by_family"].items()}
    require(
        overall["strict_target_met"] == all(row["strict_target_met"] for row in families.values())
        and sum(row["parameter_count"] for row in families.values()) == overall["parameter_count"]
    )
    return {**overall, "by_family": families}


def _donor_completion(group, draws, *, seed_offset=0):
    """Only originally missing D0 minima change after the joint fit."""
    rows = group["inputs"]
    targets = set(group["targets"])
    require(len(draws) == 5)
    output = []
    for idx, draw in enumerate(draws, start=1):
        for old, new in zip(rows, draw, strict=True):
            require(
                new.keys() == old.keys()
                and all(new[k] == v for k, v in old.items() if k not in targets or v is not None)
                and all(isfinite(new[t]) and new[t] > 0 for t in targets)
                and new[MINIMUM] <= new[MEAN]
            )
        seed = donor_seed(group["group_name"], idx, validation_set="full") + seed_offset
        proposed = donor_minima(rows, draw, seed=seed)
        completed = []
        for old, new, value in zip(rows, draw, proposed, strict=True):
            require(
                isfinite(value)
                and 0 < value <= new[MEAN]
                and (old[MINIMUM] is None or value == old[MINIMUM])
            )
            if old[MINIMUM] is None:
                new = {**new, MINIMUM: float(value)}
            completed.append(new)
        output.append(completed)
    return output


def impute(group):
    """Return (private raw draws or None, aggregate diagnostics) for one unmasked risk set."""
    result = {
        "status": "validation_failed",
        "strict_target_met": False,
        "patient_values_published": False,
        "completed_datasets": 0,
        "MCMC": None,
    }
    phase = "group_validation"
    try:
        _check_group(group)
        lag = group["group_name"] == d2.GROUP
        controls = d2.CONTROLS if lag else c0.EXPANDED_CONTROLS
        require(controls["imputations"] == 5)
        result.update(
            group=group["group_name"],
            person_trials=len(group["inputs"]),
            controls=dict(controls),
            seed=POINT_SEED if lag else POINT_SEED + 1,
            prior=PILOT_BINARY_PRIOR,
            D0_minimum_method="conditional_donor",
            D1_mean_SBP_intercept="common_across_all_sites" if lag else "not_applicable",
        )
        phase = "joint_imputation"
        draws, metrics = _d2_fit(group) if lag else _c0_fit(group)
        if draws is None:
            return None, {
                **result,
                "status": "imputation_failed",
                "phase": phase,
                "path": metrics["path"],
            }
        require(len(draws) == 5)
        result["MCMC"] = _summary(metrics)
        if result["MCMC"]["strict_target_met"] is not True:
            return None, {**result, "status": "convergence_needs_review"}
        phase = "conditional_donor"
        completed = _donor_completion(group, draws)
        return completed, {
            **result,
            "status": "completed",
            "completed_datasets": len(completed),
            "strict_target_met": True,
            "observed_values_preserved": True,
        }
    except Exception as exc:
        if isinstance(exc, CCWJointImputationError):
            result["status"] = "imputation_failed"
        return None, {**result, "phase": phase, "path": failure_path(exc, ROOT)}
