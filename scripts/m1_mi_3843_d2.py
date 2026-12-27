from math import isfinite
from m1_mi_d2_site_audit import _quality
from m1_mi_extended_d2 import CONTROLS, GROUP, _failed_parameters
from m1_mortality_mi_pilot_report import _distribution, _guarded_partition
from run_ccw_m1_mortality_mi_pilot import Validation, convergence
from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_analysis_features import MI_TARGET_C0, MI_TARGET_L1
from tte_acei_arb.ccw_joint_imputation import (
    CCWJointImputationError,
    PILOT_BINARY_PRIOR,
    multiple_impute_joint_numeric,
)
from tte_acei_arb.ccw_joint_mi_diagnostics import (
    PARAMETER_FAMILIES,
    STRICT_BULK_ESS_MINIMUM,
    STRICT_RHAT_MAXIMUM,
)
from tte_acei_arb.ccw_m1_features import BASE_CONTINUOUS
from tte_acei_arb.ccw_rebuilt_fits import POINT_SEED

TARGETS = (*MI_TARGET_C0, *BASE_CONTINUOUS, *MI_TARGET_L1)
MEASURES = ("sbp0", "sbp_min_d0", "sbp1")
OMITTED = "sbp_min_d1"


def _pressure(values):
    summary = _distribution(values)
    if summary["status"] == "available":
        n = len(values)
        low = sum(v < 90 for v in values)
        # D0 mean/minimum are ordered. Subtracting their low counts could reveal
        # a small cell; only publish the <90 marginal for D0 minimum and D1 mean.
        safe = _guarded_partition({"low": low, "rest": n - low})["status"] == "available"
        return {
            "status": "available",
            "n": n,
            "quantiles_mmHg_rounded5": summary["quantiles_mmHg_rounded5"],
            "below_90_percent": round(100 * low / n, 1) if safe else None,
        }
    return summary


def _blood_pressure(original, draws):
    result = {}
    for term in MEASURES:
        observed = [row[term] for row in original if row[term] is not None]
        missing = [i for i, row in enumerate(original) if row[term] is None]
        counts = _guarded_partition({"measured": len(observed), "missing": len(missing)})
        if counts["status"] == "suppressed":
            result[term] = counts
            continue
        series = [_pressure(observed), *(_pressure([draw[i][term] for i in missing]) for draw in draws)]
        if term == "sbp0":
            for summary in series:
                summary.pop("below_90_percent", None)
        result[term] = {
            "status": "available",
            "counts": counts,
            "observed": series[0],
            "imputed_draws": series[1:],
        }
    return result


def run_d2_43(group, *, pool_d1_mean_sbp_site=False, summarize_verified_draws=None):
    rows, predictors, columns = group["inputs"], group["predictors"], group["binary_domains"]
    d1, d2 = group["d1_domains"], group["d2_domains"]
    require(
        group["group_name"] == GROUP
        and tuple(group["targets"]) == TARGETS
        and len(d1) == len(set(d1)) == 38
        and len(d2) == len(set(d2)) == 43
        and set(d1) < set(d2)
        and {"sbp0", "sbp_min_d0"} <= set(d1)
        and "sbp1" in set(d2) - set(d1)
        and OMITTED not in d2
        and bool(rows)
        and OMITTED not in predictors
        and all(OMITTED not in r for r in rows)
        and set(group["aliases"]) == set(predictors)
    )
    result = {
        "group": GROUP,
        "person_trials": len(rows),
        "D1_covariates": 38,
        "D2_covariates": 43,
        "target_names": list(TARGETS),
        "prior": PILOT_BINARY_PRIOR,
        "seed": POINT_SEED,
        "controls": dict(CONTROLS),
        "thresholds": {
            "maximum_Rhat": STRICT_RHAT_MAXIMUM,
            "minimum_bulk_ESS": STRICT_BULK_ESS_MINIMUM,
        },
        "strict_MI_computational_target_met": None,
        "completed_datasets": 0,
        "weights_or_outcome_risks_fitted": False,
        "patient_values_published": False,
    }
    options = {"pool_d1_mean_sbp_site": True} if pool_d1_mean_sbp_site else {}
    if pool_d1_mean_sbp_site:
        result["sbp1_direct_site_intercept"] = "common_across_all_sites"
    try:
        draws, quality = multiple_impute_joint_numeric(
            rows,
            TARGETS,
            predictors,
            cluster_column="site",
            seed=POINT_SEED,
            **CONTROLS,
            m1_measurements=True,
            pilot_binary_predictors=tuple(columns),
            review_predictor_names=group["aliases"],
            mortality_d2_43_validation=True,
            **options,
        )
    except CCWJointImputationError as exc:
        audit = Validation()
        audit.observe(GROUP, "failed", rows, None, exc, columns)
        return {
            **result,
            "status": "imputation_failed",
            "MCMC": audit.result["MCMC"],
            "SBP": _blood_pressure(rows, []),
        }
    require(
        quality["mortality_d2_43_validation"] is True
        and quality["mortality_prior_pilot"] == PILOT_BINARY_PRIOR
        and quality["numeric_columns"] == list(TARGETS)
        and quality["paired_SBP_parameterization"]["pairs"] == {"sbp_min_d0": "sbp0"}
        and quality["seed"] == POINT_SEED
        and quality["person_trials"] == len(rows)
        and len(draws) == CONTROLS["imputations"]
        and all(quality[k] == v for k, v in CONTROLS.items())
    )
    if pool_d1_mean_sbp_site:
        pooling = quality["site_intercept_pooling"]
        active = [t for t in TARGETS if t not in quality["constant_complete_targets_not_modeled"]]
        require(
            "sbp1" in active
            and pooling["target"] == "sbp1"
            and pooling["scope"] == "all_sites"
            and pooling["direct_site_intercept"] == "fixed_zero"
            and pooling["residual_covariance"] == "unrestricted"
            and pooling["site_random_effect_targets"] == [t for t in active if t != "sbp1"]
        )
        result["site_intercept_pooling"] = pooling
    for draw in draws:
        for new, old in zip(draw, rows, strict=True):
            require(
                old.keys() == new.keys()
                and all(new[k] == v for k, v in old.items() if v is not None)
                and all(isfinite(new[t]) and new[t] > 0 for t in TARGETS)
                and new["sbp_min_d0"] <= new["sbp0"]
            )
    result.update(
        completed_datasets=len(draws), observed_values_preserved=True, SBP=_blood_pressure(rows, draws)
    )
    if not quality["model_fitted"]:
        require(not any(quality["missing_counts"].values()))
        return {
            **result,
            "status": "no_missing_targets",
            "MCMC": {GROUP: {"status": "no_missing_targets"}},
            "failed_parameters": [],
        }
    metrics = quality["mcmc_diagnostics"]
    failed = _failed_parameters(metrics, group, quality["sites"])
    require(set(metrics["by_family"]) == PARAMETER_FAMILIES)
    overall = _quality(convergence(metrics), failed)
    families = {
        name: _quality(convergence(measures), [r for r in failed if r["family"] == name])
        for name, measures in metrics["by_family"].items()
    }
    if pool_d1_mean_sbp_site:
        p = quality["modeled_numeric_components"]
        q = p - 1
        require(
            families["site_effect"]["parameter_count"] == quality["sites"] * q
            and families["site_covariance"]["parameter_count"] == q * (q + 1) // 2
            and families["residual_covariance"]["parameter_count"] == p * (p + 1) // 2
        )
    strict = overall["strict_target_met"]
    require(
        strict == all(f["strict_target_met"] for f in families.values())
        and sum(f["parameter_count"] for f in families.values()) == overall["parameter_count"]
    )
    result.update(
        status="completed" if strict else "convergence_needs_review",
        strict_MI_computational_target_met=strict,
        MCMC={GROUP: {"status": "evaluated", **overall, "by_family": families}},
        failed_parameters=failed,
    )
    if summarize_verified_draws is not None:
        require(pool_d1_mean_sbp_site)
        result["D0_minimum_comparison"] = summarize_verified_draws(rows, draws)
    return result
