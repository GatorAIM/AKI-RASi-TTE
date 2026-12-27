from collections.abc import Mapping
from copy import deepcopy
import math
from .ccw_m1_features import has_m1, imputation_targets, paired_sbp_metadata
from .ccw_expanded_core_scope import EXPANDED_IMPUTATIONS
from .ccw_joint_analysis_features import _prepare
from .ccw_joint_mi_bootstrap import _mcmc_metrics
from .ccw_joint_mi_diagnostics import STRICT_BULK_ESS_MINIMUM, STRICT_RHAT_MAXIMUM
from .ccw_secondary_imputation import (
    VERSION as MI_VERSION,
    impute_secondary_numeric as impute_secondary_numeric,
)
from .ccw_secondary_working import prepare_secondary_population as prepare_secondary_population
from .medication_audit import AuditInputError

CONTROLS = {
    "imputations": 20,
    "chains": 4,
    "burn_in": 200,
    "iterations_between": 200,
    "site_sd_scale": 0.5,
}
EXPANDED_CONTROLS = {**CONTROLS, "imputations": EXPANDED_IMPUTATIONS}
TIES = ("event_first", "censor_first")
ARMS = ("early_rasi", "withhold_rasi")
_GROUPS = ("endpoint_D2_required", "endpoint_C0_only")
_ERROR = "Secondary bootstrap replicate failed; no patient values or individual fitted objects logged."


def _require(value):
    if not value:
        raise AuditInputError(_ERROR)


def _number(value, *, risk=False):
    _require(
        value is None
        or type(value) in (int, float)
        and math.isfinite(value)
        and (0 <= value <= 1 if risk else -1 <= value <= 1)
    )
    return value


def _mean(values):
    _require(bool(values))
    return None if any(v is None for v in values) else math.fsum(values) / len(values)


def _compact(fit, horizons, tie, *, clipped=False):
    _require(
        isinstance(fit, Mapping)
        and fit.get("status") == "completed"
        and fit.get("weights_fitted") is True
        and fit.get("tie_order") == tie
        and fit.get("nuisance_models_refitted_in_endpoint_free_risk_sets") is True
        and fit.get("weights_truncated_or_clipped") is clipped
    )
    result = {"by_strategy": {}, "risk_differences": {}, "unweighted_risk_differences": {}}
    for arm in ARMS:
        result["by_strategy"][arm] = {
            field: {
                str(h): _number(fit["by_strategy"][arm][field][str(h)], risk=True) for h in horizons
            }
            for field in ("horizon_risks", "unweighted_horizon_risks")
        }
    for field, difference in (
        ("horizon_risks", "risk_differences"),
        ("unweighted_horizon_risks", "unweighted_risk_differences"),
    ):
        for h in horizons:
            key = str(h)
            a, b = (result["by_strategy"][arm][field][key] for arm in ARMS)
            d = _number(fit[difference][key])
            _require(d is None if a is None or b is None else d is not None and abs(a - b - d) < 1e-10)
            result[difference][key] = d
    return result


def _signature(fit):
    return {
        arm: {
            "partition": deepcopy(fit["by_strategy"][arm]["endpoint_partition"]),
            "counts": [
                (d["at_risk_clones"], d["target_events"], d["competing_events"])
                for d in fit["by_strategy"][arm]["daily_unweighted_AJ"]["daily_counts"]
            ],
            "unit_risks": deepcopy(fit["by_strategy"][arm]["unweighted_horizon_risks"]),
        }
        for arm in ARMS
    }


def _pool(fits, horizons, *, expected_imputations=20):
    _require(len(fits) == expected_imputations)
    return {
        "imputations": len(fits),
        "by_strategy": {
            arm: {
                field: {
                    str(h): _mean([f["by_strategy"][arm][field][str(h)] for f in fits])
                    for h in horizons
                }
                for field in ("horizon_risks", "unweighted_horizon_risks")
            }
            for arm in ARMS
        },
        **{
            field: {str(h): _mean([f[field][str(h)] for f in fits]) for h in horizons}
            for field in ("risk_differences", "unweighted_risk_differences")
        },
    }


def _selected(rows, population):
    active, lag = set(population["eligible_ids"]), set(population["actual_D2_ids"])
    selected = [deepcopy(r) for r in rows if r["person_trial_id"] in active]
    for row in selected:
        row["risk_set_memberships"]["actual_D2_decision_candidate"] = row["person_trial_id"] in lag
    return selected, _prepare(selected)[2]


def _quality(diagnostic, rows, population, flat, seed, controls=None, *, review_parameters=False):
    controls = CONTROLS if controls is None else controls
    _require(
        isinstance(diagnostic, Mapping)
        and diagnostic.get("analysis_version") == MI_VERSION
        and diagnostic.get("source_person_trials") == len(rows)
        and diagnostic.get("modeled_person_trials") == len(population["eligible_ids"])
        and diagnostic.get("endpoint_D2_required_person_trials") == len(population["actual_D2_ids"])
        and diagnostic.get("controls") == controls
        and diagnostic.get("seed") == seed
        and diagnostic.get("outcome") == population["outcome"]
        and all(
            diagnostic.get(k) is False
            for k in (
                "observed_values_changed",
                "original_frame_changed",
                "structural_L1_imputed",
                "outcome_or_outcome_dates_imputed",
                "mortality_only_completed_cache_reused",
            )
        )
        and set(diagnostic.get("group_diagnostics", {})) == set(_GROUPS)
    )
    active, lag = set(population["eligible_ids"]), set(population["actual_D2_ids"])
    original_feature = next(iter(flat.values()))
    use_m1 = has_m1(original_feature)
    compact, fitted = {}, []
    for offset, name in enumerate(_GROUPS):
        keys = sorted(lag if offset == 0 else active - lag)
        targets = imputation_targets(original_feature, offset == 0)
        missing = {n: sum(flat[k][n] is None for k in keys) for n in targets}
        core = diagnostic["group_diagnostics"][name]
        _require(
            isinstance(core, Mapping)
            and core.get("person_trials") == len(keys)
            and type(core.get("model_fitted")) is bool
        )
        item = {
            "person_trials": len(keys),
            "missing_counts": missing,
            "model_fitted": core["model_fitted"],
        }
        if keys:
            _require(
                list(core.get("numeric_columns", ())) == list(targets)
                and core.get("imputations") == controls["imputations"]
                and core.get("missing_counts") == missing
                and core.get("observed_donor_counts") == {n: len(keys) - missing[n] for n in targets}
                and core.get("seed") == seed + offset
                and all(
                    core.get(k) == controls[k]
                    for k in ("chains", "burn_in", "iterations_between", "site_sd_scale")
                )
            )
        if use_m1 and keys:
            _require(core.get("paired_SBP_parameterization") == paired_sbp_metadata(targets))
            item["paired_SBP_parameterization"] = paired_sbp_metadata(targets)
        if "administrative_end_inclusive" in population and keys:
            item["observed_donor_counts"] = {name: len(keys) - missing[name] for name in targets}
            for field in (
                "original_zero_donor_site_target_components",
                "recipients_in_original_zero_donor_site_target_components",
            ):
                counts = core[field]
                _require(
                    set(counts) == set(targets)
                    and all(type(v) is int and 0 <= v <= len(keys) for v in counts.values())
                )
                item[field] = dict(counts)
        if core["model_fitted"]:
            _require(bool(keys) and any(missing.values()))
            metrics = _mcmc_metrics(core.get("mcmc_diagnostics"))
            good = (
                metrics["all_monitored_parameters_have_metrics"]
                and metrics["maximum_Rhat"] is not None
                and metrics["minimum_bulk_ESS"] is not None
                and metrics["maximum_Rhat"] <= STRICT_RHAT_MAXIMUM
                and metrics["minimum_bulk_ESS"] >= STRICT_BULK_ESS_MINIMUM
            )
            item.update(metrics, strict_target_met=good)
            if review_parameters:
                detailed = core["mcmc_diagnostics"]["failed_parameters"]
                _require(isinstance(detailed, list) and (len(detailed) == 0) == good)
                item["failed_parameters"] = detailed
            fitted.append(good)
        else:
            _require(not any(missing.values()) and core.get("applied") is False)
            item.update(
                strict_target_met=None,
                MCMC_not_applicable_reason="no_missing_targets_or_empty_population",
            )
        if review_parameters and not core["model_fitted"]:
            item["failed_parameters"] = []
        compact[name] = item
    return {
        "by_imputation_population": compact,
        "fitted_populations": len(fitted),
        "strict_MI_computational_target_met": all(fitted),
        "strict_target_Rhat_maximum": STRICT_RHAT_MAXIMUM,
        "strict_target_bulk_ESS_minimum": STRICT_BULK_ESS_MINIMUM,
        "clinical_identification_or_MAR_validated": False,
    }
