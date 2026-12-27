from . import ccw_secondary_bootstrap as engine
from .ccw_rebuilt_calendar import ADMINISTRATIVE_END
from .ccw_rebuilt_inventory import INVENTORY, REVISED_OBSERVATION_CLOCKS
from .medication_audit import AuditInputError

POINT_SEED = 20261202
OBSERVATION = "symmetric_EHR_k30_investigator_end"
MODEL_SPEC = {
    "version": "rebuilt_measured_covariate_CCW_v2",
    "revised_endpoint_observation": dict(REVISED_OBSERVATION_CLOCKS),
    "outpatient_window": {
        "initial_witness": "verified_index_span",
        "renewal": "same_source_ambulatory_visit",
        "extension_days": 30,
        "first_gap_ends_followup": True,
        "death_component_or_competitor_uses_same_endpoint_clock": True,
    },
    "horizons": {k: list(h) for k, h in INVENTORY.items()},
    "clinical_observation": OBSERVATION,
    "administrative_end_inclusive": ADMINISTRATIVE_END.isoformat(),
    "point_MI_seed": POINT_SEED,
    "initial_MI": dict(engine.CONTROLS),
    "daily_order": list(engine.TIES),
    "standardized_to": "endpoint_eligible_D1_originals",
    "estimator": "weighted_Aalen_Johansen_reducing_to_product_limit_with_no_competitor",
    "treatment_and_observation_weights": "unstabilized_untruncated",
    "ridge_penalty": 0.01,
    "exposure_observation": "incomplete_required_D1_history_can_censor_early_at_D3_even_if_D2_dose_documented",
    "D2_hospital_opportunity_observation": "C0_only_HOLD_start_D2_EARLY_start_D3_known_live_exits_included",
    "positivity_and_conditional_exchangeability_established": False,
}
_ERROR = "Invalid rebuilt fitting request. No source values printed."


def _require(condition):
    if not condition:
        raise AuditInputError(_ERROR)


def _pool_cells(result, horizons, ties, expected_imputations):
    pooled = {}
    _require(set(result["pooled"]) == set(ties))
    for tie in ties:
        fit = result["pooled"][tie]
        _require(fit["imputations"] == expected_imputations)
        pooled[tie] = {}
        for h in map(str, horizons):
            cell = {
                arm: engine._number(fit["by_strategy"][arm]["horizon_risks"][h], risk=True)
                for arm in engine.ARMS
            }
            a, b = (cell[arm] for arm in engine.ARMS)
            diff = engine._number(fit["risk_differences"][h])
            _require(
                diff is None
                if a is None or b is None
                else diff is not None and abs((a - b) - diff) <= 1e-12
            )
            cell["risk_difference"] = diff
            pooled[tie][h] = cell
    return pooled


def _aggregate_support(index, tie, fit, horizons):
    """Select model-population and time-specific aggregates, never encoded site levels or fitted coefficients."""
    factors = {}
    for name, model in fit["model_diagnostics"].items():
        diagnostics = {
            k: model[k]
            for k in (
                "training_rows",
                "response_class_counts",
                "fit_performed",
                "positive_duration_person_rows",
                "factor_structurally_not_reached",
                "observed_assessments",
                "first_unsupported_day",
            )
            if k in model
        }
        prob = fit["probability_support"].get(name, {})
        diagnostics.update(
            {
                k: prob[k]
                for k in (
                    "minimum_predicted_probability",
                    "maximum_predicted_probability",
                    "sites_with_no_observed_positive",
                    "rows_at_sites_with_no_observed_positive",
                )
                if k in prob
            }
        )
        bal = prob.get("balance_against_model_population", {})
        diagnostics.update(
            {
                k: bal[k]
                for k in ("maximum_absolute_SMD_before", "maximum_absolute_SMD_after", "by_covariate")
                if k in bal
            }
        )
        factors[name] = diagnostics
    arms = {}
    for arm in engine.ARMS:
        data = fit["by_strategy"][arm]
        curve = data["daily_weighted_AJ"]["daily_counts"]
        support = {}
        previous = 0
        for h in horizons:
            interval = curve[previous:h]
            events = sum(d["target_events"] for d in interval)
            deaths_or_exits = sum(d["competing_events"] for d in interval)
            day = curve[h - 1]
            support[str(h)] = {
                "at_risk_on_day": day["at_risk_clones"],
                "ESS_on_day": day["ESS"],
                "weighted_at_risk_on_day": day["weighted_at_risk"],
                "target_events_since_previous_horizon": events,
                "competing_events_since_previous_horizon": deaths_or_exits,
                "mean_target_event_weight_in_interval": sum(
                    d["weighted_target_events"] for d in interval
                )
                / events
                if events
                else None,
                "unit_weight_risk": data["unweighted_horizon_risks"][str(h)],
            }
            previous = h
        arms[arm] = {
            "partition": data["endpoint_partition"],
            "horizons": support,
            "weight_support": fit["weight_support"][arm],
        }
    return {
        "imputation": index,
        "order": tie,
        "required_D2": fit["required_D2_person_trials"],
        "factors": factors,
        "by_strategy": arms,
        "first_unsupported_day_by_strategy": fit.get("first_unsupported_day_by_strategy", {}),
        "unsupported_decision_factors": fit.get("unsupported_decision_factors", {}),
    }
