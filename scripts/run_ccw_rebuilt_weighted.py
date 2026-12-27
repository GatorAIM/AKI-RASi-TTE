import math
from ccw_rebuilt_inference_table import ORDERS
from tte_acei_arb.ccw_expanded_core_scope import EXPANDED_IMPUTATIONS, EXPANDED_ORDERS


def require(condition):
    if not condition:
        raise ValueError("Protected rebuilt analysis state does not reconcile.")


SOURCE_REASONS = frozenset(
    {
        "ambiguous_order_of_terminal_laboratory_measurements",
        "baseline_native_intervention_inside_clinical_risk_set",
        "non_RRT_native_intervention_precludes_only_laboratory_component",
        "unresolved_native_intervention_at_fixed_assessment",
        "serial_negative_outpatient_ascertainment_not_established",
    }
)
SUPPORT_REASONS = frozenset(
    {
        "endpoint_observation_process_not_supported",
        "required_fixed_assessment_missing_selection_model_not_implemented",
        "no_baseline_eligible_nonquarantined_people",
        "no_positive_endpoint_observation",
    }
)
PUBLIC_FACTORS = frozenset(
    {
        "positive_followup_O0",
        "endpoint_followup",
        "HOLD_O1",
        "HOLD_no_dose_D1",
        "HOLD_D2_opportunity",
        "HOLD_O2",
        "HOLD_no_dose_D2",
        "EARLY_D2_opportunity_D3",
        "EARLY_O1_D3",
        "EARLY_O2_D3",
        "EARLY_initiate_D2",
        "terminal_assessment_early_rasi",
        "terminal_assessment_withhold_rasi",
    }
)


def observed_range(values):
    available = [v for v in values if v is not None]
    require(all(type(v) in (int, float) and math.isfinite(v) for v in available))
    return [min(available), max(available)] if available else None


def public_point_summary(diag, *, expanded=False):
    """Release aggregate clinical counts and support ranges without detailed MI/fit payloads."""
    base = diag.get("baseline_counts", {})
    attempts = []
    source_reasons = set(diag.get("source_ascertainment_reasons", []))
    require(source_reasons <= SOURCE_REASONS)
    for attempt in diag.get("attempts", []):
        profile, status = attempt["profile"], attempt["status"]
        require(
            profile in (("reference",) if expanded else ("reference", "extended_1", "extended_2"))
            and status in ("completed", "unsupported", "failed", "needs_review")
        )
        public = {"profile": profile, "status": status}
        if expanded and "MI" in attempt:
            mi = attempt["MI"]
            groups = mi["by_imputation_population"]
            require(
                set(groups) == {"endpoint_D2_required", "endpoint_C0_only"}
                and type(mi["strict_MI_computational_target_met"]) is bool
                and mi["strict_MI_computational_target_met"] is (status == "completed")
            )
            group_summaries = {}
            for group, entry in groups.items():
                diagnostics = {}
                for field in (
                    "model_fitted",
                    "strict_target_met",
                    "all_monitored_parameters_have_metrics",
                ):
                    if field in entry:
                        v = entry[field]
                        require(v is None or type(v) is bool)
                        diagnostics[field] = v
                for field in ("maximum_Rhat", "minimum_bulk_ESS"):
                    if field in entry:
                        v = entry[field]
                        require(v is None or type(v) in (int, float) and math.isfinite(v) and v >= 0)
                        diagnostics[field] = v
                group_summaries[group] = diagnostics
            public["imputation_quality_by_population"] = group_summaries
        if "reasons" in attempt:
            reasons = set(attempt["reasons"])
            require(reasons <= SOURCE_REASONS | SUPPORT_REASONS)
            source_reasons.update(reasons & SOURCE_REASONS)
            public["reasons"] = sorted(reasons)
        attempts.append(public)
    result = {
        "baseline_counts": {
            k: base[k] for k in ("eligible", "excluded", "unassessable", "quarantined") if k in base
        },
        "attempts": attempts,
        "source_ascertainment_reasons": sorted(source_reasons),
    }
    if "unavailable_reason" in diag:
        require(diag["unavailable_reason"] == "no_supported_arm_risk_at_any_requested_horizon")
        result["unavailable_reason"] = diag["unavailable_reason"]
    fits = diag.get("completed_fit_diagnostics", [])
    if not fits:
        return result
    if expanded:
        require(
            len(fits) == EXPANDED_IMPUTATIONS * len(EXPANDED_ORDERS)
            and {(f["order"], f["imputation"]) for f in fits}
            == {(o, m) for o in EXPANDED_ORDERS for m in range(1, EXPANDED_IMPUTATIONS + 1)}
        )
    summary = {}
    for order in EXPANDED_ORDERS if expanded else ORDERS:
        by_order = [f for f in fits if f["order"] == order]
        if not by_order:
            continue
        arms = {}
        for arm in ("early_rasi", "withhold_rasi"):
            arm_fits = [f["by_strategy"][arm] for f in by_order]
            horizons = {}
            for h in arm_fits[0]["horizons"]:
                cells = [f["horizons"][h] for f in arm_fits]
                # Counts use the same non-imputed terminals across completed datasets.
                counts = {}
                for k in (
                    "at_risk_on_day",
                    "target_events_since_previous_horizon",
                    "competing_events_since_previous_horizon",
                ):
                    values = {c[k] for c in cells}
                    require(len(values) == 1)
                    counts[k] = values.pop()
                ess = [c["ESS_on_day"] for c in cells if c["ESS_on_day"] is not None]
                counts["imputations_with_ESS"] = len(ess)
                counts["ESS_min_max_across_MI"] = [min(ess), max(ess)] if ess else None
                counts["mean_target_event_weight_min_max_across_MI"] = observed_range(
                    cell.get("mean_target_event_weight_in_interval") for cell in cells
                )
                horizons[h] = counts
            tails = [f["weight_support"]["weight_quantiles_0_1_25_50_75_99_100"] for f in arm_fits]
            maxima = [q[-1] for q in tails if q]
            arms[arm] = {
                "horizons": horizons,
                "maximum_used_weight": max(maxima, default=None),
                "P99_weight_min_max_across_MI": observed_range(q[5] for q in tails if q),
                "weight_quantiles_min_max_across_MI": {
                    p: observed_range(q[i] for q in tails if q)
                    for i, p in enumerate(("P1", "P25", "P50", "P75", "P99"), start=1)
                },
                "first_unsupported_decision_day_min_max_across_MI": observed_range(
                    f.get("first_unsupported_day_by_strategy", {}).get(arm) for f in by_order
                ),
            }
        smds = [
            fct["maximum_absolute_SMD_after"]
            for f in by_order
            for fct in f["factors"].values()
            if fct.get("maximum_absolute_SMD_after") is not None
        ]
        factors = {}
        for name in sorted(PUBLIC_FACTORS):
            entries = [f["factors"][name] for f in by_order if name in f["factors"]]
            if entries:
                metrics = (
                    "training_rows",
                    "minimum_predicted_probability",
                    "maximum_absolute_SMD_before",
                    "maximum_absolute_SMD_after",
                    "sites_with_no_observed_positive",
                    "rows_at_sites_with_no_observed_positive",
                    "first_unsupported_day",
                    "observed_assessments",
                )
                factors[name] = {
                    field: observed_range(entry.get(field) for entry in entries)
                    for field in metrics
                    if any(field in entry for entry in entries)
                }
                for category in ("0", "1"):
                    if any("response_class_counts" in entry for entry in entries):
                        factors[name]["response_count_" + category] = observed_range(
                            entry.get("response_class_counts", {}).get(category) for entry in entries
                        )
        summary[order] = {
            "arms": arms,
            "worst_absolute_SMD_after_weighting": max(smds, default=None),
            "factor_min_max_across_MI": factors,
        }
    result["reference_weight_support"] = summary
    return result
