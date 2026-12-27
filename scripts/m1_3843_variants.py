from ccw_d90_mortality_evalues import pooled_log_rr
from ccw_d90_reporting import _arm
from ccw_rebuilt_inference_table import METRICS, _cluster_cell
from m1_analysis_sens import COURSE, RISKSETS
from m1_mortality_3843_balance import summarize_balance
from run_ccw_d90_additions import HORIZONS, collect, summarize_model
from run_ccw_d90_riskset_sensitivity import comparison, reference_risks
from run_ccw_rebuilt_weighted import public_point_summary, require
from tte_acei_arb import ccw_m1_features as m1
from tte_acei_arb import ccw_secondary_bootstrap as engine
from tte_acei_arb.ccw_d90_mortality_course import collect_daily, summarize_course
from tte_acei_arb.ccw_d90_renal_splines import KNOTS_MG_DL
from tte_acei_arb.ccw_expanded_cluster import pool_cluster
from tte_acei_arb.ccw_expanded_core_scope import EXPANDED_IMPUTATIONS as M
from tte_acei_arb.ccw_rebuilt_fits import MODEL_SPEC, _aggregate_support, _pool_cells
from tte_acei_arb.ccw_secondary_working import fit_completed_secondary
from tte_acei_arb.medication_audit import AuditInputError


def _estimate(rows, definition, features, order, *, mode=None, renal=False):
    course = mode is None
    estimate, private = fit_completed_secondary(
        rows,
        features,
        definition,
        outcome=definition["outcome"],
        horizons=tuple(definition["horizons"]),
        tie_order=order,
        ridge=MODEL_SPEC["ridge_penalty"],
        cluster_inference=True,
        return_private=False,
        decision_table=course,
        overlap_balance=course,
        renal_splines=renal,
        sensitivity=mode,
    )
    require(
        not private
        and estimate["status"] == "completed"
        and estimate["tie_order"] == order
        and estimate["outcome"] == definition["outcome"]
        and estimate["eligible_person_trials"]
        == estimate["paired_cluster_summary"]["clusters"]
        == len(features)
        and estimate["weights_truncated_or_clipped"] is (mode == "truncate_p01_p99")
    )
    return estimate


def _public_days(days):
    # The day-specific clipping is unchanged. Do not release individual cutoffs
    # or quantiles in sparse risk sets.
    from ccw_d90_reporting import MIN_ESS

    return [
        d
        if d["at_risk"] >= MIN_ESS
        else {**d, "cutoffs_p01_p99": None, "quantiles_before": None, "quantiles_after": None}
        for d in days
    ]


def _riskset(rows, definition, draws, counts, mode):
    order = "censor_first" if mode == "censor_first" else "event_first"
    days = tuple(definition["horizons"])
    clusters, support, audits, fits = [], [], [], []
    signature = None
    for index, features in enumerate(draws, 1):
        data = _estimate(rows, definition, features, order, mode=mode)
        fits.append(engine._compact(data, days, order, clipped=mode == "truncate_p01_p99"))
        current = engine._signature(data)
        require(signature is None or current == signature)
        signature = current
        clusters.append(data["paired_cluster_summary"])
        support.append(_aggregate_support(index, order, data, days))
        audits.append(data["riskset_sensitivity_audit"])
    # Retain the actual ordering in the support table, including censor-first censored exits.
    summary = public_point_summary({"baseline_counts": counts, "completed_fit_diagnostics": support})
    by_arm = summary["reference_weight_support"][order]["arms"]
    pooled = engine._pool(fits, days, expected_imputations=M)
    points = _pool_cells({"pooled": {order: pooled}}, days, (order,), M)[order]
    moments = pool_cluster(clusters, days, M)
    comparisons = []
    for day in days:
        key = str(day)
        arms = {arm: _arm(by_arm[arm], day) for arm in engine.ARMS}
        for arm in arms:
            arms[arm]["imputations_with_ESS"] = by_arm[arm]["horizons"][key]["imputations_with_ESS"]
        cells = {k: _cluster_cell(k, points[key][k], moments[key][k], None) for k in METRICS}
        row = comparison(day, arms, cells)
        row["horizon_days"] = row.pop("day")
        row.update(
            outcome=definition["outcome"],
            baseline_n=counts["eligible"],
            interval_start_day=31 if days == HORIZONS and day == 90 else 1,
        )
        comparisons.append(row)
    result = {
        "fit_status": "completed",
        "mode": mode,
        "daily_order": order,
        "interval": "paired_original_person_Rubin_t_conditional_on_fitted_weights_and_cutoffs",
        "reference_points": reference_risks(audits, days, None),
        "comparisons": comparisons,
        "inference_available": any(c["status"] == "supported" for c in comparisons),
    }
    if mode == "truncate_p01_p99":
        result["weight_quantile_probabilities"] = [0.01, 0.25, 0.5, 0.75, 0.99]
        result["weight_diagnostics_by_imputation"] = [
            {
                "imputation": i,
                "by_strategy": {
                    a: _public_days(audit[a]["weight_diagnostics_by_day"]) for a in engine.ARMS
                },
            }
            for i, audit in enumerate(audits, 1)
        ]
    else:
        ordering = {a: audits[0][a]["ordering_by_day"] for a in engine.ARMS}
        require(all(d[a]["ordering_by_day"] == ordering[a] for d in audits for a in engine.ARMS))
        result["ordering_by_strategy_and_day"] = ordering
    return result


def _model_summary(data, counts):
    from m1_3843_groups import remove_event_weight_means

    require(len(data["clusters"]) == M and not data["failed_draws"])
    model = summarize_model(data, counts)
    remove_event_weight_means(model["weight_support_through_D90"])
    # Preserve the signed overlap diagnostic while restricting the main table to
    # the same aggregate domain summaries as the formal mortality report.
    balance = model["D3_balance"]
    model["D3_balance"] = {**summarize_balance(balance), "D3_overlap": balance["D3_overlap"]}
    return model


def _course(rows, definition, draws, counts):
    def holder():
        return {"clusters": [], "balance": [], "support": [], "failed_draws": []}

    main, renal, daily = holder(), holder(), []
    order = "event_first"
    signature = None
    for index, features in enumerate(draws, 1):
        reference = _estimate(rows, definition, features, order)
        current = engine._signature(reference)
        require(signature is None or signature == current)
        signature = current
        collect(main, index, order, reference)
        collect_daily(daily, index, order, reference)
        try:
            variant = _estimate(rows, definition, features, order, renal=True)
        except AuditInputError:
            # Keep the complete reference course. No renal inference from a partial set of draws.
            collect(renal, index, order, {"status": "failed", "outcome": "mortality"})
        else:
            require(engine._signature(variant) == signature)
            collect(renal, index, order, variant)

    reference = _model_summary(main, counts)
    points = {
        str(c["horizon_days"]): {k: c["metrics"][k]["point"] for k in METRICS}
        for c in reference["comparisons"]
    }
    course = summarize_course(daily, {order: points})
    for a in engine.ARMS:
        require(reference["D3_balance"]["D3_at_risk"][a] == course["daily"][2]["arms"][a]["at_risk"])
    evalues = []
    for c in reference["comparisons"]:
        record = {k: c[k] for k in ("horizon_days", "status", "reasons")}
        record["ratio_direction"] = "continuation_over_discontinuation"
        if c["status"] == "supported":
            record.update(pooled_log_rr(main["clusters"], c["horizon_days"]))
        evalues.append(record)
    if renal["failed_draws"]:
        require(len(renal["clusters"]) + len(renal["failed_draws"]) == M)
        alternative = {
            "fit_status": "failed",
            "failed_imputations": renal["failed_draws"],
            "comparisons": [],
        }
    else:
        alternative = {"fit_status": "completed", **_model_summary(renal, counts)}
        require(
            reference["D3_balance"]["D3_overlap"]["membership"]
            == alternative["D3_balance"]["D3_overlap"]["membership"]
        )
    return {
        "fit_status": "sensitivity_failed" if renal["failed_draws"] else "completed",
        "reference_points": points,
        "M1_reference": reference,
        "E_values": evalues,
        "daily_and_landmark": course,
        "D2_renal_model": alternative,
        "comparisons": alternative["comparisons"],
        "spline_knots_mg_dl": list(KNOTS_MG_DL),
        "changed_factors": ["HOLD_no_dose_D2", "EARLY_initiate_D2"],
        "renal_model_shares_reference_imputations": True,
    }


def fit(task, rows, definition, draws, baseline_counts):
    """Compute one approved variant. Only aggregate diagnostics leave this module."""
    require(task == COURSE or task in RISKSETS)
    outcome, mode = ("mortality", None) if task == COURSE else RISKSETS[task]
    days = HORIZONS if outcome == "mortality" else (90,)
    require(
        definition["outcome"] == outcome
        and tuple(definition["horizons"]) == days
        and definition["administrative_end_inclusive"] == MODEL_SPEC["administrative_end_inclusive"]
        and len(draws) == M
        and 0 < baseline_counts["eligible"] <= len(rows)
    )
    for features in draws:
        require(
            len(features) == baseline_counts["eligible"]
            and features.keys() == draws[0].keys()
            and all(
                r.get(m1.MORTALITY_3843) is True
                and r.get(m1.REMAINING_3843) is True
                and "sbp_min_d1" not in r
                for r in features.values()
            )
        )
    data = (
        _course(rows, definition, draws, baseline_counts)
        if mode is None
        else _riskset(rows, definition, draws, baseline_counts, mode)
    )
    return {
        **data,
        "analysis_task": task,
        "outcome": outcome,
        "baseline_counts": baseline_counts,
        "imputations": M,
        "bootstrap_draws": 0,
        "patient_values_published": False,
    }
