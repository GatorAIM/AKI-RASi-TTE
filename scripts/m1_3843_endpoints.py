from math import sqrt
import m1_analysis_sens as sens
from ccw_d90_reporting import ARMS, MIN_ESS, public_comparison
from ccw_rebuilt_inference_table import METRICS, _cluster_cell
from m1_3843_groups import M, complete_endpoint, remove_event_weight_means
from run_ccw_m1_analysis import HORIZONS
from run_ccw_rebuilt_weighted import public_point_summary, require
from tte_acei_arb import ccw_m1_features as m1
from tte_acei_arb import ccw_secondary_bootstrap as engine
from tte_acei_arb.ccw_expanded_cluster import pool_cluster, rubin_variance
from tte_acei_arb.ccw_rebuilt_fits import (
    MODEL_SPEC,
    OBSERVATION,
    REVISED_OBSERVATION_CLOCKS,
    _aggregate_support,
)
from tte_acei_arb.ccw_rebuilt_inventory import INVENTORY
from tte_acei_arb.ccw_secondary_working import fit_completed_secondary, prepare_secondary_population

FORMAL = tuple(name for name in HORIZONS if name != "mortality")
TASKS = {"formal": FORMAL, "sensitivity": sens.SENS_TASKS}
ORDER = "event_first"
LAG_FACTORS = {"HOLD_O2", "HOLD_no_dose_D2", "EARLY_O2_D3", "EARLY_initiate_D2"}


def endpoint(stage, task):
    require(task in TASKS[stage])
    return task if stage == "formal" else sens.sensitivity_endpoint(task)


def validate_frame(rows, definition, name):
    m1.assert_m1_rows(rows)
    cutoff = MODEL_SPEC["administrative_end_inclusive"]
    require(
        name in HORIZONS
        and definition["outcome"] == name
        and cutoff == "2026-05-01"
        and definition["administrative_end_inclusive"] == cutoff
        and len(rows) == len(definition["people"]) == len({r["patient_id"] for r in rows})
        and {str(r["person_trial_id"]) for r in rows} == set(definition["people"])
        and all(
            r["quarantined"] is False
            and r["mortality_observation_method"] == OBSERVATION
            and r["administrative_end_inclusive"] == cutoff
            and "rebuilt_D2_in_index_hospital_at_start" in r
            for r in rows
        )
    )
    if name == "inpatient_rrt":
        require(definition["index_stay_only"] is True and definition["horizon"] == 90)
    else:
        require(definition["horizon"] == max(INVENTORY[name]))
    if name in REVISED_OBSERVATION_CLOCKS:
        clock = REVISED_OBSERVATION_CLOCKS[name]
        require(
            definition.get("observation_clock") == clock
            and all(p.get("observation_clock") == clock for p in definition["people"].values())
            and all(
                "rebuilt_selected_death_day_after_AKI" in r
                and "rebuilt_verified_index_span_after_AKI" in r
                and "rebuilt_independent_ambulatory_days_after_AKI" in r
                for r in rows
            )
        )


def fit_completed(rows, definition, draws, counts, *, include_rd_variance=False):
    name, days = definition["outcome"], tuple(definition["horizons"])
    require(
        len(draws) == M == 5 and days in (HORIZONS[name], (30,)) and set(days) <= set(HORIZONS[name])
    )
    signature = None
    compact, clusters, support = [], [], []
    for idx, features in enumerate(draws, 1):
        require(
            all(
                x.get(m1.MORTALITY_3843) is True
                and x.get(m1.REMAINING_3843) is True
                and "sbp_min_d1" not in x
                for x in features.values()
            )
        )
        aggregate, private = fit_completed_secondary(
            rows,
            features,
            definition,
            outcome=name,
            tie_order=ORDER,
            horizons=days,
            ridge=MODEL_SPEC["ridge_penalty"],
            return_private=False,
            cluster_inference=True,
        )
        require(
            not private
            and aggregate["status"] == "completed"
            and aggregate["tie_order"] == ORDER
            and aggregate["eligible_person_trials"] == len(features) == counts["eligible"]
        )
        current = engine._signature(aggregate)
        require(signature is None or signature == current)
        signature = current
        for factor, d in aggregate["model_diagnostics"].items():
            if "numeric_predictors" in d:
                # Terminal assessment uses two additional observed treatment / exit history terms.
                expected = (
                    43
                    if factor in LAG_FACTORS
                    else (40 if factor.startswith("terminal_assessment_") else 38)
                )
                require(d["numeric_predictors"] + d["categorical_predictors"] == expected)
        compact.append(engine._compact(aggregate, days, ORDER))
        clusters.append(aggregate["paired_cluster_summary"])
        support.append(_aggregate_support(idx, ORDER, aggregate, days))
    require(all(c["clusters"] == counts["eligible"] for c in clusters))
    results = engine._pool(compact, days, expected_imputations=M)
    pooled = pool_cluster(clusters, days, M)
    summary = public_point_summary(
        {"baseline_counts": counts, "completed_fit_diagnostics": support}, expanded=True
    )
    remove_event_weight_means(summary["reference_weight_support"][ORDER])
    comparisons = []
    for h in days:
        day = str(h)
        points = {a: results["by_strategy"][a]["horizon_risks"][day] for a in ARMS}
        points["risk_difference"] = results["risk_differences"][day]
        cells = {k: _cluster_cell(k, points[k], pooled[day][k], None) for k in METRICS}
        comparisons.append(public_comparison(name, h, summary, cells))
        if include_rd_variance and comparisons[-1]["status"] == "supported":
            # Paired clone differences retain both arms' within-person covariance.
            rd = [c["by_horizon"][day]["risk_difference"] for c in clusters]
            parts = rubin_variance(
                [s["point"] for s in rd], [s["variance"] for s in rd], counts["eligible"]
            )
            require(parts and sqrt(parts["total"]) == cells["risk_difference"]["standard_error"])
            comparisons[-1]["rd_variance"] = parts
    return {
        "fit_status": "completed",
        "comparisons": comparisons,
        "support": summary,
        "completed_dataset_fits": M,
    }


def unavailable(header, status, reasons, **extra):
    count = {"baseline_counts": {"eligible": header["endpoint_eligible"]}}
    comparisons = [
        {**public_comparison(header["outcome"], h, count, {}), "status": status, "reasons": reasons}
        for h in header["horizons"]
    ]
    return {**header, "fit_status": status, "comparisons": comparisons, "reasons": reasons, **extra}


def analyze(stage, task, rows, definition, lock, frozen=None, daily=None):
    name = endpoint(stage, task)
    validate_frame(rows, definition, name)
    info = {**definition, "horizons": list(HORIZONS[name])}
    header = {
        "analysis_task": task,
        "outcome": name,
        "horizons": info["horizons"],
        "baseline_population": len(rows),
        "patient_values_published": False,
    }
    if task == sens.NIE:
        from m1_3843_nie import fit

        require(set(daily) == {r["person_trial_id"] for r in rows})
        data = fit(rows, daily)
        return {
            **header,
            **data,
            "fit_status": data["status"],
            "estimand": "continuation_minus_discontinuation_across_pooled_daily_entries",
        }
    if task in sens.SUBGROUPS:
        spec = sens.SUBGROUPS[task]
        details, rows, info = sens.select_stratum(spec, rows, info, frozen)
        header.update(details)
        if spec.topic == "aki_timing":
            from run_ccw_m1_onset import refit

            return {**header, **refit(spec.level, rows, info, lock)}
        if spec.count_only:
            return unavailable(header, "count_only", ["prespecified_membership_only"])
        if header["endpoint_eligible"] < MIN_ESS:
            return unavailable(header, "insufficient_support", [sens.ID_MINIMUM])
    return fit_selected(header, rows, info, lock)


def fit_selected(header, rows, info, lock, *, seed_offset=0, include_rd_variance=False):
    """Use the same endpoint-specific MI, weights and support rules after membership selection."""
    name, task = header["outcome"], header["analysis_task"]
    require(info["outcome"] == name and list(info["horizons"]) == list(header["horizons"]))
    population = prepare_secondary_population(rows, info, outcome=name)
    counts = population["baseline_counts"]
    require(header.get("endpoint_eligible", counts["eligible"]) == counts["eligible"])
    header.update(endpoint_eligible=counts["eligible"], baseline_counts=counts)
    if not population["supported"] or not counts["eligible"]:
        return unavailable(
            header, "unsupported", population["unsupported_reasons"] or ["empty_population"]
        )
    draws, checks = complete_endpoint(rows, info, lock, seed_offset=seed_offset)
    if draws is None:
        reasons = [
            label + ": " + d["status"] for label, d in checks.items() if not d["strict_target_met"]
        ]
        require(reasons)
        return unavailable(header, "needs_review", reasons, MI=checks)
    if task in sens.RISKSETS or task == sens.COURSE:
        from m1_3843_variants import fit

        result = fit(task, rows, info, draws, counts)
    else:
        result = fit_completed(rows, info, draws, counts, include_rd_variance=include_rd_variance)
    return {**header, **result, "MI": checks}
