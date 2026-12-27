import m1_3843_groups as groups
import m1_mortality_3843_fit as model
import m1_s1_s5_report as report
import run_ccw_m1_3843_remaining as prior
from run_ccw_rebuilt_weighted import require


def compact_mi(d):
    metrics = d["MCMC"] or {}
    passed = d["strict_target_met"]
    if passed:
        require(
            d["completed_datasets"] == model.M
            and d["observed_values_preserved"] is True
            and (
                metrics.get("strict_target_met") is True
                if d["model_fitted"]
                else d["reason"] in ("no_missing", "empty_population")
            )
        )
    return dict(
        status=d["status"],
        attempts=len(d["attempts"]),
        passed=passed,
        max_rhat=metrics.get("maximum_Rhat"),
        min_bulk_ess=metrics.get("minimum_bulk_ESS"),
        complete=metrics.get("all_monitored_parameters_have_metrics", False),
    )


def compact_comparison(c, weights, actual, authorized):
    # Check the private counts before applying any public mask. No event-weight means or extrema.
    prior.validate_inference(c)
    h = c["horizon_days"]
    require(c["outcome"] == "mortality" and c["baseline_n"] == actual["n"])
    result = dict(
        day=h, interval_start=c["interval_start_day"], status=c["status"], arms={}, metrics=None, p=None
    )
    for arm, prefix in zip(model.ARMS, ("c", "d"), strict=True):
        a = c["arms"][arm]
        key = prefix + str(h)
        require(a["at_risk"] == actual["risk_" + key] and a["target_events"] == actual[key])
        distribution = weights[arm]["at_risk_by_horizon"][str(h)]
        visible_n = authorized["risk_" + key]
        result["arms"][arm] = dict(
            at_risk=visible_n,
            events=authorized[key],
            ess=a["ess"] if visible_n and visible_n >= report.audit.MIN_CELL else None,
            p99=distribution["P99"]
            if distribution and visible_n and visible_n >= report.MIN_ESS
            else None,
        )
    if c["status"] == "supported":
        result["metrics"] = {k: [v["point"], *v["interval95"]] for k, v in c["metrics"].items()}
        result["p"] = c["metrics"]["risk_difference"]["P_two_sided"]["full_precision"]
    return result


def fit_selected(rows, definition, lock, actual, authorized):
    require(
        model.DAYS == report.DAYS
        and model.M == 5
        and model.ARMS == report.ARMS
        and (prior.MIN_ESS, prior.MIN_TARGET_EVENTS) == (report.MIN_ESS, report.MIN_EVENTS)
        and model.ORDER == "event_first"
        and len(rows) == actual["n"] == authorized["n"]
        and all(v is None or v == actual[k] for k, v in authorized.items())
    )
    # Auxiliary hazards, site contrasts and donor pools are recomputed in this subset.
    initial, strata = groups.make_groups(rows, definition, lock)
    del initial  # Use the mortality-specific 38/43 projection below.
    flat = model.checked_flat(rows, definition, strata)
    result = dict(
        status="mi_needs_review",
        baseline_n=len(rows),
        MI={},
        completed_dataset_fits=0,
        comparisons=[],
        D3_abs_smd=None,
    )
    draws = {}
    for name in report.GROUPS:
        draws[name], diag = groups.impute_checked(strata[name])
        require(
            diag["group"] == name
            and diag["D0_minimum_method"] == "conditional_donor"
            and diag["person_trials"] == len(strata[name]["inputs"])
            and diag["D1_mean_SBP_intercept"]
            == ("common_across_all_sites" if name == model.D2 else "not_applicable")
        )
        result["MI"][name] = compact_mi(diag)
        report.check_mi(result["MI"][name])
        if draws[name] is None:
            require(not diag["strict_target_met"])
            return result
        require(diag["strict_target_met"] and len(draws[name]) == model.M)
    fitted = model.fit(rows, definition, strata, flat, draws)
    require(fitted["completed_dataset_fits"] == model.M and fitted["weights_fitted"] is True)
    result["comparisons"] = [
        compact_comparison(c, fitted["weight_distribution"], actual, authorized)
        for c in fitted["comparisons"]
    ]
    balance = fitted["D3_balance"]
    require(
        balance["baseline_people_each_arm"] == len(rows)
        and balance["imputed_datasets"] == model.M
        and [r["key"] for r in balance["rows"]] == report.DOMAIN_KEYS
    )
    result["D3_abs_smd"] = {
        r["key"]: [r["before"], r["after"]] for r in [*balance["rows"], balance["diagnostic"]]
    }
    result["completed_dataset_fits"] = model.M
    result["status"] = (
        "supported"
        if all(c["status"] == "supported" for c in result["comparisons"])
        else "needs_review"
    )
    return result
