from math import isfinite
from ccw_d90_reporting import ARMS, public_comparison
from ccw_rebuilt_inference_table import METRICS, _cluster_cell
from m1_mortality_3843_balance import summarize_balance
from run_ccw_rebuilt_weighted import public_point_summary, require
from tte_acei_arb import ccw_m1_features as m1
from tte_acei_arb import ccw_secondary_bootstrap as engine
from tte_acei_arb.ccw_analysis_features import baseline_predictors
from tte_acei_arb.ccw_d90_balance import pool_tables
from tte_acei_arb.ccw_expanded_cluster import pool_cluster
from tte_acei_arb.ccw_expanded_core_scope import EXPANDED_IMPUTATIONS as M
from tte_acei_arb.ccw_rebuilt_fits import MODEL_SPEC, OBSERVATION, _aggregate_support
from tte_acei_arb.ccw_secondary_working import fit_completed_secondary, prepare_secondary_population

DAYS = (30, 90)
ORDER = "event_first"
QUANTILES = ("min", "P1", "P25", "P50", "P75", "P99", "max")
D2 = "endpoint_D2_required"
C0 = "endpoint_C0_only"


def checked_flat(rows, definition, groups):
    """Reconcile the prepared endpoint with the two full, unmasked imputation populations."""
    require(
        definition["outcome"] == "mortality"
        and tuple(definition["horizons"]) == DAYS
        and definition["horizon"] == 365
        and definition["mode"] == "time_to_first"
        and definition["administrative_end_inclusive"] == MODEL_SPEC["administrative_end_inclusive"]
        and all(
            row["quarantined"] is False
            and row["mortality_observation_method"] == OBSERVATION
            and "rebuilt_D2_in_index_hospital_at_start" in row
            for row in rows
        )
    )
    m1.assert_m1_rows(rows)
    pop = prepare_secondary_population(rows, definition, outcome="mortality")
    require(
        pop["supported"]
        and set(groups) == {D2, C0}
        and len(set(pop["eligible_ids"])) == len(rows) == len(pop["eligible_ids"])
    )
    _, flat = engine._selected(rows, pop)
    lag = set(pop["actual_D2_ids"])
    for name, group in groups.items():
        inputs = group["inputs"]
        ids = {r["person_trial_id"] for r in inputs}
        require(
            group["group_name"] == name
            and len(ids) == len(inputs)
            and ids == (lag if name == D2 else set(flat) - lag)
        )
        for source in inputs:
            original = flat[source["person_trial_id"]]
            require(
                source["site"] == original["site"]
                and all(source[t] == original[t] for t in group["targets"])
            )
    # Neither an observed nor an imputed D1 minimum may reach any fitted model.
    for row in flat.values():
        del row["sbp_min_d1"]
        row[m1.MORTALITY_3843] = True
    numeric, categories = baseline_predictors(flat.values())
    lag_num, lag_cat = m1.lag_domain(next(iter(flat.values())))
    for group in groups.values():
        require(
            tuple(group["d1_domains"]) == numeric + categories
            and tuple(group["d2_domains"]) == numeric + categories + lag_num + lag_cat
            and len(numeric + categories) == 38
            and len(lag_num + lag_cat) == 5
        )
    return flat


def complete(flat, groups, draws, index):
    """Retain original categorical coding. Never copy the imputation auxiliaries into a weight model."""
    result = {}
    for name, group in groups.items():
        targets = group["targets"]
        require(len(draws[name]) == M)
        for original, completed in zip(group["inputs"], draws[name][index], strict=True):
            k = original["person_trial_id"]
            require(
                k not in result
                and completed["person_trial_id"] == k
                and completed["site"] == original["site"]
                and all(
                    isfinite(completed[t])
                    and completed[t] > 0
                    and (original[t] is None or original[t] == completed[t])
                    for t in targets
                )
            )
            row = {**flat[k], **{t: completed[t] for t in targets}}
            require(
                row["sbp_min_d0"] <= row["sbp0"]
                and "sbp_min_d1" not in row
                and all(
                    (row[t] is not None) == (name == D2)
                    for t in ("sbp1", "k1", "scr1", *m1.LAG_CATEGORIES)
                )
            )
            result[k] = row
    require(result.keys() == flat.keys())
    return result


def weight_ranges(support):
    result = {}
    for arm in ARMS:
        weights = [s["by_strategy"][arm]["weight_support"] for s in support]
        require(len(weights) == M and len({w["used_person_days"] for w in weights}) == 1)

        def summarize(vectors):
            if any(q is None for q in vectors):
                require(all(q is None for q in vectors))
                return None
            require(
                all(
                    len(q) == len(QUANTILES)
                    and sorted(q) == q
                    and all(isfinite(x) and x > 0 for x in q)
                    for q in vectors
                )
            )
            return {key: [min(xs), max(xs)] for key, xs in zip(QUANTILES, zip(*vectors), strict=True)}

        result[arm] = {
            "used_person_days": weights[0]["used_person_days"],
            "D1_D90_person_days": summarize(
                [w["weight_quantiles_0_1_25_50_75_99_100"] for w in weights]
            ),
            "at_risk_by_horizon": {
                str(day): summarize([w["at_risk_quantiles_by_day"][str(day)] for w in weights])
                for day in DAYS
            },
        }
    return result


def pooled_report(compact, clusters, support, balances, n):
    require(
        len(compact) == len(clusters) == len(support) == len(balances) == M
        and all(s["clusters"] == n for s in clusters)
    )
    results = engine._pool(compact, DAYS, expected_imputations=M)
    pooled = pool_cluster(clusters, DAYS, M)
    diag = public_point_summary(
        {"baseline_counts": {"eligible": n}, "completed_fit_diagnostics": support}, expanded=True
    )
    comparisons = []
    for h in DAYS:
        day = str(h)
        points = {a: results["by_strategy"][a]["horizon_risks"][day] for a in ARMS}
        points["risk_difference"] = results["risk_differences"][day]
        cells = {k: _cluster_cell(k, points[k], pooled[day][k], None) for k in METRICS}
        comp = public_comparison("mortality", h, diag, cells)
        for arm in ARMS:
            # The legacy fields refer to all used person-days. The new table
            # labels separate day-specific and full-period distributions.
            comp["arms"][arm].pop("weight_quantiles")
            comp["arms"][arm].pop("p99")
            require(comp["arms"][arm]["competing_events"] == 0)
        comparisons.append(comp)
    balance = summarize_balance(pool_tables(balances))
    require(balance["baseline_people_each_arm"] == n)
    return {
        "comparisons": comparisons,
        "weight_distribution": weight_ranges(support),
        "D3_balance": balance,
        "completed_dataset_fits": M,
        "weights_fitted": True,
        "status": "completed"
        if all(c["status"] == "supported" for c in comparisons)
        else "needs_review",
    }


def fit(rows, definition, groups, flat, draws, progress=None):
    signature = None
    compact, clusters, support, balances = [], [], [], []
    for idx in range(M):
        if progress:
            progress(f"CCW_mortality_{idx + 1}_of_{M}")
        features = complete(flat, groups, draws, idx)
        aggregate, private = fit_completed_secondary(
            rows,
            features,
            definition,
            outcome="mortality",
            tie_order=ORDER,
            horizons=DAYS,
            ridge=MODEL_SPEC["ridge_penalty"],
            return_private=False,
            cluster_inference=True,
            decision_table=True,
        )
        require(
            not private
            and aggregate["eligible_person_trials"] == len(flat)
            and aggregate["required_D2_person_trials"] == len(groups[D2]["inputs"])
        )
        compact.append(engine._compact(aggregate, DAYS, ORDER))
        current = engine._signature(aggregate)
        require(signature is None or signature == current)
        signature = current
        for name, d in aggregate["model_diagnostics"].items():
            if "numeric_predictors" in d:
                expected = (
                    43
                    if name in {"HOLD_O2", "HOLD_no_dose_D2", "EARLY_O2_D3", "EARLY_initiate_D2"}
                    else 38
                )
                require(d["numeric_predictors"] + d["categorical_predictors"] == expected)
        clusters.append(aggregate["paired_cluster_summary"])
        support.append(_aggregate_support(idx + 1, ORDER, aggregate, DAYS))
        balances.append(aggregate["decision_table"])
    if progress:
        progress("pool_38_43")
    return pooled_report(compact, clusters, support, balances, len(flat))
