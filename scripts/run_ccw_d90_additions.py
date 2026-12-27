from ccw_d90_reporting import public_comparison
from ccw_rebuilt_inference_table import METRICS, _cluster_cell
from run_ccw_rebuilt_weighted import public_point_summary, require
from tte_acei_arb.ccw_d90_balance import pool_tables
from tte_acei_arb.ccw_expanded_cluster import pool_cluster
from tte_acei_arb.ccw_expanded_core_scope import EXPANDED_IMPUTATIONS
from tte_acei_arb.ccw_rebuilt_fits import _aggregate_support

HORIZONS = (30, 90)


def collect(target, index, order, fit):
    require(
        index == len(target["clusters"]) + len(target["failed_draws"]) + 1
        and order == "event_first"
        and fit["outcome"] == "mortality"
    )
    if fit["status"] == "failed":
        target["failed_draws"].append(index)
        return
    require(fit["status"] == "completed")
    target["clusters"].append(fit["paired_cluster_summary"])
    target["balance"].append(fit["decision_table"])
    target["support"].append(_aggregate_support(index, order, fit, HORIZONS))


def summarize_model(data, baseline_counts):
    d = public_point_summary(
        {"baseline_counts": baseline_counts, "completed_fit_diagnostics": data["support"]},
        expanded=True,
    )
    pooled = pool_cluster(data["clusters"], HORIZONS, EXPANDED_IMPUTATIONS)
    comparisons = []
    for day in HORIZONS:
        cells = pooled[str(day)]
        comparisons.append(
            public_comparison(
                "mortality",
                day,
                d,
                {k: _cluster_cell(k, cells[k]["point"], cells[k], None) for k in METRICS},
            )
        )
    return {
        "comparisons": comparisons,
        "D3_balance": pool_tables(data["balance"]),
        "weight_support_through_D90": d["reference_weight_support"]["event_first"],
    }
