import math
from tte_acei_arb.ccw_rebuilt_inventory import INVENTORY as INVENTORY

ORDERS = ("event_first", "censor_first")
METRICS = ("early_rasi", "withhold_rasi", "risk_difference")
ERROR = "Invalid or mismatched rebuilt aggregate evidence."


def require(condition):
    if not condition:
        raise ValueError(ERROR)


CLUSTER_LIMITATIONS = {
    "point_metric_unsupported",
    "boundary_risk",
    "degenerate_cluster_variance",
    "insufficient_clusters",
}


def _cluster_cell(metric, point, raw, unavailable):
    cell = {"point": point, "standard_error": None, "interval95": None, "reason": unavailable}
    if metric == "risk_difference":
        cell["P_two_sided"] = None
    if unavailable:
        return cell
    require(type(raw) is dict and set(raw) == set(cell))
    estimate, se, limits, reason = (raw[k] for k in ("point", "standard_error", "interval95", "reason"))
    if point is None:
        require(estimate is None and reason == "point_metric_unsupported")
    else:
        require(
            type(estimate) in (int, float)
            and abs(estimate - point) <= 1e-12
            and reason != "point_metric_unsupported"
        )
    if reason is not None:
        require(
            reason in CLUSTER_LIMITATIONS
            and se is None
            and limits is None
            and raw.get("P_two_sided") is None
        )
        cell["reason"] = reason
        return cell
    require(type(se) in (int, float) and math.isfinite(se) and se > 0)
    require(
        type(limits) is list
        and len(limits) == 2
        and all(type(v) in (int, float) and math.isfinite(v) for v in limits)
    )
    lower = -1.0 if metric == "risk_difference" else 0.0
    require(lower <= limits[0] <= point <= limits[1] <= 1.0 and limits[0] < limits[1])
    cell.update(standard_error=se, interval95=list(limits))
    if metric == "risk_difference":
        p = raw["P_two_sided"]
        require(type(p) in (int, float) and 0 <= p <= 1)
        cell["P_two_sided"] = {"full_precision": p, "display_p": "<0.001" if p < 0.001 else f"{p:.3f}"}
    else:
        require(0 < point < 1)
    return cell
