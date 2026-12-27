from math import isfinite
from ccw_d90_reporting import ARMS, MIN_ESS, MIN_TARGET_EVENTS
from run_ccw_rebuilt_weighted import require


def check_aggregate(obj):
    if isinstance(obj, dict):
        require(
            not {
                "person_trial_id",
                "patient_id",
                "people",
                "eligible_ids",
                "inputs",
                "features",
                "coefficients",
                "donor_id",
                "patient_rows",
                "completed_rows",
                "outcome_records",
                "endpoint_records",
                "mean_target_event_weight_min_max_across_MI",
                "mean_target_event_weight_in_interval",
            }.intersection(obj)
        )
        for item in obj.values():
            check_aggregate(item)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            check_aggregate(item)


def validate_inference(c, *, sequential=False):
    """Check the independent-person support gates again before any interval or P value is released."""
    if c["status"] != "supported":
        require(
            all(
                m.get("interval95") is None and m.get("P_two_sided") is None
                for m in c["metrics"].values()
            )
        )
        return
    arms = ("continuation", "discontinuation") if sequential else ARMS
    rd = "continuation_minus_discontinuation" if sequential else "risk_difference"
    metrics = c["metrics"]
    require(set(c["arms"]) == set(arms) and set(metrics) == {*arms, rd})
    for label in arms:
        arm = c["arms"][label]
        if sequential:
            ess, n = arm["original_person_weight_ESS"], arm["at_risk_people"]
            events = arm["interval_distinct_people_with_death"]
        else:
            ess, n, events = arm["ess"], arm["at_risk"], arm["target_events"]
            require(arm["ess_complete"] is True and arm.get("imputations_with_ESS", 5) == 5)
        require(
            ess is not None
            and len(ess) == 2
            and type(n) is int
            and type(events) is int
            and MIN_ESS <= ess[0] <= ess[1] <= n + 1e-7
            and events >= MIN_TARGET_EVENTS
        )
    for k, m in metrics.items():
        lo, hi = m["interval95"]
        require((-1 if k == rd else 0) <= lo <= m["point"] <= hi <= 1 and lo < hi)
    p = metrics[rd]["P_two_sided"]
    if not sequential:
        p = p["full_precision"]
    require(
        type(p) in (float, int)
        and isfinite(p)
        and 0 <= p <= 1
        and abs(metrics[rd]["point"] - (metrics[arms[0]]["point"] - metrics[arms[1]]["point"])) <= 1e-12
    )
