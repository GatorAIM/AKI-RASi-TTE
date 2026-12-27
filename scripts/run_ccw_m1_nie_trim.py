import m1_3843_nie
from m1_mortality_3843_fit import DAYS, M
from m1_nie_ess import MIN_CELL
from m1_nie_trim import ARMS, PERIODS, PairedAudit
import run_ccw_m1_3843_remaining as prior
from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_nie_estimator import pool_completed

COUNTS = (
    "at_risk_people",
    "at_risk_trials",
    "interval_distinct_people_with_death",
    "interval_death_trials",
)


def compare(original, trimmed, support):
    """Preserve the historical horizon test. Flag earlier low ESS separately for both versions."""
    require(len(support) == M and len(original) == len(trimmed) == len(DAYS))
    rows = []
    for day, a, b in zip(DAYS, original, trimmed, strict=True):
        require(a["horizon_days"] == b["horizon_days"] == day)
        for arm in ARMS:
            x, y = a["arms"][arm], b["arms"][arm]
            require(all(x[k] == y[k] for k in COUNTS))
            require(all(x[k] == 0 or x[k] >= MIN_CELL for k in COUNTS))
        for name, c in (("original", a), ("truncated", b)):
            prior.validate_inference(c, sequential=True)
            minimum = {
                arm: min(
                    draw[arm]["periods"][f"{start}-{end}"][name]["minimum"]
                    for draw in support
                    for start, end in PERIODS
                    if end <= day
                )
                for arm in ARMS
            }
            rows.append(
                {
                    "variant": name,
                    "horizon_days": day,
                    "status": c["status"],
                    "reasons": c["reasons"],
                    "arms": c["arms"],
                    "metrics": c["metrics"],
                    "minimum_ESS_since_entry": minimum,
                    "all_days_ESS_at_least_100": min(minimum.values()) >= 100,
                }
            )
    return rows


def analyze(rows, daily):
    import m1_nie_drivers as drivers
    import m1_nie_trim_balance as balance

    audit = PairedAudit()
    replay = m1_3843_nie.fit(rows, daily, audit=audit)
    require(replay["status"] == "completed")
    trimmed = pool_completed(audit.fits, horizons=DAYS)
    require(trimmed["status"] == "completed")
    comparisons = compare(replay["comparisons"], trimmed["comparisons"], audit.support)
    return {
        "comparisons": comparisons,
        "support_across_MI": audit.support,
        "drivers": drivers.summarize(audit.drivers),
        "balance": balance.summarize(audit.balance),
        "truncation": {
            "percentiles": [1, 99],
            "method": "linear",
            "unit": "active_trial_entry",
            "by": ["imputation", "strategy", "trial_day"],
            "combined_entry_days": True,
            "weight": "cumulative_product",
        },
        "inference": "original_person_cluster_conditional_on_fitted_weights_and_cutoffs_Rubin_5",
        "minimum_horizon_ESS_per_arm": 100,
        "minimum_distinct_interval_deaths_per_arm": 10,
        "post_diagnostic_sensitivity": True,
    }
