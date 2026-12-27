"""In-memory entry points for analyses of harmonized study inputs."""

import m1_3843_endpoints as endpoints
from m1_3843_groups import make_groups
from m1_feasibility_counts import mortality_sets
from m1_mortality_3843_fit import DAYS, checked_flat, fit
from m1_mortality_3843_impute import impute
from m1_s1_s5_cohorts import select_cohort
from run_ccw_m1_3843_remaining import check_aggregate
from run_ccw_m1_nie_trim import analyze as sequential_models
from run_ccw_m1_s1_s5 import fit_selected
from run_ccw_rebuilt_weighted import require
from specification import input_domains


def primary_mortality(rows, definition):
    """Fit the primary model, stopping before weighting if imputation fails."""
    endpoints.validate_frame(rows, definition, "mortality")
    definition = {**definition, "horizons": list(DAYS)}
    _, groups = make_groups(rows, definition, input_domains())
    flat = checked_flat(rows, definition, groups)
    draws, diagnostics = {}, {}
    for name, group in groups.items():
        draws[name], diagnostics[name] = impute(group)
        if draws[name] is None:
            return {"status": "needs_review", "MI": diagnostics}
    result = {**fit(rows, definition, groups, flat, draws), "MI": diagnostics}
    check_aggregate(result)
    return result


def endpoint(name, rows, definition):
    """Fit one of the 11 study outcomes using its own risk set."""
    require(name == definition["outcome"] and name in endpoints.HORIZONS)
    if name == "mortality":
        return primary_mortality(rows, definition)
    return endpoints.analyze("formal", name, rows, definition, input_domains())


def mortality_scenario(scenario, rows, definition, *, connection=None, approved_counts=None):
    """Refit a clinical sensitivity analysis. Mask event and risk counts by default."""
    endpoints.validate_frame(rows, definition, "mortality")
    selected = select_cohort(scenario, rows, connection)
    ids = {row["person_trial_id"] for row in selected}
    require(len(ids) == len(selected) and bool(ids))
    evidence = {str(k): definition["people"][str(k)] for k in ids}
    info = {**definition, "people": evidence, "horizons": list(DAYS)}
    endpoints.validate_frame(selected, info, "mortality")
    original, current = mortality_sets(rows, definition), mortality_sets(selected, info)
    require(all(members == original[key] & ids for key, members in current.items()))
    counts = {key: len(members) for key, members in current.items()}
    if approved_counts is None:
        approved_counts = {key: value if key == "n" else None for key, value in counts.items()}
    require(approved_counts.keys() == counts.keys())
    result = fit_selected(selected, info, input_domains(), counts, approved_counts)
    check_aggregate(result)
    return result


def sequential_mortality(rows, daily):
    """Return both weight specifications and identify the reported contrast at each horizon."""
    output = sequential_models(rows, daily)
    variants = {30: "truncated", 90: "original"}
    selected = [
        item for item in output["comparisons"] if item["variant"] == variants[item["horizon_days"]]
    ]
    require([item["horizon_days"] for item in selected] == [30, 90])
    return {**output, "reported_comparisons": selected}
