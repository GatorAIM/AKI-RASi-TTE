import m1_3843_endpoints as engine
import run_ccw_m1_3843_remaining as prior
import m1_mortality_3843_fit as primary
from run_ccw_rebuilt_weighted import require

CA, HA = "community_acquired_AKI", "hospital_acquired_AKI"
OFFSETS = {CA: 1000, HA: 2000}


def onset_lag(row):
    roster = row["index_roster"]
    admit, onset = roster["admission_day"], roster["AKI_day"]
    lag = row["C0"]["admission_to_AKI_days"]
    require(all(type(x) is int for x in (admit, onset, lag)) and lag == onset - admit and lag >= 0)
    return lag


def refit(level, rows, definition, lock):
    people = {str(r["person_trial_id"]): definition["people"][str(r["person_trial_id"])] for r in rows}
    require(len(people) == len(rows) and all((onset_lag(r) <= 1) == (level == CA) for r in rows))
    info = {**definition, "people": people, "horizons": [30]}
    header = {
        "analysis_task": "onset-" + level,
        "baseline_population": len(rows),
        "endpoint_eligible": len(rows),
        "horizons": [30],
        "outcome": "mortality",
        "patient_values_published": False,
    }
    if len(rows) < prior.MIN_ESS:
        fit = engine.unavailable(header, "insufficient_support", [engine.sens.ID_MINIMUM])
    else:
        fit = engine.fit_selected(
            header, rows, info, lock, seed_offset=OFFSETS[level], include_rd_variance=True
        )
    prior.check_aggregate(fit)
    require(fit["fit_status"] in ("completed", "insufficient_support", "unsupported", "needs_review"))
    if fit["fit_status"] == "completed":
        require(
            fit["completed_dataset_fits"] == 5
            and set(fit["MI"]) == {primary.D2, primary.C0}
            and all(
                d["strict_target_met"] is True and d["completed_datasets"] == 5
                for d in fit["MI"].values()
            )
            and sum(d["person_trials"] for d in fit["MI"].values()) == len(rows)
        )
    (c,) = fit["comparisons"]
    require(
        c["outcome"] == "mortality"
        and c["baseline_n"] == len(rows)
        and c["horizon_days"] == 30
        and c["interval_start_day"] == 1
        and (c["status"] == "supported") == ("rd_variance" in c)
    )
    prior.validate_inference(c)
    if c["status"] != "supported":
        # Keep the arm diagnostics and membership, but no unsupported effect estimates.
        for cell in c["metrics"].values():
            cell["point"] = None
    return {
        k: fit[k]
        for k in ("fit_status", "comparisons", "MI", "reasons", "completed_dataset_fits")
        if k in fit
    }
