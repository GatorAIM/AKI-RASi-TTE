import m1_3843_endpoints as engine
import run_ccw_m1_3843_remaining as prior
import m1_mortality_3843_fit as primary
from m1_analysis_sens import Stratum, select_stratum
from run_ccw_rebuilt_weighted import require

LEVEL = "aki_stage_2_3"
OUTCOMES = {"mortality": (30, 90), "main_make90": (90,)}


def pooled_fit(name, rows, definition, lock, expected_n):
    days = OUTCOMES[name]
    engine.validate_frame(rows, definition, name)
    spec = Stratum("aki_stage", LEVEL, name, days)
    details, selected, info = select_stratum(spec, rows, definition, None)
    require(
        details["endpoint_eligible"] == expected_n
        and len(selected) == details["partition_counts"][LEVEL]
        and all(r["C0"]["aki_stage"] in (2, 3) for r in selected)
    )
    header = dict(details, analysis_task="pooled-aki23-" + name, patient_values_published=False)
    fit = engine.fit_selected(header, selected, info, lock)
    prior.check_aggregate(fit)
    require(
        fit["fit_status"] in ("completed", "unsupported", "needs_review")
        and tuple(c["horizon_days"] for c in fit["comparisons"]) == days
    )
    if fit["fit_status"] == "completed":
        require(
            fit["completed_dataset_fits"] == 5
            and set(fit["MI"]) == {primary.D2, primary.C0}
            and all(
                d["strict_target_met"] is True and d["completed_datasets"] == 5
                for d in fit["MI"].values()
            )
        )
    for c in fit["comparisons"]:
        require(
            c["baseline_n"] == expected_n
            and c["outcome"] == name
            and c["interval_start_day"]
            == (31 if name == "mortality" and c["horizon_days"] == 90 else 1)
        )
        prior.validate_inference(c)
    # No model payloads or individual records in the supplement.
    return {k: fit[k] for k in ("fit_status", "comparisons", "MI", "reasons") if k in fit}
