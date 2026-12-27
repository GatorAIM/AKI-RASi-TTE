from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_expanded_fit_frame import prepare_index_rrt_d90
from tte_acei_arb.ccw_exposure import WITHHOLD_RASI
from tte_acei_arb.ccw_rebuilt_calendar import ADMINISTRATIVE_END_ORDINAL
from tte_acei_arb.ccw_rebuilt_fit_evidence import build_person
from tte_acei_arb.ccw_secondary_evidence import attach_procedure_uncertainty


def _rebuild(rows, original, cohort, procedures):
    """Replay every D365 person against the archived definition before capping D90."""
    raw, strategy = {}, {}
    for row in rows:
        key = row["person_trial_id"]
        day0 = row["index_roster"]["AKI_day"]
        prior = original["people"][str(key)]
        hold = row["original_source_pair"][WITHHOLD_RASI]
        end = min(day0 + 365, ADMINISTRATIVE_END_ORDINAL)
        # Reproduce the archived index-stay delivery rule, then check each person's full
        # endpoint against its immutable original below before deriving the D90 result.
        first = min(
            (
                px["day"] - day0
                for px in procedures[key]["procedure_records"]
                if px["family"] == "krt"
                and px["exact_index"]
                and px["status"] == "supported"
                and day0 < px["day"] <= end
            ),
            default=None,
        )
        raw[key] = {
            "risk_set": prior["risk_set"],
            "assessment_complete": False,
            "event_day": first,
        }
        strategy[str(key)] = {
            "verified_index_coverage_end_after_AKI": row["rebuilt_verified_index_span_after_AKI"],
            "selected_death_day_after_AKI": row["rebuilt_selected_death_day_after_AKI"],
            "strategy_stops": row["rebuilt_strategy_stops"],
            "first_qualifying_dose_day_after_AKI": hold["first_qualifying_dose_day_after_AKI"],
            "first_withholding_disposition": {
                "status": hold["grace_disposition"],
                "day": hold["stop_or_grace_end_day_after_AKI"],
            },
        }
    attach_procedure_uncertainty(
        {"inpatient_rrt": {"by_stay": raw, "horizon": 365}}, cohort, procedures
    )
    for row in rows:
        key = row["person_trial_id"]
        replay = build_person(
            row,
            strategy[str(key)],
            raw[key],
            "inpatient_rrt",
            365,
            row["rebuilt_independent_ambulatory_days_after_AKI"],
        )
        require(replay == original["people"][str(key)])
    return prepare_index_rrt_d90(rows, strategy, raw, original)


CKD_FIELD = "sensitivity_baseline_ckd_stratum"
