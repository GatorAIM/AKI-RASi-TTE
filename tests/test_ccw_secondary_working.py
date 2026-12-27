from tte_acei_arb import ccw_secondary_working as module

E, H = module._ARMS


def evidence(rows, *, horizon=30, fixed=False):
    return {
        "outcome": "recorded_secondary",
        "mode": "fixed_assessment" if fixed else "time_to_first",
        "horizon": horizon,
        "assessment_day": horizon if fixed else None,
        "ascertainment_model_supported": True,
        "ascertainment_assumption": "working_EHR_recorded_event_process",
        "people": {
            row["person_trial_id"]: {
                "risk_set": "eligible",
                "observation_end_day": horizon,
                "observation_end_reason": "administrative",
                "event_day": None,
                "competing_day": None,
                "target_death_order": "not_same_day",
                "terminal_treatment_order": {E: "not_same_day", H: "not_same_day"},
                "terminal_history_observed": {"H1": None, "H2": None},
                "assessment_complete": True if fixed else None,
                "assessment_positive": False if fixed else None,
            }
            for row in rows
        },
    }
