from copy import deepcopy

E, H = "early_rasi", "withhold_rasi"


def row(key, *, dose=None, death=None, gap=None, live1=False, last=365, quarantine=False):
    actual2 = dose != 1 and gap != 1 and not live1 and death != 1
    a1 = (
        "qualifying_D1_record_present"
        if dose == 1
        else "D1_exposure_unresolved"
        if gap == 1 or live1
        else "D1_exposure_unresolved_before_death"
        if death == 1
        else "assessable_no_qualifying_D1_record"
    )

    def endpoint(disposition, stop, reason="synthetic"):
        return {
            "grace_disposition": disposition,
            "stop_or_grace_end_day_after_AKI": stop,
            "stop_reason": reason,
            "first_qualifying_dose_day_after_AKI": dose,
        }

    if gap:
        hold = endpoint("unresolved", gap)
    elif dose:
        hold = endpoint("artificial_censor", dose)
    elif death in (1, 2):
        hold = endpoint("death", death)
    elif live1:
        hold = endpoint("unresolved", 1)
    else:
        hold = endpoint("strategy_compatible", 3)
    early = (
        endpoint("death", death)
        if death in (1, 2)
        else endpoint(
            "strategy_compatible", 1, "hospital_opportunity_D1_live_discharge_no_D2_requirement"
        )
        if live1
        else endpoint("strategy_compatible", dose)
        if dose
        else endpoint("unresolved", gap)
        if gap
        else endpoint("artificial_censor", 3)
    )
    return {
        "person_trial_id": key,
        "quarantined": quarantine,
        "person_observation_by_horizon": {
            "365": {
                "source_resolved_exact_death_day_after_AKI": death,
                "observation_end_day_after_AKI": None
                if quarantine
                else min(death, 365)
                if death is not None
                else last,
            }
        },
        "original_source_pair": {E: deepcopy(early), H: deepcopy(hold)},
        "new_policy_pair": {E: deepcopy(early), H: deepcopy(hold)},
        "source_A1_recorded_state": a1,
        "risk_set_memberships": {"actual_D2_decision_candidate": actual2},
        "O2_history_observed_when_required": (gap != 2) if actual2 else None,
    }
