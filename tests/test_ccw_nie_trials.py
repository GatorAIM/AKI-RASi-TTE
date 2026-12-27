from datetime import date


def person(k=1, death=None, end=180, inpatient=True, d0=date(2024, 1, 1)):
    def obs(h):
        e = min(h, end)
        d = death if death is not None and death <= e else None
        return {
            "nominal_window_end_day_after_AKI": e,
            "source_resolved_exact_death_day_after_AKI": d,
            "observation_end_day_after_AKI": d or e,
        }

    return {
        "person_trial_id": k,
        "rebuilt_selected_death_day_after_AKI": death,
        "rebuilt_D2_in_index_hospital_at_start": inpatient,
        "index_roster": {"AKI_day": d0.toordinal()},
        "person_observation_by_horizon": {str(h): obs(h) for h in (30, 90, 365)},
    }
