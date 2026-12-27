from test_ccw_analysis_features import row as synthetic_row


def population():
    rows = []
    for key in range(1, 21):
        treated = key % 2 == 0
        r = synthetic_row(key, required=not treated)
        r["patient_id"] = f"synthetic-{key}"
        r["C0"].update(
            eligibility_group="inpatient_only",
            days_since_rasi_evidence=1,
            cci_no_age=None if key == 2 else 4,
        )
        person = r["person_observation_by_horizon"]["365"]
        # A death recorded on D91 belongs to the D2 trial only when observed.
        death = 91 if key in (1, 2) else None
        person.update(
            observation_end_day_after_AKI=death if death is not None else 100,
            exact_death_event=death is not None,
            source_resolved_exact_death_day_after_AKI=death,
            death_timing_unresolved=False,
        )
        rows.append(r)
    status = {k: {1: k % 2 == 0, 2: None if k % 3 == 0 else bool(k % 4)} for k in range(1, 21)}
    return rows, status, {k for k in status if status[k][1]}
