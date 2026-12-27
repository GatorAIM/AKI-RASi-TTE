from tte_acei_arb import ccw_rebuilt_fits as module
from tte_acei_arb.ccw_rebuilt_ehr_window import prepare_rebuilt_mortality_rows
from test_ccw_joint_mi_bootstrap import population
from test_ccw_rebuilt_working_calendar import typed
from test_ccw_secondary_working import evidence


def fixture():
    originals = [r for r in population() if not r["quarantined"]]
    proof = {}
    for row in originals:
        key = row["person_trial_id"]
        row["rebuilt_D2_in_index_hospital_at_start"] = True
        death = row["person_observation_by_horizon"]["365"]["source_resolved_exact_death_day_after_AKI"]
        proof[key] = {
            "person_trial_id": key,
            "selected_death_day_after_AKI": death,
            "validated_contact_days_after_AKI": {"SCr_specimen": [1, 365], "acute_admission": []},
            "verified_index_coverage_end_after_AKI": None,
        }
    rows, _ = prepare_rebuilt_mortality_rows(originals, proof, observation=module.OBSERVATION)
    definition = evidence(rows, horizon=365)
    definition.update(
        outcome="mortality", horizons=[30, 90, 180, 365], administrative_end_inclusive="2026-05-01"
    )
    for row in rows:
        key = row["person_trial_id"]
        day = row["person_observation_by_horizon"]["365"]["source_resolved_exact_death_day_after_AKI"]
        typed(definition["people"][key], event=day, terminal=day, kind="target" if day else None)
    return rows, definition
