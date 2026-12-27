from tte_acei_arb.ccw_rebuilt_fit_evidence import compile_evidence
from test_ccw_expanded_adjustment import expanded_fixture
from test_ccw_rebuilt_fit_frame import fixed, strategy


def make_fixture():
    rows, _ = expanded_fixture()
    strategies, visits, kidney, mace = {}, {}, {}, {}
    for r in rows:
        k = r["person_trial_id"]
        death = r["person_observation_by_horizon"]["365"]["source_resolved_exact_death_day_after_AKI"]
        dose = r["original_source_pair"]["early_rasi"]["first_qualifying_dose_day_after_AKI"]
        strategies[str(k)] = strategy(death=death, dose=dose, span=3)
        r["rebuilt_selected_death_day_after_AKI"] = death
        r["rebuilt_verified_index_span_after_AKI"] = 3
        visits[k] = [25, 50, 75]
        kidney[k] = fixed(event=90 if k % 4 == 0 else None)
        kidney[k]["lab_assessment_complete"] = True
        kidney[k]["lab_assessment_positive"] = k % 4 == 0
        mace[k] = {}
    defn, _ = compile_evidence(
        rows,
        strategies,
        mace,
        {"main_make90": {"horizon": 90, "label": "MAKE90", "by_stay": kidney}},
        {},
        visits,
        expanded_analysis=True,
    )
    return rows, defn["main_make90"]
