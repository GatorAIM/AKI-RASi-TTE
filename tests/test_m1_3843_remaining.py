from test_ccw_expanded_adjustment import expanded_fixture
from test_ccw_rebuilt_fit_frame import fixed, raw, strategy, compile_evidence
from test_m1_mi_3843_inputs import attach
from tte_acei_arb.ccw_expanded_fit_frame import prepare_index_rrt_d90
from tte_acei_arb.ccw_rebuilt_fit_evidence import ASSESS
import m1_3843_endpoints as e


def synthetic_panel():
    rows, _ = expanded_fixture()
    attach(rows)
    strategies, visits, kidney, mace = {}, {}, {}, {}
    for name in e.FORMAL[4:]:
        h = max(e.INVENTORY[name])
        kidney[name] = dict(label=name, horizon=h, by_stay={})
    for row in rows:
        k = row["person_trial_id"]
        death = row["person_observation_by_horizon"]["365"]["source_resolved_exact_death_day_after_AKI"]
        dose = row["original_source_pair"]["early_rasi"]["first_qualifying_dose_day_after_AKI"]
        strategies[str(k)] = strategy(death=death, dose=dose, span=3)
        strategies[str(k)]["person_trial_id"] = k
        row.update(
            patient_id=f"synthetic-{k}",
            rebuilt_selected_death_day_after_AKI=death,
            rebuilt_verified_index_span_after_AKI=3,
        )
        row["index_roster"]["discharge_day"] = row["index_roster"]["AKI_day"] + 3
        row["full_index_live_exit_evidence"] = {
            "live_exit_contact_accepted": True,
            "strict_full_INDEX_live_exit_confirmed": True,
            "discharge_day": row["index_roster"]["discharge_day"],
        }
        visits[k] = [25, 50, 75]
        mace[k] = {"mi": 12} if k in (4, 7) else {}
        for name, data in kidney.items():
            if name in ASSESS:
                item = fixed(event=data["horizon"] if k % 4 == 0 else None)
                item.update(lab_assessment_complete=True, lab_assessment_positive=k % 4 == 0)
            else:
                item = raw(event=3 if k % 4 == 0 else None)
            data["by_stay"][k] = item
    panel, _ = compile_evidence(rows, strategies, mace, kidney, {}, visits, expanded_analysis=True)
    panel["inpatient_rrt"] = prepare_index_rrt_d90(
        rows, strategies, kidney["inpatient_rrt"]["by_stay"], panel["inpatient_rrt"]
    )["definition"]
    return rows, panel
