from copy import deepcopy
from test_m1_mi_3843_inputs import groups, lock, expanded_fixture, attach, mortality_pilot_group
from test_ccw_rebuilt_working_calendar import typed
import m1_mortality_3843_fit as mf


def fixture(repeats=1):
    source, definition = expanded_fixture()
    attach(source)
    rows, people = [], {}
    for i in range(repeats):
        for original in source:
            r = deepcopy(original)
            orig_id = r["person_trial_id"]
            k = len(rows) + 1
            r.update(person_trial_id=k, patient_id=f"synthetic-person-{k}")
            item = deepcopy(definition["people"][orig_id])
            # Set deaths on exactly the last day of each interval. The first
            # six subjects numbered 7 through 12 receive neither dose.
            day = 30 if i in (1, 2) else 90 if i in (3, 4) else None
            if i == 5 and 7 <= orig_id <= 12:
                day = 30
            if day:
                for h, facts in r["person_observation_by_horizon"].items():
                    if int(h) >= day:
                        facts.update(
                            source_resolved_exact_death_day_after_AKI=day,
                            exact_death_event=True,
                            observation_end_day_after_AKI=day,
                            observation_end_reason="event",
                        )
                typed(item, event=day, terminal=day, kind="target")
            rows.append(r)
            people[k] = item
    definition.update(people=people, horizons=[30, 90])
    _, _, decisions = groups()
    d2, c0, _ = lock.project_groups(
        *(mortality_pilot_group(rows, definition, name) for name in (mf.D2, mf.C0)), decisions
    )
    return rows, definition, {mf.D2: d2, mf.C0: c0}


def synthetic_draws(group):
    draw = deepcopy(group["inputs"])
    for row in draw:
        for name in group["targets"]:
            if row[name] is None:
                row[name] = 95.0 if name == "sbp_min_d0" else 125.0
    return [draw] * 5
