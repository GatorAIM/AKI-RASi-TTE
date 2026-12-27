from ccw_d90_reporting import ARMS
from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_secondary_working import (
    CENSORED,
    WITHHOLD_RASI,
    _endpoint,
    _states,
    prepare_secondary_population,
)

DAYS = (30, 90)


def _policy_state(state, record, needs_day2):
    """Apply only the opportunity and terminal ordering rules of ccw_secondary_working._fit."""
    if needs_day2 != state["actual2"]:
        row = state["row"]
        updated = {
            **row,
            "risk_set_memberships": {
                **row["risk_set_memberships"],
                "actual_D2_decision_candidate": needs_day2,
            },
        }
        state = _states([updated])[row["person_trial_id"]]
    inpatient = state["row"]["rebuilt_D2_in_index_hospital_at_start"]
    require(not (state["live1"] and inpatient is True) and (not needs_day2 or inpatient is True))
    state["opportunity_observable"] = state["live1"] or inpatient is True
    terminal = record["first_terminal_day"]
    if terminal in (1, 2):
        for name in ("H1", "H2"):
            if record["terminal_history_observed"][name] is True:
                state[name] = True
        if (
            state["hold_disposition"] == CENSORED
            and state["hold_stop"] == terminal
            and record["terminal_treatment_order"][WITHHOLD_RASI] == "unclear"
        ):
            state["H" + str(terminal)] = False
    return state


def mortality_sets(rows, definition):
    """Count original people and strategy-compatible events on the archived clock."""
    pop = prepare_secondary_population(rows, definition, outcome="mortality")
    states = _states(rows)
    require(pop["supported"] and set(pop["eligible_ids"]) == set(states) and len(states) == len(rows))
    d2 = set(pop["actual_D2_ids"])
    cells = {"n": set(states)}
    for h in DAYS:
        for prefix in ("ehr", "c", "d", "risk_c", "risk_d"):
            cells[f"{prefix}{h}"] = set()
    for key, state in states.items():
        record = pop["endpoint_records"][key]
        st = _policy_state(state, record, key in d2)
        event = record["first_terminal_day"]
        require(event is None or record["first_terminal_type"] == "target")
        if event is not None and event <= 90:
            cells["ehr30" if event <= 30 else "ehr90"].add(key)
        for arm, prefix in zip(ARMS, ("c", "d"), strict=True):
            ep = _endpoint(st, record, arm, "event_first")
            if ep["target"] is not None and ep["target"] <= 90:
                require(event == ep["target"])
                cells[prefix + ("30" if event <= 30 else "90")].add(key)
            for h in DAYS:
                if ep["last"] >= h:
                    cells[f"risk_{prefix}{h}"].add(key)
    return cells
