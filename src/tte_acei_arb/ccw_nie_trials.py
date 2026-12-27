from collections import Counter
from .ccw_rebuilt_calendar import followup_days

ACTIONS = ("dose", "no_dose", "unknown")


def trial_outcome(row, entry):
    """Use the study's original, death-independent EHR window and restart the trial clock."""
    calendar = followup_days(row["index_roster"]["AKI_day"], 365)
    obs = row["person_observation_by_horizon"]["365"]
    end = obs["nominal_window_end_day_after_AKI"]
    event = obs["source_resolved_exact_death_day_after_AKI"]
    selected = row["rebuilt_selected_death_day_after_AKI"]
    if (
        entry not in (1, 2)
        or not 0 <= end <= calendar
        or event != (selected if selected is not None and 1 <= selected <= end else None)
        or obs["observation_end_day_after_AKI"] != (end if event is None else event)
        or calendar < entry
        or (selected is not None and selected < entry)
    ):
        raise ValueError("Inconsistent trial entry or archived mortality window.")
    shift = entry - 1
    last = max(0, min(90, (end if event is None else event) - shift))
    observed = event - shift if event is not None and entry <= event <= shift + 90 else None
    return {"last": last, "event": observed, "admin": min(90, calendar - shift)}


def build_trials(rows, evidence):
    keys = [row["person_trial_id"] for row in rows]
    if len(set(keys)) != len(keys) or set(keys) != set(evidence):
        raise ValueError("Daily evidence does not match the archived cohort.")
    trials, d2_eligible = [], set()
    partitions = {1: Counter(), 2: Counter()}
    same_day_deaths = {1: Counter(), 2: Counter()}
    last_day_counts = {1: Counter(), 2: Counter()}
    d2_flow = Counter()
    for row in rows:
        key = row["person_trial_id"]
        daily = evidence[key]
        if set(daily) != {1, 2} or any(action not in ACTIONS for action in daily.values()):
            raise ValueError("Invalid daily treatment evidence.")
        death = row["rebuilt_selected_death_day_after_AKI"]
        hospital = row["rebuilt_D2_in_index_hospital_at_start"]
        if daily[1] != "dose":
            reason = "D1_stopped" if daily[1] == "no_dose" else "D1_treatment_unknown"
        elif death == 1:
            reason = "died_before_D2"
        elif followup_days(row["index_roster"]["AKI_day"], 2) < 2:
            reason = "after_administrative_end"
        elif hospital is not True:
            reason = "index_stay_ended" if hospital is False else "inpatient_status_unknown"
        else:
            reason = "eligible"
            d2_eligible.add(key)
        d2_flow[reason] += 1
        for entry in (1, 2) if reason == "eligible" else (1,):
            clock = trial_outcome(row, entry)
            if entry == 1:
                for horizon in (30, 90):
                    arch = row["person_observation_by_horizon"][str(horizon)]
                    if arch["observation_end_day_after_AKI"] != min(clock["last"], horizon) or arch[
                        "source_resolved_exact_death_day_after_AKI"
                    ] != (
                        clock["event"]
                        if clock["event"] is not None and clock["event"] <= horizon
                        else None
                    ):
                        raise ValueError("D1 trial fails mortality outcome replay.")
            action = daily[entry]
            trials.append({"id": key, "day": entry, "action": action, **clock})
            partitions[entry][action] += 1
            if clock["event"] == 1:
                same_day_deaths[entry][action] += 1
            if clock["event"] in (30, 90):
                last_day_counts[entry][str(clock["event"])] += 1

    def counts(group):
        return {str(entry): {a: group[entry][a] for a in ACTIONS} for entry in (1, 2)}

    return (
        trials,
        d2_eligible,
        {
            "unique_D1_people": len(rows),
            "D2_reentries": len(d2_eligible),
            "eligible_person_trials": len(trials),
            "D2_eligibility_partition": dict(d2_flow),
            "initial_decisions_by_entry_day": counts(partitions),
            "assignment_day_observed_deaths_by_decision": counts(same_day_deaths),
            "observed_deaths_on_trial_day_30_or_90": {
                str(k): dict(v) for k, v in last_day_counts.items()
            },
        },
    )
