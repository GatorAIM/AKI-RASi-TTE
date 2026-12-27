from itertools import islice
from .ccw_rebuilt_fit_evidence import build_person, require

ROSTER_GROUPS = {"prior_only", "both", "inpatient_only"}
SCAN_BLOCK = 10000


def _person_blocks(cohort, limit):
    require(type(limit) is int and limit > 0)
    stream = iter(sorted(cohort.items(), key=lambda item: item[1][0]))
    while block := dict(islice(stream, limit)):
        yield block


def add_eligibility_history(c0, stay, group, evidence, dose):
    """Use only the last qualifying pre-AKI record; keep its actual-dose status distinct."""
    admit, onset = stay[3], stay[5]
    require(group in ROSTER_GROUPS and type(evidence) is int and evidence < onset)
    require(type(c0["admission_to_AKI_days"]) is int and c0["admission_to_AKI_days"] == onset - admit)
    if group == "prior_only":
        # A prescription which overlaps the preadmission coverage window can predate it.
        require(
            evidence < admit and (dose is None or type(dose) is int and admit - 30 <= dose <= evidence)
        )
    else:
        require(admit <= evidence and type(dose) is int and dose == evidence)
    c0.update(
        eligibility_group=group,
        days_since_rasi_evidence=onset - evidence,
        days_since_recorded_rasi_dose=None if dose is None else onset - dose,
    )


def prepare_index_rrt_d90(rows, strategy, raw_by_stay, original):
    """Count original D1 risk-set members before cloning, and construct a genuine D90 frame."""
    require(
        original["horizon"] == 365 and original["horizons"] == [365] and original["index_stay_only"]
    )
    people = {}
    counts = {
        "D1_originals": len(rows),
        "baseline_eligible": 0,
        "first_recorded_D1_D90": 0,
        "first_recorded_D91_D365": 0,
        "no_recorded_first_RRT_through_D365": 0,
        "first_target_terminal_D91_D365_before_strategy": 0,
    }
    for row in rows:
        key = row["person_trial_id"]
        raw = raw_by_stay[key]
        previous = original["people"][str(key)]
        require(raw["risk_set"] == previous["risk_set"])
        next_item = build_person(
            row,
            strategy[str(key)],
            raw,
            "inpatient_rrt",
            90,
            row["rebuilt_independent_ambulatory_days_after_AKI"],
        )
        require(next_item["risk_set"] == previous["risk_set"])
        people[str(key)] = next_item
        if raw["risk_set"] != "eligible":
            continue
        day = raw["event_day"]
        require(day is None or type(day) is int and 1 <= day <= 365)
        counts["baseline_eligible"] += 1
        if day is None:
            counts["no_recorded_first_RRT_through_D365"] += 1
        elif day <= 90:
            counts["first_recorded_D1_D90"] += 1
        else:
            counts["first_recorded_D91_D365"] += 1
        if previous["terminal_evidence_kind"] == "target" and previous["terminal_evidence_day"] > 90:
            require(previous["terminal_evidence_day"] == day)
            counts["first_target_terminal_D91_D365_before_strategy"] += 1
    require(set(people) == set(original["people"]) == set(strategy))
    return {
        "counts": counts,
        "definition": {
            **original,
            "horizon": 90,
            "horizons": [90],
            "label": "Newly recorded index-stay RRT through day 90",
            "people": people,
        },
    }
