_UNLOCALIZED = {
    "link_or_event_date_unresolved",
    "conflicting_record_id",
    "missing_record_id",
    "missing_record_id_or_source",
    "undated_endpoint_procedure_candidate",
}


def _daily_end(days, cap):
    observed = set(days)
    end = 0
    while end < cap and end + 1 in observed:
        end += 1
    return end


def attach_procedure_uncertainty(raw, cohort, procedure_facts):
    # The legacy public summary does not retain per-person
    # uncertain procedure times. Preserve them for observation
    # censoring without changing any clinical event definition.
    by_stay = {stay[0]: stay for stay in cohort.values()}
    for name, definition in raw.items():
        for key, record in definition["by_stay"].items():
            d0 = by_stay[key][5]
            horizon = definition["horizon"]
            uncertain = [
                p
                for p in procedure_facts[key]["procedure_records"]
                if p["status"] != "supported" and (p["day"] is None or d0 < p["day"] <= d0 + horizon)
            ]
            record["flags"] = (
                ["undated_endpoint_procedure_candidate"]
                if any(p["day"] is None for p in uncertain)
                else []
            )
            record["observation_uncertainty_day"] = min(
                (p["day"] - d0 for p in uncertain if p["day"] is not None), default=None
            )
