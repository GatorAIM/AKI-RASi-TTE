from .prior_medication_inputs import _unreadable


def _index_span(stay, span_verified, audit_day):
    # All versions of this person/site/encounter must agree with both anchor
    # dates. Discharge disposition and status do not establish the span.
    return span_verified and stay[3] <= stay[5] < stay[4] <= audit_day


def clinical_support(stay, fact, contacts, audit_day, *, span_verified):
    """Last independent coverage day relative to AKI. No death argument is accepted."""
    d0 = stay[5]
    if not 1 <= d0 <= audit_day:
        raise ValueError("invalid calendar entry")
    limit = audit_day - d0
    last = {}
    for role in ("SCr_specimen", "acute_admission"):
        days = contacts[role]
        if any(type(day) is not int or not 0 <= day <= limit for day in days):
            raise ValueError("invalid validated contact")
        last[role] = max(days, default=None)
    # A validated stay covers its discharge day for occurrence *during* the
    # stay, including a death that day. The date alone never certifies a live
    # exit. Apply the same coverage rule before inspecting either death source.
    span = _index_span(stay, span_verified, audit_day)
    last["index_inpatient_coverage"] = stay[4] - d0 if span else None
    live = (
        span
        and fact is not None
        and fact.disposition == "A"
        and not _unreadable(fact.status)
        and fact.status not in {"IP", "EX"}
    )
    last["confirmed_live_index_exit"] = stay[4] - d0 if live else None
    return last
