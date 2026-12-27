from datetime import date

ADMINISTRATIVE_END = date(2026, 5, 1)
ADMINISTRATIVE_END_ORDINAL = ADMINISTRATIVE_END.toordinal()


def followup_days(d0, horizon):
    """Number of available calendar days D1..Dh, regardless of later events."""
    if type(d0) is not int or not 1 <= d0 <= date.max.toordinal():
        raise ValueError("Invalid AKI calendar day.")
    if type(horizon) is not int or not 1 <= horizon <= 365:
        raise ValueError("Invalid rebuilt follow-up horizon.")
    return max(0, min(horizon, ADMINISTRATIVE_END_ORDINAL - d0))
