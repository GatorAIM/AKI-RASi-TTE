from .medication_audit import clean
from .phenotype_events import medication_phenotype_candidate

_IV_ROUTES = {"INTRAVENOUS", "IV", "47625008"}


def d0_iv_vasopressor_witness(stay, *, source, encounter, start_day, start_second, raw_name, route):
    """Identify a same-stay D0 IV name witness in a point administration row."""
    _, stay_source, stay_encounter, admit_day, _, d0, admit_second = stay
    if (
        (clean(source), clean(encounter)) != (stay_source, stay_encounter)
        or start_day != d0
        or clean(route).upper() not in _IV_ROUTES
    ):
        return False
    if d0 == admit_day and (
        not admit_second or not start_second or start_second // 60 <= admit_second // 60
    ):
        return False
    return medication_phenotype_candidate(raw_name) == "vasopressor"
