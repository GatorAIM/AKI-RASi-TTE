from collections.abc import Sequence
import math
from numbers import Integral, Real
import re
import numpy as np

_ID = "person_trial_id"
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]*\Z")
_ID_TOKENS = {
    "id",
    "ids",
    "identifier",
    "identifiers",
    "patid",
    "person",
    "patient",
    "encounter",
    "source",
}
_ID_COMPACT_NAMES = {
    "patientid",
    "personid",
    "persontrialid",
    "encounterid",
    "sourceid",
    "visitoccurrenceid",
    "visitdetailid",
    "medicalrecordnumber",
    "mrn",
}
_NONNUMERIC_TARGET_TOKENS = {
    "date",
    "dates",
    "day",
    "days",
    "death",
    "mortality",
    "diagnosis",
    "diagnoses",
    "dx",
    "treatment",
    "exposure",
    "rasi",
    "acei",
    "arb",
    "arni",
    "amed",
    "pmed",
    "dmed",
    "outcome",
    "event",
    "status",
    "diabetes",
    "hypertension",
    "ckd",
    "copd",
    "comorbidity",
    "a0",
    "a1",
    "a2",
}


class CCWImputationError(ValueError):
    """Sanitized validation/model failure with no record values in its message."""


def _fail(message):
    raise CCWImputationError(message)


def _columns(value, *, target):
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        _fail("CCW imputation requires explicit column-name sequences.")
    try:
        result = list(value)
    except TypeError:
        _fail("CCW imputation requires explicit column-name sequences.")
    if any(type(x) is not str or not _NAME.fullmatch(x) for x in result) or len(set(result)) != len(
        result
    ):
        _fail("CCW imputation column names are invalid or duplicated.")
    for name in result:
        tokens = set(name.lower().split("_"))
        if (
            name.lower() == _ID
            or tokens & _ID_TOKENS
            or name.lower().replace("_", "") in _ID_COMPACT_NAMES
        ):
            _fail("CCW identifiers cannot be imputation targets or predictors.")
        if target and (tokens & _NONNUMERIC_TARGET_TOKENS or name.lower() in {"a0", "a1", "a2"}):
            _fail("CCW imputation targets must be approved numeric measurements.")
    return result


def _finite_number(value, *, boolean_allowed):
    if isinstance(value, (bool, np.bool_)):
        return boolean_allowed
    if not isinstance(value, Real):
        return False
    try:
        converted = float(value)
        return math.isfinite(converted) and (not isinstance(value, Integral) or int(converted) == value)
    except (ValueError, OverflowError):
        return False
