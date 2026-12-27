from datetime import date
from .medication_audit import AuditInputError, missing

_ACEI = frozenset(
    "benazepril captopril enalapril enalaprilat fosinopril lisinopril moexipril "
    "perindopril quinapril ramipril trandolapril".split()
)
_ARB = frozenset(
    "azilsartan candesartan eprosartan irbesartan losartan olmesartan telmisartan valsartan".split()
)
_PERIODS = ("prior_Aminus30_Aminus1_AMED", "index_preD1", "D0", "Dminus1", "lag_D1")


def _class(ingredient):
    return (
        "ACEI"
        if ingredient in _ACEI
        else "ARB"
        if ingredient in _ARB
        else "ARNI"
        if ingredient == "arni"
        else None
    )


def _validate_cohort(cohort):
    keys = set()
    for patient, stay in cohort.items():
        if (
            not isinstance(patient, str)
            or not patient.strip()
            or not isinstance(stay, (tuple, list))
            or len(stay) != 7
        ):
            raise AuditInputError("Medication covariates require a reconciled saved CCW roster.")
        key, source, encounter, admit, discharge, d0, clock = stay
        if (
            type(key) is not int
            or key < 1
            or key in keys
            or not isinstance(source, str)
            or missing(source)
            or not isinstance(encounter, str)
            or missing(encounter)
            or any(type(x) is not int for x in (admit, discharge, d0))
            or not 1 <= admit <= d0 < discharge <= date.max.toordinal()
            or (clock is not None and (type(clock) is not int or not 0 <= clock <= 86399))
        ):
            raise AuditInputError("Medication covariates require unique and dated saved index stays.")
        keys.add(key)
    return keys
