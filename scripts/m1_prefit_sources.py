from table1_extra import UNKNOWN_SPECIMEN
from tte_acei_arb.ccw_charlson import _CODE_SHAPES, _VOCABULARIES
from tte_acei_arb.core_eda import modifier_category
from tte_acei_arb.rough_inputs import number, ordinal, seconds

DX_CODES = {
    "10": {
        "poa_sepsis": frozenset(
            "A400 A401 A403 A408 A409 A4101 A4102 A411 A412 A413 A414 "
            "A4150 A4151 A4152 A4153 A4159 A4181 A4189 A419 R6520 R6521".split()
        ),
        "poa_dnr": {"Z66"},
        "poa_palliative": {"Z515"},
    },
    "09": {
        "poa_sepsis": frozenset(
            "0380 03810 03811 03812 03819 0382 0383 03840 03841 03842 "
            "03843 03844 03849 0388 0389 99591 99592 78552".split()
        ),
        "poa_dnr": {"V4986"},
        "poa_palliative": {"V667"},
    },
}
LAB_NAMES = {
    "2524-7": "d0_lactate",
    "1963-8": "d0_bicarbonate",
    "6690-2": "d0_wbc",
    "777-3": "d0_platelets",
    "2951-2": "d0_sodium",
}


def _diagnosis_facts(record, admission, day0):
    if ordinal(record["ADMIT_DATE"]) != admission:
        return ()
    system = _VOCABULARIES.get(record["DX_TYPE"].strip().upper())
    code = record["DX"].strip().upper()
    if system is None or not _CODE_SHAPES[system].fullmatch(code):
        return ()
    code = code.replace(".", "")
    status = record["DX_POA"].strip().upper()
    if status == "1":
        status = "exempt"
    elif status not in {"Y", "N", "U", "W"}:
        status = "missing_or_other"
    # All exact index ICD diagnoses supply record-level proof of POA coding
    # opportunity, including diagnoses subsequently coded on this hospitalization.
    facts = [("index_dx_poa_coverage", admission, None, status)]
    for name, codes in DX_CODES[system].items():
        if code in codes:
            facts.append((name, admission, None, status))
    return tuple(facts)


SERUM = UNKNOWN_SPECIMEN | {
    "SER",
    "SERUM",
    "PLAS",
    "PLASMA",
    "SER_PLAS",
    "SERUM/PLASMA",
    "SERUM OR PLASMA",
}
BLOOD = UNKNOWN_SPECIMEN | {"BLD", "BLOOD", "WHOLE BLOOD", "WHOLEBLOOD"}
COUNT_UNITS = {"10*3/ul", "10^3/ul", "x10^3/ul", "k/ul", "10*9/l", "10^9/l", "x10^9/l"}


def _lab_facts(record, admission, day0):
    name = LAB_NAMES.get(record["LAB_LOINC"])
    if (
        name is None
        or ordinal(record["SPECIMEN_DATE"]) != day0
        or ordinal(record["RESULT_DATE"]) != day0
    ):
        return ()
    count = name in ("d0_wbc", "d0_platelets")
    if record["SPECIMEN_SOURCE"].strip().upper() not in (BLOOD if count else SERUM):
        return ()
    if modifier_category(record["RESULT_MODIFIER"]) != "equal":
        return ()
    value = number(record["RESULT_NUM"])
    if value is None or value < 0 or (name == "d0_sodium" and value == 0):
        return ()
    unit = record["RESULT_UNIT"].strip().lower().replace(" ", "").replace("μ", "u").replace("µ", "u")
    if count:
        if unit in {"/ul", "#/ul", "cells/ul"}:
            value /= 1000
        elif unit not in COUNT_UNITS:
            return ()
    elif unit != "mmol/l" and not (name in {"d0_bicarbonate", "d0_sodium"} and unit == "meq/l"):
        return ()
    collection_clock = seconds(record["SPECIMEN_TIME"])
    result_clock = seconds(record["RESULT_TIME"])
    if collection_clock is not None and result_clock is not None and result_clock < collection_clock:
        return ()
    return ((name, day0, collection_clock, value),)


def _poa_summary(statuses, has_dx):
    if not statuses:
        return "no_matching_code_documented" if has_dx else "no_verified_index_diagnosis"
    if "Y" in statuses:
        return "Y_and_N_review" if "N" in statuses else "Y"
    return next(iter(statuses)) if len(statuses) == 1 else "mixed_non_Y"
