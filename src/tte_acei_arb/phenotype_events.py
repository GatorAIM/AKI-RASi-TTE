from functools import lru_cache
import re
from .clinical_text import SURROGATE_PATTERN
from .medication_audit import NAME_PATTERN, clean, missing

_CODE_FORMAT = re.compile(r"[A-Z0-9]{1,10}(?:\.[A-Z0-9]{1,6})?", re.ASCII)
_PROCEDURE_FORMATS = {
    "CH": re.compile(r"[A-Z0-9]{5}"),
    "09": re.compile(r"[0-9]{3,4}"),
    "10": re.compile(r"[A-Z0-9]{7}"),
}
_ARNI_MARKER = re.compile(r"\bsacubitril\b", re.I)
_ARNI_BRAND = re.compile(r"\bentresto\b", re.I)
_VALSARTAN = re.compile(r"\bvalsartan\b", re.I)
_ENALAPRILAT = re.compile(r"\benalaprilat\b", re.I)
_PRESSOR_NAME = re.compile(
    r"\b(?:norepinephrine|noradrenaline|levophed|epinephrine|adrenaline|adrenalin|"
    r"vasopressin|vasostrict|dopamine|intropin|phenylephrine|biorphen|vazculep|angiotensin\s*ii|giapreza)\b",
    re.I,
)
_PROCEDURE_SEEDS = {
    "CH": {
        "90935": "hemodialysis",
        "90937": "hemodialysis",
        "90945": "non_hd_unspecified",
        "90947": "non_hd_unspecified",
        "50360": "kidney_transplant",
        "50365": "kidney_transplant",
    },
    "09": {"3995": "hemodialysis", "5498": "peritoneal_dialysis", "5569": "kidney_transplant"},
    "10": {
        "3E1M39Z": "peritoneal_dialysis",
        "5A1D00Z": "filtration_legacy_single",
        "5A1D60Z": "filtration_legacy_multiple",
        "5A1D70Z": "filtration_under_6h",
        "5A1D80Z": "filtration_6_to_18h",
        "5A1D90Z": "filtration_over_18h",
        **{f"0TY{side}0Z{tissue}": "kidney_transplant" for side in "01" for tissue in "012"},
    },
}


def _unreadable(value):
    return not value.isascii() and bool(SURROGATE_PATTERN.search(value))


@lru_cache(maxsize=4096)
def medication_phenotype_candidate(raw_name):
    """Return a fixed V3 discovery label, including ARNI and enalaprilat."""
    value = clean(raw_name)
    if _unreadable(value):
        return "unreadable"
    if missing(value):
        return "missing"
    if _ARNI_BRAND.search(value):
        return "arni"
    if _ARNI_MARKER.search(value):
        return "arni" if _VALSARTAN.search(value) else "ambiguous_arni_name"
    if _ENALAPRILAT.search(value):
        return "enalaprilat"
    if NAME_PATTERN.search(value):
        return "other_acei_arb"
    if _PRESSOR_NAME.search(value):
        return "vasopressor"
    return "not_screened"


@lru_cache(maxsize=8192)
def _coded_candidate(role, raw_code, raw_type):
    if _unreadable(raw_code) or _unreadable(raw_type):
        return "unreadable_code_or_type", None
    if missing(raw_code) or missing(raw_type):
        return "missing_code_or_type", None
    if role == "procedures":
        valid_types = _PROCEDURE_SEEDS
    else:
        valid_types = {"10", "09"}
    vocabulary = clean(raw_type).upper()
    if vocabulary not in valid_types:
        return "other_vocabulary", None
    code = clean(raw_code).upper()
    if not _CODE_FORMAT.fullmatch(code):
        return "malformed_code", vocabulary
    # Require the expected decimal position when the CSV retains punctuation.
    decimal_position = 2 if vocabulary == "09" and role == "procedures" else 3
    if "." in code and (
        vocabulary == "CH"
        or (vocabulary == "10" and role == "procedures")
        or code.index(".") != decimal_position
    ):
        return "malformed_code", vocabulary
    code = code.replace(".", "")
    if role == "procedures":
        if not _PROCEDURE_FORMATS[vocabulary].fullmatch(code):
            return "malformed_code", vocabulary
        return _PROCEDURE_SEEDS[vocabulary].get(code, "not_screened"), vocabulary
    return _diagnosis_candidate(code, vocabulary), vocabulary


def _diagnosis_candidate(code, vocabulary):
    if vocabulary == "10":
        if not re.fullmatch(r"[A-Z][0-9][A-Z0-9][A-Z0-9]{0,4}", code):
            return "malformed_code"
        exact = {
            "I21A1": "mi_type2",
            "I21A9": "mi_other_specified_type",
            "I5A": "myocardial_injury_without_infarction",
            "I252": "old_mi",
            "I64": "stroke_unspecified",
            "N186": "esrd_diagnosis",
            "Z992": "dialysis_dependence_status",
            "Z940": "kidney_transplant_status",
            "Z4822": "kidney_transplant_aftercare",
        }
        if code in exact:
            return exact[code]
        return {
            "I21": "acute_mi_family_other",
            "I22": "subsequent_acute_mi_family",
            "I60": "nontraumatic_subarachnoid_hemorrhage",
            "I61": "nontraumatic_intracerebral_hemorrhage",
            "I62": "other_nontraumatic_intracranial_hemorrhage",
            "I63": "cerebral_infarction",
            "G45": "tia_related_code_family",
            "I69": "cerebrovascular_sequelae",
            "I50": "heart_failure",
        }.get(code[:3], "not_screened")

    if not re.fullmatch(r"[0-9]{3,5}|[VE][0-9]{2,4}", code):
        return "malformed_code"
    if re.fullmatch(r"410[0-9][012]", code):
        return {
            "0": "mi_icd9_episode_unspecified",
            "1": "mi_icd9_initial_episode",
            "2": "mi_icd9_subsequent_episode_of_care",
        }[code[-1]]
    if re.fullmatch(r"43[34][0-9]1", code):
        return "cerebral_infarction"
    exact = {
        "430": "nontraumatic_subarachnoid_hemorrhage",
        "431": "nontraumatic_intracerebral_hemorrhage",
        "436": "stroke_unspecified",
        "412": "old_mi",
        "5856": "esrd_diagnosis",
        "V4511": "dialysis_dependence_status",
        "V420": "kidney_transplant_status",
    }
    if code in exact:
        return exact[code]
    return {
        "432": "other_nontraumatic_intracranial_hemorrhage",
        "435": "tia_related_code_family",
        "438": "cerebrovascular_sequelae",
        "428": "heart_failure",
        "V56": "dialysis_encounter_status",
    }.get(code[:3], "not_screened")
