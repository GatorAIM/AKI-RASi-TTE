import math
from .medication_audit import clean, clock_category, missing, parse_date

SCHEMAS = {
    "rough_index_raw": "patient VARCHAR, source VARCHAR, encounter VARCHAR, admit_day INTEGER, discharge_day INTEGER, admit_second INTEGER, discharge_second INTEGER, enc_type VARCHAR",
    "rough_scr": "patient VARCHAR, source VARCHAR, encounter VARCHAR, day INTEGER, second INTEGER, value DOUBLE, result_day INTEGER, loinc VARCHAR, record_key VARCHAR",
    "rough_demo": "patient VARCHAR, birth_day INTEGER, sex VARCHAR, age_export DOUBLE",
    "rough_death": "patient VARCHAR, day INTEGER, impute VARCHAR, death_source VARCHAR, match VARCHAR",
    "rough_dx": "patient VARCHAR, source VARCHAR, encounter VARCHAR, admit_day INTEGER, event_day INTEGER, enc_type VARCHAR, code_type VARCHAR, code VARCHAR, pdx VARCHAR",
    "rough_px": "patient VARCHAR, source VARCHAR, encounter VARCHAR, event_day INTEGER, enc_type VARCHAR, code_type VARCHAR, code VARCHAR",
    "rough_readmissions": "patient VARCHAR, source VARCHAR, encounter VARCHAR, admit_day INTEGER, discharge_day INTEGER, enc_type VARCHAR",
    "rough_vital": "patient VARCHAR, source VARCHAR, encounter VARCHAR, day INTEGER, second INTEGER, sbp DOUBLE, dbp DOUBLE",
    "rough_potassium": "patient VARCHAR, source VARCHAR, encounter VARCHAR, day INTEGER, second INTEGER, value DOUBLE, unit VARCHAR, loinc VARCHAR, modifier VARCHAR, specimen VARCHAR, hemolysis VARCHAR",
    "rough_amed": "patient VARCHAR, source VARCHAR, encounter VARCHAR, day INTEGER, second INTEGER, name_candidate BOOLEAN, pressor_candidate BOOLEAN, route VARCHAR, dose_positive BOOLEAN",
    "rough_pmed": "patient VARCHAR, start_day INTEGER, end_day INTEGER, name_candidate BOOLEAN",
}


def ordinal(value):
    parsed, _ = parse_date(value)
    return parsed.toordinal() if parsed else None


def number(value):
    if missing(value):
        return None
    try:
        result = float(clean(value))
        return result if math.isfinite(result) else None
    except (TypeError, ValueError, OverflowError):
        return None


def seconds(value):
    if clock_category(value) not in {"valid_midnight", "valid_other"}:
        return None
    parts = clean(value).split(":")
    third = parts[2] if len(parts) > 2 else "0"
    if "." in third and any(char != "0" for char in third.split(".", 1)[1]):
        return None  # Do not silently round across a 48-hour boundary.
    return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(third.split(".")[0])
