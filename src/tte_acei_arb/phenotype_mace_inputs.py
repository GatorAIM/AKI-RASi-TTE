from functools import lru_cache
from .clinical_text import SURROGATE_PATTERN
from .medication_audit import clean, clock_category, missing, parse_date
from .phenotype_events import _coded_candidate
from .phenotype_mace import MACE_DX_FAMILIES


def _key(value):
    return None if missing(value) else clean(value)


@lru_cache(maxsize=8192)
def _day(value):
    parsed, _ = parse_date(value)
    return parsed.isoformat() if parsed else None


@lru_cache(maxsize=32768)
def _clock(value):
    # Compare minute buckets so ties never claim a known order across
    # differing reported precisions. Midnight may be a placeholder.
    if clock_category(value) != "valid_other":
        return None
    hour, minute, *_ = clean(value).split(":")
    return int(hour) * 3600 + int(minute) * 60 or None


def _status(value):
    return None if missing(value) else clean(value).upper()


def _normalize(role, row, counts):
    unreadable = [
        field for field, value in row.items() if not value.isascii() and SURROGATE_PATTERN.search(value)
    ]
    if unreadable:
        counts["rows_with_unreadable_fields"] += 1
        for field in unreadable:
            counts[f"unreadable_{field}"] += 1
            row[field] = ""
    patient, source = _key(row["ID"]), _key(row["MASKED_SOURCE"])
    if role == "index_encounters":
        return (
            patient,
            source,
            _key(row["INDEX_ENCOUNTER"]),
            _day(row["INDEX_ADMIT_DATE"]),
            _day(row["INDEX_DISCHARGE_DATE"]),
            _clock(row["INDEX_ADMIT_TIME"]),
            _clock(row["INDEX_DISCHARGE_TIME"]),
            _status(row["INDEX_DISCHARGE_DISPOSITION"]),
            _status(row["INDEX_DISCHARGE_STATUS"]),
        )
    if role == "readmissions":
        return (
            patient,
            source,
            _key(row["INDEX_ENCOUNTER"]),
            _key(row["READMISSION_ENCOUNTER"]),
            _day(row["INDEX_ADMIT_DATE"]),
            _day(row["INDEX_DISCHARGE_DATE"]),
            _day(row["READMISSION_ADMIT_DATE"]),
            _day(row["READMISSION_DISCHARGE_DATE"]),
            _clock(row["READMISSION_ADMIT_TIME"]),
            _clock(row["READMISSION_DISCHARGE_TIME"]),
            _status(row["READMISSION_ENC_TYPE"]),
            _status(row["READMISSION_ADMITTING_SOURCE"]),
        )
    family, _ = _coded_candidate("diagnosis", row["DX"], row["DX_TYPE"])
    if family not in MACE_DX_FAMILIES:
        counts["diagnosis_" + family] += 1
        return None
    return (
        patient,
        source,
        _key(row["ENCOUNTERID"]),
        _day(row["ADMIT_DATE"]),
        _day(row["DX_DATE"]),
        family,
        _status(row["PDX"]),
        _status(row["DX_SOURCE"]),
        _status(row["DX_POA"]),
    )
