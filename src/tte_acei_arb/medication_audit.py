from datetime import date, datetime
from functools import lru_cache
import re

MISSING = {"", ".", "NULL", "NONE", "NA", "N/A"}
GENERICS = (
    "benazepril captopril enalapril fosinopril lisinopril moexipril perindopril "
    "quinapril ramipril trandolapril azilsartan candesartan eprosartan irbesartan "
    "losartan olmesartan telmisartan valsartan"
).split()
BRANDS = (
    "lotensin capoten vasotec monopril prinivil zestril univasc aceon accupril "
    "altace mavik edarbi atacand teveten avapro cozaar benicar micardis diovan "
    "zestoretic prinzide hyzaar avalide azor exforge tarka prestalia lotrel "
    "tribenzor twynsta edarbyclor accuretic uniretic"
).split()
NAME_PATTERN = re.compile(r"\b(?:" + "|".join(GENERICS + BRANDS) + r")\b", re.I)
MONTHS = {
    month: i
    for i, month in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), 1
    )
}
ORAL = {"ORAL", "PO", "ORAL ROUTE", "26643006"}
ENTERAL = {
    "NASOGASTRIC",
    "INTRAGASTRIC",
    "GASTROSTOMY",
    "ENTERAL",
    "OROGASTRIC",
    "INTRAJEJUNAL",
    "NASOJEJUNAL",
}
NONORAL = {"INTRAVENOUS", "IV", "INTRAMUSCULAR", "IM", "SUBCUTANEOUS", "SC", "34206005", "47625008"}


class AuditInputError(ValueError):
    """An input contract failed; messages must not contain raw cell contents."""


def clean(value) -> str:
    return "" if value is None else str(value).strip()


def missing(value) -> bool:
    return clean(value).upper() in MISSING


@lru_cache(maxsize=8192)
def parse_date(value: str):
    """Strict ISO / DDMMMYYYY parsing, without locale-dependent month names."""
    value = clean(value)
    if missing(value):
        return None, "missing"
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return date.fromisoformat(value), "ISO_date"
        # Python versions differ in whether 24:00 is normalized to tomorrow;
        # fromisoformat also normalizes some out-of-range offset minutes.
        # Validate clock/offset ranges here so both runtimes count identically.
        clock = r"(?:[01]\d|2[0-3]):[0-5]\d"
        if re.fullmatch(
            r"\d{4}-\d{2}-\d{2}[T ]" + clock + r"(?::[0-5]\d(?:\.\d{1,6})?)?(?:Z|[+-]" + clock + r")?",
            value,
        ):
            return datetime.fromisoformat(value.replace("Z", "+00:00")).date(), "ISO_timestamp"
        matched = re.fullmatch(r"(\d{1,2})([A-Za-z]{3})(\d{4})", value)
        if matched:
            day, month, year = matched.groups()
            return date(int(year), MONTHS[month.upper()], int(day)), "DDMMMYYYY"
    except (ValueError, KeyError, OverflowError):
        pass
    return None, "unparsed"


def clock_category(value: str) -> str:
    if missing(value):
        return "missing"
    matched = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d+))?)?", clean(value))
    if not matched:
        return "invalid"
    hour, minute, second = (int(part or 0) for part in matched.groups()[:3])
    if hour > 23 or minute > 59 or second > 59:
        return "invalid"
    fraction = matched.group(4)
    if hour == minute == second == 0 and (not fraction or set(fraction) <= {"0"}):
        return "valid_midnight"
    return "valid_other"
