from functools import lru_cache
import re
from .clinical_text import SURROGATE_PATTERN
from .medication_audit import GENERICS, clean, clock_category, missing, parse_date

_CODE_FIELDS = {
    "prescribing": ("RXNORM_CUI", "RAW_RXNORM_CUI"),
    "administration": ("MEDADMIN_TYPE", "MEDADMIN_CODE"),
}
_TABLES = {
    "prescribing": (
        "prior_pmed",
        "stay_key INTEGER, source VARCHAR, encounter VARCHAR, prescribing_id VARCHAR, "
        "ingredient VARCHAR, order_day INTEGER, start_day INTEGER, end_day INTEGER, days_supply INTEGER",
    ),
    "diagnosis": ("prior_dx", "stay_key INTEGER, source VARCHAR, encounter VARCHAR, enc_type VARCHAR"),
    "dispensing": (
        "prior_dmed",
        "stay_key INTEGER, source VARCHAR, prescribing_id VARCHAR, fill_day INTEGER, "
        "days_supply INTEGER",
    ),
    "administration": ("prior_amed", "stay_key INTEGER, ingredient VARCHAR, day INTEGER"),
}
_DMED_MAPPED = (
    "prior_dmed_mapped",
    "stay_key INTEGER, ingredient VARCHAR, fill_day INTEGER, days_supply INTEGER",
)
_PRN_FLAGS = {"Y": "as_needed", "N": "scheduled"}
_AMED_HISTORY = ("prior_amed_history", "stay_key INTEGER, ingredient VARCHAR, day INTEGER")
_BRAND_INGREDIENTS = {
    "lotensin": "benazepril",
    "lotrel": "benazepril",
    "capoten": "captopril",
    "vasotec": "enalapril",
    "monopril": "fosinopril",
    "prinivil": "lisinopril",
    "zestril": "lisinopril",
    "zestoretic": "lisinopril",
    "prinzide": "lisinopril",
    "univasc": "moexipril",
    "uniretic": "moexipril",
    "aceon": "perindopril",
    "prestalia": "perindopril",
    "accupril": "quinapril",
    "accuretic": "quinapril",
    "altace": "ramipril",
    "mavik": "trandolapril",
    "tarka": "trandolapril",
    "edarbi": "azilsartan",
    "edarbyclor": "azilsartan",
    "atacand": "candesartan",
    "teveten": "eprosartan",
    "avapro": "irbesartan",
    "avalide": "irbesartan",
    "cozaar": "losartan",
    "hyzaar": "losartan",
    "benicar": "olmesartan",
    "azor": "olmesartan",
    "tribenzor": "olmesartan",
    "micardis": "telmisartan",
    "twynsta": "telmisartan",
    "diovan": "valsartan",
    "exforge": "valsartan",
}
_INGREDIENT_PATTERN = re.compile(
    r"\b(?:"
    + "|".join([*GENERICS, *_BRAND_INGREDIENTS, "enalaprilat", "entresto", "sacubitril"])
    + r")\b",
    re.I,
)
_SUPPLY = re.compile(r"\+?[0-9]{1,10}(?:\.0+)?")
_RXCUI = re.compile(r"[1-9][0-9]{0,9}")
_NDC11 = re.compile(r"[0-9]{11}")
_NDC_SEGMENTED = re.compile(r"([0-9]{4,5})-([0-9]{3,4})-([0-9]{1,2})")
_NDC_SEGMENT_LAYOUTS = {(4, 4, 2), (5, 3, 2), (5, 4, 1), (5, 4, 2)}
_NDC_INGREDIENTS = set(GENERICS) | {"arni", "enalaprilat"}
_PROGRESS_INTERVAL = 5_000_000


@lru_cache(maxsize=8192)
def _ingredient(value):
    words = {match.lower() for match in _INGREDIENT_PATTERN.findall(value)}
    ingredient_tokens = {
        _BRAND_INGREDIENTS.get(word, word) for word in words - {"entresto", "sacubitril"}
    }
    if "entresto" in words or "sacubitril" in words:
        if ingredient_tokens <= {"valsartan"} and (
            "entresto" in words or "valsartan" in ingredient_tokens
        ):
            return "arni", "resolved_name_candidate"
        return None, "ambiguous_name_candidate"
    if len(ingredient_tokens) == 1:
        return ingredient_tokens.pop(), "resolved_name_candidate"
    if ingredient_tokens:
        return None, "ambiguous_name_candidate"
    return None, "missing_name" if missing(value) else "not_screened"


def _unreadable(value):
    return not value.isascii() and bool(SURROGATE_PATTERN.search(value))


def _screen_identity(name, codes, counts, identify=None, prefix=""):
    if identify is None:
        ingredient, status = _ingredient(name)
        counts[f"{prefix}{status}"] += 1
        return ingredient, status

    counts["drug_identity_evaluated_rows"] += 1
    if _unreadable(name):
        ingredient, status = None, "unreadable_name"
    else:
        ingredient, status = _ingredient(name)
    counts[f"{prefix}{status}"] += 1
    code_ingredients, code_indeterminate = identify(codes, counts)
    if len(code_ingredients) > 1:
        evidence = "conflict"
    elif "ambiguous" in code_ingredients or status == "ambiguous_name_candidate":
        evidence = "ambiguous"
    elif code_ingredients:
        code_ingredient = next(iter(code_ingredients))
        if ingredient is not None and ingredient != code_ingredient:
            evidence = "conflict"
        elif code_ingredient == "non_target":
            evidence = "non_target_code"
        else:
            evidence = "code_only" if ingredient is None else "code_and_name_agree"
            ingredient = code_ingredient
    elif ingredient is not None:
        evidence = "name_only"
    else:
        evidence = "indeterminate" if code_indeterminate or status == "unreadable_name" else "unmapped"

    category = "indeterminate" if evidence == "ambiguous" else evidence
    counts[f"drug_{category}_rows"] += 1
    if prefix:
        counts[f"{prefix}drug_{category}_rows"] += 1
    if evidence in {"code_only", "name_only", "code_and_name_agree"}:
        counts[f"drug_{evidence}_{ingredient}_rows"] += 1
        return ingredient, evidence
    return None, evidence


def _lookup_rxcui(value, reference):
    if _unreadable(value):
        return None, "unreadable"
    value = clean(value)
    ingredient = reference.get(value)
    if ingredient is not None:
        return ingredient, "mapped" if ingredient in _NDC_INGREDIENTS else ingredient
    if _RXCUI.fullmatch(value):
        return None, "unmapped"
    return None, "missing" if missing(value) else "unsupported_format"


def _pmed_codes(values, counts, reference):
    ingredients = set()
    indeterminate = False
    for field, value in zip(_CODE_FIELDS["prescribing"], values, strict=True):
        ingredient, status = _lookup_rxcui(value, reference)
        counts[f"drug_{field}_{status}_rows"] += 1
        if ingredient is not None:
            ingredients.add(ingredient)
        indeterminate |= status in {"unreadable", "unsupported_format"}
    return ingredients, indeterminate


def _amed_codes(values, counts, rxcui_reference, ndc_reference):
    type_value, code = values
    vocabulary = clean(type_value).upper()
    if vocabulary == "RX":
        ingredient, status = _lookup_rxcui(code, rxcui_reference)
        counts[f"drug_MEDADMIN_CODE_RX_{status}_rows"] += 1
    elif vocabulary == "ND":
        ingredient, status, _ = _lookup_ndc(code, ndc_reference)
        counts[f"drug_MEDADMIN_CODE_ND_{status}_rows"] += 1
    else:
        ingredient, status = None, "unsupported_type"
        if _unreadable(type_value) or _unreadable(code):
            status = "unreadable"
        elif missing(code):
            status = "missing"
        counts[f"drug_MEDADMIN_CODE_{status}_rows"] += 1
    return (
        {ingredient} if ingredient is not None else set(),
        status
        in {"unreadable", "unsupported_format", "unsupported_type", "ambiguous_unsegmented_ndc10"},
    )


def _key(value):
    return None if missing(value) else clean(value)


@lru_cache(maxsize=16384)
def _day(value):
    parsed, category = parse_date(value)
    return (parsed.toordinal(), "parsed") if parsed else (None, category)


def _optional_day(value, counts, field):
    day, category = _day(value)
    counts[f"{field}_{category}"] += 1
    return day


def _supply(value, counts):
    value = clean(value)
    if missing(value):
        counts["days_supply_missing"] += 1
        return None
    if _SUPPLY.fullmatch(value):
        days = int(value.split(".", 1)[0])
        if 0 < days <= 2_147_483_647:
            counts["days_supply_positive_integer"] += 1
            return days
    counts["days_supply_invalid"] += 1
    return None


def _pmed(stay, values, counts, identify=None, blocked_links=None, *, coverage_diagnostics=False):
    source, encounter, prescribing_id, name, order_value, start, end, supply, *codes = values
    if coverage_diagnostics:
        prn_value = codes.pop()
    ingredient, evidence = _screen_identity(name, codes, counts, identify)
    if ingredient is None:
        if blocked_links is not None and evidence in {"conflict", "ambiguous"}:
            order_day, _ = _day(order_value)
            if (
                order_day is not None
                and order_day < stay[3]
                and not missing(source)
                and not missing(prescribing_id)
            ):
                blocked_links.add((stay[0], _key(source), _key(prescribing_id)))
        return None
    order_day = _optional_day(order_value, counts, "order_day")
    if order_day is None:
        return None
    if order_day >= stay[3]:
        counts["order_not_before_admission"] += 1
        return None
    counts["order_before_admission"] += 1
    start_day = _optional_day(start, counts, "start_day")
    end_day, end_status = _day(end)
    counts[f"end_day_{end_status}"] += 1
    if start_day is not None and end_day is not None:
        if end_day < start_day:
            counts["end_before_start"] += 1
        elif end_day == start_day:
            counts["end_equals_start"] += 1
    supply_days = _supply(supply, counts)
    if coverage_diagnostics:
        prn_status = _PRN_FLAGS.get(clean(prn_value).upper(), "unknown")
        counts[f"coverage_prn_{prn_status}_rows"] += 1
        if start_day is not None and end_day is not None and end_day >= start_day:
            counts["coverage_start_end_usable_rows"] += 1
            if supply_days is not None:
                span = end_day - start_day + 1
                if supply_days == span:
                    counts["coverage_supply_matches_inclusive_span_rows"] += 1
                elif supply_days == span - 1:
                    counts["coverage_supply_matches_exclusive_span_rows"] += 1
                elif supply_days < span:
                    counts["coverage_supply_shorter_than_both_spans_rows"] += 1
                else:
                    counts["coverage_supply_longer_than_both_spans_rows"] += 1
        if start_day is not None and supply_days is not None:
            counts[f"coverage_start_supply_with_{end_status}_end_rows"] += 1
    if supply_days is not None and end_day is None and not missing(end):
        counts["days_supply_fallback_suppressed_invalid_end"] += 1
        supply_days = None
    fact = (
        stay[0],
        _key(source),
        _key(encounter),
        _key(prescribing_id),
        ingredient,
        order_day,
        start_day,
        end_day,
        supply_days,
    )
    return (*fact, end_status, prn_status) if coverage_diagnostics else fact


def _ndc11(value):
    value = clean(value)
    if _NDC11.fullmatch(value):
        return value, "canonical"
    match = _NDC_SEGMENTED.fullmatch(value)
    if match and tuple(map(len, match.groups())) in _NDC_SEGMENT_LAYOUTS:
        labeler, product, package = match.groups()
        return labeler.zfill(5) + product.zfill(4) + package.zfill(2), "canonicalized_segments"
    if missing(value):
        return None, "missing"
    if len(value) == 10 and value.isascii() and value.isdecimal():
        return None, "ambiguous_unsegmented_ndc10"
    return None, "unsupported_format"


def _lookup_ndc(value, reference):
    if _unreadable(value):
        return None, "unreadable", "unreadable"
    code, format_status = _ndc11(value)
    ingredient = reference.get(code)
    if ingredient in _NDC_INGREDIENTS:
        return ingredient, "mapped", format_status
    if ingredient is not None:
        return ingredient, ingredient, format_status
    return None, "unmapped" if code is not None else format_status, format_status


def _dmed_supply(value, counts, route, coverage_diagnostics):
    days = _supply(value, counts)
    if coverage_diagnostics:
        status = "positive_integer" if days is not None else "missing" if missing(value) else "invalid"
        counts[f"coverage_{route}_days_supply_{status}_rows"] += 1
    return days


def _dmed_all_settings(
    stay,
    values,
    counts,
    pmed_links,
    reference,
    *,
    coded=False,
    blocked_links=(),
    coverage_diagnostics=False,
):
    source, prescribing_id, date_value, supply, raw_ndc = values
    fill_day = _optional_day(date_value, counts, "fill_day")
    if fill_day is None:
        return None
    if fill_day >= stay[3]:
        counts["fill_not_before_admission"] += 1
        return None

    key = (stay[0], _key(source), _key(prescribing_id))
    link = pmed_links.get(key)
    order_day = link[0] if link is not None else None
    if link is not None:
        counts["exact_pmed_order_link_rows"] += 1
        if key in blocked_links:
            counts["conflicting_pmed_order_link_rows"] += 1
            order_day = None
        if order_day is None:
            counts["ambiguous_pmed_order_link_rows"] += 1
    if coded:
        counts["drug_identity_evaluated_rows"] += 1
        ingredient, code_status, format_status = _lookup_ndc(raw_ndc, reference)
        counts[f"ndc_{format_status}_rows"] += 1
        counts[f"drug_NDC_{code_status}_rows"] += 1
        if code_status in {"unreadable", "ambiguous"}:
            counts["drug_indeterminate_rows"] += 1
            return None
        if code_status == "non_target":
            counts["drug_conflict_rows" if link is not None else "drug_non_target_code_rows"] += 1
            return None
        ndc_unmapped = code_status == "unmapped"
    else:
        ndc, status = _ndc11(raw_ndc)
        counts[f"ndc_{status}_rows"] += 1
        ingredient = reference.get(ndc)
        ndc_unmapped = ndc is not None and ingredient is None
    if ingredient is not None:
        if link is not None and (ingredient != link[1] or ingredient != link[2]):
            counts["mapped_ndc_exact_pmed_ingredient_conflict_rows"] += 1
            if coded:
                counts["drug_conflict_rows"] += 1
            return None
        if coded:
            evidence = "code_only" if link is None else "code_and_link_agree"
            counts[f"drug_{evidence}_rows"] += 1
            counts[f"drug_{evidence}_{ingredient}_rows"] += 1
        if order_day is not None and fill_day < order_day:
            counts["mapped_ndc_fill_precedes_linked_order_rows"] += 1
        counts["independently_mapped_ndc_rows"] += 1
        days = _dmed_supply(supply, counts, "mapped", coverage_diagnostics)
        fact = (stay[0], ingredient, fill_day, days)
        if coverage_diagnostics:
            if order_day is not None:
                timing = "precedes_linked_order" if fill_day < order_day else "at_or_after_linked_order"
                start_day, prn_status = link[3:]
            else:
                timing = "unlinked" if link is None and key not in blocked_links else "ambiguous_link"
                start_day, prn_status = None, "unknown"
            counts[f"coverage_mapped_{timing}_rows"] += 1
            counts[f"coverage_mapped_linked_prn_{prn_status}_rows"] += 1
            fact = (*fact, timing, start_day, prn_status, key[1], key[2])
        return _DMED_MAPPED[0], fact
    if ndc_unmapped:
        counts["canonical_ndc_not_in_reference_rows"] += 1
    if missing(raw_ndc) or order_day is None:
        if coded:
            indeterminate = (
                code_status in {"ambiguous_unsegmented_ndc10", "unsupported_format"} or link is not None
            )
            counts["drug_indeterminate_rows" if indeterminate else "drug_unmapped_rows"] += 1
        counts["no_ndc_map_or_coherent_pmed_fallback_rows"] += 1
        if link is not None and missing(raw_ndc):
            counts["linked_ndc_missing_rows"] += 1
        return None
    if fill_day < order_day:
        if coded:
            counts["drug_indeterminate_rows"] += 1
        counts["fill_before_linked_order"] += 1
        return None
    if coded:
        counts["drug_linked_prescribing_rows"] += 1
        counts[f"drug_linked_prescribing_{link[1]}_rows"] += 1
    counts["linked_pmed_fallback_rows"] += 1
    return _TABLES["dispensing"][0], (
        *key,
        fill_day,
        _dmed_supply(supply, counts, "linked", coverage_diagnostics),
    )


def _admission_minute_exclusion(clock, admit_second):
    """Compare only whole minutes; same-minute or missing clocks cannot establish order."""
    if not admit_second or clock_category(clock) != "valid_other":
        return "admission_day_clock_unresolved"
    hour, minute, *_ = clean(clock).split(":")
    medication_minute = int(hour) * 60 + int(minute)
    if medication_minute == admit_second // 60:
        return "admission_day_clock_unresolved"
    if medication_minute < admit_second // 60:
        return "administration_before_admission"
    return None


def _amed(stay, values, counts, identify=None):
    source, encounter, name, date_value, clock, *codes = values
    stay_key, index_source, index_encounter, admit_day, discharge_day, aki_day, admit_second = stay
    if (
        _key(source) is None
        or _key(encounter) is None
        or (_key(source), _key(encounter)) != (index_source, index_encounter)
    ):
        return None
    counts["exact_index_encounter_rows"] += 1
    day = _optional_day(date_value, counts, "administration_day")
    if day is None or not max(admit_day, aki_day - 3) <= day <= min(discharge_day, aki_day - 1):
        return None
    ingredient, _ = _screen_identity(name, codes, counts, identify)
    if ingredient is None:
        return None
    if day == admit_day:
        exclusion = _admission_minute_exclusion(clock, admit_second)
        if exclusion:
            counts[exclusion] += 1
            return None
    return (stay_key, ingredient, day)


def _amed_all_settings(stay, values, counts, identify=None):
    source, encounter, name, date_value, _, *codes = values
    stay_key, index_source, index_encounter, admit_day, _, aki_day, _ = stay
    exact_key = (_key(source), _key(encounter)) == (index_source, index_encounter)
    day, _ = _day(date_value)
    if day is None:
        _optional_day(date_value, counts, "administration_day")
        return None
    if day >= admit_day:
        if not exact_key and aki_day - 3 <= day < aki_day:
            counts["recent_inpatient_nonmatching_stay_key_rows"] += 1
        fact = _amed(stay, values, counts, identify)
        return (_TABLES["administration"][0], fact) if fact is not None else None
    if day < admit_day - 30:
        counts["historical_administration_outside_lookback_rows"] += 1
        return None

    ingredient, _ = _screen_identity(name, codes, counts, identify, prefix="historical_")
    if ingredient is None:
        return None
    if exact_key:
        counts["historical_administration_conflicts_with_index_stay_date_rows"] += 1
        return None
    if missing(source) or missing(encounter):
        counts["historical_administration_with_unresolved_context_rows"] += 1
    return _AMED_HISTORY[0], (stay_key, ingredient, day)
