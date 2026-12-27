import math
import re
from table1_comed_vocabulary import (
    ALIAS,
    BRAND_SUFFIX,
    UNKNOWN,
    explicit_nonadministration,
    named_mask,
    normalize,
    package_code,
)
from tte_acei_arb.ccw_analysis_features import _numeric_value
from tte_acei_arb.enrollment_safety import _IV_ROUTES
from tte_acei_arb.medication_audit import ENTERAL, NONORAL, ORAL, missing
from tte_acei_arb.phenotype_events import medication_phenotype_candidate
from tte_acei_arb.prior_medication_inputs import _ingredient

OTHER_ROUTES = (
    ENTERAL
    | (NONORAL - _IV_ROUTES)
    | {
        "RECTAL",
        "SUBLINGUAL",
        "TRANSDERMAL",
        "INHALATION",
        "VAGINAL",
        "OPHTHALMIC",
        "TOPICAL",
        "INTRAPERITONEAL",
        "INTRATHECAL",
        "INTRAARTERIAL",
        "INTRANASAL",
    }
)


def require(ok):
    if not ok:
        raise ValueError("M1 decision-history inputs failed reconciliation.")


def min_sbp(row, block):
    """Return the public audit bin and its private validated value."""
    day = "D0" if block == "C0" else "D1"
    source = row[block]["BP_" + day]
    mean, _ = _numeric_value(row, block, "BP")
    minimum = source["minimum"]
    n = source["validated_measurement_facts"]
    require(type(n) is int and n >= 0)
    if n == 0:
        require(minimum is None and source["mean"] is None)
    else:
        require(
            type(minimum) in (float, int)
            and math.isfinite(minimum)
            and 0 < minimum <= source["mean"] <= source["maximum"]
        )
        if n == 1:
            require(minimum == source["mean"] == source["maximum"])
    if (
        source["flags"]
        or not row["selected_numeric_candidates"][block]["without_incompleteness_flags"]["BP"]
    ):
        return "incomplete", None
    require(mean == source["mean"])
    if minimum is None:
        return "missing", None
    if minimum < 90:
        return "lt90", minimum
    if minimum < 100:
        return "90_lt100", minimum
    return ("100_lt110" if minimum < 110 else "ge110"), minimum


def route_kind(coded, raw):
    def one(text):
        text = text.strip().upper()
        if missing(text) or text in {"NI", "UN", "OT", "UNKNOWN"}:
            return None
        if text in ORAL:
            return "oral"
        if text in _IV_ROUTES:
            return "iv"
        if text in OTHER_ROUTES:
            return "other"
        return "unresolved"

    options = {one(coded), one(raw)} - {None}
    return options.pop() if len(options) == 1 else "unresolved"


def coded_identity(vocabulary, code, maps, catalog):
    vocab = vocabulary.strip().upper()
    drug_code = code.strip()
    if vocab in {"RX", "RXCUI", "RXNORM"}:
        kind, key, book = "RX", drug_code, "rx"
    elif vocab in {"ND", "NDC"}:
        kind, key, book = "ND", package_code(drug_code), "ndc"
    else:
        kind, key, book = None, None, None
    coded = maps[kind].get(key) if kind and key else None
    record = catalog[book].get(key) if key is not None and book is not None else None
    return coded, record


def exact_named_comed(name, brands):
    """A single frozen ingredient or unambiguous brand with only strength/form qualifiers."""
    normal = normalize(name)
    suffixes = BRAND_SUFFIX | {"calcium", "sodium", "succinate", "tartrate", "hcl", "hydrochloride"}
    while normal:
        mask = ALIAS.get(normal) or brands.get(normal)
        if (
            mask
            and normal not in {"ak", "uad", "dilt"}
            and not re.search(r"\b(pain relief|pain reliever|pain killer|fever reducer)\b", normal)
        ):
            return mask
        normal, _, last = normal.rpartition(" ")
        if last not in suffixes and not re.fullmatch(r"[0-9]+(?:mg|mcg|ml|g|u)?", last):
            break
    return 0


def drug_identity(name, coded, record, brands):
    """Require positive medicine catalog evidence for a non-RASi classification."""
    recognized = record is not None
    named, label = _ingredient(name)
    if coded == "ambiguous" or label == "ambiguous_name_candidate":
        return "unknown"
    if named is not None:
        if coded not in (named, None) or coded is None and recognized:
            return "unknown"
        return "rasi"
    if coded is not None and coded != "non_target":
        return "unknown" if named_mask(normalize(name)) else "rasi"
    known_comed = exact_named_comed(name, brands)
    if known_comed:
        if record is not None and not (known_comed & int(record[:2], 16)):
            return "unknown"
        return "other"
    # Recognized medicine codes and RASi maps use the same pinned RxNorm release.
    # An unmatched free-text name alone does not establish a different drug.
    return "other" if recognized or coded == "non_target" else "unknown"


def dose_status(text):
    if missing(text):
        return "acceptable"
    try:
        value = float(text)
    except ValueError:
        return "unknown"
    if not math.isfinite(value):
        return "unknown"
    return "acceptable" if value > 0 else "not_administered"


def evidence(name, vocab, code, route, raw_route, dose, maps, catalog):
    """Return independent record evidence for the named IV pressor and oral-medication proxies."""
    status = dose_status(dose)
    if explicit_nonadministration(name) or status == "not_administered":
        return None
    route = route_kind(route, raw_route)
    category = medication_phenotype_candidate(name)
    coded, product = coded_identity(vocab, code, maps, catalog)
    identity = drug_identity(name, coded, product, catalog["brands"])
    pressor = None
    if category == "vasopressor":
        if route in {"iv", "unresolved"}:
            if (
                coded == "ambiguous"
                or identity == "rasi"
                or product is not None
                and product[:2] != "00"
            ):
                pressor = "identity_unknown"
            else:
                pressor = "route_unknown" if route == "unresolved" else "documented"
    elif route in {"iv", "unresolved"} and normalize(name) in UNKNOWN:
        pressor = "identity_unknown"
    oral = None
    if identity != "rasi" and route in {"oral", "unresolved"}:
        if identity == "unknown":
            oral = "identity_unknown"
        else:
            oral = "documented" if route == "oral" else "route_unknown"
    if status == "unknown":
        pressor = "dose_unknown" if pressor == "documented" else pressor
        oral = "dose_unknown" if oral == "documented" else oral
    return pressor, oral, category == "vasopressor" and route == "unresolved"


def _result(flags, bad, witnessed):
    for flag in ("documented", "route_unknown", "identity_unknown", "dose_unknown"):
        if flag in flags:
            return flag
    if bad:
        return "link_or_record_uncertain"
    return "no_documented_candidate" if witnessed else "no_verified_amed"
