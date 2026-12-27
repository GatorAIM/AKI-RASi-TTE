from collections import Counter, defaultdict
import csv
import hashlib
import json
import re
from zipfile import ZipFile
from build_rxnorm_ndc_reference import RELEASE_MD5, _rrf_rows
from tte_acei_arb.medication_audit import GENERICS
from tte_acei_arb.prior_medication_inputs import _ingredient

RELEASE = "02-Nov-2026"
BASE_URL = "https://rxnav.nlm.nih.gov/REST"
PRODUCT_TYPES = {"SCD", "SBD", "GPCK", "BPCK"}
CODE_TYPES = PRODUCT_TYPES | {
    "IN",
    "PIN",
    "MIN",
    "BN",
    "SCDC",
    "SBDC",
    "SCDF",
    "SBDF",
    "SCDG",
    "SBDG",
    "SCDFP",
    "SBDFP",
    "SCDGP",
}
GROUPS = set(GENERICS) | {"enalaprilat", "arni"}
_RXCUI = re.compile(r"[1-9][0-9]{0,9}")
_NDC = re.compile(r"[0-9]{11}")
_BRAND = re.compile(r"\[([^\[\]]+)\]\s*$")


def catalog_codes(document):
    concepts = {}
    for item in document["minConceptGroup"]["minConcept"]:
        code, name, tty = item["rxcui"], item["name"], item["tty"]
        if not _RXCUI.fullmatch(code) or code in concepts:
            raise ValueError("Invalid or duplicate RxCUI in the public concept catalog.")
        concepts[code] = (tty, name)
    return concepts


def _concept_ingredients(concepts):
    # A terminal bracketed brand on a normalized product can establish an exact BN
    # alias if every observed product with that brand has the same target group.
    brands = defaultdict(set)
    ingredients = {}
    for code, (tty, name) in concepts.items():
        if tty not in CODE_TYPES:
            continue
        ingredient, status = _ingredient(name)
        if ingredient is None and status == "ambiguous_name_candidate":
            ingredient = "ambiguous"
        ingredients[code] = ingredient
        brand = _BRAND.search(name) if tty in PRODUCT_TYPES else None
        if brand:
            brands[brand[1].casefold()].add(ingredient)
    for code, (tty, name) in concepts.items():
        if tty == "BN" and ingredients[code] is None:
            match = brands.get(name.casefold(), set())
            if len(match) == 1 and next(iter(match)) in GROUPS:
                ingredients[code] = next(iter(match))
    return ingredients


def _target_products(concepts, ingredients):
    return {
        code
        for code, (tty, _) in concepts.items()
        if tty in PRODUCT_TYPES and ingredients.get(code) in GROUPS
    }


def _write_json(path, value, *, indent=None):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=indent) + "\n", encoding="utf-8")
    temporary.replace(path)


def _history_links(histories, products):
    if set(histories) != products:
        raise ValueError("Public NDC histories do not match all target product concepts.")
    for product, document in histories.items():
        if document == {}:  # RxNav omits empty objects for products with no known NDC history.
            continue
        records = document["historicalNdcConcept"].get("historicalNdcTime", [])
        for record in records:
            origin, status = record["rxcui"], record["status"]
            if (
                not _RXCUI.fullmatch(origin)
                or status not in {"direct", "indirect"}
                or (status == "direct") != (origin == product)
            ):
                raise ValueError("Invalid RxCUI history relation in the public snapshot.")
            for period in record["ndcTime"]:
                ndcs = period["ndc"]
                if len(ndcs) != 1 or not _NDC.fullmatch(ndcs[0]):
                    raise ValueError("Invalid CMS-11 NDC in the public history snapshot.")
                yield product, origin, ndcs[0]


def _release_links(archive):
    for row in _rrf_rows(archive, "RXNSAT.RRF", 13):
        if row[8:10] == [b"NDC", b"RXNORM"] and row[11:13] == [b"N", b"4096"]:
            code, ndc = row[0].decode("ascii"), row[10].decode("ascii")
            if _RXCUI.fullmatch(code) and _NDC.fullmatch(ndc):
                yield code, ndc


def _release_brand_groups(archive):
    for row in _rrf_rows(archive, "RXNREL.RRF", 16):
        if row[7] == b"has_ingredient" and row[10] == b"RXNORM" and row[15] == b"4096":
            # RXNREL describes RXCUI2 in relation to RXCUI1.
            yield row[0].decode("ascii"), row[4].decode("ascii")


def _build_rows(concepts, histories, release_links, brand_group_links=()):
    ingredients = _concept_ingredients(concepts)
    products = _target_products(concepts, ingredients)
    rx = defaultdict(set)
    for code, ingredient in ingredients.items():
        if ingredient is not None:
            rx[code].add(ingredient)

    # A branded dose-form group can contain only its trade name and dose form.
    # The linked BN supplies identity even when the group's name lacks a match.
    linked_groups = defaultdict(set)
    for brand, group in brand_group_links:
        if concepts.get(brand, (None,))[0] == "BN" and concepts.get(group, (None,))[0] == "SBDG":
            linked_groups[group].add(ingredients[brand])
    for group, linked_ingredients in linked_groups.items():
        if group in rx or linked_ingredients & GROUPS:
            rx[group].update(linked_ingredients)

    packages = defaultdict(set)
    historical_packages = set()
    for product, origin, ndc in _history_links(histories, products):
        target = ingredients[product]
        historical_packages.add(ndc)
        packages[ndc].add(target)
        if origin in ingredients:
            # A normalized archived name is independent evidence, including
            # the case where its active ingredient is outside the study set.
            packages[ndc].add(ingredients[origin])
        else:
            # The historical endpoint reports a direct or inherited RxNorm link.
            # A prior RxCUI without a standardized name can use inherited consensus.
            rx[origin].add(target)

    current_packages = set()
    for product, ndc in release_links:
        ingredient = ingredients.get(product)
        if ndc in packages or ingredient is not None:
            packages[ndc].add(ingredient)
            if ingredient in GROUPS:
                current_packages.add(ndc)

    def resolve(values):
        value = next(iter(values)) if len(values) == 1 else "ambiguous"
        return value or "ambiguous"

    rows = [("RX", code, resolve(values)) for code, values in rx.items()]
    rows += [("ND", code, resolve(values)) for code, values in packages.items()]
    coverage = {
        "historical_ndcs_outside_current_snapshot": len(historical_packages - current_packages),
        "historical_product_queries": len(products),
        "product_queries_without_ndc_history": sum(not document for document in histories.values()),
    }
    return sorted(rows), coverage


def _digest(path, method):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, method).hexdigest()


def build(cache, cpc_zip, output):
    if _digest(cpc_zip, lambda: hashlib.md5(usedforsecurity=False)) != RELEASE_MD5:
        raise ValueError("Public Current Prescribable Content archive has an unexpected checksum.")
    catalog_path = cache / "allstatus_20261102.json"
    history_path = cache / "historical_ndcs_20261102.json"
    concepts = catalog_codes(json.loads(catalog_path.read_text(encoding="utf-8")))
    snapshot = json.loads(history_path.read_text(encoding="utf-8"))
    if snapshot["version"]["version"] != RELEASE:
        raise ValueError("Public history release does not match the expected RxNorm version.")
    with ZipFile(cpc_zip) as archive:
        rows, coverage = _build_rows(
            concepts, snapshot["products"], _release_links(archive), _release_brand_groups(archive)
        )
    counts = {
        system: dict(sorted(Counter(value for kind, _, value in rows if kind == system).items()))
        for system in ("RX", "ND")
    }
    if any(not GROUPS <= counts[system].keys() for system in counts):
        raise ValueError("At least one study group is absent from a reference vocabulary.")
    with output.open("w", encoding="ascii", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("code_system", "code", "ingredient"))
        writer.writerows(rows)
    metadata = {
        "rxnav": snapshot["version"],
        "sources": {
            "all_status_sha256": _digest(catalog_path, "sha256"),
            "historical_ndcs_sha256": _digest(history_path, "sha256"),
            "cpc_md5": RELEASE_MD5,
            "concept_endpoint": BASE_URL + "/allstatus.json?status=ALL",
            "historical_ndc_endpoint": BASE_URL + "/rxcui/{rxcui}/allhistoricalndcs.json?history=2",
            "cpc_release_archive": "https://download.nlm.nih.gov/rxnorm/RxNorm_full_prescribe_11022026.zip",
        },
        "csv_sha256": _digest(output, "sha256"),
        "rows": len(rows),
        "counts": counts,
        **coverage,
    }
    _write_json(output.with_suffix(".json"), metadata, indent=2)
    return metadata
