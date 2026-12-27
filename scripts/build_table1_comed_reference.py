from collections import defaultdict
import gzip
import hashlib
import json
import re
from zipfile import ZipFile
from build_rxnorm_ndc_reference import RELEASE_MD5, _rrf_rows
from table1_comed_vocabulary import CLASSES, form, named_mask, normalize

CATALOG_SHA256 = "6b6f5e6da02200cb8587d8bc3514cf8cabebcb8bbe9064258946ab4059ff6fc4"
PRODUCTS = {"SCD", "SBD", "BPCK", "GPCK"}
TYPES = PRODUCTS | {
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


def build(catalog, archive_path, output):
    content = catalog.read_bytes()
    if hashlib.sha256(content).hexdigest() != CATALOG_SHA256:
        raise ValueError("RxNav catalog checksum mismatch")
    if hashlib.md5(archive_path.read_bytes(), usedforsecurity=False).hexdigest() != RELEASE_MD5:
        raise ValueError("RxNorm release checksum mismatch")
    concepts = json.loads(content)["minConceptGroup"]["minConcept"]
    brands = defaultdict(set)
    lookup = {}
    for item in concepts:
        cui, tty, name = item["rxcui"], item["tty"], item["name"]
        if tty not in TYPES:
            continue
        # Derive product membership from the ingredient-bearing normalized name.
        base = re.sub(r"\[[^\[\]]+\]", " ", name)
        normal = normalize(base)
        mask = named_mask(normal)
        lookup[cui] = f"{mask:02x}" + (form(normal) if mask else "U")
        brand = re.search(r"\[([^\[\]]+)\]\s*$", name) if tty in PRODUCTS else None
        if brand:
            brands[normalize(brand[1])].add(mask)
    aliases = {brand: next(iter(v)) for brand, v in brands.items() if len(v) == 1 and 0 not in v}
    for item in concepts:
        if item["tty"] == "BN" and (mask := aliases.get(normalize(item["name"]))):
            lookup[item["rxcui"]] = f"{mask:02x}U"
    products = {c["rxcui"] for c in concepts if c["tty"] in PRODUCTS}
    packages = defaultdict(set)
    with ZipFile(archive_path) as z:
        for row in _rrf_rows(z, "RXNSAT.RRF", 13):
            if (
                row[8] == b"NDC"
                and row[9] == b"RXNORM"
                and row[11] == b"N"
                and row[12] == b"4096"
                and re.fullmatch(rb"[0-9]{11}", row[10])
            ):
                cui = row[0].decode("ascii")
                packages[row[10].decode("ascii")].add(lookup.get(cui) if cui in products else None)
    ndc = {k: next(iter(v)) for k, v in packages.items() if len(v) == 1 and None not in v}
    doc = {
        "schema": 1,
        "classes": CLASSES,
        "release": "02-Nov-2026",
        "catalog_sha256": CATALOG_SHA256,
        "archive_md5": RELEASE_MD5,
        "rx": lookup,
        "ndc": ndc,
        "brands": aliases,
    }
    with output.open("wb") as stream:
        with gzip.GzipFile(
            filename="", fileobj=stream, mode="wb", mtime=0, compresslevel=9
        ) as compressed:
            compressed.write(
                json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
            )
    print(
        f"RxCUI: {len(lookup)} ({sum(x[:2] != '00' for x in lookup.values())} target candidates); "
        f"NDC: {len(ndc)} ({sum(x[:2] != '00' for x in ndc.values())} target candidates)."
    )
