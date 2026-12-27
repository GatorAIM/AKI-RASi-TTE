from functools import lru_cache
import gzip
import os
import json
import re

CLASSES = (
    "Loop diuretics",
    "Statins",
    "Calcium channel blockers",
    "β-Blockers",
    "NSAIDs",
    "Proton pump inhibitors",
    "Aminoglycosides",
    "Glucose-lowering agents",
)
ALL = frozenset(CLASSES)
INGREDIENTS = (
    "bumetanide|furosemide|frusemide|torsemide|torasemide|ethacrynic acid|ethacrynate|piretanide",
    "atorvastatin|cerivastatin|fluvastatin|lovastatin|pitavastatin|pravastatin|rosuvastatin|simvastatin",
    "amlodipine|clevidipine|felodipine|isradipine|lacidipine|lercanidipine|levamlodipine|manidipine|"
    "mepirodipine|nicardipine|nifedipine|nilvadipine|nimodipine|nisoldipine|nitrendipine|mibefradil|"
    "etripamil|gallopamil|verapamil|diltiazem|bepridil|fendiline|lidoflazine|perhexiline",
    "alprenolol|bopindolol|bupranolol|carteolol|mepindolol|nadolol|oxprenolol|penbutolol|pindolol|"
    "propranolol|sotalol|tertatolol|timolol|acebutolol|atenolol|betaxolol|bisoprolol|celiprolol|esmolol|"
    "landiolol|metoprolol|nebivolol|practolol|talinolol|carvedilol|labetalol",
    "clofezone|kebuzone|mofebutazone|oxyphenbutazone|phenylbutazone|aceclofenac|acemetacin|bufexamac|"
    "bumadizone|diclofenac|etodolac|indomethacin|indometacin|ketorolac|lonazolac|proglumetacin|sulindac|"
    "tolmetin|zomepirac|droxicam|lornoxicam|meloxicam|piroxicam|tenoxicam|alminoprofen|dexketoprofen|"
    "fenbufen|fenoprofen|flurbiprofen|ibuprofen|ketoprofen|loxoprofen|naproxen|oxaprozin|suprofen|"
    "tiaprofenic acid|flufenamic acid|meclofenamic acid|meclofenamate|mefenamic acid|tolfenamic acid|"
    "celecoxib|etoricoxib|parecoxib|rofecoxib|valdecoxib|apazone|feprazone|nabumetone|niflumic acid|"
    "nimesulide|diflunisal|salsalate",
    "dexlansoprazole|esomeprazole|lansoprazole|omeprazole|pantoprazole|rabeprazole|ilaprazole",
    "streptomycin|amikacin|arbekacin|dibekacin|gentamicin|gentamycin|kanamycin|neomycin|netilmicin|"
    "plazomicin|sisomicin|tobramycin|paromomycin",
    "insulin|metformin|phenformin|acetohexamide|carbutamide|chlorpropamide|glibornuride|gliclazide|"
    "glimepiride|glipizide|gliquidone|glyburide|glibenclamide|tolazamide|tolbutamide|glymidine|acarbose|"
    "miglitol|pioglitazone|rosiglitazone|troglitazone|alogliptin|linagliptin|saxagliptin|sitagliptin|"
    "vildagliptin|albiglutide|dulaglutide|exenatide|liraglutide|lixisenatide|semaglutide|bexagliflozin|"
    "canagliflozin|dapagliflozin|empagliflozin|ertugliflozin|sotagliflozin|nateglinide|pramlintide|"
    "repaglinide|tirzepatide",
)
COMMON_BRANDS = (
    "lasix|bumex|demadex|edecrin",
    "lipitor|crestor|zocor|pravachol|mevacor|lescol|livalo",
    "norvasc|procardia|adalat|cardizem|cartia|calan|verelan|cleviprex",
    "lopressor|toprol|coreg|tenormin|bystolic|inderal|trandate|brevibloc|betapace|timoptic",
    "advil|motrin|aleve|naprosyn|toradol|voltaren|celebrex|mobic|indocin",
    "prilosec|nexium|protonix|prevacid|aciphex|dexilant",
    "garamycin|nebcin|amikin|tobrex|tobi",
    "lantus|humalog|humulin|novolog|novolin|basaglar|tresiba|levemir|toujeo|apidra|glucophage|januvia|"
    "jardiance|ozempic|victoza|mounjaro|farxiga|trulicity|rybelsus|invokana|fiasp|glucotrol",
)
UNKNOWN = {
    "",
    "0",
    "ni",
    "un",
    "ot",
    "na",
    "n a",
    "unk",
    "unknown",
    "unknown medication",
    "other",
    "medication",
    "medication unknown",
    "unspecified",
    "not available",
}
TOKEN = re.compile(r"[a-z0-9]+")
NONADMIN = re.compile(
    r"\b(?:not (?:administered|given|taken|received)|no dose given|held|withheld|refused|"
    r"cancell?ed|discontinued (?:order|before administration)|allerg(?:ic|y) to|placebo)\b"
)
SUPPLY = re.compile(
    r"\b(?:insulin like growth|insulin receptor|insulin antibod(?:y|ies)|insulin assay|"
    r"insulin sensitivity|insulin levels?|insulin tolerance test|pen needles?|syringe needles?|"
    r"insulin syringes?|insulin pen needles?|insulin pump (?:supplies|reservoir|cartridge|devices?)|"
    r"insulin (?:pump|pumps)$|test strips?|pump supplies|infusion sets?|lancets?)\b"
)
ALIAS = {}
for index, (ingredients, brands) in enumerate(zip(INGREDIENTS, COMMON_BRANDS)):
    for word in (ingredients + "|" + brands).casefold().split("|"):
        ALIAS[word] = ALIAS.get(word, 0) | (1 << index)
PHRASES = tuple((a, m) for a, m in ALIAS.items() if " " in a)


def normalize(value):
    return " ".join(TOKEN.findall(str(value or "").lower()))


def explicit_nonadministration(name):
    normal = normalize(name)
    return bool(NONADMIN.search(normal) or SUPPLY.search(normal))


def named_mask(normal):
    if SUPPLY.search(normal):
        return 0
    mask = 0
    for word in normal.split():
        mask |= ALIAS.get(word, 0)
    for phrase, value in PHRASES:
        if " " + phrase + " " in " " + normal + " ":
            mask |= value
    return mask


LOCAL = re.compile(
    r"\b(?:ophth(?:almic)?|opht|optic|intraocular|intravitreal|ocular|eye|eyedrops?|otic|ear|"
    r"topical|cutaneous|dermal|ophthalmological|intra ?articular|intra ?ocular|ophth soln|"
    r"vaginal|intrathecal|intraventricular|intraperitoneal|irrigation|mouthwash|swish|ointment|cream|shampoo|gel forming ophthalmic)\b"
)
INHALED = re.compile(
    r"\b(?:inhalation|inhaled|nebulized|nebulisation|nebulization|nebulizer|inhalant|inhl)\b"
)
ENTERAL = re.compile(
    r"\b(?:oral|orally|po|tablet|tablets|capsule|capsules|enteral|g tube|ng tube|"
    r"peg tube|nasogastric|orogastric|gastrostomy|intragastric|nasojejunal|intrajejunal|rectal|suppository|sublingual|26643006)\b"
)
PARENTERAL = re.compile(
    r"\b(?:iv|ivpb|ivp|intravenous|intravenously|intramuscular|intramuscularly|"
    r"im|subcutaneous|subcutaneously|subcut|sc|sq|iv push|47625008|34206005)\b"
)


def form(text):
    if LOCAL.search(text) or re.search(r"\b(transdermal|patch)\b", text):
        return "L"
    if INHALED.search(text):
        return "I"
    if PARENTERAL.search(text):
        return "P"
    if ENTERAL.search(text):
        return "O"
    if re.search(r"\b(injection|injectable|vial|autoinjector|prefilled pen)\b", text):
        return "J"  # injection alone does not distinguish IV from local injection
    if re.search(r"\bgel\b", text):
        return "L"
    if re.search(r"\b(intranasal|nasal)\b", text):
        return "N"
    return "U"


@lru_cache(maxsize=1)
def reference():
    path = os.environ.get("TTE_MEDICATION_REFERENCE")
    if not path:
        raise ValueError(
            "Set TTE_MEDICATION_REFERENCE to your authorized medication lookup before classifying coded drugs."
        )
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        doc = json.load(stream)
    if doc["classes"] != list(CLASSES):
        raise ValueError("Unexpected Table 1 concomitant medication reference")
    return doc


BRAND_SUFFIX = {
    "mg",
    "mcg",
    "g",
    "ml",
    "unit",
    "units",
    "u",
    "tab",
    "tablet",
    "tablets",
    "cap",
    "capsule",
    "capsules",
    "po",
    "oral",
    "iv",
    "im",
    "inj",
    "injection",
    "solution",
    "extended",
    "release",
    "delayed",
    "xr",
    "er",
    "sr",
    "suspension",
    "subcutaneous",
    "pen",
    "prefilled",
    "vial",
    "sq",
    "sc",
    "once",
    "daily",
}


def brand_mask(normal):
    """Use an exact official brand, allowing a trailing strength or dosage form."""
    aliases = reference()["brands"]
    while normal:
        # Several historical normalized brand labels are generic clinical instructions.
        if (
            normal in aliases
            and normal not in {"ak", "uad", "dilt"}
            and not re.search(r"\b(pain relief|pain reliever|pain killer|fever reducer)\b", normal)
        ):
            return aliases[normal]
        normal, _, last = normal.rpartition(" ")
        if (
            not last.isdigit()
            and last not in BRAND_SUFFIX
            and not re.fullmatch(r"[0-9]+(?:mg|ml|mcg|g|u)", last)
        ):
            break
    return 0


def package_code(code):
    if re.fullmatch(r"[0-9]{11}", code):
        return code
    parts = code.split("-")
    lengths = tuple(map(len, parts))
    if lengths in {(4, 4, 2), (5, 3, 2), (5, 4, 1), (5, 4, 2)} and all(p.isdigit() for p in parts):
        return "".join(p.zfill(w) for p, w in zip(parts, (5, 4, 2)))
    return None


def classify_medication(name, vocabulary, code, route, raw_route=""):
    """Return (documented classes, unresolved classes) for one administration."""
    normal = normalize(name)
    if NONADMIN.search(normal) or SUPPLY.search(normal):
        return frozenset(), frozenset()
    db = reference()
    mask = named_mask(normal) | brand_mask(normal)
    vocab = str(vocabulary or "").strip().upper()
    code = str(code or "").strip()
    entry = None
    if vocab in {"RX", "RXNORM", "RXCUI"}:
        entry = db["rx"].get(code)
    elif vocab in {"ND", "NDC"}:
        entry = db["ndc"].get(package_code(code))
    coded, code_form = 0, "U"
    # Format is one mask byte (two hexadecimal digits), followed by the dose form.
    if entry is not None:
        coded, code_form = int(entry[:2], 16), entry[2:]
    named = normal not in UNKNOWN
    conflicting = entry is not None and named and mask != coded
    candidates = mask | coded
    if not candidates:
        return frozenset(), ALL if not named and entry is None else frozenset()
    confirmed, uncertain = set(), set()
    route_forms = {form(normalize(value)) for value in (route, raw_route)} - {"U"}
    name_form = form(normal)
    form_hints = {name_form, code_form} - {"U", "J"}
    evidence = (route_forms | form_hints) - {"J"}
    if len(evidence) == 1:
        supported_form = next(iter(evidence))
    else:
        supported_form = "J" if "J" in route_forms | {name_form, code_form} else "U"
    for i, label in enumerate(CLASSES):
        bit = 1 << i
        if not candidates & bit:
            continue
        if conflicting and bool(mask & bit) != bool(coded & bit):
            uncertain.add(label)
            continue
        if len(evidence) > 1:
            uncertain.add(label)
            continue
        f = supported_form
        if f == "L":
            continue
        if label == "Aminoglycosides":
            if f == "P":
                confirmed.add(label)
            elif f in {"U", "J"}:
                uncertain.add(label)
            continue
        if f == "I" and label != "Glucose-lowering agents":
            continue
        if f == "N" and label not in {"NSAIDs", "Calcium channel blockers"}:
            continue
        if f in {"U", "J"} and label in {"NSAIDs", "β-Blockers", "Calcium channel blockers"}:
            uncertain.add(label)
            continue
        confirmed.add(label)
    return frozenset(confirmed), frozenset(uncertain)
