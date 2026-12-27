from collections import defaultdict
from collections.abc import Iterable
import re

_DOMAIN_ROWS = (
    ("myocardial_infarction", 1, "410 412", "I21 I22 I252"),
    (
        "heart_failure",
        1,
        "39891 40201 40211 40291 40401 40403 40411 40413 40491 40493 4254 4255 4257 4258 4259 428",
        "I43 I50 I099 I110 I130 I132 I255 I420 I425 I426 I427 I428 I429 P290",
    ),
    (
        "peripheral_vascular_disease",
        1,
        "0930 4373 440 441 4431 4432 4438 4439 4471 5571 5579 V434",
        "I70 I71 I731 I738 I739 I771 I790 I792 K551 K558 K559 Z958 Z959",
    ),
    (
        "cerebrovascular_disease",
        1,
        "36234 430 431 432 433 434 435 436 437 438",
        "G45 G46 I60 I61 I62 I63 I64 I65 I66 I67 I68 I69 H340",
    ),
    ("dementia", 1, "290 2941 3312", "F00 F01 F02 F03 G30 F051 G311"),
    (
        "chronic_pulmonary_disease",
        1,
        "4168 4169 490 491 492 493 494 495 496 500 501 502 503 504 505 5064 5081 5088",
        "J40 J41 J42 J43 J44 J45 J46 J47 J60 J61 J62 J63 J64 J65 J66 J67 I278 I279 J684 J701 J703",
    ),
    (
        "rheumatic_disease",
        1,
        "4465 7100 7101 7102 7103 7104 7140 7141 7142 7148 725",
        "M05 M32 M33 M34 M06 M315 M351 M353 M360",
    ),
    ("peptic_ulcer_disease", 1, "531 532 533 534", "K25 K26 K27 K28"),
    (
        "mild_liver_disease",
        1,
        "07022 07023 07032 07033 07044 07054 0706 0709 570 571 5733 5734 5738 5739 V427",
        "B18 K73 K74 K700 K701 K702 K703 K709 K717 K713 K714 K715 K760 K762 K763 K764 K768 K769 Z944",
    ),
    (
        "diabetes_uncomplicated",
        1,
        "2500 2501 2502 2503 2508 2509",
        "E100 E101 E106 E108 E109 E110 E111 E116 E118 E119 E120 E121 E126 E128 E129 "
        "E130 E131 E136 E138 E139 E140 E141 E146 E148 E149",
    ),
    (
        "diabetes_complicated",
        2,
        "2504 2505 2506 2507",
        "E102 E103 E104 E105 E107 E112 E113 E114 E115 E117 E122 E123 E124 E125 E127 "
        "E132 E133 E134 E135 E137 E142 E143 E144 E145 E147",
    ),
    (
        "hemiplegia_or_paraplegia",
        2,
        "3341 342 343 3440 3441 3442 3443 3444 3445 3446 3449",
        "G81 G82 G041 G114 G801 G802 G830 G831 G832 G833 G834 G839",
    ),
    (
        "renal_disease",
        2,
        "40301 40311 40391 40402 40403 40412 40413 40492 40493 582 5830 5831 5832 5834 5836 5837 "
        "585 586 5880 V420 V451 V56",
        "N18 N19 N052 N053 N054 N055 N056 N057 N250 I120 I131 N032 N033 N034 N035 N036 N037 "
        "Z490 Z491 Z492 Z940 Z992",
    ),
    (
        "malignancy",
        2,
        "140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 "
        "163 164 165 170 171 172 174 175 176 179 180 181 182 183 184 185 186 187 188 189 190 191 "
        "192 193 194 195 200 201 202 203 204 205 206 207 208 2386",
        "C00 C01 C02 C03 C04 C05 C06 C07 C08 C09 C10 C11 C12 C13 C14 C15 C16 C17 C18 C19 C20 C21 "
        "C22 C23 C24 C25 C26 C30 C31 C32 C33 C34 C37 C38 C39 C40 C41 C43 C45 C46 C47 C48 C49 C50 "
        "C51 C52 C53 C54 C55 C56 C57 C58 C60 C61 C62 C63 C64 C65 C66 C67 C68 C69 C70 C71 C72 C73 "
        "C74 C75 C76 C81 C82 C83 C84 C85 C88 C90 C91 C92 C93 C94 C95 C96 C97",
    ),
    (
        "moderate_severe_liver_disease",
        3,
        "4560 4561 4562 5722 5723 5724 5728",
        "K704 K711 K721 K729 K765 K766 K767 I850 I859 I864 I982",
    ),
    ("metastatic_solid_tumor", 6, "196 197 198 199", "C77 C78 C79 C80"),
    ("aids_hiv", 6, "042 043 044", "B20 B21 B22 B24"),
)
_WEIGHTS = {domain: weight for domain, weight, _, _ in _DOMAIN_ROWS}
CHARLSON_DOMAINS = tuple(_WEIGHTS)
CHARLSON_PREFIXES = {
    "09": {domain: tuple(icd9.split()) for domain, _, icd9, _ in _DOMAIN_ROWS},
    "10": {domain: tuple(icd10.split()) for domain, _, _, icd10 in _DOMAIN_ROWS},
}
_SEVERITY_PAIRS = (
    ("diabetes_uncomplicated", "diabetes_complicated"),
    ("mild_liver_disease", "moderate_severe_liver_disease"),
    ("malignancy", "metastatic_solid_tumor"),
)


def _index_prefixes(by_domain):
    """Preserve multiple domains for one prefix such as ICD-9-CM 404.03."""
    matches = defaultdict(set)
    for domain, prefixes in by_domain.items():
        for prefix in prefixes:
            matches[prefix].add(domain)
    return {prefix: frozenset(domains) for prefix, domains in matches.items()}


_PREFIX_INDEX = {v: _index_prefixes(by_domain) for v, by_domain in CHARLSON_PREFIXES.items()}
_VOCABULARIES = {
    "09": "09",
    "9": "09",
    "ICD9": "09",
    "ICD9CM": "09",
    "ICD-9": "09",
    "ICD-9-CM": "09",
    "10": "10",
    "ICD10": "10",
    "ICD10CM": "10",
    "ICD-10": "10",
    "ICD-10-CM": "10",
}
_CODE_SHAPES = {
    "09": re.compile(r"(?:[0-9]{3}|V[0-9]{2})(?:\.?[0-9]{1,2})?", re.ASCII),
    "10": re.compile(r"[A-Z][0-9][A-Z0-9](?:\.?[0-9A-Z]{1,4})?", re.ASCII),
}


def charlson_domains(dx_type: str, code: str) -> frozenset[str]:
    """Return all domains of a syntactically valid typed diagnosis code."""
    if not isinstance(dx_type, str) or not isinstance(code, str):
        return frozenset()
    vocabulary = _VOCABULARIES.get(dx_type.strip().upper())
    code = code.strip().upper()
    if vocabulary is None or _CODE_SHAPES[vocabulary].fullmatch(code) is None:
        return frozenset()
    code = code.replace(".", "")
    index = _PREFIX_INDEX[vocabulary]
    return frozenset(
        domain for width in range(3, min(5, len(code)) + 1) for domain in index.get(code[:width], ())
    )


def age_free_charlson_score(domains: Iterable[str]) -> int:
    """Sum each supported disease group once after suppressing less severe forms."""
    present = set(domains)
    if not present.issubset(_WEIGHTS):
        raise ValueError("Unsupported Charlson domain.")
    for mild, severe in _SEVERITY_PAIRS:
        if severe in present:
            present.discard(mild)
    return sum(_WEIGHTS[domain] for domain in present)


MAX_CCI_NO_AGE = age_free_charlson_score(CHARLSON_DOMAINS)
