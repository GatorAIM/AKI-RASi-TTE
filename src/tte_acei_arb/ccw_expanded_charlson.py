from collections import defaultdict
from .ccw_charlson import age_free_charlson_score, charlson_domains
from .ccw_medication_covariates import _validate_cohort
from .table_one_comorbidity_scan import LOOKBACK_DAYS, _ICD9_SHAPE, _ICD10_SHAPE


def scan_charlson_scores(db, cohort):
    """Return one observed score per stay, or None when no usable baseline DX exists.

    The global patient ID permits cross-system preadmission history. Source plus
    encounter distinguishes visits. Only a dated diagnosis can establish timing.
    The index visit is already validated as inpatient at cohort construction.
    """
    keys = _validate_cohort(cohort)
    scores = dict.fromkeys(keys)
    if not cohort:
        return scores
    roster = [(patient, *stay[:4], stay[5]) for patient, stay in cohort.items()]
    db.execute(
        """CREATE OR REPLACE TEMP TABLE _expanded_cci_observed AS
        WITH roster AS (
            SELECT unnest(?::VARCHAR[]) AS patient, unnest(?::BIGINT[]) AS stay_key,
                   unnest(?::VARCHAR[]) AS index_source, unnest(?::VARCHAR[]) AS index_encounter,
                   unnest(?::INTEGER[]) AS index_admit, unnest(?::INTEGER[]) AS d0
        ), dated AS (
            SELECT r.stay_key, d.source, d.encounter, d.event_day, d.code_type, d.code,
                   d.source = r.index_source AND d.encounter = r.index_encounter AS is_index,
                   CASE WHEN d.enc_type IN ('IP','EI') THEN 'inpatient'
                        WHEN d.enc_type IN ('AV','OA') THEN 'ambulatory' END AS setting,
                   d.admit_day, r.index_admit, r.d0
            FROM rough_dx d JOIN roster r USING (patient)
            WHERE d.event_day BETWEEN greatest(1, r.index_admit - ?) AND r.d0
              AND trim(d.source) <> '' AND trim(d.encounter) <> ''
              AND (d.admit_day IS NULL OR d.admit_day BETWEEN 1 AND d.event_day)
        ), prior_rows AS (
            SELECT * FROM dated WHERE NOT is_index AND event_day < index_admit AND setting IS NOT NULL
        ), prior_visits AS (
            SELECT stay_key, source, encounter FROM prior_rows
            GROUP BY stay_key, source, encounter
            HAVING count(DISTINCT setting) = 1
               AND count(DISTINCT event_day) FILTER (WHERE setting = 'ambulatory') <= 1
        ), eligible AS (
            SELECT p.stay_key, p.setting, p.event_day, p.code_type, p.code
            FROM prior_rows p JOIN prior_visits USING (stay_key, source, encounter)
            UNION ALL
            SELECT stay_key, 'inpatient', event_day, code_type, code FROM dated
            WHERE is_index AND event_day BETWEEN index_admit AND d0
              AND (admit_day IS NULL OR admit_day = index_admit)
        )
        SELECT DISTINCT * FROM eligible
        WHERE (code_type = '09' AND regexp_full_match(code, ?))
           OR (code_type = '10' AND regexp_full_match(code, ?))""",
        [*map(list, zip(*roster, strict=True)), LOOKBACK_DAYS, _ICD9_SHAPE, _ICD10_SHAPE],
    )

    observed_keys = db.execute("SELECT DISTINCT stay_key FROM _expanded_cci_observed").fetchall()
    for (key,) in observed_keys:
        scores[key] = 0
    distinct_codes = db.execute(
        "SELECT DISTINCT code_type, code FROM _expanded_cci_observed"
    ).fetchall()
    mapped_codes = [
        (kind, code, domain)
        for kind, code in distinct_codes
        for domain in sorted(charlson_domains(kind, code))
    ]
    if mapped_codes:
        qualified = db.execute(
            """WITH codebook AS (
                SELECT unnest(?::VARCHAR[]) AS code_type, unnest(?::VARCHAR[]) AS code,
                       unnest(?::VARCHAR[]) AS domain
            ) SELECT stay_key, domain FROM _expanded_cci_observed JOIN codebook USING(code_type, code)
            GROUP BY stay_key, domain
            HAVING bool_or(setting = 'inpatient')
               OR count(DISTINCT event_day) FILTER (WHERE setting = 'ambulatory') >= 2""",
            [*map(list, zip(*mapped_codes, strict=True))],
        ).fetchall()
        domains = defaultdict(set)
        for key, domain in qualified:
            domains[key].add(domain)
        for key, conditions in domains.items():
            scores[key] = age_free_charlson_score(conditions)
    return scores
