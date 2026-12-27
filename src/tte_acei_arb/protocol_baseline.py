BASELINE_RULE = "mean_A_minus_30_through_first_linked_inpatient_SCr"


def prepare_protocol_baselines(connection):
    """Build one baseline row per index stay from deduplicated measurement facts."""
    connection.execute("""CREATE OR REPLACE TEMP TABLE raki_first_inpatient AS
        WITH linked AS (
            SELECT i.stay_key, p.day, p.value, p.low_second, p.high_second,
                   min(p.high_second) OVER (PARTITION BY i.stay_key) AS earliest_high,
                   ((p.day = i.admit_day AND (p.second IS NULL OR i.admit_second IS NULL))
                       OR (p.day = i.discharge_day AND (p.second IS NULL OR i.discharge_second IS NULL)))
                       AS boundary_uncertain
            FROM rough_index i JOIN raki_points p
              ON p.patient = i.patient AND p.source = i.source AND p.encounter = i.encounter
             AND p.day BETWEEN i.admit_day AND i.discharge_day
            WHERE (p.day != i.admit_day OR p.second IS NULL OR i.admit_second IS NULL
                       OR p.second >= i.admit_second)
              AND (p.day != i.discharge_day OR p.second IS NULL OR i.discharge_second IS NULL
                       OR p.second <= i.discharge_second)
        )
        SELECT stay_key, min(day) AS first_day,
               CASE WHEN count(DISTINCT value) = 1 THEN min(value) END AS first_value,
               count(*) AS possible_first_measurements,
               bool_or(boundary_uncertain) AS boundary_uncertain
        FROM linked WHERE low_second <= earliest_high
        GROUP BY stay_key""")
    connection.execute("""CREATE OR REPLACE TEMP TABLE raki_baselines AS
        WITH prior AS (
            SELECT i.stay_key, p.day, p.value,
                   p.day < i.admit_day OR p.second < i.admit_second AS proven_before
            FROM rough_index i JOIN raki_points p ON p.patient = i.patient
             AND p.day BETWEEN i.admit_day - 30 AND i.admit_day
            WHERE p.day < i.admit_day OR p.second < i.admit_second
               OR ((p.second IS NULL OR i.admit_second IS NULL)
                   AND NOT coalesce(p.source = i.source AND p.encounter = i.encounter, false))
        ), components AS (
            SELECT p.stay_key, p.day, p.value
            FROM prior p JOIN raki_first_inpatient f USING (stay_key)
            WHERE p.proven_before AND f.first_value IS NOT NULL
            UNION ALL
            SELECT stay_key, first_day, first_value FROM raki_first_inpatient WHERE first_value IS NOT NULL
        ), statistics AS (
            SELECT stay_key, avg(value) AS baseline,
                   count(DISTINCT day)::INTEGER AS baseline_days,
                   count(*) AS baseline_measurements
            FROM components GROUP BY stay_key
        ), ambiguous_prior AS (
            SELECT stay_key, count(*) AS excluded_ambiguous_preadmission_measurements
            FROM prior WHERE proven_before IS NOT TRUE GROUP BY stay_key
        )
        SELECT i.stay_key, s.baseline, coalesce(s.baseline_days, 0) AS baseline_days,
               f.first_value AS first_inpatient_scr,
               CASE WHEN f.stay_key IS NULL THEN 'protocol_first_inpatient_missing'
                    WHEN f.first_value IS NULL THEN 'protocol_first_inpatient_unresolved'
                    WHEN s.baseline_measurements = 1 THEN 'protocol_first_inpatient_only'
                    ELSE 'protocol_prior_and_first_inpatient' END AS baseline_method,
               coalesce(s.baseline_measurements, 0) AS baseline_measurements,
               coalesce(f.possible_first_measurements, 0) AS possible_first_measurements,
               coalesce(f.boundary_uncertain, false) AS first_inpatient_boundary_uncertain,
               coalesce(p.excluded_ambiguous_preadmission_measurements, 0)
                   AS excluded_ambiguous_preadmission_measurements
        FROM rough_index i LEFT JOIN raki_first_inpatient f USING (stay_key)
        LEFT JOIN statistics s USING (stay_key) LEFT JOIN ambiguous_prior p USING (stay_key)""")


def summarize_protocol_baselines(connection):
    """Report baseline sources and measurement-order issues without patient records."""
    by_method = dict(
        connection.execute("""SELECT baseline_method, count(*)
        FROM raki_baselines GROUP BY baseline_method ORDER BY baseline_method""").fetchall()
    )
    ambiguity = connection.execute("""SELECT
            count(*) FILTER (WHERE possible_first_measurements > 1 AND baseline IS NOT NULL),
            count(*) FILTER (WHERE first_inpatient_boundary_uncertain),
            count(*) FILTER (WHERE excluded_ambiguous_preadmission_measurements > 0)
        FROM raki_baselines""").fetchone()
    return {
        "index_stays_by_method": by_method,
        "stays_with_multiple_possible_first_tests_same_value": ambiguity[0],
        "stays_with_uncertain_clock_on_first_test_admission_or_discharge_date": ambiguity[1],
        "stays_with_excluded_admission_day_measurement_of_uncertain_pre_admission_order": ambiguity[2],
        "method": "Mean of distinct normalized preadmission SCr measurements and the first linked inpatient SCr. "
        "Calendar days A-30 through A-1 are inclusive. Admission-day tests before a known admission "
        "clock also qualify. When plausible earliest tests have differing values, baseline is unknown.",
    }
