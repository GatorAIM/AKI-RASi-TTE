from .medication_audit import AuditInputError
from .protocol_baseline import BASELINE_RULE, prepare_protocol_baselines, summarize_protocol_baselines

RULE_VERSION = "rough_v1"
PROTOCOL_RULE_VERSION = "protocol_pilot_v2"
NUMERIC_TOLERANCE = 1e-9
PATHS = ("observed_dynamic", "presumed_historical", "calendar_proxy_only", "no_signal")
COHORT_FIELDS = (
    "stay_key",
    "patient",
    "source",
    "encounter",
    "admit_day",
    "discharge_day",
    "aki_day",
    "t0_day",
    "baseline",
    "baseline_days",
    "baseline_method",
    "aki_path",
    "aki_stage",
    "aki_scr",
    "observed_outside_current_stay_prior",
)


def _validate(connection):
    invalid_index = connection.execute("""SELECT count(*) FROM rough_index
        WHERE stay_key IS NULL OR patient IS NULL OR trim(patient) = ''
        OR source IS NULL OR trim(source) = '' OR encounter IS NULL OR trim(encounter) = ''
        OR admit_day IS NULL OR discharge_day IS NULL OR admit_day < 1
        OR discharge_day > 3652059 OR discharge_day < admit_day
        OR (admit_second IS NOT NULL AND (admit_second < 0 OR admit_second > 86399))
        OR (discharge_second IS NOT NULL AND (discharge_second < 0 OR discharge_second > 86399))""").fetchone()[
        0
    ]
    duplicates = connection.execute(
        "SELECT count(*) - count(DISTINCT stay_key) FROM rough_index"
    ).fetchone()[0]
    invalid_scr = connection.execute("""SELECT count(*) FROM rough_scr
        WHERE day IS NULL OR day < 1 OR day > 3652059 OR value IS NULL
        OR NOT isfinite(value) OR value <= 0
        OR (second IS NOT NULL AND (second < 0 OR second > 86399))
        OR loinc IS NULL OR loinc NOT IN ('2160-0', '14682-9')""").fetchone()[0]
    if invalid_index or duplicates or invalid_scr:
        raise AuditInputError("Rough AKI input contract failed; no input values logged.")


def _rolling_reference(window):
    """Prior intervals must end before current starts and fit inside window.

    A missing clock represents [00:00:00,23:59:59], at recorded-second precision.
    Different frames cover known/unknown clocks on both sides without a global
    pairwise self join. Ties at an exact recorded second are not ordered.
    """

    def minimum(known, start, end):
        predicate = "second IS NOT NULL" if known else "second IS NULL"
        return (
            f"min(value) FILTER (WHERE {predicate}) OVER (PARTITION BY patient ORDER BY low_second "
            f"RANGE BETWEEN {start} PRECEDING AND {end} PRECEDING)"
        )

    point_current = f"least({minimum(True, window, 1)}, {minimum(False, window, 86400)})"
    interval_current = (
        f"least({minimum(True, window - 86399, 1)}, {minimum(False, window - 86399, 86400)})"
    )
    return f"CASE WHEN second IS NULL THEN {interval_current} ELSE {point_current} END"


def _prepare_measurements(connection, protocol_pilot):
    connection.execute("""CREATE OR REPLACE TEMP TABLE raki_points AS
        SELECT DISTINCT patient, source, encounter, day, second, value,
            day::BIGINT * 86400 + coalesce(second, 0) AS low_second,
            day::BIGINT * 86400 + coalesce(second, 86399) AS high_second
        FROM rough_scr WHERE patient IS NOT NULL AND trim(patient) != ''""")
    if protocol_pilot:
        prepare_protocol_baselines(connection)
    else:
        # Legacy baseline deduplication deliberately differs from the acute
        # detector: acute comparisons retain distinct real recorded clocks.
        connection.execute("""CREATE OR REPLACE TEMP TABLE raki_history AS
            SELECT DISTINCT patient, day, value FROM raki_points""")
        connection.execute("""CREATE OR REPLACE TEMP TABLE raki_baselines AS
            SELECT i.stay_key, avg(h.value) AS baseline,
                count(DISTINCT h.day)::INTEGER AS baseline_days,
                CASE WHEN count(h.value) = 0 THEN 'missing'
                    ELSE 'rough_v1_all_context_mean_days_7_365' END AS baseline_method
            FROM rough_index i LEFT JOIN raki_history h ON i.patient = h.patient
                AND h.day BETWEEN i.admit_day - 365 AND i.admit_day - 7
            GROUP BY i.stay_key""")
    if connection.execute(
        "SELECT count(*) FROM raki_baselines WHERE baseline IS NOT NULL AND NOT isfinite(baseline)"
    ).fetchone()[0]:
        raise AuditInputError("Rough baseline aggregation is not finite; no input values logged.")
    # Keep all contexts in the necessary prior windows, without assigning these
    # prior measurements to the index encounter.
    connection.execute("""CREATE OR REPLACE TEMP TABLE raki_needed AS
        SELECT p.* FROM raki_points p WHERE EXISTS (SELECT 1 FROM rough_index i
            WHERE i.patient = p.patient AND p.day BETWEEN i.admit_day - 7 AND i.discharge_day)""")
    connection.execute(f"""CREATE OR REPLACE TEMP TABLE raki_timeline AS
        SELECT *, {_rolling_reference(172800)} AS prior48,
            {_rolling_reference(604800)} AS prior7,
            min(value) OVER (PARTITION BY patient ORDER BY day
                RANGE BETWEEN 2 PRECEDING AND 1 PRECEDING) AS calendar48,
            min(value) OVER (PARTITION BY patient ORDER BY day
                RANGE BETWEEN 7 PRECEDING AND 1 PRECEDING) AS calendar7
        FROM raki_needed""")
    connection.execute("""CREATE OR REPLACE TEMP TABLE raki_current AS
        SELECT i.stay_key, i.patient, i.source, i.encounter, i.admit_day, i.discharge_day,
            i.admit_second, i.discharge_second,
            t.day, t.second, t.value, t.low_second, t.high_second,
            t.prior48, t.prior7, t.calendar48, t.calendar7, b.baseline
        FROM rough_index i JOIN raki_timeline t ON i.patient = t.patient
            AND i.source = t.source AND i.encounter = t.encounter
            AND t.day BETWEEN i.admit_day AND i.discharge_day
            AND (t.day != i.admit_day OR t.second IS NULL OR i.admit_second IS NULL
                OR t.second >= i.admit_second)
            AND (t.day != i.discharge_day OR t.second IS NULL OR i.discharge_second IS NULL
                OR t.second <= i.discharge_second)
        LEFT JOIN raki_baselines b ON i.stay_key = b.stay_key""")


def _prepare_signals(connection, protocol_pilot):
    epsilon = NUMERIC_TOLERANCE
    presumed = "false" if protocol_pilot else f"coalesce(value + {epsilon} >= 1.5 * baseline, false)"
    connection.execute(f"""CREATE OR REPLACE TEMP TABLE raki_signals AS
        SELECT *, coalesce(value + {epsilon} >= prior48 + 0.3, false) AS observed48,
            coalesce(value + {epsilon} >= 1.5 * prior7, false) AS observed7,
            {presumed} AS presumed,
            coalesce(value + {epsilon} >= calendar48 + 0.3, false)
                OR coalesce(value + {epsilon} >= 1.5 * calendar7, false) AS calendar_proxy
        FROM raki_current""")
    stage_reference = (
        "baseline"
        if protocol_pilot
        else """least(
        CASE WHEN observed7 THEN prior7 END, CASE WHEN presumed THEN baseline END,
        CASE WHEN NOT (observed48 OR observed7 OR presumed) AND calendar_proxy THEN calendar7 END)"""
    )
    unknown_baseline = "WHEN baseline IS NULL THEN NULL" if protocol_pilot else ""
    connection.execute(f"""CREATE OR REPLACE TEMP TABLE raki_staged_signals AS
        SELECT *, CASE WHEN NOT (observed48 OR observed7 OR presumed OR calendar_proxy) THEN NULL
            WHEN value + {epsilon} >= 4.0 THEN 3
            {unknown_baseline}
            WHEN value + {epsilon} >= 3 * {stage_reference} THEN 3
            WHEN value + {epsilon} >= 2 * {stage_reference} THEN 2
            ELSE 1 END::INTEGER AS signal_stage
        FROM raki_signals""")
    connection.execute("""CREATE OR REPLACE TEMP TABLE raki_signal_days AS
        SELECT stay_key, day,
            bool_or(observed48 OR observed7 OR presumed) AS actual_signal,
            bool_or(observed48 OR observed7) AS observed,
            bool_or(observed48) AS observed48, bool_or(observed7) AS observed7,
            bool_or(presumed) AS presumed, bool_or(calendar_proxy) AS calendar_proxy,
            max(signal_stage) FILTER (WHERE observed48 OR observed7 OR presumed) AS actual_stage,
            max(value) FILTER (WHERE observed48 OR observed7 OR presumed) AS actual_scr,
            max(signal_stage) FILTER (WHERE calendar_proxy) AS proxy_stage,
            max(value) FILTER (WHERE calendar_proxy) AS proxy_scr
        FROM raki_staged_signals WHERE observed48 OR observed7 OR presumed OR calendar_proxy
        GROUP BY stay_key, day""")
    # First actual signal wins across days; observed wins only within that day.
    # A prior calendar-only proxy never moves D0 earlier in the main rough cohort.
    connection.execute("""CREATE OR REPLACE TEMP TABLE raki_selected_days AS
        SELECT *, CASE WHEN observed THEN 'observed_dynamic'
            WHEN presumed THEN 'presumed_historical' ELSE 'calendar_proxy_only' END AS aki_path,
            CASE WHEN actual_signal THEN actual_stage ELSE proxy_stage END AS aki_stage,
            CASE WHEN actual_signal THEN actual_scr ELSE proxy_scr END AS aki_scr
        FROM raki_signal_days
        QUALIFY row_number() OVER (PARTITION BY stay_key
            ORDER BY CASE WHEN actual_signal THEN 0 ELSE 1 END, day) = 1""")
    # Identify any supporting observed prior outside the current stay. This is
    # provenance of a prior comparison, never a fallback assignment of current SCr.
    connection.execute(f"""CREATE OR REPLACE TEMP TABLE raki_external_priors AS
        SELECT DISTINCT c.stay_key FROM raki_signals c
        JOIN raki_selected_days d ON c.stay_key = d.stay_key AND c.day = d.day
        JOIN raki_points p ON p.patient = c.patient AND p.day BETWEEN c.day - 7 AND c.day
            AND p.high_second < c.low_second
            AND NOT coalesce(p.source = c.source AND p.encounter = c.encounter
                AND p.day BETWEEN c.admit_day AND c.discharge_day
                AND (p.day != c.admit_day OR p.second IS NULL OR c.admit_second IS NULL
                    OR p.second >= c.admit_second)
                AND (p.day != c.discharge_day OR p.second IS NULL OR c.discharge_second IS NULL
                    OR p.second <= c.discharge_second), false)
            AND ((c.high_second - p.low_second <= 172800 AND c.value + {epsilon} >= p.value + 0.3)
                OR (c.high_second - p.low_second <= 604800 AND c.value + {epsilon} >= 1.5 * p.value))
        WHERE c.observed48 OR c.observed7""")


def _make_labels(connection, protocol_pilot):
    first = "b.first_inpatient_scr," if protocol_pilot else ""
    connection.execute(f"""CREATE OR REPLACE TABLE rough_aki_stays AS
        SELECT i.*, b.baseline, b.baseline_days, b.baseline_method, {first}
            d.day AS aki_day, coalesce(d.aki_path, 'no_signal') AS aki_path,
            d.aki_stage, d.aki_scr, d.day + 1 AS t0_day,
            CASE WHEN d.day IS NULL THEN NULL
                WHEN i.discharge_day > d.day + 1 THEN true
                WHEN i.discharge_day < d.day + 1 THEN false
                WHEN i.discharge_second IS NULL THEN NULL
                ELSE i.discharge_second > 0 END AS temporal_eligible,
            coalesce(d.aki_path = 'presumed_historical', false) AS historical_only,
            coalesce(d.observed48, false) AS observed_48h,
            coalesce(d.observed7, false) AS observed_7d,
            e.stay_key IS NOT NULL AS observed_outside_current_stay_prior
        FROM rough_index i LEFT JOIN raki_baselines b ON i.stay_key = b.stay_key
        LEFT JOIN raki_selected_days d ON i.stay_key = d.stay_key
        LEFT JOIN raki_external_priors e ON i.stay_key = e.stay_key""")
    fields = ", ".join((*COHORT_FIELDS, "first_inpatient_scr") if protocol_pilot else COHORT_FIELDS)
    # The calendar-day exposure check can resolve a documented live D1 discharge
    # without a clock and can send a conflicting discharge to manual review.
    temporal = "temporal_eligible IS TRUE"
    if protocol_pilot:
        temporal += " OR (discharge_day = t0_day AND discharge_second IS NULL)"
    connection.execute(f"""CREATE OR REPLACE TABLE rough_cohort AS SELECT {fields}
        FROM rough_aki_stays WHERE aki_path IN ('observed_dynamic', 'presumed_historical')
            AND ({temporal})
        QUALIFY row_number() OVER (PARTITION BY patient ORDER BY aki_day, admit_day, stay_key) = 1""")


def _protocol_result_date_diagnostics(connection):
    """Aggregate date-only quality of D0 tests that actually trigger AKI."""
    counts = connection.execute("""WITH qualifying AS (
            SELECT s.stay_key, s.patient, s.source, s.encounter, s.day, s.second, s.value
            FROM rough_cohort c JOIN raki_signals s ON c.stay_key = s.stay_key AND c.aki_day = s.day
            WHERE s.observed48 OR s.observed7
        ), dates AS (
            SELECT q.stay_key,
                   bool_or(r.result_day = q.day) AS same_day,
                   bool_or(r.result_day > q.day) AS later,
                   bool_or(r.result_day < q.day) AS reversed,
                   bool_or(r.result_day IS NULL) AS missing
            FROM qualifying q JOIN rough_scr r ON r.patient = q.patient AND r.source = q.source
                 AND r.encounter = q.encounter AND r.day = q.day
                 AND r.second IS NOT DISTINCT FROM q.second AND r.value = q.value
            GROUP BY q.stay_key
        ) SELECT count(*), count(*) FILTER (WHERE same_day), count(*) FILTER (WHERE later),
                 count(*) FILTER (WHERE reversed), count(*) FILTER (WHERE missing)
        FROM dates""").fetchone()
    return dict(
        zip(
            (
                "cohort_stays_checked",
                "at_least_one_same_day",
                "at_least_one_later",
                "at_least_one_reversed",
                "at_least_one_missing",
            ),
            counts,
            strict=True,
        )
    )


def build_rough_aki(connection, *, protocol_pilot=False):
    """Create both private label tables and return aggregate feasibility counts.

    The historical baseline uses measured SCr 7--365 days before admission,
    inclusive, across all contexts, deduplicated by patient/date/value. The
    protocol pilot instead uses the 30-day baseline and observed dynamic AKI.
    Current measurements
    require an exact stay key and date containment, excluding points explicitly
    outside known admission/discharge clocks. Unknown boundary clocks remain
    uncertain rather than being filled in. Dynamic prior values
    may come from any confirmed same-patient context, but must precede current SCr.
    """
    _validate(connection)
    _prepare_measurements(connection, protocol_pilot)
    _prepare_signals(connection, protocol_pilot)
    _make_labels(connection, protocol_pilot)
    index_stays, index_patients = connection.execute(
        "SELECT count(*), count(DISTINCT patient) FROM rough_index"
    ).fetchone()
    scr_rows, missing_patient = connection.execute("""SELECT count(*),
        count(*) FILTER (WHERE patient IS NULL OR trim(patient) = '') FROM rough_scr""").fetchone()
    baseline, two_days = connection.execute("""SELECT count(*) FILTER (WHERE baseline IS NOT NULL),
        count(*) FILTER (WHERE baseline_days >= 2) FROM rough_aki_stays""").fetchone()
    path_counts = dict(
        connection.execute(
            "SELECT aki_path, count(*) FROM rough_aki_stays GROUP BY aki_path"
        ).fetchall()
    )
    true_count, false_count, unknown_count = connection.execute("""SELECT
        count(*) FILTER (WHERE temporal_eligible IS TRUE),
        count(*) FILTER (WHERE temporal_eligible IS FALSE),
        count(*) FILTER (WHERE temporal_eligible IS NULL)
        FROM rough_aki_stays WHERE aki_path != 'no_signal'""").fetchone()
    cohort_count = connection.execute("SELECT count(*) FROM rough_cohort").fetchone()[0]
    cohort_paths = dict(
        connection.execute("SELECT aki_path, count(*) FROM rough_cohort GROUP BY aki_path").fetchall()
    )
    stages = dict(
        connection.execute("SELECT aki_stage, count(*) FROM rough_cohort GROUP BY aki_stage").fetchall()
    )
    outside = connection.execute(
        "SELECT count(*) FROM rough_aki_stays WHERE observed_outside_current_stay_prior"
    ).fetchone()[0]
    report = {
        "rule_version": RULE_VERSION,
        "status": "completed",
        "labels_are_provisional": True,
        "patient_level_classification": "rough_SCr_only_not_final_eligibility",
        "input_index_stays": index_stays,
        "input_index_patient_IDs": index_patients,
        "input_normalized_SCr_rows": scr_rows,
        "SCr_rows_missing_patient_ID": missing_patient,
        "distinct_SCr_points": connection.execute("SELECT count(*) FROM raki_points").fetchone()[0],
        "strict_current_stay_measurement_pairs": connection.execute(
            "SELECT count(*) FROM raki_current"
        ).fetchone()[0],
        "current_stay_pairs_with_unknown_boundary_clock": connection.execute("""SELECT count(*) FROM raki_current
            WHERE (day = admit_day AND (second IS NULL OR admit_second IS NULL))
                OR (day = discharge_day AND (second IS NULL OR discharge_second IS NULL))""").fetchone()[
            0
        ],
        "strict_current_stays": connection.execute(
            "SELECT count(DISTINCT stay_key) FROM raki_current"
        ).fetchone()[0],
        "baseline_available_stays": baseline,
        "baseline_at_least_two_days_stays": two_days,
        "rough_stays_by_path": {name: path_counts.get(name, 0) for name in PATHS},
        "signal_stays_temporal_eligibility": {
            "yes": true_count,
            "no": false_count,
            "unknown": unknown_count,
        },
        "observed_stays_with_outside_current_stay_prior": outside,
        "rough_cohort_patient_IDs": cohort_count,
        "rough_cohort_by_path": {name: cohort_paths.get(name, 0) for name in PATHS[:2]},
        "rough_cohort_SCr_only_D0_stage": {str(stage): stages.get(stage, 0) for stage in (1, 2, 3)},
        "baseline_rule": "mean_measured_all_context_days_7_to_365_before_admission_patient_day_value_deduplicated",
        "numeric_tolerance_mg_dl": NUMERIC_TOLERANCE,
        "time_confirmation": "recorded_clock_or_full_day_interval_guaranteed_prior_and_within_window_not_timezone_validation",
        "current_stay_time_rule": "exact_key_date_range_reject_known_clock_outside_unknown_boundary_clocks_retained",
        "limitations": [
            "rough_only_not_validated_AKI_or_final_trial_eligibility",
            "not_outpatient_baseline",
            "no_eGFR75_back_calculation_or_future_nadir",
            "presumed_historical_is_not_observed_7_day_acute_change",
            "calendar_proxy_is_excluded_from_rough_cohort",
            "SCr_only_stage_without_urine_output_or_KRT",
            "t0_hospital_date_rule_does_not_adjudicate_death_before_t0",
            "no_medication_eligibility_or_D0_safety_exclusions_applied",
        ],
    }
    if protocol_pilot:
        report.update(
            rule_version=PROTOCOL_RULE_VERSION,
            patient_level_classification="protocol_pilot_observed_dynamic_SCr_only_not_final_eligibility",
            baseline_rule=BASELINE_RULE,
            protocol_baseline=summarize_protocol_baselines(connection),
            protocol_D0_qualifying_result_dates=_protocol_result_date_diagnostics(connection),
            protocol_cohort_D1_discharge_clock_missing=connection.execute("""SELECT count(*)
                FROM rough_cohort c JOIN rough_aki_stays s USING (stay_key)
                WHERE c.discharge_day = c.t0_day AND s.discharge_second IS NULL""").fetchone()[0],
            pilot_aki_rule="Observed increase of at least 0.3 mg/dL within 48 hours or at least 1.5-fold "
            "within 7 days. The 30-day baseline does not substitute for an observed acute rise.",
            pilot_stage_rule="Provisional SCr-only D0 stage among qualifying measurements: at least 4 mg/dL or "
            "three times baseline for stage 3, twice baseline for stage 2, and stage 1 otherwise. "
            "When the baseline is unavailable and SCr is under 4 mg/dL, stage is unknown.",
            limitations=[
                "pilot_only_not_validated_AKI_or_final_trial_eligibility",
                "no_preadmission_value_uses_first_linked_inpatient_SCr",
                "specimen_timing_does_not_adjudicate_result_availability_before_t0",
                "calendar_proxy_is_excluded_from_rough_cohort",
                "SCr_only_stage_without_urine_output_or_KRT",
                "t0_hospital_date_rule_does_not_adjudicate_death_before_t0",
                "no_medication_eligibility_or_D0_safety_exclusions_applied",
            ],
        )
    return report
