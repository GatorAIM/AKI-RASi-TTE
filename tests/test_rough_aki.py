import json
import unittest
import duckdb
from tte_acei_arb.medication_audit import AuditInputError
from tte_acei_arb.rough_aki import build_rough_aki

DAY = 740000


class RoughAKITests(unittest.TestCase):
    def setUp(self):
        self.connection = duckdb.connect(":memory:")
        self.connection.execute("""CREATE TABLE rough_index (
            stay_key BIGINT, patient VARCHAR, source VARCHAR, encounter VARCHAR,
            admit_day INTEGER, discharge_day INTEGER, admit_second INTEGER,
            discharge_second INTEGER, enc_type VARCHAR)""")
        self.connection.execute("""CREATE TABLE rough_scr (
            patient VARCHAR, source VARCHAR, encounter VARCHAR, day INTEGER,
            second INTEGER, value DOUBLE, result_day INTEGER, loinc VARCHAR,
            record_key VARCHAR)""")

    def tearDown(self):
        self.connection.close()

    def index(
        self,
        key=1,
        patient=None,
        source="s",
        encounter=None,
        admit=0,
        discharge=10,
        admit_second=None,
        discharge_second=None,
    ):
        row = (
            key,
            patient or f"p{key}",
            source,
            encounter or f"e{key}",
            DAY + admit,
            DAY + discharge,
            admit_second,
            discharge_second,
            "IP",
        )
        self.connection.execute("INSERT INTO rough_index VALUES (?,?,?,?,?,?,?,?,?)", row)
        return row

    def scr(
        self,
        index,
        offset,
        value,
        second=None,
        source=None,
        encounter=None,
        patient=None,
        record_key=None,
        loinc="2160-0",
    ):
        row = (
            patient if patient is not None else index[1],
            source if source is not None else index[2],
            encounter if encounter is not None else index[3],
            index[4] + offset,
            second,
            value,
            None,
            loinc,
            record_key,
        )
        self.connection.execute("INSERT INTO rough_scr VALUES (?,?,?,?,?,?,?,?,?)", row)

    def label(self, key=1):
        return self.connection.execute(
            """SELECT baseline, baseline_days, aki_day, aki_path,
            aki_stage, aki_scr, t0_day, temporal_eligible, historical_only,
            observed_outside_current_stay_prior FROM rough_aki_stays WHERE stay_key = ?""",
            [key],
        ).fetchone()

    def test_protocol_baseline_is_measurement_weighted_and_includes_first_inpatient(self):
        index = self.index(patient="0001", admit_second=36000)
        self.scr(index, -31, 99.0, 35999)
        self.scr(index, -30, 1.0, 35999, source="other", encounter="history")
        self.scr(index, -10, 3.0, 100)
        self.scr(index, -10, 5.0, 200)
        self.scr(index, -10, 5.0, 200, record_key="duplicate")
        self.scr(index, -10, 99.0, 300, patient="1")
        self.scr(index, 0, 7.0, 35999)
        self.scr(index, 0, 90.0, encounter="unlinked")
        self.scr(index, 0, 9.0, 36000)
        self.scr(index, 0, 90.0, 37000)
        self.scr(index, 1, 99.0, 3600)
        report = build_rough_aki(self.connection, protocol_pilot=True)
        self.assertEqual(self.label()[:2], (5.0, 3))
        self.assertEqual(
            self.connection.execute("""SELECT baseline_method, baseline_measurements, first_inpatient_scr
            FROM raki_baselines""").fetchone(),
            ("protocol_prior_and_first_inpatient", 5, 9.0),
        )
        self.assertEqual(
            report["protocol_baseline"][
                "stays_with_excluded_admission_day_measurement_of_uncertain_pre_admission_order"
            ],
            1,
        )

    def test_protocol_baseline_missing_or_uncertain_first_test(self):
        for key in range(1, 6):
            index = self.index(key, admit_second=100)
            if key == 1:
                self.scr(index, 0, 1.1, 101)
                self.scr(index, 0, 4.0, 102)
            elif key == 2:
                self.scr(index, -5, 1.0)
                self.scr(index, 0, 4.0, 101, encounter="different")
            elif key == 3:
                self.scr(index, 0, 2.0)
                self.scr(index, 0, 1.0, 101)
            elif key == 4:
                self.scr(index, 0, 1.0)
                self.scr(index, 0, 1.0, 101)
                self.scr(index, 0, 3.0, 102)
            else:
                self.scr(index, 0, 1.0, 101)
                self.scr(index, 0, 2.0, 101)
        report = build_rough_aki(self.connection, protocol_pilot=True)
        self.assertEqual([self.label(k)[0] for k in range(1, 6)], [1.1, None, None, 1.0, None])
        self.assertEqual(
            report["protocol_baseline"]["index_stays_by_method"],
            {
                "protocol_first_inpatient_only": 2,
                "protocol_first_inpatient_missing": 1,
                "protocol_first_inpatient_unresolved": 2,
            },
        )
        self.assertEqual(
            report["protocol_baseline"]["stays_with_multiple_possible_first_tests_same_value"], 1
        )

    def test_protocol_label_requires_observed_acute_change_and_stages_against_new_baseline(self):
        historical_only = self.index(1)
        self.scr(historical_only, -20, 1.0)
        self.scr(historical_only, 0, 2.0, 100)
        self.scr(historical_only, 8, 3.0, 100)
        observed = self.index(2)
        self.scr(observed, -30, 2.2)
        self.scr(observed, 0, 1.0, 100)
        self.scr(observed, 1, 2.1, 100)
        self.connection.execute(
            "UPDATE rough_scr SET result_day = day WHERE patient = 'p2' AND value = 2.1"
        )
        unknown_stage = self.index(3)
        self.scr(unknown_stage, 0, 1.2, 100)
        self.scr(unknown_stage, 0, 1.3, 100)
        self.scr(unknown_stage, 1, 2.0, 100)
        self.connection.execute(
            "UPDATE rough_scr SET result_day = day + 1 WHERE patient = 'p3' AND value = 2"
        )
        report = build_rough_aki(self.connection, protocol_pilot=True)
        self.assertEqual(self.label(1)[3], "no_signal")
        self.assertEqual(self.label(2)[0], 1.6)
        self.assertEqual(self.label(2)[2:5], (DAY + 1, "observed_dynamic", 1))
        self.assertEqual(self.label(3)[2:5], (DAY + 1, "observed_dynamic", None))
        self.assertEqual(
            self.connection.execute("""SELECT stay_key, first_inpatient_scr
            FROM rough_cohort ORDER BY stay_key""").fetchall(),
            [(2, 1.0), (3, None)],
        )
        self.assertEqual(
            report["rough_cohort_by_path"], {"observed_dynamic": 2, "presumed_historical": 0}
        )
        self.assertEqual(
            report["protocol_D0_qualifying_result_dates"],
            {
                "cohort_stays_checked": 2,
                "at_least_one_same_day": 1,
                "at_least_one_later": 1,
                "at_least_one_reversed": 0,
                "at_least_one_missing": 0,
            },
        )

    def test_protocol_keeps_missing_D1_discharge_clock_for_exposure_review(self):
        for key, discharge, clock in ((1, 2, None), (2, 2, 0), (3, 1, 1500), (4, 2, 1500)):
            index = self.index(key, discharge=discharge, discharge_second=clock)
            self.scr(index, 0, 1.0, 100)
            self.scr(index, 1, 1.6, 100)

        report = build_rough_aki(self.connection, protocol_pilot=True)
        self.assertEqual(
            self.connection.execute("SELECT stay_key FROM rough_cohort ORDER BY stay_key").fetchall(),
            [(1,), (4,)],
        )
        self.assertEqual(report["protocol_cohort_D1_discharge_clock_missing"], 1)
        self.assertIsNone(self.label(1)[7])

        build_rough_aki(self.connection)
        self.assertEqual(
            self.connection.execute("SELECT stay_key FROM rough_cohort").fetchall(), [(4,)]
        )

    def test_historical_mean_deduplicates_patient_day_value_across_sources(self):
        index = self.index()
        self.scr(index, -365, 1.0, 100, source="other", encounter="old")
        self.scr(index, -365, 1.0, 200, source="third", encounter="old2")
        self.scr(index, -7, 3.0, 100)
        self.scr(index, -6, 100.0, 100)  # Outside the historical estimator.
        self.scr(index, -366, 100.0, 100)
        self.scr(index, 0, 3.0, 100)
        report = build_rough_aki(self.connection)
        value = self.label()
        self.assertEqual(value[:2], (2.0, 2))
        self.assertEqual(value[2:5], (DAY, "presumed_historical", 1))
        self.assertTrue(value[8])
        self.assertEqual(report["baseline_available_stays"], 1)
        self.assertEqual(report["baseline_at_least_two_days_stays"], 1)

    def test_missing_historical_baseline_does_not_remove_observed_aki(self):
        index = self.index()
        self.scr(index, 0, 1.0, 3600)
        self.scr(index, 1, 1.3, 3600)
        report = build_rough_aki(self.connection)
        self.assertIsNone(self.label()[0])
        self.assertEqual(self.label()[1:5], (0, DAY + 1, "observed_dynamic", 1))
        self.assertEqual(report["rough_cohort_patient_IDs"], 1)

    def test_future_nadir_never_creates_admission_aki(self):
        index = self.index()
        self.scr(index, 0, 2.5, 3600)
        self.scr(index, 2, 0.8, 3600)
        build_rough_aki(self.connection)
        self.assertEqual(self.label()[3], "no_signal")
        self.assertIsNone(self.label()[0])
        self.assertIsNone(self.label()[2])

    def test_exact_current_linkage_does_not_fall_back_to_patient_date_window(self):
        index = self.index()
        self.scr(index, -30, 1.0)
        self.scr(index, 0, 3.0, 100, encounter="other_encounter")
        self.scr(index, 1, 3.0, 100, source="other_source")
        self.scr(index, 11, 3.0, 100)  # Same key, after discharge.
        self.scr(index, 0, 1.0, 100)
        report = build_rough_aki(self.connection)
        self.assertEqual(self.label()[3], "no_signal")
        self.assertEqual(report["strict_current_stay_measurement_pairs"], 1)

    def test_recent_prior_other_source_and_encounter_supports_observed_CA_aki(self):
        index = self.index(patient="0001")
        self.scr(index, -1, 1.0, 3600, source="other", encounter="prior_outpatient")
        self.scr(index, 0, 1.5, 3600)
        self.scr(index, -1, 0.1, 3600, patient="1")  # Leading zeros are meaningful.
        report = build_rough_aki(self.connection)
        self.assertEqual(self.label()[2:5], (DAY, "observed_dynamic", 1))
        self.assertTrue(self.label()[9])
        self.assertEqual(report["observed_stays_with_outside_current_stay_prior"], 1)

    def test_known_admission_and_discharge_clocks_exclude_only_explicitly_outside_current_points(self):
        index = self.index(discharge=2, admit_second=36000, discharge_second=43200)
        self.scr(index, 0, 3.0, 35999)  # Before admission, not a current point.
        self.scr(index, 0, 1.0, 36000)  # Admission boundary is retained.
        self.scr(index, 1, 1.0, 100)
        self.scr(index, 2, 1.0, 43200)  # Discharge boundary is retained.
        self.scr(index, 2, 4.5, 43201)  # After discharge, cannot trigger AKI here.
        report = build_rough_aki(self.connection)
        self.assertEqual(report["strict_current_stay_measurement_pairs"], 3)
        self.assertEqual(report["current_stay_pairs_with_unknown_boundary_clock"], 0)
        self.assertEqual(self.label()[3], "no_signal")

    def test_unknown_measurement_or_boundary_clocks_are_retained_without_guessing(self):
        known = self.index(1, discharge=3, admit_second=36000, discharge_second=43200)
        self.scr(known, 0, 1.0, None)
        self.scr(known, 1, 1.3, 3600)
        unknown = self.index(2, discharge=3)
        self.scr(unknown, 0, 1.0, 100)
        self.scr(unknown, 1, 1.3, 100)
        report = build_rough_aki(self.connection)
        self.assertEqual(report["strict_current_stay_measurement_pairs"], 4)
        self.assertEqual(report["current_stay_pairs_with_unknown_boundary_clock"], 2)
        self.assertEqual(
            [self.label(key)[3] for key in (1, 2)], ["observed_dynamic", "observed_dynamic"]
        )

    def test_known_pre_admission_point_can_be_a_prior_without_becoming_current(self):
        index = self.index(admit_second=36000)
        self.scr(index, 0, 1.0, 32400)
        self.scr(index, 0, 1.3, 39600)
        report = build_rough_aki(self.connection)
        self.assertEqual(report["strict_current_stay_measurement_pairs"], 1)
        self.assertEqual(self.label()[2:5], (DAY, "observed_dynamic", 1))
        self.assertTrue(self.label()[9])
        self.assertEqual(report["observed_stays_with_outside_current_stay_prior"], 1)

    def test_recorded_48_hour_boundary_and_calendar_proxy(self):
        cases = ((3600, "observed_dynamic"), (3601, "calendar_proxy_only"))
        for key, (current_second, expected) in enumerate(cases, 1):
            index = self.index(key)
            self.scr(index, 0, 1.0, 3600)
            self.scr(index, 2, 1.3, current_second)
        report = build_rough_aki(self.connection)
        self.assertEqual(self.label(1)[3], cases[0][1])
        self.assertEqual(self.label(2)[3], cases[1][1])
        self.assertEqual(report["rough_cohort_patient_IDs"], 1)
        self.assertEqual(report["rough_stays_by_path"]["calendar_proxy_only"], 1)

    def test_unknown_clock_full_day_interval_and_same_day_ambiguity(self):
        for key, delta, expected in (
            (1, 1, "observed_dynamic"),
            (2, 2, "calendar_proxy_only"),
            (3, 0, "no_signal"),
        ):
            index = self.index(key)
            self.scr(index, 0, 1.0)
            self.scr(index, delta, 1.3)
        build_rough_aki(self.connection)
        self.assertEqual(self.label(1)[3], "observed_dynamic")
        self.assertEqual(self.label(2)[3], "calendar_proxy_only")
        self.assertEqual(self.label(3)[3], "no_signal")

    def test_recorded_7_day_boundary_and_unknown_time_proxy(self):
        for key, prior_second, current_second, expected in (
            (1, 100, 100, "observed_dynamic"),
            (2, 100, 101, "calendar_proxy_only"),
            (3, None, None, "calendar_proxy_only"),
        ):
            index = self.index(key)
            self.scr(index, 0, 1.0, prior_second)
            self.scr(index, 7, 1.5, current_second)
        build_rough_aki(self.connection)
        self.assertEqual(self.label(1)[3], "observed_dynamic")
        self.assertEqual(self.label(2)[3], "calendar_proxy_only")
        self.assertEqual(self.label(3)[3], "calendar_proxy_only")

    def test_six_calendar_days_unknown_times_are_guaranteed_within_seven_days(self):
        index = self.index()
        self.scr(index, 0, 1.0)
        self.scr(index, 6, 1.5)
        build_rough_aki(self.connection)
        self.assertEqual(self.label()[3], "observed_dynamic")

    def test_rolling_frames_match_independent_pairwise_interval_definition(self):
        index = self.index(discharge=10)
        points = [
            (0, 0, 1.9),
            (0, None, 1.8),
            (0, 86399, 1.7),
            (1, 0, 1.6),
            (1, 3600, 1.5),
            (1, None, 1.4),
            (1, 86399, 1.3),
            (2, 0, 1.2),
            (2, 1, 1.1),
            (2, None, 1.0),
            (2, 86399, 0.9),
            (6, None, 0.8),
            (7, 0, 0.7),
            (7, 1, 0.6),
            (7, None, 0.5),
            (8, 0, 0.4),
            (8, None, 0.3),
        ]
        for offset, second, value in points:
            self.scr(index, offset, value, second)
        build_rough_aki(self.connection)
        actual = self.connection.execute(
            "SELECT day, second, value, prior48, prior7, calendar48, calendar7 FROM raki_timeline"
        ).fetchall()
        self.assertEqual(len(actual), len(points))
        for day, second, value, prior48, prior7, calendar48, calendar7 in actual:
            offset = day - DAY
            low = offset * 86400 + (second if second is not None else 0)
            high = offset * 86400 + (second if second is not None else 86399)
            expected = []
            # Exhaustive direct pair comparison is independent of SQL RANGE
            # frames: both order and elapsed-time guarantees must hold.
            for window in (172800, 604800):
                eligible = []
                for prior_day, prior_second, prior_value in points:
                    prior_low = prior_day * 86400 + (prior_second if prior_second is not None else 0)
                    prior_high = prior_day * 86400 + (
                        prior_second if prior_second is not None else 86399
                    )
                    if prior_high < low and high - prior_low <= window:
                        eligible.append(prior_value)
                expected.append(min(eligible) if eligible else None)
            for days in (2, 7):
                eligible = [pvalue for pday, _, pvalue in points if 1 <= offset - pday <= days]
                expected.append(min(eligible) if eligible else None)
            self.assertEqual(
                [prior48, prior7, calendar48, calendar7], expected, (offset, second, value)
            )

    def test_caller_normalized_molar_loinc_is_not_converted_twice(self):
        index = self.index()
        self.scr(index, 0, 1.0, 100, loinc="2160-0")
        self.scr(index, 1, 1.3, 100, loinc="14682-9")
        build_rough_aki(self.connection)
        self.assertEqual(self.label()[2:6], (DAY + 1, "observed_dynamic", 1, 1.3))

    def test_same_timestamp_conflicting_values_have_no_order(self):
        index = self.index()
        self.scr(index, 0, 1.0, 100)
        self.scr(index, 0, 2.0, 100)
        build_rough_aki(self.connection)
        self.assertEqual(self.label()[3], "no_signal")

    def test_true_clock_points_are_not_deduplicated_by_day_value(self):
        index = self.index()
        self.scr(index, 0, 1.0, 100)
        self.scr(index, 1, 1.0, 80000)
        self.scr(index, 3, 1.3, 100)  # Fits only against the second 1.0 measurement.
        self.scr(index, 1, 1.0, 80000, record_key="duplicate_record")
        report = build_rough_aki(self.connection)
        self.assertEqual(report["distinct_SCr_points"], 3)
        self.assertEqual(self.label()[2:5], (DAY + 3, "observed_dynamic", 1))

    def test_earliest_actual_day_wins_before_later_observed_day(self):
        index = self.index()
        self.scr(index, -30, 1.0)
        self.scr(index, 0, 1.6, 100)
        self.scr(index, 1, 2.0, 100)
        build_rough_aki(self.connection)
        self.assertEqual(self.label()[2:5], (DAY, "presumed_historical", 1))

    def test_same_day_observed_path_has_priority_over_historical(self):
        index = self.index()
        self.scr(index, -30, 1.0)
        self.scr(index, -1, 1.0, 100)
        self.scr(index, 0, 1.6, 100)
        build_rough_aki(self.connection)
        self.assertEqual(self.label()[3], "observed_dynamic")
        self.assertFalse(self.label()[8])

    def test_calendar_only_earlier_day_does_not_replace_actual_D0(self):
        index = self.index()
        self.scr(index, 0, 1.0, 100)
        self.scr(index, 2, 1.3, 101)  # 48h+1s: proxy, not actual.
        self.scr(index, 3, 1.6, 101)  # An observed 0.3 rise in 24h.
        build_rough_aki(self.connection)
        self.assertEqual(self.label()[2:5], (DAY + 3, "observed_dynamic", 1))

    def test_stages_only_use_supported_D0_signals_not_future_peak(self):
        for key, prior, current, expected in (
            (1, 1.0, 1.3, 1),
            (2, 1.0, 2.0, 2),
            (3, 1.0, 3.0, 3),
            (4, 3.9, 4.2, 3),
        ):
            index = self.index(key)
            self.scr(index, 0, prior, 100)
            self.scr(index, 1, current, 100)
            self.scr(index, 2, 6.0, 100)
        build_rough_aki(self.connection)
        self.assertEqual([self.label(k)[4] for k in range(1, 5)], [1, 2, 3, 3])
        self.assertEqual(self.label(1)[5], 1.3)

    def test_high_stable_creatinine_alone_is_not_stage_three_aki(self):
        index = self.index()
        self.scr(index, 0, 4.0, 100)
        self.scr(index, 1, 4.1, 100)
        build_rough_aki(self.connection)
        self.assertEqual(self.label()[3], "no_signal")
        self.assertIsNone(self.label()[4])

    def test_binary_float_boundary_and_a_genuinely_below_threshold_value(self):
        for key, prior, current, expected in (
            (1, 0.2, 0.3, "observed_dynamic"),
            (2, 1.0, 1.29999998, "no_signal"),
        ):
            index = self.index(key)
            self.scr(index, 0, prior, 100)
            self.scr(index, 1, current, 100)
        build_rough_aki(self.connection)
        self.assertEqual(self.label(1)[3], "observed_dynamic")
        self.assertEqual(self.label(2)[3], "no_signal")

    def test_temporal_discharge_boundary_known_unknown_and_midnight(self):
        for key, discharge, clock, expected in (
            (1, 1, None, None),
            (2, 1, 0, False),
            (3, 1, 1, True),
            (4, 2, None, True),
            (5, 0, None, False),
        ):
            index = self.index(key, discharge=discharge, discharge_second=clock)
            self.scr(index, -30, 1.0)
            self.scr(index, 0, 1.5, 100)
        report = build_rough_aki(self.connection)
        self.assertEqual([self.label(k)[7] for k in range(1, 6)], [None, False, True, True, False])
        self.assertEqual(report["signal_stays_temporal_eligibility"], {"yes": 2, "no": 2, "unknown": 1})
        self.assertEqual(report["rough_cohort_patient_IDs"], 2)

    def test_first_temporally_eligible_actual_stay_per_patient_is_deterministic(self):
        first = self.index(1, patient="shared", discharge=1)
        second = self.index(2, patient="shared", admit=20, discharge=30)
        third = self.index(3, patient="shared", admit=40, discharge=50)
        # Later baselines legitimately include earlier stays' elevated SCr.
        # Use successively larger signals so each stay still meets the ratio.
        for index, current in zip((first, second, third), (1.5, 3.0, 6.0)):
            self.scr(index, -30, 1.0)
            self.scr(index, 0, current, 100)
        build_rough_aki(self.connection)
        self.assertEqual(
            self.connection.execute("SELECT stay_key FROM rough_cohort").fetchall(), [(2,)]
        )
        self.assertEqual(
            self.connection.execute("SELECT count(*) FROM rough_aki_stays").fetchone()[0], 3
        )

    def test_empty_inputs_create_both_empty_tables_and_zero_counts(self):
        report = build_rough_aki(self.connection)
        self.assertEqual(report["input_index_stays"], 0)
        self.assertEqual(report["rough_cohort_patient_IDs"], 0)
        self.assertEqual(
            self.connection.execute("SELECT count(*) FROM rough_aki_stays").fetchone()[0], 0
        )
        self.assertEqual(self.connection.execute("SELECT count(*) FROM rough_cohort").fetchone()[0], 0)

    def test_missing_patient_scr_is_counted_without_becoming_an_identity(self):
        self.index()
        self.connection.execute(
            "INSERT INTO rough_scr VALUES(NULL,'s','e1',?,100,1,NULL,'2160-0',NULL)", [DAY]
        )
        report = build_rough_aki(self.connection)
        self.assertEqual(report["SCr_rows_missing_patient_ID"], 1)
        self.assertEqual(report["distinct_SCr_points"], 0)
        self.assertEqual(self.label()[3], "no_signal")

    def test_duplicate_index_and_invalid_numeric_time_or_code_fail_safely(self):
        index = self.index(patient="DO_NOT_LOG_PATIENT")
        self.scr(index, 0, 1.0, 86400)
        with self.assertRaises(AuditInputError) as failure:
            build_rough_aki(self.connection)
        self.assertNotIn("DO_NOT_LOG_PATIENT", str(failure.exception))
        self.connection.execute("DELETE FROM rough_scr")
        self.scr(index, 0, float("inf"), 100)
        with self.assertRaises(AuditInputError):
            build_rough_aki(self.connection)
        self.connection.execute("DELETE FROM rough_scr")
        self.scr(index, 0, 1.0, 100, loinc="DO_NOT_LOG_CODE")
        with self.assertRaises(AuditInputError) as failure:
            build_rough_aki(self.connection)
        self.assertNotIn("DO_NOT_LOG_CODE", str(failure.exception))
        self.connection.execute("DELETE FROM rough_scr")
        self.index(1)
        with self.assertRaises(AuditInputError):
            build_rough_aki(self.connection)

    def test_aggregate_report_has_no_private_identifiers_dates_or_scr_values(self):
        index = self.index(
            patient="DO_NOT_EXPORT_PATIENT",
            source="DO_NOT_EXPORT_SOURCE",
            encounter="DO_NOT_EXPORT_ENCOUNTER",
        )
        self.scr(index, -30, 0.987654321, 100)
        self.scr(index, 0, 1.987654321, 100)
        report = build_rough_aki(self.connection)
        encoded = json.dumps(report, allow_nan=False)
        for private in (index[1], index[2], index[3], str(DAY), "0.987654321", "1.987654321"):
            self.assertNotIn(private, encoded)
        self.assertEqual(report["rule_version"], "rough_v1")
        self.assertTrue(report["labels_are_provisional"])
