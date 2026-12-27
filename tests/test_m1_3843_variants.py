from copy import deepcopy
import json
import unittest
from unittest.mock import patch
from m1_analysis_sens import reconcile_reference
import m1_3843_variants as v
from test_m1_mortality_3843 import fixture, synthetic_draws, mf
from test_ccw_d90_riskset_sensitivity import make_fixture
from test_m1_mi_3843_inputs import attach


def synthetic(repeats=1):
    rows, definition, groups = fixture(repeats)
    flat = mf.checked_flat(rows, definition, groups)
    raw = {k: synthetic_draws(group) for k, group in groups.items()}
    draws = [mf.complete(flat, groups, raw, i) for i in range(5)]
    for features in draws:
        for row in features.values():
            row[v.m1.REMAINING_3843] = True
    return rows, definition, draws, {"eligible": len(rows)}


class TestM13843Variants(unittest.TestCase):
    def check_aggregate(self, result):
        self.assertFalse(result["patient_values_published"])
        self.assertEqual(result["imputations"], 5)
        self.assertEqual(result["bootstrap_draws"], 0)
        released = json.dumps(result, allow_nan=False)
        for term in (
            "synthetic-person-",
            "person_trial_id",
            "endpoints_by_strategy",
            "sbp_min_d1",
            "patient_id",
            "pair_influence",
        ):
            self.assertNotIn(term, released)

    def test_course_known_risks_and_landmark(self):
        # Events occur only at D30 and D90 in this paired synthetic sample.
        result = v.fit(v.COURSE, *synthetic(28))
        self.check_aggregate(result)
        self.assertEqual(result["fit_status"], "completed")
        self.assertTrue(result["renal_model_shares_reference_imputations"])
        ref = result["M1_reference"]
        self.assertEqual(len(ref["D3_balance"]["rows"]), 43)
        self.assertEqual(
            ref["D3_balance"]["D3_overlap"]["membership"],
            result["D2_renal_model"]["D3_balance"]["D3_overlap"]["membership"],
        )
        reconcile_reference(result, ref["comparisons"])
        course = result["daily_and_landmark"]
        self.assertEqual([d["day"] for d in course["daily"]], list(range(1, 91)))
        for index, day in enumerate((30, 90)):
            expected = (2 + 2 * index, 3 + 2 * index)
            derived = result["E_values"][index]
            self.assertAlmostEqual(derived["risk_ratio"], expected[0] / expected[1])
            self.assertGreater(derived["evalue_point"], 1)
            self.assertEqual(result["comparisons"][index]["status"], "supported")
            self.assertEqual(result["comparisons"][index]["horizon_days"], day)
            self.assertEqual(course["landmark"][index]["day"], day)
            for arm, n in zip(v.engine.ARMS, expected):
                self.assertAlmostEqual(course["daily"][day - 1]["arms"][arm]["risk"], n / 28)
                self.assertAlmostEqual(course["landmark"][index]["arms"][arm]["risk"], n / 28)
        bad = deepcopy(ref["comparisons"])
        bad[0]["metrics"]["risk_difference"]["point"] += 0.001
        with self.assertRaises(ValueError):
            reconcile_reference(result, bad)

    def test_order_and_winsorization_replay_both_endpoints(self):
        rows, definition, draws, counts = synthetic()
        kidney_rows, kidney = make_fixture()
        attach(kidney_rows)
        kidney["horizons"] = [90]
        # MAKE90 fixture uses the same 16 synthetic people with different event evidence.
        self.assertEqual({r["person_trial_id"] for r in kidney_rows}, set(draws[0]))
        references = {}
        for task, (outcome, mode) in v.RISKSETS.items():
            with self.subTest(task=task):
                r, d = (rows, definition) if outcome == "mortality" else (kidney_rows, kidney)
                result = v.fit(task, r, d, draws, counts)
                self.check_aggregate(result)
                self.assertEqual(result["fit_status"], "completed")
                self.assertEqual([c["horizon_days"] for c in result["comparisons"]], d["horizons"])
                for c in result["comparisons"]:
                    self.assertEqual(c["status"], "insufficient_support")
                    self.assertIsNone(c["metrics"]["risk_difference"]["P_two_sided"])
                    self.assertIsNone(c["metrics"]["risk_difference"]["interval95"])
                    self.assertEqual(
                        c["interval_start_day"],
                        31 if outcome == "mortality" and c["horizon_days"] == 90 else 1,
                    )
                if mode == "censor_first":
                    self.assertEqual(result["daily_order"], "censor_first")
                    self.assertEqual(len(result["ordering_by_strategy_and_day"]["early_rasi"]), 90)
                else:
                    self.assertEqual(result["daily_order"], "event_first")
                    self.assertEqual(len(result["weight_diagnostics_by_imputation"]), 5)
                    self.assertEqual(
                        len(result["weight_diagnostics_by_imputation"][0]["by_strategy"]["early_rasi"]),
                        90,
                    )
                expected = references.setdefault(outcome, result["reference_points"])
                for day, metrics in expected.items():
                    for name, value in metrics.items():
                        self.assertAlmostEqual(result["reference_points"][day][name], value)
        self.assertEqual(set(references), {"mortality", "main_make90"})

    def test_renal_failure_never_produces_partial_inference(self):
        original = v._estimate
        args = synthetic()

        def fail_second(*a, **kw):
            if kw.get("renal") and a[2] is args[2][1]:
                raise v.AuditInputError("synthetic-person-error")
            return original(*a, **kw)

        with patch.object(v, "_estimate", side_effect=fail_second):
            result = v.fit(v.COURSE, *args)
        self.check_aggregate(result)
        self.assertEqual(result["fit_status"], "sensitivity_failed")
        self.assertEqual(result["comparisons"], [])
        self.assertEqual(result["D2_renal_model"]["failed_imputations"], [2])
        self.assertEqual(len(result["daily_and_landmark"]["daily"]), 90)
        self.assertFalse(any("risk_ratio" in item for item in result["E_values"]))

    def test_scope_projection_and_draw_count_enforced(self):
        rows, definition, draws, counts = synthetic()
        for task, d, candidates in [
            ("other", definition, draws),
            (v.COURSE, definition, draws[:4]),
            (v.COURSE, dict(definition, horizons=[30, 90, 180]), draws),
        ]:
            with self.assertRaises(ValueError):
                v.fit(task, rows, d, candidates, counts)
        for name in (v.m1.MORTALITY_3843, v.m1.REMAINING_3843, "sbp_min_d1"):
            changed = deepcopy(draws)
            changed[-1][1][name] = False
            with self.assertRaises(ValueError):
                v.fit(v.COURSE, rows, definition, changed, counts)
