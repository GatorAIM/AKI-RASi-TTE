"""Check the known mortality contrast and all ten other endpoint fits on invented records."""

import json
import unittest

import m1_3843_endpoints as endpoints
import m1_mortality_3843_fit as mortality
from m1_analysis_sens import _labels
from run_ccw_m1_3843_remaining import validate_inference
from specification import BASELINE, DAY_2, input_domains
from test_m1_3843_remaining import synthetic_panel
from test_m1_mortality_3843 import fixture, synthetic_draws


class Endpoints(unittest.TestCase):
    def test_mortality(self):
        rows, definition, groups = fixture(48)
        flat = mortality.checked_flat(rows, definition, groups)
        for group in groups.values():
            self.assertEqual(set(group["d1_domains"]), set(BASELINE))
            self.assertEqual(set(group["d2_domains"]), set(DAY_2))
            self.assertNotIn("sbp_min_d1", group["targets"])
        draws = {k: synthetic_draws(g) for k, g in groups.items()}
        result = mortality.fit(rows, definition, groups, flat, draws)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(len(result["D3_balance"]["rows"]), 43)
        self.assertNotIn("synthetic-person-", json.dumps(result, allow_nan=False))
        for i, c in enumerate(result["comparisons"]):
            validate_inference(c)
            self.assertEqual(c["horizon_days"], (30, 90)[i])
            self.assertEqual(c["status"], "supported")
            for j, arm in enumerate(("early_rasi", "withhold_rasi")):
                self.assertAlmostEqual(c["metrics"][arm]["point"], (2 + 2 * i + j) / 48)
            self.assertAlmostEqual(c["metrics"]["risk_difference"]["point"], -1 / 48)

    def test_secondary_endpoints(self):
        rows, panel = synthetic_panel()
        self.assertEqual(len(endpoints.FORMAL), 10)
        comparisons = []
        for name in endpoints.FORMAL:
            with self.subTest(outcome=name):
                result = endpoints.analyze("formal", name, rows, panel[name], input_domains())
                self.assertEqual(result["completed_dataset_fits"], 5)
                self.assertNotIn("synthetic-", json.dumps(result, allow_nan=False))
                for c in result["comparisons"]:
                    validate_inference(c)
                    self.assertEqual(c["status"], "insufficient_support")
                    self.assertIsNone(c["metrics"]["risk_difference"]["interval95"])
                    self.assertIsNone(c["metrics"]["risk_difference"]["P_two_sided"])
                    self.assertIn(c["horizon_days"], (30, 90))
                    comparisons.append((name, c["horizon_days"]))
        self.assertEqual(len(set(comparisons)), 14)
        self.assertIn(("inpatient_rrt", 90), comparisons)

    def test_onset_boundary(self):
        rows = [
            {
                "C0": {"admission_to_AKI_days": lag},
                "index_roster": {"admission_day": 100, "AKI_day": 100 + lag},
            }
            for lag in (0, 1, 2, 3)
        ]
        self.assertEqual(
            _labels(rows, "aki_timing", None),
            ["community_acquired_AKI"] * 2 + ["hospital_acquired_AKI"] * 2,
        )


class Interfaces(unittest.TestCase):
    def test_name_based_medication_groups(self):
        from table1_comed_vocabulary import CLASSES, named_mask, normalize

        for text, target in (
            ("atorvastatin", "Statins"),
            ("Furosemide 20 mg", "Loop diuretics"),
            ("Metoprolol tartrate", "β-Blockers"),
            ("Ibuprofen", "NSAIDs"),
        ):
            self.assertEqual(named_mask(normalize(text)), 1 << CLASSES.index(target))
        self.assertEqual(named_mask("insulin pen needles"), 0)

    def test_documentation_refit(self):
        from analysis import mortality_scenario

        rows, definition, _ = fixture()
        definition["people"] = {str(k): v for k, v in definition["people"].items()}
        result = mortality_scenario("S2", rows, definition)
        self.assertEqual(result["completed_dataset_fits"], 5)
        self.assertEqual([c["day"] for c in result["comparisons"]], [30, 90])
        for c in result["comparisons"]:
            self.assertIsNone(c["metrics"])
            for arm in c["arms"].values():
                self.assertIsNone(arm["events"])
                self.assertIsNone(arm["at_risk"])

    def test_sequential_reporting(self):
        from analysis import sequential_mortality
        from test_m1_3843_nie import fixture as trial_fixture

        report = sequential_mortality(*trial_fixture(40))
        self.assertEqual(len(report["comparisons"]), 4)
        self.assertEqual(
            [(c["horizon_days"], c["variant"]) for c in report["reported_comparisons"]],
            [(30, "truncated"), (90, "original")],
        )
        self.assertTrue(report["post_diagnostic_sensitivity"])

    def test_onset_routing(self):
        from unittest.mock import patch
        from run_ccw_m1_onset import CA, HA

        rows, panel = synthetic_panel()
        for i, row in enumerate(rows):
            lag = i % 4
            row["index_roster"]["admission_day"] = row["index_roster"]["AKI_day"] - lag
            row["C0"]["admission_to_AKI_days"] = lag
        for level in (CA, HA):
            with patch("run_ccw_m1_onset.refit", return_value={"fit_status": "test"}) as call:
                endpoints.analyze(
                    "sensitivity",
                    "stratum-aki_timing-" + level,
                    rows,
                    panel["mortality"],
                    input_domains(),
                )
                self.assertEqual(call.call_args.args[0], level)
                self.assertEqual(len(call.call_args.args[1]), len(rows) // 2)

    def test_exposure_union_before_exclusions(self):
        from tte_acei_arb.ccw_expanded_history import eligibility_sets

        status = {
            1: "observed_no_exclusion_evidence",
            2: "unresolved",
            3: "exclusion_evidence",
            4: "observed_no_exclusion_evidence",
        }
        selected = eligibility_sets({1, 2}, {1, 3, 4}, status, {4})
        self.assertEqual(selected["medication"], {1, 2, 3, 4})
        self.assertEqual(selected["after_sbp"], {1, 2, 4})
        self.assertEqual(selected["final"], {1, 2})
