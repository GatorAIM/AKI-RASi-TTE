from copy import deepcopy
import json
import unittest
from unittest.mock import patch
import m1_3843_nie as nie
import m1_mortality_3843_impute as mi
from test_ccw_nie_imputation import population
from test_ccw_nie_trials import person
from test_m1_model import attach
from tte_acei_arb import ccw_nie_estimator as estimator
from tte_acei_arb.medication_audit import AuditInputError


def fixture(repeats=1):
    base = attach(population()[0])
    rows, actions = [], {}
    for i in range(repeats):
        for r in base:
            original = r["person_trial_id"]
            k = len(rows) + 1
            copy = deepcopy(r)
            day = 30 if i in (1, 2) else 90 if i in (3, 4) else None
            if i == 5 and original % 2:
                day = 30
            if repeats == 1:
                day = 91 if k in (1, 2) else 31 if k == 4 else None
            copy.update({key: v for key, v in person(k, day).items() if key != "index_roster"})
            copy.update(
                patient_id=f"synthetic-{k}",
                mortality_observation_method=nie.OBSERVATION,
                administrative_end_inclusive=nie.MODEL_SPEC["administrative_end_inclusive"],
            )
            for obs in copy["person_observation_by_horizon"].values():
                obs.update(
                    exact_death_event=obs["source_resolved_exact_death_day_after_AKI"] is not None,
                    death_timing_unresolved=False,
                )
            rows.append(copy)
            actions[k] = {
                1: "dose" if original % 2 == 0 else "no_dose",
                2: "dose" if original % 4 == 2 else "no_dose",
            }
    return rows, actions


def masked():
    rows, actions = fixture()
    for r in rows[:2]:
        r["selected_numeric_candidates"]["C0"]["candidate_values"]["BP"] = None
        r["m1_covariates"]["sbp_min_d0"] = None
    _, d2, _ = nie.build_trials(rows, actions)
    return nie._inputs(rows, actions, d2)


class Daily3843(unittest.TestCase):
    def test_eligible_d1_dose_reenters_and_uses_fresh_imputation_population(self):
        rows, daily = fixture()
        rows[5]["rebuilt_D2_in_index_hospital_at_start"] = False
        daily[8][2] = "unknown"
        before = deepcopy(rows)
        trials, reentered, _ = nie.build_trials(rows, daily)
        self.assertEqual(reentered, set(range(2, 21, 2)) - {6})
        self.assertEqual([t["event"] for t in trials if t["id"] == 2], [None, 90])
        self.assertEqual([t["event"] for t in trials if t["id"] == 4], [31, 30])
        flat, groups = nie._inputs(rows, daily, reentered)
        self.assertEqual(rows, before)
        self.assertIsNone(flat[1]["sbp1"])
        self.assertIsNone(flat[6]["other_oral_med_d1"])
        self.assertEqual(flat[2]["sbp1"], 112.2)
        for name, group in groups.items():
            mi._check_group(group)
            self.assertEqual((len(group["d1_domains"]), len(group["d2_domains"])), (38, 43))
            self.assertNotIn("sbp_min_d1", group["d2_domains"])
            self.assertNotIn("aux_death_hazard", group["binary_domains"])
            self.assertIn("aux_death", group["binary_domains"])
            self.assertNotIn("sbp_min_d1", group["targets"])
            self.assertEqual("sbp1" in group["targets"], name == nie.D2)
            self.assertEqual("aux_D2_dose" in group["binary_domains"], name == nie.D2)
            keyed = {r["person_trial_id"]: r for r in group["inputs"]}
            if name == nie.D2:
                self.assertEqual(set(keyed), reentered)
                self.assertEqual(keyed[8]["aux_D2_assessable"], 0)
                self.assertEqual((keyed[2]["aux_death"], keyed[2]["aux_followup"]), (1, 91))
            else:
                self.assertEqual(set(keyed), set(daily) - reentered)
                self.assertEqual((keyed[1]["aux_death"], keyed[1]["aux_followup"]), (0, 90))

    def test_real_joint_sampler_and_conditional_donor_in_daily_risk_sets(self):
        flat, groups = masked()
        draws = {}
        for name, group in groups.items():
            d2 = name == nie.D2
            options = mi.d2.CONTROLS if d2 else mi.c0.EXPANDED_CONTROLS
            module = mi.d2 if d2 else mi
            with (
                patch.dict(options, burn_in=5, iterations_between=6),
                patch.object(
                    module, "multiple_impute_joint_numeric", wraps=module.multiple_impute_joint_numeric
                ) as spy,
            ):
                raw, diag = (mi._d2_fit if d2 else mi._c0_fit)(group)
            # The shared production adapter must reproduce the reviewed model
            # even for non-converged chains, and must withhold the draws.
            short = {**options, "burn_in": 5, "iterations_between": 6}
            with patch("m1_3843_groups.schedules", return_value=(short,)):
                output, check = nie.impute_checked(group)
            self.assertIsNone(output)
            self.assertEqual(check["status"], "convergence_needs_review")
            reviewed = mi._summary(diag)
            for key in ("maximum_Rhat", "minimum_bulk_ESS", "parameter_count", "strict_target_met"):
                self.assertAlmostEqual(check["MCMC"][key], reviewed[key])
            self.assertFalse(check["strict_target_met"])
            self.assertEqual(spy.call_args.kwargs.get("pool_d1_mean_sbp_site", False), d2)
            self.assertEqual(
                set(spy.call_args.kwargs["pilot_binary_predictors"]), set(group["binary_domains"])
            )
            # Exercise the donor transform in isolation. Short chains never enter inference.
            draws[name] = mi._donor_completion(group, raw)
            ratios = [r["sbp_min_d0"] / r["sbp0"] for r in group["inputs"] if r["sbp0"]]
            for draw in draws[name]:
                row = draw[0]
                self.assertTrue(any(abs(row["sbp_min_d0"] / row["sbp0"] - x) < 1e-12 for x in ratios))
        for i in range(5):
            features = nie.complete(flat, groups, draws, i)
            for row in features.values():
                self.assertNotIn("sbp_min_d1", row)
                self.assertFalse(any(k.startswith("aux_") for k in row))

    def test_nonconvergence_suppresses_daily_inference(self):
        rows, data = fixture()
        checks = [
            (None, {"status": "convergence_needs_review", "strict_target_met": False}),
            (None, {"status": "completed", "strict_target_met": True}),
        ]
        with (
            patch.object(nie, "impute_checked", side_effect=checks),
            patch.object(nie, "run_completed") as fit,
        ):
            report = nie.fit(rows, data)
        fit.assert_not_called()
        self.assertEqual(report["status"], "needs_review")
        self.assertEqual(report["comparisons"], [])
        self.assertFalse(report["imputation_diagnostics"]["strict_target_met"])

    def test_timing_and_pooled_original_person_inference(self):
        rows, data = fixture(40)
        with patch.object(
            estimator, "fit_binomial_probability", wraps=estimator.fit_binomial_probability
        ) as model:
            report = nie.fit(rows, data)
        self.assertEqual(report["status"], "completed")
        domain_sets = {
            frozenset((*c.kwargs["numeric_predictors"], *c.kwargs["categorical_predictors"]))
            for c in model.call_args_list
        }
        first, second = sorted(domain_sets, key=len)
        self.assertEqual((len(first), len(second)), (38, 43))
        self.assertNotIn("sbp_min_d1", second)
        self.assertEqual(second - first, {"sbp1", "k1", "scr1", "iv_pressor_d1", "other_oral_med_d1"})
        self.assertFalse(any(k.startswith("aux_") for k in first | second))
        self.assertFalse(report["ccw_imputation_draws_reused"])
        self.assertEqual(report["flow"]["unique_D1_people"], 800)
        self.assertEqual(report["flow"]["D2_reentries"], 400)
        self.assertEqual(report["flow"]["eligible_person_trials"], 1200)
        self.assertEqual([r["horizon_days"] for r in report["comparisons"]], [30, 90])
        for i, comp in enumerate(report["comparisons"]):
            self.assertEqual(comp["status"], "supported")
            rd = comp["metrics"]["continuation_minus_discontinuation"]
            self.assertLess(rd["point"], 0)
            self.assertTrue(0 <= rd["P_two_sided"] <= 1)
            self.assertTrue(rd["interval95"][0] < rd["point"] < rd["interval95"][1])
            arm = comp["arms"]["continuation"]
            self.assertEqual(arm["interval_death_trials"], 30)
            self.assertEqual(arm["interval_distinct_people_with_death"], 20)
            self.assertEqual(comp["arms"]["discontinuation"]["interval_death_trials"], (40, 30)[i])
        public = json.dumps(report, allow_nan=False)
        for term in ("private-site", "synthetic-", "person_trial_id", "patient_id", "aux_"):
            self.assertNotIn(term, public)

    def test_unsupported_small_daily_population_and_mismatched_input(self):
        rows, data = fixture()
        for comp in nie.fit(rows, data)["comparisons"]:
            self.assertEqual(comp["status"], "insufficient_support")
            self.assertIsNone(comp["metrics"]["continuation_minus_discontinuation"]["P_two_sided"])
        rows[0]["mortality_observation_method"] = "different"
        with self.assertRaises(ValueError):
            nie.fit(rows, data)
        del rows[0]["m1_covariates"]
        with self.assertRaises(AuditInputError):
            nie.fit(rows, data)
