"""Portable regression checks using synthetic blood pressures, trial entries and paired clones."""

from copy import deepcopy
import unittest

import numpy as np
from scipy.stats import t

from m1_d0_minimum_donor import donor_minima, donor_seed
from m1_nie_trim import truncate
from tte_acei_arb.ccw_expanded_cluster import pool_cluster, within_imputation
from tte_acei_arb.ccw_nie_estimator import summarize_weighted_trials


def example():
    original = []
    for i, (site, mean, ratio) in enumerate(
        [
            ("A", 105.0, 0.6),
            ("A", 115.0, 0.6),
            ("A", 125.0, 0.6),
            ("A", 135.0, 0.6),
            ("A", 145.0, 0.6),
            ("B", 65.0, 0.8),
            ("B", 67.0, 0.8),
            ("B", 69.0, 0.8),
            ("B", 71.0, 0.8),
            ("A", None, None),
            ("C", None, None),
        ],
        start=1,
    ):
        original.append(
            {
                "person_trial_id": i,
                "site": site,
                "sbp0": mean,
                "sbp_min_d0": None if mean is None else mean * ratio,
            }
        )
    completed = deepcopy(original)
    for r in completed[-2:]:
        r.update(sbp0=70.0, sbp_min_d0=5.0)
    return original, completed


class MinimumDonorTests(unittest.TestCase):
    def test_exact_site_otherwise_pooled_and_pairs_and_inputs_preserved(self):
        rows, completed = example()
        snapshot = deepcopy((rows, completed))
        from_global = set()
        for seed in range(60):
            predictions = donor_minima(rows, completed, seed=seed)
            np.testing.assert_array_equal(predictions[:-2], [r["sbp_min_d0"] for r in rows[:-2]])
            # The closer B donors cannot supply a recipient with adequate local support.
            self.assertAlmostEqual(predictions[-2], 42.0)
            from_global.add(round(predictions[-1]))
        # With no donors at C, all four 65-71 donors plus the closest A donor qualify.
        self.assertEqual(from_global, {42, 56})
        self.assertEqual((rows, completed), snapshot)

    def test_predictions_ignore_completed_recipient_minima_future_fields_and_input_order(self):
        rows, completed = example()
        seed = donor_seed("endpoint_C0_only", 1, validation_set="independent")
        pred = donor_minima(rows, completed, seed=seed)
        for i in (9, 10):
            completed[i].update(sbp_min_d0=99999.0, future_death=True, sbp1=-1)
            rows[i].update(future_death=False, sbp1=1000)
        np.testing.assert_array_equal(donor_minima(rows, completed, seed=seed), pred)
        np.testing.assert_array_equal(donor_minima(rows[::-1], completed[::-1], seed=seed)[::-1], pred)


def entry(key, dose=True, day=1, event=None, last=90):
    return dict(
        id=key, day=day, action="dose" if dose else "no_dose", last=event or last, event=event, admin=90
    )


class SequentialWinsorizationTests(unittest.TestCase):
    def test_quantiles_pool_entry_dates_exclude_exits_and_include_death_day(self):
        # 101 at risk in each arm. The two entries of one patient count
        # separately on the trial clock when computing the centiles.
        trials = [entry(k) for k in range(100)] + [entry(0, day=2, event=30)]
        trials.extend(entry(k, False) for k in range(100, 201))
        w = np.tile(np.arange(1.0, 203.0)[:, None], (1, 90))
        w[100, 30:] = 20000.0
        snapshot = w.copy()
        truncated, cuts = truncate(trials, w)
        np.testing.assert_array_equal(w, snapshot)
        self.assertEqual(cuts["continuation"]["30"], [2.0, 100.0])
        self.assertEqual(cuts["discontinuation"]["30"], [103.0, 201.0])
        self.assertAlmostEqual(cuts["continuation"]["90"][1], 99.01)
        self.assertEqual(truncated[100, 29], 100.0)
        self.assertEqual(truncated[100, 30], 20000.0)
        self.assertAlmostEqual(truncated[0, 30], 1.99)
        self.assertEqual(truncated[-1, 29], 201.0)
        fit = summarize_weighted_trials(trials, truncated, range(201), (30, 90), {})
        s = fit["arm_diagnostics"]["early_rasi"]["30"]
        self.assertEqual((s["at_risk_people"], s["at_risk_trials"]), (100, 101))
        per_person = np.r_[102.0, np.arange(2.0, 101.0)]
        self.assertAlmostEqual(
            s["original_person_weight_ESS"], per_person.sum() ** 2 / (per_person @ per_person)
        )
        expected = 100 / per_person.sum()
        for h in ("30", "90"):
            point = fit["cluster_summary"]["by_horizon"][h]["early_rasi"]["point"]
            self.assertAlmostEqual(point, expected)


def paired_fit(early, hold):
    keys = list(range(len(early)))
    data, weights, arms = {}, {}, {}
    for name, events in (("early_rasi", early), ("withhold_rasi", hold)):
        data[name] = {
            k: {"target": value or None, "competing": None, "last": 1, "start": None}
            for k, value in zip(keys, events, strict=True)
        }
        weights[name] = np.ones((len(keys), 1))
        arms[name] = {"horizon_risks": {"1": sum(events) / len(keys)}}
    return within_imputation(keys, data, weights, arms, [1])


class PairedClusterTests(unittest.TestCase):
    def test_single_day_equals_sample_variance_of_person_level_paired_differences(self):
        a, b = [1, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0]
        fit = paired_fit(a, b)
        result = pool_cluster([fit] * 20, [1], 20)["1"]
        paired = np.array(a) - b
        se = np.std(paired, ddof=1) / np.sqrt(len(a))
        self.assertAlmostEqual(result["risk_difference"]["standard_error"], se)
        self.assertAlmostEqual(
            result["early_rasi"]["standard_error"], np.std(a, ddof=1) / np.sqrt(len(a))
        )
        self.assertAlmostEqual(
            result["risk_difference"]["P_two_sided"], 2 * t.sf(abs(paired.mean()) / se, df=5 * 6 / 8)
        )
        self.assertGreater(result["early_rasi"]["interval95"][0], 0)
        self.assertLess(result["early_rasi"]["interval95"][1], 1)

    def test_identical_clones_and_boundary_risks(self):
        fit = paired_fit([1, 0, 1], [1, 0, 1])
        row = pool_cluster([fit] * 20, [1], 20)["1"]
        self.assertEqual(row["risk_difference"]["reason"], "degenerate_cluster_variance")
        self.assertIsNone(row["risk_difference"]["P_two_sided"])
        boundary = paired_fit([0, 0, 0], [1, 0, 1])
        row = pool_cluster([boundary] * 20, [1], 20)["1"]
        self.assertEqual(row["early_rasi"]["reason"], "boundary_risk")
        self.assertEqual(row["risk_difference"]["reason"], "boundary_risk")
        self.assertIsNone(row["withhold_rasi"]["reason"])

    def test_between_imputation_uncertainty_and_missing_draw(self):
        f1 = paired_fit([1, 1, 0, 0], [1, 0, 0, 0])
        f2 = paired_fit([1, 1, 1, 0], [1, 0, 0, 0])
        fits = [f1, f2] * 10
        cell = pool_cluster(fits, [1], 20)["1"]["risk_difference"]
        variances = [f["by_horizon"]["1"]["risk_difference"]["variance"] for f in fits]
        points = [f["by_horizon"]["1"]["risk_difference"]["point"] for f in fits]
        self.assertAlmostEqual(
            cell["standard_error"] ** 2, np.mean(variances) + 1.05 * np.var(points, ddof=1)
        )
        with self.assertRaises(ValueError):
            pool_cluster(fits[:-1], [1], 20)
        f1["by_horizon"]["1"]["risk_difference"] = {"point": None, "variance": None}
        self.assertEqual(
            pool_cluster(fits, [1], 20)["1"]["risk_difference"]["reason"], "point_metric_unsupported"
        )


if __name__ == "__main__":
    unittest.main()
