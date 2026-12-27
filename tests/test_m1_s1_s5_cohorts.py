from copy import deepcopy
from datetime import date
import unittest
from unittest.mock import patch
import duckdb
import m1_feasibility_history as history
from m1_s1_s5_cohorts import OTHER, POA_DOMAINS, select_cohort
from m1_3843_groups import make_groups
from test_m1_mortality_3843 import fixture, groups
from tte_acei_arb.formal_egfr import classify_baseline_egfr
from tte_acei_arb.medication_audit import AuditInputError
from tte_acei_arb.rough_inputs import SCHEMAS


def ids(rows):
    return [r["person_trial_id"] for r in rows]


class CareSelection(unittest.TestCase):
    def setUp(self):
        self.rows, self.definition, _ = fixture()
        for row in self.rows:
            row["m1_covariates"].update(poa_dnr="no_matching_code_documented", poa_palliative="U")
        for row, pair in zip(
            self.rows,
            (
                ("Y", "U"),
                ("N", "Y"),
                ("Y_and_N_review", "Y"),
                ("Y_and_N_review", "N"),
                ("W", "missing_or_other"),
            ),
        ):
            row["m1_covariates"].update(poa_dnr=pair[0], poa_palliative=pair[1])
        self.before = deepcopy(self.rows)

    def test_s1_only_explicit_care_y_excludes(self):
        selected = select_cohort("S1", self.rows[::-1], None)
        self.assertEqual(selected, self.before[:2:-1])
        self.assertIn("Y", [r["m1_covariates"]["poa_sepsis"] for r in selected])
        self.assertEqual(selected[-1]["m1_covariates"]["poa_dnr"], "Y_and_N_review")
        self.assertEqual(self.rows, self.before)

    def test_s2_poa_collapsed_in_imputation_and_weight_features(self):
        changed = select_cohort("S2", self.rows, None)
        self.assertEqual(ids(changed), ids(self.rows))
        flat, frames = make_groups(changed, self.definition, groups()[2])
        for row, original in zip(changed, self.before, strict=True):
            raw = original["m1_covariates"]
            expected = {k: "Y" if raw[k] == "Y" else OTHER for k in POA_DOMAINS}
            self.assertEqual(row, {**original, "m1_covariates": {**raw, **expected}})
            self.assertEqual({k: flat[row["person_trial_id"]][k] for k in POA_DOMAINS}, expected)
        for frame in frames.values():
            self.assertEqual([len(frame[k]) for k in ("d1_domains", "d2_domains")], [38, 43])
            for name in POA_DOMAINS:
                contrasts = [k for k, domain in frame["binary_domains"].items() if domain == name]
                self.assertEqual(len(contrasts), 1)
                for item in frame["inputs"]:
                    self.assertEqual(
                        item[contrasts[0]], int(flat[item["person_trial_id"]][name] == OTHER)
                    )
        self.assertEqual(self.rows, self.before)

    def test_reject_bad_scenario_bad_poa_duplicate_or_missing_database(self):
        for s in ("s2", "S0", "S3", "S4", "S5"):
            with self.subTest(s=s), self.assertRaises(AuditInputError):
                select_cohort(s, self.rows, None)
        with self.assertRaises(AuditInputError):
            select_cohort("S2", self.rows * 2, None)
        self.rows[0]["m1_covariates"]["poa_palliative"] = "private-invalid"
        for s in ("S1", "S2"):
            with self.subTest(s=s), self.assertRaises(AuditInputError) as error:
                select_cohort(s, self.rows, None)
            self.assertNotIn("private-invalid", str(error.exception))


class OutpatientSelection(unittest.TestCase):
    def setUp(self):
        self.db = duckdb.connect()
        self.addCleanup(self.db.close)
        for table in ("rough_dx", "rough_readmissions", "rough_demo", "rough_scr"):
            self.db.execute(f"CREATE TABLE {table} ({SCHEMAS[table]})")
        self.rows, self.definition, _ = fixture()
        for row in self.rows:
            stay = row["index_roster"]
            stay.update(discharge_day=stay["AKI_day"] + 7, encounter="index")
            row["C0"].update(
                aki_scr=2.0, aki_stage=2, baseline_scr=1.0, baseline_egfr=60.0, first_inpatient_scr=1.1
            )
            # Age at admission is 65. Synthetic AKI onset falls after the birthday.
            birthday = date.fromordinal(stay["admission_day"] + 1)
            dob = birthday.replace(year=birthday.year - 66).toordinal()
            self.db.execute("INSERT INTO rough_demo VALUES (?, ?, 'F', NULL)", [row["patient_id"], dob])
        self.before = deepcopy(self.rows)

    def visit(self, key, lag, encounter, *, site=None, lab=None, readmission=False, kind="OA"):
        row = self.rows[key - 1]
        stay = row["index_roster"]
        table = "rough_readmissions" if readmission else "rough_dx"
        params = [row["patient_id"], site or stay["source"], encounter, stay["admission_day"] - lag]
        self.db.execute(
            f"INSERT INTO {table}(patient,source,encounter,admit_day,enc_type) VALUES (?,?,?,?,?)",
            [*params, kind],
        )
        if lab is not None:
            self.db.execute(
                "INSERT INTO rough_scr VALUES (?,?,?,?,1000,?,NULL,'2160-0',?)",
                [*params, lab, encounter],
            )

    def test_s3_s4_shared_outpatient_screen_and_only_s4_changes_reference(self):
        self.visit(1, 365, "a", lab=0.5)
        self.visit(1, 7, "b", site="other", lab=0.7)
        self.visit(1, 7, "b", site="other", lab=0.7)
        self.visit(1, 6, "c", lab=10.0)
        self.visit(1, 366, "d", lab=10.0)
        self.visit(2, 14, "e", kind="IP", lab=0.7)
        self.visit(3, 20, "f", lab=1.3)
        self.visit(4, 20, "g", lab=3.1)
        self.visit(5, 20, "h", lab=0.8)
        self.db.execute(
            "INSERT INTO rough_demo VALUES (?, NULL, 'M', NULL)", [self.rows[4]["patient_id"]]
        )
        self.visit(6, 6, "i", lab=0.9)
        self.visit(7, -3, "j", lab=0.9)
        check = {}
        history.audit_scr(None, self.rows, self.db, check.__setitem__)
        s3 = select_cohort("S3", self.rows[::-1], self.db)
        s4 = select_cohort("S4", self.rows[::-1], self.db)
        self.assertEqual(ids(s3), [5, 4, 3, 1])
        self.assertEqual(ids(s4), [3, 1])
        self.assertEqual(
            set(ids(s3)), check["At least 1 verified outpatient SCr, 7-365 days before admission"]
        )
        self.assertEqual(set(ids(s4)), check["Outpatient mean SCr yields baseline eGFR at least 30"])
        self.assertEqual(s3, [self.before[k - 1] for k in ids(s3)])
        for row, mean, stage in zip(s4, (1.3, 0.6), (1, 3), strict=True):
            ratio = mean / 0.7
            expected = 142 * min(1, ratio) ** (-0.241) * max(1, ratio) ** (-1.2) * 0.9938**65 * 1.012
            self.assertAlmostEqual(row["C0"]["baseline_egfr"], expected)
            original = deepcopy(self.before[row["person_trial_id"] - 1])
            original["C0"].update(
                baseline_egfr=row["C0"]["baseline_egfr"], baseline_scr=mean, aki_stage=stage
            )
            self.assertEqual(row, original)
        self.assertEqual(self.rows, self.before)

    def test_s4_unrounded_threshold_and_refreshed_features(self):
        for key in ids(self.rows):
            self.visit(key, 10, "a", lab=0.6 if key % 2 else 1.3)
        values = {k: classify_baseline_egfr(30 if k != 2 else 29.999999) for k in ids(self.rows)}
        with patch.object(history, "formal_baseline_egfr", return_value=values):
            selected = select_cohort("S4", self.rows, self.db)
        self.assertEqual(ids(selected), [k for k in ids(self.rows) if k != 2])
        info = {**self.definition, "people": {k: self.definition["people"][k] for k in ids(selected)}}
        flat, frames = make_groups(selected, info, groups()[2])
        for key, features in flat.items():
            self.assertEqual((features["egfr"], features["stage"]), (30, 3 if key % 2 else 1))
        for frame in frames.values():
            (contrast,) = [
                name for name, domain in frame["binary_domains"].items() if domain == "stage"
            ]
            for row in frame["inputs"]:
                self.assertEqual(row["egfr"], 30)
                self.assertEqual(row[contrast], row["person_trial_id"] % 2)
        self.assertEqual(self.rows, self.before)

    def test_s5_same_source_distinct_verified_days_and_remote_day(self):
        self.visit(1, 1, "a")
        self.visit(1, 365, "b", kind="AV", readmission=True)
        self.visit(2, 30, "c")
        self.visit(2, 1, "d")
        self.visit(3, 31, "e")
        self.visit(3, 1, "f", site="other")
        self.visit(3, 31, "g")
        self.visit(4, 31, "h")
        self.visit(4, 30, "i")
        self.visit(5, 366, "j")
        self.visit(5, 1, "k")
        self.visit(6, 31, "l")
        self.visit(6, 31, "l", readmission=True, kind="IP")
        self.visit(6, 5, "m")
        self.visit(6, 0, "n")
        check = {}
        history.audit_visits(None, self.rows, self.db, check.__setitem__)
        selected = select_cohort("S5", self.rows[::-1], self.db)
        self.assertEqual(selected, [self.before[3], self.before[0]])
        self.assertEqual(
            set(ids(selected)),
            check["At least 2 annual dates with at least 1 more than 30 days before admission"],
        )
        self.assertEqual(self.rows, self.before)
