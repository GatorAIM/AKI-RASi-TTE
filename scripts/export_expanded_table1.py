from __future__ import annotations
import math
from statistics import mean, variance

GROUPS = ("all", "no_early", "early", "indeterminate")
RECORDED_COLUMNS = ("all", "no_early", "early")
DX = {
    "hypertension": "Hypertension",
    "diabetes": "Diabetes mellitus",
    "heart_failure": "Heart failure",
    "ischemic_heart_disease": "Ischemic heart disease",
    "cerebrovascular_disease": "Cerebrovascular disease",
    "malignancy": "Malignancy excluding nonmelanoma skin cancer",
    "peripheral_arterial_disease": "Peripheral arterial disease",
    "atrial_fibrillation": "Atrial fibrillation",
    "chronic_kidney_disease": "Chronic kidney disease, diagnosis coded",
    "copd": "Chronic obstructive pulmonary disease",
    "liver_cirrhosis": "Liver cirrhosis",
    "hyperlipidemia": "Hyperlipidemia",
}


def check(ok):
    if not ok:
        raise ValueError("Descriptive source or aggregate failed reconciliation.")


def quantile(values, q):
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    return values[lo] + (pos - lo) * (values[math.ceil(pos)] - values[lo])


def smd(m1, m0, v1, v0):
    pooled = math.sqrt((v1 + v0) / 2)
    return abs(m1 - m0) / pooled if pooled else None


class Table:
    def __init__(self, records, groups, columns=GROUPS):
        self.records = records
        self.columns = columns
        self.indices = {"all": range(len(records))}
        if groups is not None:
            self.indices.update({key: [] for key in columns[1:]})
            for i, record in enumerate(records):
                key = groups[record["person_trial_id"]]
                check(key in columns[1:])
                self.indices[key].append(i)
        check(all(self.indices.values()))
        self.rows = []

    def count(self, section, label, values):
        check(len(values) == len(self.records) and all(type(v) is bool for v in values))
        cells = dict.fromkeys(self.columns)
        props = {}
        for key, indices in self.indices.items():
            n = sum(values[i] for i in indices)
            props[key] = n / len(indices)
            cells[key] = f"{n:,} ({100 * props[key]:.1f})"
        diff = None
        if "early" in props:
            p1, p0 = props["early"], props["no_early"]
            diff = smd(p1, p0, p1 * (1 - p1), p0 * (1 - p0))
        self.rows.append(
            {"section": section, "label": label, "format": "count", "cells": cells, "smd": diff}
        )

    def continuous(self, section, label, values, decimals=1):
        check(len(values) == len(self.records))
        check(len(values) == len(self.records))
        check(all(type(v) in (int, float) and math.isfinite(v) for v in values if v is not None))
        observed = {
            key: [values[i] for i in indices if values[i] is not None]
            for key, indices in self.indices.items()
        }
        cells = dict.fromkeys(self.columns)
        for key, vals in observed.items():
            vals.sort()
            if len(vals) < 5:
                cells[key] = "—"
            else:
                quartiles = [f"{quantile(vals, q):,.{decimals}f}" for q in (0.25, 0.50, 0.75)]
                cells[key] = f"{quartiles[1]} [{quartiles[0]}, {quartiles[2]}]"
        x, y = observed.get("early", []), observed.get("no_early", [])
        diff = smd(mean(x), mean(y), variance(x), variance(y)) if min(len(x), len(y)) >= 5 else None
        self.rows.append(
            {"section": section, "label": label, "format": "continuous", "cells": cells, "smd": diff}
        )
        if len(observed["all"]) < len(self.records):
            self.count(section, label + " — unavailable", [v is None for v in values])


def table_rows(rows, groups, extra, *, columns=GROUPS):
    from tte_acei_arb.ccw_analysis_features import _numeric_value

    c0 = [r["C0"] for r in rows]
    tab = Table(rows, groups, columns)

    def vector(field):
        return [c[field] for c in c0]

    def extra_numbers(section, name, label, digits=1):
        if name in extra:
            series = extra[name]
            check(set(series) == {str(r["person_trial_id"]) for r in rows})
            tab.continuous(section, label, [series[str(r["person_trial_id"])] for r in rows], digits)

    demo = "Demographic and clinical characteristics"
    tab.continuous(demo, "Age at AKI onset, y", vector("age_D0"))
    tab.count(demo, "Age ≥70 y", [v >= 70 for v in vector("age_D0")])
    for value, label in [("F", "Female"), ("M", "Male")]:
        tab.count(demo, label, [v == value for v in vector("recorded_sex")])
    extra_numbers(demo, "baseline_bmi", "First recorded index-stay BMI through day 0, kg/m²")
    for stage in (1, 2, 3):
        tab.count(demo, f"AKI stage {stage} at onset", [v == stage for v in vector("aki_stage")])
    tab.continuous(demo, "Index admission to AKI onset, d", vector("admission_to_AKI_days"))
    for lo, hi in [(2012, 2015), (2016, 2018), (2019, 2021), (2022, 2024)]:
        tab.count(
            demo, f"Index admission in {lo}–{hi}", [lo <= v <= hi for v in vector("admission_year")]
        )

    lab = "Blood pressure and laboratory measurements"
    tab.continuous(
        lab,
        "Mean systolic blood pressure on day 0, mm Hg",
        [_numeric_value(r, "C0", "BP")[0] for r in rows],
    )
    extra_numbers(lab, "d0_dbp", "Mean diastolic blood pressure on day 0, mm Hg")
    tab.continuous(lab, "Study baseline SCr, mg/dL", vector("baseline_scr"), 2)
    tab.continuous(lab, "Baseline eGFR, mL/min/1.73 m²", vector("baseline_egfr"))
    tab.count(lab, "Baseline eGFR 30 to <45 mL/min/1.73 m²", [v < 45 for v in vector("baseline_egfr")])
    tab.count(lab, "Baseline eGFR ≥45 mL/min/1.73 m²", [v >= 45 for v in vector("baseline_egfr")])
    tab.continuous(
        lab, "Maximum SCr on day 0, mg/dL", [_numeric_value(r, "C0", "SCr")[0] for r in rows], 2
    )
    extra_numbers(lab, "d0_hgb", "Median blood hemoglobin on day 0, g/dL")
    extra_numbers(lab, "d0_albumin", "Median serum or plasma albumin on day 0, g/dL")
    k0 = [_numeric_value(r, "C0", "potassium")[0] for r in rows]
    tab.continuous(lab, "Maximum serum or plasma potassium on day 0, mmol/L", k0)
    tab.count(lab, "Day 0 potassium ≤5.5 mmol/L", [v is not None and v <= 5.5 for v in k0])
    tab.count(lab, "Day 0 potassium >5.5 mmol/L", [v is not None and v > 5.5 for v in k0])

    dx = "Comorbidities documented before day 1"
    scores = vector("cci_no_age")
    tab.continuous(dx, "Age-free Charlson Comorbidity Index", scores)
    tab.count(dx, "Age-free Charlson score of 0", [v == 0 for v in scores])
    tab.count(dx, "Age-free Charlson score ≥1", [v is not None and v > 0 for v in scores])
    for key, label in DX.items():
        tab.count(dx, label, [c["diagnosis_documented_preD1"][key] for c in c0])
    tab.count(
        dx,
        "Prior qualifying diagnosis-record opportunity",
        vector("prior_eligible_diagnosis_record_opportunity"),
    )
    for value, label in [
        (True, "Malignancy undocumented, qualifying prior diagnosis record present"),
        (False, "Malignancy undocumented, no qualifying prior diagnosis record"),
    ]:
        tab.count(
            dx,
            label,
            [
                not c["diagnosis_documented_preD1"]["malignancy"]
                and c["prior_eligible_diagnosis_record_opportunity"] is value
                for c in c0
            ],
        )

    meds = "RASi treatment history"
    for key, label in [
        ("prior_only", "Preadmission RASi evidence only"),
        ("both", "Both preadmission and inpatient RASi evidence"),
        ("inpatient_only", "Inpatient RASi evidence only"),
    ]:
        tab.count(meds, label, [v == key for v in vector("eligibility_group")])
    history = vector("eligibility_group")
    tab.count(
        meds,
        "Any qualifying preadmission RASi evidence",
        [v in {"prior_only", "both"} for v in history],
    )
    tab.count(
        meds,
        "Any qualifying inpatient RASi administration before AKI",
        [v in {"both", "inpatient_only"} for v in history],
    )
    tab.continuous(
        meds, "Last qualifying pre-AKI RASi evidence to AKI, d", vector("days_since_rasi_evidence")
    )
    tab.continuous(
        meds,
        "Last qualifying recorded pre-AKI RASi dose to AKI, d",
        vector("days_since_recorded_rasi_dose"),
    )
    med0 = [c["AMED_periods"]["D0"] for c in c0]
    for cls in ["ACEI", "ARB", "ARNI"]:
        tab.count(
            meds,
            f"{cls} administration recorded on day 0",
            [cls in m["recorded_classes"] for m in med0],
        )
    missing_status = {"no_qualifying_record_unassessable", "no_qualifying_record_no_AMED_witness"}
    tab.count(
        meds,
        "Day 0 administration history flagged or insufficient",
        [bool(m["flags"]) or m["status"] in missing_status for m in med0],
    )
    return tab.rows


def recorded_groups_for_rows(rows, old_groups, recorded_days):
    """Retain the original determinate groups and classify every remaining person by recorded dose."""
    ids = {r["person_trial_id"] for r in rows}
    check(len(ids) == len(rows) and ids == old_groups.keys() == recorded_days.keys())
    groups = {}
    for key, day in recorded_days.items():
        check(day is None or (type(day) is int and day in (1, 2)))
        label = "no_early" if day is None else "early"
        check(old_groups[key] == "indeterminate" or old_groups[key] == label)
        groups[key] = label
    return groups
