from collections import Counter
from dataclasses import dataclass
from math import isclose
from ccw_d30_more_members import COUNT_ONLY, PARTITIONS as MORE
from ccw_rebuilt_inference_table import METRICS
from run_ccw_d30_clinical_expansion import PARTITIONS as CLINICAL, membership
from run_ccw_d30_potassium50 import GROUPS as POTASSIUM_GROUPS, UNAVAILABLE, potassium_group
from run_ccw_d90_riskset_sensitivity import TASKS as RISKSET_TASKS
from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_d90_strata import CCI, CKD_STRATA, MORTALITY_TOPICS, cci_group, clinical_group

ID_MINIMUM = "baseline_n_below_minimum_effective_sample_size"


@dataclass(frozen=True)
class Stratum:
    topic: str
    level: str
    outcome: str = "mortality"
    horizons: tuple = (30,)
    count_only: bool = False


def _subgroups():
    # Final D30 forest: the recorded categories are determined before imputation.
    topics = {k: MORTALITY_TOPICS[k] for k in ("age_70", "recorded_sex", "egfr_45")}
    topics.update({"potassium_d0": (*POTASSIUM_GROUPS, UNAVAILABLE), **CLINICAL, **MORE})
    specs = {}
    for topic, groups in topics.items():
        for level in groups:
            # Reuse the observed low-K fit for the D90 restriction using the final 5.0 cutoff.
            longitudinal = topic in ("history", "hf") or level == "potassium_d0_le_5_0"
            horizons = (30, 90) if longitudinal else (30,)
            specs[f"stratum-{topic}-{level}"] = Stratum(
                topic, level, horizons=horizons, count_only=level in COUNT_ONLY or level == UNAVAILABLE
            )
    # Registered sensitivity fits with a different outcome, population, or follow-up.
    for topic, levels in (
        ("history", CLINICAL["history"]),
        ("hf", CLINICAL["hf"]),
        ("aki_stage_separate", ("aki_stage_1", "aki_stage_2", "aki_stage_3")),
        ("baseline_ckd", CKD_STRATA),
        (
            "diabetes_documentation",
            (
                "diabetes_documented",
                "diabetes_no_documentation_with_prior_dx",
                "diabetes_no_documentation_no_prior_dx",
            ),
        ),
        ("cci_assessability", (*CCI, "cci_assessable")),
    ):
        for level in levels:
            for name in ("mortality", "main_make90"):
                if name == "mortality" and topic in ("history", "hf"):
                    continue  # Same estimand and risk set as a row above.
                if name == "main_make90" and topic == "cci_assessability":
                    continue  # This CCI sensitivity was specified for mortality.
                specs[f"sensitivity-{topic}-{level}-{name}"] = Stratum(
                    topic, level, name, (30, 90) if name == "mortality" else (90,)
                )
    return specs


SUBGROUPS = _subgroups()
RISKSETS = {f"riskset-{outcome}-{mode}": (outcome, mode) for outcome, mode in RISKSET_TASKS}
COURSE = "mortality-course-renal-evalues"
NIE = "nie-daily-mortality"
SENS_TASKS = (*SUBGROUPS, *RISKSETS, COURSE, NIE)


def sensitivity_endpoint(task):
    if task in RISKSETS:
        return RISKSETS[task][0]
    if task in (COURSE, NIE):
        return "mortality"
    return SUBGROUPS[task].outcome


def _labels(rows, topic, frozen):
    if topic == "aki_timing":
        from run_ccw_m1_onset import onset_lag, CA, HA

        return [CA if onset_lag(row) <= 1 else HA for row in rows]
    if topic in MORE:
        return [frozen[topic][str(r["person_trial_id"])] for r in rows]
    if topic == "potassium_d0":
        return [potassium_group(r) for r in rows]
    if topic in CLINICAL:
        return [membership(r, topic) for r in rows]
    if topic == "cci_assessability":
        return [cci_group(r["C0"]["cci_no_age"]) for r in rows]
    key = {"aki_stage_separate": "aki_stage", "diabetes_documentation": "diabetes"}.get(topic, topic)
    return [clinical_group(r, key) for r in rows]


def select_stratum(spec, rows, definition, frozen):
    """Apply the frozen membership rules before fitting or deciding to return counts only."""
    labels = _labels(rows, spec.topic, frozen)
    counts = dict(Counter(labels))
    if spec.level == "cci_assessable":
        included_levels = {"cci_zero", "cci_positive"}
    else:
        included_levels = {spec.level}
    selected = [r for r, label in zip(rows, labels, strict=True) if label in included_levels]
    people = {
        str(r["person_trial_id"]): definition["people"][str(r["person_trial_id"])] for r in selected
    }
    eligible = sum(p["risk_set"] == "eligible" for p in people.values())
    header = {
        "topic": spec.topic,
        "stratum": spec.level,
        "outcome": spec.outcome,
        "baseline_population": len(selected),
        "endpoint_eligible": eligible,
        "partition_counts": counts,
        "horizons": list(spec.horizons),
    }
    if spec.level == "potassium_d0_le_5_0":
        header["clinical_restriction"] = "observed_maximum_D0_potassium_at_most_5_0_mmol_L_before_MI"
    return header, selected, {**definition, "horizons": list(spec.horizons), "people": people}


def reconcile_reference(result, formal_rows):
    """Verify independently computed M1 reference risks before publishing derived or variant results."""
    task = result["analysis_task"]
    require(task in SENS_TASKS)
    if task not in (*RISKSETS, COURSE):
        return
    if "reference_points" not in result:
        require(
            result.get("fit_status", result.get("strict_MI_status")) in ("unsupported", "needs_review")
        )
        return
    points = result["reference_points"]
    expected = {
        str(row["horizon_days"]): row["metrics"]
        for row in formal_rows
        if row["outcome"] == sensitivity_endpoint(task)
    }
    require(
        set(expected)
        == set(points)
        == ({"30", "90"} if sensitivity_endpoint(task) == "mortality" else {"90"})
    )
    for day, metrics in expected.items():
        for name in METRICS:
            a, b = points[day][name], metrics[name]["point"]
            require(
                a is None
                and b is None
                or a is not None
                and b is not None
                and isclose(a, b, rel_tol=0, abs_tol=1e-12)
            )
