import math
import numpy as np
from .ccw_analysis_features import BASE_NUMERIC, LAG_NUMERIC
from .ccw_expanded_core_scope import EXPANDED_IMPUTATIONS
from . import ccw_m1_features as m1

ARMS = ("early_rasi", "withhold_rasi")
SIGNED_FIELDS = (
    "change_in_daily_max_SCr_D1_minus_D0_if_applicable",
    "scr0",
    "scr1",
    "sbp0",
    "sbp1",
    "k0",
    "k1",
    "stage_1",
    "stage_2",
    "stage_3",
    "cci_unassessable",
    "cci_score_if_assessable",
)


def arrays(keys, features):
    """Yield a fixed label and vector; never publish masked site levels or person records."""
    for name in (*BASE_NUMERIC, "days_since_rasi_evidence", "cci_unassessable", *LAG_NUMERIC):
        yield name, np.array([features[k][name] for k in keys], dtype=float)
    yield (
        "cci_score_if_assessable",
        np.array(
            [np.nan if features[k]["cci_unassessable"] else features[k]["cci_no_age"] for k in keys]
        ),
    )
    yield (
        "change_in_daily_max_SCr_D1_minus_D0_if_applicable",
        np.array(
            [
                np.nan if features[k]["scr1"] is None else features[k]["scr1"] - features[k]["scr0"]
                for k in keys
            ]
        ),
    )
    for name, levels in (
        ("sex", ("F", "M")),
        ("stage", (1, 2, 3)),
        ("eligibility_group", ("prior_only", "both", "inpatient_only")),
    ):
        for v in levels:
            yield f"{name}_{v}", np.array([float(features[k][name] == v) for k in keys])
    if m1.has_m1(features[keys[0]]):
        extra_lag = tuple(k for k in m1.lag_domain(features[keys[0]])[0] if k not in LAG_NUMERIC)
        for field in (*m1.MEDICATIONS, *m1.BASE_CONTINUOUS, *extra_lag):
            yield field, np.asarray([features[k][field] for k in keys], dtype=float)
        for field in (*m1.BASE_CATEGORIES, *m1.LAG_CATEGORIES):
            values = [features[k][field] for k in keys]
            # Nonapplicable D1 histories do not enter a category denominator.
            for level in sorted({value for value in values if value is not None}):
                yield (
                    f"{field}={level}",
                    np.asarray(
                        [np.nan if value is None else float(value == level) for value in values]
                    ),
                )
    for year in sorted({features[k]["year"] for k in keys}):
        if type(year) is not int:
            raise ValueError("Unexpected calendar year category.")
        yield f"year_{year}", np.array([float(features[k]["year"] == year) for k in keys])


def _cell(vector, selected, weights, *, signed=False):
    observed = np.isfinite(vector)
    reference = vector[observed]
    out = {
        "reference_available": len(reference),
        "reference_mean": float(reference.mean()) if len(reference) else None,
    }
    for arm in ARMS:
        ids = selected[arm] & observed
        values = vector[ids]
        out[arm] = {
            "D3_available": int(ids.sum()),
            "unweighted_mean": float(values.mean()) if len(values) else None,
            "weighted_mean": float(np.average(values, weights=weights[arm][ids]))
            if len(values)
            else None,
        }
    sd = float(reference.std()) if len(reference) else 0.0
    for name in ("unweighted", "weighted"):
        a, b = (out[arm][name + "_mean"] for arm in ARMS)
        out[name + "_abs_SMD"] = abs(a - b) / sd if sd > 0 and None not in (a, b) else None
        if signed:
            out[name + "_signed_SMD"] = (a - b) / sd if sd > 0 and None not in (a, b) else None
    return out


def _population_cells(keys, features, selected, weights, *, signed=False):
    signed_all = m1.has_m1(features[keys[0]])
    results = {
        label: _cell(v, selected, weights, signed=signed and (signed_all or label in SIGNED_FIELDS))
        for label, v in arrays(keys, features)
    }
    # Site may identify a source. Release only maxima of absolute indicator SMDs.
    site_cells = [
        _cell(np.array([float(features[k]["site"] == s) for k in keys]), selected, weights)
        for s in sorted({features[k]["site"] for k in keys})
    ]
    site = {
        key: max((c[key] for c in site_cells if c[key] is not None), default=None)
        for key in ("unweighted_abs_SMD", "weighted_abs_SMD")
    }
    return {"variables": results, "site_max_abs_SMD": site}


def decision_balance(keys, features, endpoints, matrices, arms, *, include_overlap=False):
    if include_overlap and len(set(keys)) != len(keys):
        raise ValueError("D3 original-person keys must be unique.")
    selected, weights = {}, {}
    for arm in ARMS:
        records = [endpoints[arm][k] for k in keys]
        selected[arm] = np.array(
            [
                min(ep["last"], (ep["start"] or 367) - 1, ep["target"] or 366, ep["competing"] or 366)
                >= 3
                for ep in records
            ]
        )
        weights[arm] = np.asarray(matrices[arm])[:, 2]
        day = arms[arm]["daily_weighted_AJ"]["daily_counts"][2]
        if not (
            day["day"] == 3
            and day["at_risk_clones"] == int(selected[arm].sum())
            and np.all(np.isfinite(weights[arm][selected[arm]]))
            and (weights[arm][selected[arm]] > 0).all()
            and math.isclose(weights[arm][selected[arm]].sum(), day["weighted_at_risk"], rel_tol=1e-10)
        ):
            raise ValueError("Risk set or weights did not match the mortality reference fit.")
    result = {
        "baseline_people": len(keys),
        "D3_at_risk": {a: int(v.sum()) for a, v in selected.items()},
        **_population_cells(keys, features, selected, weights, signed=include_overlap),
    }
    if include_overlap:
        early, hold = (selected[a] for a in ARMS)
        both = early & hold
        exclusive = {arm: selected[arm] & ~both for arm in ARMS}
        exclusive_counts = {arm: int(mask.sum()) for arm, mask in exclusive.items()}
        membership = {
            "both": int(both.sum()),
            "early_only": exclusive_counts[ARMS[0]],
            "withhold_only": exclusive_counts[ARMS[1]],
            "neither": int((~(early | hold)).sum()),
        }
        if (
            sum(membership.values()) != len(keys)
            or sum(exclusive_counts.values())
            != sum(result["D3_at_risk"].values()) - 2 * membership["both"]
        ):
            raise ValueError("The paired D3 risk sets do not reconcile.")
        # Keep the v1 absolute table intact. The supplement gives directions for the same draws.
        signed_names = result["variables"] if m1.has_m1(features[keys[0]]) else SIGNED_FIELDS
        signed_values = {
            k: {
                w + "_signed_SMD": result["variables"][k].pop(w + "_signed_SMD")
                for w in ("unweighted", "weighted")
            }
            for k in signed_names
        }
        restricted = _population_cells(keys, features, exclusive, weights, signed=True)
        for cell in restricted["variables"].values():
            del cell["reference_mean"]
            for arm in ARMS:
                cell[arm] = {"D3_available": cell[arm]["D3_available"]}
        result["D3_overlap"] = {
            "membership": membership,
            "all_signed_variables": signed_values,
            "exclusive": {"D3_at_risk": exclusive_counts, **restricted},
        }
    return result


def pool_tables(tables):
    if len(tables) != EXPANDED_IMPUTATIONS:
        raise ValueError("Incomplete mortality imputations.")
    a = tables[0]
    if any(
        (t["baseline_people"], t["D3_at_risk"], t["variables"].keys())
        != (a["baseline_people"], a["D3_at_risk"], a["variables"].keys())
        for t in tables
    ):
        raise ValueError("Different imputation risk sets or variables.")

    def combine(values, key):
        if isinstance(values[0], dict):
            return {k: combine([v[k] for v in values], k) for k in values[0]}
        if key.endswith("available"):
            if len(set(values)) != 1:
                raise ValueError("Different clinical denominators.")
            return values[0]
        if any(v is None for v in values):
            return None
        return {
            "mean_across_MI": math.fsum(values) / len(values),
            "range_across_MI": [min(values), max(values)],
        }

    result = {
        "baseline_people_each_arm": a["baseline_people"],
        "D3_at_risk": a["D3_at_risk"],
        "variables": combine([t["variables"] for t in tables], "variables"),
        "site_max_abs_SMD": combine([t["site_max_abs_SMD"] for t in tables], "site"),
        "SMD_denominator": "unweighted reference available-value SD within each imputation: original D1 cohort for baseline, applicable D2 decision population for lagged D1 histories",
        "structural_L1": "D1 lag summaries summarize available D2 decision-history values only",
        "binary_means": "proportions",
        "risk_set": "D3 event-priority mortality risk sets after the grace period",
        "D1_baseline_means": "identical by cloning; reference_mean is common to both arms for baseline features",
        "not_individual_model_terms": [
            "first difference in SCr (descriptive)",
            "ICU indicator",
            "vasopressor indicator",
            "oral intake/NPO",
            "comfort care/hospice",
        ],
    }
    if "sbp_min_d0" in a["variables"]:
        result["not_individual_model_terms"] = [
            "first difference in SCr (descriptive)",
            "ICU admission",
            "oral intake/NPO",
            "hospice enrollment",
        ]
    if any("D3_overlap" in t for t in tables):
        if not all("D3_overlap" in t for t in tables):
            raise ValueError("Incomplete D3 overlap audit across imputations.")
        extra = [t["D3_overlap"] for t in tables]
        exclusive = [e["exclusive"] for e in extra]
        if any(
            e["membership"] != extra[0]["membership"]
            or e["exclusive"]["D3_at_risk"] != exclusive[0]["D3_at_risk"]
            for e in extra
        ):
            raise ValueError("Different D3 membership across imputations.")
        for table, supplement, excl in zip(tables, extra, exclusive, strict=True):
            for field in supplement["all_signed_variables"]:
                for values, absolute in (
                    (supplement["all_signed_variables"][field], table["variables"][field]),
                    (excl["variables"][field], excl["variables"][field]),
                ):
                    for w in ("unweighted", "weighted"):
                        signed = values[w + "_signed_SMD"]
                        if (abs(signed) if signed is not None else None) != absolute[w + "_abs_SMD"]:
                            raise ValueError("Signed and absolute SMD disagree within an imputation.")
        result["D3_overlap"] = {
            "membership": extra[0]["membership"],
            "signed_contrast": "early minus withholding; mean signed SMD across complete imputations",
            "all_signed_variables": combine([e["all_signed_variables"] for e in extra], "signed"),
            "exclusive": {
                "D3_at_risk": exclusive[0]["D3_at_risk"],
                "variables": combine([t["variables"] for t in exclusive], "variables"),
                "site_max_abs_SMD": combine([t["site_max_abs_SMD"] for t in exclusive], "site"),
            },
            "weights_and_SD": "Original D3 arm-specific weights and full reference SD within each imputation.",
        }
    return result
