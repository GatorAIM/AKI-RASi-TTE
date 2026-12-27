from m1_3843_groups import impute_checked
from m1_mortality_3843_fit import C0, D2, DAYS, M, complete
from run_ccw_rebuilt_weighted import require
from tte_acei_arb import ccw_m1_features as m1
from tte_acei_arb.ccw_analysis_features import baseline_predictors
from tte_acei_arb.ccw_nie_estimator import pool_completed, run_completed
from tte_acei_arb.ccw_nie_imputation import _histories
from tte_acei_arb.ccw_nie_trials import build_trials
from tte_acei_arb.ccw_rebuilt_fits import MODEL_SPEC, OBSERVATION
from tte_acei_arb.ccw_secondary_imputation import _MORTALITY_BINARY_BASE


def _inputs(rows, evidence, reentries):
    """Build fresh original-person groups with the daily trial observation clock."""
    action = {"dose": True, "no_dose": False, "unknown": None}
    daily = {key: {i: action[a] for i, a in days.items()} for key, days in evidence.items()}
    _, flat, aux = _histories(rows, daily, reentries)
    for row in flat.values():
        del row["sbp_min_d1"]
        row[m1.MORTALITY_3843] = True
    first = next(iter(flat.values()))
    numeric, categories = baseline_predictors(flat.values())
    d1 = numeric + categories
    lag_numeric, lag_categories = m1.lag_domain(first)
    d2 = d1 + lag_numeric + lag_categories
    require(
        len(set(d1)) == len(d1) == 38
        and len(set(d2)) == len(d2) == 43
        and set(d2) - set(d1) == {"sbp1", "k1", "scr1", "iv_pressor_d1", "other_oral_med_d1"}
        and all(set(r) == {*d2, m1.MORTALITY_3843} for r in flat.values())
    )
    fixed = tuple(n for n in numeric if n not in m1.imputation_targets(first, False))
    contrasts = [
        (f"mi_cat_{i}", n, v)
        for i, (n, v) in enumerate(
            (n, v) for n in categories if n != "site" for v in sorted({f[n] for f in flat.values()})[1:]
        )
    ]
    groups = {}
    for name, keys in ((D2, reentries), (C0, set(flat) - reentries)):
        lag = name == D2
        targets = m1.imputation_targets(first, lag)
        encoded = contrasts + (m1.lag_mi_contrasts(flat, keys) if lag else [])
        # Preserve the existing daily-trial MI auxiliaries. In particular, D2
        # follow-up can include AKI day 91, whereas D1 follow-up ends by day 90.
        auxiliary = ("aux_death", "aux_followup", "aux_D1_dose", "aux_D1_assessable")
        if lag:
            auxiliary += ("aux_D2_dose", "aux_D2_assessable")
        auxiliary += ("aux_death_hazard",)
        predictors = (*fixed, *(col for col, _, _ in encoded), *auxiliary)
        binary = {n: n for n in fixed if n in _MORTALITY_BINARY_BASE}
        binary.update({col: n for col, n, _ in encoded})
        binary.update({n: n for n in auxiliary if n not in ("aux_followup", "aux_death_hazard")})
        require(
            set(predictors) - set(binary)
            == {
                "age",
                "egfr",
                "days_before_aki",
                "cci_no_age",
                "days_since_rasi_evidence",
                "aux_followup",
                "aux_death_hazard",
            }
        )
        inputs = []
        for key in sorted(keys):
            features = flat[key]
            require(set(aux[key]) == set(auxiliary))
            inputs.append(
                {
                    "person_trial_id": key,
                    "site": features["site"],
                    **{n: features[n] for n in (*fixed, *targets)},
                    **{col: int(features[n] == v) for col, n, v in encoded},
                    **aux[key],
                }
            )
        groups[name] = {
            "group_name": name,
            "inputs": inputs,
            "targets": targets,
            "predictors": predictors,
            "aliases": {n: n for n in predictors},
            "binary_domains": binary,
            "d1_domains": d1,
            "d2_domains": d2,
        }
    return flat, groups


def fit(rows, evidence, *, audit=None):
    """Return only aggregate D30/D90 comparisons, support and imputation diagnostics."""
    m1.assert_m1_rows(rows)
    require(
        len({r["patient_id"] for r in rows}) == len(rows)
        and all(
            r["mortality_observation_method"] == OBSERVATION
            and r["administrative_end_inclusive"] == MODEL_SPEC["administrative_end_inclusive"]
            for r in rows
        )
    )
    trials, reentries, flow = build_trials(rows, evidence)
    flat, groups = _inputs(rows, evidence, reentries)
    draws, checks = {}, {}
    for name, label in ((D2, "D2_eligible"), (C0, "D1_only")):
        draws[name], check = impute_checked(groups[name])
        checks[label] = check
    passed = all(v["status"] == "completed" and v["strict_target_met"] is True for v in checks.values())
    result = {
        "flow": flow,
        "patient_values_published": False,
        "imputation_diagnostics": {
            "strict_target_met": passed,
            "group_diagnostics": checks,
            "patient_values_published": False,
        },
        "D1_covariates": 38,
        "D2_covariates": 43,
        "D0_minimum_method": "conditional_donor",
        "D1_mean_SBP_intercept": "common_across_all_sites",
        "horizons_from_each_entry": list(DAYS),
        "ccw_imputation_draws_reused": False,
    }
    if not passed:
        return {
            **result,
            "status": "needs_review",
            "comparisons": [],
            "reasons": [
                f"{label}: {v['status']}"
                for label, v in checks.items()
                if v["status"] != "completed" or v["strict_target_met"] is not True
            ],
        }
    fits = []
    for i in range(M):
        features = complete(flat, groups, draws, i)
        fitted = run_completed(
            trials, features, horizons=DAYS, audit_entry=None if audit is None else audit.entry
        )
        if audit is not None:
            audit.finish_draw(fitted, features=features)
        diagnostics = fitted["model_diagnostics"]
        if fitted["status"] == "completed":
            require(
                fitted["cluster_summary"]["clusters"] == len(rows)
                and set(diagnostics) == ({"1", "2"} if reentries else {"1"})
            )
            for day, components in diagnostics.items():
                require(
                    set(components)
                    == {
                        "positive_followup",
                        "observed_action",
                        "continuation",
                        "clinical_followup",
                        "continuation_probability_range_among_assessable",
                    }
                )
                for key in (
                    "positive_followup",
                    "observed_action",
                    "continuation",
                    "clinical_followup",
                ):
                    model = components[key]
                    require(
                        model["numeric_predictors"] + model["categorical_predictors"]
                        == (38 if day == "1" else 43)
                    )
        fits.append(fitted)
    return {
        **result,
        **pool_completed(fits, horizons=DAYS),
        "weight_model_diagnostics": [f["model_diagnostics"] for f in fits],
    }
