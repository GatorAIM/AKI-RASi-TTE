from collections import Counter
from math import isfinite
import numpy as np
from .ccw_analysis_features import baseline_predictors
from .ccw_m1_features import lag_domain
from .ccw_expanded_cluster import ARMS, arm_influence, pool_cluster
from .ccw_secondary_working import weighted_aalen_johansen
from .ccw_weight_models import fit_binomial_probability, fit_piecewise_censor_survival

ACTION_ARMS = {"dose": ARMS[0], "no_dose": ARMS[1]}
LABELS = {
    ARMS[0]: "continuation",
    ARMS[1]: "discontinuation",
    "risk_difference": "continuation_minus_discontinuation",
}


def _check_trials(trials, features, horizons):
    if (
        not trials
        or not horizons
        or tuple(sorted(set(horizons))) != horizons
        or any(type(h) is not int or not 1 <= h <= 365 for h in horizons)
    ):
        raise ValueError("Invalid sequential trial population or horizons.")
    d1 = {}
    unique = set()
    for t in trials:
        key, day = t["id"], t["day"]
        if (
            type(key) is not int
            or type(day) is not int
            or day not in (1, 2)
            or (key, day) in unique
            or t["action"] not in (*ACTION_ARMS, "unknown")
            or type(t["last"]) is not int
            or type(t["admin"]) is not int
            or not 0 <= t["last"] <= min(t["admin"], max(horizons))
            or t["admin"] < 1
            or (
                t["event"] is not None
                and (type(t["event"]) is not int or not 1 <= t["event"] == t["last"])
            )
        ):
            raise ValueError("Invalid treatment, entry or endpoint chronology.")
        unique.add((key, day))
        if day == 1:
            d1[key] = t
    if set(d1) != set(features):
        raise ValueError("Imputation and original-person rosters differ.")
    for key, day in unique:
        if day == 2 and (key not in d1 or d1[key]["action"] != "dose" or d1[key]["event"] == 1):
            raise ValueError("Ineligible second trial.")


def _binomial(table, response, numeric, categorical):
    rows = [dict(x, response=int(y)) for x, y in zip(table, response, strict=True)]
    model = fit_binomial_probability(
        rows,
        response="response",
        numeric_predictors=numeric,
        categorical_predictors=categorical,
        alpha=0.01,
    )
    return model.predict(rows), model.diagnostics


def _entry_weights(trials, features, numeric, categorical, hmax, *, audit_entry=None):
    """Observation and action at entry, then EHR follow-up up to the previous day."""
    x = [features[t["id"]] for t in trials]
    diagnostics = {}
    positive = [i for i, t in enumerate(trials) if t["last"] > 0]
    if not positive:
        return None, {"reason": "no_positive_followup"}
    known = [i for i in positive if trials[i]["action"] != "unknown"]
    actions = Counter(trials[i]["action"] for i in known)
    if any(actions[a] == 0 for a in ACTION_ARMS):
        return None, {
            "reason": "entry_day_lacks_an_observed_treatment_arm",
            "ascertained_actions": dict(actions),
        }

    p_follow, diagnostics["positive_followup"] = _binomial(
        x, [t["last"] > 0 for t in trials], numeric, categorical
    )
    p_obs, diagnostics["observed_action"] = _binomial(
        [x[i] for i in positive],
        [trials[i]["action"] != "unknown" for i in positive],
        numeric,
        categorical,
    )
    p_dose, diagnostics["continuation"] = _binomial(
        [x[i] for i in known], [trials[i]["action"] == "dose" for i in known], numeric, categorical
    )
    diagnostics["continuation_probability_range_among_assessable"] = [
        float(p_dose.min()),
        float(p_dose.max()),
    ]

    # The primary clinical observation model uses predecision history. Loss
    # at the common administrative end never trains a clinical censoring event.
    exposure = [
        dict(
            x[i],
            duration=trials[i]["last"],
            loss=int(trials[i]["event"] is None and trials[i]["last"] < min(hmax, trials[i]["admin"])),
        )
        for i in positive
    ]
    censor_model = fit_piecewise_censor_survival(
        exposure,
        duration="duration",
        censor_event="loss",
        numeric_predictors=numeric,
        categorical_predictors=categorical,
        alpha=0.01,
    )
    diagnostics["clinical_followup"] = censor_model.diagnostics
    max_used = max(trials[i]["last"] for i in known)
    survival = censor_model.predict_survival([x[i] for i in known], range(max_used))
    p_obs_lookup = dict(zip(positive, p_obs, strict=True))
    weights = np.ones((len(known), hmax))
    for j, i in enumerate(known):
        last = trials[i]["last"]
        p_action = p_dose[j] if trials[i]["action"] == "dose" else 1.0 - p_dose[j]
        denom = p_follow[i] * p_obs_lookup[i] * p_action * survival[j, :last]
        if not np.all((denom > 0) & (denom <= 1) & np.isfinite(denom)):
            raise ValueError("A used observation or treatment probability is outside support.")
        weights[j, :last] = 1.0 / denom
    if audit_entry is not None:
        # Reuse the exact fitted denominators in memory. Each array has its own
        # training population; align to the same known-action trials first.
        audit_entry(
            [trials[i] for i in known],
            p_follow[known],
            np.array([p_obs_lookup[i] for i in known]),
            p_dose,
            survival,
            weights,
        )
    return (known, weights), diagnostics


def _summarize_arm(trials, weights, cluster_indices, n_clusters, horizons):
    events = [t["event"] for t in trials]
    last = [t["last"] for t in trials]
    competing = [None] * len(trials)
    aj = weighted_aalen_johansen(events, competing, last, weights=weights, horizons=horizons)
    points = {h: cell["risk"] for h, cell in aj["risk_by_horizon"].items()}
    endpoints = [
        dict(target=e, competing=None, last=d, start=None) for e, d in zip(events, last, strict=True)
    ]
    individual = arm_influence(endpoints, weights, horizons, points)
    totals = {
        h: None
        if vector is None
        else np.bincount(cluster_indices, weights=vector, minlength=n_clusters)
        for h, vector in individual.items()
    }
    diagnostics = {}
    previous = 0
    event_array = np.asarray([e or 0 for e in events])
    last_array = np.asarray(last)
    for h in horizons:
        event = (event_array > previous) & (event_array <= h)
        at_risk = last_array >= h
        cluster_weights = np.bincount(
            cluster_indices[at_risk], weights=weights[at_risk, h - 1], minlength=n_clusters
        )
        sq = cluster_weights @ cluster_weights
        diagnostics[str(h)] = {
            "at_risk_trials": int(at_risk.sum()),
            "at_risk_people": int(np.count_nonzero(cluster_weights)),
            "trial_weight_ESS": aj["daily_counts"][h - 1]["ESS"],
            "original_person_weight_ESS": float(cluster_weights.sum() ** 2 / sq) if sq > 0 else None,
            "interval_death_trials": int(event.sum()),
            "interval_distinct_people_with_death": len(np.unique(cluster_indices[event])),
        }
        previous = h
    return points, totals, diagnostics


def run_completed(trials, features, horizons=(30, 90), *, audit_entry=None):
    """Fit one imputation. Only model diagnostics and aggregate risk statistics leave this function."""
    horizons = tuple(horizons)
    _check_trials(trials, features, horizons)
    people = sorted(features)
    numeric, categorical = baseline_predictors(features.values())
    lag_num, lag_cat = lag_domain(next(iter(features.values())))
    if "cci_no_age" not in numeric:
        raise ValueError("The expanded-cohort CCI covariates are required.")
    known_trials, weights, model_diagnostics = [], [], {}
    for day in (1, 2):
        entries = [t for t in trials if t["day"] == day]
        if not entries:
            continue
        terms = numeric + (lag_num if day == 2 else ())
        estimated, diagnostic = _entry_weights(
            entries,
            features,
            terms,
            categorical + (lag_cat if day == 2 else ()),
            max(horizons),
            audit_entry=audit_entry,
        )
        model_diagnostics[str(day)] = diagnostic
        if estimated is None:
            return {
                "status": "unsupported",
                "entry_day": day,
                "reason": diagnostic["reason"],
                "model_diagnostics": model_diagnostics,
            }
        indices, matrix = estimated
        known_trials.extend(entries[i] for i in indices)
        weights.append(matrix)
    return summarize_weighted_trials(
        known_trials, np.concatenate(weights, axis=0), people, horizons, model_diagnostics
    )


def summarize_weighted_trials(known_trials, matrix, people, horizons, model_diagnostics):
    """Use the same risk and paired cluster estimator for any aligned, active trial weights."""
    positions = {key: i for i, key in enumerate(people)}
    if len(positions) != len(people) or matrix.shape != (len(known_trials), max(horizons)):
        raise ValueError("Unexpected sequential trial weights or clusters.")
    points, influence, arm_diagnostics = {}, {}, {}
    for action, arm in ACTION_ARMS.items():
        indices = [i for i, t in enumerate(known_trials) if t["action"] == action]
        arm_trials = [known_trials[i] for i in indices]
        cluster_idx = np.asarray([positions[t["id"]] for t in arm_trials], dtype=int)
        points[arm], influence[arm], arm_diagnostics[arm] = _summarize_arm(
            arm_trials, matrix[indices], cluster_idx, len(people), horizons
        )

    cells = {}
    for h in map(str, horizons):
        vectors = {arm: influence[arm][h] for arm in ARMS}
        estimates = {arm: points[arm][h] for arm in ARMS}
        paired = all(vector is not None for vector in vectors.values())
        a, b = ARMS
        vectors["risk_difference"] = vectors[a] - vectors[b] if paired else None
        estimates["risk_difference"] = estimates[a] - estimates[b] if paired else None
        cells[h] = {}
        for metric, vector in vectors.items():
            variance = None
            if vector is not None and len(people) > 1:
                centered = vector - np.mean(vector)
                variance = float(centered @ centered) * len(people) / (len(people) - 1)
                if not isfinite(variance):
                    raise ValueError("Nonfinite original-person cluster variance.")
            cells[h][metric] = {"point": estimates[metric], "variance": variance}
    return {
        "status": "completed",
        "model_diagnostics": model_diagnostics,
        "arm_diagnostics": arm_diagnostics,
        "cluster_summary": {"clusters": len(people), "by_horizon": cells},
    }


def pool_completed(fits, horizons=(30, 90), *, min_ess=100, min_events=10):
    """Rubin pooling and thresholded inference. Assess independent people in each arm."""
    from .ccw_expanded_core_scope import EXPANDED_IMPUTATIONS

    if len(fits) != EXPANDED_IMPUTATIONS:
        raise ValueError("Incomplete imputation fits.")
    if any(f["status"] != "completed" for f in fits):
        return {
            "status": "unsupported",
            "reasons": sorted({f["reason"] for f in fits if f["status"] != "completed"}),
            "comparisons": [],
        }
    pooled = pool_cluster([f["cluster_summary"] for f in fits], horizons, len(fits))
    comparisons = []
    for h in horizons:
        key = str(h)
        arms, reasons = {}, []
        for arm in ARMS:
            values = [f["arm_diagnostics"][arm][key] for f in fits]
            name = LABELS[arm]
            counts = {}
            for k in (
                "at_risk_trials",
                "at_risk_people",
                "interval_death_trials",
                "interval_distinct_people_with_death",
            ):
                counts[k] = values[0][k]
                if any(v[k] != counts[k] for v in values):
                    raise ValueError("Trial membership differs across imputations.")
            for k in ("trial_weight_ESS", "original_person_weight_ESS"):
                xs = [v[k] for v in values]
                counts[k] = None if None in xs else [min(xs), max(xs)]
            arms[name] = counts
            independent_ess = counts["original_person_weight_ESS"]
            if independent_ess is None or independent_ess[0] < min_ess:
                reasons.append(f"{name}: insufficient original-person ESS")
            if counts["interval_distinct_people_with_death"] < min_events:
                reasons.append(f"{name}: insufficient interval deaths")
        if any(cell["interval95"] is None for cell in pooled[key].values()):
            reasons.append("cluster interval unavailable")
        metrics = {}
        for metric, cell in pooled[key].items():
            metrics[LABELS[metric]] = {
                k: cell.get(k) if k == "point" or not reasons else None
                for k in ("point", "interval95", "P_two_sided")
                if k != "P_two_sided" or metric == "risk_difference"
            }
        comparisons.append(
            {
                "horizon_days": h,
                "status": "supported" if not reasons else "insufficient_support",
                "reasons": reasons,
                "arms": arms,
                "metrics": metrics,
            }
        )
    return {"status": "completed", "comparisons": comparisons}
