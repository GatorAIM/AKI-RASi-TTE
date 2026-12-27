from math import isfinite
from statistics import fmean
import numpy as np
from m1_mortality_3843_balance import DOMAINS
from m1_nie_ess import MIN_CELL, SCOPES
from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_analysis_features import baseline_predictors
from tte_acei_arb.ccw_expanded_core_scope import EXPANDED_IMPUTATIONS
from tte_acei_arb.ccw_m1_features import lag_domain
from tte_acei_arb.ccw_secondary_imputation import _MORTALITY_BINARY_BASE

DAYS = (1, 30, 90)
METHODS = ("unweighted", "original", "truncated")
LABELS = dict(DOMAINS, entry_day="Day of trial entry")
BASE = tuple(LABELS)[:38]
DOMAINS_BY_SCOPE = {
    "pooled": (*BASE, "entry_day"),
    "entry_1": BASE,
    "entry_2": tuple(key for key, _ in DOMAINS),
}


def _small(ids, mask):
    # A person contributes at most two entries. Check unique people only
    # where row counts alone cannot establish adequate support.
    n = int(mask.sum())
    return 0 < n < 2 * MIN_CELL - 1 and np.unique(ids[mask]).size < MIN_CELL


def _columns(key, rows, entries, categorical):
    """Keep a stable indicator order across MI. Never emit a category label."""
    if key == "entry_day":
        yield (entries == 2).astype(float), True
    elif key in categorical:
        values = [r[key] for r in rows]
        require(None not in values)
        for value in sorted(set(values)):
            yield np.array([x == value for x in values], float), True
    else:
        vector = np.array([r[key] for r in rows], float)
        require(np.isfinite(vector).all())
        binary = key in _MORTALITY_BINARY_BASE
        if binary:
            require(np.isin(vector, (0, 1)).all())
        if key == "cci_no_age":
            vector[np.array([r["cci_unassessable"] for r in rows], bool)] = np.nan
        yield vector, binary


def _column_smd(ids, arms, w, vector, binary):
    available = np.isfinite(vector)
    a, b = (arm & available for arm in arms)
    if not (a.any() and b.any()):
        return "empty", None
    for arm, selected in zip(arms, (a, b), strict=True):
        if (
            _small(ids, selected)
            or _small(ids, arm & ~available)
            or binary
            and any(_small(ids, selected & (vector == v)) for v in (0, 1))
        ):
            return "suppressed", None
    reference = vector[available]
    if reference.min() == reference.max():
        return "constant", None
    sd = reference.std()
    require(isfinite(sd) and sd > 0)
    result = []
    for wt in (None, *w):
        x, y = (np.average(vector[m], weights=None if wt is None else wt[m]) for m in (a, b))
        result.append(float(abs(x - y) / sd))
    require(all(isfinite(v) for v in result))
    return "available", result


def _panel(scope, day, trials, rows, original, truncated, categorical):
    entries = np.asarray([t["day"] for t in trials])
    use = (
        np.ones(len(entries), bool)
        if scope == "pooled"
        else entries == {"entry_1": 1, "entry_2": 2}[scope]
    )
    ids = np.asarray([t["id"] for t in trials])[use]
    selected = [row for row, keep in zip(rows, use, strict=True) if keep]
    risk = np.asarray([t["last"] >= day for t in trials])[use]
    took = np.asarray([t["action"] == "dose" for t in trials])[use]
    w = [matrix[use, day - 1] for matrix in (original, truncated)]
    require(all((x[risk] > 0).all() and np.isfinite(x[risk]).all() for x in w))
    arms = (risk & took, risk & ~took)
    panel = {}
    for key in DOMAINS_BY_SCOPE[scope]:
        results = [
            _column_smd(ids, arms, w, col, binary)
            for col, binary in _columns(key, selected, entries[use], categorical)
        ]
        valid = [v for _, v in results if v is not None]
        if not valid:
            status = "suppressed" if any(s == "suppressed" for s, _ in results) else results[0][0]
        else:
            status = "partial" if len(valid) != len(results) else "available"
            if key == "site":
                valid = [[max(v) for v in zip(*valid, strict=True)]]
        panel[key] = (status, valid)
    return panel


def diagnose(trials, features, original, truncated):
    """Aggregate one imputation on identical trial rows at each risk-set time."""
    require(len(trials) > 0 and original.shape == truncated.shape == (len(trials), 90))
    require(
        all(t["action"] in ("dose", "no_dose") and 1 <= t["last"] <= 90 for t in trials)
        and {t["day"] for t in trials} == {1, 2}
        and len({(t["id"], t["day"]) for t in trials}) == len(trials)
    )
    rows = [features[t["id"]] for t in trials]
    numeric, categorical = baseline_predictors(rows)
    lag, extra = lag_domain(rows[0])
    require(
        set(numeric + categorical) == set(BASE)
        and set(lag + extra) == set(DOMAINS_BY_SCOPE["entry_2"]) - set(BASE)
    )
    return {
        scope: {
            str(day): _panel(scope, day, trials, rows, original, truncated, categorical + extra)
            for day in DAYS
        }
        for scope in SCOPES
    }


def _pooled_row(key, cells):
    statuses, draws = zip(*cells, strict=True)
    status = statuses[0] if len(set(statuses)) == 1 else "incomplete_MI"
    result = {"key": key, "label": LABELS[key], "status": status, **dict.fromkeys(METHODS)}
    if status in ("available", "partial"):
        # Category order does not change across imputations. Site maxima
        # have already been taken within each imputation, as in M1.
        require(all(draws))
        for j, method in enumerate(METHODS):
            value = max(fmean(c[j] for c in indicator) for indicator in zip(*draws, strict=True))
            require(isfinite(value) and value >= 0)
            result[method] = value
    return result


def summarize(draws):
    """Five-imputation domain SMDs, without records, site names or category labels."""
    require(len(draws) == EXPANDED_IMPUTATIONS == 5)
    panels = []
    for scope in SCOPES:
        for day in DAYS:
            cells = [draw[scope][str(day)] for draw in draws]
            keys = DOMAINS_BY_SCOPE[scope]
            require(all(set(c) == set(keys) for c in cells))
            rows = [_pooled_row(k, [c[k] for c in cells]) for k in keys]
            shown = [r for r in rows if r["truncated"] is not None]
            panels.append(
                {
                    "scope": scope,
                    "day": day,
                    "domains": len(keys),
                    "assessable": len(shown),
                    "partial": sum(r["status"] == "partial" for r in rows),
                    "above_0_10": {m: sum(r[m] > 0.10 for r in shown) for m in METHODS},
                    "max_abs_SMD": {m: max((r[m] for r in shown), default=None) for m in METHODS},
                    "rows": rows,
                }
            )
    return {
        "patient_values_published": False,
        "imputed_datasets": len(draws),
        "panels": panels,
        "reference": "Unweighted population SD at entry within each scope, among known-action trials "
        "with positive observation. Charlson scores use assessable records.",
        "timing": "Trial day 1 is entry. D30 and D90 are descriptive comparisons among remaining "
        "at-risk entries, including same-day deaths. Pooled entries may repeat people.",
        "summary": "Mean absolute SMD across imputations. Categorical domains use the largest "
        "indicator mean. Site uses mean within-imputation maxima. Partial domains omit "
        "indicators with small cells or complements. Their maxima are lower bounds.",
    }
