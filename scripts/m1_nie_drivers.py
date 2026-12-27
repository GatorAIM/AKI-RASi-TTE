import numpy as np
from scipy.special import expit
from m1_mortality_3843_balance import DOMAINS
from m1_nie_ess import MIN_CELL, _ess
from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_analysis_features import baseline_predictors
from tte_acei_arb.ccw_secondary_imputation import _MORTALITY_BINARY_BASE
from tte_acei_arb.ccw_weight_models import fit_binomial_probability

LABELS = dict(DOMAINS[:38])
CUTS = (0.0, 0.001, 0.01, 0.05, 0.10, 0.50, 0.90, 0.99, 1.0)
FIELDS = ("continued", "discontinued", "continued_at_30", "mass_pct", "square_pct")


def _terms(rows, p):
    """Reconstruct the original fitted logit, grouping all contrasts of a predictor."""
    numeric, categorical = baseline_predictors(rows)
    require(set(numeric + categorical) == set(LABELS) and len(LABELS) == 38)
    model = fit_binomial_probability(
        rows,
        response="response",
        numeric_predictors=numeric,
        categorical_predictors=categorical,
        alpha=0.01,
    )
    enc = model.encoder
    beta = model.coefficients
    require(beta is not None)
    matrix = enc.transform(rows)
    eta = matrix @ beta
    # Relative check even for the smallest probabilities, without an absolute floor.
    require(np.isfinite(eta).all() and np.allclose(expit(eta), p, rtol=1e-8, atol=0))
    cursor = 1
    parts, directions = {}, {}
    for name in numeric + categorical:
        width = int(name in enc.retained_numeric) if name in numeric else len(enc.levels[name]) - 1
        cols = slice(cursor, cursor + width)
        term = matrix[:, cols] @ beta[cols]
        parts[name] = term - term.mean()
        if name in numeric and name not in _MORTALITY_BINARY_BASE and width and beta[cursor] != 0:
            directions[name] = "upper" if beta[cursor] < 0 else "lower"
        cursor += width
    require(
        cursor == len(beta)
        and np.allclose(sum(parts.values()), eta - eta.mean(), atol=1e-10, rtol=1e-10)
    )
    return eta, parts, directions


def _bands(p, dose, retained, w):
    """Merge adjacent bands, protecting both D30 counts and their D1 complements."""
    bins = np.searchsorted(CUTS[1:-1], p, side="right")
    measures = [np.bincount(bins, weights=x, minlength=len(CUTS) - 1) for x in (dose, ~dose, retained)]
    w = w / w.max()
    for z in (w, w**2):
        measures.append(np.bincount(bins[retained], weights=100 * z / z.sum(), minlength=len(CUTS) - 1))
    pending = np.zeros(len(measures))
    groups = {}
    for bound, vals in zip(CUTS[1:], np.array(measures).T, strict=True):
        pending += vals
        cells = (*pending[:3], pending[0] - pending[2])
        if not any(0 < n < MIN_CELL for n in cells):
            groups[bound] = pending
            pending = np.zeros(len(measures))
    if pending.any():
        # Trailing sparse cells must not be recoverable from the full totals.
        while groups:
            _, previous = groups.popitem()
            pending += previous
            if not any(0 < n < MIN_CELL for n in (*pending[:3], pending[0] - pending[2])):
                groups[CUTS[-1]] = pending
                break
        else:
            return None
    return [
        dict(
            upper=bound, **dict(zip(FIELDS, [*map(int, vals[:3]), *map(float, vals[3:])], strict=True))
        )
        for bound, vals in groups.items()
    ]


def diagnose(trials, features, probabilities, weights):
    """One trial per D1 patient. Training uses all known D1 decisions with positive follow-up."""
    n = len(trials)
    p = np.asarray(probabilities)
    require(
        len({t["id"] for t in trials}) == n
        and all(
            t["day"] == 1 and t["action"] in ("dose", "no_dose") and 1 <= t["last"] <= 90
            for t in trials
        )
        and p.shape == (n,)
        and weights.shape == (n, 90)
        and np.isfinite(p).all()
        and ((0 <= p) & (p <= 1)).all()
    )
    dose = np.array([t["action"] == "dose" for t in trials])
    retained = dose & np.array([t["last"] >= 30 for t in trials])
    require(
        retained.sum() >= MIN_CELL
        and (~dose).sum() >= MIN_CELL
        and (p[dose] > 0).all()
        and (p[~dose] < 1).all()
    )
    rows = [dict(features[t["id"]], response=int(t["action"] == "dose")) for t in trials]
    eta, parts, directions = _terms(rows, p)
    w = weights[retained, 29]
    reference = _ess(w)
    require(np.all(w * p[retained] >= 1 - 1e-10))
    # Separate the D1 decision from subsequent risk-set selection.
    # At entry, no information on survival to day 30 is used to choose the tail.
    entry = eta[dose]
    kk = (len(entry) + 99) // 100
    low_entry = dose & (eta <= np.partition(entry, kk - 1)[kk - 1])
    entry_ok = MIN_CELL <= low_entry.sum() <= dose.sum() - MIN_CELL
    entry_gap = float(eta[low_entry].mean() - eta.mean()) if entry_ok else None
    x = eta[retained]
    # Lowest 1% among D30 at-risk continuers (including event day and boundary ties).
    k = (len(x) + 99) // 100
    tail = x <= np.partition(x, k - 1)[k - 1]
    usable = MIN_CELL <= tail.sum() <= len(x) - MIN_CELL
    gap = float(x[tail].mean() - eta.mean()) if usable else None
    # Retain ascertainment and observation factors. Replace just one additive term
    # with its training mean in EVERY D30 continuation logit. No term is dropped
    # from the fitted analysis, and categorical levels are never exported.
    log_other = np.log(w) + np.log(p[retained])

    def perturbed_ess(new_logit):
        log_w = log_other + np.logaddexp(0.0, -new_logit)
        scaled = np.exp(log_w - log_w.max())
        return float(scaled.sum() ** 2 / (scaled @ scaled))

    domains = {}
    for name, term in parts.items():
        z = term[retained]
        ess = perturbed_ess(x - z)
        # For a continuous linear predictor, the bottom centile of its logit
        # term is the upper centile of the input if its coefficient is negative.
        cap = None
        if name in directions:
            cap = perturbed_ess(x + np.maximum(np.quantile(term, 0.01) - z, 0.0)) / reference
        domains[name] = {
            "entry_shift": float(term[low_entry].mean()) if entry_ok else None,
            "tail_shift": float(z[tail].mean()) if usable else None,
            "centered_ess": ess,
            "ess_ratio": ess / reference,
            "low_probability_side": directions.get(name),
            "tail_cap_ess_ratio": cap,
        }
    if entry_ok:
        require(
            np.isclose(sum(v["entry_shift"] for v in domains.values()), entry_gap, rtol=1e-9, atol=1e-9)
        )
    if usable:
        require(np.isclose(sum(v["tail_shift"] for v in domains.values()), gap, rtol=1e-9, atol=1e-9))
    return {
        "bands": _bands(p, dose, retained, w),
        "tail_n": int(tail.sum()) if usable else None,
        "entry_tail_logit_gap": entry_gap,
        "tail_logit_gap": gap,
        "reference_ess": reference,
        "domains": domains,
    }


def _span(xs):
    values = list(xs)
    require(len(values) == 5)
    return None if None in values else [min(values), max(values)]


def _common_bands(draws):
    """Use only boundaries supported in every imputation, merging within each draw first."""
    if any(d["bands"] is None for d in draws):
        return None
    upper = set.intersection(*({b["upper"] for b in d["bands"]} for d in draws))
    require(CUTS[-1] in upper)
    lower, out = 0.0, []
    for high in sorted(upper):
        bins = [[b for b in d["bands"] if lower < b["upper"] <= high] for d in draws]
        out.append(
            {
                "lower": lower,
                "upper": high,
                **{key: _span(sum(b[key] for b in group) for group in bins) for key in FIELDS},
            }
        )
        lower = high
    return out


def summarize(draws):
    """Keep the range across five imputations and domain-level robustness of rankings."""
    require(len(draws) == 5 and all(set(d["domains"]) == set(LABELS) for d in draws))
    stats = {}
    for name in LABELS:
        values = [d["domains"][name] for d in draws]
        stats[name] = {
            key: _span(v[key] for v in values)
            for key in ("entry_shift", "tail_shift", "centered_ess", "ess_ratio", "tail_cap_ess_ratio")
        }
        sides = {v["low_probability_side"] for v in values}
        stats[name]["low_probability_side"] = sides.pop() if len(sides) == 1 else "mixed"
        # Count ties at rank 1 but never identify a winner for no improvement.
        stats[name]["best_ess_draws"] = sum(
            v["ess_ratio"] > 1.000001
            and v["ess_ratio"] == max(t["ess_ratio"] for t in d["domains"].values())
            for d, v in zip(draws, values, strict=True)
        )
        if stats[name]["tail_shift"] is None:
            stats[name]["lowest_shift_draws"] = None
        else:
            stats[name]["lowest_shift_draws"] = sum(
                v["tail_shift"] < -1e-6
                and v["tail_shift"] == min(t["tail_shift"] for t in d["domains"].values())
                for d, v in zip(draws, values, strict=True)
            )
    return {
        "bands": _common_bands(draws),
        "domains": stats,
        "probability_replay": "verified",
        **{
            k: _span(d[k] for d in draws)
            for k in ("reference_ess", "tail_n", "entry_tail_logit_gap", "tail_logit_gap")
        },
    }
