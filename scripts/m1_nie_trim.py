from math import isclose
import numpy as np
from m1_mortality_3843_fit import DAYS, M
from m1_nie_ess import MIN_CELL, person_ess
from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_d90_riskset_sensitivity import winsorize_risk_days
from tte_acei_arb.ccw_nie_estimator import ACTION_ARMS, LABELS, summarize_weighted_trials

PERIODS = ((1, 30), (31, 90))
CHECKPOINTS = (1, *DAYS)
ARMS = tuple(LABELS[a] for a in ACTION_ARMS.values())


def truncate(trials, original):
    """Pool entry dates on the trial clock. Cap cumulative weights by treatment and day."""
    require(original.shape == (len(trials), 90))
    action = np.asarray([t["action"] for t in trials])
    require(set(action) == set(ACTION_ARMS))
    result = original.copy()
    cuts = {}
    for key, arm in ACTION_ARMS.items():
        mask = action == key
        subset = [
            dict(last=t["last"], target=t["event"], start=None, competing=None)
            for i, t in enumerate(trials)
            if mask[i]
        ]
        active = result[mask]
        checks = winsorize_risk_days(subset, active)
        result[mask] = active
        cuts[LABELS[arm]] = {str(h): checks[h - 1]["cutoffs_p01_p99"] for h in CHECKPOINTS}
    return result, cuts


def _ess_pair(ids, w, v):
    return {"original": person_ess(ids, w), "truncated": person_ess(ids, v)}


def diagnostics(trials, original, truncated, cuts, fit, updated):
    """Check patient ESS on every follow-up day for each cumulative mortality risk."""
    ids = np.unique([t["id"] for t in trials], return_inverse=True)[1].reshape(-1)
    last = np.asarray([t["last"] for t in trials])
    entry = np.asarray([t["day"] for t in trials])
    result = {}
    for action, arm in ACTION_ARMS.items():
        name = LABELS[arm]
        mask = np.array([t["action"] == action for t in trials])
        days, snapshots = [], {}
        for day in range(1, 91):
            at = mask & (last >= day)
            who, w, v = ids[at], original[at, day - 1], truncated[at, day - 1]
            require(who.size >= MIN_CELL)
            values = _ess_pair(who, w, v)
            days.append(values)
            if day not in CHECKPOINTS:
                continue
            key = str(day)
            low, high = cuts[name][key]
            require(np.array_equal(v, np.clip(w, low, high)))
            summary = {"pooled": values, "p01": low, "p99": high}
            for i in (1, 2):
                keep = entry[at] == i
                summary[f"entry_{i}"] = (
                    _ess_pair(who[keep], w[keep], v[keep]) if keep.sum() >= MIN_CELL else None
                )
            if day in DAYS:
                for obj, variant in ((fit, "original"), (updated, "truncated")):
                    diag = obj["arm_diagnostics"][arm][key]
                    require(
                        diag["at_risk_trials"] == len(who)
                        and diag["at_risk_people"] == len(np.unique(who))
                        and isclose(diag["original_person_weight_ESS"], values[variant], rel_tol=1e-9)
                    )
            snapshots[key] = summary
        periods = {}
        for start, end in PERIODS:
            interval = {}
            for variant in ("original", "truncated"):
                path = [d[variant] for d in days[start - 1 : end]]
                interval[variant] = {"minimum": min(path), "days_below_100": sum(x < 100 for x in path)}
            periods[f"{start}-{end}"] = interval
        result[name] = {"horizons": snapshots, "periods": periods}
    return result


class PairedAudit:
    """Consume one imputed AKI cohort in memory. Retain only aggregate summaries."""

    def __init__(self):
        self._entries = []
        self.fits = []
        self.support = []
        self.balance = []
        self.drivers = []

    def entry(self, trials, follow, observed, dose, survival, weights):
        require(
            trials
            and len(self._entries) < 2
            and weights.shape == (len(trials), 90)
            and all(t["day"] == len(self._entries) + 1 and 0 < t["last"] <= 90 for t in trials)
        )
        given = np.array([t["action"] == "dose" for t in trials])
        p = follow * observed * np.where(given, dose, 1.0 - dose)
        require(np.isfinite(p).all() and (p > 0).all() and (p <= 1).all())
        last = np.asarray([t["last"] for t in trials])
        for j in range(90):
            active = last > j
            if active.any():
                require(
                    np.allclose(
                        weights[active, j] * p[active] * survival[active, j],
                        1.0,
                        atol=1e-12,
                        rtol=1e-12,
                    )
                )
        self._entries.append((trials, dose, weights))

    def finish_draw(self, fit, *, features):
        import m1_nie_drivers as drivers
        import m1_nie_trim_balance as balance

        require(len(self._entries) == 2 and fit["status"] == "completed" and len(self.fits) < M)
        (first, dose, w1), (second, _, w2) = self._entries
        self._entries.clear()
        trials = first + second
        require(len({(t["id"], t["day"]) for t in trials}) == len(trials))
        self.drivers.append(drivers.diagnose(first, features, dose, w1))
        original = np.vstack((w1, w2))
        capped, cuts = truncate(trials, original)
        updated = summarize_weighted_trials(trials, capped, sorted(features), DAYS, {})
        self.fits.append(updated)
        self.support.append(diagnostics(trials, original, capped, cuts, fit, updated))
        # The D1 driver diagnostic must use exactly the same risk set as the estimator.
        ref = self.support[-1]["continuation"]["horizons"]["30"]["entry_1"]["original"]
        require(isclose(self.drivers[-1]["reference_ess"], ref, rel_tol=1e-9))
        self.balance.append(balance.diagnose(trials, features, original, capped))
