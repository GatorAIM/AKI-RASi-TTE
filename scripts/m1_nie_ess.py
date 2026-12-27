import numpy as np
from run_ccw_rebuilt_weighted import require

SCOPES = ("pooled", "entry_1", "entry_2")
MIN_CELL = 5  # Internal review only. Not a release rule.


def _ess(w):
    require(w.size > 0 and np.isfinite(w).all() and (w > 0).all())
    scaled = w / w.max()
    return float(scaled.sum() ** 2 / (scaled @ scaled))


def _collapse(ids, w):
    # One person can contribute two entries. Filter trial rows BEFORE clustering.
    return np.bincount(ids, weights=w)


def person_ess(ids, w):
    totals = _collapse(ids, w)
    return _ess(totals[totals > 0])
