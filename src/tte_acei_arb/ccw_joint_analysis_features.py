from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
import math
from . import ccw_m1_features as m1
from .ccw_analysis_features import _flatten, _nelson_aalen, baseline_predictors
from .medication_audit import AuditInputError

_ERROR = "Joint analysis feature assembly failed; no patient values logged."


def _require(condition):
    if not condition:
        raise AuditInputError(_ERROR)


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _same(value, original):
    return type(value) is type(original) and value == original


def _prepare(rows):
    source = list(rows)
    ids = [row["person_trial_id"] for row in source]
    _require(
        all(type(key) is int and key > 0 for key in ids)
        and len(set(ids)) == len(ids)
        and all(
            type(row["quarantined"]) is bool
            and type(row["zero_followup_at_D1_start"]) is bool
            and type(row["risk_set_memberships"]["actual_D2_decision_candidate"]) is bool
            for row in source
        )
    )
    eligible = [row for row in source if not row["quarantined"]]
    hazard = _nelson_aalen(eligible)
    flat, auxiliaries, masks = {}, {}, Counter()
    for row in eligible:
        key = row["person_trial_id"]
        flat[key], auxiliaries[key], masked = _flatten(row, hazard[key])
        masks.update(masked)
    _, categorical = baseline_predictors(flat.values())
    levels = {name: sorted({item[name] for item in flat.values()}) for name in categorical}
    return source, eligible, flat, auxiliaries, masks, levels


def _validate_flat_draws(completed_draws, eligible, flat):
    draws = list(completed_draws)
    _require(bool(draws))
    required = {
        row["person_trial_id"]
        for row in eligible
        if row["risk_set_memberships"]["actual_D2_decision_candidate"]
    }
    numeric, categorical = baseline_predictors(flat.values())
    feature = next(iter(flat.values()), {})
    lag_num, lag_cat = m1.lag_domain(feature)
    use_m1 = m1.has_m1(feature)
    lag_terms = set(lag_num + lag_cat)
    targets = set(m1.imputation_targets(feature, True))
    schema = set(numeric + categorical + lag_num + lag_cat)
    for draw in draws:
        _require(
            isinstance(draw, Mapping)
            and set(draw) == set(flat)
            and all(type(key) is int for key in draw)
        )
        for key, values in draw.items():
            _require(isinstance(values, Mapping) and set(values) == schema)
            if use_m1:
                m1.validate_pairs(values)
            for name, original in flat[key].items():
                if original is None:
                    if name in lag_terms and key not in required:
                        _require(values[name] is None)
                    else:
                        _require(name in targets and _positive(values[name]))
                else:
                    _require(_same(values[name], original))
    return deepcopy(draws)
