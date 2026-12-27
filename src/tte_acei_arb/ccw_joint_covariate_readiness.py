from collections.abc import Mapping
import math
from .ccw_medication_covariates import _PERIODS, _class
from .medication_audit import AuditInputError

_NUMERIC_LATEST = {"concordant_value", "recorded_clock_latest"}
_NUMERIC_STATUS = _NUMERIC_LATEST | {
    "no_usable_measurement",
    "record_or_link_incomplete",
    "within_day_order_unresolved",
    "latest_clock_tied_with_different_values",
}
_NUMERIC_FLAGS = {
    "conflicting_record_id",
    "missing_record_id",
    "link_or_event_date_unresolved",
    "extreme_positive_value_retained",
    "future_calendar_date_observed",
}
_DAY_FLAGS = {"conflicting_record_id", "missing_record_id", "link_or_event_date_unresolved"}
_MEDICATION_STATUS = {
    "not_in_index_stay",
    "recorded_target",
    "recorded_target_with_uncertainty",
    "no_qualifying_record_unassessable",
    "no_qualifying_record_with_AMED_witness",
    "no_qualifying_record_no_AMED_witness",
}
_CLASSES = {"ACEI", "ARB", "ARNI"}
_NUMERIC_ROSTER_FIELDS = (
    "patient",
    "person_trial_id",
    "source",
    "encounter",
    "admission_day",
    "discharge_day",
    "AKI_day",
)


def _require(condition, message):
    if not condition:
        raise AuditInputError(message)


def _count(value):
    return type(value) is int and value >= 0


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _labels(values, allowed=None):
    return (
        isinstance(values, list)
        and all(isinstance(x, str) for x in values)
        and len(values) == len(set(values))
        and (allowed is None or set(values) <= allowed)
    )


def _numeric_cache(cache, cohort, scope):
    """Reconcile exact identities privately; return no identifiers in errors."""
    _require(cache.get("scope") == scope, "A numeric cache measurement scope is incompatible.")
    expected = {
        stay[0]: dict(zip(_NUMERIC_ROSTER_FIELDS, (patient, *stay[:6]), strict=True))
        for patient, stay in cohort.items()
    }
    roster = cache.get("roster")
    _require(
        isinstance(roster, list) and len(roster) == len(expected),
        "A numeric cache roster does not match the saved cohort.",
    )
    seen = set()
    for row in roster:
        _require(
            isinstance(row, Mapping) and type(row.get("person_trial_id")) is int,
            "A numeric cache roster entry is invalid.",
        )
        key = row["person_trial_id"]
        _require(
            key in expected
            and key not in seen
            and all(
                type(row.get(field)) is int for field in ("admission_day", "discharge_day", "AKI_day")
            )
            and {field: row.get(field) for field in _NUMERIC_ROSTER_FIELDS} == expected[key],
            "A numeric cache roster identity or index boundary differs from the saved cohort.",
        )
        seen.add(key)
    raw = cache.get("features_by_person_trial")
    _require(
        isinstance(raw, Mapping) and set(raw) == {str(key) for key in expected},
        "A numeric feature cache has missing or additional person-trials.",
    )
    result = {}
    for key in expected:
        row = raw[str(key)]
        _require(
            isinstance(row, Mapping)
            and _labels(row.get("flags"), _NUMERIC_FLAGS)
            and isinstance(row.get("days"), Mapping)
            and set(row["days"]) == {"D0", "D1"},
            "A numeric cache has invalid feature or flag fields.",
        )
        result[key] = {}
        for day in ("D0", "D1"):
            item = row["days"][day]
            _require(isinstance(item, Mapping), "A numeric day feature is invalid.")
            n, status = item.get("validated_measurement_facts"), item.get("latest_status")
            flags = item.get("flags")
            _require(
                _count(n) and status in _NUMERIC_STATUS and _labels(flags, _DAY_FLAGS),
                "A numeric day count, status or uncertainty flag is invalid.",
            )
            values = [item.get(feature) for feature in ("minimum", "mean", "maximum")]
            _require(
                (n == 0 and values == [None, None, None])
                or (n > 0 and all(_finite(x) for x in values) and values[0] <= values[1] <= values[2]),
                "A numeric day summary does not reconcile to its measurement count.",
            )
            latest = item.get("latest")
            _require(
                (latest is not None) == (status in _NUMERIC_LATEST),
                "A numeric latest value does not reconcile to its recorded status.",
            )
            if latest is not None:
                _require(
                    n > 0 and _finite(latest) and values[0] <= latest <= values[2] and not flags,
                    "A numeric latest value is inconsistent with its retained measurements.",
                )
            _require(
                (status == "record_or_link_incomplete") == bool(flags),
                "A numeric uncertainty status does not reconcile to its flags.",
            )
            _require(
                status != "no_usable_measurement" or n == 0,
                "A numeric absence status contradicts its retained measurements.",
            )
            _require(
                status not in {"within_day_order_unresolved", "latest_clock_tied_with_different_values"}
                or n > 0,
                "A numeric ordering-uncertainty status has no retained measurement.",
            )
            result[key][day] = {
                "any_measurement": n > 0,
                "latest_available": latest is not None,
                "latest_status": status,
                "uncertainty_flags_present": bool(flags),
            }
    return result


def _medication_cache(cache, cohort):
    raw = cache.get("features_by_stay")
    expected = {str(stay[0]): (patient, stay) for patient, stay in cohort.items()}
    _require(
        isinstance(raw, Mapping) and set(raw) == set(expected),
        "The medication feature cache has missing or additional person-trials.",
    )
    result = {}
    for key, (patient, stay) in expected.items():
        row = raw[key]
        _require(
            isinstance(row, Mapping)
            and row.get("patient_id") == patient
            and isinstance(row.get("features"), Mapping)
            and set(row["features"]) == set(_PERIODS),
            "The medication cache patient identity or period roster does not reconcile.",
        )
        result[int(key)] = {}
        for period, item in row["features"].items():
            _require(
                isinstance(item, Mapping) and item.get("status") in _MEDICATION_STATUS,
                "A medication recorded-state category is invalid.",
            )
            status = item["status"]
            n, days, witnesses = (
                item.get(name)
                for name in (
                    "recorded_target_administration_count",
                    "recorded_target_days",
                    "any_AMED_witness_days",
                )
            )
            classes, ingredients, flags = (
                item.get(name) for name in ("recorded_classes", "recorded_ingredients", "flags")
            )
            _require(
                all(_count(x) for x in (n, days, witnesses))
                and days <= n
                and _labels(classes, _CLASSES)
                and _labels(ingredients)
                and _labels(flags),
                "A medication count, class or flag field is invalid.",
            )
            mapped = {_class(ingredient) for ingredient in ingredients}
            _require(
                None not in mapped
                and set(classes) == mapped
                and (n > 0) == bool(classes)
                and (n > 0) == (days > 0)
                and days <= witnesses,
                "A medication recorded class does not reconcile to its retained administrations.",
            )
            if status in {"recorded_target", "recorded_target_with_uncertainty"}:
                _require(
                    n > 0 and bool(flags) == (status == "recorded_target_with_uncertainty"),
                    "A medication target status does not reconcile to its counts or flags.",
                )
            else:
                _require(n == 0, "A medication absence category contradicts its recorded target count.")
                if status == "no_qualifying_record_unassessable":
                    _require(
                        bool(flags), "An unassessable medication category has no uncertainty flag."
                    )
                elif status != "not_in_index_stay":
                    _require(
                        not flags
                        and (witnesses > 0) == (status == "no_qualifying_record_with_AMED_witness"),
                        "A medication observation category does not reconcile to its witness count.",
                    )
            applicable = period != "Dminus1" or stay[5] - 1 >= stay[3]
            _require(
                (status == "not_in_index_stay") == (not applicable),
                "A medication period applicability category does not reconcile to the index dates.",
            )
            result[int(key)][period] = {
                "recorded_status": status,
                "recorded_classes": classes,
                "uncertainty_flags_present": bool(flags),
            }
    return result
