from dataclasses import asdict
from datetime import date
import numpy as np
from .ccw_rebuilt_calendar import ADMINISTRATIVE_END, followup_days
from .ccw_exposure import CENSORED, COMPATIBLE, DEATH, EARLY_RASI, UNKNOWN, WITHHOLD_RASI
from .medication_audit import AuditInputError

_ARMS = (EARLY_RASI, WITHHOLD_RASI)
_POSITIVE = "qualifying_D1_record_present"
_NEGATIVE = "assessable_no_qualifying_D1_record"


def _require(condition, message="Mortality working inputs are invalid; no values logged."):
    if not condition:
        raise AuditInputError(message)


def _states(rows):
    states = {}
    for row in rows:
        key = row["person_trial_id"]
        _require(type(key) is int and key > 0 and key not in states)
        person = row["person_observation_by_horizon"]["365"]
        exact = person["source_resolved_exact_death_day_after_AKI"]
        _require(exact is None or type(exact) is int and exact >= 1)
        quarantine = bool(row["quarantined"])
        end = person["observation_end_day_after_AKI"]
        _require(quarantine or type(end) is int and 0 <= end <= 365)
        rebuilt = "administrative_end_inclusive" in row
        end_reason = None
        if rebuilt:
            _require(
                row["administrative_end_inclusive"] == ADMINISTRATIVE_END.isoformat()
                and row["mortality_observation_method"]
                in (
                    "registry_verified",
                    "symmetric_EHR_k30_verified",
                    "symmetric_EHR_k30_investigator_end",
                )
            )
            d0 = row["index_roster"]["AKI_day"]
            ceiling = followup_days(d0, 365)
            end_date = row["mortality_coverage_end_ordinal"]
            method = row["mortality_observation_method"]
            _require(
                type(end_date) is int
                and d0 < end_date <= date.max.toordinal()
                and (
                    method != "symmetric_EHR_k30_investigator_end"
                    or end_date == ADMINISTRATIVE_END.toordinal()
                )
            )
            limit = min(ceiling, end_date - d0)
            end_reason = person["observation_end_reason"]
            _require(
                ceiling > 0
                and type(end) is int
                and 0 <= end <= limit
                and (exact is None or exact == end)
                and person["exact_death_event"] is (exact is not None)
                and end_reason
                in {"loss", "horizon_end", "coverage_end", "administrative_calendar_end", "event"}
                and (end_reason == "event") == (exact is not None)
                and (end_reason != "administrative_calendar_end" or end == ceiling < 365)
                and (end_reason != "horizon_end" or end == 365)
                and (end_reason != "coverage_end" or end == end_date - d0 < ceiling)
                and (end_reason != "loss" or method != "registry_verified" and end < limit)
            )
        old, policy = row["original_source_pair"], row["new_policy_pair"]
        for arm in _ARMS:
            _require(
                old[arm]["grace_disposition"] in (CENSORED, COMPATIBLE, DEATH, UNKNOWN)
                and policy[arm]["grace_disposition"] in (CENSORED, COMPATIBLE, DEATH, UNKNOWN)
            )
        hold = old[WITHHOLD_RASI]
        terminal = (
            hold["stop_or_grace_end_day_after_AKI"] if hold["grace_disposition"] == DEATH else None
        )
        if rebuilt and terminal is not None and terminal != exact:
            # The source pair may retain a known death outside this observation stream.
            _require(terminal in (1, 2) and terminal > end and exact is None)
            terminal = None
        _require(terminal is None or terminal in (1, 2) and terminal == exact)
        hold_unknown = hold["grace_disposition"] == UNKNOWN
        unknown_day = hold["stop_or_grace_end_day_after_AKI"] if hold_unknown else None
        if hold_unknown:
            _require(unknown_day in (None, 1, 2))
        a1 = row["source_A1_recorded_state"]
        O1 = a1 in (_POSITIVE, _NEGATIVE)
        # A terminal source DEATH establishes absence through death, while the
        # original full-calendar-day A1 label can legitimately remain unknown.
        H1 = terminal == 1 or O1 and not (hold_unknown and unknown_day in (None, 1))
        actual2 = row["risk_set_memberships"]["actual_D2_decision_candidate"]
        _require(type(actual2) is bool)
        H2 = actual2 and (
            terminal == 2
            or hold["grace_disposition"] in (COMPATIBLE, CENSORED)
            and not (
                hold["grace_disposition"] == CENSORED and hold["stop_or_grace_end_day_after_AKI"] == 1
            )
        )
        early = policy[EARLY_RASI]
        live1 = early["stop_reason"] == "hospital_opportunity_D1_live_discharge_no_D2_requirement"
        early2 = (
            actual2
            and row["O2_history_observed_when_required"] is True
            and early["grace_disposition"] != UNKNOWN
        )
        dose2 = old[EARLY_RASI]["first_qualifying_dose_day_after_AKI"] == 2
        positive_followup = not quarantine and end > 0
        states[key] = {
            "row": row,
            "person": person,
            "end": 0 if quarantine else end,
            "end_reason": end_reason,
            "event": exact if not quarantine and exact is not None and exact <= 365 else None,
            "quarantine": quarantine,
            "positive_followup": positive_followup,
            "exact": exact,
            "H1": bool(H1),
            "H2": bool(H2),
            "O1": O1,
            "actual2": actual2,
            "A1": a1,
            "A2": dose2,
            "E2": bool(early2),
            "live1": live1,
            "hold_unknown_day": unknown_day,
            "hold_terminal": terminal,
            "reached_D2": positive_followup and end >= 2,
            "reached_D3": positive_followup and end >= 3,
            "early_disposition": early["grace_disposition"],
            "hold_disposition": hold["grace_disposition"],
            "hold_stop": hold["stop_or_grace_end_day_after_AKI"],
        }
    _require(
        len(
            {
                (
                    state["row"].get("administrative_end_inclusive"),
                    state["row"].get("mortality_observation_method"),
                )
                for state in states.values()
            }
        )
        <= 1
    )
    return states


def _private_model(model):
    item = {
        "encoder": asdict(model.encoder),
        "coefficients": None if model.coefficients is None else model.coefficients.tolist(),
    }
    for name in ("constant", "kind", "supported_bins"):
        if hasattr(model, name):
            item[name] = getattr(model, name)
    return item


def _balance_against_population(table, encoder, probabilities):
    """Selection balance in its actual model population, never across clones.

    Dummy-column differences are grouped by their original variable; raw
    categorical levels stay in the private encoder, not this diagnostic.
    """
    matrix = encoder.transform(table)
    probabilities = np.asarray(probabilities, dtype=float)
    selected = np.asarray([row["response"] == 1 for row in table])
    _require(
        probabilities.shape == (len(table),)
        and np.isfinite(probabilities).all()
        and (probabilities > 0).all()
        and (probabilities <= 1).all()
        and selected.any()
    )
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        weights = 1 / probabilities[selected]
    _require(np.isfinite(weights).all() and (weights > 0).all())
    scaled = weights / weights.max()
    reference_mean, reference_sd = matrix.mean(axis=0), matrix.std(axis=0, ddof=0)
    before_mean = matrix[selected].mean(axis=0)
    after_mean = np.average(matrix[selected], axis=0, weights=scaled)
    before = np.divide(
        np.abs(before_mean - reference_mean),
        reference_sd,
        out=np.zeros_like(reference_mean),
        where=reference_sd > 0,
    )
    after = np.divide(
        np.abs(after_mean - reference_mean),
        reference_sd,
        out=np.zeros_like(reference_mean),
        where=reference_sd > 0,
    )
    _require(np.isfinite(before).all() and np.isfinite(after).all())
    groups, column = {}, 1
    for name in encoder.numeric:
        groups[name] = [column] if name in encoder.retained_numeric else []
        column += name in encoder.retained_numeric
    for name in encoder.categorical:
        width = len(encoder.levels[name]) - 1
        groups[name] = list(range(column, column + width))
        column += width
    _require(column == matrix.shape[1])
    covariates = {
        name: {
            "maximum_absolute_SMD_before": float(max(before[columns], default=0)),
            "maximum_absolute_SMD_after": float(max(after[columns], default=0)),
        }
        for name, columns in groups.items()
    }
    return {
        "comparison": "response_1_selected_against_entire_corresponding_model_population",
        "reference_population_rows": len(table),
        "selected_rows": int(selected.sum()),
        "reference_SD": "entire_unweighted_model_population_population_SD",
        "selected_weighting": "inverse_probability_normalized_within_selected",
        "maximum_absolute_SMD_before": max(
            (v["maximum_absolute_SMD_before"] for v in covariates.values()), default=0
        ),
        "maximum_absolute_SMD_after": max(
            (v["maximum_absolute_SMD_after"] for v in covariates.values()), default=0
        ),
        "by_covariate": covariates,
        "constant_covariate_SMD": 0,
        "categorical_level_values_published": False,
        "baseline_clone_columns_compared": False,
    }
