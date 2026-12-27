from collections import Counter
from collections.abc import Mapping
from math import isfinite
import re
import numpy as np
from .ccw_analysis_features import baseline_predictors
from .ccw_m1_features import MORTALITY_3843, REMAINING_3843, lag_domain
from .ccw_rebuilt_calendar import ADMINISTRATIVE_END, followup_days
from .ccw_exposure import CENSORED, UNKNOWN, EARLY_RASI, WITHHOLD_RASI
from .ccw_mortality_working import _POSITIVE, _states, _private_model, _balance_against_population
from .ccw_weight_models import fit_binomial_probability, fit_piecewise_censor_survival
from .medication_audit import AuditInputError

VERSION = "ccw_endpoint_specific_secondary_working_v1"
_ARMS = (EARLY_RASI, WITHHOLD_RASI)
_NEGATIVE = "assessable_no_qualifying_D1_record"
_ERROR = "Secondary working inputs or support are invalid; no patient values logged."


def _require(value):
    if not value:
        raise AuditInputError(_ERROR)


def _day(value, maximum, *, optional=True):
    _require(value is None and optional or type(value) is int and 1 <= value <= maximum)
    return value


def prepare_secondary_population(rows, evidence, outcome=None):
    """Return private endpoint/MI requirements, without changing source rows."""
    try:
        return _prepare(list(rows), evidence, outcome)
    except Exception:
        raise AuditInputError(_ERROR) from None


def _prepare(rows, evidence, outcome):
    states = _states(rows)
    _require(
        isinstance(evidence, Mapping)
        and isinstance(evidence.get("outcome"), str)
        and re.fullmatch(r"[a-z][a-z0-9_]{0,79}", evidence["outcome"])
        and (outcome is None or outcome == evidence["outcome"])
        and evidence["mode"] in {"time_to_first", "fixed_assessment"}
        and type(evidence["horizon"]) is int
        and 1 <= evidence["horizon"] <= 365
        and type(evidence["ascertainment_model_supported"]) is bool
        and evidence["ascertainment_assumption"]
        in {"working_EHR_recorded_event_process", "provided_endpoint_observation", "insufficient"}
    )
    rebuilt = "administrative_end_inclusive" in evidence
    if rebuilt:
        _require(
            evidence["administrative_end_inclusive"] == ADMINISTRATIVE_END.isoformat()
            and all(
                r.get("administrative_end_inclusive") == ADMINISTRATIVE_END.isoformat() for r in rows
            )
        )
    elif any("administrative_end_inclusive" in r for r in rows):
        _require(False)
    source_end = evidence.get("verified_endpoint_coverage_end_ordinal")
    if "verified_endpoint_coverage_end_ordinal" in evidence:
        _require(
            rebuilt and type(source_end) is int and 1 <= source_end < ADMINISTRATIVE_END.toordinal()
        )
    horizon = evidence["horizon"]
    raw = evidence["people"]
    _require(isinstance(raw, Mapping))
    people = {}
    for key, value in raw.items():
        _require(
            type(key) is int and key > 0 or isinstance(key, str) and re.fullmatch(r"[1-9][0-9]*", key)
        )
        key = int(key)
        _require(key not in people and isinstance(value, Mapping))
        people[key] = value
    _require(set(people) == set(states))
    assessment_day = evidence.get("assessment_day")
    selection = evidence.get("assessment_selection")
    if selection is not None:
        _require(
            rebuilt
            and selection == "terminal_day_MAR_measured_history_v1"
            and outcome in {None, evidence["outcome"]}
            and evidence["outcome"]
            in {
                "main_make90",
                "persistent_dysfunction_d90",
                "supporting_egfr_low_d30",
                "supporting_egfr_low_d90",
            }
            and assessment_day == horizon
            and horizon in (30, 90)
        )
    if evidence["mode"] == "fixed_assessment":
        _require(type(assessment_day) is int and assessment_day == horizon)
    elif assessment_day is not None:
        _day(assessment_day, horizon)
    records, eligible, lag, baseline = {}, [], [], Counter()
    missing_assessment = 0
    assess_after_cap = 0
    for key, state in states.items():
        item = people[key]
        risk = item["risk_set"]
        _require(risk in {"eligible", "excluded", "unassessable"})
        ceiling = (
            followup_days(state["row"]["index_roster"]["AKI_day"], horizon) if rebuilt else horizon
        )
        if not ceiling:
            baseline["no_calendar_day_at_entry_in_input_frame"] += 1
            continue
        source_days = (
            ceiling
            if source_end is None
            else min(ceiling, source_end - state["row"]["index_roster"]["AKI_day"])
        )
        if source_days < 1:
            baseline["no_D1_with_endpoint_source_coverage_in_input_frame"] += 1
            continue
        baseline["quarantined" if state["quarantine"] else risk] += 1
        if state["quarantine"] or risk != "eligible":
            continue
        eligible.append(key)
        end = item["observation_end_day"]
        end_reason = item["observation_end_reason"]
        _require(
            type(end) is int
            and 0 <= end <= source_days
            and (
                end_reason == "loss"
                or end_reason == "administrative"
                and end == horizon
                or rebuilt
                and end_reason == "coverage_end"
                and end == source_days < ceiling
                or rebuilt
                and end_reason == "administrative_calendar_end"
                and end == ceiling < horizon
            )
            and not (rebuilt and end_reason == "loss" and end == source_days)
        )
        target = _day(item["event_day"], 365)
        competing = _day(item["competing_day"], 365)
        if rebuilt:
            from .ccw_rebuilt_secondary_events import reconcile_secondary_days

            target, competing = reconcile_secondary_days(
                state["row"], item, evidence["outcome"], horizon, source_days
            )
        order = item["target_death_order"]
        _require(order in {"target_before", "death_before", "unclear", "not_same_day"})
        terminal, cause, uncertain = None, None, None
        if target is not None and target == competing:
            _require(order != "not_same_day")
            if order == "unclear":
                uncertain = target
            else:
                terminal, cause = target, "target" if order == "target_before" else "competing"
        elif target is not None and (competing is None or target < competing):
            terminal, cause = target, "target"
        elif competing is not None:
            terminal, cause = competing, "competing"
        if uncertain is not None and uncertain <= end:
            end = min(end, uncertain - 1)
        if terminal is not None and terminal <= end:
            end = terminal
        else:
            terminal, cause = None, None
        complete, positive = item.get("assessment_complete"), item.get("assessment_positive")
        _require(complete is None or type(complete) is bool)
        _require(positive is None or type(positive) is bool)
        if rebuilt and assessment_day is not None and assessment_day > source_days:
            # A later assessment cannot inform the endpoint or the MI auxiliaries.
            complete, positive = None, None
            if terminal is None:
                if assessment_day > ceiling and source_days == ceiling:
                    assess_after_cap += 1
                elif source_days < ceiling:
                    baseline["fixed_assessment_after_verified_source_end"] += 1
        if evidence["mode"] == "fixed_assessment":
            _require(target is None or target == assessment_day)
            _require(positive is not True or complete is True and target == assessment_day)
            _require(target != assessment_day or complete is True and positive is True)
            _require(complete is not True or type(positive) is bool)
        if evidence.get("expanded_terminal_assessment") is True:
            if (
                end == assessment_day
                and not item["assessment_independent_terminal"]
                and complete is not True
            ):
                missing_assessment += 1
        elif (
            assessment_day is not None
            and assessment_day <= source_days
            and not (terminal is not None and terminal < assessment_day)
        ):
            # An already-established composite event does not need another lab.
            established = terminal is not None and evidence["mode"] == "time_to_first"
            if not established and complete is not True:
                missing_assessment += 1
        if selection:
            independent = item["assessment_independent_terminal"]
            _require(type(independent) is bool)
            if independent:
                _require(item["terminal_evidence_day"] == assessment_day)
            if end == assessment_day and terminal == assessment_day and not independent:
                _require(cause == "target" and complete is True and positive is True)
        if rebuilt:
            # Auxiliary variables for imputation must reflect observable endpoint history.
            target = target if target is not None and target <= end else None
            competing = competing if competing is not None and competing <= end else None
            if assessment_day is not None and assessment_day > end:
                complete, positive = None, None
        history = item["terminal_history_observed"]
        treatment_order = item["terminal_treatment_order"]
        _require(
            set(history) == {"H1", "H2"}
            and all(v is None or type(v) is bool for v in history.values())
            and set(treatment_order) == set(_ARMS)
            and all(
                v in {"unclear", "not_same_day", "target_before", "dose_before"}
                for v in treatment_order.values()
            )
        )
        loss_reason = (
            "loss"
            if uncertain is not None and uncertain <= item["observation_end_day"]
            else item["observation_end_reason"]
        )
        records[key] = {
            "followup_end_day": end,
            "target_day": target,
            "competing_day": competing,
            "first_terminal_day": terminal,
            "first_terminal_type": cause,
            "assessment_day": assessment_day,
            "assessment_complete": complete,
            "assessment_positive": positive,
            "ordering_uncertain_day": uncertain,
            "observation_end_reason": loss_reason,
            "terminal_treatment_order": dict(treatment_order),
            "terminal_history_observed": dict(history),
        }
        if selection:
            records[key]["assessment_independent_terminal"] = independent
        actual2 = state["row"]["source_actual_D2_decision_candidate"] if rebuilt else state["actual2"]
        _require(type(actual2) is bool)
        if actual2 and end >= 2:
            lag.append(key)
    reasons = []
    if (
        not evidence["ascertainment_model_supported"]
        or evidence["ascertainment_assumption"] == "insufficient"
    ):
        reasons.append("endpoint_observation_process_not_supported")
    if missing_assessment and not selection:
        reasons.append("required_fixed_assessment_missing_selection_model_not_implemented")
    if not eligible:
        reasons.append("no_baseline_eligible_nonquarantined_people")
    elif not any(records[key]["followup_end_day"] > 0 for key in eligible):
        reasons.append("no_positive_endpoint_observation")
    return {
        "outcome": evidence["outcome"],
        "mode": evidence["mode"],
        "horizon": horizon,
        "supported": not reasons,
        "unsupported_reasons": reasons,
        "eligible_ids": sorted(eligible),
        "actual_D2_ids": sorted(lag),
        "endpoint_records": records,
        "baseline_counts": {
            name: baseline[name] for name in ("eligible", "excluded", "unassessable", "quarantined")
        },
        **(
            {
                "administrative_end_inclusive": ADMINISTRATIVE_END.isoformat(),
                "no_calendar_day_at_entry_in_input_frame": baseline[
                    "no_calendar_day_at_entry_in_input_frame"
                ],
                "no_D1_with_endpoint_source_coverage_in_input_frame": baseline[
                    "no_D1_with_endpoint_source_coverage_in_input_frame"
                ],
                "fixed_assessment_after_verified_source_end": baseline[
                    "fixed_assessment_after_verified_source_end"
                ],
                "fixed_assessment_after_calendar_end": assess_after_cap,
            }
            if rebuilt
            else {}
        ),
        "missing_required_fixed_assessment": missing_assessment,
        "assessment_selection": selection,
        "ascertainment_assumption": evidence["ascertainment_assumption"],
    }


def weighted_aalen_johansen(
    target_days,
    competing_days,
    last_days,
    *,
    weights=None,
    start_censor_days=None,
    horizons=(30, 90, 180, 365),
):
    """Weighted first-event CIF; competing events are transitions, not censoring."""
    try:
        targets, competitors, lasts = list(target_days), list(competing_days), list(last_days)
        horizons = tuple(horizons)
        n = len(lasts)
        _require(
            n > 0
            and len(targets) == len(competitors) == n
            and bool(horizons)
            and len(set(horizons)) == len(horizons)
            and all(type(h) is int and 1 <= h <= 365 for h in horizons)
        )
        hmax = max(horizons)
        starts = [None] * n if start_censor_days is None else list(start_censor_days)
        _require(len(starts) == n)
        matrix = np.ones((n, hmax)) if weights is None else np.asarray(weights, dtype=float)
        _require(matrix.shape == (n, hmax) and np.isfinite(matrix).all() and (matrix > 0).all())
        for target, competitor, last, start in zip(targets, competitors, lasts, starts, strict=True):
            _require(type(last) is int and 0 <= last <= 365)
            _day(target, 365)
            _day(competitor, 365)
            _day(start, 366)
            _require(target is None or competitor is None)
            _require(target is None or target <= last)
            _require(competitor is None or competitor <= last)
            _require(start is None or target is None or target < start)
            _require(start is None or competitor is None or competitor < start)
        survival, cif, competing_cif, unsupported = 1.0, 0.0, 0.0, False
        daily, by_horizon = [], {}
        effective_last = np.array(
            [
                min(last, (start or 367) - 1, event or 366, competitor or 366)
                for last, start, event, competitor in zip(
                    lasts, starts, targets, competitors, strict=True
                )
            ]
        )
        event_days = np.array([event or 0 for event in targets], dtype=int)
        competing_days = np.array([competitor or 0 for competitor in competitors], dtype=int)
        for day in range(1, hmax + 1):
            risk = effective_last >= day
            event = risk & (event_days == day)
            death = risk & (competing_days == day)
            w = matrix[:, day - 1]
            total = float(w[risk].sum())
            wt, wc = float(w[event].sum()), float(w[death].sum())
            ess = float(total**2 / np.square(w[risk]).sum()) if total else None
            if total:
                ht, hc = wt / total, wc / total
                _require(ht >= 0 and hc >= 0 and ht + hc <= 1 + 1e-12)
                cif += survival * ht
                competing_cif += survival * hc
                survival *= max(0.0, 1 - ht - hc)
            elif survival > 1e-12:
                unsupported = True
            daily.append(
                {
                    "day": day,
                    "at_risk_clones": int(risk.sum()),
                    "target_events": int(event.sum()),
                    "competing_events": int(death.sum()),
                    "weighted_at_risk": total,
                    "weighted_target_events": wt,
                    "weighted_competing_events": wc,
                    "ESS": ess,
                    "target_CIF": None if unsupported else cif,
                    "competing_CIF": None if unsupported else competing_cif,
                    "event_free_survival": None if unsupported else survival,
                }
            )
            if day in horizons:
                by_horizon[str(day)] = {
                    "risk": None if unsupported else cif,
                    "competing_risk": None if unsupported else competing_cif,
                    "event_free_survival": None if unsupported else survival,
                    "supported": not unsupported,
                }
        return {
            "risk_by_horizon": by_horizon,
            "daily_counts": daily,
            "competing_events_treated_as_censoring": False,
            "weights_truncated_or_clipped": False,
        }
    except Exception:
        raise AuditInputError(_ERROR) from None


def _endpoint(state, record, arm, tie):
    end, terminal = record["followup_end_day"], record["first_terminal_day"]
    cause = record["first_terminal_type"]
    start, stop, why = None, None, None
    if not end:
        return {"last": 0, "target": None, "competing": None, "start": 1, "cause": "zero_followup"}
    if arm == EARLY_RASI:
        if not state["live1"]:
            if (
                not state["O1"]
                or state["early_disposition"] == UNKNOWN
                or state["A1"] == _NEGATIVE
                and (not state["actual2"] or not state["E2"])
            ):
                start, why = 3, "required_history_loss_D3"
            elif state["early_disposition"] == CENSORED or state["A1"] == _NEGATIVE and not state["A2"]:
                start, why = 3, "noninitiation_D3"
    else:
        through_terminal = (
            terminal in (1, 2) and record["terminal_history_observed"]["H" + str(terminal)] is True
        )
        if state["hold_disposition"] == UNKNOWN and not through_terminal:
            start = state["hold_unknown_day"] or 1
            why = "required_history_loss"
        elif state["hold_disposition"] == CENSORED:
            stop = state["hold_stop"]
            if stop == terminal:
                order = record["terminal_treatment_order"][arm]
                if order == "target_before":
                    stop = None
                elif order == "unclear":
                    start, stop, why = stop, None, "same_day_terminal_treatment_order_unclear"
                elif order == "dose_before":
                    start, stop, why = stop, None, "known_prior_dose"
                else:
                    _require(False)
            elif tie == "censor_first":
                start, stop = stop, None
            if stop is not None or start is not None:
                why = why or "dose_deviation"
        if start is None and stop is None and not state["H1"]:
            start, why = 1, "required_history_loss_D1"
        elif start is None and stop is None and state["actual2"] and not state["H2"]:
            start, why = 2, "required_history_loss_D2"
    if state.get("opportunity_observable") is False and state["A1"] != _POSITIVE:
        # The EARLY requirement binds at D3. HOLD needs the opportunity state
        # at the start of D2. Preserve any earlier observed endpoint or stop.
        boundary = 3 if arm == EARLY_RASI else 2
        if (start is None or boundary <= start) and (stop is None or boundary <= stop):
            start, stop, why = boundary, None, "D2_hospital_opportunity_unobserved"
    if start is not None and start <= end:
        return {"last": start - 1, "target": None, "competing": None, "start": start, "cause": why}
    if stop is not None and stop <= end:
        return {"last": stop, "target": None, "competing": None, "start": None, "cause": why}
    return {
        "last": end,
        "target": terminal if cause == "target" else None,
        "competing": terminal if cause == "competing" else None,
        "start": None,
        "cause": cause
        or (
            record["observation_end_reason"]
            if record["observation_end_reason"] in ("administrative_calendar_end", "coverage_end")
            else "observation_end"
        ),
    }


def fit_completed_secondary(
    rows,
    features,
    evidence,
    *,
    outcome=None,
    tie_order="event_first",
    horizons=None,
    ridge=0.01,
    progress=None,
    return_private=True,
    cluster_inference=False,
    decision_table=False,
    sensitivity=None,
    renal_splines=False,
    overlap_balance=False,
):
    """Return endpoint-specific public working estimates and private fit facts."""
    try:
        rows = list(rows)
        reference = None
        if sensitivity == "censor_first":
            # Match both orderings on these very same completed covariates.
            # Only a temporary in-memory endpoint list links the two fits.
            reference = {}
            _fit(
                rows,
                features,
                evidence,
                outcome,
                "event_first",
                horizons,
                ridge,
                None,
                False,
                False,
                save_order_reference=reference,
            )
        return _fit(
            rows,
            features,
            evidence,
            outcome,
            tie_order,
            horizons,
            ridge,
            progress,
            return_private,
            cluster_inference,
            decision_table,
            sensitivity,
            order_reference=reference,
            renal_splines=renal_splines,
            overlap_balance=overlap_balance,
        )
    except Exception:
        raise AuditInputError(_ERROR) from None


def _fit(
    rows,
    features,
    evidence,
    outcome,
    tie,
    horizons,
    ridge,
    progress,
    return_private,
    cluster_inference,
    decision_table=False,
    sensitivity=None,
    *,
    save_order_reference=None,
    order_reference=None,
    renal_splines=False,
    overlap_balance=False,
):
    if renal_splines or overlap_balance:
        _require(
            cluster_inference
            and not return_private
            and outcome == "mortality"
            and tie == "event_first"
            and sensitivity is None
            and (not overlap_balance or decision_table)
        )
    if sensitivity is not None:
        _require(
            cluster_inference
            and not return_private
            and outcome in ("mortality", "main_make90")
            and (sensitivity, tie)
            in {("censor_first", "censor_first"), ("truncate_p01_p99", "event_first")}
        )
    prepared = _prepare(rows, evidence, outcome)
    horizons = (prepared["horizon"],) if horizons is None else tuple(horizons)
    _require(
        tie in {"event_first", "censor_first"}
        and bool(horizons)
        and all(type(h) is int and 1 <= h <= prepared["horizon"] for h in horizons)
        and len(set(horizons)) == len(horizons)
        and isinstance(features, Mapping)
        and type(ridge) in (int, float)
        and isfinite(ridge)
        and ridge > 0
        and (progress is None or callable(progress))
    )
    public = {
        "analysis_version": VERSION,
        "outcome": prepared["outcome"],
        "mode": prepared["mode"],
        "tie_order": tie,
        "original_person_trials": len(rows),
        "baseline_risk_sets": prepared["baseline_counts"],
        "eligible_person_trials": len(prepared["eligible_ids"]),
        "ascertainment_assumption": prepared["ascertainment_assumption"],
        "endpoint_event_free_followup_independently_validated": False,
        "clinical_causal_identification_established": False,
        "imputation_performed_inside_fitter": False,
        "uncertainty_estimated": False,
        "cohort_eligibility_changed": False,
        "baseline_endpoint_restrictions_are_explicit": True,
    }
    if "administrative_end_inclusive" in prepared:
        for name in (
            "administrative_end_inclusive",
            "no_calendar_day_at_entry_in_input_frame",
            "no_D1_with_endpoint_source_coverage_in_input_frame",
            "fixed_assessment_after_verified_source_end",
            "fixed_assessment_after_calendar_end",
        ):
            public[name] = prepared[name]
        public["mortality_observation_method"] = (
            rows[0]["mortality_observation_method"] if rows else None
        )
    if not prepared["supported"]:
        public.update(
            status="unsupported",
            unsupported_reasons=prepared["unsupported_reasons"],
            weights_fitted=False,
            missing_required_fixed_assessment=prepared["missing_required_fixed_assessment"],
            by_strategy={
                a: {
                    "horizon_risks": {str(h): None for h in horizons},
                    "unweighted_horizon_risks": {str(h): None for h in horizons},
                    "endpoint_partition": {
                        "unsupported_endpoint_observation": len(prepared["eligible_ids"])
                    },
                    "daily_weighted_AJ": None,
                    "daily_unweighted_AJ": None,
                }
                for a in _ARMS
            },
            risk_differences={str(h): None for h in horizons},
            unweighted_risk_differences={str(h): None for h in horizons},
            model_diagnostics={},
            probability_support={},
            weight_support={},
        )
        return public, {"prepared_population": prepared}
    states = _states(rows)
    keys = prepared["eligible_ids"]
    records = prepared["endpoint_records"]
    actual_d2_ids = set(prepared["actual_D2_ids"])
    field = "rebuilt_D2_in_index_hospital_at_start"
    opportunity = any(field in row for row in rows)
    _require(
        not opportunity
        or all(field in row and (row[field] is None or type(row[field]) is bool) for row in rows)
        and "administrative_end_inclusive" in prepared
    )
    _require(set(features) == set(keys))
    for key in keys:
        s, r = states[key], records[key]
        if "administrative_end_inclusive" in prepared:
            # Phase-2 decisions belong to this endpoint's own observed risk set.
            # The original O2/A2 facts are already stored on the strategy frame.
            actual2 = key in actual_d2_ids
            if actual2 != s["actual2"]:
                source = dict(
                    s["row"],
                    risk_set_memberships={
                        **s["row"]["risk_set_memberships"],
                        "actual_D2_decision_candidate": actual2,
                    },
                )
                s = states[key] = _states([source])[key]
        if opportunity:
            inpatient2 = s["row"][field]
            _require(
                not (s["live1"] and inpatient2 is True) and (not s["actual2"] or inpatient2 is True)
            )
            s["opportunity_observable"] = s["live1"] or inpatient2 is True
        s["end"], s["event"] = r["followup_end_day"], r["first_terminal_day"]
        s["positive_followup"] = s["end"] > 0
        s["reached_D2"], s["reached_D3"] = s["end"] >= 2, s["end"] >= 3
        for name in ("H1", "H2"):
            if r["first_terminal_day"] in (1, 2) and r["terminal_history_observed"][name] is True:
                s[name] = True
        if s["hold_stop"] == r["first_terminal_day"] and s["hold_disposition"] == CENSORED:
            if r["terminal_treatment_order"][WITHHOLD_RASI] == "unclear":
                s["H" + str(s["hold_stop"])] = False
    numeric, categorical = baseline_predictors(features.values())
    lag_num, lag_cat = lag_domain(next(iter(features.values())))
    revised = MORTALITY_3843 in features[keys[0]]
    remaining = REMAINING_3843 in features[keys[0]]
    _require(all((REMAINING_3843 in features[k]) == remaining for k in keys))
    _require(all((MORTALITY_3843 in features[k]) == revised for k in keys))
    if remaining:
        from .ccw_expanded_core_scope import EXPANDED_OUTCOMES
        from .ccw_rebuilt_inventory import INVENTORY

        _require(
            revised
            and all(features[k][REMAINING_3843] is True for k in keys)
            and opportunity
            and not return_private
            and outcome in EXPANDED_OUTCOMES
            and (cluster_inference or save_order_reference is not None)
            and (tie == "event_first" or sensitivity == "censor_first")
            and len(numeric + categorical) == 38
            and len(lag_num + lag_cat) == 5
            and "sbp_min_d1" not in lag_num
            and "sbp1" in lag_num
        )
        allowed_days = (
            (90,) if outcome == "inpatient_rrt" else tuple(d for d in INVENTORY[outcome] if d <= 90)
        )
        _require(horizons == allowed_days or (outcome == "mortality" and horizons == (30,)))
    elif revised:
        _require(
            outcome == "mortality"
            and opportunity
            and horizons == (30, 90)
            and tie == "event_first"
            and sensitivity is None
            and not renal_splines
            and not return_private
            and cluster_inference
            and decision_table
            and len(numeric + categorical) == 38
            and len(lag_num + lag_cat) == 5
            and "sbp_min_d1" not in lag_num
            and "sbp1" in lag_num
        )

    def X(key, lag=False):
        _require(not lag or key in actual_d2_ids)
        return {
            name: features[key][name]
            for name in numeric + categorical + (lag_num + lag_cat if lag else ())
        }

    positive = [key for key in keys if states[key]["positive_followup"]]
    _require(bool(positive))
    models, diagnostics, probabilities, support = {}, {}, {}, {}
    # A nonempty decision population with zero adherent/observed subjects
    # cannot identify that arm beyond the time this factor first takes effect.
    hold_dose_offset = int(tie == "event_first")
    factor_boundaries = {
        "HOLD_O1": (WITHHOLD_RASI, 1),
        "HOLD_no_dose_D1": (WITHHOLD_RASI, 1 + hold_dose_offset),
        "HOLD_D2_opportunity": (WITHHOLD_RASI, 2),
        "HOLD_O2": (WITHHOLD_RASI, 2),
        "HOLD_no_dose_D2": (WITHHOLD_RASI, 2 + hold_dose_offset),
        "EARLY_D2_opportunity_D3": (EARLY_RASI, 3),
        "EARLY_O1_D3": (EARLY_RASI, 3),
        "EARLY_O2_D3": (EARLY_RASI, 3),
        "EARLY_initiate_D2": (EARLY_RASI, 3),
    }
    unsupported_from_day, unsupported_factors = {}, {}

    def probability(name, population, response, lag=False, assessment=False):
        if progress is not None:
            progress(name)
        if not population:
            diagnostics[name] = {
                "training_rows": 0,
                "fit_performed": False,
                "factor_structurally_not_reached": True,
            }
            return
        table = [{**X(k, lag), "response": int(response(k))} for k in population]
        if opportunity and name in factor_boundaries and not any(row["response"] for row in table):
            arm, boundary = factor_boundaries[name]
            unsupported_from_day[arm] = min(unsupported_from_day.get(arm, boundary), boundary)
            unsupported_factors[name] = boundary
            diagnostics[name] = {
                "training_rows": len(population),
                "fit_performed": False,
                "response_class_counts": {"0": len(population), "1": 0},
                "first_unsupported_day": boundary,
            }
            return
        categories = categorical + (lag_cat if lag else ())
        if assessment:
            categories += ("D1_live_exit", "early_dose_day")
            for entry, key in zip(table, population, strict=True):
                state = states[key]
                entry["D1_live_exit"] = str(state["live1"])
                dose = state["row"]["original_source_pair"][EARLY_RASI][
                    "first_qualifying_dose_day_after_AKI"
                ]
                entry["early_dose_day"] = str(dose) if dose in (1, 2) else "no_documented_early_dose"
        numeric_terms = numeric + (lag_num if lag else ())
        if renal_splines and name in ("HOLD_no_dose_D2", "EARLY_initiate_D2"):
            from .ccw_d90_renal_splines import add_creatinine_terms

            _require(lag and all(key in actual_d2_ids for key in population))
            numeric_terms += add_creatinine_terms(table)
        model = fit_binomial_probability(
            table,
            response="response",
            numeric_predictors=numeric_terms,
            categorical_predictors=categories,
            alpha=ridge,
        )
        values = model.predict(table)
        _require(
            any(row["response"] for row in table)
            and np.isfinite(values).all()
            and (values > 0).all()
            and (values <= 1).all()
        )
        models[name], diagnostics[name], probabilities[name] = (
            model,
            dict(model.diagnostics),
            dict(zip(population, values, strict=True)),
        )
        support[name] = {
            "minimum_predicted_probability": float(values.min()),
            "maximum_predicted_probability": float(values.max()),
            "balance_against_model_population": _balance_against_population(
                table, model.encoder, values
            ),
        }
        if "administrative_end_inclusive" in prepared:
            sites = {row["site"] for row in table}
            positives = {row["site"] for row in table if row["response"]}
            support[name]["sites_with_no_observed_positive"] = len(sites - positives)
            support[name]["rows_at_sites_with_no_observed_positive"] = sum(
                row["site"] not in positives for row in table
            )

    def terminal_before_step(key, day):
        r, s = records[key], states[key]
        if r["first_terminal_day"] != day:
            return False
        if s["hold_disposition"] == CENSORED and s["hold_stop"] == day:
            return r["terminal_treatment_order"][WITHHOLD_RASI] == "target_before"
        return tie == "event_first"

    probability("positive_followup_O0", keys, lambda k: states[k]["positive_followup"])
    clinical_table = [
        {
            **X(k),
            "duration": states[k]["end"],
            "followup_lost": int(
                states[k]["event"] is None
                and records[k]["observation_end_reason"] == "loss"
                and states[k]["end"] < prepared["horizon"]
            ),
        }
        for k in positive
    ]
    if progress is not None:
        progress("endpoint_followup")
    clinical = fit_piecewise_censor_survival(
        clinical_table,
        duration="duration",
        censor_event="followup_lost",
        numeric_predictors=numeric,
        categorical_predictors=categorical,
        alpha=ridge,
    )
    models["endpoint_followup"], diagnostics["endpoint_followup"] = clinical, dict(clinical.diagnostics)
    probability("HOLD_O1", positive, lambda k: states[k]["H1"])
    probability(
        "HOLD_no_dose_D1",
        [k for k in positive if states[k]["H1"] and not terminal_before_step(k, 1)],
        lambda k: not (states[k]["hold_disposition"] == CENSORED and states[k]["hold_stop"] == 1),
    )
    hold_opportunity, early_opportunity = set(), set()
    if opportunity:
        hold_stage = [
            k
            for k in positive
            if states[k]["reached_D2"] and states[k]["H1"] and states[k]["A1"] != _POSITIVE
        ]
        early_stage = [k for k in positive if states[k]["reached_D3"] and states[k]["A1"] != _POSITIVE]
        # Include confirmed live exits among respondents. Qualification is
        # established by the predecision index-stay evidence for both arms.
        probability("HOLD_D2_opportunity", hold_stage, lambda k: states[k]["opportunity_observable"])
        probability(
            "EARLY_D2_opportunity_D3", early_stage, lambda k: states[k]["opportunity_observable"]
        )
        hold_opportunity, early_opportunity = set(hold_stage), set(early_stage)
    h2 = [k for k in positive if k in actual_d2_ids and states[k]["H1"]]
    probability("HOLD_O2", h2, lambda k: states[k]["H2"], True)
    probability(
        "HOLD_no_dose_D2",
        [k for k in h2 if states[k]["H2"] and not terminal_before_step(k, 2)],
        lambda k: not (states[k]["hold_disposition"] == CENSORED and states[k]["hold_stop"] == 2),
        True,
    )
    e1 = [k for k in positive if states[k]["reached_D3"] and not states[k]["live1"]]
    if opportunity:
        e1 = [k for k in e1 if k not in early_opportunity or states[k]["opportunity_observable"]]
    probability("EARLY_O1_D3", e1, lambda k: states[k]["O1"])
    e2 = [k for k in e1 if states[k]["O1"] and states[k]["A1"] == _NEGATIVE and states[k]["actual2"]]
    probability("EARLY_O2_D3", e2, lambda k: states[k]["E2"], True)
    probability(
        "EARLY_initiate_D2", [k for k in e2 if states[k]["E2"]], lambda k: states[k]["A2"], True
    )
    endpoints = {a: {k: _endpoint(states[k], records[k], a, tie) for k in keys} for a in _ARMS}
    for arm, boundary in unsupported_from_day.items():
        for key, ep in endpoints[arm].items():
            if ep["last"] >= boundary:
                endpoints[arm][key] = {
                    "last": boundary - 1,
                    "start": boundary,
                    "target": None,
                    "competing": None,
                    "cause": "unsupported_arm_risk_set",
                }
    matrices = {a: np.ones((len(keys), max(horizons))) for a in _ARMS}
    max_used = max(ep["last"] for block in endpoints.values() for ep in block.values())
    times = range(min(max(horizons), max_used))
    g = clinical.predict_survival([X(k) for k in positive], times)
    index = {k: i for i, k in enumerate(positive)}

    def inv(name, key):
        _require(name in probabilities and key in probabilities[name])
        return 1 / float(probabilities[name][key])

    for a in _ARMS:
        for i, k in enumerate(keys):
            ep, s = endpoints[a][k], states[k]
            last = min(max(horizons), ep["last"], (ep["start"] or 367) - 1)
            if last < 1:
                continue
            g_used = g[index[k], :last]
            _require(np.isfinite(g_used).all() and (g_used > 0).all() and (g_used <= 1).all())
            values = inv("positive_followup_O0", k) / g_used
            if a == WITHHOLD_RASI:
                values *= inv("HOLD_O1", k)
                first = 0 if tie == "censor_first" and not terminal_before_step(k, 1) else 1
                if first < last:
                    values[first:] *= inv("HOLD_no_dose_D1", k)
                if k in hold_opportunity and last >= 2:
                    values[1:] *= inv("HOLD_D2_opportunity", k)
                if k in actual_d2_ids and last >= 2:
                    values[1:] *= inv("HOLD_O2", k)
                    second = 1 if tie == "censor_first" and not terminal_before_step(k, 2) else 2
                    if second < last:
                        values[second:] *= inv("HOLD_no_dose_D2", k)
            elif last >= 3:
                if k in early_opportunity:
                    values[2:] *= inv("EARLY_D2_opportunity_D3", k)
                if not s["live1"]:
                    values[2:] *= inv("EARLY_O1_D3", k)
                    if s["A1"] == _NEGATIVE:
                        values[2:] *= inv("EARLY_O2_D3", k) * inv("EARLY_initiate_D2", k)
            _require(np.isfinite(values).all() and (values > 0).all())
            matrices[a][i, :last] = values
    missing_terminal_support = set()
    if prepared["assessment_selection"] is not None:
        h = prepared["horizon"]
        _require(max(horizons) == h)
        for arm in _ARMS:
            eligible_indices = [
                i
                for i, key in enumerate(keys)
                if endpoints[arm][key]["last"] == h
                and not records[key]["assessment_independent_terminal"]
            ]
            candidates = [keys[i] for i in eligible_indices]
            assessed = {key for key in candidates if records[key]["assessment_complete"] is True}
            name = "terminal_assessment_" + arm
            if candidates and not assessed:
                missing_terminal_support.add(arm)
                diagnostics[name] = {
                    "training_rows": len(candidates),
                    "fit_performed": False,
                    "observed_assessments": 0,
                }
            else:
                probability(name, candidates, lambda key: key in assessed, assessment=True)
            for i in eligible_indices:
                key = keys[i]
                if key in assessed:
                    matrices[arm][i, h - 1] *= inv(name, key)
                else:
                    _require(
                        endpoints[arm][key]["target"] is None
                        and endpoints[arm][key]["competing"] is None
                    )
                    endpoints[arm][key] = {
                        "last": h - 1,
                        "start": h,
                        "target": None,
                        "competing": None,
                        "cause": "required_terminal_assessment_missing",
                    }
    arms, tails = {}, {}
    if sensitivity is not None:
        public["riskset_sensitivity_audit"] = {}
    for a in _ARMS:
        eps = [endpoints[a][k] for k in keys]
        args = (
            [ep["target"] for ep in eps],
            [ep["competing"] for ep in eps],
            [ep["last"] for ep in eps],
        )
        starts = [ep["start"] for ep in eps]
        if sensitivity == "truncate_p01_p99":
            from .ccw_d90_riskset_sensitivity import winsorize_risk_days

            uncapped = weighted_aalen_johansen(
                *args, weights=matrices[a], start_censor_days=starts, horizons=horizons
            )
            weight_days = winsorize_risk_days(eps, matrices[a])
        weighted = weighted_aalen_johansen(
            *args, weights=matrices[a], start_censor_days=starts, horizons=horizons
        )
        unit = weighted_aalen_johansen(*args, start_censor_days=starts, horizons=horizons)
        unsupported_from = unsupported_from_day.get(a)
        if a in missing_terminal_support:
            unsupported_from = min(prepared["horizon"], unsupported_from or prepared["horizon"])
        if unsupported_from is not None:
            # A death or procedure on the final day can coexist with zero laboratory
            # respondents among survivors. That risk is still unidentified.
            curves = (
                (weighted, unit, uncapped) if sensitivity == "truncate_p01_p99" else (weighted, unit)
            )
            for curve in curves:
                for h in horizons:
                    if h >= unsupported_from:
                        curve["risk_by_horizon"][str(h)].update(
                            risk=None, competing_risk=None, event_free_survival=None, supported=False
                        )
                for day in curve["daily_counts"][unsupported_from - 1 :]:
                    day.update(target_CIF=None, competing_CIF=None, event_free_survival=None)
        if sensitivity is not None or overlap_balance or revised:
            from .ccw_d90_riskset_sensitivity import risk_day_ends

            last = risk_day_ends(eps)
        else:
            last = np.array([ep["last"] for ep in eps])
        used = matrices[a][np.arange(1, max(horizons) + 1) <= last[:, None]]
        tails[a] = {
            "used_person_days": len(used),
            "weight_quantiles_0_1_25_50_75_99_100": np.quantile(
                used, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]
            ).tolist()
            if len(used)
            else None,
        }
        if revised:
            # Check the exact event-inclusive AJ risk sets. Never include filler weights
            # beyond a censoring date or a terminal event in the reported distribution.
            by_day = {}
            for day in horizons:
                active = matrices[a][last >= day, day - 1]
                check = weighted["daily_counts"][day - 1]
                _require(
                    len(active) == check["at_risk_clones"]
                    and np.isclose(active.sum(), check["weighted_at_risk"], rtol=1e-10)
                )
                if len(active):
                    _require(
                        np.isclose(
                            active.sum() ** 2 / np.square(active).sum(), check["ESS"], rtol=1e-10
                        )
                    )
                by_day[str(day)] = (
                    np.quantile(active, [0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]).tolist()
                    if len(active)
                    else None
                )
            _require(len(used) == sum(d["at_risk_clones"] for d in weighted["daily_counts"]))
            tails[a]["at_risk_quantiles_by_day"] = by_day
        arms[a] = {
            "horizon_risks": {str(h): weighted["risk_by_horizon"][str(h)]["risk"] for h in horizons},
            "unweighted_horizon_risks": {
                str(h): unit["risk_by_horizon"][str(h)]["risk"] for h in horizons
            },
            "daily_weighted_AJ": weighted,
            "daily_unweighted_AJ": unit,
            "endpoint_partition": dict(Counter(ep["cause"] for ep in eps)),
        }
        if save_order_reference is not None:
            save_order_reference[a] = (keys, eps, arms[a]["horizon_risks"])
        if sensitivity == "censor_first":
            from .ccw_d90_riskset_sensitivity import compare_daily_order

            ref_keys, ref_ep, risks = order_reference[a]
            _require(ref_keys == keys)
            days = compare_daily_order(ref_ep, eps, max(horizons), prepared["horizon"])
            public["riskset_sensitivity_audit"][a] = {"reference_risks": risks, "ordering_by_day": days}
        elif sensitivity == "truncate_p01_p99":
            weighted["weights_truncated_or_clipped"] = True
            for row, original, capped in zip(
                weight_days, uncapped["daily_counts"], weighted["daily_counts"], strict=True
            ):
                _require(
                    row["at_risk"] == original["at_risk_clones"] == capped["at_risk_clones"]
                    and row["ESS_before"] == original["ESS"]
                    and row["ESS_after"] == capped["ESS"]
                )
            public["riskset_sensitivity_audit"][a] = {
                "reference_risks": {
                    str(h): uncapped["risk_by_horizon"][str(h)]["risk"] for h in horizons
                },
                "weight_diagnostics_by_day": weight_days,
            }

    def difference(field, h):
        a, b = (arms[arm][field][str(h)] for arm in _ARMS)
        return None if a is None or b is None else a - b

    public.update(
        status="completed",
        weights_fitted=True,
        by_strategy=arms,
        risk_differences={str(h): difference("horizon_risks", h) for h in horizons},
        unweighted_risk_differences={
            str(h): difference("unweighted_horizon_risks", h) for h in horizons
        },
        model_diagnostics=diagnostics,
        probability_support=support,
        weight_support=tails,
        required_D2_person_trials=len(prepared["actual_D2_ids"]),
        weights_truncated_or_clipped=(sensitivity == "truncate_p01_p99"),
        nuisance_models_refitted_in_endpoint_free_risk_sets=True,
        fixed_assessment_on_declared_day=True,
    )
    if opportunity:
        public["first_unsupported_day_by_strategy"] = unsupported_from_day
        public["unsupported_decision_factors"] = unsupported_factors
    if prepared["assessment_selection"]:
        public["assessment_selection"] = prepared["assessment_selection"]
        public["no_terminal_assessment_support"] = sorted(missing_terminal_support)
    if cluster_inference:
        from .ccw_expanded_cluster import within_imputation
        from .ccw_expanded_core_scope import EXPANDED_OUTCOMES, EXPANDED_ORDERS

        _require(
            opportunity
            and outcome in EXPANDED_OUTCOMES
            and (tie in EXPANDED_ORDERS or sensitivity == "censor_first")
            and not return_private
        )
        public["paired_cluster_summary"] = within_imputation(keys, endpoints, matrices, arms, horizons)
        public["uncertainty_estimated"] = True
    if decision_table:
        from .ccw_d90_balance import decision_balance

        _require(outcome == "mortality" and opportunity and tie == "event_first" and cluster_inference)
        public["decision_table"] = decision_balance(
            keys,
            features,
            endpoints,
            matrices,
            arms,
            **({"include_overlap": True} if overlap_balance else {}),
        )
    if not return_private:
        return public, {}
    private = {
        "prepared_population": prepared,
        "person_trial_ids": keys,
        "endpoints_by_strategy": endpoints,
        "daily_weight_matrices": {a: m.tolist() for a, m in matrices.items()},
        "fitted_models": {name: _private_model(model) for name, model in models.items()},
    }
    return public, private
