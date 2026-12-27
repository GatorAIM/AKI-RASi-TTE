from collections import Counter
from .ccw_exposure import CENSORED, COMPATIBLE, DEATH, UNKNOWN, EARLY_RASI, WITHHOLD_RASI
from .ccw_rebuilt_calendar import ADMINISTRATIVE_END, ADMINISTRATIVE_END_ORDINAL, followup_days
from .ccw_rebuilt_ehr_window import ehr_window_end
from .ccw_rebuilt_inventory import REVISED_OBSERVATION_CLOCKS
from .ccw_rebuilt_secondary_events import endpoint_opportunity_end
from .ccw_secondary_evidence import _daily_end, _UNLOCALIZED
from .ccw_weight_frame import _selected_numeric
from .medication_audit import AuditInputError

ARMS = (EARLY_RASI, WITHHOLD_RASI)
FIXED = {
    "persistent_dysfunction_d90",
    "supporting_egfr_low_d30",
    "supporting_egfr_low_d90",
}
ASSESS = FIXED | {"main_make90"}
CHRONIC = {
    "incident_ckd_or_kidney_failure_d365",
    "ckd_progression_or_kidney_failure_d365",
    "kidney_failure_d365",
    "incident_ckd_d365",
    "egfr_decline_40_d365",
}
MACE = {
    "mace": None,
    "mace_mi": "mi",
    "mace_stroke": "stroke",
    "mace_heart_failure": "heart_failure",
}
SAFETY = {
    f"safety_{s.replace('-', '_')}": s
    for s in ("blood-pressure", "potassium", "vasopressor", "hemodynamic")
}
A1 = dict(
    recorded_D1_dose="qualifying_D1_record_present",
    assessable_no_D1_dose="assessable_no_qualifying_D1_record",
    D1_history_unresolved="D1_exposure_unresolved",
    D1_history_unresolved_before_death="D1_exposure_unresolved_before_death",
)


def require(test):
    if not test:
        raise AuditInputError("Rebuilt fit evidence could not be reconciled; no record values printed.")


def earliest(*args):
    return min((v for v in args if v is not None), default=None)


def at(day, end):
    require(day is None or type(day) is int and day >= 1)
    return day if day is not None and day <= end else None


def make_row(panel, s, stay, patient, live):
    key, source, encounter, admit, exit_, d0, _ = stay
    require(
        s["person_trial_id"] == panel["person_trial_id"] == key
        and panel["patient_id"] == patient
        and panel["index_roster"]
        == dict(
            source=source,
            encounter=encounter,
            admission_day=admit,
            discharge_day=exit_,
            AKI_day=d0,
        )
    )
    stops = s["strategy_stops"]
    e, h = stops[EARLY_RASI], stops[WITHHOLD_RASI]
    hold = s["first_withholding_disposition"]
    dose = s["first_qualifying_dose_day_after_AKI"]
    selected = s["selected_death_day_after_AKI"]
    require(
        set(stops) == set(ARMS)
        and hold["status"] in (CENSORED, COMPATIBLE, UNKNOWN, DEATH)
        and (h is None) == (hold["status"] in (DEATH, COMPATIBLE))
        and (h is None or hold["day"] == h["day"])
        and (e is None or e["day"] == 3 and dose is None and not s["D1_live_discharge"])
    )
    # Same-day death/dose in the source may have an unresolved order that is
    # stored as a deviation with a separate ordering proof in the rebuilt ledger.
    hold_status = (
        hold["status"] if h is None else CENSORED if h["reason"] == "strategy_deviation" else UNKNOWN
    )
    if hold_status == CENSORED:
        require(dose == h["day"])
    if hold_status == DEATH:
        require(selected == hold["day"] and selected in (1, 2))
    require(not s["D1_live_discharge"] or live and exit_ == d0 + 1)
    early_status = (
        COMPATIBLE if e is None else (CENSORED if e["reason"] == "strategy_deviation" else UNKNOWN)
    )
    early = {
        "first_qualifying_dose_day_after_AKI": dose,
        "grace_disposition": early_status,
        "stop_or_grace_end_day_after_AKI": 1 if s["D1_live_discharge"] else 3,
        "stop_reason": "hospital_opportunity_D1_live_discharge_no_D2_requirement"
        if s["D1_live_discharge"]
        else "inpatient_opportunity",
    }
    holding = {
        "first_qualifying_dose_day_after_AKI": dose,
        "grace_disposition": hold_status,
        "stop_or_grace_end_day_after_AKI": hold["day"],
        "stop_reason": hold["reason"],
    }
    require(
        type(s["actual_D2_candidate"]) is bool
        and s["actual_D2_candidate"] == (s["D2_branch"] == "actual_D2_decision")
        and type(s["O1_observed"]) is bool
        and s["O1_observed"] == (s["D1_evidence"] in ("recorded_D1_dose", "assessable_no_D1_dose"))
        and (
            type(s["O2_observed_when_required"]) is bool
            if s["actual_D2_candidate"]
            else s["O2_observed_when_required"] is None
        )
    )
    pair = {EARLY_RASI: early, WITHHOLD_RASI: holding}
    return {
        "person_trial_id": key,
        "patient_id": patient,
        "index_roster": panel["index_roster"],
        "C0": panel["C0"],
        "L1": panel["L1"],
        "selected_numeric_candidates": {
            block: _selected_numeric(panel, block) for block in ("C0", "L1")
        },
        "quarantined": False,
        "original_source_pair": pair,
        "new_policy_pair": pair,
        "rebuilt_strategy_stops": stops,
        "rebuilt_selected_death_day_after_AKI": selected,
        "rebuilt_verified_index_span_after_AKI": s["verified_index_coverage_end_after_AKI"],
        "rebuilt_D2_branch": s["D2_branch"],
        "rebuilt_D2_in_index_hospital_at_start": s["D2_in_index_hospital_at_start"],
        "source_A1_recorded_state": A1[s["D1_evidence"]],
        "risk_set_memberships": {"actual_D2_decision_candidate": s["actual_D2_candidate"]},
        "O2_history_observed_when_required": s["O2_observed_when_required"],
        "full_index_live_exit_evidence": {
            "discharge_day": exit_,
            "strict_full_INDEX_live_exit_confirmed": live,
            "live_exit_contact_accepted": live,
        },
    }


def source_window(days, span, calendar, horizon):
    return ehr_window_end(
        {"SCr_specimen": [], "acute_admission": days},
        span,
        clinical_end=calendar,
        extension=30,
        horizon=horizon,
    )


def build_person(row, strategy, raw, name, horizon, ambulatory_days):
    roster = row["index_roster"]
    calendar = ADMINISTRATIVE_END_ORDINAL - roster["AKI_day"]
    ceiling = followup_days(roster["AKI_day"], horizon)
    span = strategy["verified_index_coverage_end_after_AKI"]
    selected = strategy["selected_death_day_after_AKI"]
    native_competes = name in FIXED
    clock = REVISED_OBSERVATION_CLOCKS.get(name)
    if clock:
        require(
            row["rebuilt_selected_death_day_after_AKI"] == selected
            and row["rebuilt_verified_index_span_after_AKI"] == span
        )
        nominal = endpoint_opportunity_end(clock, span, ambulatory_days, ceiling)
    else:
        nominal = ehr_window_end(
            strategy["validated_contact_days_after_AKI"],
            span,
            clinical_end=calendar,
            horizon=horizon,
            extension=30,
        )
    death = at(selected, nominal)
    nonfatal = at(raw["event_day"], ceiling)
    # Signals later than the accepted earliest death cannot be biological outcomes.
    if selected is not None and nonfatal is not None and nonfatal > selected:
        nonfatal = None
    native = at(raw.get("confirmed_native_intervention_day"), ceiling)
    if selected is not None and native is not None and native > selected:
        native = None
    live = None
    end = nominal
    index_only = name in SAFETY or name == "inpatient_rrt"
    if index_only:
        rel = roster["discharge_day"] - roster["AKI_day"]
        end = min(end, rel, span or 0)
        if row["full_index_live_exit_evidence"]["live_exit_contact_accepted"]:
            live = at(rel, ceiling)
        death = at(death, rel)
        require(nonfatal is None or nonfatal <= rel)
        if name in SAFETY:
            end = min(end, _daily_end(raw["observed_days"], end))
    elif name in CHRONIC:
        end = min(
            end,
            source_window(raw.get("outpatient_monitoring_days", []), None, calendar, horizon),
        )
    if set(raw.get("flags", ())) & _UNLOCALIZED:
        end = 0
    uncertain = raw.get("observation_uncertainty_day")
    if uncertain is not None:
        end = min(end, uncertain - 1)
    if clock:
        # Discard every type of terminal outside the same usable interval before
        # pairing events, judging dose order or building imputation auxiliaries.
        death, nonfatal, live, native = (at(day, end) for day in (death, nonfatal, live, native))
    status = (
        "administrative"
        if end == horizon
        else "administrative_calendar_end"
        if end == ceiling
        else "loss"
    )
    includes_death = name in ("mace", "main_make90", "mortality")
    target = earliest(nonfatal, death) if includes_death else nonfatal
    competing = None if includes_death else earliest(death, live, native if native_competes else None)
    cause = (
        None
        if competing is None
        else (
            "death"
            if competing == death
            else "live_discharge"
            if competing == live
            else "native_intervention"
        )
    )
    first = earliest(target, competing)
    tie = "not_same_day"
    if first is None:
        kind = None
    elif target == competing:
        tie = "target_before" if cause == "live_discharge" else "unclear"
        kind = "target" if tie == "target_before" else "unclear"
    else:
        kind = "target" if first == target else cause
    dose = strategy["first_qualifying_dose_day_after_AKI"]
    order = dict.fromkeys(ARMS, "unclear" if first is not None and first == dose else "not_same_day")
    # A composite occurs at its first component. A death before the dose
    # proves this ordering even when a second component shares the day. A
    # dose before death does not order that second component relative to dose.
    boundary = strategy["strategy_stops"][WITHHOLD_RASI]
    terminal_includes_death = (
        first is not None and first == death and (kind == "death" or includes_death)
    )
    if terminal_includes_death and dose == first and boundary is not None:
        proof = boundary["death_order"]
        require(proof in (None, "dose_first", "death_first"))
        if proof is not None:
            require(boundary["day"] == first and boundary["reason"] == "strategy_deviation")
            if proof == "death_first":
                order[WITHHOLD_RASI] = "target_before"
            elif nonfatal != first:
                order[WITHHOLD_RASI] = "dose_before"
    hist = {"H1": None, "H2": None}
    hold = strategy["first_withholding_disposition"]
    if first in (1, 2) and (
        hold["status"] == DEATH and first <= hold["day"] or order[WITHHOLD_RASI] == "target_before"
    ):
        hist["H1"] = True
        if first == 2:
            hist["H2"] = True
    assessment = name in ASSESS
    complete = raw.get("lab_assessment_complete") if assessment else raw["assessment_complete"]
    positive = raw.get("lab_assessment_positive") if assessment and complete else None
    independent = (
        assessment
        and first == horizon
        and (
            kind in ("death", "native_intervention")
            or includes_death
            and (death == first or raw.get("recorded_rrt_day") == first)
        )
    )
    if assessment and (
        clock is not None
        and end < horizon
        or selected is not None
        and selected < horizon
        or native is not None
        and native < horizon
    ):
        complete, positive = None, None
    return {
        **({"observation_clock": clock, "nominal_opportunity_end_day": nominal} if clock else {}),
        "risk_set": raw["risk_set"],
        "event_day": target,
        "competing_day": competing,
        "competing_kind": cause,
        "first_confirmed_nonfatal_target_day": nonfatal,
        "confirmed_live_discharge_day": live,
        "confirmed_native_intervention_day": native if native_competes else None,
        "terminal_evidence_day": first,
        "terminal_evidence_kind": kind,
        "target_death_order": tie,
        "terminal_treatment_order": order,
        "terminal_history_observed": hist,
        "observation_end_day": end,
        "observation_end_reason": status,
        "assessment_complete": complete,
        "assessment_positive": positive,
        "assessment_independent_terminal": bool(independent),
    }


def compile_evidence(
    rows, strategy, mace, kidney, safety, ambulatory_visits, *, core_only=False, expanded_analysis=False
):
    if expanded_analysis:
        require(not safety and CHRONIC.isdisjoint(kidney))
    if core_only:
        require(not kidney and not safety)
    for row in rows:
        key = row["person_trial_id"]
        row["rebuilt_independent_ambulatory_days_after_AKI"] = list(ambulatory_visits.get(key, []))
    definitions = {
        "mortality": (
            365,
            "Recorded death",
            lambda _key: {
                "risk_set": "eligible",
                "event_day": None,
                "assessment_complete": False,
            },
        )
    }
    for name, component in MACE.items():
        if core_only and component is not None:
            continue

        def get_mace(key, component=component):
            signals = mace[key]
            day = earliest(*signals.values()) if component is None else signals.get(component)
            return {
                "risk_set": "eligible",
                "event_day": day,
                "assessment_complete": False,
            }

        definitions[name] = (365, name, get_mace)
    if not core_only:
        for name, raw in kidney.items():
            definitions[name] = (raw["horizon"], raw["label"], raw["by_stay"].__getitem__)
    if not core_only and not expanded_analysis:
        for name, scope in SAFETY.items():
            definitions[name] = (365, name, safety[scope].__getitem__)
    evidence = {}
    diagnostic = {}
    for name, (h, label, get) in definitions.items():
        clock = REVISED_OBSERVATION_CLOCKS.get(name)
        people, reasons, assessment_status = {}, Counter(), Counter()
        for row in rows:
            key = row["person_trial_id"]
            raw, source = get(key), strategy[str(key)]
            item = build_person(
                row, source, raw, name, h, row["rebuilt_independent_ambulatory_days_after_AKI"]
            )
            people[str(key)] = item
            if expanded_analysis and name in ASSESS:
                # Descriptive counts only. Eligibility is decided before either strategy starts.
                assessment_status[(raw["risk_set"], raw["physiologic_assessment_status"])] += 1
                if name in FIXED and raw["baseline_native_intervention"]:
                    require(raw["risk_set"] == "excluded")
            if name not in ASSESS or raw["risk_set"] != "eligible":
                continue
            native = at(raw["confirmed_native_intervention_day"], h)
            if (
                raw["physiologic_assessment_status"]
                in {"same_day_order_unresolved", "final_day_order_unresolved"}
                and item["observation_end_day"] >= h
            ):
                # These values are observed but chronologically ambiguous. They cannot
                # establish a positive or a negative native assessment at the horizon.
                if (
                    item["terminal_evidence_day"] is None
                    or item["terminal_evidence_day"] >= h
                    and not item["assessment_independent_terminal"]
                ):
                    if expanded_analysis:
                        require(
                            item["assessment_complete"] is not True
                            and item["assessment_positive"] is None
                            and item["event_day"] is None
                        )
                    else:
                        reasons["ambiguous_order_of_terminal_laboratory_measurements"] += 1
            if raw["baseline_native_intervention"]:
                reasons["baseline_native_intervention_inside_clinical_risk_set"] += 1
            if name == "main_make90" and native is not None and raw.get("recorded_rrt_day") != native:
                if item["observation_end_day"] >= native and (
                    item["event_day"] is None or native < item["event_day"]
                ):
                    # Death or RRT establishes MAKE before/on D90 even after a transplant.
                    # A missing native assessment matters only for those followed to D90
                    # without an independently established composite event.
                    if not expanded_analysis or (
                        item["observation_end_day"] >= h and item["event_day"] is None
                    ):
                        reasons["non_RRT_native_intervention_precludes_only_laboratory_component"] += 1
            if (
                raw["physiologic_assessment_status"] == "krt_or_transplant_before_fixed_assessment"
                and native is None
                and item["observation_end_day"] >= h
                and not raw["baseline_native_intervention"]
            ):
                reasons["unresolved_native_intervention_at_fixed_assessment"] += 1
        if name in CHRONIC:
            # The eGFR algorithm dates positives and retains sampling days. It
            # does not adjudicate negative assessment trajectories through D365.
            reasons["serial_negative_outpatient_ascertainment_not_established"] = sum(
                p["risk_set"] == "eligible" and p["event_day"] is None for p in people.values()
            )
        blocked = [key for key, count in reasons.items() if count]
        supported = not blocked
        evidence[name] = {
            "outcome": name,
            "label": label,
            "horizon": h,
            "horizons": [30, 90, 180, 365] if name in MACE or name == "mortality" else [h],
            "mode": "fixed_assessment" if name in FIXED else "time_to_first",
            "includes_death": name in ("mortality", "mace", "main_make90"),
            "index_stay_only": name in SAFETY or name == "inpatient_rrt",
            "ascertainment_model_supported": supported,
            "ascertainment_assumption": (
                "insufficient"
                if not supported
                else "provided_endpoint_observation"
                if name in SAFETY or name in ASSESS
                else "working_EHR_recorded_event_process"
            ),
            "source_ascertainment_reasons": blocked,
            "administrative_end_inclusive": ADMINISTRATIVE_END.isoformat(),
            "people": people,
        }
        if clock:
            evidence[name]["observation_clock"] = clock
        if name in ASSESS:
            if expanded_analysis:
                evidence[name]["expanded_terminal_assessment"] = True
            evidence[name]["assessment_day"] = h
            if supported:
                evidence[name]["assessment_selection"] = "terminal_day_MAR_measured_history_v1"
        diagnostic[name] = {
            "baseline_counts": dict(Counter(p["risk_set"] for p in people.values())),
            "positive_endpoint_window": sum(
                p["risk_set"] == "eligible" and p["observation_end_day"] > 0 for p in people.values()
            ),
            "ascertainment_reasons": dict(reasons),
        }
        if expanded_analysis and name in ASSESS:
            diagnostic[name]["laboratory_status_by_baseline_risk_set"] = {
                risk: {
                    status: n
                    for (group, status), n in sorted(assessment_status.items())
                    if group == risk
                }
                for risk in sorted({group for group, status in assessment_status})
            }
        if clock:
            eligible = [p for p in people.values() if p["risk_set"] == "eligible"]
            diagnostic[name]["observation_clock"] = clock
            diagnostic[name]["nominal_opportunity_at_horizon"] = {
                str(day): sum(p["nominal_opportunity_end_day"] >= day for p in eligible)
                for day in evidence[name]["horizons"]
            }
    return evidence, diagnostic
