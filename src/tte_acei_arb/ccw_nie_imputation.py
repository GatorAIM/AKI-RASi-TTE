from . import ccw_m1_features as m1
from .ccw_analysis_features import MI_TARGET_L1, _flatten, _numeric_value
from .ccw_secondary_imputation import _hazards
from .medication_audit import AuditInputError


def _require(value):
    if not value:
        raise AuditInputError("Daily-trial mortality MI input or draw failed verification.")


def _histories(rows, daily_status, d2):
    """Construct the original-person matrix without reusing CCW's opposite D2 membership."""
    ids = [r["person_trial_id"] for r in rows]
    _require(
        ids
        and all(type(k) is int and k > 0 for k in ids)
        and len(set(ids)) == len(ids)
        and set(ids) == set(daily_status)
        and d2 <= set(ids)
    )
    flat, auxiliaries, records = {}, {}, {}
    validation_rows = []
    for row in rows:
        key = row["person_trial_id"]
        status = daily_status[key]
        _require(
            row["quarantined"] is False
            and set(status) == {1, 2}
            and all(v is None or type(v) is bool for v in status.values())
            and (key not in d2 or status[1] is True)
        )
        # _flatten supplies the published C0 feature definitions and numeric flags.
        # Its CCW-only branch assumes D1 nontreatment, so extract L1 independently.
        baseline_only = {**row, "risk_set_memberships": {"actual_D2_decision_candidate": False}}
        item, _, _ = _flatten(baseline_only, 0.0)
        _require(
            {"cci_no_age", "cci_unassessable", "eligibility_group", "days_since_rasi_evidence"}
            <= item.keys()
        )
        if key in d2:
            for name, field in zip(MI_TARGET_L1, ("BP", "potassium", "SCr"), strict=True):
                item[name], _ = _numeric_value(row, "L1", field)
            if "m1_covariates" in row:
                m1.add_m1(row, item, lag=True)
        flat[key] = item
        validation_rows.append(
            {
                "person_trial_id": key,
                "risk_set_memberships": {"actual_D2_decision_candidate": key in d2},
            }
        )
        # Clip the original symmetric EHR observation window at each person's
        # last relevant outcome day (D1+89 or D2+89), retaining observed deaths only.
        person = row["person_observation_by_horizon"]["365"]
        end = person["observation_end_day_after_AKI"]
        death = person["source_resolved_exact_death_day_after_AKI"]
        _require(
            type(end) is int
            and 0 <= end <= 365
            and type(person["exact_death_event"]) is bool
            and (death is not None) == person["exact_death_event"]
            and (death is None or type(death) is int and 1 <= death == end)
            and (key not in d2 or end >= 2)
        )
        end = min(end, 91 if key in d2 else 90)
        event = death is not None and death <= end
        records[key] = {
            "followup_end_day": end,
            "first_terminal_day": death if event else None,
            "first_terminal_type": "target" if event else None,
        }
        auxiliaries[key] = {
            "aux_death": int(event),
            "aux_followup": end,
            "aux_D1_dose": int(status[1] is True),
            "aux_D1_assessable": int(status[1] is not None),
        }
        if key in d2:
            auxiliaries[key].update(
                aux_D2_dose=int(status[2] is True), aux_D2_assessable=int(status[2] is not None)
            )
    hazard = _hazards(records, 91)
    for key in ids:
        auxiliaries[key]["aux_death_hazard"] = hazard[key]["target"]
    return validation_rows, flat, auxiliaries
