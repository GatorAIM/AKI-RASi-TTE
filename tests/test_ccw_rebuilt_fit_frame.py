from tte_acei_arb.ccw_exposure import COMPATIBLE, EARLY_RASI, WITHHOLD_RASI
from tte_acei_arb.ccw_rebuilt_fit_evidence import compile_evidence as compile_evidence


def strategy(*, death=None, dose=None, lab=(300,), admit=(), span=3):
    return {
        "person_trial_id": 1,
        "selected_death_day_after_AKI": death,
        "first_qualifying_dose_day_after_AKI": dose,
        "validated_contact_days_after_AKI": {
            "SCr_specimen": list(lab),
            "acute_admission": list(admit),
        },
        "verified_index_coverage_end_after_AKI": span,
        "strategy_stops": {WITHHOLD_RASI: None, EARLY_RASI: None},
        "first_withholding_disposition": {"status": COMPATIBLE, "day": 3},
    }


def raw(event=None, **kwargs):
    return dict(risk_set="eligible", event_day=event, assessment_complete=False, **kwargs)


def fixed(event=None, native=None, status="no_late_egfr"):
    return {
        **raw(event),
        "confirmed_native_intervention_day": native,
        "recorded_rrt_day": None,
        "baseline_native_intervention": False,
        "physiologic_assessment_status": status,
        "lab_assessment_complete": event is not None,
        "lab_assessment_positive": event is not None,
    }
