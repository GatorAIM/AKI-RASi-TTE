CARDIAC_HORIZONS = (30, 90, 180, 365)
INVENTORY = {
    "mortality": CARDIAC_HORIZONS,
    "mace": CARDIAC_HORIZONS,
    "mace_mi": CARDIAC_HORIZONS,
    "mace_stroke": CARDIAC_HORIZONS,
    "mace_heart_failure": CARDIAC_HORIZONS,
    "main_make90": (90,),
    "documented_rrt_d90": (90,),
    "persistent_dysfunction_d90": (90,),
    "supporting_egfr_low_d30": (30,),
    "supporting_egfr_low_d90": (90,),
    "inpatient_rrt": (365,),
    "incident_ckd_or_kidney_failure_d365": (365,),
    "ckd_progression_or_kidney_failure_d365": (365,),
    "kidney_failure_d365": (365,),
    "incident_ckd_d365": (365,),
    "egfr_decline_40_d365": (365,),
    "safety_blood_pressure": (365,),
    "safety_vasopressor": (365,),
    "safety_hemodynamic": (365,),
    "safety_potassium": (365,),
}
OUTPATIENT_CLOCK = "prospective_index_then_ambulatory_k30_v1"
INDEX_CLOCK = "verified_index_span_v1"
REVISED_OBSERVATION_CLOCKS = {
    name: OUTPATIENT_CLOCK
    for name in (
        "mace",
        "mace_mi",
        "mace_stroke",
        "mace_heart_failure",
        "documented_rrt_d90",
        "main_make90",
    )
}
