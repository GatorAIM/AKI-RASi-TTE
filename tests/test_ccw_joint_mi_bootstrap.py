import test_ccw_analysis_features as frames
import test_ccw_point_weight_decomposition as fits


def population(*, missing=False):
    rows = []
    for key in range(1, 18):
        dose = 2 if key <= 6 else None if key <= 12 else 1
        row = frames.row(key, required=key <= 12, quarantine=key == 17)
        row.update(
            fits.row(
                key,
                dose=dose,
                death=100 if key == 1 else 200 if key == 13 else None,
                quarantine=key == 17,
            )
        )
        row["zero_followup_at_D1_start"] = False
        person = row["person_observation_by_horizon"]["365"]
        person.update(
            exact_death_event=person["source_resolved_exact_death_day_after_AKI"] is not None,
            death_timing_unresolved=False,
        )
        if missing and key % 2:
            row["selected_numeric_candidates"]["C0"]["candidate_values"]["BP"] = None
        if missing and key == 3:
            row["selected_numeric_candidates"]["L1"]["candidate_values"]["potassium"] = None
        rows.append(row)
    return rows
