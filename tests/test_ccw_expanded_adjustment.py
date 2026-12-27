from test_ccw_rebuilt_fits import fixture


def expanded_fixture():
    rows, evidence = fixture()
    add_history(rows)
    return rows, evidence


def add_history(rows):
    for row in rows:
        c0 = row["C0"]
        gap = c0["admission_to_AKI_days"]
        group = ("prior_only", "both", "inpatient_only")[row["person_trial_id"] % 3]
        if not gap:
            group = "prior_only"
        c0.update(
            eligibility_group=group,
            days_since_rasi_evidence=gap + 2 if group == "prior_only" else 1,
            cci_no_age=(None, 0, 1, 5)[row["person_trial_id"] % 4],
        )
