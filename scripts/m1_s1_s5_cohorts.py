from m1_feasibility_history import _outpatient_references, _visit_history
from tte_acei_arb.ccw_m1_features import POA
from tte_acei_arb.ccw_rebuilt_fit_evidence import require

POA_DOMAINS = ("poa_sepsis", "poa_dnr", "poa_palliative")
OTHER = "missing_or_other"


def _care(scenario, rows):
    selected = []
    for row in rows:
        raw = row["m1_covariates"]
        require(all(raw[k] in POA for k in POA_DOMAINS))
        if scenario == "S1":
            # Identical to the feasibility POA Y stratum. A Y/N conflict within
            # one domain is not an explicit Y. A Y in the other still qualifies.
            if raw["poa_dnr"] != "Y" and raw["poa_palliative"] != "Y":
                selected.append(row)
        else:
            # Collapse before the MI contrasts and risk-set encoders are built.
            values = {k: "Y" if raw[k] == "Y" else OTHER for k in POA_DOMAINS}
            selected.append({**row, "m1_covariates": {**raw, **values}})
    return selected


def select_cohort(scenario, rows, connection):
    """Apply one scenario directly to the archived D1 roster before fitting.

    Reuse the feasibility screens. S4 can remove original participants at the
    eGFR gate but cannot recover upstream exclusions. Preserve both the rolling
    AKI onset date and original D0 SCr signal. Only preadmission dates qualify
    in S3–S5, after checking all versions of record identities. Unchanged
    parts of the input are shared and treated as read-only.
    """
    require(
        scenario in ("S1", "S2", "S3", "S4", "S5")
        and len(rows) > 0
        and len({r["person_trial_id"] for r in rows}) == len(rows)
        and len({r["patient_id"] for r in rows}) == len(rows)
    )
    if scenario in ("S1", "S2"):
        return _care(scenario, rows)
    require(connection is not None)
    if scenario == "S5":
        members = _visit_history(rows, connection)
        return [row for row in rows if row["person_trial_id"] in members]

    measured, replacements = _outpatient_references(rows, connection)
    if scenario == "S3":
        return [row for row in rows if row["person_trial_id"] in measured]
    # S4 updates only the reference, the unrounded admission-age CKD-EPI
    # eGFR, and the stage at the original onset. M1 uses eGFR and stage.
    return [
        {**row, "C0": {**row["C0"], **replacements[row["person_trial_id"]]}}
        for row in rows
        if row["person_trial_id"] in replacements
    ]
