from math import isfinite
from statistics import fmean
from tte_acei_arb.ccw_d90_strata import cci_group
from tte_acei_arb.ccw_expanded_fit_frame import SCAN_BLOCK, _person_blocks
from tte_acei_arb.ccw_kidney_measurements import scan_ccw_kidney_measurements
from tte_acei_arb.ccw_rebuilt_fit_evidence import require
from tte_acei_arb.formal_egfr import AT_LEAST_30, BELOW_30, UNRESOLVED, formal_baseline_egfr
from tte_acei_arb.rough_aki import NUMERIC_TOLERANCE


def _roster(rows):
    cohort, by_id = {}, {}
    for row in rows:
        patient, key, stay = row["patient_id"], row["person_trial_id"], row["index_roster"]
        site, encounter = stay["source"], stay["encounter"]
        admit, discharge, onset = stay["admission_day"], stay["discharge_day"], stay["AKI_day"]
        require(
            all(isinstance(x, str) and x.strip() for x in (patient, site, encounter))
            and type(key) is int
            and 1 <= key <= 2**63 - 1
            and key not in by_id
            and patient not in cohort
            and all(type(x) is int for x in (admit, discharge, onset))
            and 1 <= admit <= onset < discharge <= 3652059
        )
        cohort[patient] = (key, site, encounter, admit, discharge, onset, None)
        by_id[key] = row
    require(bool(cohort))
    return cohort, by_id


def _stage(signal, reference):
    """Fixed onset signal, as in rough_aki._prepare_signals with protocol_pilot=True."""
    require(all(type(x) in (int, float) and isfinite(x) and x > 0 for x in (signal, reference)))
    if signal + NUMERIC_TOLERANCE >= min(4.0, 3 * reference):
        return 3
    return 2 if signal + NUMERIC_TOLERANCE >= 2 * reference else 1


def _outpatient_references(rows, connection, *, emit=None):
    """Preserve the original 48-hour/7-day AKI detection, including onset day.

    Outpatient SCr can come from any linked provider. Each specimen must agree
    with DX on patient, source, encounter, day and ambulatory setting, using
    exactly the formal renal evidence code. No follow-up points enter this audit.
    """
    cohort, by_id = _roster(rows)
    any_scr, ambiguous, repeated, repeat_days = set(), set(), set(), set()
    means = {}
    for block in _person_blocks(cohort, SCAN_BLOCK):
        baseline = {s[0]: by_id[s[0]]["C0"] for s in block.values()}
        points, _ = scan_ccw_kidney_measurements(connection, block, baseline)
        require(points.keys() == baseline.keys())
        for key, _, _, admit, _, onset, _ in block.values():
            # The extraction window is relative to admission, but stored offsets
            # are relative to onset. Apply the 7-day washout on the admission clock.
            history = [p for p in points[key]["history"] if 7 <= admit - (onset + p["day"]) <= 365]
            if history:
                any_scr.add(key)
            outpatient = [p for p in history if p["outpatient"]]
            if not outpatient:
                if any(p["context"] in ("mixed", "unresolved") for p in history):
                    ambiguous.add(key)
                continue
            means[key] = fmean(p["scr"] for p in outpatient)
            if len(outpatient) > 1:
                repeated.add(key)
            if len({p["day"] for p in outpatient}) > 1:
                repeat_days.add(key)
        del points

    measured = set(means)
    egfr = formal_baseline_egfr(
        connection,
        [(s[0], patient, s[3], means[s[0]]) for patient, s in cohort.items() if s[0] in measured],
    )
    require(egfr.keys() == measured and repeat_days <= repeated <= measured <= any_scr)
    retained = {k for k in measured if egfr[k].status == AT_LEAST_30}
    stage_up, stage_down = set(), set()
    replacements = {}
    for key, mean in means.items():
        c0 = by_id[key]["C0"]
        signal, stage = c0["aki_scr"], c0["aki_stage"]
        require(c0["baseline_egfr"] >= 30 and _stage(signal, c0["baseline_scr"]) == stage)
        alternative = _stage(signal, mean)
        if key in retained:
            replacements[key] = dict(
                baseline_scr=mean, baseline_egfr=egfr[key].value, aki_stage=alternative
            )
        if alternative > stage:
            stage_up.add(key)
        elif alternative < stage:
            stage_down.add(key)

    # The private replacements are consumed only by S4. The audit emits counts only.
    if emit is None:
        return measured, replacements

    # Within-column protection refines partitions in display order. Prioritize
    # clinical reclassification over measurement frequency and context.
    community = {s[0] for s in cohort.values() if s[5] - s[3] <= 1}
    emit("At least 1 verified outpatient SCr, 7-365 days before admission", measured)
    emit("Community-acquired AKI with verified outpatient SCr", community & measured)
    emit("Hospital-acquired AKI with verified outpatient SCr", measured - community)
    emit("Outpatient mean SCr yields baseline eGFR at least 30", retained)
    emit(
        "Outpatient mean SCr yields baseline eGFR below 30",
        {k for k in measured if egfr[k].status == BELOW_30},
    )
    emit("Higher AKI stage with outpatient mean, all with outpatient SCr", stage_up)
    emit("Lower AKI stage with outpatient mean, all with outpatient SCr", stage_down)
    emit("Stage changed and alternative baseline eGFR at least 30", retained & (stage_up | stage_down))
    emit(
        "Outpatient mean SCr yields unresolved baseline eGFR",
        {k for k in measured if egfr[k].status == UNRESOLVED},
    )
    emit("Any valid SCr, all settings, 7-365 days before admission", any_scr)
    emit("SCr but no verified outpatient point, some context uncertain", ambiguous)
    emit("Exactly 1 outpatient SCr measurement", measured - repeated)
    emit("At least 2 outpatient SCr measurements", repeated)
    emit("Outpatient SCr on at least 2 distinct dates", repeat_days)


def audit_scr(cfg, rows, connection, emit):
    _outpatient_references(rows, connection, emit=emit)


def _visit_history(rows, connection, *, emit=None):
    """Count distinct days of concordant AV/OA contacts within the index source.

    All versions of each visit key are checked before any date restriction.
    A repeated diagnosis, second visit on one date or visit outside this
    source cannot supply a second day. An AV/OA visit can be verified from
    either diagnosis or readmission records. Dates absent from both extracts
    or rejected for conflicting evidence are not counted. These counts are
    lower bounds on documented continuity, not measures of death capture.
    """
    cohort, by_id = _roster(rows)
    # Use the nullable archived score, not the zero-filled model feature.
    assessable = {
        k for k, row in by_id.items() if cci_group(row["C0"]["cci_no_age"]) != "cci_unassessable"
    }
    roster = [(patient, *s[:4]) for patient, s in cohort.items()]
    connection.execute(
        """CREATE OR REPLACE TEMP TABLE _m1_history_roster AS
        SELECT unnest(?::VARCHAR[]) AS patient, unnest(?::BIGINT[]) AS stay_key,
               unnest(?::VARCHAR[]) AS source, unnest(?::VARCHAR[]) AS index_encounter,
               unnest(?::INTEGER[]) AS admission""",
        [list(c) for c in zip(*roster, strict=True)],
    )
    counts = connection.execute("""
        WITH encounters AS (
            SELECT patient, source, encounter, admit_day, enc_type FROM rough_dx
            UNION ALL
            SELECT patient, source, encounter, admit_day, enc_type FROM rough_readmissions
        ), verified AS (
            SELECT c.stay_key, c.admission - min(v.admit_day) AS lag_days
            FROM encounters v JOIN _m1_history_roster c USING (patient, source)
            WHERE trim(v.encounter) <> '' AND v.encounter <> c.index_encounter
            GROUP BY c.stay_key, c.admission, v.encounter
            HAVING count(v.admit_day) = count(*) AND min(v.admit_day) = max(v.admit_day)
               AND min(v.admit_day) >= 1
               AND count(v.enc_type) = count(*) AND min(v.enc_type) = max(v.enc_type)
               AND min(v.enc_type) IN ('AV', 'OA')
        )
        SELECT stay_key, count(DISTINCT lag_days), count(DISTINCT lag_days) FILTER (WHERE lag_days > 30)
        FROM verified WHERE lag_days BETWEEN 1 AND 365 GROUP BY stay_key
        """).fetchall()
    once = {k for k, n, _ in counts if n == 1}
    twice = {k for k, n, _ in counts if n >= 2}
    remote = {k for k, _, n in counts if n >= 1}
    require(len(counts) == len(once | twice) and (once | twice) <= by_id.keys())
    included = twice & remote
    if emit is None:
        return included

    none = set(by_id) - once - twice
    emit("At least 2 same-source outpatient dates, 1-365 days before admission", twice)
    emit("No verified same-source outpatient date, 1-365 days before admission", none)
    emit(
        "CCI assessable and at least 2 same-source outpatient dates, 1-365 days before admission",
        twice & assessable,
    )
    emit(
        "CCI unassessable and no verified same-source outpatient date, 1-365 days before admission",
        none - assessable,
    )
    emit("At least 2 annual dates with at least 1 more than 30 days before admission", included)
    emit("Exactly 1 same-source outpatient date, 1-365 days before admission", once)
    emit("At least 1 same-source outpatient date, 31-365 days before admission", remote)
    emit(
        "At least 2 same-source outpatient dates, 31-365 days before admission",
        {k for k, _, n in counts if n >= 2},
    )


def audit_visits(cfg, rows, connection, emit):
    _visit_history(rows, connection, emit=emit)
