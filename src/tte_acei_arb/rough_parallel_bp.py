from collections import Counter
from .clinical_text import SURROGATE_PATTERN
from .medication_audit import clock_category, missing, parse_date
from .rough_inputs import number

_FIELDS = (
    "ID",
    "MASKED_SOURCE",
    "ENCOUNTERID",
    "MEASURE_DATE",
    "MEASURE_TIME",
    "VITALID",
    "SYSTOLIC",
    "DIASTOLIC",
)
_AKI_PATHS = ("observed_dynamic", "presumed_historical")
_PATIENT_CATEGORIES = (
    "repeated_low_supported",
    "low_evidence_repeat_unconfirmed",
    "usable_sbp_without_low_evidence",
    "d0_observation_unresolved",
    "no_linked_d0_observation",
)
_PATIENT_FLAGS = (
    "linked_d0_row",
    "unresolved_link_or_date",
    "usable_sbp_without_vital_id",
    "low_sbp_candidate",
    "low_sbp_without_reliable_clock",
    "low_sbp_without_vital_id",
    "low_sbp_admission_order_unresolved",
    "conflicting_vital_id",
)


def _readable(value, field, counts):
    if not value.isascii() and SURROGATE_PATTERN.search(value):
        counts[f"unreadable_{field}"] += 1
        return None
    return value.strip()


def _clock_minute(value):
    if value is None:
        return None, "unreadable"
    category = clock_category(value)
    if category != "valid_other":
        return None, category
    hour, minute, *_ = value.split(":")
    return 60 * int(hour) + int(minute), category


class _StayEvidence:
    __slots__ = ("by_vital_id", "flags")

    def __init__(self):
        self.by_vital_id = {}
        self.flags = set()

    def observe(self, vital_id, minute, sbp, dbp, admissible, counts):
        if vital_id is None:
            if admissible and sbp is not None:
                self.flags.add("usable_sbp_without_vital_id")
            return
        fact = (minute, sbp, dbp, admissible)
        if vital_id not in self.by_vital_id:
            self.by_vital_id[vital_id] = fact
        elif self.by_vital_id[vital_id] == fact:
            counts["repeated_normalized_vital_rows"] += 1
        else:
            self.by_vital_id[vital_id] = None
            self.flags.add("conflicting_vital_id")
            counts["rows_with_conflicting_vital_id"] += 1

    def summarize(self, totals):
        usable = "usable_sbp_without_vital_id" in self.flags
        low_minutes = set()
        for fact in self.by_vital_id.values():
            if fact is None:
                continue
            minute, sbp, _, admissible = fact
            if admissible and sbp is not None:
                usable = True
                if sbp < 90 and minute is not None:
                    low_minutes.add(minute)
        for flag in self.flags:
            totals[f"patients_with_{flag}"] += 1
        totals["patients_with_usable_linked_sbp"] += int(usable)
        totals["patients_with_one_reliable_low_minute"] += int(len(low_minutes) == 1)
        if len(low_minutes) >= 2:
            totals["repeated_low_supported"] += 1
        elif "low_sbp_candidate" in self.flags:
            totals["low_evidence_repeat_unconfirmed"] += 1
        elif usable:
            totals["usable_sbp_without_low_evidence"] += 1
        elif self.flags & {"linked_d0_row", "unresolved_link_or_date"}:
            totals["d0_observation_unresolved"] += 1
        else:
            totals["no_linked_d0_observation"] += 1


def _observe_d0(record, positions, stay, evidence, counts):
    stay_key, source, encounter, admit_day, _, d0, admit_second = stay
    source_value = _readable(record[positions[1]], "MASKED_SOURCE", counts)
    encounter_value = _readable(record[positions[2]], "ENCOUNTERID", counts)
    if (
        not missing(source_value)
        and source_value != source
        or not missing(encounter_value)
        and encounter_value != encounter
    ):
        counts["other_stay_key_rows"] += 1
        return
    date_value = _readable(record[positions[3]], "MEASURE_DATE", counts)
    day, date_status = parse_date(date_value)
    if day is not None and day.toordinal() != d0:
        counts["outside_d0_rows"] += 1
        return
    if day is None or missing(source_value) or missing(encounter_value):
        counts["link_or_date_unresolved_rows"] += 1
        if day is None:
            counts[f"measure_date_{'unreadable' if date_value is None else date_status}_rows"] += 1
        if stay_key not in evidence:
            evidence[stay_key] = _StayEvidence()
        evidence[stay_key].flags.add("unresolved_link_or_date")
        return

    counts["exact_d0_rows"] += 1
    if stay_key not in evidence:
        evidence[stay_key] = _StayEvidence()
    state = evidence[stay_key]
    clock, vital_id, sbp_value, dbp_value = (
        _readable(record[index], field, counts)
        for index, field in zip(positions[4:], _FIELDS[4:], strict=True)
    )
    minute, clock_status = _clock_minute(clock)
    counts[f"clock_{clock_status}_rows"] += 1
    admitted = admit_second // 60 if admit_second else None
    before_admission = (
        d0 == admit_day and admitted is not None and minute is not None and minute < admitted
    )
    admission_order_unresolved = (
        d0 == admit_day
        and not before_admission
        and (admitted is None or minute is None or minute == admitted)
    )
    if before_admission:
        counts["known_before_admission_rows"] += 1
    else:
        state.flags.add("linked_d0_row")
    if admission_order_unresolved:
        counts["admission_order_unresolved_rows"] += 1

    sbp, dbp = number(sbp_value), number(dbp_value)
    if sbp is None or sbp <= 0:
        counts["missing_or_invalid_sbp_rows"] += 1
        sbp = None
    elif dbp_value is None:
        counts["unreadable_dbp_pair_unresolved_rows"] += 1
        sbp = None
    elif dbp is not None and dbp >= sbp:
        counts["positive_dbp_at_least_sbp_rows"] += 1
        sbp = None

    vital_id = None if missing(vital_id) else vital_id
    if vital_id is None:
        counts["vital_id_missing_or_unreadable_rows"] += 1
    admissible = not (before_admission or admission_order_unresolved)
    if sbp is not None and sbp < 90 and not before_admission:
        counts["low_sbp_candidate_rows"] += 1
        state.flags.add("low_sbp_candidate")
        if minute is None:
            state.flags.add("low_sbp_without_reliable_clock")
        if vital_id is None:
            state.flags.add("low_sbp_without_vital_id")
        if admission_order_unresolved:
            state.flags.add("low_sbp_admission_order_unresolved")
    state.observe(vital_id, minute, sbp, dbp, admissible, counts)


def _patient_summary(cohort, evidence, path_by_stay, *, patient_status=None):
    template = dict.fromkeys(
        (
            *_PATIENT_CATEGORIES,
            *(f"patients_with_{name}" for name in _PATIENT_FLAGS),
            "patients_with_usable_linked_sbp",
            "patients_with_one_reliable_low_minute",
            "cohort_patients",
        ),
        0,
    )
    totals = Counter(template)
    groups = {path: Counter(template) for path in _AKI_PATHS} if path_by_stay is not None else None
    for stay in cohort.values():
        stay_key = stay[0]
        state = evidence.get(stay_key)
        counts = Counter(cohort_patients=1)
        if state is None:
            counts["no_linked_d0_observation"] = 1
        else:
            state.summarize(counts)
        if patient_status is not None:
            category = next(name for name in _PATIENT_CATEGORIES if counts[name])
            patient_status(
                stay_key, category, frozenset(state.flags) if state is not None else frozenset()
            )
        totals.update(counts)
        if groups is not None:
            groups[path_by_stay[stay_key]].update(counts)
    result = {"patient_counts": dict(totals)}
    if groups is not None:
        result["by_aki_path"] = [{"aki_path": path, **counts} for path, counts in groups.items()]
    return result
