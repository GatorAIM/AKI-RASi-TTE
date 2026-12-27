from .medication_audit import AuditInputError


def _check(condition, message):
    if not condition:
        raise AuditInputError(message)


def _selected_history(cohort, pre, ward, doses):
    groups, last_record, last_dose = {}, {}, {}
    for stay in cohort.values():
        key = stay[0]
        if key in ward:
            groups[key] = "both" if key in pre else "inpatient_only"
            last_record[key] = last_dose[key] = ward[key]
        else:
            _check(key in pre, "Enrolled person lacks evidence before AKI.")
            groups[key] = "prior_only"
            last_record[key] = pre[key]
            if key in doses:
                last_dose[key] = doses[key]
    return groups, last_record, last_dose
