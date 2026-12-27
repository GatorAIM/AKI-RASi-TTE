from collections import Counter
from table1_comed_vocabulary import CLASSES

SECTION = "Concomitant medications on day 0"
NO_RECORD = "No verified day 0 administration record"
FLAGGED = "Day 0 medication ascertainment flagged"


def append_medication_rows(table, rows, histories):
    if set(histories) != {r["person_trial_id"] for r in rows}:
        raise ValueError("Medication roster mismatch.")
    items = [histories[r["person_trial_id"]] for r in rows]
    for label in CLASSES:
        table.count(SECTION, label, [label in h.documented for h in items])
    table.count(SECTION, NO_RECORD, [not h.witnessed for h in items])
    table.count(SECTION, FLAGGED, [bool(h.flags) or not h.witnessed for h in items])
    result = {}
    for key, indices in table.indices.items():
        flags = Counter(reason for i in indices for reason in items[i].flags)
        result[key] = {
            "person_trials": len(indices),
            "no_verified_D0_AMED_record": sum(not items[i].witnessed for i in indices),
            "flags": dict(sorted(flags.items())),
            "candidate_class_or_route_unresolved_without_confirmed_class": {
                label: sum(
                    label in items[i].uncertain and label not in items[i].documented for i in indices
                )
                for label in CLASSES
            },
        }
    return result
