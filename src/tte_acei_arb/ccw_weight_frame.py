import math
from .medication_audit import AuditInputError

_STATS = {"BP": "mean", "potassium": "maximum", "SCr": "maximum"}


def _require(value, message="Candidate weight-frame inputs do not reconcile."):
    if not value:
        raise AuditInputError(message)


def _selected_numeric(panel, block):
    suffix = "D0" if block == "C0" else "D1"
    values, latest, complete = {}, {}, {}
    for name, statistic in _STATS.items():
        item = panel[block][f"{name}_{suffix}"]
        n = item["validated_measurement_facts"]
        summaries = [item[k] for k in ("minimum", "mean", "maximum")]
        positive = lambda v: type(v) in (int, float) and math.isfinite(v) and v > 0
        _require(
            type(n) is int
            and n >= 0
            and (
                n == 0
                and summaries == [None] * 3
                or n > 0
                and all(positive(v) for v in summaries)
                and summaries[0] <= summaries[1] <= summaries[2]
            )
        )
        value = item[statistic]
        last = item["latest"]
        _require(last is None or positive(last) and summaries[0] <= last <= summaries[2])
        values[name], latest[name], complete[name] = value, last, not bool(item["flags"])
    return {
        "candidate_values": values,
        "latest_comparison_values": latest,
        "value_available": {k: v is not None for k, v in values.items()},
        "without_incompleteness_flags": complete,
        "all_three_available": all(v is not None for v in values.values()),
        "all_three_available_without_flags": all(
            v is not None and complete[k] for k, v in values.items()
        ),
        "all_three_latest_available": all(v is not None for v in latest.values()),
    }
