from bisect import bisect_right
from math import ceil, floor, isfinite
import re
from tte_acei_arb.ccw_m1_features import BASE_CATEGORIES, LAG_CATEGORIES, MEDICATIONS

GROUPS = ("endpoint_D2_required", "endpoint_C0_only")
PAIRS = {"D0": ("sbp0", "sbp_min_d0"), "D1": ("sbp1", "sbp_min_d1")}
LABELS = ("mean", "minimum")
MIN_CELL = 5
QUANTILES = (1, 5, 25, 50, 75, 95, 99)
CUTS = (1, 40, 60, 90, 180, 250, 300)
CUT_PRIORITY = (90, 60, 180, 40, 250, 1, 300)
CATEGORIES = {"sex", "year", "stage", "eligibility_group", *BASE_CATEGORIES, *LAG_CATEGORIES}
INDICATORS = {
    "ht",
    "dm",
    "hf",
    "ascvd",
    "dx_opportunity",
    "cci_unassessable",
    "med0_acei",
    "med0_arb",
    "med0_arni",
    "med0_unknown",
    *MEDICATIONS,
}
POLICY = {
    "unit": "mm Hg",
    "original_observations": "both SBP measurements recorded",
    "imputed": "both originally missing; one distribution for each completed dataset",
    "quantiles": "linear interpolation rounded to 5 mm Hg (values rounding to zero marked <2.5); both tails must contain at least 5 people",
    "range": "outer occupied histogram bands; exact individual minimum and maximum withheld",
    "histogram": "descriptive cutoffs only, in mm Hg; adjacent bins combined for small cells",
    "support": "paired SBP observed versus missing within each binary clinical predictor contrast (0/1); "
    "observed counts indicate information in the model population, not a matching algorithm",
    "suppression": "positive cells below 5 and complementary counts protected",
}


def _check(condition):
    if not condition:
        raise ValueError("Invalid input to aggregate SBP pilot report.")


def _small(n):
    return 0 < n < MIN_CELL


def _guarded_partition(counts):
    if any(_small(n) for n in counts.values()):
        return {"status": "suppressed"}
    return {"status": "available", **counts}


def _bands(values):
    counts = [0] * (len(CUTS) + 1)
    for value in values:
        counts[bisect_right(CUTS, value)] += 1

    def split(lo, hi):
        total = sum(counts[lo:hi])
        for cutoff in CUT_PRIORITY:
            mid = CUTS.index(cutoff) + 1
            if lo < mid < hi:
                left = sum(counts[lo:mid])
                if not _small(left) and not _small(total - left):
                    return split(lo, mid) + split(mid, hi)
                # Withhold subdivisions across this boundary if they could reveal a small cell.
                break
        lower = CUTS[lo - 1] if lo else None
        upper = CUTS[hi - 1] if hi <= len(CUTS) else None
        return [{"lo_inclusive": lower, "hi_exclusive": upper, "n": total}]

    return split(0, len(counts))


def _distribution(values):
    n = len(values)
    if not n:
        return {"status": "empty", "n": 0}
    if _small(n):
        return {"status": "suppressed"}
    values = sorted(values)
    _check(all(isfinite(v) and v > 0 for v in values))
    quantiles = {}
    for q in QUANTILES:
        position = (n - 1) * q / 100
        left, right = floor(position), ceil(position)
        if min(left + 1, n - right) >= MIN_CELL:
            v = values[left] + (values[right] - values[left]) * (position - left)
            quantiles[f"P{q:02}"] = "<2.5" if v < 2.5 else max(5, round(v / 5) * 5)
    histogram = _bands(values)
    return {
        "status": "available",
        "n": n,
        "quantiles_mmHg_rounded5": quantiles,
        "histogram": histogram,
        "histogram_resolution": "pooled_for_disclosure"
        if len(histogram) < len(CUTS) + 1
        else "all_cutoffs",
    }


def _pair_mask(inputs, fields):
    mean, low = fields
    mask = []
    for row in inputs:
        a, b = row[mean], row[low]
        _check((a is None) == (b is None) and (a is None or isfinite(a) and isfinite(b) and 0 < b <= a))
        mask.append(a is not None)
    return mask


def _support(inputs, mask, binary_columns):
    result = []
    for name, domain in binary_columns.items():
        if domain not in INDICATORS | CATEGORIES:
            continue
        _check(
            name == domain
            and name in INDICATORS
            or domain in CATEGORIES
            and bool(re.fullmatch(r"mi_(?:lag_)?cat_[0-9]+", name))
        )
        cells = {"zero_observed": 0, "zero_missing": 0, "one_observed": 0, "one_missing": 0}
        for row, observed in zip(inputs, mask, strict=True):
            value = row[name]
            _check(value in (0, 1))
            key = ("one" if value else "zero") + ("_observed" if observed else "_missing")
            cells[key] += 1
        result.append({"domain": domain, "contrast": name, **_guarded_partition(cells)})
    # Releasing the other contrasts of a categorical field can reveal its
    # suppressed category by subtraction. Withhold the full domain in that case.
    withheld = {
        r["domain"] for r in result if r["domain"] in CATEGORIES and r["status"] == "suppressed"
    }
    return [
        {"domain": r["domain"], "contrast": r["contrast"], "status": "suppressed"}
        if r["domain"] in withheld
        else r
        for r in result
    ]


def _summaries(inputs, fields, selected):
    return {
        label: _distribution([r[field] for r, keep in zip(inputs, selected, strict=True) if keep])
        for label, field in zip(LABELS, fields, strict=True)
    }


class PilotReport:
    def __init__(self):
        self.groups = {}

    def observe(self, group, phase, inputs, completed, quality, binary_columns):
        _check(group in GROUPS and phase in ("before", "after"))
        if phase == "before":
            _check(group not in self.groups and completed is None and quality is None)
            public = {"days": {}}
            self.groups[group] = public
        else:
            _check(group in self.groups and completed is not None and len(completed) == 5)
            public = self.groups[group]
            _check(all(len(draw) == len(inputs) for draw in completed))
            _check(
                all(
                    all(
                        row["person_trial_id"] == old["person_trial_id"]
                        for row, old in zip(draw, inputs, strict=True)
                    )
                    for draw in completed
                )
            )
        for day, fields in PAIRS.items():
            if day == "D1" and group == "endpoint_C0_only":
                _check(all(all(row.get(key) is None for key in fields) for row in inputs))
                if phase == "after":
                    _check(
                        all(
                            all(all(row.get(key) is None for key in fields) for row in draw)
                            for draw in completed
                        )
                    )
                public["days"][day] = {"status": "structural_not_applicable"}
                continue
            mask = _pair_mask(inputs, fields)
            observed = sum(mask)
            missing = len(inputs) - observed
            if phase == "before":
                counts = _guarded_partition({"observed": observed, "missing": missing})
                if counts["status"] != "available":
                    public["days"][day] = counts
                    continue
                public["days"][day] = {
                    "status": "available",
                    "pair_counts": counts,
                    "observed": _summaries(inputs, fields, mask),
                    "imputed_draws": [],
                    "covariate_support": _support(inputs, mask, binary_columns),
                }
                continue
            entry = public["days"][day]
            missing_mask = [not keep for keep in mask]
            for i, draw in enumerate(completed, 1):
                _check(
                    all(
                        all(row[k] == old[k] for k in fields)
                        for row, old, keep in zip(draw, inputs, mask, strict=True)
                        if keep
                    )
                )
                _check(
                    all(
                        all(row[k] is not None and isfinite(row[k]) and row[k] > 0 for k in fields)
                        for row in draw
                    )
                )
                if entry["status"] == "suppressed":
                    continue
                bad = sum(
                    row[fields[1]] > row[fields[0]]
                    for row, keep in zip(draw, missing_mask, strict=True)
                    if keep
                )
                entry["imputed_draws"].append(
                    {
                        "draw": i,
                        "pair_order": _guarded_partition(
                            {"minimum_exceeds_mean": bad, "in_order": missing - bad}
                        ),
                        **_summaries(draw, fields, missing_mask),
                    }
                )
