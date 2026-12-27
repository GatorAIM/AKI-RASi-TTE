from bisect import bisect_left
from collections import defaultdict
from itertools import groupby
from math import inf, isfinite
from numbers import Real
from operator import itemgetter
import numpy as np

NEIGHBORS = 5
MEAN = "sbp0"
MINIMUM = "sbp_min_d0"
GROUPS = ("endpoint_C0_only", "endpoint_D2_required")
VALIDATION_SETS = ("full", "original", "independent")


def _require(condition):
    if not condition:
        raise ValueError("Invalid input for D0 minimum SBP donor imputation.")


def donor_seed(group, draw_index, *, validation_set="full"):
    """Use separate, fixed streams for each population, mask and one-based draw."""
    _require(
        group in GROUPS
        and validation_set in VALIDATION_SETS
        and type(draw_index) is int
        and 1 <= draw_index <= 5
    )
    return (
        20261210000
        + 100 * GROUPS.index(group)
        + 10 * VALIDATION_SETS.index(validation_set)
        + draw_index
    )


def _positive(value):
    return isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and value > 0


class _DonorPool:
    """Keep entire equal-mean buckets so ties at the fifth neighbor have equal probability."""

    def __init__(self, donors):
        self.means = []
        self.ratios = []
        self.offsets = [0]
        for mean, bucket in groupby(sorted(donors), key=itemgetter(0)):
            self.means.append(mean)
            self.ratios.extend(ratio for _, _, ratio in bucket)
            self.offsets.append(len(self.ratios))

    def draw_ratio(self, target, rng):
        right = bisect_left(self.means, target)
        left = right - 1
        rank = int(rng.integers(NEIGHBORS))
        # Pick a rank among five, then a uniform donor at that distance. This also
        # handles a tie spanning distinct means on either side of the recipient.
        while left >= 0 or right < len(self.means):
            left_distance = target - self.means[left] if left >= 0 else inf
            right_distance = self.means[right] - target if right < len(self.means) else inf
            left_size = (
                self.offsets[left + 1] - self.offsets[left] if left_distance <= right_distance else 0
            )
            right_size = (
                self.offsets[right + 1] - self.offsets[right] if right_distance <= left_distance else 0
            )
            size = left_size + right_size
            if rank < size:
                choice = int(rng.integers(size))
                if choice < left_size:
                    return self.ratios[self.offsets[left] + choice]
                return self.ratios[self.offsets[right] + choice - left_size]
            rank -= size
            if left_size:
                left -= 1
            if right_size:
                right += 1
        raise ValueError("Insufficient donors for D0 minimum SBP imputation.")


def donor_minima(masked_rows, completed_rows, *, seed):
    """Return a private vector in input order; only truly observed pairs can supply ratios."""
    _require(type(seed) is int and seed >= 0 and len(masked_rows) == len(completed_rows) > 0)
    result = np.empty(len(masked_rows), dtype=float)
    seen_ids = set()
    donor_rows = []
    site_donors = defaultdict(list)
    recipients = []
    for i, (original, completed) in enumerate(zip(masked_rows, completed_rows, strict=True)):
        person = original["person_trial_id"]
        site = original["site"]
        _require(
            type(person) is int
            and person > 0
            and person not in seen_ids
            and completed["person_trial_id"] == person
        )
        _require(
            type(site) in (str, int)
            and (type(site) is int or site.strip())
            and type(completed["site"]) is type(site)
            and completed["site"] == site
        )
        seen_ids.add(person)
        mean, minimum = original[MEAN], original[MINIMUM]
        _require((mean is None) == (minimum is None) and _positive(completed[MEAN]))
        if mean is None:
            recipients.append((person, i, site, float(completed[MEAN])))
        else:
            _require(
                _positive(mean)
                and _positive(minimum)
                and minimum <= mean
                and completed[MEAN] == mean
                and completed[MINIMUM] == minimum
            )
            ratio = float(minimum) / float(mean)
            _require(0 < ratio <= 1)
            donor = (float(mean), person, ratio)
            donor_rows.append(donor)
            site_donors[site].append(donor)
            result[i] = minimum

    if recipients:
        _require(len(donor_rows) >= NEIGHBORS)
        pooled = _DonorPool(donor_rows)
        local = {
            site: _DonorPool(values) for site, values in site_donors.items() if len(values) >= NEIGHBORS
        }
        rng = np.random.default_rng(seed)
        for _, i, site, mean in sorted(recipients):
            result[i] = mean * local.get(site, pooled).draw_ratio(mean, rng)
            _require(0 < result[i] <= mean and isfinite(result[i]))
    return result
