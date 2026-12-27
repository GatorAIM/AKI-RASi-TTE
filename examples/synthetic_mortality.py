"""Exercise the CCW estimator on generated records with a known risk difference."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / directory) for directory in ("src", "scripts", "tests")]

from m1_mortality_3843_fit import checked_flat, fit
from test_m1_mortality_3843 import fixture, synthetic_draws


def main():
    rows, definition, groups = fixture(48)
    flat = checked_flat(rows, definition, groups)
    draws = {key: synthetic_draws(group) for key, group in groups.items()}
    result = fit(rows, definition, groups, flat, draws)
    print("Synthetic example only. Five identical completed inputs. No clinical data.")
    print("Day    Continuation    Discontinuation    Difference (percentage points)")
    for item in result["comparisons"]:
        metrics = item["metrics"]
        c = metrics["early_rasi"]["point"]
        d = metrics["withhold_rasi"]["point"]
        rd = metrics["risk_difference"]["point"]
        if item["status"] != "supported" or abs(rd + 1 / 48) > 1e-7:
            raise RuntimeError("Unexpected result for the synthetic cohort.")
        print(f"{item['horizon_days']:3d}    {c:12.2%}    {d:15.2%}    {100 * rd:+8.2f}")


if __name__ == "__main__":
    main()
