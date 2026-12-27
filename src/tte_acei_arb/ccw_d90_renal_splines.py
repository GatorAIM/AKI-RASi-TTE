from math import isfinite

KNOTS_MG_DL = (1, 2, 4)
HINGES = tuple(
    (field, knot, f"{field}_above_{knot}") for field in ("scr0", "scr1") for knot in KNOTS_MG_DL
)
INTERACTION = "scr0_by_scr1_centered_at_1"


def add_creatinine_terms(table):
    """Expand a new treatment-factor design after imputation; leave original features intact."""
    for row in table:
        a, b = row["scr0"], row["scr1"]
        if not all(isfinite(v) for v in (a, b)):
            raise ValueError("Missing or invalid D2 creatinine predictor.")
        for field, knot, name in HINGES:
            row[name] = max(0.0, row[field] - knot)
        row[INTERACTION] = (a - 1.0) * (b - 1.0)
    return tuple(name for _, _, name in HINGES) + (INTERACTION,)
