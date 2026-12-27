from statistics import median, quantiles


def _distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "minimum": None, "p25": None, "median": None, "p75": None, "maximum": None}
    q = quantiles(values, n=4, method="inclusive") if len(values) > 1 else [values[0]] * 3
    return {
        "n": len(values),
        "minimum": values[0],
        "p25": q[0],
        "median": median(values),
        "p75": q[2],
        "maximum": values[-1],
    }
