import math


def require(condition):
    if not condition:
        raise ValueError("Invalid or incomplete v1 decision balance aggregate.")


def smd(summary):
    if summary is None:
        return None
    central, span = summary["mean_across_MI"], summary["range_across_MI"]
    require(isinstance(span, list) and len(span) == 2)
    require(all(type(x) in (int, float) and math.isfinite(x) and x >= 0 for x in [central, *span]))
    # fsum divided by five can round a singleton range by one ulp.
    require(math.nextafter(span[0], -math.inf) <= central <= math.nextafter(span[1], math.inf))
    return central, *span
