from itertools import product
from math import fsum, isclose
from ccw_d90_reporting import _metrics, _support
from ccw_rebuilt_inference_table import METRICS
from run_ccw_rebuilt_weighted import require
from tte_acei_arb import ccw_secondary_bootstrap as engine

TASKS = tuple(product(("mortality", "main_make90"), ("censor_first", "truncate_p01_p99")))


def comparison(day, arms, cells):
    status, reasons = _support(arms)
    if status == "supported" and (
        any(cells[m].get("interval95") is None for m in METRICS)
        or cells["risk_difference"].get("P_two_sided") is None
    ):
        status = "inference_unavailable"
        reasons += [
            f"{m}: {cells[m].get('reason')}" for m in METRICS if cells[m].get("interval95") is None
        ]
    return {
        "day": day,
        "status": status,
        "reasons": reasons,
        "arms": arms,
        "metrics": _metrics(cells, status == "supported"),
    }


def reference_risks(audits, horizons, archived):
    points = {}
    for h in map(str, horizons):
        cell = {}
        for arm in engine.ARMS:
            values = [audit[arm]["reference_risks"][h] for audit in audits]
            cell[arm] = None if None in values else fsum(values) / len(values)
        a, b = (cell[arm] for arm in engine.ARMS)
        cell["risk_difference"] = None if a is None or b is None else a - b
        if archived is not None:
            for metric in METRICS:
                actual, expected = cell[metric], archived[h][metric]
                require(
                    actual is None
                    and expected is None
                    or actual is not None
                    and expected is not None
                    and isclose(actual, expected, abs_tol=1e-12, rel_tol=0)
                )
        points[h] = cell
    return points
