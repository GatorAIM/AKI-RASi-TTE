from collections.abc import Mapping
import math
from .medication_audit import AuditInputError

_METRICS = {"maximum_Rhat", "minimum_bulk_ESS"}
_COUNTS = {
    "parameter_count",
    "original_chains",
    "post_warmup_iterations_per_chain",
    "parameters_with_nonfinite_draws",
    "parameters_with_unavailable_Rhat",
    "parameters_with_unavailable_bulk_ESS",
    "constant_parameters",
}
_ERROR = "Joint-MI bootstrap replicate failed; no patient values or fitted individual objects logged."


def _require(condition):
    if not condition:
        raise AuditInputError(_ERROR)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _mcmc_metrics(diagnostic):
    """Copy fixed computational names only, never traces or parameter labels."""
    _require(isinstance(diagnostic, Mapping))
    result = {}
    for name in _METRICS:
        value = diagnostic.get(name)
        _require(value is None or _finite(value) and value > 0)
        result[name] = value
    for name in _COUNTS & set(diagnostic):
        value = diagnostic[name]
        _require(type(value) is int and value >= 0)
        result[name] = value
    complete = diagnostic.get("all_monitored_parameters_have_metrics")
    _require(type(complete) is bool)
    result["all_monitored_parameters_have_metrics"] = complete
    return result
