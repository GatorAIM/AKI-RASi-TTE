from collections.abc import Sequence
from math import isfinite, log10, sqrt
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from .medication_audit import AuditInputError

VERSION = "ccw_joint_mi_rank_split_mcmc_diagnostics_v1"
STRICT_RHAT_MAXIMUM = 1.01
STRICT_BULK_ESS_MINIMUM = 400
PARAMETER_FAMILIES = frozenset(
    {"regression", "site_effect", "residual_covariance", "site_covariance", "imputation_mean"}
)
_ERROR = "Joint MI convergence diagnostics failed; no trace values or parameter labels logged."


def _require(ok):
    if not ok:
        raise AuditInputError(_ERROR)


def _split(chains):
    half = chains.shape[1] // 2
    return np.concatenate((chains[:, :half], chains[:, -half:]), axis=0)


def _rank_normalize(values):
    ranks = rankdata(values.ravel(), method="average")
    return ndtri((ranks - 0.375) / (values.size + 0.25)).reshape(values.shape)


def _basic_rhat(chains):
    n = chains.shape[1]
    within = float(np.mean(np.var(chains, axis=1, ddof=1)))
    between_means = float(np.var(chains.mean(axis=1), ddof=1))
    if within == 0:
        return None
    estimate = ((n - 1) / n * within + between_means) / within
    return float(sqrt(estimate)) if isfinite(estimate) and estimate >= 0 else None


def _ess_from_rho(rho, total_draws):
    """Geyer initial-positive pairs, then their initial-monotone envelope.

    ESS can exceed the raw draw count for antithetic chains. The explicit
    total*log10(total) cap bounds a noisy/negative estimated integrated time;
    it does not silently claim independent draws or cap ordinary ESS at N.
    """
    paired = rho[: 2 * (len(rho) // 2)].reshape(-1, 2).sum(axis=1)
    nonpositive = np.flatnonzero(paired <= 0)
    stop = int(nonpositive[0]) if nonpositive.size else len(paired)
    positive = paired[:stop]
    monotone = np.minimum.accumulate(positive) if stop else positive
    tau = float(-1 + 2 * monotone.sum())
    lower = 1 / log10(total_draws)
    capped = tau < lower
    return float(total_draws / max(tau, lower)), bool(capped)


def _bulk_ess(rank_chains):
    chains, n = rank_chains.shape
    if n < 4:
        return None, False
    centered = rank_chains - rank_chains.mean(axis=1, keepdims=True)
    # Padding to at least 2N-1 prevents circular correlation. Divide every
    # lag by N (the biased autocovariance estimate), not by N-lag.
    transform = np.fft.rfft(centered, n=1 << (2 * n - 1).bit_length(), axis=1)
    autocov = np.fft.irfft(transform * transform.conj(), axis=1)[:, :n] / n
    within = float(autocov[:, 0].mean() * n / (n - 1))
    variance = (n - 1) / n * within + float(np.var(rank_chains.mean(axis=1), ddof=1))
    if not isfinite(variance) or variance <= 0:
        return None, False
    rho = 1 - (within - autocov.mean(axis=0)) / variance
    rho[0] = 1.0
    if not np.isfinite(rho).all():
        return None, False
    return _ess_from_rho(rho, chains * n)


def _parameter(chains):
    finite = np.isfinite(chains)
    result = {
        "nonfinite_draws": int((~finite).sum()),
        "nonfinite_parameter": not bool(finite.all()),
        "constant_parameter": False,
        "constant_original_chain": False,
        "constant_split_chain": False,
        "zero_within_split_variance": False,
        "rank_Rhat": None,
        "folded_Rhat": None,
        "Rhat": None,
        "bulk_ESS": None,
        "short_split_chain": chains.shape[1] // 2 < 4,
        "ESS_antithetic_cap_applied": False,
    }
    if not finite.all():
        return result
    split = _split(chains)
    result["constant_original_chain"] = bool(np.any(np.all(chains == chains[:, :1], axis=1)))
    result["constant_split_chain"] = bool(np.any(np.all(split == split[:, :1], axis=1)))
    result["constant_parameter"] = bool(np.all(split == split.flat[0]))
    result["zero_within_split_variance"] = bool(np.all(np.all(split == split[:, :1], axis=1)))
    if result["constant_parameter"]:
        return result
    ranked = _rank_normalize(split)
    # The pooled original post-warmup median is used for folding; an odd
    # chain's middle draw is then omitted by the same split operation.
    folded = _rank_normalize(_split(np.abs(chains - np.median(chains))))
    result["rank_Rhat"] = _basic_rhat(ranked)
    result["folded_Rhat"] = _basic_rhat(folded)
    if result["rank_Rhat"] is not None and result["folded_Rhat"] is not None:
        result["Rhat"] = max(result["rank_Rhat"], result["folded_Rhat"])
    result["bulk_ESS"], result["ESS_antithetic_cap_applied"] = _bulk_ess(ranked)
    return result


def _aggregate(items):
    def complete_extreme(field, reduce):
        values = [item[field] for item in items]
        return (
            float(reduce(values))
            if values and all(v is not None and isfinite(v) for v in values)
            else None
        )

    return {
        "parameter_count": len(items),
        "maximum_rank_normalized_split_Rhat": complete_extreme("rank_Rhat", max),
        "maximum_folded_rank_normalized_split_Rhat": complete_extreme("folded_Rhat", max),
        "maximum_Rhat": complete_extreme("Rhat", max),
        "minimum_bulk_ESS": complete_extreme("bulk_ESS", min),
        "nonfinite_draws": sum(item["nonfinite_draws"] for item in items),
        "parameters_with_nonfinite_draws": sum(item["nonfinite_parameter"] for item in items),
        "constant_parameters": sum(item["constant_parameter"] for item in items),
        "parameters_with_at_least_one_constant_original_chain": sum(
            item["constant_original_chain"] for item in items
        ),
        "parameters_with_at_least_one_constant_split_chain": sum(
            item["constant_split_chain"] for item in items
        ),
        "parameters_with_zero_within_split_variance": sum(
            item["zero_within_split_variance"] for item in items
        ),
        "parameters_with_unavailable_Rhat": sum(item["Rhat"] is None for item in items),
        "parameters_with_unavailable_bulk_ESS": sum(item["bulk_ESS"] is None for item in items),
        "parameters_with_short_split_chains": sum(item["short_split_chain"] for item in items),
        "parameters_at_ESS_antithetic_cap": sum(item["ESS_antithetic_cap_applied"] for item in items),
        "all_monitored_parameters_have_metrics": bool(items)
        and all(item["Rhat"] is not None and item["bulk_ESS"] is not None for item in items),
    }


def _failed_parameter_metrics(families, names, diagnostics):
    """Label failures in the same fixed monitored-parameter order as the traces."""
    _require(
        len(names) == len(diagnostics)
        and all(isinstance(name, str) and name for name in names)
        and len(set(zip(families, names, strict=True))) == len(names)
    )
    failed = []
    for family, name, item in zip(families, names, diagnostics, strict=True):
        reasons = []
        rhat, ess = item["Rhat"], item["bulk_ESS"]
        if rhat is None:
            reasons.append("Rhat_unavailable")
        elif rhat > STRICT_RHAT_MAXIMUM:
            reasons.append("Rhat_above_threshold")
        if ess is None:
            reasons.append("bulk_ESS_unavailable")
        elif ess < STRICT_BULK_ESS_MINIMUM:
            reasons.append("bulk_ESS_below_threshold")
        if reasons:
            failed.append(
                {
                    "family": family,
                    "parameter": name,
                    "failures": reasons,
                    **{
                        key: item[key]
                        for key in (
                            "Rhat",
                            "rank_Rhat",
                            "folded_Rhat",
                            "bulk_ESS",
                            "constant_parameter",
                            "nonfinite_parameter",
                        )
                    },
                }
            )
    return failed


def summarize_mcmc(chains, *, parameter_families, review_parameter_names=None):
    """Summarize C×T×P post-warmup traces without exposing coefficient labels.

    Families are a length-P sequence containing only PARAMETER_FAMILIES.
    Nonfinite/constant traces are counted, not omitted to produce a passing
    maximum/minimum. Four to seven iterations per original chain are accepted
    but have insufficient split-chain length for bulk ESS. No convergence
    threshold is applied in the default summary. The optional review labels only
    failed metrics and uses the existing strict MI thresholds.
    """
    try:
        _require(
            isinstance(parameter_families, Sequence)
            and not isinstance(parameter_families, (str, bytes))
        )
        families = tuple(parameter_families)
        _require(
            bool(families) and all(isinstance(f, str) and f in PARAMETER_FAMILIES for f in families)
        )
        values = np.asarray(chains, dtype=float)
        _require(
            values.ndim == 3
            and values.shape[0] >= 2
            and values.shape[1] >= 4
            and values.shape[2] == len(families)
        )
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            diagnostics = [_parameter(values[:, :, p]) for p in range(values.shape[2])]
        result = _aggregate(diagnostics)
        review = {}
        if review_parameter_names is not None:
            review["failed_parameters"] = _failed_parameter_metrics(
                families, review_parameter_names, diagnostics
            )
            review["trace_values_published"] = False
        return {
            "analysis_version": VERSION,
            "original_chains": values.shape[0],
            "post_warmup_iterations_per_chain": values.shape[1],
            "split_chains": 2 * values.shape[0],
            "iterations_per_split_chain": values.shape[1] // 2,
            "middle_draws_omitted_for_odd_length": values.shape[0] if values.shape[1] % 2 else 0,
            "by_family": {
                family: _aggregate(
                    [d for d, f in zip(diagnostics, families, strict=True) if f == family]
                )
                for family in sorted(set(families))
            },
            **result,
            "rank_normalization": "pooled_average_ranks_Blom_offset_3_over_8",
            "Rhat_definition": "max_rank_normalized_split_and_folded_rank_normalized_split",
            "bulk_ESS_definition": "rank_normalized_split_multichain_Geyer_initial_positive_then_monotone_pairs",
            "autocovariance_denominator": "split_chain_length_for_every_lag",
            "ESS_antithetic_upper_bound": "included_split_draws_times_log10_included_split_draws",
            "constant_or_nonfinite_parameters_silently_dropped": False,
            "parameter_level_labels_or_traces_published": bool(review.get("failed_parameters")),
            "quality_threshold_applied": review_parameter_names is not None,
            **review,
            "MAR_or_imputation_congeniality_established": False,
            "clinical_causal_identification_established": False,
        }
    except (
        AuditInputError,
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
        FloatingPointError,
        np.linalg.LinAlgError,
    ):
        raise AuditInputError(_ERROR) from None
