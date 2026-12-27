from math import isfinite
from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_expanded_core_scope import EXPANDED_IMPUTATIONS
from tte_acei_arb.ccw_joint_mi_diagnostics import STRICT_BULK_ESS_MINIMUM, STRICT_RHAT_MAXIMUM
from tte_acei_arb.ccw_secondary_bootstrap_review import PROFILES

GROUP = "endpoint_D2_required"
CONTROLS = {**PROFILES[0]["controls"], "imputations": EXPANDED_IMPUTATIONS}


def _failed_parameters(metrics, group, site_count):
    """Restrict failure labels to model terms, contrast ordinals and anonymous site positions."""
    targets = group["targets"]
    predictors = ("intercept", *group["aliases"].values())
    pair_labels = {f"{a},{b}" for i, a in enumerate(targets) for b in targets[: i + 1]}
    names = {
        "imputation_mean": set(targets),
        "regression": {f"{t}~{p}" for t in targets for p in predictors},
        "site_effect": {f"{t}@site_component_{s}" for t in targets for s in range(1, site_count + 1)},
        "residual_covariance": pair_labels,
        "site_covariance": pair_labels,
    }
    failed = []
    for row in metrics["failed_parameters"]:
        family, term = row["family"], row["parameter"]
        require(family in names and term in names[family])
        rhat, ess = row["Rhat"], row["bulk_ESS"]
        require(
            all(x is None or type(x) in (int, float) and isfinite(x) and x > 0 for x in (rhat, ess))
        )
        reasons = []
        if rhat is None:
            reasons.append("Rhat_unavailable")
        elif rhat > STRICT_RHAT_MAXIMUM:
            reasons.append("Rhat_above_threshold")
        if ess is None:
            reasons.append("bulk_ESS_unavailable")
        elif ess < STRICT_BULK_ESS_MINIMUM:
            reasons.append("bulk_ESS_below_threshold")
        require(reasons and row["failures"] == reasons)
        failed.append(
            {"family": family, "parameter": term, "Rhat": rhat, "bulk_ESS": ess, "failures": reasons}
        )
    require(len({(r["family"], r["parameter"]) for r in failed}) == len(failed))
    return failed
