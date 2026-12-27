from operator import gt, lt
from run_ccw_m1_mortality_mi_pilot import convergence
from run_ccw_rebuilt_weighted import require
from tte_acei_arb.ccw_joint_mi_diagnostics import STRICT_BULK_ESS_MINIMUM, STRICT_RHAT_MAXIMUM


def _quality(archive, failed):
    checked = convergence(archive)
    require(
        archive["strict_target_met"] is checked["strict_target_met"]
        and checked["strict_target_met"] == (not failed)
        and len(failed) <= checked["parameter_count"]
    )
    for metric, key, bound, reducer, exceeds in (
        ("maximum_Rhat", "Rhat", STRICT_RHAT_MAXIMUM, max, gt),
        ("minimum_bulk_ESS", "bulk_ESS", STRICT_BULK_ESS_MINIMUM, min, lt),
    ):
        extreme = checked[metric]
        require((extreme is None) == any(row[key] is None for row in failed))
        if extreme is not None:
            failed_values = [row[key] for row in failed]
            require(all(not exceeds(v, extreme) for v in failed_values))
            if exceeds(extreme, bound):
                require(failed_values and extreme == reducer(failed_values))
    return {
        key: checked[key]
        for key in (
            "maximum_Rhat",
            "minimum_bulk_ESS",
            "parameter_count",
            "all_monitored_parameters_have_metrics",
            "strict_target_met",
        )
    }
