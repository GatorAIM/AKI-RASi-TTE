from collections.abc import Mapping
from copy import deepcopy
import json
import math
import warnings
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.stats import invwishart
from .ccw_imputation import _columns, _finite_number
from .ccw_m1_features import SBP_PAIRS, paired_sbp_metadata

VERSION = "ccw_joint_log_Gaussian_site_MI_v1"
_ID = "person_trial_id"
_ERROR = "Joint numeric imputation failed validation or sampling; no patient values logged."
_MAX_GAUSSIAN_DIMENSION = 600
_M1_MAX_GAUSSIAN_DIMENSION = 1600
PILOT_BINARY_PRIOR = "M1_mortality_binary_raw_contrast_one_residual_SD_v1"


class CCWJointImputationError(ValueError):
    """Sanitized failure that exposes no private records or category values."""


class PilotRestorationError(CCWJointImputationError):
    """An inverse transform failed in the pilot. Only the target and flags may be reported."""

    def __init__(self, target, values):
        super().__init__(_ERROR)
        self.target = target
        self.zero_present = bool((values == 0).any())
        self.nonfinite_present = bool((~np.isfinite(values)).any())


def _require(condition):
    if not condition:
        raise CCWJointImputationError(_ERROR)


def _covariance(value, p):
    result = np.asarray(value, dtype=float).reshape(p, p)
    _require(np.isfinite(result).all())
    result = (result + result.T) / 2
    cho_factor(result, lower=True, check_finite=True)
    return result


def _covariance_draw(df, scale, rng):
    if len(scale) == 0:
        return np.empty((0, 0))
    return _covariance(invwishart.rvs(df=df, scale=scale, random_state=rng), len(scale))


def _statistics(x, y, observed, groups, sites):
    """Fixed sufficient statistics use original observed components only."""
    n, p = observed.shape
    codes = observed @ (1 << np.arange(p))
    result = []
    for code in np.unique(codes):
        rows = np.flatnonzero(codes == code)
        present = np.flatnonzero(observed[rows[0]])
        missing = np.flatnonzero(~observed[rows[0]])
        values = np.zeros((len(rows), p))
        values[:, present] = y[np.ix_(rows, present)]
        xs, ys = np.zeros((sites, x.shape[1])), np.zeros((sites, p))
        np.add.at(xs, groups[rows], x[rows])
        np.add.at(ys, groups[rows], values)
        result.append(
            {
                "rows": rows,
                "observed": present,
                "missing": missing,
                "xtx": x[rows].T @ x[rows],
                "xty": x[rows].T @ values,
                "site_counts": np.bincount(groups[rows], minlength=sites),
                "site_xsum": xs,
                "site_ysum": ys,
            }
        )
    _require(sum(len(item["rows"]) for item in result) == n)
    return result


def _joint_precision_rhs(statistics, sigma, psi, v0_inverse, site_columns=slice(None)):
    """theta = (vec_F beta[k,p], vec_C free site_intercepts[S,q])."""
    p, k = len(sigma), len(v0_inverse)
    q = len(psi)
    sites = len(statistics[0]["site_counts"])
    beta_size, size = k * p, k * p + sites * q
    sigma_inverse = cho_solve(cho_factor(sigma, lower=True), np.eye(p))
    precision, rhs = np.zeros((size, size)), np.zeros(size)
    precision[:beta_size, :beta_size] = np.kron(sigma_inverse, np.diag(v0_inverse))
    if q:
        psi_inverse = cho_solve(cho_factor(psi, lower=True), np.eye(q))
        precision[beta_size:, beta_size:] = np.kron(np.eye(sites), psi_inverse)
    for item in statistics:
        present = item["observed"]
        if not len(present):
            continue
        w = np.zeros((p, p))
        covariance = sigma[np.ix_(present, present)]
        w[np.ix_(present, present)] = cho_solve(
            cho_factor(covariance, lower=True), np.eye(len(present))
        )
        precision[:beta_size, :beta_size] += np.kron(w, item["xtx"])
        rhs[:beta_size] += (item["xty"] @ w).ravel(order="F")
        # Only the random-intercept design is restricted. The marginal likelihood
        # of observed targets still uses the complete residual covariance submatrix.
        site_cross = w[:, site_columns]
        site_precision = site_cross[site_columns, :]
        for site, count in enumerate(item["site_counts"]):
            if not count:
                continue
            block = slice(beta_size + site * q, beta_size + (site + 1) * q)
            cross = np.kron(site_cross, item["site_xsum"][site, :, None])
            precision[:beta_size, block] += cross
            precision[block, :beta_size] += cross.T
            precision[block, block] += count * site_precision
            rhs[block] += item["site_ysum"][site] @ site_cross
    _require(np.isfinite(precision).all() and np.isfinite(rhs).all())
    return (precision + precision.T) / 2, rhs


def _draw_gaussian_precision(precision, rhs, rng):
    factor = cho_factor(precision, lower=True, check_finite=True)
    mean = cho_solve(factor, rhs)
    perturbation = solve_triangular(factor[0].T, rng.standard_normal(len(rhs)), lower=False)
    result = mean + perturbation
    _require(np.isfinite(result).all())
    return result


def _draw_missing(y, statistics, x, beta, site_effects, groups, sigma, rng):
    complete = y.copy()
    prediction = x @ beta + site_effects[groups]
    for item in statistics:
        rows, present, missing = item["rows"], item["observed"], item["missing"]
        if not len(missing):
            continue
        mean = prediction[np.ix_(rows, missing)].copy()
        covariance = sigma[np.ix_(missing, missing)].copy()
        if len(present):
            covariance_oo = sigma[np.ix_(present, present)]
            regression = cho_solve(
                cho_factor(covariance_oo, lower=True), sigma[np.ix_(present, missing)]
            ).T
            mean += (y[np.ix_(rows, present)] - prediction[np.ix_(rows, present)]) @ regression.T
            covariance -= regression @ sigma[np.ix_(present, missing)]
        covariance = _covariance(covariance, len(missing))
        chol = np.linalg.cholesky(covariance)
        complete[np.ix_(rows, missing)] = mean + rng.standard_normal((len(rows), len(missing))) @ chol.T
    _require(np.isfinite(complete).all())
    return complete


def joint_site_groups(rows, cluster_column):
    """Zero-based model offsets and private site levels; diagnostic component numbers start at one."""
    category_values = {
        (type(row[cluster_column]).__name__, str(row[cluster_column])): row[cluster_column]
        for row in rows
    }
    categories = sorted(category_values)
    group_map = {value: i for i, value in enumerate(categories)}
    groups = np.array(
        [group_map[type(row[cluster_column]).__name__, str(row[cluster_column])] for row in rows]
    )
    return groups, [category_values[key] for key in categories]


def _prepare(rows, numeric, predictors, cluster_column, pairs=None, *, binary_predictors=()):
    original = deepcopy(list(rows))
    expected, keys = {_ID, cluster_column, *numeric, *predictors}, set()
    for row in original:
        _require(isinstance(row, Mapping) and set(row) == expected)
        key, site = row[_ID], row[cluster_column]
        _require(type(key) is int and key > 0 and key not in keys)
        keys.add(key)
        _require(type(site) in (str, int) and (not isinstance(site, str) or bool(site.strip())))
        _require(
            all(
                row[name] is None or _finite_number(row[name], boolean_allowed=False) and row[name] > 0
                for name in numeric
            )
        )
        _require(all(_finite_number(row[name], boolean_allowed=True) for name in predictors))
    _require(bool(original))
    groups, site_levels = joint_site_groups(original, cluster_column)
    observed = np.array([[row[name] is not None for name in numeric] for row in original], dtype=bool)
    logs = np.array(
        [
            [math.log(float(row[name])) if row[name] is not None else np.nan for name in numeric]
            for row in original
        ]
    )
    # The pair is either fully measured or fully missing in this extraction.
    # Model the square root of the log mean/min ratio on the real line. Its
    # inverse is defined for either sign and includes observed equal readings.
    for minimum, average in (pairs or {}).items():
        lo, avg = numeric.index(minimum), numeric.index(average)
        keep = observed[:, lo]
        _require(np.array_equal(keep, observed[:, avg]) and np.all(logs[keep, lo] <= logs[keep, avg]))
        logs[keep, lo] = np.sqrt(logs[keep, avg] - logs[keep, lo])
    missing = (~observed).sum(axis=0)
    active, constant_complete, centers, scales = [], [], [], []
    for j, name in enumerate(numeric):
        values = logs[observed[:, j], j]
        _require(not missing[j] or len(values) >= 2 and np.any(values != values[0]))
        if not missing[j] and np.all(values == values[0]):
            constant_complete.append(name)
            continue
        center, scale = float(values.mean()), float(values.std(ddof=0))
        _require(math.isfinite(center) and math.isfinite(scale) and scale > 0)
        active.append(j)
        centers.append(center)
        scales.append(scale)
    fixed, fixed_names, constants = [], [], 0
    for name in predictors:
        values = np.array([float(row[name]) for row in original])
        if name in binary_predictors:
            _require(((values == 0) | (values == 1)).all())
        if np.all(values == values[0]):
            constants += 1
            continue
        # A centered indicator has a unit difference between its two levels.
        scale = 1.0 if name in binary_predictors else float(values.std(ddof=0))
        _require(math.isfinite(scale) and scale > 0)
        fixed.append((values - values.mean()) / scale)
        fixed_names.append(name)
    x = np.column_stack((np.ones(len(original)), *fixed))
    _require(np.isfinite(x).all())
    y = (
        (logs[:, active] - np.asarray(centers)) / np.asarray(scales)
        if active
        else np.empty((len(original), 0))
    )
    return (
        original,
        groups,
        observed,
        missing,
        active,
        constant_complete,
        np.asarray(centers),
        np.asarray(scales),
        x,
        y,
        constants,
        ["intercept", *fixed_names],
        site_levels,
    )


def _review_parameter_names(targets, predictors, sites, missing, site_targets=None):
    """Match vec_F(beta), vec_C(site effects), np.tril_indices, then target means."""
    names = [f"{target}~{predictor}" for target in targets for predictor in predictors]
    if site_targets is None:
        site_targets = targets
    names.extend(
        f"{target}@site_component_{site + 1}" for site in range(sites) for target in site_targets
    )
    for columns in (targets, site_targets):
        names.extend(f"{a},{b}" for i, a in enumerate(columns) for b in columns[: i + 1])
    names.extend(target for target, n in zip(targets, missing, strict=True) if n)
    return names


def _regression_prior_precision(fixed_names, binary_predictors):
    """Diagonal row precision of beta conditional on the residual covariance."""
    return np.array(
        [1 / 100.0**2, *(1.0 if name in binary_predictors else 1 / 10.0**2 for name in fixed_names[1:])]
    )


def multiple_impute_joint_numeric(
    rows,
    numeric_columns,
    predictor_columns,
    *,
    cluster_column="site",
    imputations=20,
    chains=4,
    burn_in=200,
    iterations_between=200,
    seed=20261121,
    site_sd_scale=0.5,
    private_trace_callback=None,
    review_predictor_names=None,
    m1_measurements=False,
    pilot_binary_predictors=None,
    mortality_d2_43_validation=False,
    pool_d1_mean_sbp_site=False,
):
    """Return private completed draws and aggregate diagnostics under a new MI law.

    Model log-positive Y jointly with correlated site intercepts. Regression has
    a proper matrix-normal prior, and both covariance matrices have proper
    inverse-Wishart priors. This is not PMM or empirical site identification.
    """
    try:
        numeric, predictors = (
            _columns(numeric_columns, target=True),
            _columns(predictor_columns, target=False),
        )
        _columns([cluster_column], target=False)
        _require(type(m1_measurements) is bool and type(mortality_d2_43_validation) is bool)
        _require(
            type(pool_d1_mean_sbp_site) is bool
            and (not pool_d1_mean_sbp_site or mortality_d2_43_validation)
        )
        if mortality_d2_43_validation:
            _require(
                m1_measurements
                and pilot_binary_predictors is not None
                and review_predictor_names is not None
                and "sbp_min_d1" not in predictors
            )
        binary_predictors = frozenset()
        if pilot_binary_predictors is not None:
            binary_predictors = frozenset(_columns(pilot_binary_predictors, target=False))
            _require(m1_measurements and binary_predictors.issubset(predictors))
        pairs = {lo: avg for lo, avg in SBP_PAIRS.items() if m1_measurements and lo in numeric}
        if m1_measurements:
            from .ccw_m1_features import BASE_CONTINUOUS
            from .ccw_analysis_features import MI_TARGET_C0, MI_TARGET_L1

            expected = (*MI_TARGET_C0, *BASE_CONTINUOUS)
            if mortality_d2_43_validation:
                _require(tuple(numeric) == (*expected, *MI_TARGET_L1))
            else:
                _require(tuple(numeric) in (expected, (*expected, *MI_TARGET_L1, "sbp_min_d1")))
        dimension_limit = _M1_MAX_GAUSSIAN_DIMENSION if m1_measurements else _MAX_GAUSSIAN_DIMENSION
        _require(
            1 <= len(numeric) <= (11 if m1_measurements else 6)
            and not set(numeric) & set(predictors)
            and cluster_column not in {_ID, *numeric, *predictors}
            and type(imputations) is int
            and imputations >= 1
            and type(chains) is int
            and chains >= 2
            and type(burn_in) is int
            and burn_in >= 0
            and type(iterations_between) is int
            and iterations_between >= 1
            and type(seed) is int
            and seed >= 0
            and _finite_number(site_sd_scale, boolean_allowed=False)
            and site_sd_scale > 0
            and (private_trace_callback is None or callable(private_trace_callback))
        )
        with (
            warnings.catch_warnings(record=True) as caught,
            np.errstate(over="raise", invalid="raise", divide="raise"),
        ):
            prepared = _prepare(
                rows, numeric, predictors, cluster_column, pairs, binary_predictors=binary_predictors
            )
            (
                original,
                groups,
                observed_all,
                missing_all,
                active,
                constants_y,
                centers,
                scales,
                x,
                y,
                constants_x,
                fixed_names,
                private_site_labels,
            ) = prepared
            n, k, p = len(original), x.shape[1], len(active)
            sites = int(groups.max()) + 1
            active_targets = [numeric[j] for j in active]
            site_targets = active_targets
            site_columns = slice(None)
            if pool_d1_mean_sbp_site:
                site_columns = np.flatnonzero([name != "sbp1" for name in active_targets])
                site_targets = [active_targets[j] for j in site_columns]
            q = len(site_targets)
            zero_donor = {
                name: int(np.sum(np.bincount(groups[observed_all[:, j]], minlength=sites) == 0))
                for j, name in enumerate(numeric)
            }
            zero_people = {
                name: int(
                    sum(
                        np.sum(groups == site)
                        for site, count in enumerate(
                            np.bincount(groups[observed_all[:, j]], minlength=sites)
                        )
                        if count == 0
                    )
                )
                for j, name in enumerate(numeric)
            }
            diagnostic = {
                "analysis_version": VERSION,
                "person_trials": n,
                "sites": sites,
                "numeric_columns": numeric,
                "missing_counts": {name: int(missing_all[j]) for j, name in enumerate(numeric)},
                "observed_donor_counts": {
                    name: int(n - missing_all[j]) for j, name in enumerate(numeric)
                },
                "original_zero_donor_site_target_components": zero_donor,
                "recipients_in_original_zero_donor_site_target_components": zero_people,
                "constant_complete_targets_not_modeled": constants_y,
                "modeled_numeric_components": p,
                "constant_fixed_predictor_columns_dropped": constants_x,
                "fixed_design_columns_including_intercept": k,
                "fixed_design_rank": int(np.linalg.matrix_rank(x)),
                "imputations": imputations,
                "chains": chains,
                "burn_in": burn_in,
                "iterations_between": iterations_between,
                "seed": seed,
                "site_sd_scale": float(site_sd_scale),
                "log_scaling": "original_observed_mean_and_population_SD",
                "scaling_values_published": False,
                "observed_values_changed": False,
                "population_changed": False,
                "site_labels_or_coefficients_published": False,
                "PMM_or_donor_clipping_used": False,
                "original_zero_donor_gaps_remain_unobserved": True,
                "between_site_exchangeability_assumed": True,
                "common_residual_covariance_assumed": True,
                "structural_population_selected_by_caller": True,
                "weights_or_outcome_effects_fitted": False,
                "warning_category_counts": {},
            }
            diagnostic.update(
                model_fitted=False,
                mcmc_diagnostics=None,
                maximum_joint_gaussian_dimension=dimension_limit,
                private_trace_callback_used=False,
            )
            if m1_measurements:
                diagnostic["paired_SBP_parameterization"] = paired_sbp_metadata(numeric)
                diagnostic["target_scaling"] = (
                    "log_positive_except_paired_SBP_spread;center_and_scale_using_original_observations"
                )
            if mortality_d2_43_validation:
                diagnostic["mortality_d2_43_validation"] = True
            if pool_d1_mean_sbp_site:
                diagnostic["analysis_version"] = VERSION + "_sbp1_site_pooled"
                diagnostic["site_intercept_pooling"] = {
                    "target": "sbp1",
                    "scope": "all_sites",
                    "direct_site_intercept": "fixed_zero",
                    "residual_covariance": "unrestricted",
                    "site_random_effect_targets": site_targets,
                }
            if pilot_binary_predictors is not None:
                diagnostic["mortality_prior_pilot"] = PILOT_BINARY_PRIOR
            if not missing_all.any():
                diagnostic.update(
                    applied=False,
                    method="none_no_missing",
                    mcmc_not_assessed_reason="no_missing_targets",
                )
                return [deepcopy(original) for _ in range(imputations)], diagnostic
            _require(p >= 1 and k * p + sites * q <= dimension_limit)
            observed = observed_all[:, active]
            statistics = _statistics(x, y, observed, groups, sites)
            v0_inverse = _regression_prior_precision(fixed_names, binary_predictors)
            beta_size, post_cycles = k * p, math.ceil(imputations / chains) * iterations_between
            _require(post_cycles >= 4)
            slots, traces = [None] * imputations, []
            families = (
                ["regression"] * beta_size
                + ["site_effect"] * (sites * q)
                + ["residual_covariance"] * (p * (p + 1) // 2)
                + ["site_covariance"] * (q * (q + 1) // 2)
                + ["imputation_mean"] * int((~observed).any(axis=0).sum())
            )
            triangular = np.tril_indices(p)
            site_triangular = np.tril_indices(q)
            # The principal q-dimensional marginal of IW_p(p+2, a I) is
            # IW_q(q+2, a I), so other targets keep their original prior.
            site_prior_scale = site_sd_scale**2 * np.eye(q)
            for chain, chain_seed in enumerate(np.random.SeedSequence(seed).spawn(chains)):
                rng = np.random.default_rng(chain_seed)
                sigma = _covariance_draw(p + 2, np.eye(p), rng)
                psi = _covariance_draw(q + 2, site_prior_scale, rng)
                trace = []
                for iteration in range(burn_in + post_cycles):
                    precision, rhs = _joint_precision_rhs(
                        statistics, sigma, psi, v0_inverse, site_columns
                    )
                    theta = _draw_gaussian_precision(precision, rhs, rng)
                    beta = theta[:beta_size].reshape(k, p, order="F")
                    free_effects = theta[beta_size:].reshape(sites, q)
                    effects = free_effects
                    if q != p:
                        effects = np.zeros((sites, p))
                        effects[:, site_columns] = free_effects
                    complete = _draw_missing(y, statistics, x, beta, effects, groups, sigma, rng)
                    residual = complete - x @ beta - effects[groups]
                    sigma = _covariance_draw(
                        p + 2 + n + k,
                        np.eye(p) + residual.T @ residual + beta.T @ (v0_inverse[:, None] * beta),
                        rng,
                    )
                    psi = _covariance_draw(
                        q + 2 + sites, site_prior_scale + free_effects.T @ free_effects, rng
                    )
                    if iteration < burn_in:
                        continue
                    summaries = [
                        float(complete[~observed[:, j], j].mean())
                        for j in range(p)
                        if (~observed[:, j]).any()
                    ]
                    trace.append(np.r_[theta, sigma[triangular], psi[site_triangular], summaries])
                    post = iteration - burn_in + 1
                    slot = (post // iterations_between - 1) * chains + chain
                    if post % iterations_between or slot >= imputations:
                        continue
                    output = deepcopy(original)
                    for j, original_j in enumerate(active):
                        indices = np.flatnonzero(~observed[:, j])
                        latent = complete[indices, j] * scales[j] + centers[j]
                        target = numeric[original_j]
                        if target in pairs:
                            # Mean columns precede their minimum's column; at
                            # this point the mean for the same realization exists.
                            means = np.array([output[i][pairs[target]] for i in indices], dtype=float)
                            values = means * np.exp(-np.square(latent))
                        else:
                            values = np.exp(latent)
                        if not (np.isfinite(values).all() and (values > 0).all()):
                            if pilot_binary_predictors is not None:
                                raise PilotRestorationError(target, values)
                            raise CCWJointImputationError(_ERROR)
                        for i, value in zip(indices, values, strict=True):
                            output[i][numeric[original_j]] = float(value)
                    slots[slot] = output
                traces.append(trace)
            _require(all(draw is not None for draw in slots))
            from .ccw_joint_mi_diagnostics import summarize_mcmc

            review = {}
            if review_predictor_names is not None:
                _require(set(review_predictor_names) == set(predictors))
                review["review_parameter_names"] = _review_parameter_names(
                    active_targets,
                    ["intercept", *(review_predictor_names[n] for n in fixed_names[1:])],
                    sites,
                    missing_all[active],
                    site_targets,
                )
            convergence = summarize_mcmc(np.asarray(traces), parameter_families=families, **review)
            diagnostic.update(
                applied=True,
                method="Bayesian_joint_log_Gaussian_correlated_site_intercepts",
                priors={
                    "regression": "MN_zero_diag_100_squared_intercept_10_squared_other_scaled_by_residual_covariance",
                    "residual_covariance_IW_df": p + 2,
                    "residual_covariance_IW_scale": "identity",
                    "site_covariance_IW_df": q + 2,
                    "site_covariance_IW_scale": "site_sd_scale_squared_times_identity",
                },
                post_burn_cycles_per_chain=post_cycles,
                model_fitted=True,
                mcmc_diagnostics=convergence,
                covariance_draws_positive_definite=True,
                original_observed_only_joint_theta_conditioning=True,
                imputed_targets_used_as_observed_in_theta_draw=False,
                shared_site_effect_per_retained_draw=True,
                proper_priors_handle_remaining_fixed_aliases=True,
                linear_algebra="Cholesky_without_pseudoinverse_or_jitter",
                warning_category_counts={
                    name: sum(w.category.__name__ == name for w in caught)
                    for name in sorted({w.category.__name__ for w in caught})
                },
            )
            if pilot_binary_predictors is not None:
                diagnostic["priors"]["regression"] = (
                    "MN_zero_SD_100_intercept_1_centered_binary_10_standardized_continuous_scaled_by_residual_covariance"
                )
            if private_trace_callback is not None:
                payload = {
                    "version": diagnostic["analysis_version"],
                    "trace_values": np.asarray(traces).tolist(),
                    "parameter_families": families,
                    "modeled_target_names": [numeric[j] for j in active],
                    "standardized_log_centers": centers.tolist(),
                    "standardized_log_scales": scales.tolist(),
                    "regression_predictor_names": fixed_names,
                    "private_site_labels_in_group_order": private_site_labels,
                }
                if pool_d1_mean_sbp_site:
                    payload["site_random_effect_targets"] = site_targets
                json.dumps(payload, allow_nan=False)
                private_trace_callback(payload)
                diagnostic["private_trace_callback_used"] = True
            return slots, diagnostic
    except MemoryError:
        if pilot_binary_predictors is not None:
            raise
        raise CCWJointImputationError(_ERROR) from None
    except Exception:
        raise CCWJointImputationError(_ERROR) from None
