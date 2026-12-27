from collections import Counter
from copy import deepcopy
from functools import partial
import json
from .ccw_analysis_features import baseline_predictors
from . import ccw_m1_features as m1
from .ccw_joint_analysis_features import _prepare, _validate_flat_draws
from .ccw_joint_imputation import (
    CCWJointImputationError,
    PILOT_BINARY_PRIOR,
    multiple_impute_joint_numeric,
)
from .ccw_secondary_working import prepare_secondary_population
from .medication_audit import AuditInputError

VERSION = "ccw_secondary_endpoint_joint_MI_v1"
CONTROLS = {
    "imputations": 20,
    "chains": 4,
    "burn_in": 200,
    "iterations_between": 200,
    "site_sd_scale": 0.5,
}
_AUX = (
    "aux_target",
    "aux_competing",
    "aux_target_recorded",
    "aux_competing_recorded",
    "aux_followup",
    "aux_target_hazard",
    "aux_competing_hazard",
    "aux_fixed",
    "aux_assessed",
    "aux_assessment_positive",
    "aux_A1_recorded_positive",
    "aux_A1_assessable_negative",
)
_LAG_AUX = ("aux_D2_recorded_positive", "aux_D2_history_observed")
_MORTALITY_BINARY_BASE = frozenset(
    (
        "ht",
        "dm",
        "hf",
        "ascvd",
        "dx_opportunity",
        "med0_acei",
        "med0_arb",
        "med0_arni",
        "med0_unknown",
        "cci_unassessable",
        *m1.MEDICATIONS,
    )
)
_MORTALITY_BINARY_AUX = frozenset(
    (
        "aux_target",
        "aux_competing",
        "aux_target_recorded",
        "aux_competing_recorded",
        "aux_fixed",
        "aux_assessed",
        "aux_assessment_positive",
        "aux_A1_recorded_positive",
        "aux_A1_assessable_negative",
        *_LAG_AUX,
    )
)
_MORTALITY_CONTINUOUS_PREDICTORS = frozenset(
    (
        "age",
        "egfr",
        "days_before_aki",
        "days_since_rasi_evidence",
        "cci_no_age",
        "aux_followup",
        "aux_target_hazard",
        "aux_competing_hazard",
    )
)
_ERROR = "Secondary joint imputation failed; no patient values logged."


def _require(condition):
    if not condition:
        raise AuditInputError(_ERROR)


def _hazards(records, horizon):
    ends = {
        k: min(r["followup_end_day"], r["first_terminal_day"] or horizon) for k, r in records.items()
    }
    endings = Counter(ends.values())
    causes = {
        cause: Counter(
            r["first_terminal_day"] for r in records.values() if r["first_terminal_type"] == cause
        )
        for cause in ("target", "competing")
    }
    curves = {cause: {0: 0.0} for cause in causes}
    risk = len(records) - endings[0]
    sums = dict.fromkeys(causes, 0.0)
    for day in range(1, horizon + 1):
        _require(sum(c[day] for c in causes.values()) <= risk)
        for cause in causes:
            if causes[cause][day]:
                sums[cause] += causes[cause][day] / risk
            curves[cause][day] = sums[cause]
        risk -= endings[day]
    return {key: {c: curves[c][ends[key]] for c in causes} for key, r in records.items()}


def impute_secondary_numeric(
    rows,
    evidence,
    *,
    seed=20261122,
    review_parameters=False,
    mortality_prior_pilot=False,
    pilot_callback=None,
    **controls,
):
    """Generate private completed features for this endpoint's required risks.

    The optional mortality pilot calls a private observer with (group, phase,
    inputs, draws, quality, binary_domains). On sampler failure draws is None
    and quality is the exception. Failure in any group precludes pooled output.
    """
    try:
        return _impute(
            list(rows),
            evidence,
            seed,
            {**CONTROLS, **controls},
            review_parameters=review_parameters,
            mortality_prior_pilot=mortality_prior_pilot,
            pilot_callback=pilot_callback,
        )
    except MemoryError:
        if mortality_prior_pilot:
            raise
        raise AuditInputError(_ERROR) from None
    except Exception:
        raise AuditInputError(_ERROR) from None


def _input_frame(rows, evidence):
    """Prepare the full eligible mortality/secondary population before selecting an MI risk set."""
    population = prepare_secondary_population(rows, evidence)
    _require(population["supported"] and bool(population["eligible_ids"]))
    active, lag = set(population["eligible_ids"]), set(population["actual_D2_ids"])
    selected = [deepcopy(row) for row in rows if row["person_trial_id"] in active]
    for row in selected:
        row["risk_set_memberships"]["actual_D2_decision_candidate"] = row["person_trial_id"] in lag
    _, _, flat, old_aux, masks, levels = _prepare(selected)
    records = population["endpoint_records"]
    hazards = _hazards(records, population["horizon"])
    auxiliary = {}
    for key, record in records.items():
        auxiliary[key] = {
            "aux_target": int(record["first_terminal_type"] == "target"),
            "aux_competing": int(record["first_terminal_type"] == "competing"),
            "aux_target_recorded": int(
                record["target_day"] is not None
                and (record["competing_day"] is None or record["target_day"] <= record["competing_day"])
            ),
            "aux_competing_recorded": int(record["competing_day"] is not None),
            "aux_followup": record["followup_end_day"],
            "aux_target_hazard": hazards[key]["target"],
            "aux_competing_hazard": hazards[key]["competing"],
            "aux_fixed": int(record["assessment_day"] is not None),
            "aux_assessed": int(record["assessment_complete"] is True),
            "aux_assessment_positive": int(record["assessment_positive"] is True),
            **{n: old_aux[key][n] for n in _AUX if n.startswith("aux_A1")},
        }
        if key in lag:
            auxiliary[key].update({n: old_aux[key][n] for n in _LAG_AUX})
    numeric, categorical = baseline_predictors(flat.values())
    encoded = [
        (f"mi_cat_{i}", name, value)
        for i, (name, value) in enumerate(
            (
                item
                for name in categorical
                if name != "site"
                for item in ((name, value) for value in levels[name][1:])
            )
        )
    ]
    first = next(iter(flat.values()))
    complete = tuple(n for n in numeric if n not in m1.imputation_targets(first, False))
    make_group = partial(_group_inputs, selected, flat, lag, complete, encoded, auxiliary)
    return population, selected, flat, masks, make_group


def _group_inputs(
    selected,
    flat,
    lag,
    complete,
    encoded,
    auxiliary,
    required,
    *,
    mortality_prior_pilot,
    review_parameters,
):
    group_name = "endpoint_D2_required" if required else "endpoint_C0_only"
    group = [row for row in selected if (row["person_trial_id"] in lag) is required]
    targets = m1.imputation_targets(next(iter(flat.values())), required)
    contrasts = encoded + (m1.lag_mi_contrasts(flat, lag) if required else [])
    aux = (*_AUX, *_LAG_AUX) if required else _AUX
    predictors = (*complete, *(a for a, _, _ in contrasts), *aux)
    inputs = [
        {
            "person_trial_id": row["person_trial_id"],
            "site": flat[row["person_trial_id"]]["site"],
            **{n: flat[row["person_trial_id"]][n] for n in (*complete, *targets)},
            **{a: int(flat[row["person_trial_id"]][n] == value) for a, n, value in contrasts},
            **auxiliary[row["person_trial_id"]],
        }
        for row in group
    ]
    binary_domains = {}
    if mortality_prior_pilot:
        # Use schema-declared roles even when a continuous predictor happens
        # to take only the values 0 and 1 in this risk set.
        binary_domains = {n: n for n in complete if n in _MORTALITY_BINARY_BASE}
        binary_domains.update({column: domain for column, domain, _ in contrasts})
        binary_domains.update({n: n for n in aux if n in _MORTALITY_BINARY_AUX})
        _require(set(predictors) - set(binary_domains) == _MORTALITY_CONTINUOUS_PREDICTORS)
    aliases = {}
    if review_parameters:
        # Use schema names and within-domain contrast ordinals, never actual levels.
        aliases = {name: name for name in (*complete, *aux)}
        ordinals = Counter()
        for column, domain, _ in contrasts:
            ordinals[domain] += 1
            aliases[column] = f"{domain}_contrast_{ordinals[domain]}"
    return {
        "group_name": group_name,
        "inputs": inputs,
        "targets": targets,
        "predictors": predictors,
        "binary_domains": binary_domains,
        "aliases": aliases,
    }


def mortality_pilot_group(rows, evidence, group_name):
    """Build only the requested private MI inputs, preserving full-cohort hazard auxiliaries."""
    _require(
        evidence["outcome"] == "mortality"
        and group_name in ("endpoint_D2_required", "endpoint_C0_only")
    )
    m1.assert_m1_rows(rows)
    _, _, flat, _, make_group = _input_frame(rows, evidence)
    data = make_group(
        group_name == "endpoint_D2_required", mortality_prior_pilot=True, review_parameters=True
    )
    numeric, categories = baseline_predictors(flat.values())
    lag_numeric, lag_categories = m1.lag_domain(next(iter(flat.values())))
    data["d1_domains"] = numeric + categories
    data["d2_domains"] = numeric + categories + lag_numeric + lag_categories
    return data


def _impute(
    rows,
    evidence,
    seed,
    controls,
    *,
    review_parameters=False,
    mortality_prior_pilot=False,
    pilot_callback=None,
):
    _require(type(review_parameters) is bool and type(mortality_prior_pilot) is bool)
    _require(pilot_callback is None or (mortality_prior_pilot and callable(pilot_callback)))
    _require(set(controls) == set(CONTROLS) and type(seed) is int and seed >= 0)
    if mortality_prior_pilot:
        _require(evidence["outcome"] == "mortality")
        m1.assert_m1_rows(rows)
    population, selected, flat, masks, make_group = _input_frame(rows, evidence)
    active, lag = set(population["eligible_ids"]), set(population["actual_D2_ids"])
    first = next(iter(flat.values()))
    draws = [{} for _ in range(controls["imputations"])]
    diagnostics = {}
    any_group_failed = False
    for offset, required in enumerate((True, False)):
        group = make_group(
            required, mortality_prior_pilot=mortality_prior_pilot, review_parameters=review_parameters
        )
        group_name, inputs, targets = group["group_name"], group["inputs"], group["targets"]
        predictors, binary_domains = group["predictors"], group["binary_domains"]
        if pilot_callback is not None:
            pilot_callback(group_name, "before", inputs, None, None, binary_domains)
        if inputs:
            review = {"m1_measurements": True} if m1.has_m1(first) else {}
            if mortality_prior_pilot:
                review["pilot_binary_predictors"] = tuple(binary_domains)
            if review_parameters:
                review["review_predictor_names"] = group["aliases"]
            try:
                completed, quality = multiple_impute_joint_numeric(
                    inputs,
                    targets,
                    predictors,
                    cluster_column="site",
                    seed=seed + offset,
                    **controls,
                    **review,
                )
            except CCWJointImputationError as exc:
                if pilot_callback is None:
                    raise
                any_group_failed = True
                pilot_callback(group_name, "failed", inputs, None, exc, binary_domains)
                continue
        else:
            completed = [[] for _ in draws]
            quality = {
                "person_trials": 0,
                "model_fitted": False,
                "applied": False,
                "method": "none_empty_endpoint_population",
            }
        _require(len(completed) == len(draws))
        for i, completed_rows in enumerate(completed):
            _require(len(completed_rows) == len(inputs))
            for item in completed_rows:
                key = item["person_trial_id"]
                _require(key in active and key not in draws[i])
                draws[i][key] = {**deepcopy(flat[key]), **{n: item[n] for n in targets}}
        if pilot_callback is not None:
            pilot_callback(group_name, "after", inputs, completed, quality, binary_domains)
        diagnostics[group_name] = quality
    _require(not any_group_failed)
    draws = _validate_flat_draws(draws, selected, flat)
    report = {
        "analysis_version": VERSION,
        "outcome": population["outcome"],
        "source_person_trials": len(rows),
        "modeled_person_trials": len(active),
        "endpoint_D2_required_person_trials": len(lag),
        "controls": controls,
        "seed": seed,
        "group_diagnostics": diagnostics,
        "incomplete_candidates_masked": dict(masks),
        "endpoint_specific_auxiliaries_used_only_in_MI": list(_AUX + _LAG_AUX),
        "mortality_only_completed_cache_reused": False,
        "observed_values_changed": False,
        "original_frame_changed": False,
        "structural_L1_imputed": False,
        "outcome_or_outcome_dates_imputed": False,
        "clinical_MAR_validated": False,
        "substantive_model_congeniality_established": False,
        "patient_values_published": False,
    }
    if mortality_prior_pilot:
        report["mortality_prior_pilot"] = PILOT_BINARY_PRIOR
    json.dumps(report, allow_nan=False)
    return draws, report
