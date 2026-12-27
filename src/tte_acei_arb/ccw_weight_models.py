from collections.abc import Mapping
from dataclasses import dataclass, field
from math import fsum
from numbers import Real
import warnings
import numpy as np
from scipy.special import expit
from statsmodels.genmod.families import Binomial, Poisson
from statsmodels.genmod.generalized_linear_model import GLM
from .medication_audit import AuditInputError

TIME_EDGES = (0.0, 2.0, 7.0, 30.0, 90.0, 180.0, 365.0)
_IDENTIFIERS = {
    "id",
    "patient",
    "patientid",
    "patid",
    "person",
    "personid",
    "encounter",
    "encounterid",
    "record_key",
    "recordid",
    "visit",
    "visitid",
    "cloneid",
}
_OUTCOME_TOKENS = {"outcome", "death", "mortality", "event", "survival", "mace", "make90"}


def _require(condition, message="Working-model input is invalid; no row values logged."):
    if not condition:
        raise AuditInputError(message)


def _number(value):
    try:
        return (
            isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value)
        )
    except (ValueError, TypeError, OverflowError):
        return False


def _safe_list(values):
    try:
        return list(values)
    except (ValueError, TypeError, OverflowError):
        raise AuditInputError("Working-model sequence conversion failed; no values logged.") from None


def _float_array(values):
    try:
        return np.asarray(values, dtype=float)
    except (ValueError, TypeError, OverflowError):
        raise AuditInputError("Working-model numeric conversion failed; no values logged.") from None


def _rows(rows):
    result = _safe_list(rows)
    _require(bool(result) and all(isinstance(row, Mapping) for row in result))
    return result


def _field_names(numeric, categorical, response=()):
    fields = tuple(_safe_list(numeric)) + tuple(_safe_list(categorical))
    _require(all(isinstance(name, str) for name in fields))
    _require(len(fields) == len(set(fields)))
    for name in fields:
        _require(isinstance(name, str) and name.strip() and name not in response)
        lower = name.casefold()
        tokens = set(lower.replace(".", "_").split("_"))
        _require(
            lower not in _IDENTIFIERS
            and not lower.endswith("_id")
            and "_id_" not in lower
            and not tokens & _OUTCOME_TOKENS,
            "Identifiers and outcome fields cannot be working-model predictors.",
        )
    return fields


def _category(value):
    _require(
        isinstance(value, (str, Real, bool, np.bool_))
        and value is not None
        and (not isinstance(value, str) or bool(value.strip()))
        and (not isinstance(value, Real) or isinstance(value, (bool, np.bool_)) or _number(value))
    )
    return type(value).__name__, str(value)


@dataclass
class TrainingEncoder:
    """Private stable training schema; raw categorical levels are not diagnostics."""

    numeric: tuple
    categorical: tuple
    centers: dict = field(repr=False)
    scales: dict = field(repr=False)
    extents: dict = field(repr=False)
    levels: dict = field(repr=False)
    retained_numeric: tuple = ()

    @classmethod
    def fit(cls, rows, numeric=(), categorical=(), *, response=()):
        rows = _rows(rows)
        _field_names(numeric, categorical, response)
        centers, scales, extents, levels, retained = {}, {}, {}, {}, []
        with np.errstate(over="ignore", invalid="ignore"):
            for name in numeric:
                values = [row.get(name) for row in rows]
                _require(
                    all(_number(v) for v in values),
                    "Predictors must be complete and finite; no imputation is performed.",
                )
                array = _float_array(values)
                center, scale = float(array.mean()), float(array.std(ddof=0))
                _require(np.isfinite(center) and np.isfinite(scale))
                centers[name], scales[name], extents[name] = (
                    center,
                    scale,
                    (float(array.min()), float(array.max())),
                )
                if scale > 0:
                    retained.append(name)
        for name in categorical:
            levels[name] = tuple(sorted({_category(row.get(name)) for row in rows}))
        return cls(
            tuple(numeric), tuple(categorical), centers, scales, extents, levels, tuple(retained)
        )

    def support_diagnostics(self, rows):
        rows = _rows(rows)
        outside, unseen = 0, 0
        for row in rows:
            for name in self.numeric:
                value = row.get(name)
                _require(
                    _number(value),
                    "Predictors must be complete and finite; no imputation is performed.",
                )
                outside += not self.extents[name][0] <= value <= self.extents[name][1]
            for name in self.categorical:
                unseen += _category(row.get(name)) not in self.levels[name]
        return {
            "prediction_rows": len(rows),
            "numeric_cells_outside_training_range": int(outside),
            "categorical_cells_outside_training_support": int(unseen),
        }

    def transform(self, rows):
        rows = _rows(rows)
        support = self.support_diagnostics(rows)
        _require(
            support["categorical_cells_outside_training_support"] == 0,
            "Prediction categories are outside training support; no level values logged.",
        )
        columns = [np.ones(len(rows), dtype=float)]
        columns.extend(
            _float_array([(row[name] - self.centers[name]) / self.scales[name] for row in rows])
            for name in self.retained_numeric
        )
        for name in self.categorical:
            columns.extend(
                _float_array([_category(row[name]) == level for row in rows])
                for level in self.levels[name][1:]
            )
        matrix = np.column_stack(columns)
        _require(np.isfinite(matrix).all())
        return matrix

    def diagnostics(self):
        return {
            "numeric_predictors": len(self.numeric),
            "categorical_predictors": len(self.categorical),
            "constant_numeric_columns_dropped": len(self.numeric) - len(self.retained_numeric),
            "constant_categorical_columns_dropped": sum(len(v) == 1 for v in self.levels.values()),
            "encoded_columns_including_intercept": 1
            + len(self.retained_numeric)
            + sum(len(v) - 1 for v in self.levels.values()),
            "numeric_standardization": "training_mean_population_SD",
            "categorical_reference_columns_dropped": True,
            "categorical_level_values_published": False,
        }


def _binary(rows, field_name):
    values = [row.get(field_name) for row in rows]
    _require(
        all(isinstance(v, (Real, bool, np.bool_)) and np.isfinite(v) and v in (0, 1) for v in values),
        "The named response must contain only observed zero/one values.",
    )
    return _float_array(values)


def _ridge(endog, exog, family, alpha, *, offset=None, start=None):
    _require(_number(alpha) and alpha > 0)
    penalties = np.full(exog.shape[1], alpha, dtype=float)
    penalties[0] = 0.0
    try:
        with (
            warnings.catch_warnings(record=True) as captured,
            np.errstate(over="ignore", invalid="ignore", divide="ignore"),
        ):
            warnings.simplefilter("always")
            model = GLM(endog, exog, family=family, offset=offset)
            fitted = model.fit_regularized(
                alpha=penalties, L1_wt=0.0, start_params=start, opt_method="bfgs"
            )
            params = np.asarray(fitted.params, dtype=float)
            gradient = -model.score(params) / len(endog) + penalties * params
        _require(
            np.isfinite(params).all()
            and np.isfinite(gradient).all()
            and np.max(np.abs(gradient)) <= 1e-4,
            "The regularized working model did not reach a finite stationary solution.",
        )
    except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError):
        raise AuditInputError(
            "The regularized working model could not be fitted; no row values logged."
        ) from None
    return params, {
        "penalty_alpha": float(alpha),
        "penalty": "L2",
        "intercept_penalized": False,
        "fit_warning_count": len(captured),
        "stationarity_verified": True,
        "maximum_absolute_penalized_gradient": float(np.max(np.abs(gradient))),
    }


@dataclass
class ProbabilityModel:
    encoder: TrainingEncoder = field(repr=False)
    coefficients: np.ndarray | None = field(repr=False)
    constant: float | None
    diagnostics: dict

    def predict(self, rows):
        matrix = self.encoder.transform(rows)
        if self.constant is not None:
            return np.full(len(matrix), self.constant, dtype=float)
        probabilities = expit(matrix @ self.coefficients)
        _require(
            np.isfinite(probabilities).all() and ((0 <= probabilities) & (probabilities <= 1)).all()
        )
        return probabilities


def fit_binomial_probability(
    rows, *, response, numeric_predictors=(), categorical_predictors=(), alpha=0.01
):
    rows = _rows(rows)
    _require(isinstance(response, str) and bool(response) and _number(alpha) and alpha > 0)
    encoder = TrainingEncoder.fit(
        rows, numeric_predictors, categorical_predictors, response=(response,)
    )
    y, x = _binary(rows, response), encoder.transform(rows)
    unique = np.unique(y)
    diagnostics = {
        "model": "regularized_binomial_probability",
        "training_rows": len(rows),
        **encoder.diagnostics(),
        "response_class_counts": {"0": int(np.sum(y == 0)), "1": int(np.sum(y == 1))},
        "probabilities_clipped": False,
        "imputation_performed": False,
    }
    if len(unique) == 1:
        diagnostics.update(fit_performed=False, constant_response=True, positivity_boundary=True)
        return ProbabilityModel(encoder, None, float(unique[0]), diagnostics)
    params, fit = _ridge(y, x, Binomial(), alpha)
    diagnostics.update(fit, fit_performed=True, constant_response=False, positivity_boundary=False)
    return ProbabilityModel(encoder, params, None, diagnostics)


@dataclass
class PiecewiseIntervals:
    person_indices: np.ndarray
    bin_indices: np.ndarray
    exposure: np.ndarray
    censor_events: np.ndarray
    zero_duration_indices: tuple


def expand_piecewise_intervals(durations, censor_events):
    durations, censor_events = _safe_list(durations), _safe_list(censor_events)
    _require(len(durations) == len(censor_events) and bool(durations))
    people, bins, exposure, events, zero = [], [], [], [], []
    for i, (duration, event) in enumerate(zip(durations, censor_events, strict=True)):
        _require(
            _number(duration)
            and 0 <= duration <= 365
            and isinstance(event, (Real, bool, np.bool_))
            and np.isfinite(event)
            and event in (0, 1)
        )
        if duration == 0:
            zero.append(i)
            continue
        for j, (left, right) in enumerate(zip(TIME_EDGES[:-1], TIME_EDGES[1:], strict=True)):
            time = max(0.0, min(float(duration), right) - left)
            if time > 0:
                people.append(i)
                bins.append(j)
                exposure.append(time)
                events.append(int(event and left < duration <= right))
    return PiecewiseIntervals(
        np.asarray(people, dtype=int),
        np.asarray(bins, dtype=int),
        np.asarray(exposure, dtype=float),
        np.asarray(events, dtype=float),
        tuple(zero),
    )


@dataclass
class PiecewiseCensorModel:
    encoder: TrainingEncoder = field(repr=False)
    coefficients: np.ndarray | None = field(repr=False)
    supported_bins: tuple
    kind: str
    diagnostics: dict

    def predict_survival(self, rows, times):
        x = self.encoder.transform(rows)
        times = _float_array(_safe_list(times))
        _require(times.ndim == 1 and np.isfinite(times).all() and ((0 <= times) & (times <= 365)).all())
        if self.kind == "no_positive_followup":
            _require(
                not np.any(times > 0), "No positive follow-up supports a censor survival prediction."
            )
        required = {j for j, left in enumerate(TIME_EDGES[:-1]) if np.any(times > left)}
        _require(required <= set(self.supported_bins), "Requested time bins have no training exposure.")
        if self.kind in ("no_censor_events", "no_positive_followup"):
            return np.ones((len(x), len(times)), dtype=float)
        base = x @ self.coefficients[: x.shape[1]]
        integrated = np.zeros((len(x), len(times)), dtype=float)
        effects = {self.supported_bins[0]: 0.0}
        effects.update(
            {j: self.coefficients[x.shape[1] + k] for k, j in enumerate(self.supported_bins[1:])}
        )
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            for j in required:
                exposure = np.maximum(0.0, np.minimum(times, TIME_EDGES[j + 1]) - TIME_EDGES[j])
                integrated += np.exp(base + effects[j])[:, None] * exposure[None, :]
            survival = np.exp(-integrated)
        _require(
            np.isfinite(survival).all() and ((0 <= survival) & (survival <= 1)).all(),
            "Censor survival prediction is not finite.",
        )
        return survival


def fit_piecewise_censor_survival(
    rows, *, duration, censor_event, numeric_predictors=(), categorical_predictors=(), alpha=0.01
):
    rows = _rows(rows)
    _require(
        isinstance(duration, str)
        and isinstance(censor_event, str)
        and duration != censor_event
        and _number(alpha)
        and alpha > 0
    )
    _field_names(numeric_predictors, categorical_predictors, (duration, censor_event))
    response = _binary(rows, censor_event)
    intervals = expand_piecewise_intervals([row.get(duration) for row in rows], response)
    zero_duration_indices = set(intervals.zero_duration_indices)
    positive_indices = [i for i in range(len(rows)) if i not in zero_duration_indices]
    training = [rows[i] for i in positive_indices] or rows
    encoder = TrainingEncoder.fit(
        training, numeric_predictors, categorical_predictors, response=(duration, censor_event)
    )
    # Validate every supplied row; zero-duration rows create no fake exposure.
    encoder.support_diagnostics(rows)
    supported = tuple(sorted(set(intervals.bin_indices.tolist())))
    diagnostics = {
        "model": "regularized_piecewise_exponential_censor_survival",
        **encoder.diagnostics(),
        "original_person_rows": len(rows),
        "positive_duration_person_rows": len(positive_indices),
        "zero_duration_person_rows": len(intervals.zero_duration_indices),
        "interval_rows": len(intervals.exposure),
        "total_exposure": float(fsum(intervals.exposure)),
        "censor_events": int(intervals.censor_events.sum()),
        "zero_duration_censor_events_not_fitted": int(
            sum(response[i] for i in intervals.zero_duration_indices)
        ),
        "time_bin_edges": list(TIME_EDGES),
        "time_bins_with_training_exposure": len(supported),
        "no_censor_events": not bool(intervals.censor_events.sum()),
        "imputation_performed": False,
        "zero_duration_fake_exposure_added": False,
    }
    if not len(intervals.exposure):
        diagnostics["fit_performed"] = False
        return PiecewiseCensorModel(encoder, None, supported, "no_positive_followup", diagnostics)
    if not intervals.censor_events.sum():
        diagnostics["fit_performed"] = False
        return PiecewiseCensorModel(encoder, None, supported, "no_censor_events", diagnostics)
    interval_rows = [rows[i] for i in intervals.person_indices]
    x = encoder.transform(interval_rows)
    dummies = [np.asarray(intervals.bin_indices == j, dtype=float) for j in supported[1:]]
    if dummies:
        x = np.column_stack((x, *dummies))
    start = np.zeros(x.shape[1])
    start[0] = np.log(intervals.censor_events.sum() / intervals.exposure.sum())
    params, fit = _ridge(
        intervals.censor_events, x, Poisson(), alpha, offset=np.log(intervals.exposure), start=start
    )
    diagnostics.update(
        fit, fit_performed=True, numeric_standardization_unit="positive_duration_original_person"
    )
    return PiecewiseCensorModel(encoder, params, supported, "fitted", diagnostics)
