from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, overload

from ._binding import extension_status
from ._binding import rust_module as rust_module
from ._calibrated_slope import CtnStage1 as CtnStage1
from .errors import FormulaError
from ._event_history import EventHistoryPredictor
from ._fit_request import fit_request, fit_table
from ._model import Model
from ._multinomial import MultinomialModel
from ._response_geometry import ResponseGeometryModel
from ._tables import normalize_table
from ._validation import FormulaValidation
from ._warnings import emit_inference_warnings

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from ._fit_request import FitOptions, ScalarFitOptions

# Every class ``load``/``loads`` can return; the payload header selects one.
LoadedModel: TypeAlias = (
    "Model | MultinomialModel | ResponseGeometryModel"
    " | EventHistoryPredictor"
)


def build_info() -> dict[str, Any]:
    """Return build/runtime metadata for the Rust extension.

    Reports whether ``gamfit._rust`` was importable and, when available, the
    build-time information the extension exposes. ``commit``, ``dirty`` and
    ``model_payload_version`` tell two engines apart. The crate ``version``
    below is the static release line, which every commit between releases
    shares. ``gamfit.__version__`` also names the commit when the build was
    stamped by ``scripts/gamfit_version.py``, as ``./build.sh maturin`` does.

    Returns
    -------
    dict
        Always contains ``available`` (bool) and ``module`` (str). When the
        extension loaded it also contains:

        - ``version`` (str): the gam-pyffi crate version, the release line in
          ``pyproject.toml``.
        - ``commit`` (str or None): the full hash of the gam commit the
          extension was built from; None when the build had no gam git tree
          to read, as for a build from an unpacked sdist.
        - ``dirty`` (bool or None): whether the tracked files differed from
          ``commit`` at build time, so that the extension is not exactly that
          commit's engine; None when ``commit`` is None.
        - ``model_payload_version`` (int): the saved-model format this engine
          writes. A model saved with a newer payload version is refused by name.
        - ``cuda_diagnostics`` (dict).

        When the extension did not load, ``reason`` describes why.

    Examples
    --------
    >>> info = gamfit.build_info()
    >>> info["available"]
    True
    """
    return extension_status()


_PUBLIC_CLASSES: dict[str, Callable[[Any], Any]] = {
    "_FittedModel": Model,
    "_MultinomialModel": MultinomialModel,
    "_ResponseGeometryModel": ResponseGeometryModel,
    "_EventHistoryPredictor": EventHistoryPredictor,
}


def _public(native: Any) -> Any:
    """The model of the public API around a compiled one; callers name what can come."""
    return _PUBLIC_CLASSES[type(native).__name__](native)


@overload
def fit(
    data: Any,
    formula: str,
    *,
    family: Literal["multinomial"],
    warm_start_from: None = ...,
    response_geometry: None = ...,
    **options: Unpack[ScalarFitOptions],
) -> MultinomialModel: ...


@overload
def fit(
    data: Any,
    formula: str,
    *,
    family: str = ...,
    warm_start_from: Model | None = ...,
    response_geometry: None = ...,
    **options: Unpack[ScalarFitOptions],
) -> Model: ...


@overload
def fit(
    data: Any,
    formula: str,
    *,
    family: str = ...,
    response_geometry: str,
    response_columns: Sequence[str],
    fisher_rao_w: Any | None = ...,
    **options: Unpack[ScalarFitOptions],
) -> ResponseGeometryModel: ...


def fit(
    data: Any,
    formula: str,
    *,
    family: str = "auto",
    negative_binomial_theta: float | None = None,
    expectile_tau: float | Sequence[float] | None = None,
    offset: str | None = None,
    weights: str | None = None,
    transformation_normal_stage1: Model | CtnStage1 | None = None,
    survival_likelihood: str | None = None,
    baseline_target: str | None = None,
    baseline_scale: float | None = None,
    baseline_shape: float | None = None,
    baseline_rate: float | None = None,
    baseline_makeham: float | None = None,
    z_column: str | None = None,
    residual_columns: Sequence[str] | None = None,
    link: str | None = None,
    slope_formula: str | None = None,
    frailty_kind: str | None = None,
    frailty_sd: float | None = None,
    hazard_loading: str | None = None,
    scale_dimensions: bool | None = None,
    firth: bool | None = None,
    noise_formula: str | None = None,
    noise_offset: str | None = None,
    warm_start_from: Model | None = None,
    precision_hyperpriors: Any | None = None,
    response_geometry: str | None = None,
    response_columns: Sequence[str] | None = None,
    fisher_rao_w: Any | None = None,
    smooths: Mapping[Any, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> Model | MultinomialModel | ResponseGeometryModel:
    """Fit a model from a formula and a table.

    Parameters
    ----------
    data:
        A pandas or polars DataFrame, a pyarrow Table, a dict of columns or a list of records.
    formula:
        ``"response ~ term + term"``, for example ``"y ~ s(x) + te(space, time) + group(site)"``.
        ``docs/formulas.md`` lists the terms.
    family:
        ``"gaussian"``, ``"binomial"``, ``"poisson"``, ``"gamma"``, ``"inverse-gaussian"``,
        ``"beta"``, ``"tweedie"``, ``"negative-binomial"``, ``"student-t"``, ``"expectile"``,
        ``"multinomial"``, ``"royston-parmar"``, ``"bernoulli-marginal-slope"`` or
        ``"transformation-normal"``. ``"auto"`` reads the response: 0 and 1 are binomial, other
        whole numbers from 0 up are Poisson, and any other number is Gaussian. Name the family
        for a rating from 0 to 5, which would pass for a count.
    negative_binomial_theta:
        Fixed size parameter of ``"negative-binomial"``. Estimated when left out.
    expectile_tau:
        Level between 0 and 1 for ``"expectile"``, or an increasing list of levels. A list is
        fitted as one model whose curves never cross; ``predict`` then returns one column per
        level.
    offset, weights:
        Names of the offset column and of the column of observation weights.
    transformation_normal_stage1:
        For a marginal-slope model, how to calibrate the raw score first: a
        :class:`CtnStage1` with folds or groups, or a fitted transformation-normal
        :class:`Model`. The outcome is fitted on out-of-fold scores.
    survival_likelihood:
        ``"transformation"`` (default), ``"weibull"``, ``"location-scale"``,
        ``"marginal-slope"``, ``"latent"`` or ``"latent-binary"``.
    baseline_target:
        Parametric shape that the survival baseline is shrunk toward: ``"linear"``,
        ``"weibull"``, ``"gompertz"`` or ``"gompertz-makeham"``.
    baseline_scale, baseline_shape, baseline_rate, baseline_makeham:
        Its parameters, all positive: scale and shape for Weibull, rate for the two Gompertz
        forms, and the added constant hazard for Gompertz-Makeham. Picked from the data when
        left out.
    z_column:
        Column with the score of a marginal-slope model.
    residual_columns:
        Genetic features that enter a ``"bernoulli-marginal-slope"`` model beside the score,
        with one shrunken coefficient each. A column whose mean is not zero given the
        covariates is refused.
    link:
        Link function, when it is not the default of the family. ``"flexible(probit)"`` starts
        from that link and estimates its shape.
    slope_formula:
        Terms for how the effect of the score varies in a marginal-slope model.
    frailty_kind:
        ``"gaussian-shift"`` or ``"hazard-multiplier"``, for survival models with frailty.
    frailty_sd:
        Fixed standard deviation of the frailty. Left out, latent hazard-multiplier models
        estimate it.
    hazard_loading:
        ``"full"`` or ``"loaded-vs-unloaded"``, for ``frailty_kind="hazard-multiplier"``.
    scale_dimensions:
        Learn how much each axis matters in every ``matern`` and ``duchon`` term.
    firth:
        Firth's bias-reduced fit for binomial models. Coefficients stay finite when the
        covariates separate the two classes.
    noise_formula:
        Terms for the spread, such as ``"s(x)"``. This makes a location-scale model: the
        standard deviation for Gaussian, the scale of the latent threshold for binomial, and
        the dispersion for gamma, beta, negative-binomial and tweedie.
    noise_offset:
        Offset column of the noise formula, or of the slope formula in a marginal-slope model.
    warm_start_from:
        A fitted :class:`Model` with the same formula to start from. It saves time and does
        not change which optimum is reported. ``model.notes`` says how it was used.
    precision_hyperpriors:
        Gamma priors on the smoothing parameters, as ``{label: (shape, rate)}``. A label is the
        name of a term, such as ``"g"`` for ``group(g)``, or ``"g:0"`` for the first of its
        penalties. ``(1, 0)`` is the flat prior that every other penalty has, and a large shape
        holds the smoothing parameter near ``shape / rate``. For standard fits and the survival
        likelihoods ``"transformation"`` and ``"weibull"``.
    response_geometry:
        The space of a response with several columns: ``"sphere"``, ``"simplex"``, ``"spd"``,
        ``"grassmann(k=2)"``, ``"stiefel(k=2)"``, ``"poincare"`` or
        ``"constant_curvature(curvature=1)"``. See ``docs/response-geometry.md``.
    response_columns:
        The columns of that response, matrices row by row. The left side of the formula is
        then only a label.
    fisher_rao_w:
        Precision of its residuals: one ``(p, p)`` matrix, or ``(n, p, p)`` with one per row.
    smooths:
        Settings of smooth terms as objects from :mod:`gamfit.smooth`, by column or tuple of
        columns. Use it for arrays, such as your own centers:
        ``smooths={("x", "z"): Duchon(centers=centers)}``. An option set here and in the
        formula is refused.
    config:
        Settings without a keyword of their own:

        - Survival: ``time_num_internal_knots`` (default 8) and ``time_degree`` (3) of the
          baseline's spline over log time. ``threshold_time_k`` and ``sigma_time_k`` let the
          location and the scale of a ``"location-scale"`` fit change over follow-up, with that
          many basis functions, and ``slope_time_k`` the slope of a ``"marginal-slope"`` fit.
          ``survival_distribution`` is the residual law of a ``"location-scale"`` fit:
          ``"gaussian"`` (default), ``"logistic"`` or ``"gumbel"``.
        - Marginal slope: ``latent_measure``, the distribution of the score, see
          ``docs/marginal-slope.md``. ``declared_latent_law`` gives it as
          ``{"nodes": [...], "weights": [...]}``, and ``"frozen_score": True`` is the same as
          ``"latent_measure": "gaussian"``.
        - ``"transformation-normal"``: ``transformation_normal_config``, the options of the
          response's basis, named as in :class:`CtnStage1`.
        - ``gpu``: ``"auto"``, ``"off"`` or ``"required"``; see ``docs/performance.md``.
        - ``group_metadata``: a mapping that is saved with the model.

    Returns
    -------
    Model or MultinomialModel or ResponseGeometryModel
        A :class:`MultinomialModel` for ``"multinomial"``, a :class:`ResponseGeometryModel`
        with ``response_geometry``, and a :class:`Model` otherwise.

    Raises
    ------
    GamfitError
        When the request, the data or the fit is refused. The message says what to do; the
        classes are in :mod:`gamfit.errors`.
    TypeError
        When an argument has the wrong type.
    """
    geometry_options = {
        "response_columns": response_columns,
        "fisher_rao_w": fisher_rao_w,
    }
    if response_geometry is None:
        for name, value in geometry_options.items():
            if value is not None:
                raise FormulaError(f"{name} needs response_geometry")
    elif response_columns is None:
        raise FormulaError("response_columns is required when response_geometry is set")
    elif warm_start_from is not None:
        raise FormulaError("warm_start_from is not supported with response_geometry")

    if warm_start_from is not None and not isinstance(warm_start_from, Model):
        raise TypeError(
            "warm_start_from takes a fitted gamfit.Model; got "
            f"{type(warm_start_from).__name__}"
        )
    payload = fit_request(
        {
            "family": family,
            "negative_binomial_theta": negative_binomial_theta,
            "expectile_tau": expectile_tau,
            "offset": offset,
            "weights": weights,
            "transformation_normal_stage1": transformation_normal_stage1,
            "survival_likelihood": survival_likelihood,
            "baseline_target": baseline_target,
            "baseline_scale": baseline_scale,
            "baseline_shape": baseline_shape,
            "baseline_rate": baseline_rate,
            "baseline_makeham": baseline_makeham,
            "z_column": z_column,
            "residual_columns": residual_columns,
            "link": link,
            "slope_formula": slope_formula,
            "frailty_kind": frailty_kind,
            "frailty_sd": frailty_sd,
            "hazard_loading": hazard_loading,
            "scale_dimensions": scale_dimensions,
            "firth": firth,
            "noise_formula": noise_formula,
            "noise_offset": noise_offset,
            "precision_hyperpriors": precision_hyperpriors,
            "smooths": smooths,
            "config": config,
        },
        caller="fit",
    )

    if response_geometry is not None and response_columns is not None:
        response_columns = list(response_columns)
        factors = rust_module().fit_factor_columns(
            formula, json.dumps(payload), next(iter(response_columns), None)
        )
        rows, payload["training_table_kind"] = normalize_table(data, factors=factors)
        native = rust_module().fit_response_geometry_table(
            rows,
            formula,
            json.dumps(payload),
            response_geometry,
            response_columns,
            fisher_rao_w,
        )
        emit_inference_warnings(native.inference_notes)
        return ResponseGeometryModel(native)
    rows, payload["training_table_kind"] = fit_table(data, formula, payload)
    model: Model | MultinomialModel = _public(
        rust_module().fit_table(
            rows,
            formula,
            json.dumps(payload),
            None if warm_start_from is None else warm_start_from._prediction_model,
        )
    )
    if isinstance(model, Model):
        emit_inference_warnings(model._prediction_model.inference_notes)
    return model


def load(path: str | Path) -> LoadedModel:
    """Load a fitted model previously written with its ``save(path)`` method.

    Reads the file and dispatches through :func:`loads`.

    Parameters
    ----------
    path : str or pathlib.Path
        Filesystem path to the serialized model file.

    Returns
    -------
    Model, MultinomialModel, ResponseGeometryModel or EventHistoryPredictor
        Fitted model ready for prediction.

    Examples
    --------
    >>> model = gamfit.load("model.gam")
    >>> model.predict(test_df)
    """
    return loads(Path(path).read_bytes())


def loads(model_bytes: bytes) -> LoadedModel:
    """Load a fitted model from an in-memory bytes payload.

    The header of a saved model names its kind, which decides the class of the result.

    Parameters
    ----------
    model_bytes : bytes
        What :meth:`Model.save` writes and :meth:`Model.dumps` returns.

    Returns
    -------
    Model, MultinomialModel, ResponseGeometryModel or EventHistoryPredictor
        Fitted model ready for prediction.

    Raises
    ------
    GamfitError
        If the payload is malformed or incompatible with the current engine.

    Examples
    --------
    >>> with open("model.gam", "rb") as fh:
    ...     model = gamfit.loads(fh.read())
    """
    if isinstance(model_bytes, str):
        raise TypeError("loads takes the bytes of a saved model; load takes the path of its file")
    model: LoadedModel = _public(rust_module().open_saved_model(bytes(model_bytes)))
    return model


def validate_formula(
    data: Any, formula: str, **options: Unpack[FitOptions]
) -> FormulaValidation:
    """Check a formula against a dataset without fitting.

    Takes the request options of :func:`fit` with the same meaning, and builds
    the same request and its designs. What it refuses, :func:`fit` refuses with
    the same error. The arguments of :func:`fit` that act outside its request
    are not accepted: ``warm_start_from``, ``fisher_rao_w`` and the
    ``response_*`` group.

    Returns
    -------
    FormulaValidation
        The model the formula describes and the data it would be fitted to.
    """
    payload = fit_request(options, caller="validate_formula")
    rows, _ = fit_table(data, formula, payload)
    found = rust_module().validate_formula(rows, formula, json.dumps(payload))
    return FormulaValidation(**found)
