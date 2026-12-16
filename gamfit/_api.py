from __future__ import annotations

import json
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, overload

from ._binding import RustExtensionUnavailableError, extension_status
from ._binding import rust_module as rust_module
from ._calibrated_slope import CtnStage1 as CtnStage1
from ._exceptions import map_exception
from ._fit_request import fit_request, fit_table
from ._model import Model
from ._response_geometry import ResponseGeometryModel, fit_response_geometry
from ._validation import FormulaValidation
from ._warnings import emit_inference_warnings

if TYPE_CHECKING:
    from typing_extensions import Unpack

    from ._fit_request import FitOptions, ScalarFitOptions
    from ._joint_events import JointEventModel
    from ._model import MultinomialModel

# ``family`` spellings that route ``fit`` to the multinomial-logit solver; the
# runtime check also folds case and ``_``/``-``, which a Literal cannot express.
MultinomialFamily: TypeAlias = Literal[
    "multinomial",
    "multinomial-logit",
    "multinomial_logit",
    "categorical",
    "categorical-logit",
    "categorical_logit",
    "softmax",
]
# Every class ``load``/``loads`` can return; the payload header selects one.
LoadedModel: TypeAlias = (
    "Model | MultinomialModel | ResponseGeometryModel"
    " | JointEventModel"
)


@dataclass(frozen=True, slots=True)
class SharedPrecisionGroup:
    """Cross-fit shared precision group of one penalized term.

    ``name`` is the shared precision coordinate. By default it selects the
    penalized term of that name in every model. ``labels`` can override that
    with either one term name for all models or a mapping keyed by the model
    name/index supplied to :func:`cross_fit_shared_precision_groups`.
    ``penalty`` picks one penalty block, by its 0-based position among the
    term's blocks, when the term has several (a double-penalty smooth, a
    tensor product). ``shape`` and ``rate`` are the ``Gamma(a, b)`` hyperprior
    on the shared precision.
    """

    name: str
    shape: float = 1.0
    rate: float = 0.0
    labels: str | Mapping[str | int, str] | None = None
    penalty: int | None = None


def _normalize_shared_precision_group(
    value: Any,
    default_name: str | None = None,
) -> SharedPrecisionGroup:
    if isinstance(value, SharedPrecisionGroup):
        return value
    if isinstance(value, Mapping):
        name = value.get("name", default_name)
        if name is None:
            raise ValueError("shared precision group mapping needs a name")
        shape = value.get("shape", 1.0)
        rate = value.get("rate", 0.0)
        labels = value.get("labels")
        penalty = value.get("penalty")
        return SharedPrecisionGroup(
            name=str(name),
            shape=float(shape),
            rate=float(rate),
            labels=labels,
            penalty=None if penalty is None else int(penalty),
        )
    if default_name is not None:
        shape, rate = value
        return SharedPrecisionGroup(default_name, float(shape), float(rate))
    raise TypeError("shared precision groups must be SharedPrecisionGroup or mapping entries")


def _normalize_shared_precision_groups(groups: Any) -> list[SharedPrecisionGroup]:
    if isinstance(groups, Mapping):
        return [
            _normalize_shared_precision_group(value, str(name))
            for name, value in groups.items()
        ]
    return [_normalize_shared_precision_group(value) for value in groups]


def _normalize_model_mapping(models: Any) -> list[tuple[str | int, Model]]:
    if isinstance(models, Mapping):
        items = list(models.items())
    else:
        items = list(enumerate(models))
    out: list[tuple[str | int, Model]] = []
    for key, model in items:
        if not isinstance(model, Model):
            raise TypeError("cross-fit shared precision groups require Model instances")
        out.append((key, model))
    return out


def _shared_group_label(group: SharedPrecisionGroup, model_key: str | int) -> str:
    labels = group.labels
    if labels is None:
        return group.name
    if isinstance(labels, str):
        return labels
    if model_key in labels:
        return str(labels[model_key])
    key_text = str(model_key)
    if key_text in labels:
        return str(labels[key_text])
    raise ValueError(
        f"shared precision group {group.name!r} has no label for model {model_key!r}"
    )


def cross_fit_shared_precision_groups(
    models: Sequence[Model] | Mapping[str, Model],
    groups: Sequence[SharedPrecisionGroup | Mapping[str, Any]] | Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    """Compute EB precision updates shared across separately fitted models.

    Each group gives one penalized term a single precision ``tau`` across the
    models, with the term's penalty ``S`` (on the function, in each model's
    own basis) as its prior: ``beta | tau ~ N(m, c (tau nu S)^+)``,
    ``tau ~ Gamma(a, b)``. The EM / Fellner-Schall update computed by the
    engine (``gam::inference::shared_precision``) is

    ``tau = (sum_f rank(S_f) + 2 (a - 1)) / (sum_f E_f + 2 b)``, with
    ``E_f = nu_f ((beta_f - m_f)' S_f (beta_f - m_f) + tr(S_f Vb_f)) / c_f``,

    where ``Vb_f`` is the model's conditional coefficient covariance, ``c_f``
    its covariance scale (``sigma²`` for a Gaussian fit) and ``nu_f`` the
    normalization its stored penalty was divided by. ``lambda`` is ``tau``,
    and each fit's ``implied_lambda = tau nu_f`` is its smoothing parameter
    under the shared precision. A model without the term is skipped for that
    group.

    Parameters
    ----------
    models:
        Sequence or mapping of fitted :class:`gamfit.Model` objects.
    groups:
        Shared precision groups, either as :class:`SharedPrecisionGroup`
        instances or mappings with ``name`` / ``shape`` / ``rate`` fields.

    Returns
    -------
    dict
        Rust-produced update payload keyed by shared precision group.

    Raises
    ------
    TypeError
        If ``models`` does not contain :class:`Model` instances or a group
        cannot be normalized.
    ValueError
        If the engine refuses the request: no models or groups, duplicate
        group names, a bad hyperprior, a group matching no model, matched
        penalties of different ranks, or a multi-block term without
        ``penalty``.
    """

    model_items = _normalize_model_mapping(models)
    group_specs = _normalize_shared_precision_groups(groups)

    rust = rust_module()
    group_payloads: list[dict[str, Any]] = []
    for group in group_specs:
        group_payloads.append(
            {
                "name": group.name,
                "shape": float(group.shape),
                "rate": float(group.rate),
                "labels": [
                    _shared_group_label(group, key) for key, _model in model_items
                ],
                "penalty": group.penalty,
            }
        )
    try:
        raw = rust.cross_fit_shared_precision_groups_json(
            [model._prediction_model for _key, model in model_items],
            json.dumps(
                {
                    "models": [key for key, _model in model_items],
                    "groups": group_payloads,
                }
            ),
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    fitted: dict[str, dict[str, Any]] = json.loads(raw)
    return fitted


def build_info() -> dict[str, Any]:
    """Return build/runtime metadata for the Rust extension.

    Reports whether ``gamfit._rust`` was importable and, when available, the
    build-time information the extension exposes. ``commit``, ``dirty`` and
    ``model_payload_version`` tell two engines apart. The crate ``version``
    below is the static release line, which every commit between releases
    shares. ``gamfit.__version__`` also names the commit when the build was
    stamped by ``scripts/gamfit_version.py``, as ``./build.sh maturin`` does
    (gam#3157).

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
        - ``supported_model_classes`` (list of str) and ``cuda_diagnostics``
          (dict).

        When the extension did not load, ``reason`` describes why.

    Examples
    --------
    >>> info = gamfit.build_info()
    >>> info["available"]
    True
    """
    return extension_status()


def _warm_start_model_bytes(warm_start_from: Any) -> bytes | None:
    """The saved bytes of the fitted model a new fit resumes from, or ``None``."""
    if warm_start_from is None:
        return None
    if not isinstance(warm_start_from, Model):
        raise TypeError(
            "warm_start_from takes a fitted gamfit.Model; got "
            f"{type(warm_start_from).__name__}"
        )
    return bytes(warm_start_from._model_bytes)


def _normalize_fisher_rao_w(value: Any, *, n_rows: int, dim: int) -> Any:
    """Broadcast/validate Fisher-Rao precision blocks to ``(n_rows, dim, dim)``.

    Pure marshaling: the broadcasting and the finiteness / symmetry / PSD
    validation are the Rust single source of truth
    (``response_geometry_normalize_fisher_rao`` →
    ``gam::inference::fisher_rao::normalize_fisher_rao_blocks``), shared with the
    response-geometry path. Python only coerces the input to a float64 array.
    """
    import numpy as np

    arr = np.asarray(value, dtype=float)
    try:
        return rust_module().response_geometry_normalize_fisher_rao(
            arr, int(n_rows), int(dim)
        )
    except Exception as exc:
        raise map_exception(exc) from exc


def is_multinomial_family(family: str | None) -> bool:
    """Whether ``family`` names the softmax (multinomial-logit) likelihood.

    The spelling list lives in the engine (the predicate ``fit`` and the CLI
    route on); this only forwards to it.
    """
    if family is None:
        return False
    return bool(rust_module().is_multinomial_family_name(str(family)))


@overload
def fit(
    data: Any,
    formula: str,
    *,
    family: MultinomialFamily,
    warm_start_from: None = ...,
    response_geometry: None = ...,
    fisher_rao_w: Any | None = ...,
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
    fisher_rao_w: Any | None = ...,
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
    response_coordinates: str | None = ...,
    response_reference: int | None = ...,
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
    transformation_normal: bool | None = None,
    transformation_normal_stage1: Model | CtnStage1 | Mapping[str, Any] | None = None,
    survival_likelihood: str | None = None,
    survival_time_anchor: float | None = None,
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
    flexible_link: bool | None = None,
    warm_start_from: Model | None = None,
    precision_hyperpriors: Any | None = None,
    response_geometry: str | None = None,
    response_columns: Sequence[str] | None = None,
    response_coordinates: str | None = None,
    response_reference: int | None = None,
    fisher_rao_w: Any | None = None,
    latents: Mapping[str, Any] | None = None,
    penalties: Sequence[Any] | None = None,
    smooths: Mapping[Any, Any] | None = None,
    config: Mapping[str, Any] | None = None,
) -> Model | MultinomialModel | ResponseGeometryModel:
    """Fit a GAM model from a formula and tabular data.

    Parameters
    ----------
    data:
        Input table. Accepts a pandas DataFrame, pyarrow Table, dict of columns,
        list of records, or any object normalize_table understands.
    formula:
        Wilkinson-style formula string (e.g. ``"y ~ s(x1) + te(x2, x3)"``).
    family:
        Likelihood family, or ``"auto"`` to infer from the response. Corresponds
        to the ``--family`` CLI flag. Scalar fit values include ``"gaussian"``,
        ``"binomial"`` / ``"bernoulli"``, ``"poisson"``, ``"gamma"``,
        ``"inverse-gaussian"``, ``"beta"``, ``"tweedie"``, ``"negative-binomial"``,
        and the heavy-tailed ``"student-t"`` (identity link, scale and degrees
        of freedom estimated by LAML jointly with the smoothing parameters; the
        fitted values are reported as ``student_t_sigma`` / ``student_t_nu``).
        Each family has one spelling; any other spelling (``"nb"``, ``"tw"``,
        ``"student_t"``, ...) is refused with an error naming the accepted one.
        Binomial/Bernoulli link spellings accept
        ``"-logit"``, ``"-probit"``, ``"-cloglog"``, or a parenthesized link
        such as ``"bernoulli(probit)"``. Specialized values include
        ``"gaussian-location-scale"`` when ``noise_formula`` is supplied,
        ``"bernoulli-marginal-slope"``, ``"royston-parmar"``, and
        ``"transformation-normal"``. With ``family="auto"`` (the default) the
        response's values select the family on the bare ``y ~ s(x)`` path: a
        ``{0, 1}`` column is binomial/logit, a non-negative integer **count**
        column (finite, ``>= 0``, integer-valued, with at least one value
        ``>= 2``) is Poisson/log, and any other numeric column is
        Gaussian/identity. An explicit ``family=`` always overrides this
        inference — e.g. pass ``family="gaussian"`` to fit an integer rating
        column such as ``0..5`` (which matches the count signature) as a
        continuous response.
    negative_binomial_theta:
        Optional fixed positive size/overdispersion parameter for
        ``family="negative-binomial"``. When omitted, Rust estimates theta.
        This is the Python spelling of CLI ``--negative-binomial-theta`` and
        the shared request field ``negative_binomial_theta``.
    expectile_tau:
        Optional expectile level in the open interval ``(0, 1)`` for
        ``family="expectile"``, or a strictly increasing sequence of levels.
        Passing it with any other family raises.
        A sequence is fitted jointly as one location-scale model whose level
        curves ``mu(x) + c_tau * E[sigma(x)]`` never cross; ``predict`` then
        returns an ``(n, K)`` array with one column per level. This is the
        Python spelling of CLI ``--expectile-tau`` (comma-separated) and the
        shared request field ``expectile_tau``.
    offset:
        Name of the offset column. Corresponds to ``--offset-column``.
    weights:
        Name of the observation-weight column. Corresponds to ``--weights-column``.
    transformation_normal:
        Fit a conditional transformation-normal model (``h(Y|x) ~ N(0,1))``).
        Corresponds to ``--transformation-normal``.
    transformation_normal_stage1:
        CTN recipe with explicit fold or group columns, or an already fitted
        standalone CTN :class:`Model` to freeze without refitting. Returns a
        native :class:`Model` containing a full-training CTN and an
        ordinary marginal-slope outcome fitted on OOF transformed scores.
        Prediction replays the saved CTN on the raw score. No influence
        absorber or second score normalization is applied. Cross-fitting
        alone supplies no orthogonality or outcome-calibration guarantee.
    survival_likelihood:
        Survival likelihood formulation. One of ``"transformation"``,
        ``"weibull"``, ``"location-scale"``, ``"marginal-slope"``,
        ``"latent"``, or ``"latent-binary"``. When omitted, every frontend
        resolves the same canonical default, ``"transformation"``.
        Corresponds to ``--survival-likelihood``.
    survival_time_anchor:
        Explicit centering anchor for the survival baseline time basis, in the
        data's own time units. When omitted the fit picks it from the likelihood
        mode and the truncation shape of the data: the robust interior median
        exit for ``"marginal-slope"`` and for any genuinely left-truncated
        dataset (any row entering above the time origin), the earliest entry age
        otherwise. Re-centering is an exact affine reparameterization of the
        baseline offset, so this selects the frame the smoothing selection sees
        rather than the model being fitted. Corresponds to the fit-request
        document key ``survival_time_anchor``.
    baseline_target:
        Parametric baseline target for survival models. One of ``"linear"``,
        ``"weibull"``, ``"gompertz"``, ``"gompertz-makeham"``. Corresponds to
        ``--baseline-target``.
    baseline_scale:
        Weibull baseline scale (>0) when ``baseline_target="weibull"``.
        Corresponds to ``--baseline-scale``.
    baseline_shape:
        Weibull baseline shape (>0). Corresponds to ``--baseline-shape``.
    baseline_rate:
        Gompertz hazard rate (>0) when ``baseline_target`` is ``"gompertz"``
        or ``"gompertz-makeham"``. Corresponds to ``--baseline-rate``.
    baseline_makeham:
        Makeham additive hazard (>0) when ``baseline_target="gompertz-makeham"``.
        Corresponds to ``--baseline-makeham``.
    z_column:
        Name of the latent/observed z-score column used by score-warp families
        and latent transformation models. Corresponds to ``--z-column``.
    residual_columns:
        Residual genetic repair block for ``family="bernoulli-marginal-slope"``:
        names of conditionally centred genetic residual features
        ``r = φ − E_ref[φ | S, A]`` (block partial scores, local-ancestry
        contrasts, selected dosages) that enter the genetic drive beside the
        score with one ridge-shrunk constant coefficient each. The marginal
        anchor integrates the joint law of ``(z, r)``. The fit checks that
        every column is centred on the marginal-index span and refuses one
        that is not. Corresponds to repeated ``--residual-column``.
    link:
        Override the default link function. Corresponds to ``--link``.
    slope_formula:
        Secondary formula for the slope / score-warp submodel. Corresponds to
        ``--slope-formula``.
    frailty_kind:
        Frailty family for frailty-aware survival models. One of
        ``"gaussian-shift"`` or ``"hazard-multiplier"``. Corresponds to
        ``--frailty-kind``.
    response_geometry:
        Optional manifold-valued response geometry. Use ``"spherical"`` for
        unit-sphere responses, or ``"simplex"`` / ``"clr"`` / ``"alr"`` for
        strictly positive compositional responses. Curved matrix/ball manifolds
        are also fittable: ``"spd"`` (symmetric positive-definite cone),
        ``"grassmann(k=..)"``, ``"stiefel(k=..)"``, ``"poincare"`` (fixed
        curvature ``< 0``), and ``"constant_curvature"`` — the unified M_κ family
        whose curvature κ̂ is ESTIMATED from the responses (not user-supplied) by
        the REML/evidence outer loop, reporting κ̂ with a profile-likelihood CI,
        the geometry verdict (spherical/flat/hyperbolic), and the Wilks flatness
        test of κ = 0. The base point is the intrinsic Fréchet mean of the
        training responses, not an extrinsic arithmetic mean.
    response_columns:
        Sequence of response component columns used when ``response_geometry``
        is set. One scalar Gaussian GAM is fitted for each tangent coordinate.
    response_coordinates:
        Coordinate chart for simplex responses: ``"clr"`` (default) or
        ``"alr"``. Spherical responses always use ambient tangent coordinates.
    response_reference:
        Reference component for ``"alr"`` coordinates (default: last column).
    fisher_rao_w:
        Optional Fisher-Rao behavioral precision blocks. Accepts length-N
        scalar weights, one broadcast ``(p, p)`` matrix, or dense ``(N, p, p)``
        blocks.
    frailty_sd:
        Fixed frailty standard deviation. Omit to let latent hazard-multiplier
        models learn it. Corresponds to ``--frailty-sd``.
    hazard_loading:
        Hazard loading for ``frailty_kind="hazard-multiplier"``. One of
        ``"full"`` or ``"loaded-vs-unloaded"``. Corresponds to
        ``--hazard-loading``.
    scale_dimensions:
        When ``True``, enables learned per-axis anisotropic length scales on
        spatial smooths (e.g. multi-dim Duchon / Matern / TPS). Per-axis
        scales are learned, not specified. Corresponds to ``--scale-dimensions``.
    firth:
        Enable Firth bias-reduced estimation. Corresponds to ``--firth``.
    noise_formula:
        Wilkinson-style formula for the log-scale (dispersion) component,
        turning the fit into a location-scale GAMLSS where both the mean and
        the residual spread vary smoothly with the covariates (e.g.
        ``"s(x)"``). Passing this is the request to estimate a non-constant
        scale. The family is magic-routed from ``family``: with the default
        ``"gaussian"`` it models ``log σ``; with ``"binomial"`` it models the
        latent-threshold scale; and with the genuine-dispersion mean families
        ``"gamma"``, ``"beta"``, ``"negative-binomial"`` or ``"tweedie"``
        the noise formula models that family's own overdispersion channel
        (Gamma shape, Beta φ, NB θ, Tweedie 1/φ), giving a full dispersion
        GAMLSS (#913). Corresponds to the ``--predict-noise`` CLI path
        (``FitConfig.noise_formula``).
    noise_offset:
        Name of a column supplying a fixed additive offset on the log-scale
        (dispersion) predictor of the location-scale model, analogous to
        ``offset`` for the mean. Under the marginal-slope families the two
        offsets land on the two predictors the same way: ``offset`` on the
        marginal (baseline) predictor and ``noise_offset`` on the slope
        predictor, which is how an externally known baseline is held fixed
        while ``slope_formula`` is estimated (see ``docs/marginal-slope.md``).
        Corresponds to ``FitConfig.noise_offset_column``.
    flexible_link:
        Estimate a flexible (wiggly) link function rather than holding the
        link fixed at its canonical/parametric form, letting the data shape
        the response transformation. Corresponds to the CLI flexible-link path
        (``FitConfig.flexible_link``).
    warm_start_from:
        A fitted :class:`Model` of the same formula to resume from. The model
        records its certified outer point (smoothing parameters, any
        length-scale and auxiliary coordinates, and the coefficient mode), the
        criterion value certified there, and a fingerprint of the inputs. On
        the same formula, data and settings, the search that certified the
        point accepts it with no outer iterations where it is still certified,
        and every other search of the fit runs as it runs cold. On other data
        or settings the point cannot change which optimum is reported: a
        search that takes the best of several independent seeds adds it to the
        seed set, and a search that certifies its first certifiable seed does
        not use it. The model notes say which. A model of another formula, or
        one recording no point (fitted before this version: refit it), is
        refused by name.
    config:
        Request fields that have no dedicated keyword, such as
        ``group_metadata``. A key that
        duplicates a dedicated keyword is refused.
    latents:
        Mapping from formula symbol to :class:`gamfit.smooth.LatentCoord`. This is
        the standard fit API surface for per-row latent coordinates. The Rust
        standard workflow maps the named formula smooth onto the latent
        coordinate matrix and optimizes it jointly with the REML parameters.
    penalties:
        Penalties on the latent blocks declared in ``latents``, from
        :mod:`gamfit.penalties`.
    smooths:
        Settings of the formula's smooth terms, by the term's column (``"x"``) or tuple of
        columns (``("lat", "lon")``), in the order of the formula: a smooth from
        :mod:`gamfit.smooth`. It is another way to write the options of the term, and the one
        for arrays, such as centers that you chose yourself. An option that is set in both
        places is refused.

        Example::

            from gamfit.smooth import Duchon

            gamfit.fit(df, "y ~ s(x, z)", smooths={("x", "z"): Duchon(centers=centers)})

    Returns
    -------
    Model or ResponseGeometryModel or MultinomialModel
        A fitted scalar GAM :class:`Model` by default. When
        ``response_geometry`` is supplied, returns a
        :class:`ResponseGeometryModel`; when ``family`` requests the
        multinomial/softmax path, returns a :class:`MultinomialModel`.

    Raises
    ------
    TypeError
        For malformed ``penalties`` / ``smooths`` containers or unexpected
        keyword arguments.
    ValueError
        For missing response-geometry fields, invalid penalty targets, invalid
        Fisher-Rao blocks, or formula/data mismatches surfaced before the Rust
        fit.
    GamfitError
        Rust engine errors are mapped into the typed gamfit exception
        hierarchy.
    """
    if response_geometry is not None:
        # The response-geometry fit is one Rust owner; it refuses every request
        # field its joint tangent fit cannot honour. Only the two inputs that
        # never reach the request document are refused here.
        if response_columns is None:
            raise ValueError("response_columns is required when response_geometry is set")
        if warm_start_from is not None:
            raise ValueError("warm_start_from is not supported with response_geometry")

    warm_start_bytes = _warm_start_model_bytes(warm_start_from)
    payload = fit_request(
        {
            "family": family,
            "negative_binomial_theta": negative_binomial_theta,
            "expectile_tau": expectile_tau,
            "offset": offset,
            "weights": weights,
            "transformation_normal": transformation_normal,
            "transformation_normal_stage1": transformation_normal_stage1,
            "survival_likelihood": survival_likelihood,
            "survival_time_anchor": survival_time_anchor,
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
            "flexible_link": flexible_link,
            "precision_hyperpriors": precision_hyperpriors,
            "latents": latents,
            "penalties": penalties,
            "smooths": smooths,
            "config": config,
        },
        caller="fit",
    )

    if response_geometry is not None and response_columns is not None:
        return fit_response_geometry(
            data,
            formula,
            payload,
            response_geometry=response_geometry,
            response_columns=tuple(response_columns),
            coordinates=response_coordinates,
            reference=-1 if response_reference is None else int(response_reference),
            fisher_rao_w=fisher_rao_w,
        )

    headers, rows, table_kind = fit_table(data, formula, payload)
    payload["training_table_kind"] = table_kind

    fisher_w = None
    if fisher_rao_w is not None:
        fisher_w = _normalize_fisher_rao_w(fisher_rao_w, n_rows=len(rows), dim=1)
    try:
        model_bytes = bytes(
            rust_module().fit_table(
                headers, rows, formula, json.dumps(payload), fisher_w, warm_start_bytes
            )
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    # `fit_table` routes the multinomial-logit family (every spelling the
    # engine accepts) to its vector-response driver; the payload header names
    # which model it built.
    if rust_module().saved_model_kind(model_bytes) == "multinomial":
        from ._model import MultinomialModel

        return MultinomialModel(_model_bytes=model_bytes, _training_table_kind=table_kind)
    model = Model(_model_bytes=model_bytes, _training_table_kind=table_kind)
    # Surface any materialization advisories (e.g. an mgcv-style "k reduced to
    # the data support" note when a cr/cs/sz basis is capped) as warnings, so a
    # basis the fit silently adjusted is never silent to the caller (#1543).
    emit_inference_warnings(model._fit_notes()[0])
    return model


def fit_array(
    X: Any,
    Y: Any,
    formula: str,
    *,
    warm_start_from: Model | None = None,
    **options: Unpack[FitOptions],
) -> Model:
    """Fit directly from numeric NumPy-compatible arrays.

    ``X`` is named ``x0``, ``x1``, ... at the formula boundary. A one-column
    ``Y`` is named from the formula response; multi-column ``Y`` is named
    ``y0``, ``y1``, ...

    The other keyword arguments are those of :func:`fit`, with the same
    meaning, except the response-geometry ones, which need named columns.

    Returns
    -------
    Model
        Fitted scalar model whose training table kind is recorded as
        ``"numpy"`` for positional-array prediction.

    Raises
    ------
    ValueError
        If ``X`` and ``Y`` row counts differ or required arrays are malformed.
    """
    payload = fit_request(options, caller="fit_array")
    # The model keeps the training container's type, so a prediction from a
    # reloaded model comes back in it (#394).
    payload["training_table_kind"] = "numpy"
    warm_start_bytes = _warm_start_model_bytes(warm_start_from)
    try:
        model_bytes = rust_module().fit_array(
            X, Y, formula, json.dumps(payload), warm_start_bytes
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    model = Model(_model_bytes=model_bytes, _training_table_kind="numpy")
    emit_inference_warnings(model._fit_notes()[0])  # see fit(): never silently adjust a basis (#1543)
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
    Model, MultinomialModel, ResponseGeometryModel or JointEventModel
        Fitted model ready for prediction.

    Examples
    --------
    >>> model = gamfit.load("model.gam")
    >>> model.predict(test_df)
    """
    return loads(Path(path).read_bytes())


def loads(model_bytes: bytes) -> LoadedModel:
    """Load a fitted model from an in-memory bytes payload.

    The Rust ``saved_model_kind`` reads the saved model's header and selects
    the loader: response geometry, multinomial, a joint event model (kind ``"joint"``, #3053), or a
    saved GAM (kind ``"gam"``) for :class:`Model`. A saved model of any other
    kind is refused by name.

    Parameters
    ----------
    model_bytes : bytes
        Raw serialized model produced by :meth:`Model.save` or
        :meth:`Model.saves`.

    Returns
    -------
    Model, MultinomialModel, ResponseGeometryModel or JointEventModel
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
    kind = rust_module().saved_model_kind(model_bytes)
    if kind == "response_geometry":
        return ResponseGeometryModel(bytes(model_bytes))
    if kind == "multinomial":
        from ._model import MultinomialModel  # local import avoids cycle

        try:
            metadata = rust_module().multinomial_model_metadata_pyfunc(model_bytes)
        except Exception as exc:
            raise map_exception(exc) from exc
        return MultinomialModel(
            _model_bytes=model_bytes,
            _training_table_kind=str(metadata["training_table_kind"]),
        )
    if kind == "joint":
        from ._joint_events import JointEventModel  # local import avoids cycle

        try:
            native = rust_module().loads_joint_event_model(model_bytes)
        except Exception as exc:
            raise map_exception(exc) from exc
        return JointEventModel(native)
    if kind != "gam":
        from ._exceptions import SchemaMismatchError

        raise SchemaMismatchError(
            f"this is a saved model of kind {kind!r}; gamfit.loads reads saved "
            "GAM, multinomial, response-geometry and joint event models"
        )
    return Model(_model_bytes=model_bytes)


def validate_formula(
    data: Any, formula: str, **options: Unpack[FitOptions]
) -> FormulaValidation:
    """Check a formula against a dataset without fitting.

    Takes the request options of :func:`fit` with the same meaning, and builds
    the same request, so what validates here is what :func:`fit` is asked to
    fit. The arguments of :func:`fit` that act outside its request are not
    accepted: ``warm_start_from``, ``fisher_rao_w`` and the ``response_*``
    group.

    Returns
    -------
    FormulaValidation
        The model the formula describes and the shape of its data.
    """
    payload = fit_request(options, caller="validate_formula")
    try:
        headers, rows, _table_kind = fit_table(data, formula, payload)
        raw = rust_module().validate_formula_json(headers, rows, formula, json.dumps(payload))
    except Exception as exc:
        raise map_exception(exc) from exc
    return FormulaValidation(**json.loads(raw))


def explain_error(exc: BaseException) -> str:
    """Return a short, actionable hint describing how to recover from ``exc``.

    Inspects the exception type and returns a one-line suggestion tailored to
    the gamfit error hierarchy (:class:`FormulaError`,
    :class:`SchemaMismatchError`, :class:`PredictionError`, :class:`GamfitError`,
    :class:`RustExtensionUnavailableError`). Unrecognized exceptions fall back
    to a generic message.

    Parameters
    ----------
    exc : BaseException
        The exception caught from a gamfit call.

    Returns
    -------
    str
        Human-readable remediation hint.

    Examples
    --------
    >>> try:
    ...     gamfit.fit(df, "y ~ s(nope)")
    ... except gamfit.errors.GamfitError as exc:
    ...     print(gamfit.explain_error(exc))
    Check the formula syntax and confirm every referenced column exists.
    """
    if isinstance(exc, RustExtensionUnavailableError):
        return "Build the extension with maturin before calling Rust-backed APIs."
    from ._exceptions import (
        ColumnNotFoundError,
        FormulaError,
        GamfitError,
        PredictionError,
        SchemaMismatchError,
    )

    # Column-not-found is a *typed* error: the Rust FFI boundary raises
    # `ColumnNotFoundError` (a `FormulaError` subclass) with structured
    # attributes attached by `workflow_error_to_pyerr` — `column`, `role`,
    # `available`, `similar`, `tsv_hint`. Read them directly instead of
    # parsing the formatted message text (the prior `_column_not_found_hint`
    # regex was the wrong shape; see issue #305 / #343).
    if isinstance(exc, ColumnNotFoundError):
        column = getattr(exc, "column", None)
        available = getattr(exc, "available", None)
        if column is not None and available is not None:
            return (
                f"Column {column!r} is referenced by the formula but is not "
                f"in the input table. Available columns: "
                f"[{', '.join(available)}]. Fix the formula or add the "
                f"column to the data."
            )
        if column is not None:
            return (
                f"Column {column!r} referenced by the formula is not "
                f"present in the input table. Fix the formula or add the "
                f"column to the data."
            )
        # The exception class itself encodes the failure mode even when
        # the per-instance enrichment is unavailable (e.g. a future PyO3
        # tightening prevented attribute attachment — see the unraisable
        # warning emitted from the boundary). Fall back to the typed
        # FormulaError hint rather than the unhelpful generic message.

    if isinstance(exc, FormulaError):
        return "Check the formula syntax and confirm every referenced column exists."
    if isinstance(exc, SchemaMismatchError):
        return "Compare the serving data with the training schema using model.check(...)."
    if isinstance(exc, PredictionError):
        return "Prediction failed. Validate the new data and confirm the fitted model is supported by the Python binding."
    if isinstance(exc, GamfitError):
        return "The Rust engine returned an error. Inspect the exception message for the underlying failure detail."
    return "Unexpected error. Inspect the full traceback and the original exception message."
