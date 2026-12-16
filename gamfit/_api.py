from __future__ import annotations

import json
import math
from dataclasses import dataclass
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeAlias, overload

from ._binding import RustExtensionUnavailableError, extension_status
from ._binding import rust_module as rust_module
from ._calibrated_slope import CtnStage1 as CtnStage1
from ._exceptions import map_exception
from ._fit_request import fit_request, fit_table
from ._model import Model
from ._response_geometry import ResponseGeometryModel, fit_response_geometry
from ._tables import normalize_table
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
    response_columns: list[str] | tuple[str, ...] | None = None,
    response_coordinates: str | None = None,
    response_reference: int | None = None,
    fisher_rao_w: Any | None = None,
    latents: Mapping[str, Any] | None = None,
    penalties: Sequence[Any] | None = None,
    smooths: Mapping[Any, Any] | None = None,
    config: dict[str, Any] | None = None,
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
        Optional mapping from formula symbol to :class:`gamfit.smooth.Smooth`
        basis descriptor (``Duchon``, ``Matern``, ``MeasureJet``, ``Sphere``,
        ``BSpline``, ``TensorBSpline``, ``Pca``, ``PeriodicSplineCurve``,
        ``Categorical``).
        Keys are either a single column name (``"x"``) or a tuple of column
        names for multivariate smooths (``("lat", "lon")``). The descriptor
        threads explicit center coordinates / knot vectors / kernel
        hyperparameters into the same internal ``SmoothBasisSpec`` the
        formula DSL produces — when all descriptor fields default to the
        same values the DSL would auto-pick, the resulting block spec is
        bit-identical to writing ``duchon(x, centers=K)`` (or the analogous
        DSL invocation) in the formula. The only delta is that an explicit
        ``centers=<array>`` array routes through
        ``CenterStrategy::UserProvided``, whereas the DSL integer
        ``centers=K`` routes through ``FarthestPoint``/``EqualMass``. Used
        when you need to pin the basis centers to a precomputed
        farthest-point sample, lattice, or domain landmark set.

        Example::

            from gamfit.smooth import Duchon, Sphere
            centers = my_farthest_point_sample(X[["x"]].values, 20)
            gamfit.fit(df, "y ~ duchon(x)",
                       smooths={"x": Duchon(centers=centers)})
            gamfit.fit(df, "y ~ sphere(lat, lon)",
                       smooths={("lat", "lon"): Sphere(centers=lattice)})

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
    X_arr = _numeric_matrix(X, "X")
    Y_arr = _numeric_matrix(Y, "Y")
    if X_arr.shape[0] != Y_arr.shape[0]:
        raise ValueError(
            f"X and Y row counts must match; got {X_arr.shape[0]} and {Y_arr.shape[0]}"
        )
    payload = fit_request(options, caller="fit_array")
    # The model keeps the training container's type, so a prediction from a
    # reloaded model comes back in it (#394).
    payload["training_table_kind"] = "numpy"
    warm_start_bytes = _warm_start_model_bytes(warm_start_from)
    try:
        model_bytes = bytes(
            rust_module().fit_array(
                X_arr, Y_arr, formula, json.dumps(payload), None, warm_start_bytes
            )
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


def bspline_basis(
    t: Any,
    knots: Any = None,
    *,
    degree: int = 3,
    periodic: bool = False,
) -> Any:
    """Evaluate the Rust B-spline basis as a NumPy array.

    ``knots`` may be:

    * ``None`` — auto-derive a clamped knot vector with quantile-spaced
      interior knots, sized by the formula default, so the basis has the
      columns ``s(x)`` builds on the same ``t``.
    * an ``int`` ``K`` — auto-derive with ``K`` interior knots.
    * an array-like — used verbatim (must be a valid clamped knot vector).

    With ``periodic=True`` the basis is the uniform cyclic B-spline on
    ``[knots[0], knots[-1]]`` with ``len(knots) - 1`` cyclic controls, one per
    grid interval. An explicit array must therefore be a strictly increasing,
    uniformly spaced grid (a clamped open vector is rejected rather than
    silently reduced to its endpoints and length), and ``None`` / ``K`` build
    that grid over ``[min(t), max(t)]`` with ``K + degree + 1`` controls — the
    same dimension ``K`` names for an open basis, and the ``cyclic(x,
    knots=K)`` formula convention.
    """
    import numpy as np

    degree_i = int(degree)
    if degree_i < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")
    t_np = _numeric_vector(t, "t")
    knots_np, eff_degree, _shrunk = _resolve_knots(
        knots, t_np, label="knots", degree=degree_i, periodic=bool(periodic)
    )
    try:
        return np.asarray(
            rust_module().bspline_basis(
                t_np,
                knots_np,
                eff_degree,
                bool(periodic),
            ),
            dtype=float,
        )
    except Exception as exc:
        raise map_exception(exc) from exc


def bspline_basis_derivative(
    t: Any,
    knots: Any = None,
    *,
    degree: int = 3,
    order: int = 1,
    periodic: bool = False,
) -> Any:
    """Evaluate derivatives of the Rust B-spline basis as a NumPy array.

    ``knots`` accepts ``None`` / ``int`` / array — see :func:`bspline_basis`.
    """
    import numpy as np

    degree_i = int(degree)
    order_i = int(order)
    if degree_i < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")
    if order_i < 0:
        raise ValueError(f"order must be non-negative, got {order}")
    t_np = _numeric_vector(t, "t")
    knots_np, eff_degree, _shrunk = _resolve_knots(
        knots, t_np, label="knots", degree=degree_i, periodic=bool(periodic)
    )
    try:
        return np.asarray(
            rust_module().bspline_basis_derivative(
                t_np,
                knots_np,
                eff_degree,
                order_i,
                bool(periodic),
            ),
            dtype=float,
        )
    except Exception as exc:
        raise map_exception(exc) from exc


def matern_basis(
    points: Any,
    centers: Any,
    *,
    length_scale: float = 1.0,
    nu: str = "3/2",
    aniso_log_scales: Any = None,
) -> Any:
    """Evaluate the Matérn kernel basis at ``points`` against ``centers``.

    Pure-Rust forward, exposed through the same PyFFI surface as
    :func:`duchon_basis`. ``points`` is ``(N, d)``, ``centers`` is ``(K, d)``,
    and the returned design is ``(N, K)`` (NumPy float64).

    Parameters
    ----------
    points : array-like ``(N, d)`` — evaluation locations.
    centers : array-like ``(K, d)`` — kernel centers.
    length_scale : positive float — global Matérn range.
    nu : str — half-integer smoothness order: ``"1/2"``, ``"3/2"``,
        ``"5/2"``, ``"7/2"``, or ``"9/2"``.
    aniso_log_scales : optional length-d sequence of per-axis log-scale
        contrasts (sum-to-zero). ``None`` is isotropic.
    """
    import numpy as np

    pts_np = np.asarray(points, dtype=float)
    if pts_np.ndim == 1:
        pts_np = pts_np.reshape(-1, 1)
    if pts_np.ndim != 2:
        raise ValueError(f"points must be 1D or 2D, got {pts_np.ndim}D")
    ctrs_np = np.asarray(centers, dtype=float)
    if ctrs_np.ndim == 1:
        ctrs_np = ctrs_np.reshape(-1, 1)
    if ctrs_np.ndim != 2:
        raise ValueError(f"centers must be 1D or 2D, got {ctrs_np.ndim}D")
    if pts_np.shape[1] != ctrs_np.shape[1]:
        raise ValueError(
            f"points has d={pts_np.shape[1]} but centers has d={ctrs_np.shape[1]}"
        )
    if not np.all(np.isfinite(pts_np)) or not np.all(np.isfinite(ctrs_np)):
        raise ValueError("matern_basis requires finite points and centers")
    aniso = (
        None
        if aniso_log_scales is None
        else np.asarray(aniso_log_scales, dtype=float)
    )
    try:
        return np.asarray(
            rust_module().matern_basis(
                pts_np,
                ctrs_np,
                float(length_scale),
                str(nu),
                aniso,
            ),
            dtype=float,
        )
    except Exception as exc:
        raise map_exception(exc) from exc


def sphere_basis(
    points: Any,
    n_centers: int,
    *,
    penalty_order: int = 2,
    kernel: str = "sobolev",
    radians: bool = False,
) -> tuple[Any, Any]:
    """Build a spherical-spline (S²) design and penalty matrix.

    Parameters
    ----------
    points : array-like of shape ``(N, 2)`` — latitude, longitude.
    n_centers : Wahba center count (``kernel='sobolev'``) or
        truncation degree ``L`` for ``kernel='harmonic'`` (basis dim
        ``L*(L+2)``).
    penalty_order : roughness order ``m ∈ {1,2,3,4}``. Default ``2``.
    kernel : one of ``'sobolev'``, ``'harmonic'``.
    radians : default ``False`` (degrees). True for radians.

    Returns
    -------
    (design (N, K), penalty (K, K)) as ndarrays.
    """
    import numpy as np

    pts_np = np.asarray(points, dtype=float)
    if pts_np.ndim != 2 or pts_np.shape[1] != 2:
        raise ValueError(
            f"sphere_basis expects points of shape (N, 2); got {pts_np.shape}"
        )
    if pts_np.shape[0] == 0:
        raise ValueError("sphere_basis: points cannot be empty")
    if not np.all(np.isfinite(pts_np)):
        raise ValueError("sphere_basis: points contains NaN/Inf")
    n_centers_i = int(n_centers)
    penalty_order_i = int(penalty_order)
    if n_centers_i <= 0:
        raise ValueError(f"n_centers must be positive, got {n_centers}")
    if penalty_order_i not in (1, 2, 3, 4):
        raise ValueError("penalty_order must be one of 1, 2, 3, or 4")
    try:
        design, penalty = rust_module().sphere_basis(
            pts_np,
            n_centers_i,
            penalty_order_i,
            str(kernel),
            bool(radians),
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return np.asarray(design, dtype=float), np.asarray(penalty, dtype=float)


def sphere_basis_jet(
    points: Any,
    n_centers: int,
    *,
    penalty_order: int = 2,
    kernel: str = "sobolev",
    radians: bool = False,
) -> Any:
    """Analytic design jet ``∂Φ/∂(lat, lon)`` of the spherical-spline basis.

    Mirrors :func:`sphere_basis` (auto Wahba farthest-point centers, or
    harmonic degree ``L = n_centers``) and returns the exact analytic
    derivative of its design matrix — no finite differences.

    Parameters
    ----------
    points : array-like of shape ``(N, 2)`` — latitude, longitude.
    n_centers : Wahba center count (``kernel='sobolev'``) or
        harmonic truncation degree ``L``.
    penalty_order : roughness order ``m ∈ {1,2,3,4}``. Default ``2``.
    kernel : one of ``'sobolev'``, ``'harmonic'``.
    radians : default ``False`` (degrees). True for radians.

    Returns
    -------
    ndarray of shape ``(N, K, 2)`` — ``K`` matches the :func:`sphere_basis`
    design column count; the last axis is ``(∂col/∂lat, ∂col/∂lon)`` in the
    same angular units as the input.
    """
    import numpy as np

    pts_np = np.asarray(points, dtype=float)
    if pts_np.ndim != 2 or pts_np.shape[1] != 2:
        raise ValueError(
            f"sphere_basis_jet expects points of shape (N, 2); got {pts_np.shape}"
        )
    if pts_np.shape[0] == 0:
        raise ValueError("sphere_basis_jet: points cannot be empty")
    if not np.all(np.isfinite(pts_np)):
        raise ValueError("sphere_basis_jet: points contains NaN/Inf")
    n_centers_i = int(n_centers)
    penalty_order_i = int(penalty_order)
    if n_centers_i <= 0:
        raise ValueError(f"n_centers must be positive, got {n_centers}")
    if penalty_order_i not in (1, 2, 3, 4):
        raise ValueError("penalty_order must be one of 1, 2, 3, or 4")
    try:
        jet = rust_module().sphere_basis_jet(
            pts_np,
            n_centers_i,
            penalty_order_i,
            str(kernel),
            bool(radians),
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return np.asarray(jet, dtype=float)


def smoothness_penalty(
    knots: Any,
    *,
    degree: int = 3,
    order: int = 2,
) -> tuple[Any, Any]:
    """Return ``(S, null_basis)`` for exact B-spline derivative roughness.

    ``knots`` must be a knot vector here — auto-derivation requires
    sample positions, which this penalty constructor does not take. Build
    one with :func:`bspline_basis`'s defaults (or pass any 1D array). ``S``
    represents ``integral (f^(order)(x))^2 dx`` in that spline basis.
    """
    import numpy as np

    degree_i = int(degree)
    order_i = int(order)
    if degree_i < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")
    if order_i <= 0:
        raise ValueError(f"order must be positive, got {order}")
    try:
        penalty, null_basis = rust_module().smoothness_penalty(
            _numeric_vector(knots, "knots"),
            degree_i,
            order_i,
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return np.asarray(penalty, dtype=float), np.asarray(null_basis, dtype=float)


def periodic_spline_curve_basis(
    t: Any,
    n_knots: int,
    *,
    degree: int = 3,
    penalty_order: int = 2,
) -> tuple[Any, Any]:
    """Return ``(basis, penalty)`` for a closed cyclic B-spline basis on ``t``.

    The basis is uniform on ``[0, 1)`` and periodic (wraps cleanly). The
    penalty is the exact cyclic derivative roughness
    ``integral_0^1 (f^(order)(t))^2 dt``. To fit a closed curve ``t -> R^d``, regress a
    ``(N, d)`` response against the returned ``(N, K)`` basis with the
    returned ``(K, K)`` penalty.

    Parameters
    ----------
    t : array-like of shape ``(N,)``. Values are taken modulo 1.
    n_knots : number of cyclic control points / basis columns.
    degree : B-spline degree. Default 3.
    penalty_order : derivative order in the cyclic roughness. Default 2.

    Returns
    -------
    (ndarray of shape (N, n_knots), ndarray of shape (n_knots, n_knots))
    """
    import numpy as np

    n_knots_i = int(n_knots)
    degree_i = int(degree)
    penalty_order_i = int(penalty_order)
    if n_knots_i <= 0:
        raise ValueError(f"n_knots must be positive, got {n_knots}")
    if degree_i < 0:
        raise ValueError(f"degree must be non-negative, got {degree}")
    if penalty_order_i <= 0:
        raise ValueError(f"penalty_order must be positive, got {penalty_order}")
    t_np = _numeric_vector(t, "t")
    try:
        basis, penalty = rust_module().periodic_spline_curve_basis(
            t_np,
            n_knots_i,
            degree_i,
            penalty_order_i,
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return np.asarray(basis, dtype=float), np.asarray(penalty, dtype=float)


def gaussian_weighted_ridge(
    X: Any,
    Y: Any,
    penalty: Any,
    weights: Any,
    *,
    ridge_lambda: float,
) -> tuple[Any, Any]:
    """Closed-form Gaussian row-weighted ridge on NumPy-compatible arrays.

    ``weights`` are likelihood row weights. They are not a multiplicative
    gate on the mean/design row.
    """
    import numpy as np

    try:
        coefficients, fitted = rust_module().gaussian_weighted_ridge_array(
            _numeric_matrix(X, "X"),
            _numeric_matrix(Y, "Y"),
            _numeric_matrix(penalty, "penalty"),
            _numeric_vector(weights, "weights"),
            float(ridge_lambda),
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return np.asarray(coefficients, dtype=float), np.asarray(fitted, dtype=float)


def gaussian_weighted_ridge_batch(
    X: Any,
    Y: Any,
    penalty: Any,
    weights: Any,
    *,
    ridge_lambda: float,
    row_counts: Any | None = None,
) -> tuple[Any, Any]:
    """Batched closed-form Gaussian row-weighted ridge.

    ``X`` has shape ``(K, Nmax, M)``, ``Y`` has shape ``(K, Nmax, D)``, and
    ``weights`` has shape ``(K, Nmax)``. ``row_counts`` optionally marks the
    active row prefix for each problem in a padded ragged batch.
    """
    import numpy as np

    try:
        coefficients, fitted = rust_module().gaussian_weighted_ridge_batch(
            _numeric_tensor3(X, "X"),
            _numeric_tensor3(Y, "Y"),
            _numeric_matrix(penalty, "penalty"),
            _numeric_matrix(weights, "weights"),
            float(ridge_lambda),
            None if row_counts is None else _index_vector(row_counts, "row_counts"),
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return np.asarray(coefficients, dtype=float), np.asarray(fitted, dtype=float)


def gaussian_reml_fit(
    x: Any,
    y: Any,
    penalty: Any,
    *,
    weights: Any | None = None,
    init_lambda: float | None = None,
    by: Any | None = None,
    by_start_col: int = 0,
) -> dict[str, Any]:
    """Fit a closed-form Gaussian REML problem from NumPy-compatible arrays."""
    import numpy as np

    try:
        out = rust_module().gaussian_reml_fit(
            _numeric_matrix(x, "x"),
            _numeric_matrix(y, "y"),
            _numeric_matrix(penalty, "penalty"),
            None if weights is None else _numeric_vector(weights, "weights"),
            None if init_lambda is None else float(init_lambda),
            None if by is None else _numeric_vector(by, "by"),
            int(by_start_col),
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return _coerce_gaussian_reml_payload(out, np)


def _require_forward_state(state: Any, *, name: str) -> None:
    """The result of the matching fit, which carries what the gradient needs."""
    if not isinstance(state, dict):
        raise TypeError(f"{name}: forward_state must be a dict, got {type(state).__name__}")
    for required in ("coefficients", "fitted"):
        if required not in state:
            raise KeyError(f"{name}: forward_state has no {required!r}; pass the result of the fit")


def _gradient_arrays(payload: Any, *, design_grad_key: str = "grad_x") -> dict[str, Any]:
    result = dict(payload)
    for key in (design_grad_key, "grad_y", "grad_penalty", "grad_weights", "grad_by"):
        if result.get(key) is not None:
            result[key] = _numpy_module().asarray(result[key], dtype=float)
    return result


def gaussian_reml_fit_backward(
    x: Any,
    y: Any,
    penalty: Any,
    *,
    grad_lambda: float = 0.0,
    grad_coefficients: Any | None = None,
    grad_fitted: Any | None = None,
    grad_reml_score: float = 0.0,
    grad_edf: float = 0.0,
    forward_state: dict[str, Any] | None = None,
    weights: Any | None = None,
    init_lambda: float | None = None,
    by: Any | None = None,
    by_start_col: int = 0,
) -> dict[str, Any]:
    """Run the analytic VJP for ``gaussian_reml_fit`` outputs."""
    if forward_state is not None:
        _require_forward_state(forward_state, name="gaussian_reml_fit_backward")
    try:
        out = rust_module().gaussian_reml_fit_backward(
            _numeric_matrix(x, "x"),
            _numeric_matrix(y, "y"),
            _numeric_matrix(penalty, "penalty"),
            float(grad_lambda),
            None
            if grad_coefficients is None
            else _numeric_matrix(grad_coefficients, "grad_coefficients"),
            None if grad_fitted is None else _numeric_matrix(grad_fitted, "grad_fitted"),
            float(grad_reml_score),
            float(grad_edf),
            forward_state,
            None if weights is None else _numeric_vector(weights, "weights"),
            None if init_lambda is None else float(init_lambda),
            None if by is None else _numeric_vector(by, "by"),
            int(by_start_col),
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return _gradient_arrays(out)


def gaussian_reml_fit_batched(
    x: Any,
    y: Any,
    row_offsets: Any,
    penalty: Any,
    *,
    weights: Any | None = None,
    init_lambda: float | None = None,
    by: Any | None = None,
    by_start_col: int = 0,
) -> dict[str, Any]:
    """Fit K closed-form Gaussian REML problems packed by row offsets."""
    import numpy as np

    try:
        out = rust_module().gaussian_reml_fit_batched(
            _numeric_matrix(x, "x"),
            _numeric_matrix(y, "y"),
            _index_vector(row_offsets, "row_offsets"),
            _numeric_matrix(penalty, "penalty"),
            None if weights is None else _numeric_vector(weights, "weights"),
            None if init_lambda is None else float(init_lambda),
            None if by is None else _numeric_vector(by, "by"),
            int(by_start_col),
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return _coerce_gaussian_reml_payload(out, np)


def gaussian_reml_fit_batched_backward(
    x: Any,
    y: Any,
    row_offsets: Any,
    penalty: Any,
    *,
    grad_lambda: Any | None = None,
    grad_coefficients: Any | None = None,
    grad_fitted: Any | None = None,
    grad_reml_score: Any | None = None,
    grad_edf: Any | None = None,
    forward_state: dict[str, Any] | None = None,
    weights: Any | None = None,
    init_lambda: float | None = None,
    by: Any | None = None,
    by_start_col: int = 0,
) -> dict[str, Any]:
    """Run packed ragged analytic VJPs for ``gaussian_reml_fit_batched``."""
    if forward_state is not None:
        _require_forward_state(forward_state, name="gaussian_reml_fit_batched_backward")
    offsets = _index_vector(row_offsets, "row_offsets")
    batch = int(offsets.size - 1)
    try:
        out = rust_module().gaussian_reml_fit_batched_backward(
            _numeric_matrix(x, "x"),
            _numeric_matrix(y, "y"),
            offsets,
            _numeric_matrix(penalty, "penalty"),
            _optional_batch_vector(grad_lambda, batch, "grad_lambda"),
            None
            if grad_coefficients is None
            else _numeric_tensor3(grad_coefficients, "grad_coefficients"),
            None if grad_fitted is None else _numeric_matrix(grad_fitted, "grad_fitted"),
            _optional_batch_vector(grad_reml_score, batch, "grad_reml_score"),
            _optional_batch_vector(grad_edf, batch, "grad_edf"),
            forward_state,
            None if weights is None else _numeric_vector(weights, "weights"),
            None if init_lambda is None else float(init_lambda),
            None if by is None else _numeric_vector(by, "by"),
            int(by_start_col),
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return _gradient_arrays(out)


def gaussian_reml_fit_blocks_forward(
    designs: list[Any],
    penalties: list[Any],
    y: Any,
    *,
    weights: Any | None = None,
    init_rhos: Any | None = None,
) -> dict[str, Any]:
    """Multi-block Gaussian REML forward fit with per-smooth λ_k.

    Fits the exact profiled Gaussian REML criterion jointly over the supplied
    design and penalty blocks, returning coefficients, per-smooth λ and EDF,
    and the converged REML score.
    """
    import numpy as np

    if len(designs) != len(penalties):
        raise ValueError(
            "designs and penalties must have equal length; "
            f"got {len(designs)} vs {len(penalties)}"
        )
    if len(designs) == 0:
        raise ValueError("gaussian_reml_fit_blocks_forward requires at least one block")

    designs_np = [_numeric_matrix(d, f"designs[{i}]") for i, d in enumerate(designs)]
    penalties_np = [
        _numeric_matrix(p, f"penalties[{i}]") for i, p in enumerate(penalties)
    ]
    y_np = _numeric_matrix(y, "y")
    weights_np = None if weights is None else _numeric_vector(weights, "weights")
    rhos_np = None if init_rhos is None else _numeric_vector(init_rhos, "init_rhos")

    try:
        out = rust_module().gaussian_reml_fit_blocks_forward(
            designs_np,
            penalties_np,
            y_np,
            weights_np,
            rhos_np,
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    result = dict(out)
    for key in ("coefficients", "fitted", "lambdas", "log_lambdas", "edf", "col_offsets"):
        if key in result:
            if key == "col_offsets":
                result[key] = np.asarray(result[key], dtype=np.uintp)
            else:
                result[key] = np.asarray(result[key], dtype=float)
    if "reml_score" in result:
        result["reml_score"] = float(result["reml_score"])
    return result


def gaussian_reml_fit_blocks_orthogonal_forward(
    designs: list[Any],
    penalties: list[Any],
    y: Any,
    *,
    weights: Any | None = None,
    init_rhos: Any | None = None,
) -> dict[str, Any]:
    """Block-orthogonal additive Gaussian REML with shared output scales."""
    import numpy as np

    designs_np = [_numeric_matrix(d, f"designs[{i}]") for i, d in enumerate(designs)]
    penalties_np = [
        _numeric_matrix(p, f"penalties[{i}]") for i, p in enumerate(penalties)
    ]
    y_np = _numeric_matrix(y, "y")
    weights_np = None if weights is None else _numeric_vector(weights, "weights")
    rhos_np = None if init_rhos is None else _numeric_vector(init_rhos, "init_rhos")
    try:
        out = rust_module().gaussian_reml_fit_blocks_orthogonal_forward(
            designs_np,
            penalties_np,
            y_np,
            weights_np,
            rhos_np,
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    result = dict(out)
    if "coefficients" in result:
        result["coefficients"] = [
            np.asarray(coef, dtype=float) for coef in result["coefficients"]
        ]
    for key in ("fitted", "lambdas", "log_lambdas", "edf"):
        if key in result:
            result[key] = np.asarray(result[key], dtype=float)
    if "reml_score" in result:
        result["reml_score"] = float(result["reml_score"])
    return result


def gaussian_reml_fit_blocks_backward(
    designs: list[Any],
    penalties: list[Any],
    y: Any,
    log_lambdas: Any,
    *,
    weights: Any | None = None,
    grad_coefficients: Any | None = None,
    grad_fitted: Any | None = None,
    grad_lambdas: Any | None = None,
    grad_log_lambdas: Any | None = None,
    grad_reml_score: float = 0.0,
    grad_edf: Any | None = None,
) -> dict[str, Any]:
    """Analytic backward for the multi-block per-smooth-λ Gaussian REML fit.

    Computes VJPs of ``(coefficients, fitted, lambdas, log_lambdas,
    reml_score, edf)`` back to ``(designs, penalties, y, weights)`` using
    the profiled Gaussian/identity block REML VJP and the outer implicit
    smoothing-parameter adjoint at the converged log-λ vector.
    """
    import numpy as np

    if len(designs) != len(penalties):
        raise ValueError(
            "designs and penalties must have equal length; "
            f"got {len(designs)} vs {len(penalties)}"
        )
    if len(designs) == 0:
        raise ValueError("gaussian_reml_fit_blocks_backward requires at least one block")

    designs_np = [_numeric_matrix(d, f"designs[{i}]") for i, d in enumerate(designs)]
    penalties_np = [
        _numeric_matrix(p, f"penalties[{i}]") for i, p in enumerate(penalties)
    ]
    y_np = _numeric_matrix(y, "y")
    weights_np = None if weights is None else _numeric_vector(weights, "weights")
    log_lambdas_np = _numeric_vector(log_lambdas, "log_lambdas")
    gc = (
        None
        if grad_coefficients is None
        else _numeric_matrix(grad_coefficients, "grad_coefficients")
    )
    gf = None if grad_fitted is None else _numeric_matrix(grad_fitted, "grad_fitted")
    gl = None if grad_lambdas is None else _numeric_vector(grad_lambdas, "grad_lambdas")
    glog = (
        None
        if grad_log_lambdas is None
        else _numeric_vector(grad_log_lambdas, "grad_log_lambdas")
    )
    ge = None if grad_edf is None else _numeric_vector(grad_edf, "grad_edf")

    try:
        out = rust_module().gaussian_reml_fit_blocks_backward(
            designs_np,
            penalties_np,
            y_np,
            weights_np,
            log_lambdas_np,
            gc,
            gf,
            gl,
            glog,
            float(grad_reml_score),
            ge,
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    result = dict(out)
    if "grad_designs" in result:
        result["grad_designs"] = [
            np.asarray(g, dtype=float) for g in result["grad_designs"]
        ]
    if "grad_penalties" in result:
        result["grad_penalties"] = [
            np.asarray(g, dtype=float) for g in result["grad_penalties"]
        ]
    if "grad_y" in result:
        result["grad_y"] = np.asarray(result["grad_y"], dtype=float)
    if "grad_weights" in result:
        result["grad_weights"] = np.asarray(result["grad_weights"], dtype=float)
    return result


def gaussian_reml_fit_with_constraints_forward(
    x: Any,
    y: Any,
    penalty: Any,
    *,
    weights: Any | None = None,
    init_log_lambda: float | None = None,
    a_inequality: Any | None = None,
    b_inequality: Any | None = None,
) -> dict[str, Any]:
    """Constrained Gaussian REML forward fit (single penalty block).

    Wraps the active-set + REML driver with an optional linear inequality
    system ``A·β ≥ b``. This path has an exact analytic VJP, provided by
    :func:`gaussian_reml_fit_with_constraints_backward`: at an interior cert
    (empty active set) it is the envelope-theorem backward in full p-space;
    at an active cert it is the tangent-projected backward in the
    ``Z = null(A_act)`` reduction (``H⁻¹ → Z(ZᵀHZ)⁻¹Zᵀ``,
    ``S⁺ → Z(ZᵀSZ)⁺Zᵀ``).
    """
    import numpy as np

    x_np = _numeric_matrix(x, "x")
    y_np = _numeric_matrix(y, "y")
    penalty_np = _numeric_matrix(penalty, "penalty")
    weights_np = None if weights is None else _numeric_vector(weights, "weights")
    a_np = None if a_inequality is None else _numeric_matrix(a_inequality, "a_inequality")
    b_np = None if b_inequality is None else _numeric_vector(b_inequality, "b_inequality")
    init_rho = None if init_log_lambda is None else float(init_log_lambda)

    try:
        out = rust_module().gaussian_reml_fit_with_constraints_forward(
            x_np,
            y_np,
            penalty_np,
            weights_np,
            init_rho,
            a_np,
            b_np,
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    result = dict(out)
    for key in ("coefficients", "fitted"):
        if key in result:
            result[key] = np.asarray(result[key], dtype=float)
    if "active_indices" in result:
        result["active_indices"] = np.asarray(result["active_indices"], dtype=np.uintp)
    for key in ("lambda", "log_lambda", "reml_score", "edf"):
        if key in result:
            result[key] = float(result[key])
    return result


def gaussian_reml_fit_with_constraints_backward(
    x: Any,
    y: Any,
    penalty: Any,
    *,
    weights: Any | None = None,
    a_inequality: Any | None = None,
    b_inequality: Any | None = None,
    log_lambda_at_optimum: float | None = None,
    coefficients_at_optimum: Any | None = None,
    fitted_at_optimum: Any | None = None,
    active_indices: Any | None = None,
    grad_coefficients: Any | None = None,
    grad_fitted: Any | None = None,
    grad_lambda: float = 0.0,
    grad_log_lambda: float = 0.0,
    grad_reml_score: float = 0.0,
    grad_edf: float = 0.0,
) -> dict[str, Any]:
    """Analytic VJP for ``gaussian_reml_fit_with_constraints_forward``.

    Both certs are supported and return exact analytic gradients. At an
    interior cert (``active_indices`` is empty), the envelope theorem applies
    in full p-space and this delegates to the closed-form Gaussian REML
    backward (``H`` unprojected). At an active cert (non-empty active set),
    the tangent-projected variant reduces the problem to the
    ``Z = null(A_act)`` subspace, runs the same closed-form backward on the
    reduced operators, and lifts the gradients back to p-space.

    Math identity: at the constrained cert, the backward through the joint
    REML is the unconstrained backward formula applied to the tangent-
    projected operator — ``H⁻¹ → Z(ZᵀHZ)⁻¹Zᵀ``, ``S⁺ → Z(ZᵀSZ)⁺Zᵀ``, with
    ``Z = null(A_act)``. Gradients flow to ``x``, ``y``, ``penalty`` and
    ``weights``; the constraint geometry (``a_inequality``, ``b_inequality``)
    and ``init_log_lambda`` are non-differentiable.
    """
    import numpy as np

    x_np = _numeric_matrix(x, "x")
    y_np = _numeric_matrix(y, "y")
    penalty_np = _numeric_matrix(penalty, "penalty")
    weights_np = None if weights is None else _numeric_vector(weights, "weights")
    a_np = None if a_inequality is None else _numeric_matrix(a_inequality, "a_inequality")
    b_np = None if b_inequality is None else _numeric_vector(b_inequality, "b_inequality")
    coef_np = (
        None
        if coefficients_at_optimum is None
        else _numeric_matrix(coefficients_at_optimum, "coefficients_at_optimum")
    )
    fitted_np = (
        None
        if fitted_at_optimum is None
        else _numeric_matrix(fitted_at_optimum, "fitted_at_optimum")
    )
    if active_indices is None:
        active_np = None
    else:
        active_np = np.asarray(active_indices).astype(np.uint64, copy=False).ravel()
    grad_coef_np = (
        None
        if grad_coefficients is None
        else _numeric_matrix(grad_coefficients, "grad_coefficients")
    )
    grad_fitted_np = (
        None
        if grad_fitted is None
        else _numeric_matrix(grad_fitted, "grad_fitted")
    )
    log_lambda_val = None if log_lambda_at_optimum is None else float(log_lambda_at_optimum)

    try:
        out = rust_module().gaussian_reml_fit_with_constraints_backward(
            x_np,
            y_np,
            penalty_np,
            weights_np,
            a_np,
            b_np,
            log_lambda_val,
            coef_np,
            fitted_np,
            active_np,
            grad_coef_np,
            grad_fitted_np,
            float(grad_lambda),
            float(grad_log_lambda),
            float(grad_reml_score),
            float(grad_edf),
        )
    except NotImplementedError:
        # Preserve the contract surface from Rust: callers can rely on
        # ``NotImplementedError`` for the active-cert backward path.
        raise
    except Exception as exc:
        raise map_exception(exc) from exc
    return _gradient_arrays(out)


def _coerce_gaussian_reml_payload(payload: Any, np: Any) -> dict[str, Any]:
    out = dict(payload)
    for key in (
        "coefficients",
        "fitted",
        "sigma2",
        "lambda",
        "rho",
        "reml_score",
        "reml_grad_lambda",
        "reml_hess_lambda",
        "reml_grad_rho",
        "reml_hess_rho",
        "edf",
        "cache_penalty_eigenvalues",
        "cache_eigenvectors",
        "cache_coefficient_basis",
    ):
        if key in out:
            out[key] = np.asarray(out[key], dtype=float)
    return out


def _optional_batch_vector(values: Any | None, batch: int, label: str) -> Any | None:
    import numpy as np

    if values is None:
        return None
    arr = np.asarray(values)
    if arr.ndim == 0:
        arr = np.full(batch, float(arr), dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be a scalar or 1D numeric array")
    if arr.size != batch:
        raise ValueError(f"{label} length mismatch: expected {batch}, got {arr.size}")
    if arr.dtype != np.float64:
        raise TypeError(f"{label} must be a float64 numpy array for zero-copy FFI")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values")
    return arr


def _index_vector(values: Any, label: str) -> Any:
    import numpy as np

    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be a 1D integer array")
    if arr.size == 0:
        raise ValueError(f"{label} cannot be empty")
    if arr.dtype != np.dtype(np.uintp):
        # Coerce integer-valued input (torch tensor, int64/lists, integral
        # floats) to the uintp layout the FFI needs, instead of rejecting it.
        # This mirrors how `t`/`y` are coerced and keeps the call site
        # symmetric (see issue gam#581).
        kind = arr.dtype.kind
        if kind in ("i", "u"):
            if kind == "i" and np.any(arr < 0):
                raise ValueError(f"{label} must be non-negative")
        elif kind == "f":
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{label} must contain only finite values")
            if np.any(arr < 0) or np.any(arr != np.floor(arr)):
                raise TypeError(
                    f"{label} must be integer-valued; got non-integer float entries"
                )
        else:
            raise TypeError(
                f"{label} must be an integer array (or integral numeric); "
                f"got dtype {arr.dtype}"
            )
        arr = np.ascontiguousarray(arr.astype(np.uintp))
    if label == "row_offsets":
        if arr.size < 2:
            raise ValueError("row_offsets must contain at least start and stop offsets")
        if int(arr[0]) != 0:
            raise ValueError("row_offsets must start at 0")
        if np.any(arr[1:] < arr[:-1]):
            raise ValueError("row_offsets must be nondecreasing")
    return arr


def _numeric_vector(values: Any, label: str) -> Any:
    import numpy as np

    arr = np.asarray(values)
    if arr.ndim != 1:
        raise ValueError(f"{label} must be a 1D numeric array")
    if arr.size == 0:
        raise ValueError(f"{label} cannot be empty")
    if arr.dtype != np.float64:
        raise TypeError(f"{label} must be a float64 numpy array for zero-copy FFI")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values")
    return arr


def _numeric_matrix(values: Any, label: str) -> Any:
    import numpy as np

    arr = np.asarray(values)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise ValueError(f"{label} must be a 1D or 2D numeric array")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{label} cannot be empty")
    if arr.dtype != np.float64:
        raise TypeError(f"{label} must be a float64 numpy array for zero-copy FFI")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values")
    return arr


class _ResolvedBasisLocations(NamedTuple):
    """Outcome of resolving a basis-location argument (knots or centers).

    ``order`` is the spline *degree* the ``locations`` vector was actually
    built for. For auto-derived open knots it can be lower than the requested
    degree: the Rust engine auto-shrinks cubic → quadratic → linear when ``n``
    is too small (issue #340), and callers MUST use this effective ``order``
    for every downstream basis/penalty build rather than the requested one.

    ``shrunk`` is ``True`` iff the auto-shrink reduced the request.
    """

    locations: Any
    order: int
    shrunk: bool


def _resolve_knots(
    knots: Any,
    t_arr: Any,
    *,
    label: str = "knots",
    degree: int = 3,
    periodic: bool = False,
) -> _ResolvedBasisLocations:
    """Resolve ``knots`` (None / int / array) into a knot vector or cyclic grid.

    The Rust ``resolve_basis_locations_1d`` export owns the placement: ``None``
    takes the formula front door's default for ``s(x)`` / ``cyclic(x)`` on
    ``t``, an integer ``K`` names the interior-knot count (``K + degree + 1``
    functions, open or cyclic), and an explicit array is used as given.
    """
    if int(degree) < 0:
        raise ValueError(f"{label}: degree must be non-negative, got {degree}")
    try:
        locations, order, shrunk = rust_module().resolve_basis_locations_1d(
            t_arr, "bspline", knots, int(degree), bool(periodic)
        )
    except Exception as exc:
        raise map_exception(exc) from exc
    return _ResolvedBasisLocations(
        _numpy_module().asarray(locations, dtype=float), int(order), bool(shrunk)
    )


def _numpy_module() -> Any:
    """Return the cached ``numpy`` module without polluting global imports."""
    import numpy as np

    return np


def _numeric_tensor3(values: Any, label: str) -> Any:
    import numpy as np

    arr = np.asarray(values)
    if arr.ndim != 3:
        raise ValueError(f"{label} must be a 3D numeric array")
    if 0 in arr.shape:
        raise ValueError(f"{label} cannot be empty")
    if arr.dtype != np.float64:
        raise TypeError(f"{label} must be a float64 numpy array for zero-copy FFI")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} must contain only finite values")
    return arr

