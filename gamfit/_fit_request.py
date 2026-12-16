"""The one request document every fit entry point sends to the engine.

:class:`FitOptions` declares the options once. :func:`fit_request` turns them
into the JSON-ready document the Rust side parses (``FitRequestConfigDocument``
in ``crates/gam-config``), which owns every default and every refusal that
depends on more than one option.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict

from ._binding import rust_module
from ._calibrated_slope import normalize_ctn_stage1
from ._model import Model
from ._tables import normalize_table

if TYPE_CHECKING:
    from ._calibrated_slope import CtnStage1


class ScalarFitOptions(TypedDict, total=False):
    """The request options of :func:`gamfit.fit` other than ``family``."""

    negative_binomial_theta: float | None
    expectile_tau: float | Sequence[float] | None
    offset: str | None
    weights: str | None
    transformation_normal: bool | None
    transformation_normal_stage1: Model | CtnStage1 | Mapping[str, Any] | None
    survival_likelihood: str | None
    survival_time_anchor: float | None
    baseline_target: str | None
    baseline_scale: float | None
    baseline_shape: float | None
    baseline_rate: float | None
    baseline_makeham: float | None
    z_column: str | None
    residual_columns: Sequence[str] | None
    link: str | None
    slope_formula: str | None
    frailty_kind: str | None
    frailty_sd: float | None
    hazard_loading: str | None
    scale_dimensions: bool | None
    firth: bool | None
    noise_formula: str | None
    noise_offset: str | None
    flexible_link: bool | None
    precision_hyperpriors: Any | None
    latents: Mapping[str, Any] | None
    penalties: Sequence[Any] | None
    smooths: Mapping[Any, Any] | None
    config: Mapping[str, Any] | None


class FitOptions(ScalarFitOptions, total=False):
    """The options of :func:`gamfit.fit` that are part of the fit request."""

    family: str


# The options whose name in the document is not the option's own.
_DOCUMENT_NAMES = {
    "latents": "latent_coordinates",
    "penalties": "analytic_penalties",
    "smooths": "smooth_descriptors",
}
# The :func:`gamfit.fit` arguments that act outside the document.
OUTSIDE_THE_REQUEST = (
    "warm_start_from",
    "fisher_rao_w",
    "response_geometry",
    "response_columns",
    "response_coordinates",
    "response_reference",
)


def fit_request(options: Mapping[str, Any], *, caller: str) -> dict[str, Any]:
    """The request document for ``options``.

    An option left at ``None`` is absent from the document, so the engine's
    default applies. ``caller`` names the public function in the ``TypeError``
    an unknown option raises.
    """
    for name in options:
        if name not in FitOptions.__annotations__:
            raise TypeError(f"{caller}() got an unexpected keyword argument {name!r}")
    # A bare request still states these three, so the document reads on its own.
    document: dict[str, Any] = {"family": "auto", "offset": None, "weights": None}
    for name, value in options.items():
        if value is None or name == "config":
            continue
        if name == "transformation_normal_stage1":
            if isinstance(value, Model):
                document["frozen_ctn"] = value.dumps().decode("utf-8")
            else:
                document["ctn_stage1"] = normalize_ctn_stage1(value).native_document()
            continue
        document[_DOCUMENT_NAMES.get(name, name)] = _ENCODERS.get(name, _as_given)(value)
    for name, value in (options.get("config") or {}).items():
        keyword = _KEYWORD_FOR.get(name)
        if keyword is not None:
            raise ValueError(
                f"config[{name!r}] duplicates the {keyword}= keyword; pass the keyword instead"
            )
        document[name] = jsonable(value)
    return document


def fit_table(data: Any, formula: str, payload: Mapping[str, Any]) -> tuple[Any, Any, str]:
    """The training table of one request, holding only the columns the fit reads."""
    return normalize_table(
        data,
        columns=partial(rust_module().fit_table_columns, formula, json.dumps(payload)),
    )


def _as_given(value: Any) -> Any:
    return value


def jsonable(value: Any) -> Any:
    """``value`` with descriptors, paths and arrays replaced by plain JSON types."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_rust_descriptor"):
        return jsonable(value.to_rust_descriptor())
    if hasattr(value, "_to_rust_payload"):
        return jsonable(value._to_rust_payload())
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    import numpy as np

    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"cannot serialize config value of type {type(value).__name__} as JSON"
        ) from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError("numeric config arrays must contain only finite values")
    return arr.tolist()


def _expectile_levels(value: float | Sequence[float]) -> float | list[float]:
    # One level, or a strictly increasing sequence fitted jointly.
    return value if isinstance(value, (int, float)) else [float(tau) for tau in value]


def _latent_documents(latents: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, latent in latents.items():
        raw = {
            "name": getattr(latent, "name", None) or str(name),
            "n": int(latent.n),
            "d": int(latent.d),
            "init": jsonable(getattr(latent, "init", "pca")),
            "manifold": jsonable(getattr(latent, "manifold", "auto")),
            "retraction": jsonable(getattr(latent, "retraction", "euclidean")),
            "aux_prior": jsonable(getattr(latent, "aux_prior", None)),
            "dim_selection": bool(getattr(latent, "dim_selection", False)),
        }
        out[str(name)] = {k: v for k, v in raw.items() if v is not None}
    return out


def smooth_documents(smooths: Mapping[Any, Any]) -> dict[str, dict[str, Any]]:
    """``smooths={symbol: descriptor}`` as the engine reads it.

    A key is one column name (``"x"``) or a tuple of them (``("lat", "lon")``),
    sent as one comma-joined string.
    """
    from .smooth import Smooth

    if not isinstance(smooths, Mapping):
        raise TypeError("smooths must be a mapping of formula symbol -> Smooth descriptor")
    out: dict[str, dict[str, Any]] = {}
    for raw_key, descriptor in smooths.items():
        if isinstance(raw_key, (tuple, list)):
            key = ",".join(str(v).strip() for v in raw_key)
        else:
            key = str(raw_key).strip()
        if not key:
            raise ValueError("smooths keys must be non-empty symbols")
        if not isinstance(descriptor, Smooth):
            raise TypeError(
                f"smooths[{key!r}] must be a gamfit.smooth.Smooth descriptor "
                "(Duchon, Matern, MeasureJet, Sphere, BSpline, TensorBSpline, Pca, "
                f"PeriodicSplineCurve or Categorical), got {type(descriptor).__name__}"
            )
        by = getattr(descriptor, "by", None)
        if by is not None and not isinstance(by, str):
            # A fit names its gating variable by column. Per-row arrays belong to
            # the array functions in gamfit.basis, which have no table to name.
            raise ValueError(
                f"smooths[{key!r}]: by= must be the name of a table column, e.g. "
                f"Duchon(..., by='g'); got {type(by).__name__}. Per-row by arrays are "
                "supported only by the array functions in gamfit.basis."
            )
        document = dict(descriptor.to_rust_descriptor())
        document.setdefault("vars", [v.strip() for v in key.split(",")])
        out[key] = document
    return out


def penalty_documents(penalties: Sequence[Any]) -> list[dict[str, Any]]:
    """Analytic penalties as the engine reads them."""
    from .smooth import Smooth

    if isinstance(penalties, (str, bytes)) or not isinstance(penalties, Sequence):
        raise TypeError("penalties must be a sequence of analytic penalty wrappers")
    out: list[dict[str, Any]] = []
    for index, penalty in enumerate(penalties):
        name = type(penalty).__name__
        if isinstance(penalty, Smooth):
            # A smooth describes a formula term, not a latent-block penalty (#315).
            raise TypeError(
                f"penalties[{index}] is a {name} smooth descriptor; pass it as "
                f"smooths={{<symbol>: {name}(...)}}. penalties= takes analytic penalties on "
                "latent blocks, such as OrthogonalityPenalty or ARDPenalty."
            )
        if not (
            hasattr(penalty, "to_rust_descriptor")
            or hasattr(penalty, "_to_rust_payload")
            or isinstance(penalty, Mapping)
        ):
            raise TypeError(
                f"penalties[{index}] must expose to_rust_descriptor() or be a mapping"
            )
        out.append(jsonable(penalty))
    return out


_ENCODERS = {
    "expectile_tau": _expectile_levels,
    "residual_columns": lambda names: [str(name) for name in names],
    "latents": _latent_documents,
    "penalties": penalty_documents,
    "smooths": smooth_documents,
}
# Every document field that has its own keyword, by the name `config` would use.
_KEYWORD_FOR = {
    **{name: name for name in FitOptions.__annotations__ if name != "config"},
    **{field: name for name, field in _DOCUMENT_NAMES.items()},
    **{name: name for name in OUTSIDE_THE_REQUEST},
    "ctn_stage1": "transformation_normal_stage1",
    "frozen_ctn": "transformation_normal_stage1",
}
