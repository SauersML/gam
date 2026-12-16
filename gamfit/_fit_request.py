"""The one request document every fit entry point sends to the engine.

:class:`FitOptions` declares the options once. :func:`fit_request` turns them
into the JSON-ready document the Rust side parses (``FitRequestConfigDocument``
in ``crates/gam-models/src/fit_request.rs``), which owns every default and every refusal that
depends on more than one option.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, TypedDict

from ._binding import rust_module
from ._calibrated_slope import CtnStage1
from .errors import FormulaError
from ._model import Model
from ._tables import normalize_table


class ScalarFitOptions(TypedDict, total=False):
    """The request options of :func:`gamfit.fit` other than ``family``."""

    negative_binomial_theta: float | None
    expectile_tau: float | Sequence[float] | None
    offset: str | None
    weights: str | None
    transformation_normal: bool | None
    transformation_normal_stage1: Model | CtnStage1 | None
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
}
# The :func:`gamfit.fit` arguments that act outside the document.
OUTSIDE_THE_REQUEST = (
    "warm_start_from",
    "fisher_rao_w",
    "response_geometry",
    "response_columns",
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
            elif isinstance(value, CtnStage1):
                document["ctn_stage1"] = jsonable(value)
            else:
                raise TypeError(
                    f"{name} takes a gamfit.CtnStage1 or a fitted Model, not a "
                    f"{type(value).__name__}"
                )
            continue
        document[_DOCUMENT_NAMES.get(name, name)] = _ENCODERS.get(name, jsonable)(value)
    for name, value in (options.get("config") or {}).items():
        keyword = _KEYWORD_FOR.get(name)
        if keyword is not None:
            raise FormulaError(
                f"config[{name!r}] duplicates the {keyword}= keyword; pass the keyword instead"
            )
        document[name] = jsonable(value)
    return document


def fit_table(data: Any, formula: str, payload: Mapping[str, Any]) -> tuple[Any, str]:
    """The training table of one request, holding only the columns the fit reads."""
    return normalize_table(
        data,
        columns=partial(rust_module().fit_table_columns, formula, json.dumps(payload)),
    )


def _column(option: str, name: Any) -> str:
    if isinstance(name, str):
        return name
    raise TypeError(
        f"{option} takes the name of a column of the table, not a {type(name).__name__}"
    )


def jsonable(value: Any) -> Any:
    """``value`` with descriptors, paths and arrays replaced by plain JSON types."""
    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "to_rust_descriptor"):
        return jsonable(value.to_rust_descriptor())
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    import numpy as np

    arr = np.asarray(value)
    if arr.dtype.kind not in "biuf":
        raise TypeError(f"cannot write a {type(value).__name__} as JSON")
    if not np.all(np.isfinite(arr)):
        raise FormulaError("numbers in a fit request must be finite")
    return arr.tolist()


def _expectile_levels(value: Any) -> float | list[float]:
    # One level, or a strictly increasing sequence fitted jointly.
    import numpy as np

    levels: float | list[float] = np.asarray(value, dtype=float).tolist()
    return levels


def _latent_documents(latents: Mapping[str, Any]) -> dict[str, Any]:
    import numpy as np

    from .smooth import LatentCoord

    def rows(columns: Any) -> Any:
        return None if columns is None else np.column_stack([columns])

    out = {}
    for name, latent in latents.items():
        if not isinstance(latent, LatentCoord):
            raise TypeError(
                f"latents[{name!r}] is a {type(latent).__name__}, not a gamfit.smooth.LatentCoord"
            )
        document = {
            "d": latent.d,
            "init": rows(latent.init),
            "aux_u": rows(latent.aux_u),
            "aux_strength": latent.aux_strength,
            "dim_selection": latent.dim_selection,
        }
        out[name] = {
            field: jsonable(value) for field, value in document.items() if value is not None
        }
    return out


def smooth_documents(smooths: Mapping[Any, Any]) -> list[dict[str, Any]]:
    """``smooths={columns: smooth}`` as the engine reads it.

    A key is one column name or a tuple of them.
    """
    from .smooth import Smooth

    if not isinstance(smooths, Mapping):
        raise TypeError("smooths must map the columns of a term to a smooth from gamfit.smooth")
    out = []
    for key, smooth in smooths.items():
        if not isinstance(smooth, Smooth):
            raise TypeError(
                f"smooths[{key!r}] is a {type(smooth).__name__}, not a smooth from gamfit.smooth"
            )
        columns = [key] if isinstance(key, str) else list(key)
        out.append({"columns": columns, "smooth": jsonable(smooth)})
    return out


def penalty_documents(penalties: Sequence[Any]) -> list[dict[str, Any]]:
    """Analytic penalties as the engine reads them."""
    from .penalties import Penalty

    if isinstance(penalties, (str, bytes)) or not isinstance(penalties, Sequence):
        raise TypeError("penalties must be a list of penalties from gamfit.penalties")
    out: list[dict[str, Any]] = []
    for index, penalty in enumerate(penalties):
        if isinstance(penalty, Penalty):
            out.extend(part.to_rust_descriptor() for part in penalty._parts())
        else:
            # A smooth describes a formula term and has its own argument.
            raise TypeError(
                f"penalties[{index}] is a {type(penalty).__name__}, not a penalty from "
                "gamfit.penalties; a smooth goes into smooths={<symbol>: ...}"
            )
    return out


_ENCODERS: dict[str, Callable[[Any], Any]] = {
    **{name: partial(_column, name) for name in ("offset", "weights", "noise_offset", "z_column")},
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
