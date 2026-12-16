"""Posterior draws from gamfit's NUTS / Laplace sampler.

Numpy-first surface: the raw ``(n_draws, n_coeffs)`` matrix is exposed as a
numpy array; every derived statistic dispatches to the Rust engine. Python
stays a thin marshaling / repr / plotting layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Mapping

from ._summary import Summary, _ColumnarCoefficientRecords


@dataclass(frozen=True, eq=False, slots=True)
class PosteriorPredictive:
    """Per-row posterior fitted-mean draws on the link and response scales."""

    eta: Any
    mean: Any
    family_kind: str
    model_class: str

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.eta.shape)

    @property
    def n_draws(self) -> int:
        return int(self.eta.shape[0])

    @property
    def n_rows(self) -> int:
        return int(self.eta.shape[1])

    def summary(self, level: float = 0.95) -> dict[str, Any]:
        """Each row's posterior mean and credible band, named as in
        :meth:`PosteriorSamples.predict`."""
        bands: dict[str, Any] = _call("posterior_draw_bands", self.eta, self.mean, float(level))
        return bands

    def __repr__(self) -> str:
        return (
            f"PosteriorPredictive(n_draws={self.n_draws}, n_rows={self.n_rows}, "
            f"family_kind={self.family_kind!r}, model_class={self.model_class!r})"
        )


def _call(name: str, *args: Any) -> Any:
    from ._binding import rust_module
    from ._exceptions import map_exception
    try:
        return getattr(rust_module(), name)(*args)
    except Exception as exc:
        raise map_exception(exc) from exc


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    n_samples: int
    n_warmup: int
    n_chains: int
    seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_samples": self.n_samples,
            "n_warmup": self.n_warmup,
            "n_chains": self.n_chains,
            "seed": self.seed,
        }


@dataclass(frozen=True, eq=False, slots=True)
class PosteriorSamples:
    samples: Any
    coefficient_names: tuple[str, ...]
    mean: Any
    std: Any
    rhat: float
    ess: float
    converged: bool
    method: str
    # Metropolis acceptance rate of the draws; ``None`` for a sampler with no
    # accept/reject step.
    acceptance_rate: float | None
    exact: bool
    covariance_source: str
    model_class: str
    family_kind: str
    config: SamplingConfig
    # Compiled fitted model (the ``Model``'s Rust handle) that drew these samples.
    _model: Any = field(repr=False, compare=False, default=None)
    _name_index: Mapping[str, int] = field(repr=False, compare=False, default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_name_index",
            dict(zip(self.coefficient_names, range(len(self.coefficient_names)))),
        )

    @classmethod
    def from_ffi_payload(cls, payload: Mapping[str, Any], *, model: Any = None) -> "PosteriorSamples":
        fields = dict(payload)
        return cls(
            coefficient_names=tuple(fields.pop("coefficient_names")),
            mean=fields.pop("posterior_mean"),
            std=fields.pop("posterior_std"),
            config=SamplingConfig(**fields.pop("config")),
            _model=model,
            **fields,
        )

    @property
    def n_draws(self) -> int: return int(self.samples.shape[0])
    @property
    def n_coeffs(self) -> int: return int(self.samples.shape[1])
    @property
    def shape(self) -> tuple[int, int]: return (self.n_draws, self.n_coeffs)
    @property
    def is_exact(self) -> bool:
        """Whether the draws target the exact posterior (NUTS, Polya-Gamma
        Gibbs, Polya-Gamma Gibbs with a Jeffreys Metropolis step) rather than
        a Gaussian approximation of it (any Laplace form). Decided by the
        sampler that ran, not by the model class."""
        return self.exact

    def __len__(self) -> int: return self.n_draws
    def __iter__(self) -> Iterator[Any]: return iter(self.samples)

    def __getitem__(self, key: Any) -> Any:
        try:
            return self.samples[key]
        except (IndexError, TypeError):
            try:
                return self.samples[:, self._name_index[key]]
            except KeyError as exc:
                raise KeyError(f"unknown coefficient {key!r}; known: {list(self.coefficient_names)}") from exc

    def to_numpy(self) -> Any: return self.samples

    def to_pandas(self) -> Any:
        import pandas as pd
        return pd.DataFrame(self.samples, columns=list(self.coefficient_names))

    def interval(self, level: float = 0.95) -> Any:
        return _call("posterior_credible_interval", self.samples, float(level))

    def summary(self, level: float = 0.95) -> Summary:
        credible_level = float(level)
        coefficients = _ColumnarCoefficientRecords(
            self.coefficient_names, self.mean, self.std, self.interval(credible_level)
        )
        return Summary.from_dict({
            "kind": "posterior_samples",
            "method": self.method,
            "acceptance_rate": self.acceptance_rate,
            "exact": self.exact,
            "covariance_source": self.covariance_source,
            "model_class": self.model_class,
            "family_kind": self.family_kind,
            "n_draws": self.n_draws,
            "n_coeffs": self.n_coeffs,
            "rhat": self.rhat,
            "ess": self.ess,
            "converged": self.converged,
            "credible_interval": credible_level,
            "config": self.config.to_dict(),
            "coefficients": coefficients,
        })

    def _predict(self, binding: str, new_data: Any, *args: Any) -> Any:
        from ._tables import normalize_table
        headers, rows, _ = normalize_table(new_data, columns=self._model.training_headers)
        return _call(binding, self._model, headers, rows, self.samples, *args)

    def predict(self, new_data: Any, *, level: float = 0.95) -> dict[str, Any]:
        """Posterior predictive bands for ``new_data``.

        Returns a dict with linear-predictor-scale bands
        (``linear_predictor``, ``linear_predictor_lower``,
        ``linear_predictor_upper``) and response-scale summaries
        (``posterior_mean``, ``posterior_mean_lower``,
        ``posterior_mean_upper``), each a 1-D array of length ``n_rows``.
        The response-scale vocabulary is ``Model.predict``'s estimand-explicit
        schema (#2785) — the draw average is the posterior mean of the
        response — and no engine-internal ``eta`` key is exposed.
        """
        bands: dict[str, Any] = self._predict(
            "posterior_predict_bands_table", new_data, float(level)
        )
        return bands

    def predict_draws(self, new_data: Any) -> PosteriorPredictive:
        return PosteriorPredictive(**self._predict("posterior_predict_table", new_data))

    def plot_trace(self, *, coefficients: Any = None, max_panels: int = 8) -> Any:
        from ._matplotlib import pyplot
        import numpy as np
        import pandas as pd

        plt = pyplot()
        if coefficients is None:
            coefficients = self.coefficient_names[:max_panels]
        elif np.ndim(coefficients) == 0:
            coefficients = [coefficients]
        names = [
            key if isinstance(key, str) else self.coefficient_names[key] for key in coefficients
        ]
        if not names:
            raise ValueError("plot_trace: no coefficients selected")
        frame = pd.DataFrame({name: self[name] for name in names})
        n = frame.shape[1]
        fig, axes_arr = plt.subplots(n, 2, figsize=(10, 2.2 * n), squeeze=False)
        frame.plot(ax=axes_arr[:, 0], subplots=True, legend=False, color="#1d4ed8", linewidth=0.7)
        frame.plot(
            kind="hist",
            ax=axes_arr[:, 1],
            subplots=True,
            legend=False,
            bins=40,
            density=True,
            color="#1d4ed8",
            alpha=0.7,
        )
        axes_arr[0, 0].set_xlabel("draw")
        axes_arr[0, 1].set_xlabel("value")
        fig.tight_layout()
        return fig

    def __repr__(self) -> str:
        return (f"PosteriorSamples(n_draws={self.n_draws}, n_coeffs={self.n_coeffs}, "
                f"method={self.method!r}, "
                + ("" if self.acceptance_rate is None
                   else f"acceptance_rate={self.acceptance_rate:.4f}, ")
                + f"rhat={self.rhat:.4f}, ess={self.ess:.1f}, "
                f"converged={self.converged})")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


__all__ = ["PosteriorPredictive", "PosteriorSamples", "SamplingConfig"]
