"""The base classes of basis and manifold descriptors.

* :class:`BasisDescriptor` maps an evaluation site ``t`` to a design matrix ``Phi(t)``.
* :class:`ManifoldDescriptor` exposes Riemannian geometry: ``exp``, ``log``, ``metric``,
  ``geodesic``, ``dimension``.

Importing this module never imports torch. The methods that need it import it on their first
call and raise ``ImportError`` when it is missing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from types import ModuleType
from typing import Any


def _require_torch() -> ModuleType:
    try:
        import torch
    except ImportError as err:
        raise ImportError(
            "this gamfit descriptor method requires torch; install with "
            "`pip install torch`"
        ) from err
    return torch


class BasisDescriptor(ABC):
    """A callable basis: ``descriptor(t)`` returns ``Phi(t)`` as a torch tensor."""

    @abstractmethod
    def evaluate(self, t: Any) -> Any:
        """Return the design matrix ``Phi(t)`` as a torch tensor with grad
        through ``t``.

        Returns
        -------
        torch.Tensor
            Shape ``(N, K)`` for 1-D inputs, ``(N, K)`` flattened for
            multidim inputs. The exact tensor shape is descriptor-specific.
        """

    def __call__(self, t: Any) -> Any:
        return self.evaluate(t)

    def jacobian(self, t: Any) -> Any:
        """Jacobian ``d Phi / d t`` at ``t``. Default routes through
        ``torch.autograd``; subclasses may override with an analytic form."""
        torch = _require_torch()
        t_t = t if isinstance(t, torch.Tensor) else torch.as_tensor(t, dtype=torch.float64)
        if not t_t.requires_grad:
            t_t = t_t.detach().clone().requires_grad_(True)
        return torch.autograd.functional.jacobian(lambda x: self.evaluate(x), t_t)

    def hessian(self, t: Any) -> Any:
        """Hessian ``d^2 Phi / d t^2`` at ``t``. Default uses autograd."""
        torch = _require_torch()
        t_t = t if isinstance(t, torch.Tensor) else torch.as_tensor(t, dtype=torch.float64)
        if not t_t.requires_grad:
            t_t = t_t.detach().clone().requires_grad_(True)
        return torch.autograd.functional.hessian(
            lambda x: self.evaluate(x).sum(), t_t
        )

    @property
    def output_dim(self) -> int | None:
        """Number of basis columns ``K``. ``None`` if not statically known."""
        return None


class ManifoldDescriptor(ABC):
    """A callable manifold: ``M(p, v)`` is shorthand for ``M.exp(p, v)``.

    Subclasses implement the five core primitives. Default implementations
    route through torch ops; specializations may override for closed-form
    paths.
    """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Intrinsic dimension of the manifold."""

    @abstractmethod
    def exp(self, p: Any, v: Any) -> Any:
        """Riemannian exponential map: return the endpoint of the geodesic
        starting at ``p`` with initial velocity ``v``."""

    @abstractmethod
    def log(self, p: Any, q: Any) -> Any:
        """Riemannian log: return the initial velocity ``v`` such that
        ``exp(p, v) == q``."""

    @abstractmethod
    def metric(self, p: Any) -> Any:
        """Riemannian metric tensor at ``p`` as a ``(d, d)`` SPD matrix."""

    def geodesic(self, p: Any, q: Any, t: Any) -> Any:
        """Point on the geodesic from ``p`` to ``q`` at parameter
        ``t ∈ [0, 1]``. Default routes through ``exp ∘ (t * log)``."""
        torch = _require_torch()
        v = self.log(p, q)
        if not isinstance(t, torch.Tensor):
            t = torch.as_tensor(t, dtype=v.dtype if hasattr(v, "dtype") else torch.float64)
        return self.exp(p, t * v)

    def __call__(self, p: Any, v: Any) -> Any:
        return self.exp(p, v)


__all__ = [
    "BasisDescriptor",
    "ManifoldDescriptor",
]
