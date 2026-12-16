"""Single source of truth for the Python ↔ Rust analytic-penalty bridge.

Every penalty surface, such as the adapters in :mod:`gamfit._penalty_frames`,
shares the same plumbing:

* build the latent / penalty JSON the Rust registry consumes
  (:func:`latent_json`, :func:`penalty_json`),
* run ``analytic_penalty_value_grad`` once at an explicit rho
  (:func:`call_rust_value_grad`, including the isometry-Jacobian variant),
* wrap the result for the active backend (the JAX ``custom_vjp`` core lives
  in :func:`jax_value_grad_from_rust`, re-exported here).

No penalty math is reimplemented here. The Rust trait in
``src/terms/analytic_penalties.rs`` is the
single source of truth for the math; this module only marshals JSON / arrays.
"""

from __future__ import annotations

import json
from typing import Any

from ._binding import rust_module as _rust_module
from ._penalty_jax_vjp import jax_value_grad_from_rust

__all__ = [
    "latent_json",
    "penalty_json",
    "torch_value_grad_from_rust",
    "call_rust_value_grad",
    "jax_value_grad_from_rust",
]


# ---------------------------------------------------------------------------
# JSON construction
# ---------------------------------------------------------------------------


def latent_json(n: int, d: int, *, name: str = "t") -> str:
    """Serialize the single-latent-block registry descriptor."""
    return json.dumps({name: {"name": name, "n": int(n), "d": int(d)}})


def penalty_json(descriptor: dict[str, Any]) -> str:
    """Serialize a single penalty descriptor as the one-element registry list."""
    return json.dumps([descriptor])


# ---------------------------------------------------------------------------
# Rust value / grad / HVP calls
# ---------------------------------------------------------------------------


def _torch() -> Any:
    from ._protocol import _require_torch

    return _require_torch()


def torch_value_grad_from_rust(
    t: Any,
    value_grad_np: Any,
    hvp_np: Any,
) -> tuple[Any, Any]:
    """Torch ``(value, grad)`` at ``t`` from the Rust gradient and HVP kernels.

    ``value_grad_np(x) -> (value, grad)`` and ``hvp_np(x, v) -> H·v`` take and
    return NumPy arrays shaped like ``t``. ``value`` is autograd-connected to
    ``t`` through the Rust gradient, and that gradient is itself connected
    through the Rust Hessian-vector product, so differentiating a
    ``create_graph=True`` gradient of ``value`` reaches the analytic Hessian
    instead of a detached constant.
    """
    from ._frame_torch import from_numpy_like, to_numpy_f64

    _torch()  # clean ImportError when torch is missing
    import torch

    value_np, grad_np = value_grad_np(to_numpy_f64(t))

    class _Grad(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any) -> Any:
            ctx.save_for_backward(x)
            _value, grad = value_grad_np(to_numpy_f64(x))
            return from_numpy_like(grad, x)

        @staticmethod
        def backward(ctx: Any, v: Any) -> Any:
            (x,) = ctx.saved_tensors
            return from_numpy_like(hvp_np(to_numpy_f64(x), to_numpy_f64(v)), x)

    class _Value(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any) -> Any:
            ctx.save_for_backward(x)
            return torch.as_tensor(float(value_np), dtype=x.dtype, device=x.device)

        @staticmethod
        def backward(ctx: Any, grad_out: Any) -> Any:
            (x,) = ctx.saved_tensors
            return _Grad.apply(x) * grad_out

    return _Value.apply(t), from_numpy_like(grad_np, t)


def call_rust_value_grad(
    target: Any,
    rho: Any,
    latents_json: str,
    penalties_json: str,
    *,
    isometry_jacobian: Any = None,
    isometry_jacobian_second: Any = None,
) -> tuple[Any, Any, Any, Any]:
    """Torch-typed ``(value, ∂P/∂t, ∂P/∂rho, ∂P/∂J)`` for an explicit-rho call.

    ``target`` / ``rho`` are torch tensors; the return tensors share their
    dtype / device. The optional isometry-Jacobian arguments route the
    ``IsometryPenalty`` variant that also returns ``∂P/∂J`` as the fourth
    element (``None`` when no Jacobian was supplied).
    """
    from ._torch_coerce import from_numpy_like, to_numpy_f64

    kwargs: dict[str, Any] = {}
    if isometry_jacobian is not None:
        kwargs["isometry_jacobian"] = to_numpy_f64(isometry_jacobian)
    if isometry_jacobian_second is not None:
        kwargs["isometry_jacobian_second"] = to_numpy_f64(isometry_jacobian_second)
    value, grad, grad_rho, grad_jac = _rust_module().analytic_penalty_value_grad(
        latents_json,
        penalties_json,
        to_numpy_f64(target.contiguous().reshape(-1)),
        to_numpy_f64(rho.reshape(-1)),
        **kwargs,
    )
    value_t = _torch().as_tensor(value, dtype=target.dtype, device=target.device)
    grad_t = from_numpy_like(grad, target).reshape_as(target)
    grad_rho_t = from_numpy_like(grad_rho, rho).reshape_as(rho)
    grad_jac_t = None if grad_jac is None else from_numpy_like(grad_jac, target)
    return value_t, grad_t, grad_rho_t, grad_jac_t
