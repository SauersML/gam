"""Torch and JAX autograd around a penalty that the Rust engine evaluates on NumPy arrays."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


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


def jax_value_grad_from_rust(
    name: str,
    shape: tuple[int, ...],
    callback: Callable[[np.ndarray], tuple[float, np.ndarray]],
    *,
    ref: Any,
) -> tuple[Any, Any]:
    """JAX-frame ``(value, grad)`` for a Rust scalar penalty kernel.

    ``callback(x_np)`` runs the Rust kernel on a contiguous float64 array
    ``x_np`` (shaped like ``ref``) and returns ``(value, grad)`` where
    ``value`` is the scalar penalty and ``grad`` is ``∂value/∂x`` shaped
    like ``ref``. ``callback`` is the only place Rust is touched.

    The returned ``value`` is a :class:`jax.custom_vjp` scalar whose
    forward dispatches through :func:`jax.pure_callback` (safe under
    ``jit`` / ``vmap``) and whose backward multiplies the kernel's
    analytic gradient by the incoming cotangent — so
    ``jax.grad(lambda x: jax_value_grad_from_rust(...)[0])`` recovers the
    second return value to within float64 round-trip noise. ``grad`` is
    that same analytic gradient materialized as a :class:`jax.Array`
    matching ``ref``'s dtype.

    ``name`` labels the kernel for diagnostics; ``shape`` is the target
    shape used to size the gradient ``ShapeDtypeStruct``.
    """
    from ._frame import import_jax
    from ._frame_jax import from_numpy_like

    jax, jnp = import_jax()
    # ``import_jax`` hands back the module untyped (it guards the optional
    # import); bind ``custom_vjp`` from the now-importable package so the
    # decorator keeps jax's own annotations.
    from jax import custom_vjp

    out_dtype = jnp.float64
    value_spec = jax.ShapeDtypeStruct((), out_dtype)
    grad_spec = jax.ShapeDtypeStruct(tuple(int(s) for s in shape), out_dtype)

    def _host_value(x: Any) -> np.ndarray:
        x_np = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
        value, _grad = callback(x_np)
        return np.asarray(value, dtype=np.float64)

    def _host_grad(args: Any) -> np.ndarray:
        x, gout = args
        x_np = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
        _value, grad = callback(x_np)
        return np.ascontiguousarray(
            (np.asarray(grad, dtype=np.float64) * float(np.asarray(gout))).reshape(
                grad_spec.shape
            )
        )

    @custom_vjp
    def _value(x: Any) -> Any:
        return jax.pure_callback(_host_value, value_spec, x)

    def _value_fwd(x: Any) -> tuple[Any, Any]:
        return _value(x), x

    def _value_bwd(res: Any, g: Any) -> tuple[Any]:
        return (jax.pure_callback(_host_grad, grad_spec, (res, g)),)

    _value.defvjp(_value_fwd, _value_bwd)
    # ``custom_vjp.__init__`` copies ``__name__`` onto the instance via
    # ``functools.update_wrapper``, but jax's class annotations do not declare it.
    _value.__name__ = f"jax_penalty_value[{name}]"  # type: ignore[attr-defined]

    value_j = _value(ref)
    # Analytic gradient (no autograd needed) for the second return slot.
    _v0, grad0 = callback(np.ascontiguousarray(np.asarray(ref, dtype=np.float64)))
    grad_j = from_numpy_like(
        np.asarray(grad0, dtype=np.float64).reshape(grad_spec.shape), ref
    )
    return value_j, grad_j
