"""Engine calls on the caller's arrays: NumPy, torch or JAX.

The engine computes on NumPy arrays. :func:`call` takes arrays of any of the three libraries,
returns the same kind, and lets torch and JAX differentiate the result. torch and JAX are only
used when the caller already passed one of their arrays.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np

from ._exceptions import FormulaError


def library(*arrays: Any) -> str:
    """``"torch"`` or ``"jax"`` if any of the arrays is theirs, otherwise ``"numpy"``."""
    found = [
        name
        for name, kind in (("torch", "Tensor"), ("jax", "Array"))
        if name in sys.modules
        and any(isinstance(array, getattr(sys.modules[name], kind, ())) for array in arrays)
    ]
    if len(found) == 2:
        raise TypeError("torch and JAX arrays cannot be mixed in one call")
    return found[0] if found else "numpy"


def to_numpy(array: Any) -> np.ndarray:
    """The numbers of ``array`` in double precision, without its gradient history."""
    if library(array) == "torch":
        array = array.detach().cpu().double()
    return np.asarray(array, dtype=np.float64, order="C")


def columns(arrays: tuple[Any, ...]) -> Any:
    """One-dimensional arrays as the columns of one array of their library."""
    name = library(*arrays)
    module = sys.modules["jax.numpy" if name == "jax" else name]
    parts = _torch_tensors(arrays) if name == "torch" else [module.asarray(a) for a in arrays]
    if any(part.ndim != 1 for part in parts):
        shapes = [tuple(part.shape) for part in parts]
        raise FormulaError(f"each coordinate must be a one-dimensional array, not {shapes}")
    return module.stack(parts, 1)


def call(
    function: Callable[..., Any],
    *arrays: Any,
    shape: Any,
    vjp: Callable[..., Any] | None = None,
) -> Any:
    """``function`` of NumPy arrays, applied to arrays of any library.

    ``shape`` is the shape of the result, or a list of shapes when ``function`` returns a
    tuple. ``vjp(*cotangents, *arrays)`` returns the gradient with respect to each array. It
    works on arrays of the caller's library, so it may use :func:`call` again and be
    differentiated in turn. Without it, a gradient through the result is refused.
    """
    name = library(*arrays)
    if name == "torch":
        return _torch_function().apply(function, vjp, *_torch_tensors(arrays))
    if name == "jax":
        return _jax_call(function, vjp, shape, arrays)
    return function(*map(to_numpy, arrays))


def _gradients(vjp: Callable[..., Any] | None, *inputs: Any) -> tuple[Any, ...]:
    if vjp is None:
        raise NotImplementedError("the engine has no derivative of this result")
    given = vjp(*inputs)
    return given if isinstance(given, tuple) else (given,)


def _torch_tensors(arrays: tuple[Any, ...]) -> list[Any]:
    """The arrays as tensors of the type and on the device of the first tensor."""
    import torch

    like = next(array for array in arrays if isinstance(array, torch.Tensor))
    dtype = like.dtype if like.is_floating_point() else torch.float64
    return [torch.as_tensor(array, dtype=dtype, device=like.device) for array in arrays]


@cache
def _torch_function() -> Any:
    import torch

    class EngineCall(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, function: Any, vjp: Any, *tensors: Any) -> Any:
            ctx.vjp = vjp
            ctx.save_for_backward(*tensors)
            like = tensors[0]

            def wrap(array: Any) -> Any:
                return torch.as_tensor(array, dtype=like.dtype, device=like.device)

            result = function(*map(to_numpy, tensors))
            return tuple(map(wrap, result)) if isinstance(result, tuple) else wrap(result)

        @staticmethod
        def backward(ctx: Any, *cotangents: Any) -> Any:
            return (None, None, *_gradients(ctx.vjp, *cotangents, *ctx.saved_tensors))

    return EngineCall


def _jax_call(function: Any, vjp: Any, shape: Any, arrays: tuple[Any, ...]) -> Any:
    import jax
    import jax.numpy as jnp

    arrays = tuple(map(jnp.asarray, arrays))
    dtype = jnp.result_type(float, *arrays)

    def host(*inputs: Any) -> Any:
        result = function(*map(to_numpy, inputs))
        if isinstance(result, tuple):
            return tuple(np.asarray(array, dtype=dtype) for array in result)
        return np.asarray(result, dtype=dtype)

    struct: Any = jax.ShapeDtypeStruct
    if isinstance(shape, list):
        spec: Any = tuple(struct(one, dtype) for one in shape)
    else:
        spec = struct(shape, dtype)

    @jax.custom_vjp
    def run(*inputs: Any) -> Any:
        return jax.pure_callback(host, spec, *inputs, vmap_method="sequential")

    def forward(*inputs: Any) -> Any:
        return run(*inputs), inputs

    def backward(inputs: Any, cotangents: Any) -> Any:
        if not isinstance(cotangents, tuple):
            cotangents = (cotangents,)
        return _gradients(vjp, *cotangents, *inputs)

    run.defvjp(forward, backward)
    return run(*(array.astype(dtype) for array in arrays))
