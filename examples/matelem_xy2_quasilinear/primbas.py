import jax
import numpy as np
from jax import config
from numpy.polynomial.hermite import hermder, hermval
from numpy.polynomial.legendre import legder, legval
from numpy.typing import NDArray
from scipy.special import factorial

config.update("jax_enable_x64", True)


def _hermite(x, n):
    x, n = np.asarray(x), np.asarray(n)
    sqsqpi = np.sqrt(np.sqrt(np.pi))
    c = np.diag(1.0 / np.sqrt(2.0**n * factorial(n)) / sqsqpi)
    f = hermval(x, c) * np.exp(-(x**2) / 2)
    return f.T


def _hermite_deriv(x, n):
    x, n = np.asarray(x), np.asarray(n)
    sqsqpi = np.sqrt(np.sqrt(np.pi))
    c = np.diag(1.0 / np.sqrt(2.0**n * factorial(n)) / sqsqpi)
    h = hermval(x, c)
    dh = hermval(x, hermder(c, m=1))
    f = (dh - h * x) * np.exp(-(x**2) / 2)
    return f.T


def _legendre(x, n):
    x, n = np.asarray(x), np.asarray(n)
    coef = np.diag(1.0 / np.sqrt(2 / (2 * n + 1)))
    f = legval(x, coef)
    return f.T


def _legendre_deriv(x, n):
    x, n = np.asarray(x), np.asarray(n)
    coef = np.diag(1.0 / np.sqrt(2 / (2 * n + 1)))
    df = legval(x, legder(coef, m=1))
    return df.T


@jax.custom_jvp
def hermite(x: NDArray[np.float64], n: NDArray[np.int_]):
    shape_dtype = jax.ShapeDtypeStruct(x.shape + n.shape, x.dtype)
    return jax.pure_callback(_hermite, shape_dtype, x, n, vmap_method="sequential")


def _jvp_hermite_deriv(x, n):
    shape_dtype = jax.ShapeDtypeStruct(x.shape + n.shape, x.dtype)
    return jax.pure_callback(
        _hermite_deriv, shape_dtype, x, n, vmap_method="sequential"
    )


@hermite.defjvp
def _hermite_jvp(prim, tang):
    x, n = prim
    x_dot, n_dot = tang
    prim_out = hermite(x, n)
    tang_out = _jvp_hermite_deriv(x, n) * x_dot
    return prim_out, tang_out


@jax.custom_jvp
def legendre(x: NDArray[np.float64], n: NDArray[np.int_]):
    shape_dtype = jax.ShapeDtypeStruct(x.shape + n.shape, x.dtype)
    return jax.pure_callback(_legendre, shape_dtype, x, n, vmap_method="sequential")


def _jvp_legendre_deriv(x, n):
    shape_dtype = jax.ShapeDtypeStruct(x.shape + n.shape, x.dtype)
    return jax.pure_callback(
        _legendre_deriv, shape_dtype, x, n, vmap_method="sequential"
    )


@legendre.defjvp
def _legendre_jvp(prim, tang):
    x, n = prim
    x_dot, n_dot = tang
    prim_out = legendre(x, n)
    tang_out = _jvp_legendre_deriv(x, n) * x_dot
    return prim_out, tang_out
