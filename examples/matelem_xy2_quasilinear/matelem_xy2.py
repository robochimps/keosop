import itertools
from typing import Callable, List

import jax
import numpy as np
from coords_xy2 import cartesian_to_internal, internal_to_cartesian
from keo_xy2 import keo, terms_with_prefactors
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss
from numpy.typing import NDArray
from primbas import hermite, legendre

jax.config.update("jax_enable_x64", True)


def _sop_me(sop, bra, ket, bra_quanta, ket_quanta):
    """Matrix elements of a sum-of-products operator between product functions

    Only 1D quadratures are needed
    """
    me = np.zeros((len(bra_quanta), len(ket_quanta)))
    for term in terms_with_prefactors(sop):
        prod = 1.0
        for f, b, k, nb, nk in zip(term, bra, ket, bra_quanta.T, ket_quanta.T):
            prod = prod * ((b * f[:, None]).T @ k)[np.ix_(nb, nk)]
        me += prod
    return me


def _map_grids(x_to_r_map, list_x):
    """1D grids of r and derivatives dr/dx for every coordinate"""
    x0 = np.array([x_[len(x_) // 2] for x_ in list_x])
    list_r, list_jac = [], []
    for k, x_ in enumerate(list_x):
        x = np.tile(x0, (len(x_), 1))
        x[:, k] = x_
        r = np.asarray(jax.vmap(x_to_r_map)(x))
        jac = np.asarray(jax.vmap(jax.jacfwd(x_to_r_map))(x))
        if np.any(jac * (1 - np.eye(3)) != 0):
            raise ValueError(
                "x_to_r_map must map every coordinate separately, r_k(x_k)"
            )
        list_r.append(r[:, k])
        list_jac.append(jac[:, k, k])
    return list_r, list_jac


def keo_matelem(
    list_psi: List[Callable],
    list_x: List[NDArray[np.float64]],
    list_w: List[NDArray[np.float64]],
    list_q: List[NDArray[np.int_]],
    select_quanta: Callable,
    x_to_r_map: Callable,
    keo: tuple,
):
    gvib, grovib, grot, pseudo = keo

    list_x = [np.asarray(x_, dtype=np.float64) for x_ in list_x]
    list_w = [np.asarray(w_, dtype=np.float64) for w_ in list_w]

    # 1D grids of internal coordinates, must be the same as used for the KEO

    list_r, list_jac = _map_grids(x_to_r_map, list_x)

    for i in range(3):
        if len(list_r[i]) != len(pseudo.grids[i]) or not np.allclose(
            list_r[i], pseudo.grids[i], rtol=0, atol=1e-10
        ):
            raise ValueError(
                f"KEO and quadrature have different grids for coordinate {i}"
            )

    # product basis quanta

    quanta = np.array(
        [elem for elem in itertools.product(*list_q) if select_quanta(elem)]
    )
    nq = quanta.max(axis=0) + 1

    # 1D basis functions and their derivatives with respect to r,
    # tabulated on 1D grids and multiplied by sqrt(weight)

    phi, dphi = [], []
    for psi, x_, w_, jac, n in zip(
        list_psi, list_x, list_w, list_jac, map(np.arange, nq)
    ):
        f = jax.vmap(psi, in_axes=(0, None))(x_, n)
        df = jax.vmap(jax.jacfwd(psi, argnums=0), in_axes=(0, None))(x_, n)
        phi.append(np.asarray(f) * np.sqrt(w_)[:, None])
        dphi.append(np.asarray(df) * np.sqrt(w_)[:, None] / jac[:, None])

    # KEO product matrix elements

    def tables(deriv=None):
        return [dphi[i] if i == deriv else phi[i] for i in range(3)]

    keo_me = _sop_me(pseudo, phi, phi, quanta, quanta)

    for a in range(3):
        for b in range(a, 3):
            m = 0.5 * _sop_me(gvib[a, b], tables(a), tables(b), quanta, quanta)
            keo_me += m if a == b else m + m.T

    return keo_me


if __name__ == "__main__":

    ncoo = 3
    masses = np.array([15.990526, 1.00727647, 1.00727647])

    # number of basis quanta for each mode
    nmax = [30, 30, 60]
    pmax = 24  # basis: 2 * (n1 + n2) + n3 <= pmax

    # number of one-dimensional quadrature points for each mode
    npoints = [40, 40, 100]

    # one-dimensional basis functions for each mode
    list_psi = [hermite, hermite, legendre]

    # one-dimensional quadratures for each mode
    x1, w1 = hermgauss(npoints[0])
    x2, w2 = hermgauss(npoints[1])
    z3, w3 = leggauss(npoints[2])
    w1 /= np.exp(-(x1**2))
    w2 /= np.exp(-(x2**2))
    x3, w3 = np.arccos(z3)[::-1], w3[::-1]  # ascending order, needed by keosop
    list_x = (x1, x2, x3)
    list_w = (w1, w2, w3)

    # coordinate mapping
    # r1, r2: linear, for Hermite functions of x
    # theta:  theta = x, for Legendre functions of cos(x)
    lin_a = np.array([0.09560812, 0.09560812, 1.0])
    lin_b = np.array([0.95786419, 0.95786419, 0.0])
    x_to_r_map = lambda x: lin_a * x + lin_b

    # compute KEO in sum-of-products form
    grids = [np.asarray(a * x + b) for a, b, x in zip(lin_a, lin_b, list_x)]
    keo_sop = keo(grids, masses, internal_to_cartesian, cartesian_to_internal)

    # compute product matrix elements of KEO
    me = keo_matelem(
        list_psi,
        list_x,
        list_w,
        [np.arange(nmax[i]) for i in range(ncoo)],
        select_quanta=lambda q: np.sum(q * np.array([2, 2, 1])) <= pmax,
        x_to_r_map=x_to_r_map,
        keo=keo_sop,
    )
    print(me)
