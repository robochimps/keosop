"""Kinetic energy operator (KEO) of an XY2-type molecule in sum-of-products form, using keosop.

Coordinates are (r1, r2, theta), defined in coords.py, and theta = 0 corresponds to the linear molecule.
Keosop gives the KEO for wavefunctions normalised with dr1*dr2*dtheta

    T = 1/2 sum_ij p_i G_ij p_j + U

U and the rotational G_zz diverge as 1/sin(theta)^2 at theta -> 0.
With psi = sqrt(sin(theta)) * phi, where phi is normalised with dr1*dr2*sin(theta)*dtheta,
as for Legendre functions P_n(cos(theta)), it cancels against G_theta,theta because

    G_theta,theta / 8 + sin(theta)^2 U -> 0 at theta -> 0 and pi
"""

import numpy as np
from keosop.sing.gmat import Gmat
from keosop.sing.sumprod import SumProd
from numpy.polynomial import Polynomial
from numpy.polynomial import polynomial as P
from scipy import constants

# converts G-matrix to cm^-1 units
G_to_invcm = (
    constants.value("Planck constant")
    * constants.value("Avogadro constant")
    * 1e16
    / (4.0 * np.pi**2 * constants.value("speed of light in vacuum"))
    * 1e5
)

SIN2 = Polynomial([1, 0, -1])  # sin(theta)^2 as polynomial in cos(theta)


def _builder(grids, masses, internal_to_cartesian, cartesian_to_internal):
    return Gmat(
        grids,
        masses,
        internal_to_cartesian,
        cartesian_to_internal,
        trace_singularities=True,
        singularity_coo=(2,),
        singularity_kinds=("sin",),
    )


def _absorb(sop):
    """Multiplies the traced prefactors back into the 1D arrays and converts to cm^-1,
    for the elements where they are not real singularities.

    Use this for everything except U and G_zz.
    """
    sop = sop.absorb_selected_protected(lambda k, kind, power: True)
    return (sop * G_to_invcm).collect_final_terms(zero_tol=1e-14)


def _theta_polynomials(sop, sin2=False, max_degree=8, tol=1e-7):
    """Fits each theta-dependent part of SOP, multiplied by a prefactor (sin(theta)^2 if `sin2`)
    as a polynomial in cos(theta)
    """
    theta = sop.grids[2]
    z = np.cos(theta)
    out = []

    for (f1, f2, f3), protected in zip(sop.terms, sop.protected):
        power = sum(p for _, _, p in protected) + (2 if sin2 else 0)
        f3 = f3 * np.sin(theta) ** power

        for degree in range(max_degree + 1):
            p = P.polyfit(z, f3, degree)

            if np.abs(P.polyval(z, p) - f3).max() <= tol * np.abs(f3).max():
                break

        else:
            raise ValueError("theta factor is not a polynomial in cos(theta)")

        out.append([f1, f2, Polynomial(p)])
    return out


def _to_sop(terms, grids, protected=()):
    """Puts polynomials back on grid (reverse of _theta_polynomials)"""
    z = np.cos(grids[2])
    terms = [[f1, f2, p(z) * np.ones_like(z)] for f1, f2, p in terms]
    sop = SumProd(terms, protected=[protected] * len(terms), grids=grids)
    return sop.collect_final_terms(zero_tol=1e-14)


def _split_sin2(sop):
    """Separates real from false singularities.

    If sin(theta)^2 * sop (expanded as polynomial in cos(theta)) divided by sin(theta)^2
    has the remainder linear in cos(theta), then the factor is truly singular
    """
    regular, singular = [], []
    for f1, f2, p in _theta_polynomials(sop * G_to_invcm, sin2=True):
        quotient, remainder = divmod(p, SIN2)
        regular.append([f1, f2, quotient])
        singular.append([f1, f2, remainder])
    return regular, singular


def _sin_volume_pseudo(pseudo, gvib):
    """Pseudopotential for basis functions psi normalised with dr1*dr2*sin(theta)*dtheta

    With psi = sqrt(sin(theta)) * phi, the KEO becomes

        <phi|T|phi'> = 1/2 sum_ij <d_i phi|G_ij|d_j phi'> + <phi|Uphi|phi'>
        Uphi = U + G/8 + G/(8 sin(theta)^2) - 1/4 (dG/dtheta) cot(theta),

    with G = G_theta,theta, which has no singularity.
    G_r,theta would add -1/4 cot(theta) dG_r,theta/dr, which is zero because G_r1,theta
    does not depend on r1, and G_r2,theta does not depend on r2
    """
    grids = pseudo.grids
    for k in (0, 1):
        for term in gvib[k, 2].terms:
            if np.ptp(term[k]) > 1e-10 * np.abs(term[k]).max():
                raise NotImplementedError(f"G_r{k + 1},theta depends on r{k + 1}")

    g = _theta_polynomials(gvib[2, 2])
    regular, singular = _split_sin2(pseudo)

    # the 1/sin(theta)^2 parts of U and of G/(8 sin(theta)^2) have to cancel
    u_sing = evaluate(_to_sop(singular, grids))
    g_sing = evaluate(
        _to_sop([[f1, f2, divmod(p, SIN2)[1] / 8] for f1, f2, p in g], grids)
    )
    residual = np.abs(u_sing + g_sing).max() / np.abs(g_sing).max()

    if residual > 1e-6:
        raise ValueError(
            "The 1/sin(theta)^2 singularity of the pseudopotential does not cancel, "
            f"relative residual {residual:.1e}"
        )

    z = Polynomial([0, 1])
    extra = [
        [f1, f2, p / 8 + divmod(p, SIN2)[0] / 8 + z * p.deriv() / 4] for f1, f2, p in g
    ]
    return _to_sop(regular + extra, grids)


def evaluate(sop):
    """Evaluates `sop` on the direct-product grid (r1, r2, theta), including prefactors"""
    values = 0.0
    for f1, f2, f3 in terms_with_prefactors(sop):
        values = values + np.einsum("a,b,c->abc", f1, f2, f3)
    return values


def terms_with_prefactors(sop):
    """1D arrays of every term, multiplied by the separated prefactors, such as 1/sin(theta)^2"""
    return sop.absorb_selected_protected(lambda k, kind, power: True).terms


def is_zero(sop, tol=1e-12):
    return all(any(np.abs(f).max() <= tol for f in term) for term in sop.terms)


def keo(grids, masses, internal_to_cartesian, cartesian_to_internal, sin_volume=True):
    """KEO in cm^-1 on 1D grids of (r1, r2, theta)

    With `sin_volume=True`, the KEO is for basis functions phi normalised
    with dr1*dr2*sin(theta)*dtheta, such as Legendre functions P_n(cos(theta)),
    otherwise for phi normalised with dr1*dr2*dtheta, such as Hermite functions of theta.
    In both cases the matrix elements are

        <phi|T|phi'> = 1/2 sum_ij <d_i phi|G_ij|d_j phi'> + <phi|U|phi'>

    Returns keosop SumProd objects:
    - gvib   (3, 3)  vibrational (r1, r2, theta)
    - grovib (3, 3)  rotational (x, y, z) - vibrational (r1, r2, theta)
    - grot   (3, 3)  rotational (x, y, z), where G_zz has the prefactor 1/sin(theta)^2
        separated, in the attribute `protected` of SumProd
    - pseudo         pseudopotential U
    """
    builder = _builder(grids, masses, internal_to_cartesian, cartesian_to_internal)
    gvib, grovib, grot = builder.run(return_rot=True)
    pseudo = builder.build_pseudopotential_fdf(fdf_step=0.001)

    absorb = np.vectorize(_absorb, otypes=[object])
    regular, singular = _split_sin2(grot[2, 2])
    gvib, grovib, grot = absorb(gvib), absorb(grovib), absorb(grot)

    regular = _to_sop(regular, grids)
    singular = _to_sop(singular, grids, protected=((2, "sin", -2.0),))
    grot[2, 2] = singular if is_zero(regular) else regular + singular

    pseudo = _sin_volume_pseudo(pseudo, gvib) if sin_volume else _absorb(pseudo)
    return gvib, grovib, grot, pseudo


def gvib_diagonal(q, masses, internal_to_cartesian, cartesian_to_internal):
    """Diagonal of the vibrational G-matrix (cm^-1) at one geometry q = (r1, r2, theta)"""
    # three points per coordinate, with q in the middle
    grids = [q_ + np.array([-0.01, 0.0, 0.01]) for q_ in np.asarray(q)]
    gvib = _builder(grids, masses, internal_to_cartesian, cartesian_to_internal).run()
    return np.array([gvib[i, i].evaluate((1, 1, 1)) for i in range(3)]) * G_to_invcm
