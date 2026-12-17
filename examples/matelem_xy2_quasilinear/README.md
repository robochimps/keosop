# KEO matrix elements for a quasi-linear water (H2O) molecule

This example computes the vibrational matrix elements of the KEO for an XY2-type molecule in valence coordinates, using a basis that remains valid at the linear geometry.
The KEO is built in sum-of-products form, so all matrix elements reduce to products of one-dimensional quadratures.
The parameters in the script are for water.

## Running the example

With `keosop` installed, run the script from this folder:

```bash
python matelem_xy2.py
```

It computes the KEO matrix elements in cm$^{-1}$.

## Files

- [matelem_xy2.py](matelem_xy2.py): main script, sets up the basis, quadratures and KEO, and computes the matrix elements.
- [keo_xy2.py](keo_xy2.py): builds the KEO with `keosop` and cancels the singularity at the linear geometry.
- [coords_xy2.py](coords_xy2.py): internal-to-Cartesian and Cartesian-to-internal coordinate transformations.
- [primbas.py](primbas.py): normalised Hermite functions and Legendre polynomials, with derivatives that work with JAX.

## Method

**Coordinates.** The coordinates are the two bond lengths $r_1$, $r_2$ (in Å) and the angle $\theta$, defined as $\pi$ minus the Y-X-Y valence angle, so that $\theta=0$ corresponds to the linear molecule.

**Singularity.** For wavefunctions $\psi$ normalised with $dr_1\,dr_2\,d\theta$, the pseudopotential $U$ diverges as $1/\sin^2\theta$ at the linear geometry.
The example uses instead

$$
\psi = \sqrt{\sin\theta}\,\phi,
$$

where $\phi$ is normalised with $dr_1\,dr_2\,\sin\theta\,d\theta$.
The terms produced by this substitution cancel the divergence, because $G_{\theta\theta}/8+\sin^2\theta\,U\to 0$ at $\theta\to 0$ and $\pi$.

**Matrix elements.** The computed matrix elements are

$$
\langle\phi|T|\phi'\rangle = \frac{1}{2}\sum_{ij}\langle\partial_i\phi|G_{ij}|\partial_j\phi'\rangle + \langle\phi|U_\phi|\phi'\rangle.
$$

Since $G_{ij}$ and $U_\phi$ are sums of products of one-dimensional factors, and the basis functions are products too, every term is a product of three one-dimensional integrals.

**Basis and quadrature.**

| Coordinate | Basis functions | Quadrature | Points |
| --- | --- | --- | --- |
| $r_1$, $r_2$ | Hermite functions of $x$, with $r = ax+b$ | Gauss-Hermite | 40 each |
| $\theta$ | Legendre polynomials $P_n(\cos\theta)$ | Gauss-Legendre in $\cos\theta$ | 100 |

The product basis includes all functions with $2(n_1+n_2)+n_3\le P_\text{max}$.

## Adapting the example

The settings are in the `__main__` block of [matelem_xy2.py](matelem_xy2.py):

| Variable | Meaning |
| --- | --- |
| `masses` | Masses in atomic mass units, in the order X, Y1, Y2 |
| `nmax`, `pmax` | Basis size for each coordinate, and the limit on $P_\text{max}$ |
| `npoints` | Number of quadrature points for each coordinate |
| `lin_a`, `lin_b` | Parameters $a$ and $b$ of the linear mapping from $x$ to each coordinate |
