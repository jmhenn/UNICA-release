"""Line differential equations dI/dt = A(t) I with A in Q(t)^(N x N).

A LineDE stores A exactly as  A(t) = P(t) / q(t)  with a scalar polynomial q (the least
common multiple of the reduced denominators) and a matrix polynomial P.  Everything is
over Q (python-flint fmpq_poly); the value of eps has been substituted before.

Reading DE files and restricting a multivariate system to a line is done in unica.io.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import flint
import numpy as np
from scipy.sparse.csgraph import connected_components

from .expr import Rat, to_fmpq

__all__ = ["LineDE", "rescaling", "rescaled", "line_de_from_rat", "SingularPoint"]


def _frac(x) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    q = to_fmpq(x)
    return Fraction(int(q.p), int(q.q))


def _poly_lcm(a: flint.fmpq_poly, b: flint.fmpq_poly) -> flint.fmpq_poly:
    g = a.gcd(b)
    return (a * b) // g


@dataclass
class SingularPoint:
    """A root of q(t).  `exact` is a Fraction for rational roots, else None."""
    value: complex            # double-precision position (for path planning)
    exact: Fraction | None
    factor: flint.fmpq_poly    # irreducible factor of q with this root
    order: int                 # multiplicity of the factor in q (pole order bound)
    index: int = 0             # number of this root among factor.complex_roots()

    @property
    def is_real(self) -> bool:
        """Exact statement: flint certifies real roots and returns them with imaginary part
        exactly zero; a root that is not real has a non-zero imaginary part, however small."""
        return self.exact is not None or self.value.imag == 0

    def center(self) -> flint.acb:
        """Position as an acb at the current flint precision (`value` is only a double)."""
        if self.exact is not None:
            return flint.acb(flint.fmpq(self.exact.numerator, self.exact.denominator)).mid()
        roots = [z[0] if isinstance(z, tuple) else z for z in self.factor.complex_roots()]
        return roots[self.index].mid()

    def label(self) -> str:
        if self.exact is not None:
            return str(self.exact)
        return f"{self.value.real:.12g}{self.value.imag:+.12g}i"


@dataclass
class LineDE:
    """dI/dt = P(t)/q(t) I on a line through the base point (t = 0)."""
    n: int
    q: flint.fmpq_poly
    P: list                    # P[k] = list of N x N fmpq matrices (as nested lists of fmpq) of t^k
    masters: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ---------------------------------------------------------------- basic data
    @property
    def degP(self) -> int:
        return len(self.P) - 1

    def singular_points(self, dps: int = 60) -> list[SingularPoint]:
        """All finite singular points (roots of q), exact where rational."""
        pts = []
        _, facs = self.q.factor()
        for f, e in facs:
            if f.degree() == 1:
                c = f.coeffs()
                r = Fraction(-int(c[0].p) * int(c[1].q), int(c[0].q) * int(c[1].p))
                pts.append(SingularPoint(complex(float(r)), r, f, e))
            else:
                old = flint.ctx.dps
                flint.ctx.dps = dps
                try:
                    for k, z in enumerate(f.complex_roots()):
                        z = z[0] if isinstance(z, tuple) else z
                        im = z.imag.mid().__float__()
                        if im == 0 and not z.imag == 0:
                            raise ValueError(f"root {z} of {f}: imaginary part too small for a double")
                        pts.append(SingularPoint(complex(z.real.mid().__float__(), im), None, f, e, k))
                finally:
                    flint.ctx.dps = old
        pts.sort(key=lambda p: (abs(p.value), p.value.real, p.value.imag))
        return pts

    def check_base_point(self):
        if self.q(0) == 0:
            raise ValueError("t = 0 (the base point) is a singular point of the line DE")


# --------------------------------------------------------------------- scales
def rescaling(de: LineDE) -> list:
    """Integers d such that the entries of 2^(-d_i) A_ij 2^(d_j) are of comparable size: least squares for
    log2 |A_ij| + d_j - d_i over the non-zero entries, iteratively reweighted so that large entries count more.
    The size of A_ij is the largest value of |P_ij(t)/q(t)| r(t) at sample points t between and beyond the
    singular points, r the distance to the nearest of them.  The median of d is 0 on every connected part."""
    n = de.n
    pts = [p.value for p in de.singular_points()]
    radii = sorted({abs(z) for z in pts} | {1.0})
    grid = [0.5 * radii[0]] + [0.5 * (a + b) for a, b in zip(radii, radii[1:])] + [2 * radii[-1]]
    ts = [s * r * np.exp(0.7j * (1 + k % 3)) for k, r in enumerate(grid) for s in (1, -1)][:24]
    with np.errstate(divide="ignore"):
        L = np.array([[[_log2(x) for x in row] for row in Pk] for Pk in de.P])           # degree, i, j
    top = np.where(np.isfinite(L), L, -np.inf).max(axis=0)
    support = np.isfinite(top)
    shift = np.where(support, top, 0.0)
    C = np.array([[[math.copysign(2.0 ** max(-1000.0, l - s), x) if x != 0 else 0.0 for x, l, s in zip(rx, rl, rs)]
                   for rx, rl, rs in zip(Pk, Lk, shift)] for Pk, Lk in zip(de.P, L)])
    lq = [_log2(c) for c in de.q.coeffs()]
    q = [math.copysign(2.0 ** (l - max(lq)), c) if c != 0 else 0.0 for l, c in zip(lq, de.q.coeffs())]
    size = np.full((n, n), -np.inf)
    for t in ts:
        with np.errstate(divide="ignore"):
            value = np.log2(np.abs(np.tensordot(t ** np.arange(len(C)), C, 1)))
        rest = math.log2(min([abs(t - z) for z in pts] or [1.0])) - math.log2(abs(sum(c * t ** k for k, c in enumerate(q)))) - max(lq)
        size = np.maximum(size, value + shift + rest)
    I, J = np.nonzero(support & np.isfinite(size) & ~np.eye(n, dtype=bool))
    if not len(I):
        return [0] * n
    b, d, w = size[I, J], np.zeros(n), np.ones(len(I))
    for _ in range(12):
        K = np.zeros((n, n))                                 # normal equations of  d_i - d_j = b_ij
        np.add.at(K, (I, I), w); np.add.at(K, (J, J), w)
        np.add.at(K, (I, J), -w); np.add.at(K, (J, I), -w)
        r = np.zeros(n)
        np.add.at(r, I, w * b); np.add.at(r, J, -w * b)
        d = np.linalg.lstsq(K, r, rcond=1e-10)[0]
        x = b - d[I] + d[J]
        w = 0.2 * w + 0.8 * np.exp2(np.clip(0.5 * (x - np.median(x)), -6, 6))
    _, part = connected_components(support | support.T, directed=False)
    for p in range(part.max() + 1):
        d[part == p] -= np.median(d[part == p])
    return [int(round(x)) for x in d]


def _log2(x) -> float:
    return -math.inf if x == 0 else _log2_int(int(x.p)) - _log2_int(int(x.q))


def _log2_int(k: int) -> float:
    k = abs(k)
    s = max(0, k.bit_length() - 60)
    return math.log2(k >> s) + s


def rescaled(de: LineDE, d) -> LineDE:
    """The equation of J = diag(2^(-d_i)) I (exact)."""
    f = [[flint.fmpq(2) ** (dj - di) for dj in d] for di in d]
    P = [[[x * y if x != 0 else x for x, y in zip(row, fr)] for row, fr in zip(Pk, f)] for Pk in de.P]
    return LineDE(de.n, de.q, P, de.masters, dict(de.meta))


# --------------------------------------------------------------------- builder
def line_de_from_rat(A, masters=None, meta=None) -> LineDE:
    """Build a LineDE from an N x N matrix of rational functions of t (unica.expr.Rat or
    rational numbers)."""
    n = len(A)
    one = flint.fmpq_poly([1])
    q = one
    ent = {}
    for i in range(n):
        if len(A[i]) != n:
            raise ValueError("A is not square")
        for j in range(n):
            e = A[i][j]
            if not isinstance(e, Rat):
                e = Rat.const(e)
            if e.is_zero():
                continue
            ent[(i, j)] = e
            if e.den.degree() > 0:
                q = _poly_lcm(q, e.den)
    q = q / q.leading_coefficient()
    deg, polys = 0, {}
    for (i, j), e in ent.items():
        pij = e.num * (q // e.den)
        polys[(i, j)] = pij
        deg = max(deg, pij.degree())
    zero = flint.fmpq(0)
    P = [[[zero] * n for _ in range(n)] for _ in range(deg + 1)]
    for (i, j), pij in polys.items():
        for k, c in enumerate(pij.coeffs()):
            P[k][i][j] = c
    de = LineDE(n=n, q=q, P=P, masters=list(masters or []), meta=dict(meta or {}))
    de.check_base_point()
    return de
