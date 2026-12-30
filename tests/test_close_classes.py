"""Projectors when the exponent classes lie close together (small |eps|)."""
from fractions import Fraction

import flint
import pytest
from flint import acb_mat

from unica import classes as C
from unica.speed import options
from unica.transport import precision

EPS = Fraction(-1, 1000)
BLOCKS = [(-7, 1), (-7, 1), (-6, 3), (-6, 2), (-5, 2), (-3, 1), (0, 1), (0, 1), (2, 1)]     # (a, length of the Jordan block)


def _matrix():
    """M = S J S^-1 with the blocks above (superdiagonal of the size of eps) and the exact projectors."""
    n = sum(l for _, l in BLOCKS)
    J, lab, k = acb_mat(n, n), [], 0
    for a, l in BLOCKS:
        for i in range(l):
            J[k, k] = C.exact_mu(a, Fraction(0), EPS)
            if i:
                J[k - 1, k] = flint.acb(EPS.numerator) / EPS.denominator
            lab.append(a)
            k += 1
    L = acb_mat([[1 if i == j else ((3 * i + 5 * j) % 5 - 2 if i > j else 0) for j in range(n)] for i in range(n)])
    U = acb_mat([[1 if i == j else ((2 * i + 7 * j) % 3 - 1 if i < j else 0) for j in range(n)] for i in range(n)])
    S = L * U
    inv = S.inv()
    return (S * J * inv).mid(), {a: (S * acb_mat([[int(i == j and lab[i] == a) for j in range(n)] for i in range(n)]) * inv).mid()
                                 for a in set(lab)}


@pytest.mark.parametrize("dps", [16, 30, 40, 50])
@pytest.mark.parametrize("polynomials", [0, 1])
def test_close_classes(dps, polynomials):
    old = options.projectors
    options.projectors = polynomials
    try:
        with precision(dps):
            M, exact = _matrix()
            cen = C.census(M, EPS, dps=dps)
    finally:
        options.projectors = old
    assert {c.a: (c.mult, c.log_order) for c in cen.classes} == {-7: (2, 0), -6: (5, 2), -5: (2, 1), -3: (1, 0), 0: (2, 0), 2: (1, 0)}
    for c in cen.classes:
        P = exact[int(c.a)]
        assert C.maxabs((c.proj - P).mid()) < 10.0 ** (-dps + 3) * C.maxabs(P) ** 2
