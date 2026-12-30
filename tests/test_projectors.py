"""Projectors on exponent classes that lie close together (small eps) must be idempotent."""
from fractions import Fraction

import flint
import pytest
from flint import acb, acb_mat

from unica.classes import census
from unica.speed import configure
from unica.transport import maxabs, precision


@pytest.mark.parametrize("eps", [Fraction(-1, 1000), Fraction(-1, 7919), Fraction(-5, 89)])
@pytest.mark.parametrize("size", [1, 2, 3])
def test_idempotent(eps, size, monkeypatch):
    """Loop matrix with the classes a = -4 ... 4, a = 0 with a Jordan block of the given size.  With many close classes
    the product over all of them is small before its power reaches the length of the block."""
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    configure("projectors=1")
    with precision(30):
        exponents = [0] * size + [a for a in range(-4, 5) if a]
        n = len(exponents)
        D = acb_mat(n, n)
        for i, a in enumerate(exponents):
            D[i, i] = (2 * acb.pi() * acb(0, 1) * a * flint.fmpq(eps.numerator, eps.denominator)).exp()
            if i + 1 < size:
                D[i, i + 1] = acb(1)
        S = acb_mat([[acb(1 if i == j else (i * j + 1) % 3 if j == i + 1 else 0) for j in range(n)] for i in range(n)])
        L = S.transpose() * S
        cen = census((L * D * L.inv()).mid(), eps, dps=30)
        assert {c.a: (c.mult, c.log_order) for c in cen.classes} == {a: (size, size - 1) if a == 0 else (1, 0) for a in exponents}
        for c in cen.classes:
            assert maxabs((c.proj * c.proj - c.proj).mid()) < 1e-20 * max(1, maxabs(c.proj)) ** 2
    configure()
