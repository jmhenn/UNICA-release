"""Transport, loops, Laurent moments and error estimates against closed forms and against a plain
Taylor recurrence for P/q (the reference implementation, in this file)."""
import math
from fractions import Fraction

import flint
import numpy as np
import pytest
from flint import acb, acb_mat, arb, fmpq

from unica import kernel
from unica.classes import census
from unica.io import line_de_from_dict
from unica.speed import options
from unica.kernel import SeriesKernel
from unica.linalg import identity, to_numpy
from unica.paths import route_to
from unica.transport import Transporter, maxabs, precision

EPS = Fraction(-1, 1000)


def de_of(A, eps="-1/1000"):
    return line_de_from_dict({"var": "t", "masters": [f"m{i}" for i in range(len(A))], "A": A}, params={"eps": eps})


GAUSS = [["0", "1/(t-1)"], ["(1+eps)*(-eps)/(2-t)", "(-(1-2*eps) + (t-1))/((t-1)*(2-t))"]]
# poles of order 1, 2, 3, a complex pair, a polynomial part
MIXED = [["eps/(t-3)^2+1/(t-1)", "t", "1/(t^2+t+5)"], ["0", "2*eps/(t+2)^3+t^2", "3/(t-3)"],
         ["1/(t^2+t+5)", "0", "eps*t/(t^2+t+5)+1/(t-2)"]]


def reference_step(de, c: acb, h: acb) -> acb_mat:
    """q(c+u) Y' = P(c+u) Y with Y(c) = 1, summed at c + h."""
    n, prec = de.n, flint.ctx.prec
    P = [acb_mat([[acb(x) for x in r] for r in M]) for M in de.P]
    q = [acb(x) for x in de.q.coeffs()]
    for C in (P, q):
        for i in range(len(C) - 1):
            for k in range(len(C) - 2, i - 1, -1):
                C[k] = C[k] + c * C[k + 1]
    Y, S, hk = [identity(n)], identity(n), acb(1)
    for k in range(4 * prec):
        acc = acb_mat(n, n)
        for j in range(min(k, len(P) - 1) + 1):
            acc = acc + P[j] * Y[k - j]
        for j in range(1, min(k, len(q) - 1) + 1):
            acc = acc - Y[k + 1 - j] * (q[j] * (k + 1 - j))
        Y.append((acc * (1 / (q[0] * (k + 1)))).mid())
        hk = (hk * h).mid()
        S = (S + Y[-1] * hk).mid()
        if k > 10 and maxabs(Y[-1]) * abs(complex(hk)) < 2.0 ** (-prec):
            return S
    raise AssertionError("no convergence")


def reference(de, vertices, ratio=0.3):
    Y = identity(de.n)
    sing = [p.value for p in de.singular_points()]
    for a, b in zip(vertices[:-1], vertices[1:]):
        a, b = (acb(complex(z).real, complex(z).imag) for z in (a, b))
        m = max(1, math.ceil(max(abs(complex(b - a)) / (ratio * min(abs(complex(a + (b - a) * x / 40) - s) for s in sing))
                                 for x in range(41))))
        for i in range(m):
            Y = (reference_step(de, (a + (b - a) * i / m).mid(), ((b - a) / m).mid()) * Y).mid()
    return Y


# ----------------------------------------------------------------------------------- the kernel
@pytest.mark.parametrize("A", [GAUSS, MIXED])
@pytest.mark.parametrize("c, h", [(0, 0.3), (0.1, -0.2), (0.25 + 0.1j, 0.1 - 0.2j), (0.3j, 0.3)])
def test_series_against_recurrence(A, c, h):
    de = de_of(A)
    with precision(40) as prec:
        s = SeriesKernel(de, prec).run(acb(complex(c).real, complex(c).imag), acb(complex(h).real, complex(h).imag), radius=1)
    with precision(60):
        c, h = acb(complex(c).real, complex(c).imag), acb(complex(h).real, complex(h).imag)
        for S, x in ((s.plus, h), (s.minus, -h)):
            d = np.abs(to_numpy((S - reference_step(de, c, x)).mid()))
            assert d.max() < 1e-45
            assert (d <= s.err).all()


# 14 masters, few non-zero coefficients: the sparse product is chosen without being asked for
CHAIN = [["eps/(t-3)+2*eps/(t+2)" if i == j else "1/(t-3)^2" if j == i - 1 and i % 3 == 0 else "eps/(t^2+t+5)" if j == i - 1
          else "0" for j in range(14)] for i in range(14)]


@pytest.mark.parametrize("A", [GAUSS, MIXED, CHAIN])
@pytest.mark.parametrize("c, h", [(0.1, -0.2), (0.25 + 0.1j, 0.1 - 0.2j)])
def test_sparse_and_dense_products_give_the_same_integers(A, c, h, monkeypatch):
    de, out, calls = de_of(A), [], []
    c, h = (acb(complex(x).real, complex(x).imag) for x in (c, h))
    product = kernel._sparse_product
    monkeypatch.setattr(options, "compiled", 0)              # the two products of the Python loop
    monkeypatch.setattr(kernel, "_sparse_product", lambda *a: calls.append(1) or product(*a))
    default = kernel.SPARSE_DENSITY
    with precision(40) as prec:
        for density in (0, 2, default):                 # dense, sparse, the rule in use
            monkeypatch.setattr(kernel, "SPARSE_DENSITY", density)
            calls.clear()
            s = SeriesKernel(de, prec).run(c, h, radius=1, weights=lambda K: [[acb(1) / (k + 1) for k in range(K)]])
            out.append((s, len(calls)))
    (dense, n0), (sparse, n1), (_, n2) = out
    assert n0 == 0 and n1 > 0 and (n2 > 0) == (A is CHAIN)
    n = de.n
    for s, _ in out[1:]:
        assert (s.order, s.bits) == (dense.order, dense.bits) and (s.err == dense.err).all()
        for X, Y in zip([s.plus, s.minus, *s.sums], [dense.plus, dense.minus, *dense.sums]):
            for i in range(n):
                for j in range(n):
                    x, y = X[i, j], Y[i, j]
                    assert x.real.mid().man_exp() == y.real.mid().man_exp() and x.imag.mid().man_exp() == y.imag.mid().man_exp()


@pytest.mark.parametrize("power", [1, 2])
def test_partial_fractions_with_cancellations(power):
    """Numerators that nearly vanish at the poles +-sqrt(2): the program notices the loss and uses more bits."""
    a, b = 1, 1
    for _ in range(200):                                  # a/b -> sqrt(2), |a - b sqrt(2)| = 1/(a + b sqrt(2))
        a, b = a + 2 * b, a + b
    de = de_of([[f"({b}*t-{a})/(t^2-2)^{power}"]])
    good = kernel.partial_fractions(de, 6000, 5000)[0]
    poles = kernel.partial_fractions(de, 100, 90)[0]
    assert len(poles) == len(good) == 2
    with precision(500):
        for x, y in zip(poles, good):
            for u, v in zip(x.levels, y.levels):
                assert u.keys() == v.keys()
                assert all(abs(u[k] / v[k] - 1) < arb(2) ** -80 for k in u)


def test_partial_fractions_refused(monkeypatch):
    monkeypatch.setattr(kernel, "MORE_BITS", (0,))
    a, b = 1, 1
    for _ in range(200):
        a, b = a + 2 * b, a + b
    with pytest.raises(kernel.KernelError, match="accurately"):
        kernel.partial_fractions(de_of([[f"({b}*t-{a})/(t^2-2)"]]), 100, 90)


def test_apparent_singularities_are_recognised():
    # m1 = (t - 1) f, f constant: apparent; eps/(t-2): true; residue 1 with a logarithm: true
    A = [["1/(t-1)", "0", "0"], ["0", "eps/(t-2)", "0"], ["0", "0", "0"]]
    with precision(30):
        tr = Transporter(de_of(A))
        assert tr.apparent == [1] and tr.true == [2]
        # y0' = y0/(t-1) + y2 with y2 constant: (t-1) log(t-1)
        B = [["1/(t-1)", "0", "1"], ["0", "0", "0"], ["0", "0", "0"]]
        assert Transporter(de_of(B)).true == [1]
        # residue -1: a pole
        assert Transporter(de_of([["-1/(t-1)"]])).true == [1]


def test_step_across_an_apparent_singularity():
    """m0 = (t-1) f + ..., path straight through t = 1: closed form."""
    de = de_of([["1/(t-1)", "0"], ["0", "eps/(t-4)"]])
    with precision(40):
        tr = Transporter(de)
        P = tr.propagate([0, 0.9, 1 + 0.1j, 1.1, 2])
        assert len(P.path) == 2                                          # the detour is not needed
        assert abs(complex(P.T[0, 0] + 1)) < 1e-45                       # (2-1)/(0-1)
        ex = (acb(fmpq(-1, 1000)) * acb(0.5).log()).exp()
        assert abs(complex(P.T[1, 1] - ex)) < 1e-45


# ----------------------------------------------------------------------------------- paths
@pytest.mark.parametrize("A", [GAUSS, MIXED])
def test_paths_against_reference(A):
    de = de_of(A)
    path = [0, 0.7, 1 + 0.3j, 1.4, 1.5 + 0.2j]
    with precision(55):
        R = reference(de, path)
    with precision(40):
        P = Transporter(de).propagate(path)
        d = np.abs(to_numpy((P.T - R).mid()))
        assert (d <= P.err).all() and P.error < 1e-42
        tr = Transporter(de)
        assert tr.det_error(path, P.T) < 1e-42
        assert tr.det_error(path, P.T * 2) > 0.1
        back = tr.fundamental(path[::-1])
        assert maxabs((back * P.T - identity(de.n)).mid()) < 1e-40


def test_simplify_keeps_the_homotopy_class():
    de = de_of([["eps/(t-1)", "0"], ["0", "eps/(t-2)"]])
    with precision(40):
        tr = Transporter(de)
        for side in (1, -1):
            T = tr.fundamental([0, 0.9, 1 + 0.1j * side, 1.1, 1.5])
            # 1 passes above (below) t = 1: log(1-t) -> log|1-t| - (+) i pi
            ex = (acb(fmpq(-1, 1000)) * (acb(0.5).log() - acb(0, side) * arb.pi())).exp()
            assert abs(complex(T[0, 0] - ex)) < 1e-45
        # a full turn is not removed
        T = tr.fundamental([0, 1 - 0.5j, 1.5, 1 + 0.5j, 0.5, 1 - 0.5j, 0])
        ex = (acb(fmpq(-1, 1000)) * acb(0, 2) * arb.pi()).exp()
        assert abs(complex(T[0, 0] - ex)) < 1e-45


def test_shared_steps_are_cached():
    with precision(30):
        tr = Transporter(de_of(GAUSS))
        a = tr.fundamental([0, 0.6])
        n = tr.nsteps
        assert maxabs((tr.fundamental([0, 0.6]) - a).mid()) == 0 and tr.nsteps == n


def test_step_segment_along():
    de = de_of(GAUSS)
    with precision(40):
        tr = Transporter(de)
        Y = acb_mat([[1, 2], [3, 5]])
        S = tr.step(Y, acb(0), acb(0.25))
        assert maxabs((S - tr.segment(Y, acb(0), acb(0.25))).mid()) < 1e-44
        assert maxabs((S - tr.along(Y, [0, 0.25])).mid()) < 1e-44
        with pytest.raises(ValueError):
            tr.step(Y, acb(0), acb(0.99))
        with pytest.raises(ValueError):
            tr.fundamental([0, 1])


def test_close_singular_points_are_refused():
    """Review L2: t = 1 and t = 1 + 1e-20 cannot be separated by double-precision paths."""
    with precision(30):
        with pytest.raises(ValueError, match="cannot be separated"):
            Transporter(de_of([["eps/(t-1)-2*eps/(t-1-1/10^20)", "0"], ["0", "0"]]))


# ----------------------------------------------------------------------------------- loops
@pytest.mark.parametrize("target, side", [(1, 1), (2, 1), (2, -1), ("inf", 1)])
def test_loop_against_polygon(target, side):
    de = de_of(GAUSS)
    sing = [p.value for p in de.singular_points()]
    r = route_to(target, sing, side=side)
    with precision(55):
        R = reference(de, r.loop)
    with precision(40):
        lp = Transporter(de).loop(r.target, r.loop[0])
        d = np.abs(to_numpy((lp.M - R).mid()))
        assert (d <= lp.err).all() and lp.err.max() < 1e-40


@pytest.mark.parametrize("center, start", [("1/3", "0.1"), ("1/3", "0.5"), ("inf", "4"), ("inf", "-4"), ("1/3", "0.2+0.1j")])
def test_moments_closed_form(center, start):
    """I = sum_m c_m u^m with a pole of order 3 at t = 1/3 (and a pole at 2 inside the loop for
    infinity); L_n I(start) = c_{-n}."""
    # y0 = (t-1/3)^-3, y1 = (t-2)^-1, y2 = (t-1/3)^2, y3 = (t-1/3)^eps
    A = [["0"] * 4 for _ in range(4)]
    A[0][0], A[1][1], A[2][2], A[3][3] = "-3/(t-1/3)", "-1/(t-2)", "2/(t-1/3)", "eps/(t-1/3)"
    de = de_of(A)
    inf = center == "inf"
    s = complex(start)
    with precision(40):
        tr = Transporter(de)
        M, L = tr.loop("inf" if inf else 1 / 3, s, 4)
        third = acb(fmpq(1, 3))
        p = acb(s.real, s.imag)
        mu = (acb(fmpq(-1, 1000)) * acb(0, 2) * arb.pi() * (-1 if inf else 1)).exp()
        assert abs(complex(M[3, 3] - mu)) < 1e-44
        val = [(p - third) ** -3, (p - 2) ** -1, (p - third) ** 2]
        for n in range(1, 5):
            if inf:        # u = p/t:  t^2 term of y2 gives u^-2, t^1 term u^-1; y0, y1 are regular at infinity
                ex = [acb(0), acb(0), {1: -2 * third * p, 2: p ** 2}.get(n, acb(0))]
            else:          # u = (t - 1/3)/(p - 1/3)
                ex = [(p - third) ** -3 if n == 3 else acb(0), acb(0), acb(0)]
            for i in range(3):
                assert abs(complex(L[n - 1][i, i] * val[i] - ex[i])) < 1e-42, (n, i)


def loop_with_nodes(tr, center, start, nm, factors, edges=20, Q=36):
    """Loop matrix and moments of D^-1 Y from Gauss quadrature on another polygon (slow, about 25 digits)."""
    inf = center == "inf"
    tk, p = acb(0) if inf else center, acb(complex(start).real, complex(start).imag)
    corner = [p] + [(tk + (p - tk) * (acb(0, -2 if inf else 2) * acb.pi() * j / edges).exp()).mid() for j in range(1, edges)] + [p]
    rule = [arb.legendre_p_root(Q, k, weight=True) for k in reversed(range(Q))]
    Y, log = identity(tr.n), {i: [acb(0)] * len(z) for i, z in factors.items()}
    sums, t = [acb_mat(tr.n, tr.n) for _ in range(nm)], p

    def go(b):
        nonlocal Y, log, t
        log = {i: [L + ((b - z) / (t - z)).log() for L, (z, _) in zip(log[i], factors[i])] for i in factors}
        Y, t = tr.segment(Y, t, b), b
    for a, b in zip(corner[:-1], corner[1:]):
        for v, w in rule:
            go(((a + b) / 2 + (b - a) / 2 * v).mid())
            D = [sum((L * fmpq(e.numerator, e.denominator) for L, (_, e) in zip(log[i], factors[i])), acb(0)).exp()
                 if i in factors else acb(1) for i in range(tr.n)]
            F = acb_mat([[x / d for x in row] for d, row in zip(D, Y.tolist())])
            u, du = (p / t, -p / t ** 2) if inf else ((t - tk) / (p - tk), 1 / (p - tk))
            sums = [X + F * (u ** k * du * w * (b - a) / 2) for k, X in enumerate(sums)]
        go(b)
    return Y, [X / (acb(0, 2) * acb.pi()) for X in sums]


H = Fraction(1, 2)
ROOT = {0: [(acb(1), H)], 1: [(acb(1), H)]}
OTHER = {0: [(acb(1), Fraction(-1)), (acb(3, 1), H), (acb(3, -1), H)], 1: [(acb(-2), Fraction(1, 3) + EPS)]}


@pytest.mark.parametrize("center, start, factors", [
    (1, 0.7, {}), (1, 0.7, ROOT), (1, 1.3, OTHER), (1, 0.8 + 0.2j, OTHER), (1, 0.7, {1: [(acb(1.45), H)]}),
    (1, 0.7, {1: [(acb(1.45), H), (acb(1, 0.4), Fraction(2))]}),      # not real on the real axis
    ("inf", 9.0, {0: [(acb(1), H), (acb(-2), Fraction(-1, 3))]}), ("inf", -9.0, ROOT), ("inf", 5 + 7j, ROOT),
    ("inf", 9.0, {1: [(acb(6), H)]})])
def test_moments_of_normalised_masters(center, start, factors):
    """Division by row factors, among them zeros next to the loop."""
    with precision(40):
        tr = Transporter(de_of(GAUSS))
        lp = tr.loop(center, start, 3, factors=factors)
        M, L = loop_with_nodes(tr, center if center == "inf" else acb(center), start, 3, factors)
        assert maxabs((lp.M - M).mid()) < 1e-42
        for X, Z, e in zip(lp.moments, L, lp.moment_err):
            assert e.max() < 1e-38 and maxabs((X - Z).mid()) < 1e-22 * max(1, maxabs(Z))


def test_moments_with_factors_closed_form():
    """I0 = r (t+5)^2 / (t-1)^2 with r = sqrt((t-1)(t-3)): F0 = 1 + 12/x + 36/x^2, x = t - 1."""
    de = de_of([["2/(t+5)-2/(t-1)+1/2/(t-1)+1/2/(t-3)", "0"], ["0", "0"]])
    for center, start, x in ((1, 0.75, fmpq(-1, 4)), (1, 1.5, fmpq(1, 2)), (1, 1 + 0.25j, acb(0, 0.25))):
        with precision(60):
            f = {0: [(acb(1), H), (acb(3), H)]}
            lp = Transporter(de).loop(center, start, 4, factors=f)
            F = 1 + 12 / acb(x) + 36 / acb(x) ** 2
            for n, c in enumerate((12 / acb(x), 36 / acb(x) ** 2, acb(0), acb(0))):
                assert abs(complex(lp.moments[n][0, 0] * F - c)) < 1e-60


def test_equation_without_singular_points():
    """Review L14: Airy equation; no singular point limits the step."""
    with precision(40):
        tr = Transporter(de_of([["0", "1"], ["t", "0"]]))
        S = tr.step(identity(2), acb(0), acb(1))
        assert maxabs((S - tr.fundamental([0, 1])).mid()) < 1e-44
        ai, bi = acb(1).airy_ai(), acb(0).airy_ai()
        assert abs(complex(S[0, 0] * bi + S[0, 1] * acb(0).airy_ai(derivative=1) - ai)) < 1e-44
        assert abs(complex(tr.fundamental([0, 5, 3 + 3j, 0]).det() - 1)) < 1e-40


def test_loop_must_separate():
    with precision(30):
        tr = Transporter(de_of(GAUSS))
        with pytest.raises(ValueError, match="separate"):
            tr.loop(1, -0.5)
        with pytest.raises(ValueError, match="separate"):
            tr.loop("inf", 1.5)


def test_loop_through_census():
    """Gauss system at t = 2 (z = 1): exponents 0 and c - a - b."""
    with precision(40):
        tr = Transporter(de_of(GAUSS))
        lp = tr.loop(2, 1.7, 2)
        cen = census(lp.M, EPS, dps=40, err=lp.err)
        assert {(c.a, c.f, c.mult) for c in cen.classes} == {(0, 0, 1), (-2, 0, 1)}
        assert cen.noise < 1e-38 and cen.mu_error < 1e-42


def test_inverse_of_badly_scaled_propagator():
    """Masters of very different size: the small block must not inherit the rounding of the large one."""
    de = de_of([["eps/(t-2)", "0", "0"], ["1/(t-1)", "eps/(t-1)", "0"], ["1/(t-2)", "1/(t-1)", "2*eps/(t-1)"]])
    with precision(40):
        k = SeriesKernel(de, flint.ctx.prec)
        assert [sorted(b) for b in k.blocks] == [[0], [1], [2]]
        big = acb(10) ** 45
        X = acb_mat([[acb(3) / 7, 0, 0], [big / 3, acb(1) / 11, 0], [big * big / 7, big / 13, acb(5) / 3]])
        inv = k.inverse(X)
        assert abs(complex(inv[0, 0] * 3 / 7 - 1)) < 1e-45
        assert abs(complex(inv[1, 1] / 11 - 1)) < 1e-45
        assert inv[0, 1] == 0 and inv[0, 2] == 0 and inv[1, 2] == 0
        # closed form of the off-diagonal entry
        assert abs(complex(inv[1, 0] / (-(big / 3) * 11 * 7 / 3) - 1)) < 1e-45
