"""Linear algebra, null space, normalisation and census: exact small cases and badly scaled ones."""
from fractions import Fraction
from types import SimpleNamespace

import flint
import mpmath as mp
import numpy as np
import pytest
from flint import acb, acb_mat, arb, fmpq

from unica.classes import CensusError, candidate_classes, census, check_window
from unica.linalg import (RankError, eigh, from_mpmath, gram_eigh, identity, independent_row_indices,
                          numeric_rank, select_independent_rows, to_mpmath)
from unica.solve import count, normalise, null_space
from unica.transport import maxabs, precision

EPS = Fraction(-1, 1000)


def rnd(n, m, seed, digits=60):
    r = np.random.default_rng(seed)
    x = lambda: arb(int(r.integers(-10**15, 10**15))) / 10**15 + arb(int(r.integers(-10**15, 10**15))) / 10**30
    return acb_mat([[acb(x(), x()).mid() for _ in range(m)] for _ in range(n)])


def block(rows, label="b", kind="P", **kw):
    return SimpleNamespace(matrix=rows if isinstance(rows, acb_mat) else acb_mat(rows), label=label, kind=kind, **kw)


# ------------------------------------------------------------------------- linear algebra
def test_conversions_are_exact():
    with precision(40), mp.workdps(60):
        X = rnd(3, 4, 1)
        assert maxabs(from_mpmath(to_mpmath(X)) - X) == 0


def test_eigh_known_spectrum():
    """H = U diag U^H with eigenvalues over 60 orders of magnitude, one of them double."""
    with precision(60):
        flint.ctx.prec = 500
        n = 6
        A = rnd(n, n, 2)
        # unitary U from Gram-Schmidt
        cols = []
        for j in range(n):
            v = [A[i, j] for i in range(n)]
            for _ in range(3):
                for u in cols:
                    s = sum((a.conjugate() * b for a, b in zip(u, v)), acb(0))
                    v = [(b - s * a).mid() for a, b in zip(u, v)]
            nn = sum((abs(x) ** 2 for x in v), arb(0)).sqrt()
            cols.append([(x / nn).mid() for x in v])
        ev = [acb(10) ** -60, acb(10) ** -30, acb(1), acb(2), acb(2), acb(5)]
        U = acb_mat([[cols[j][i] for j in range(n)] for i in range(n)])
        H = (U * acb_mat([[ev[i] if i == j else 0 for j in range(n)] for i in range(n)]) * U.conjugate().transpose()).mid()
        w, V = eigh(H)
        for a, b in zip(w, ev):
            assert abs(float((a - b.real).mid())) < 1e-120
        D = acb_mat([[acb(w[i]) if i == j else 0 for j in range(n)] for i in range(n)])
        assert maxabs((H * V - V * D).mid()) < 1e-120
        assert maxabs((V.conjugate().transpose() * V - identity(n)).mid()) < 1e-120


def test_gram_eigh_null_vector():
    with precision(40):
        X = rnd(4, 5, 3)
        ev, V = gram_eigh([X], 40)
        assert ev[0] < mp.mpf("1e-90") < ev[1]
        v = acb_mat([[V[i, 0]] for i in range(5)])
        assert maxabs((X * v).mid()) < 1e-44


def test_rank_does_not_depend_on_scales():
    with precision(40):
        X = rnd(6, 3, 4) * rnd(3, 7, 5)
        assert numeric_rank(X, 40) == 3
        r, c = [0, 12, -9, 3, 20, -15], [0, -10, 10, 5, 0, 8, -6]
        noise = [[10.0 ** (a + b - 42) for b in c] for a in r]
        Y = acb_mat([[X[i, j] * acb(10) ** (r[i] + c[j]) for j in range(7)] for i in range(6)])
        assert numeric_rank(Y, 40, noise=noise) == 3
        assert numeric_rank(acb_mat(4, 4), 40) == 0
        # two unrelated entries of very different size are two conditions
        assert numeric_rank(acb_mat([[1, 0], [0, acb(10) ** -12]]), 40) == 2


def test_independent_rows_small_row_is_found():
    """Large, exactly dependent rows must not hide a small independent one."""
    with precision(40):
        big = acb(10) ** 25
        X = acb_mat([[big, big / 3, 0], [big * 2, big * 2 / 3, 0], [big * 5 / 7, big * 5 / 21, 0], [1, 5, 0]])
        X = X.mid()
        noise = [[1e-15, 1e-15, 0]] * 3 + [[1e-40, 1e-40, 0]]
        idx = independent_row_indices(X, 2, 40, noise=noise)
        assert 3 in idx and len(idx) == 2
        assert select_independent_rows(X, 2, 40, noise=noise).nrows() == 2
        with pytest.raises(RankError):
            select_independent_rows(X, 3, 40, noise=noise)
        with pytest.raises(RankError):
            select_independent_rows(X, 1, 40, noise=noise)


def test_unclear_rank_raises():
    with precision(40):
        with pytest.raises(RankError):
            numeric_rank(acb_mat([[1, 1], [1, 1 + acb(10) ** -20]]), 40)


# ------------------------------------------------------------------- projector condition (review M4)
@pytest.mark.parametrize("e", [0, 8, 15, 20, 25])
def test_projector_with_scaled_column(e):
    with precision(40):
        X = fmpq(10) ** e
        w = [fmpq(1), fmpq(1, 3), X]
        v = [fmpq(1, 7), fmpq(3, 7), fmpq(0)]
        v[2] = (1 - v[0] * w[0] - v[1] * w[1]) / w[2]
        P = [[v[i] * w[j] for j in range(3)] + [fmpq(0)] for i in range(3)] + [[fmpq(0)] * 3 + [fmpq(1)]]
        mu = (acb(fmpq(-1, 1000)) * 2).exp_pi_i()
        M = acb_mat([[acb(int(i == j)) + (mu - 1) * acb(P[i][j]) for j in range(4)] for i in range(4)]).mid()
        cen = census(M, EPS, dps=40)
        C = next(c for c in cen.classes if c.a == 1)
        assert C.mult == 2
        rows = select_independent_rows(cen.balanced(C.proj), 2, 40)
        assert rows.nrows() == 2
        # rows of the balanced projector act on D^-1 I: undo the column scaling
        R = acb_mat([[rows[i, j] * acb(2) ** (-cen.scaling[j]) for j in range(4)] for i in range(2)])
        assert null_space([block(R)], 4, 40).dim == 2


# -------------------------------------------------------------------------------- null space
def test_small_gap_is_flagged():
    with precision(30):
        good = null_space([block([[1, 1, 0], [1, 2, 0]])], 3, 30)
        assert good.dim == 1 and good.reliable
        for d in ("3e-15", "5e-16"):
            ns = null_space([block([[acb(1), acb(1), acb(0)], [acb(1), acb(1) + acb(arb(d)), acb(0)]])], 3, 30)
            assert not ns.reliable, d
            assert ns.summary()["flags"]


def test_tiny_column_is_flagged():
    with precision(40):
        R = [[1, 1, 0], [1, -1, acb(10) ** -22]]
        assert not null_space([block(R)], 3, 40).reliable
        # with known errors of the entries the case is decided
        ns = null_space([block(R, err=np.full((2, 3), 1e-40))], 3, 40)
        assert ns.reliable and ns.dim == 1
        ns = null_space([block(R, err=np.full((2, 3), 1e-20))], 3, 40)
        assert ns.dim == 1


def test_count_agrees_with_null_space():
    with precision(40):
        bl = [block(rnd(2, 6, 7), "a"), block(rnd(1, 6, 8), "b"), block(rnd(2, 6, 9), "c")]
        c = count(bl, 6, 40)
        assert [s["free_after"] for s in c["sequence"]] == [4, 3, 1]
        assert [s["free_without"] for s in c["leave_one_out"]] == [3, 2, 3]
        assert null_space(bl, 6, 40).dim == 1


# ----------------------------------------------------------------------------- normalisation
def test_normalise_solution_and_checks():
    with precision(40):
        ns = null_space([block([[1, -1, 0], [0, 1, -2]])], 3, 40)       # I = c (2, 2, 1)
        r = normalise(ns, {0: mp.mpf(4)}, {1: mp.mpf(4), 2: mp.mpf(2)})
        assert abs(r["values"][2] - 2) < 1e-38 and r["checks"][1]["digits"] > 38
        assert r["input_residual"] < 1e-38 and abs(r["input_conditioning"] - 1) < 1e-12
        r = normalise(ns, {0: mp.mpf(4), 2: mp.mpf(2)})
        assert r["values"] is not None and r["input_residual"] < 1e-38


def test_normalise_refuses_contradictions():
    with precision(40):
        ns = null_space([block([[1, -1, 0], [0, 1, -2]])], 3, 40)
        r = normalise(ns, {0: mp.mpf(1), 1: mp.mpf(3)})                  # but I_0 = I_1
        assert r["values"] is None and "contradict" in r["note"] and r["input_residual"] > 0.1
        ns = null_space([block([[1, 0, 0]])], 3, 40)                     # I_0 = 0
        r = normalise(ns, {0: mp.mpf(1), 1: mp.mpf(1), 2: mp.mpf(1)})
        assert r["values"] is None and "contradict" in r["note"]
        r = normalise(ns, {0: mp.mpf(0), 1: mp.mpf(1), 2: mp.mpf(1)})
        assert r["values"] is not None and abs(r["values"][0]) < 1e-38


def test_normalise_undetermined():
    with precision(40):
        ns = null_space([block([[1, -1, 0, 0]])], 4, 40)                 # I_0 = I_1; three constants
        r = normalise(ns, {0: mp.mpf(1), 1: mp.mpf(1), 2: mp.mpf(1)})
        assert r["values"] is None and r["free"] == 1 and "only 2 of 3" in r["note"]
        r = normalise(ns, {0: mp.mpf(1)})
        assert r["values"] is None and r["free"] == 2


# -------------------------------------------------------------------------------- the census
def diag_loop(exps, S=None):
    n = len(exps)
    D = acb_mat([[(acb(x) * 2).exp_pi_i() if i == j else 0 for j in range(n)] for i, x in enumerate(exps)])
    return D if S is None else (S * D * S.solve(identity(n))).mid()


def test_eps_with_aliases_outside_the_window():
    """Exponents beyond the window must not be taken for candidates (review S3)."""
    with precision(30):
        for a in (-11, 11):
            with pytest.raises(CensusError, match="cannot separate"):
                census(diag_loop([fmpq(-a, 37), fmpq(0)]), Fraction(-1, 37), dps=30)
            with pytest.raises(CensusError):
                census(diag_loop([fmpq(-a, 1000), fmpq(0)]), EPS, dps=30)
        c, sep = candidate_classes(EPS, 8, 4)
        check_window(EPS, 8, 4, 2, c, sep)                               # the default value is accepted


def test_census_projectors():
    with precision(40):
        S = rnd(5, 5, 11)
        cen = census(diag_loop([fmpq(0), fmpq(0), fmpq(1, 500), fmpq(1, 2), fmpq(1, 2) - fmpq(3, 1000)], S), EPS, dps=40)
        assert {(c.a, c.f, c.mult) for c in cen.classes} == {
            (0, 0, 2), (-2, 0, 1), (0, Fraction(1, 2), 1), (3, Fraction(1, 2), 1)}
        assert cen.mu_error < 1e-40 and cen.closure_error < 1e-38
        for c in cen.classes:
            assert c.log_order == 0
            assert maxabs((c.proj * c.proj - c.proj).mid()) < 1e-36
            assert maxabs(((cen.M - identity(5) * c.mu_exact) * c.proj).mid()) < 1e-36


def test_eigenvalue_close_to_a_class_is_refused():
    with precision(40):
        for d in (fmpq(1, 10**7), fmpq(1, 10**5), fmpq(1, 7000)):
            with pytest.raises(CensusError):
                census(diag_loop([fmpq(0), fmpq(1, 500) + d], rnd(2, 2, 12)), EPS, dps=40)
        with pytest.raises(CensusError):                                 # symmetric pair around a class
            census(diag_loop([fmpq(1, 10**7), -fmpq(1, 10**7)], rnd(2, 2, 13)), EPS, dps=40)


@pytest.mark.parametrize("k", [0, 6, 10, 14, 25])
def test_logarithm_with_nearly_parallel_eigenvectors(k):
    """A logarithm is found, or the census says that it cannot decide; never silently missed (review L12)."""
    with precision(30):
        d = acb(10) ** -k
        S = acb_mat([[1, 1, 0], [1, 1 + d, 0], [0, 0, 1]])
        J = acb_mat([[1, 0, acb(0, 2) * arb.pi()], [0, (acb(fmpq(1, 1000)) * 2).exp_pi_i(), 0], [0, 0, 1]]).mid()
        M = (S * J * S.solve(identity(3))).mid()
        try:
            cen = census(M, EPS, dps=30)
        except CensusError:
            assert k >= 10
            return
        assert {(c.a, c.mult, c.log_order) for c in cen.classes} == {(0, 2, 1), (-1, 1, 0)}


@pytest.mark.parametrize("k", [18, 20, 22, 25, 28])
def test_eigenvalues_merged_by_rounding_are_refused(k, monkeypatch):
    """The matrix of the test above with its entries rounded so far that all eigenvalues look equal to 1.  The
    double-precision eigenvalues, which depend on the LAPACK version, are fixed to this worst case."""
    monkeypatch.setattr("unica.classes._block_eigenvalues", lambda Mb: np.ones(3, complex))
    with precision(30):
        c = acb(10) ** k
        M = identity(3) + acb_mat([[-c, c, 0], [-c, c, 0], [0, 0, 0]])        # (M - 1)^2 = 0 exactly
        with pytest.raises(CensusError, match="not determined|too badly scaled|does not converge"):
            census(M.mid(), EPS, dps=30)
