"""Conditions from the local series (unica.local) against those from the loop matrix."""
from fractions import Fraction

import pytest
from flint import acb_mat, arb, ctx

from test_exact import COMPLEX, IRRATIONAL, JORDAN, LOG, LOGS, POLES, RESONANT
from test_speed import FAMILY, same
from toys import FIN, POLE, line_de, spec
from unica import local, points
from unica.linalg import extra_precision
from unica.run import pass_settings
from unica.specification import load_lines
from unica.speed import configure
from unica.transport import maxabs, precision

BLOCK = line_de(("1/(t-2)-eps/(t-3)", "1/(t-2)^2"), ("eps", "eps/(t-2)-1/(t-2)"))      # no shear: change of basis
SHIFTS = ("analyticity", LOGS, POLES)


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    yield
    configure()


def _row_space(M):
    """Reduced echelon form with pivots by size."""
    X, out, used = [list(r) for r in M.tolist()], [], []
    for i in range(len(X)):
        c = max((j for j in range(len(X[0])) if j not in used), key=lambda j: abs(complex(X[i][j])))
        used.append(c)
        for k in range(i + 1, len(X)):
            f = X[k][c] / X[i][c]
            X[k] = [(a - f * b).mid() for a, b in zip(X[k], X[i])]
    return used


def _compare(de, t, conditions, eps="-5/89", dps=30):
    s = spec(de, {t: conditions}, {}, eps=eps, dps=dps)
    lines, _ = load_lines(s)
    settings = pass_settings(dict(s, verify=False))[0]
    (task,), _ = points.prepare_points(s, lines, settings)
    out = []
    for o in ("local=1,adjoint=1", "local=1,adjoint=2", "local=0"):
        configure(o)
        with precision(dps):
            out.append(points.compute_point(task, points.LineContext(lines[0][1], dps), settings))
    new, rows, old = out
    if new.record.get("apparent"):
        return 0
    assert "local series" in new.record["transport"], new.record
    for x in (new, rows):
        assert x.record["conditions"] == old.record["conditions"]
        assert [(c["a"], c["f"], c["mult"], c["logs"] == 0) for c in x.record["classes"]] == \
               [(c["a"], c["f"], c["mult"], c["logs"] == 0) for c in old.record["classes"]]
        for a, b in zip(x.blocks, old.blocks):
            if b.rank:
                with extra_precision(300):
                    c = _row_space(b.matrix)
                    r = [acb_mat([[row[j] for j in c] for row in m.tolist()]).solve(m) for m in (a.matrix, b.matrix)]
                    assert maxabs((r[0] - r[1]).mid()) < 1e-26 * max(1, maxabs(r[1]))
    return sum(b.rank for b in old.blocks)


@pytest.mark.parametrize("name,de,points_", [
    ("family", FAMILY, ("1", "2", "3", "inf")), ("pole", POLE, ("1", "inf")), ("log", LOG, ("2", "inf")), ("resonant", RESONANT, ("2", "inf")),
    ("jordan", JORDAN, ("2", "inf")), ("complex", COMPLEX, ("3",)), ("irrational", IRRATIONAL, ("sqrt(5)", "-sqrt(5)", "inf"))])
def test_rows(name, de, points_):
    assert sum(_compare(de, t, [c]) for t in points_ for c in SHIFTS)


def test_change_of_basis():
    (_, de), = load_lines(spec(BLOCK, {"2": FIN}, {}))[0]
    from unica.exact import LocalAnalysis
    x = LocalAnalysis(de, Fraction(-5, 89), 8, 4, 2).at(min(de.singular_points(), key=lambda p: abs(p.value - 2)))
    if x.decided:
        assert x.data.gauge is not None
        for c in SHIFTS:
            _compare(BLOCK, "2", [c])


@pytest.mark.parametrize("eps", ["-1/1000", "-1/7919"])
def test_small_eps(eps):
    """Exponent classes close together: a repeated class with a logarithm next to others."""
    for de in (FAMILY, JORDAN):
        for c in SHIFTS:
            _compare(de, "2", [c], eps=eps)


def test_conjugate_roots_in_one_run():
    """The exact structure is shared by conjugate roots, the position is not."""
    s = spec(IRRATIONAL, {"sqrt(5)": ["analyticity"], "-sqrt(5)": ["analyticity"]}, {}, eps="-5/89")
    _, new = same(s, "local=0", "local=1")
    assert all("local series" in p["transport"] for p in new.points)


def test_numbers_that_are_not_finite():
    """A ball without finite radius is no zero (v != 0 is False for it)."""
    for v in (arb("nan"), arb("0 +/- inf"), 1 / arb("0 +/- 1")):
        with pytest.raises(local.LostDigits):
            local._words([v], 4)
        assert not local._known(v, 10)
    assert local._known(0, 10) and local._known(arb(3), 10) and not local._known(arb("1 +/- 0.1"), 10)
    assert local._numbers_from(local._words([arb(-3), arb(0)], 4), 4) == [-3, 0]


@pytest.mark.parametrize("name,de,t", [("family", FAMILY, "2"), ("resonant", RESONANT, "2"), ("jordan", JORDAN, "2"), ("complex", COMPLEX, "3")])
def test_lost_digits(monkeypatch, name, de, t):
    """First orders that lose their digits are computed again with more bits; the conditions are the same."""
    seen, real = [], local._first_orders

    def poor(*args):
        W, d = real(*args)
        seen.append(ctx.prec)
        if len(seen) == 1:
            W = [[[local._Row(y.r, [b * arb("1 +/- 1e-3") * (arb("0 +/- inf") if i else 1) for i, b in enumerate(y.b)])
                   for y in rows] for rows in lev] for lev in W]
        return W, d
    monkeypatch.setattr(local, "_first_orders", poor)
    assert sum(_compare(de, t, [c]) for c in SHIFTS)
    assert max(seen) > min(seen)
