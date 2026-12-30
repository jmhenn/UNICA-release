"""The speed-ups (unica.speed) do not change the conditions."""
import mpmath as mp
import numpy as np
import pytest
from flint import acb, acb_mat

from toys import FIN, line_de, quiet, spec
from unica import compiled, parallel
from unica.adaptive import Monitor
from unica.blocks import count_constants
from unica.linalg import RankError, extra_precision, orthonormal_image
from unica.points import LineContext
from unica.run import build_pass, run_spec
from unica.solve import free_constants, null_space
from unica.specification import load_lines
from unica.speed import _SWITCHES, Options, configure, options
from unica.transport import precision

FAMILY = line_de(("eps/(t-2)", "0", "0"), ("eps*(t-1)/(t-2)", "1/(t-1)", "0"), ("1/(t-3)", "2*eps/(t-3)", "-eps/(t-3)-eps/(t-2)"))


@pytest.fixture(autouse=True)
def _restore():
    yield
    configure()


def test_settings(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    assert configure() == Options() and configure("off").apparent == 0
    assert configure("all=0, workers=1,adaptive=3").workers == 1 and options.adaptive == 3 and options.apparent == 0
    monkeypatch.setenv("UNICA_SPEED", "apparent=1")
    assert configure("off").apparent == 1
    with pytest.raises(ValueError):
        configure("no_such_option=1")


def projector(ns):
    """Orthogonal projector on the null space (independent of the choice of its basis)."""
    B = mp.matrix(ns.basis)
    G = B * B.H
    return B.H * mp.inverse(G) * B


def same(s, a, b, dps=30, **kw):
    """The two settings give the same numbers of conditions and the same null space."""
    out = []
    with mp.workdps(2 * dps):
        for text in (a, b):
            p = build_pass(dict(s, dps=dps, verify=False, speed=text), log=quiet)
            ns = null_space(p.blocks, p.header["N"], dps, real=p.real)
            out.append(([x.rank for x in p.blocks], ns, p))
        (ra, na, pa), (rb, nb, pb) = out
        assert ra == rb and na.dim == nb.dim
        if na.dim:
            d = projector(na) - projector(nb)
            assert max(abs(x) for x in d) < mp.mpf(10) ** (-dps + 2)
    return pa, pb


@pytest.fixture(params=[1, 3])
def jobs(request):
    return request.param


def test_apparent_points_are_not_computed(monkeypatch, jobs):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    s = spec(FAMILY, {t: FIN for t in ("1", "2", "3")}, {}, jobs=jobs)
    old, new = same(s, "off", "off,apparent=1,workers=1,share=1")
    assert new.points[0]["apparent"] and "apparent" not in old.points[0]
    assert old.points[0]["classes"] == new.points[0]["classes"] and old.points[0]["poles"].keys() == new.points[0]["poles"].keys()


@pytest.mark.parametrize("name", _SWITCHES)
def test_each_switch_alone(name, monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    same(spec(FAMILY, {t: FIN for t in ("1", "2", "3")}, {}, jobs=1), "off", f"off,{name}=1")


def test_result_document(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    s = spec(FAMILY, {t: FIN for t in ("1", "2", "3")}, {"m0": "1", "m1": "1", "m2": "1"})
    a, b = (run_spec(dict(s, speed=x), log=quiet) for x in ("off", ""))
    assert a["status"] == b["status"]


# ------------------------------------------------------------------ transport of rows
CHAIN3 = line_de(("eps/(t-2)", "0", "0"), ("eps/(t+1)", "1/2/(t-3)", "1"), ("1/(t-3)", "2*eps/(t-3)", "-eps/(t-3)-eps/(t-2)"))


def test_rows_by_the_adjoint_equation(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    configure()
    if compiled.library("_ckern") is None:
        pytest.skip("no C compiler")
    lines, _ = load_lines(spec(CHAIN3, {"2": FIN}, {}))
    with precision(30):
        c = LineContext(lines[0][1], 30)
        C = acb_mat([[1, 0, acb(0, 2)], [0, 3, 1]])
        path = [0, 1.2 + 0.5j, 2.4 + 0.3j]
        X, err, steps = c.rows.rows(C, path)
        Y = C * c.transporter.propagate(path).T
        assert steps > 0 and err < 1e-30
        assert max(float((x - y).abs_upper()) for x, y in zip(X.entries(), Y.entries())) < 1e-29


def test_rows_are_used_in_a_run(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    if compiled.library("_ckern") is None:
        pytest.skip("no C compiler")
    old, new = same(spec(CHAIN3, {t: FIN for t in ("2", "3")}, {}, jobs=1), "off", "off,compiled=1,adjoint=2")
    assert any("rows in" in p.get("transport", "") for p in new.points)


# --------------------------------------------------------------------- ranks, linear algebra
def test_count_by_elimination(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    s = spec(CHAIN3, {t: FIN for t in ("2", "3", "-1")}, {}, jobs=1)
    p = build_pass(dict(s, verify=False), log=quiet)
    new = count_constants(p)
    n, clear = free_constants(p.blocks, 3, p.dps, real=p.real)
    configure("count=0")
    old = count_constants(p)
    assert clear and n == old["sequence"][-1]["free_after"] == null_space(p.blocks, 3, p.dps, real=p.real).dim
    assert [x["free_after"] for x in new["sequence"]] == [x["free_after"] for x in old["sequence"]]
    assert [x["redundant"] for x in new["leave_one_out"]] == [x["redundant"] for x in old["leave_one_out"]]


def test_orthonormal_image():
    rng = np.random.default_rng(3)
    with precision(30):
        A = acb_mat([[int(x) for x in r] for r in rng.integers(-9, 9, (8, 3))]) * acb_mat([[int(x) for x in r] for r in rng.integers(-9, 9, (3, 8))])
        V = orthonormal_image(A, 3, 30)
        with extra_precision(300):
            G = V.conjugate().transpose() * V
            R = A - V * (V.conjugate().transpose() * A)
        assert max(float((G[i, j] - int(i == j)).abs_upper()) for i in range(3) for j in range(3)) < 1e-60
        assert max(float(x.abs_upper()) for x in R.entries()) < 1e-35 and orthonormal_image(A, 4, 30) is None


# ------------------------------------------------------------------- adaptive choice of points
def test_adaptive_stops_and_says_so(monkeypatch, jobs):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    points = {t: FIN for t in ("2", "3", "-1", "1/2", "3/2")}
    A = [list(r) for r in CHAIN3["A"]]
    A[0][0] += "+eps/(t-1/2)-eps/(t-3/2)"                 # two more points with the same single condition
    s = spec(dict(CHAIN3, A=A), points, {"m0": "1"}, jobs=jobs)
    full, part = same_space(s, "", "adaptive=1")
    assert len(full.points) == 5 and len(part.missing_points()) == 5 - len(part.points)
    every, none = same_space(s, "", "adaptive=99")
    assert not none.missing_points() and [p["t"] for p in none.points] == [p["t"] for p in every.points]
    assert [b.label for b in none.blocks] == [b.label for b in every.blocks]


def test_adaptive_waits_for_the_known_values():
    class R:                                              # a point without conditions
        blocks, record = [], {"line": "L", "t": "1"}
    m = Monitor(3, 30, False, 1, wanted=2)
    assert not m.add(R) and not m.add(R)                  # three free constants, two known values
    assert Monitor(3, 30, False, 2, wanted=3).add(R) is False


def test_adaptive_run_with_two_passes(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    s = spec(FAMILY, {t: FIN for t in ("1", "2", "3")}, {"m0": "1", "m1": "1", "m2": "1"})
    a, b = (run_spec(dict(s, speed=x), log=quiet) for x in ("", "adaptive=1"))
    assert a["status"] == b["status"] and a["null_space"]["null_dim"] == b["null_space"]["null_dim"]
    assert len(b["points"]) == len(b["verify"]["points"]) <= 3


def same_space(s, a, b, dps=30):
    out = [build_pass(dict(s, dps=dps, verify=False, speed=x), log=quiet) for x in (a, b)]
    with mp.workdps(2 * dps):
        na, nb = (null_space(p.blocks, p.header["N"], dps, real=p.real) for p in out)
        assert na.dim == nb.dim
        if na.dim:
            assert max(abs(x) for x in projector(na) - projector(nb)) < mp.mpf(10) ** (-dps + 2)
    return out


# ------------------------------------------------------------- settings from the digit goal
def test_more_digits_where_the_rank_is_not_decided(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    compute, seen = parallel.compute_point, []

    def undecided(task, context, s):
        seen.append(s.dps)
        if s.dps < 40:
            raise RankError("not decided")
        return compute(task, context, s)
    monkeypatch.setattr(parallel, "compute_point", undecided)
    s = spec(FAMILY, {"2": FIN}, {}, jobs=1, verify=False)
    p = build_pass(s, log=quiet)
    assert seen == [30, 44] and p.points[0]["working_digits"] == 44 and p.dps == 30
    with pytest.raises(RankError):
        build_pass(dict(s, speed="tuned=0"), log=quiet)


def test_no_step_ends_at_an_apparent_point(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    configure()
    lines, _ = load_lines(spec(FAMILY, {"3": FIN}, {}))
    with precision(30):
        tr = LineContext(lines[0][1], 30).transporter
        path = tr.simplify([0, 1, 1.5 + 0.7j, 2.6])
        assert tr.apparent and all(abs(v - s) > 0.02 for v in path[1:-1] for s in tr.apparent)
