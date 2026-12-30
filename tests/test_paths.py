"""Routes: homotopy class of the default path for all detour radii, close and complex singular
points, explicit paths, the record, and the refusals."""
import json
import random

import pytest
from flint import fmpq, fmpq_poly

from unica.de import LineDE
from unica.paths import path_to_regular, route_to


# --- independent check of the sheet: the reduced word of crossings of the vertical rays that
# start at each singular point and go down.  It determines the homotopy class of the path.
def _word(verts, sing):
    out = []
    for a, b in zip(verts[:-1], verts[1:]):
        cr = []
        for k, z in enumerate(sing):
            if (a.real < z.real) != (b.real < z.real):
                u = (z.real - a.real) / (b.real - a.real)
                if (a + u * (b - a)).imag < z.imag:
                    cr.append((u, k + 1 if b.real > a.real else -k - 1))
        for _, g in sorted(cr):
            if out and out[-1] == -g:
                out.pop()
            else:
                out.append(g)
    return out


def _ideal(tk, sing, side):
    """Real axis with very small detours, up to just before t_k."""
    u = 1 if tk > 0 else -1
    v, e = [0j], 1e-7
    for s in sorted([z.real for z in sing if z.imag == 0 and 0 < z.real * u < tk * u], key=abs):
        v += [s - u * e, s + 1j * side * e, s + u * e]
    return v + [complex(tk - u * e)]


@pytest.mark.parametrize("rho", [1 / 12, 1 / 6, 1 / 3, 0.5, 0.75, 0.95])
def test_sheet_does_not_depend_on_rho(rho):
    rng = random.Random(1)
    for _ in range(150):
        real = [rng.choice([-1, 1]) * rng.uniform(0.05, 4) for _ in range(rng.randint(1, 5))]
        real += [real[0] + rng.choice([1e-3, 1e-5])]                     # two close points
        sing = [complex(x) for x in real]
        for _ in range(rng.randint(0, 3)):                                # complex pairs, some near the axis
            x, y = rng.uniform(-4, 4), rng.choice([1e-4, 1e-2, 0.1, 1, 3])
            sing += [complex(x, y), complex(x, -y)]
        for tk in real:
            for side in (1, -1):
                r = route_to(tk, sing, side=side, rho=rho)
                end = [complex(tk - (1e-7 if tk > 0 else -1e-7))]
                assert _word(r.path + end, sing) == _word(_ideal(tk, sing, side), sing)
                # the loop encloses t_k only
                assert all(abs(z - tk) > r.radius for z in sing + [0j] if z != tk)
                assert all(p["side"] == side for p in r.record()["passed"])
        rinf = route_to("inf", sing, side=-1, rho=rho)
        assert _word(rinf.path, sing) == _word(_ideal(rinf.radius, sing, -1), sing)


def test_record():
    sing = [1, 2, 3.5, -1, 2 + 1j, 2 - 1j]
    r = route_to(3.5, sing, side=1, sides={1: -1}, rho=1 / 3)
    rec = json.loads(json.dumps(r.record()))
    assert rec["target"] == [3.5, 0.0] and not rec["adjacent"] and not rec["explicit"]
    assert [(p["t"], p["side"]) for p in rec["passed"]] == [([1.0, 0.0], 1), ([2.0, 0.0], -1)]
    assert rec["passed"][1]["radius"] == pytest.approx(1 / 3) and rec["radius"] == pytest.approx(0.5)
    assert rec["vertices"][0] == [0, 0] and rec["loop"] == {"corners": 8, "sense": "counterclockwise"}
    assert "passes 1+i0, 2-i0" in r.describe()
    assert route_to(1, sing).adjacent and route_to(-1, sing).adjacent
    c = route_to(2 + 1j, sing).record()
    assert c["adjacent"] and c["half_plane"] == 1 and c["passed"] == []
    inf = route_to("inf", sing).record()
    assert inf["target"] == "inf" and len(inf["passed"]) == 3 and inf["loop"]["sense"] == "clockwise"


def test_explicit_path_sides_are_worked_out():
    sing = [1, 2, 3, -1]
    above = route_to(3, sing, path=[0, 1.5 + 1j, 2.9]).record()
    assert [p["side"] for p in above["passed"]] == [1, 1] and above["explicit"] and not above["windings"]
    weave = route_to(3, sing, path=[0, 1 + 1j, 1.5, 2 - 1j, 2.5]).record()
    assert [p["side"] for p in weave["passed"]] == [1, -1]
    # once around t = 1 before going on: no longer a statement about a side
    wind = route_to(3, sing, path=[0, 1 - 0.5j, 1.5, 1 + 0.5j, 0.5, 1 - 0.5j, 1.5, 2 + 1j, 2.5]).record()
    assert wind["passed"][0]["side"] is None and wind["passed"][0]["turns"] == 2
    # around a point that does not lie on the way
    neg = route_to(1, sing, path=[0, -1 + 0.5j, -1.5, -1 - 0.5j, 0, 0.5]).record()
    assert neg["windings"] == [{"t": [-1.0, 0.0], "turns": 1}] and neg["adjacent"]
    # approach from the far side: the target itself has been passed
    far = route_to(1, sing, path=[0, 1 - 0.8j, 1.5]).record()
    assert far["passed"] == [{"t": [1.0, 0.0], "side": -1, "radius": None}]
    left = route_to(-3, [-1, -2, -3, 1], path=[0, -1.5 - 1j, -2.9]).record()
    assert [p["side"] for p in left["passed"]] == [-1, -1]


def test_refusals():
    sing = [1, 2, 2 + 1j, 2 - 1j]
    for rho in (0, 1, 1.5, -0.1):
        with pytest.raises(ValueError, match="rho"):
            route_to(2, sing, rho=rho)
    for kw in ({"side": 0}, {"side": 2}, {"sides": {0: 0}}):
        with pytest.raises(ValueError, match="side must be"):
            route_to(2, sing, **kw)
    with pytest.raises(ValueError, match="only 1 are passed"):
        route_to(2, sing, sides={1: 1})
    with pytest.raises(ValueError, match="not one of the singular points"):
        route_to(1.5, sing)
    with pytest.raises(ValueError, match="base point"):
        route_to(2, sing + [0])
    with pytest.raises(ValueError, match="passes through"):
        route_to(2j, [1j, 2j, -1j, -2j])
    with pytest.raises(ValueError, match="passes through"):
        route_to(2, sing, path=[0, 1.5])
    with pytest.raises(ValueError, match="no effect"):
        route_to(2, sing, path=[0, 1 + 1j, 1.8], sides={0: 1})
    with pytest.raises(ValueError, match="end point"):
        path_to_regular(1.0, sing)


def _line(poly) -> LineDE:
    return LineDE(1, poly, [[[fmpq(1)]]])


def test_real_points_are_recognised_exactly():
    tiny = fmpq(1, 10 ** 40)
    base = fmpq_poly([-1, 1]) ** 2                                   # (t - 1)^2
    # irrational real roots, one of them of a cubic with three real roots
    for p, n in ((fmpq_poly([-2, 0, 1]), 2), (fmpq_poly([1, -3, 0, 1]), 3), (fmpq_poly([-1, -1, 0, 0, 0, 1]), 1)):
        pts = _line(p).singular_points()
        assert sum(q.is_real for q in pts) == n
        assert all(q.is_real == (q.value.imag == 0) for q in pts)
    # a complex pair 1 +- 1e-20 i is not real; the real axis runs between the two points
    pts = _line((base + tiny) * fmpq_poly([-2, 1])).singular_points()
    assert [q.is_real for q in pts].count(True) == 1
    sing = [q.value for q in pts]
    with pytest.raises(ValueError, match="passes through"):
        route_to(2, sing)
    # a real pair closer than double precision cannot be resolved: refused as target and on the way
    sing = [q.value for q in _line((base - 2 * tiny) * fmpq_poly([-2, 1])).singular_points()]
    assert sing[0] == sing[1]
    for tk in (sing[0], 2):
        with pytest.raises(ValueError, match="too close to be resolved"):
            route_to(tk, sing)
    # ... but it does not matter for a point on the other side
    assert route_to(-1, sing + [-1]).adjacent


def test_center_has_full_precision():
    import flint
    pts = _line(fmpq_poly([-2, 0, 1]) * fmpq_poly([-1, 3])).singular_points()
    old = flint.ctx.dps
    flint.ctx.dps = 80
    try:
        for q in pts:
            c = q.center()
            assert abs((c * c - 2) * (3 * c - 1)) < flint.arb(10) ** -75 and abs(complex(c) - q.value) < 1e-15
    finally:
        flint.ctx.dps = old
