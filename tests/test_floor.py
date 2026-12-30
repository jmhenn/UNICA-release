"""Options noise and rescale (precision floor)."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from flint import acb, acb_mat

from test_transport import GAUSS, de_of
from unica import run as R
from unica.de import rescaled, rescaling
from unica.solve import normalise, null_space
from unica.speed import configure
from unica.transport import precision

EXAMPLES = Path(__file__).parents[1] / "examples"


def test_small_column_in_its_frame():
    """The third master is 10^14 times larger than the others: its coefficients are not noise."""
    x = acb(10) ** -14
    rows = acb_mat([[1, -1, x], [1, -1, -x], [1, 1, 0]])
    with precision(16):
        plain = null_space([SimpleNamespace(matrix=rows, label="a", kind="P")], 3, 16)
        frame = null_space([SimpleNamespace(matrix=rows, label="a", kind="P", meta={"frame_log2": [0, 0, 46]})], 3, 16)
    assert plain.dim == 1 and plain.reliable              # wrong, and not noticed
    assert frame.dim == 0 and frame.reliable


def test_rescaling_undoes_a_scaling():
    de = de_of(GAUSS)
    d0 = rescaling(de)
    shift = [40, -25]
    d1 = rescaling(rescaled(de, [-s for s in shift]))
    x = [a - b - s for a, b, s in zip(d1, d0, shift)]
    assert max(x) - min(x) <= 1                             # up to a common factor and rounding


@pytest.mark.parametrize("name", ["box"])
def test_same_conditions(name, monkeypatch):
    out = []
    for speed in ("noise=0,rescale=0", "noise=1,rescale=1"):
        monkeypatch.setenv("UNICA_SPEED", speed)
        configure()
        spec = R.load_spec(str(EXAMPLES / name / "spec.json"))
        spec.update(verify=False, dps=30, jobs=1)
        spec.pop("min_digits", None)
        bs = R.build_pass(spec, 1, log=lambda m: None)
        out.append(([p["conditions"] for p in bs.points], null_space(bs.blocks, bs.header["N"], 30, real=bs.real)))
    monkeypatch.undo()
    configure()
    (ranks, a), (ranks2, b) = out
    assert ranks == ranks2 and a.dim == b.dim and a.reliable and b.reliable
    if a.dim == 1:
        j = max(range(a.n), key=lambda k: abs(a.basis[0][k]))
        assert all(abs(x / a.basis[0][j] - y / b.basis[0][j]) < 1e-25 for x, y in zip(a.basis[0], b.basis[0]))


@pytest.mark.parametrize("local", [0, 1])
def test_conditions_are_returned_for_the_original_masters(local, monkeypatch):
    """Both ways to the conditions, loop and local series, have to undo the scaling of the masters."""
    out = []
    for d in (None, [7, -5, 11]):
        monkeypatch.setenv("UNICA_SPEED", f"noise=1,rescale=1,local={local}")
        configure()
        if d:
            monkeypatch.setattr("unica.points.rescaling", lambda de: [d[i % 3] * (i + 1) for i in range(de.n)])
        spec = R.load_spec(str(EXAMPLES / "box" / "spec.json"))
        spec.update(verify=False, dps=30, jobs=1)
        spec.pop("min_digits", None)
        bs = R.build_pass(spec, 1, log=lambda m: None)
        used = ["local series" in str(p.get("transport")) for p in bs.points if sum(p["conditions"].values())]
        assert used and all(u == bool(local) for u in used)
        out.append(null_space(bs.blocks, bs.header["N"], 30, real=bs.real))
    monkeypatch.undo()
    configure()
    a, b = out
    assert a.dim == b.dim == 1
    j = max(range(a.n), key=lambda k: abs(a.basis[0][k]))
    assert all(abs(x / a.basis[0][j] - y / b.basis[0][j]) < 1e-25 for x, y in zip(a.basis[0], b.basis[0]))


def test_projectors_commute_beyond_the_working_precision(monkeypatch):
    """The balanced matrix must be used without radii: with them Arb cuts the midpoints of the products, and M P - P M
    stays near 10^-32 at 16 digits, however many bits are requested.  Entries that are exactly zero in P then look
    like a nilpotent part."""
    import numpy as np
    from fractions import Fraction
    from flint import arb
    from unica import classes as C
    from unica.speed import options
    monkeypatch.setattr(options, "noise", 1)
    dps, eps, n, rng = 16, Fraction(-1, 1000), 10, np.random.default_rng(3)
    with precision(dps + 60):
        T = acb_mat(n, n, [acb(int(i == j)) if i <= j else acb(arb(int(rng.integers(-99, 99)))) / 97 * acb(3) ** int(4 * (i - j))
                           for i in range(n) for j in range(n)])
        D = acb_mat(n, n, [C.exact_mu([0, -1, 1][i % 3], Fraction(0), eps) if i == j else acb(0) for i in range(n) for j in range(n)])
        exact = (T * D * T.inv()).mid()
    size = np.array([[abs(complex(x)) for x in row] for row in exact.tolist()])
    seen, first = [], C._first_order_errors                # the projectors before they are rounded for the output
    monkeypatch.setattr(C, "_first_order_errors", lambda Mb, projs, *a: seen.append((Mb, projs)) or first(Mb, projs, *a))
    with precision(dps):
        cen = C.census(exact, eps, dps=dps, err=1e-22 * size)      # more bits than the working precision, as from a loop
    assert [c.log_order for c in cen.classes] == [0, 0, 0]
    (A, projs), = seen
    with C.extra_precision(600):
        for P in projs:
            K = A.mid() * P.mid() - P.mid() * A.mid()
            assert C.maxabs(K.mid()) < 1e-38 * max(1.0, C.maxabs(P)) ** 2


@pytest.mark.parametrize("size, ok", [(1e-13, True), (0, False)])
def test_small_component_of_an_input_is_not_zero(monkeypatch, size, ok):
    """An input that is 10^-13 of the others in the null space, at 20 digits; and one that the conditions force to zero."""
    from unica.speed import options
    with precision(60):
        s = acb(size)
        block = SimpleNamespace(matrix=acb_mat([[1, -s, 0], [0, 1, -1]]), label="a", kind="exponent_no_pole", err=np.full((2, 3), 1e-20))
    for noise in (0, 1):
        monkeypatch.setattr(options, "noise", noise)
        ns = null_space([block], 3, 20)
        assert ns.dim == 1
        ns.reach = [abs(x) / max(abs(y) for y in ns.basis[0]) for x in ns.basis[0]]     # without the scaling of the columns
        out = normalise(ns, {0: 1})
        if ok and noise:
            assert abs(out["values"][1] * size - 1) < 1e-6
        else:
            assert out["contradiction"] and out["values"] is None
