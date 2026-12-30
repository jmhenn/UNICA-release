"""The exact number of conditions of a point (unica.exact) against the census of the loop matrix."""
from fractions import Fraction

import pytest

from test_speed import FAMILY, same
from toys import FIN, POLE, line_de, quiet, spec
from unica.exact import LocalAnalysis
from unica.run import build_pass
from unica.specification import load_lines
from unica.speed import configure

LOG = line_de(("0", "0"), ("1/(t-2)", "0"))                               # I2 = c1 log(t - 2) + c2
RESONANT = line_de(("0", "0"), ("1/(t-2)^2+1/(t-2)", "1/(t-2)"))          # exponents 0 and 1, coupled by a pole of order 2
JORDAN = line_de(("eps/(t-2)", "0"), ("1/(t-2)^3", "eps/(t-2)-2/(t-2)"))  # one class a = 1 with a logarithm
COMPLEX = line_de(("2*eps*t/(t^2+4)", "0"), ("1/(t^2+4)", "1/(t-3)"))
IRRATIONAL = line_de(("2*eps*t/(t^2-5)", "0"), ("1/(t^2-5)", "-2*t/(t^2-5)"))
HIGH = line_de(("0", "1/(t-2)^2"), ("eps^2", "0"))                        # pole of order 2 in a diagonal block
LOGS = {"forbid": "a < 0", "nolog": "a >= 0", "name": "logs"}
POLES = {"nopole": True, "name": "poles"}


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    yield
    configure()


@pytest.mark.parametrize("de,points", [
    (FAMILY, ("1", "2", "3", "inf")), (POLE, ("1", "inf")), (LOG, ("2", "inf")), (RESONANT, ("2", "inf")), (JORDAN, ("2", "inf")),
    (COMPLEX, ("3", "inf")), (IRRATIONAL, ("sqrt(5)", "-sqrt(5)", "inf"))])
def test_ranks(de, points):
    for conditions in ([LOGS, POLES], ["analyticity"]):
        s = spec(de, {t: conditions for t in points}, {}, eps="-5/89")
        old, new = same(s, "exact=0", "exact=1")
        for a, b in zip(old.points, new.points):
            assert b.get("apparent") or b["exact"] == sum(a["conditions"].values())
            assert not any("differ" in x for x in b.get("notes", []))
            assert [(c["a"], c["f"], c["mult"]) for c in a["classes"]] == [(c["a"], c["f"], c["mult"]) for c in b["classes"]]


def test_undecided_points_are_computed():
    (_, de), = load_lines(spec(HIGH, {"2": FIN}, {}))[0]
    x = LocalAnalysis(de, Fraction(-5, 89), 8, 4, 2).at(de.singular_points()[0])
    assert not x.decided and x.ranks(FIN) is None


def test_enough():
    s = spec(FAMILY, {t: FIN for t in ("1", "2", "3")}, {}, verify=False)
    full = build_pass(s, log=quiet)
    ranks = {p["t"]: p["exact"] for p in full.points if "exact" in p}
    some = build_pass(dict(s, known={"m2": "1"}, speed="enough=1"), log=quiet)
    assert len(some.points) <= len(full.points) and all(p["exact"] == ranks[p["t"]] for p in some.points if "exact" in p)
