"""The scout (unica.scout): same free constants and values as with all points."""
import json

import pytest

from test_speed import FAMILY
from toys import line_de, quiet, run, spec
from unica import compiled
from unica.__main__ import main
from unica.run import NotEnough, build_pass, run_spec
from unica.scout import _FLAGS
from unica.speed import configure

pytestmark = pytest.mark.skipif(compiled.library("_scout", _FLAGS) is None, reason="no C compiler")
EPS = "-7/113"
# exponent +eps at t = 2 and t = 3 for the same integral: the two points give the same condition
TWICE = line_de(("eps/(t-2)+eps/(t-3)", "0"), ("1/(t-2)", "-eps/(t-3)"))
APART = line_de(("eps/(t-2)", "0"), ("1/(t-2)", "eps/(t-3)"))             # two independent conditions
BLOWUP = line_de(("eps/(t-2)", "0"), ("10^9/(t-1)^4", "0"))              # overflows in double precision at t = 1


@pytest.fixture(autouse=True)
def _restore(monkeypatch):
    monkeypatch.delenv("UNICA_SPEED", raising=False)
    yield
    configure()


def exponent(de, points, known=None, **keys):
    return spec(de, {t: ["exponent"] for t in points}, known or {}, eps=EPS, real=True, **keys)


def both(s):
    """Results without and with the scout: the same free constants and the same values."""
    a, b = run(s, verify=False), run(dict(s, scout=True), verify=False)
    assert "scout" in b and "scout" not in a, b.get("header", {}).get("notes")
    assert a["null_space"]["null_dim"] == b["null_space"]["null_dim"] == b["scout"]["free"]
    x, y = ([complex(v.replace(" ", "")) for v in r["values"].values()] for r in (a, b))
    assert len(x) == len(y) == a["N"] and all(abs(u - v) < 1e-12 * (1 + abs(u)) for u, v in zip(x, y))
    return b["scout"]


def test_repeated_conditions_are_left_out():
    found = both(exponent(TWICE, ("2", "3"), {"m1": "1"}))
    assert found["free"] == 1 and len(found["chosen"]) == 1 and len(found["left_out"]) == 1 and not found.get("fallback")


def test_family():
    both(exponent(FAMILY, ("1", "2", "3"), {"m1": "1", "m2": "1/3"}))


def test_need(tmp_path):
    s = exponent(APART, ("2",), scout={"need": 0})
    with pytest.raises(NotEnough) as e:
        run_spec(s, log=quiet)
    assert e.value.record["free"] == 1
    with pytest.raises(NotEnough) as none:                                 # no point gives a condition
        run_spec(exponent(FAMILY, ("3",), scout={"need": 0}), log=quiet)
    assert none.value.record["free"] == 3
    path, out = tmp_path / "s.json", tmp_path / "o.json"
    path.write_text(json.dumps({k: v for k, v in s.items() if k != "scout"}))
    assert main(["run", str(path), "--need", "0", "-o", str(out)]) == 2
    assert json.loads(out.read_text())["status"] == "incomplete"
    assert main(["scout", str(path), "-o", str(out)]) == 0 and json.loads(out.read_text())["free"] == e.value.record["free"]


def test_wrong_choice_is_repaired(monkeypatch):
    """The scout is made to leave out a point that is needed: the other points are then computed as well."""
    import unica.scout as module
    monkeypatch.setattr(module, "_choose", lambda points, n: (points[:1], 1.0))
    s = exponent(APART, ("2", "3"), verify=False)
    full, repaired = build_pass(s, log=quiet), build_pass(dict(s, scout=True), log=quiet)
    record = repaired.header["scout"]
    assert record["free_computed"] > record["free"] and record["fallback"]
    assert len(repaired.points) == len(full.points)


@pytest.mark.parametrize("s,why", [
    (exponent(TWICE, ("2", "inf")), "not a real point"),
    (dict(exponent(TWICE, ("2", "3")), real=False), "not real"),
    (spec(TWICE, {"2": ["analyticity"]}, {}, eps=EPS, real=True), "other than")])
def test_not_applicable(s, why):
    """The program then runs as without the scout and says so."""
    if "inf" in str(s["lines"][0]["points"]):
        s["lines"][0]["points"][1]["conditions"] = ["analyticity"]
    old, new = build_pass(dict(s, verify=False), log=quiet), build_pass(dict(s, verify=False, scout=True), log=quiet)
    assert any("scout not used" in x and why in x for x in new.header["notes"]), new.header["notes"]
    assert [p["conditions"] for p in old.points] == [p["conditions"] for p in new.points]


def test_overflow_does_not_stop_the_run():
    s = exponent(BLOWUP, ("1", "2"), verify=False)
    old, new = build_pass(s, log=quiet), build_pass(dict(s, scout=True), log=quiet)
    assert len(new.points) <= len(old.points)
    assert run(s)["null_space"]["null_dim"] == run(dict(s, scout=True))["null_space"]["null_dim"]


def test_unknown_key():
    with pytest.raises(ValueError):
        run_spec(exponent(TWICE, ("2",), scout={"neeed": 1}), log=quiet)
