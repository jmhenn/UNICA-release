"""Planner: letters, sides, lines and rules on a two-variable toy,
f = x^a y^b (x+y)^c with a = eps, b = -eps, c = 2 eps (and a constant)."""
from unica.io import de_from_dict
from unica.plan import line_side, make_spec, propose_lines, singular_locus, survey
from unica.run import run_spec

DE = {"vars": ["x", "y"], "masters": ["f", "one"],
      "A": {"x": [["eps/x + 2*eps/(x+y)", "0"], ["0", "0"]],
            "y": [["-eps/y + 2*eps/(x+y)", "0"], ["0", "0"]]}}
EPS = "-1/1000"
BASE = {"x": "-1", "y": "-2"}


def test_letters_and_flat():
    de = de_from_dict(DE)
    assert de.check_flat({"eps": EPS})["flat"]
    assert [L.name for L in singular_locus(de, {"eps": EPS})] == ["x", "y", "x + y"]


def test_side():
    assert line_side({"x": 1, "y": 1}, {"x": 1, "y": 1}) == 1
    assert line_side({"x": -1, "y": 0}, {"x": 1}) == -1
    assert line_side({"x": 1, "y": -1}, {"x": 1, "y": 1}) is None
    assert line_side({"x": 1, "y": -1}, None) == 1


def test_propose_and_survey():
    de = de_from_dict(DE)
    letters = singular_locus(de, {"eps": EPS})
    props = propose_lines(de, letters, BASE, {"eps": EPS}, prescription={"x": 1, "y": 1})
    best = props[0]
    assert best.score[:3] == (0, 0, 0) and best.side == 1
    sv = survey(de, [best.line], EPS, letters=letters, prescription={"x": 1, "y": 1}, log=lambda s: None)
    seen = {p["letters"][0]: {c["a"] for c in p["classes"]} for p in sv["lines"][0]["points"]}
    assert seen["x"] == {0, 1} and seen["y"] == {0, -1} and seen["x + y"] == {0, 2}


def test_rules_to_spec():
    de = de_from_dict(DE)
    rules = {"x": [], "y": ["R"], "x+y": {"rows": ["P"], "reason": "test"}}
    both = {"x0": BASE, "dir": {"x": 1, "y": 2}}       # all three letters vanish at t = 1
    spec = make_spec(de, DE, [both], rules, EPS)
    assert spec["skipped"][0]["letters"] == ["x", "y", "x + y"] and not spec["lines"][0]["points"]
    line = {"x0": BASE, "dir": {"x": 1, "y": 1}}       # x: t = 1, x+y: t = 3/2, y: t = 2
    spec = make_spec(de, DE, [line], {"x+y": rules["x+y"]}, EPS, known={"one": "1"}, dps=25, verify=False)
    assert [(p["t"], p["letters"]) for p in spec["lines"][0]["points"]] == [("3/2", ["x + y"])]
    res = run_spec(spec, log=lambda s: None)
    assert res["count"]["free"] == 1                   # P at x+y = 0 removes f


def test_adjacent_only_with_coincident_letters():
    """The flags of all letters count, in any order, and a point that loses its conditions is
    listed (review, M8).  On the line x = 0 at t = 1/2, x = 3 and y = 1 at t = 2."""
    P = {"vars": ["x", "y"], "masters": ["f"], "A": {"x": [["eps/x+eps/(x-3)"]], "y": [["eps/(y-1)"]]}}
    line = {"x0": {"x": "-1", "y": "-1"}, "dir": {"x": "2", "y": "1"}}
    F, near = {"conditions": ["exponent_no_pole"]}, {"conditions": ["exponent_no_pole"], "adjacent_only": True}
    for a, b, kept in ((F, near, 0), (near, F, 0), (near, near, 0), (F, F, 1)):
        s = make_spec(de_from_dict(P), P, [line], {"x-3": a, "y-1": b}, EPS)
        assert len(s["lines"][0]["points"]) == kept and [x["t"] for x in s["skipped"]] == ["2"] * (1 - kept)


def test_default_exponent_condition_only_at_real_points():
    P = {"vars": ["x"], "masters": ["f"], "A": {"x": [["eps/(x-1)+eps*x/(x^2+1)"]]}}
    line = {"x0": {"x": "0"}, "dir": {"x": "1"}}
    s = make_spec(de_from_dict(P), P, [line], {"default": ["exponent_no_pole"]}, EPS)
    assert [p["t"] for p in s["lines"][0]["points"]] == ["1"] and len(s["skipped"]) == 2
    s = make_spec(de_from_dict(P), P, [line], {"default": ["exponent_no_pole"], "x^2+1": ["exponent_no_pole"]}, EPS)
    assert len(s["lines"][0]["points"]) == 3 and len(s["notes"]) == 2 and not s["skipped"]
