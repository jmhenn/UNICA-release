"""The label (b, a, f) of an exponent b + f + a eps at one numerical eps.

At eps = -1/10, -1/7, -6/7 several labels of the window are the same number (0 = 1/2 + 5 eps).  The exact analysis
takes the classes from a second eps (default), or, with one eps only, makes no decision where an exponent has two labels."""
import json
from fractions import Fraction

import pytest

from unica.classes import CensusError
from unica.exact import ALIAS_FACTOR, LocalAnalysis
from unica.run import build_pass, run_spec
from unica.specification import GENERIC_EPS, load_lines, load_spec

quiet = lambda *a: None
COARSE = ["-1/10", "-1/7", "-6/7"]


def box(root, eps, **more):
    s = load_spec(root / "examples/box/spec.json")
    s.update(eps=eps, jobs=1, checks={}, **more)
    return s


@pytest.mark.parametrize("eps", COARSE)
def test_box_at_coarse_eps(root, eps):
    s = load_spec(root / "examples/box/spec.json")
    s.update(eps=eps, jobs=1, checks={k: v for k, v in s["checks"].items() if k in ("Bs", "Bt")})     # formulas valid at any eps
    r = run_spec(s, log=quiet)
    assert r["status"] == "verified" and r["null_space"]["null_dim"] == 1
    assert min(r["checks"].values()) > 25


@pytest.mark.parametrize("eps", COARSE)
def test_one_eps_only_refuses(root, eps, tmp_path):
    """Without the second eps (labels=0, or an equation without the symbol eps) a coarse eps is an error, not a result."""
    with pytest.raises(CensusError, match="resonant"):
        run_spec(box(root, eps, speed={"labels": 0}), log=quiet)
    de = (root / "examples/box/de.json").read_text().replace("eps", f"({eps})")
    (tmp_path / "de.json").write_text(de)
    s = box(root, eps)
    for line in s["lines"]:
        line["de"] = str(tmp_path / "de.json")
    with pytest.raises(CensusError, match="resonant"):
        run_spec(s, log=quiet)


def test_one_eps_only_at_a_safe_eps(root, tmp_path):
    (tmp_path / "de.json").write_text((root / "examples/box/de.json").read_text().replace("eps", "(-1/1009)"))
    s = box(root, "-1/1009")
    for line in s["lines"]:
        line["de"] = str(tmp_path / "de.json")
    r = run_spec(s, log=quiet)
    assert (r["status"], r["null_space"]["null_dim"]) == ("verified", 1)


def clashes(eps, window=(8, 4, 2)):
    """Exact: the exponents with two labels, |a| <= ALIAS_FACTOR amax for the second one."""
    amax, dmax, adenom = window
    inside, both = {}, set()
    for wide in (False, True):
        for f in sorted({Fraction(j, d) for d in range(1, dmax + 1) for j in range(d)}):
            for k in range(-ALIAS_FACTOR * amax * adenom, ALIAS_FACTOR * amax * adenom + 1):
                if (abs(k) > amax * adenom) != wide:
                    continue
                x = (f + Fraction(k, adenom) * eps) % 1
                if x in inside and inside[x] != (k, f):
                    both.add(x)
                elif not wide:
                    inside[x] = (k, f)
    return both


@pytest.mark.parametrize("eps,clash", [("-1/1000", False), ("-1/1009", False), ("-1/3000", False), ("-997/9973", False), ("-3/53", True), ("-4/67", False),
                                       (str(GENERIC_EPS), False), ("-1/10", True), ("-1/7", True), ("-6/7", True), ("-1/100", True), ("-3/100", True)])
def test_table_records_every_clash(root, eps, clash):
    """The table modulo a prime sees exactly the clashes of the exact numbers.  (-3/53, -3/100 and -1/100 clash only with
    labels outside the window, |a| > 8.)"""
    s = load_spec(root / "examples/box/spec.json")
    an = LocalAnalysis(load_lines(s)[0][0][1], Fraction(eps), 8, 4, 2)
    red, _ = an._with_root(None)
    an._table(red.p)
    exact = clashes(Fraction(eps))
    assert bool(exact) == clash
    assert bool(an._clash[red.p]) == clash                 # no false clash modulo the prime, and (integer parts away from the ends):
    assert {(x.numerator * pow(x.denominator, -1, red.p) + b) % red.p for x in exact for b in range(-50, 51)} <= set(an._clash[red.p])


def test_safe_eps_rule():
    """A prime factor of the denominator above (1 + ALIAS_FACTOR) amax adenom = 64 (and above dmax): no label of the window is
    equal to another label with |a| <= ALIAS_FACTOR amax."""
    for q in (97, 101, 1009, 2 * 97, 12 * 101):
        for p in (-1, -3, 5):
            assert not clashes(Fraction(p, q))
    assert clashes(Fraction(-1, 96)) and clashes(Fraction(-1, 10))


def structure(tmp_path, entry, eps):
    """The exact analysis at t = 0 of the 1 x 1 equation dI/dt = entry I."""
    (tmp_path / "de.json").write_text(json.dumps({"vars": ["x"], "masters": ["I"], "A": {"x": [[entry]]}}))
    s = {"eps": eps, "dps": 20, "_dir": str(tmp_path), "check_integrability": False,
         "lines": [{"name": "L", "de": "de.json", "line": {"x0": {"x": "-1"}, "dir": {"x": "1"}}, "points": [{"t": "1", "conditions": ["exponent_no_pole"]}]}]}
    de = load_lines(s)[0][0][1]
    return LocalAnalysis(de, Fraction(eps), 8, 4, 2).at(de.singular_points()[0])


def test_exponent_that_is_not_linear_in_eps(tmp_path):
    """10 eps^2 - eps is -2 eps at eps = -1/10 and would be read as the class (-2, 0); at the second eps it has no label."""
    x = structure(tmp_path, "(10*eps^2 - eps)/x", "-1/10")
    assert not x.decided and "second eps" in x.why
    x = structure(tmp_path, "-2*eps/x", "-1/10")
    assert x.decided and x.classes == {(-2, Fraction(0)): 1}
    x = structure(tmp_path, "(3/2 + 5*eps)/x", "-1/10")              # exponent 1 at this eps, class (5, 1/2)
    assert x.decided and x.classes == {(5, Fraction(1, 2)): 1} and x.ranks(["exponent_no_pole"]) == [1]


def test_true_resonance_is_undecided(tmp_path):
    (tmp_path / "de.json").write_text(json.dumps({"vars": ["x"], "masters": ["I", "J"], "A": {"x": [["0", "0"], ["1/x", "(1/2 + 5*eps)/x"]]}}))
    s = {"eps": "-1/10", "dps": 20, "_dir": str(tmp_path), "check_integrability": False,
         "lines": [{"name": "L", "de": "de.json", "line": {"x0": {"x": "-1"}, "dir": {"x": "1"}}, "points": [{"t": "1", "conditions": ["exponent_no_pole"]}]}]}
    de = load_lines(s)[0][0][1]
    x = LocalAnalysis(de, Fraction(-1, 10), 8, 4, 2).at(de.singular_points()[0])
    assert not x.decided and x.why.startswith("resonance")


def test_workers_get_the_second_eps(root):
    """jobs = 2: the equation at the second eps travels to the worker processes."""
    s = load_spec(root / "examples/box/spec.json")
    s.update(eps="-1/10", jobs=2, checks={})
    r = run_spec(s, log=quiet)
    assert (r["status"], r["null_space"]["null_dim"]) == ("verified", 1)
    for fork in (0, 1):
        s["speed"] = {"fork": fork}
        assert [sum(p["conditions"].values()) for p in build_pass(s, 1, log=quiet).points] == [3, 3, 3, 2]


def test_dimension_as_parameter(root):
    """params with d instead of eps: the second eps replaces both."""
    s = load_spec(root / "examples/box/spec.json")
    s.update(eps="-1/10", jobs=1, params={"d": "21/5", "d0": "4"})
    de = load_lines(s)[0][0][1]
    assert de.meta["_generic"][0] == GENERIC_EPS


@pytest.mark.parametrize("labels", [1, 0])
def test_exponent_outside_the_lattice(tmp_path, labels):
    """Exponent -1/5 (f = 1/5 is not in the window) at eps = -1/160 equals the label (a = -8, f = 3/4, b = -1).  Found by the
    second reader of the option labels: the run was `verified` with one condition instead of an error."""
    (tmp_path / "de.json").write_text(json.dumps({"vars": ["x"], "masters": ["I", "J"],
                                                  "A": {"x": [["(-1/5)/(x-1)", "0"], ["1/(x+1)", "eps/(x-1)"]]}}))
    s = {"eps": "-1/160", "dps": 20, "_dir": str(tmp_path), "check_integrability": False, "speed": {"labels": labels},
         "lines": [{"name": "L", "de": "de.json", "line": {"x0": {"x": "0"}, "dir": {"x": "1"}}, "points": [{"t": "1", "conditions": ["exponent_no_pole"]}]}]}
    from unica.speed import options
    options.labels = labels
    try:
        de = load_lines(s)[0][0][1]
        x = LocalAnalysis(de, Fraction(-1, 160), 8, 4, 2).at(min(de.singular_points(), key=lambda p: abs(p.value - 1)))
    finally:
        options.labels = 1
    assert not x.decided and ("second eps" if labels else "edge of the window") in x.why


# ---------------------------------------------------------------------------------------------------------------------
# A point that the second eps cannot label was sent to the loop matrix,
# whose census, at one eps, gave it the label of another exponent: `verified` with I0 = 0 instead of a free constant.

def toy(tmp_path, entry, eps, condition, **more):
    """dI/dx = diag(entry, -eps/x) I with I1 = 1 known, one condition at x = 0."""
    (tmp_path / "de.json").write_text(json.dumps({"vars": ["x"], "masters": ["I0", "I1"], "A": {"x": [[entry, "0"], ["0", "-eps/x"]]}}))
    return {"eps": eps, "dps": 20, "_dir": str(tmp_path), "check_integrability": False, "jobs": 1, "known": {"I1": "1"},
            "lines": [{"name": "L", "de": "de.json", "line": {"x0": {"x": "-1"}, "dir": {"x": "1"}},
                       "points": [{"t": "1", "conditions": [condition]}]}], **more}


@pytest.mark.parametrize("entry, eps, condition, window", [
    ("(1/5)/x", "-1/130", "P", None),                      # 1/5 = 1/4 + (13/2) eps: f = 1/5 is not in the window
    ("(1/5)/x", "-3/65", "P", None),
    ("-30*eps/x", "-1/130", "P", None),                    # |a| = 30 > 3 amax, equal to 1/4 + (5/2) eps
    ("-13*eps/x", "-1/26", "exponent_no_pole", {"amax": 3, "dmax": 2, "adenom": 1}),       # a small window: equal to 1/2
    ("(130*eps^2 - eps)/x", "-1/130", "exponent_no_pole", None),   # not linear in eps: equal to -2 eps
])
def test_the_loop_matrix_cannot_label_what_the_second_eps_cannot(tmp_path, entry, eps, condition, window):
    s = toy(tmp_path, entry, eps, condition, **({"classes": window} if window else {}))
    with pytest.raises(CensusError, match="cannot be confirmed at a second value"):
        run_spec(s, log=quiet)
    with pytest.raises(CensusError):                        # the loop matrix alone (no local series): the same
        run_spec({**s, "speed": {"local": 0}}, log=quiet)


def test_the_loop_matrix_agrees_with_the_second_eps(tmp_path):
    """A point that is sent to the loop matrix on purpose (local=0) passes the comparison when the classes are right."""
    s = toy(tmp_path, "(1/2 - 3*eps)/x", "-1/1009", "exponent_no_pole", speed={"local": 0})
    r = run_spec(s, log=quiet)
    assert r["status"] == "incomplete" and [(c["a"], c["f"]) for c in r["points"][0]["classes"]] == [(-1, "0"), (-3, "1/2")]


def test_infinity_is_held_to_the_second_eps(tmp_path):
    s = toy(tmp_path, "(1/5)/x", "-1/130", "P")
    s["lines"][0]["points"] = [{"t": "inf", "conditions": ["P"]}]
    with pytest.raises(CensusError, match="cannot be confirmed at a second value"):
        run_spec(s, log=quiet)


def test_multiplicities_and_integers_are_compared(tmp_path):
    """The classes at the eps of the run must be those of the second eps with the same multiplicities and integers."""
    s = toy(tmp_path, "-2*eps/x", "-1/1009", "exponent_no_pole")
    de = load_lines(s)[0][0][1]
    point = de.singular_points()[0]
    right = LocalAnalysis(de, Fraction(-1, 1009), 8, 4, 2).at(point)
    assert right.decided and right.classes == {(-2, Fraction(0)): 1, (-1, Fraction(0)): 1}
    for wrong in ({(-2, Fraction(0)): 2, (-1, Fraction(0)): 1}, {(-2, Fraction(0)): 1, (-1, Fraction(0)): 1, (0, Fraction(0)): 1}):
        x = LocalAnalysis(de, Fraction(-1, 1009), 8, 4, 2, labels={str(point.factor): wrong}).at(point)
        assert not x.decided and "same a, b, f at both values" in x.why
    # a pole that moves with eps and meets x = 0 at eps = -1/10: the equation there is (1 + eps)/x, the integer differs
    s = toy(tmp_path, "eps/x + 1/(x - 1 - 10*eps)", "-1/10", "P")
    de = load_lines(s)[0][0][1]
    x = LocalAnalysis(de, Fraction(-1, 10), 8, 4, 2).at(min(de.singular_points(), key=lambda p: abs(p.value - 1)))
    assert not x.decided and "integer parts" in x.why


def test_dimension_under_another_name_is_refused(tmp_path):
    """D = 4 - 2 eps given as a number would stay at its value in the equation at the second eps."""
    s = toy(tmp_path, "(-5*(4 - D)/2)/x", "-1/10", "exponent_no_pole", params={"D": "21/5"})
    with pytest.raises(ValueError, match="dimension"):
        load_lines(s)
