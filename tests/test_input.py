"""Reading and restricting differential equations: zero denominators, base point, integrability."""
from fractions import Fraction

import pytest
from flint import fmpq, fmpq_poly

from unica.expr import Dual, Rat, ZeroDenominator, evaluate, parse
from unica.io import de_from_dict

EPS = {"eps": "-1/1000"}


@pytest.mark.parametrize("text", ["0/0", "0/(x-x)", "(d-4)/(d-4)", "0*(1/(x-x))", "0*x^(-1)*(d-4)^-2", "x/(d-4)", "(0/(x-x))^0"])
def test_zero_denominator_raises(text):
    for x in (fmpq(3), Rat(fmpq_poly([3, 1])), Dual(3, 1)):
        with pytest.raises(ZeroDenominator):
            evaluate(parse(text), {"x": x, "d": fmpq(4)})


def test_zero_factors():
    env = {"x": Rat(fmpq_poly([0, 1])), "d": fmpq(4)}
    assert evaluate(parse("(d-4)/x"), env).is_zero()
    r = evaluate(parse("(x-1)/(x-1)"), env)                # a function of t, not a value: it cancels
    assert r.num == 1 and r.den == 1
    assert evaluate(parse("(d-4)^0"), env) == 1


def test_removable_factor_in_a_parameter():
    de = de_from_dict({"var": "t", "A": [["(d-4)/(d-4)/(t-1)"]]})
    with pytest.raises(ZeroDenominator, match="cancel"):
        de.restrict(None, {"d": "4"})
    assert len(de.restrict(None, {"d": "5"}).singular_points()) == 1


def test_d_and_eps_must_agree():
    de = de_from_dict({"var": "t", "A": [["(d-4)/(t-1)"]]})
    with pytest.raises(ValueError, match="contradict"):
        de.restrict(None, {"d": "4", "eps": "-1/10"})
    de.restrict(None, {"d": "21/5", "eps": "-1/10"})
    de.restrict(None, {"d": "31/5", "d0": "6", "eps": "-1/10"})


def test_dual_is_the_derivative():
    tree = parse("(x^3-2)/(x+1)^2 - 5/x + x^-3*(2-x)")
    f = evaluate(tree, {"x": Rat(fmpq_poly([0, 1]))})
    x = fmpq(7, 3)
    v = evaluate(tree, {"x": Dual(x, 1)})
    assert v.a == f(x) and v.b == f.diff()(x)


def test_base_point_on_the_singular_locus():
    A = {"x": [["eps/x"]], "y": [["eps/y"]]}
    de = de_from_dict({"vars": ["x", "y"], "A": A})
    line = lambda y: {"x0": {"x": "-1", "y": y}, "dir": {"x": 1}}
    with pytest.raises(ValueError, match="singular locus"):     # y = 0 is constant on the line
        de.restrict(line("0"), EPS)
    de.restrict(line("-1"), EPS)
    dlog = de_from_dict({"vars": ["x", "y"], "letters": ["x", "y"], "matrices": [[["1"]], [["1"]]]})
    with pytest.raises(ValueError, match="letter number 2"):
        dlog.restrict(line("0"), EPS)


def test_flatness():
    bad = {"vars": ["x", "y"], "A": {"x": [["eps/x", "0"], ["1/(x-y)", "0"]], "y": [["0", "0"], ["-1/(x-y)", "0"]]}}
    r = de_from_dict(bad).check_flat(EPS)
    assert not r["flat"] and r["failed"] == [("x", "y")]
    with pytest.raises(ValueError, match="not integrable"):
        de_from_dict(bad).require_flat(EPS)
    # f = x^eps y^(2 eps) (x+y)^eps
    A = {"x": [["eps/x+eps/(x+y)"]], "y": [["2*eps/y+eps/(x+y)"]]}
    assert de_from_dict({"vars": ["x", "y"], "A": A}).require_flat(EPS)["flat"]
    A["y"] = [["2*eps/y+2*eps/(x+y)"]]
    assert not de_from_dict({"vars": ["x", "y"], "A": A}).check_flat(EPS)["flat"]


def test_flatness_dlog():
    def d(m2):
        return de_from_dict({"vars": ["x", "y"], "letters": ["x", "y"], "matrices": [[["1", "0"], ["0", "2"]], m2]})
    assert d([["3", "0"], ["0", "1"]]).check_flat(EPS)["flat"]
    assert not d([["3", "1"], ["0", "1"]]).check_flat(EPS)["flat"]
