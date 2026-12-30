"""Declared normalisation factors: I_i = r_i F_i, conditions imposed on F.

The Feynman integrals of the toy are F1 = const, F2 = F1 (no pole at the singular point);
the differential equation is written for I = r F, dI/dt = (A_F + r'/r) I."""
from fractions import Fraction

import mpmath as mp
import pytest
import sympy as sp

from toys import FIN, line_de, quiet, run, spec
from unica.normalisation import NormalisationError, parse_factor
from unica.run import build_pass

NUF = ["analyticity"]


def toy(dlog, sign="1"):
    """F2' = sign * 2 (F1 - F2)/(t-1) and F3 = const, with I1, I2 = r F1, r F2 and dlog = r'/r."""
    return line_de((dlog, "0", "0"), (f"{sign}*2/(t-1)", f"{dlog}-{sign}*2/(t-1)", "0"), ("0", "0", "0"),
                   masters=["I1", "I2", "F3"])


def both(r):
    return {"I1": r, "I2": r}


FACTORS = [("sqrt(t-1)", "1/2/(t-1)"), ("(t-1)**(1/3)", "1/3/(t-1)"), ("(t-1)**(-2/3)", "-2/3/(t-1)"),
           ("(t-1)**eps", "eps/(t-1)"), ("(t-1)**(-eps)/sqrt(t-1)", "-eps/(t-1)-1/2/(t-1)"), ("1/(t-1)", "-1/(t-1)"),
           ("(t-1)**2", "2/(t-1)"), ("sqrt((t-1)*(t-3))", "1/2/(t-1)+1/2/(t-3)"),
           ("sqrt(t**2-2)/(t-1)", "t/(t^2-2)-1/(t-1)")]


@pytest.mark.parametrize("r,dlog", FACTORS)
def test_exact_answer_with_the_declaration(r, dlog):
    s = spec(toy(dlog), {"1": FIN}, {"I1": "1", "F3": "1"}, normalisation=both(r))
    res = run(s)
    assert res["points"][0]["conditions"] == {"exponent_no_pole": 1} and res["points"][0]["normalised_masters"] == [0, 1]
    assert res["status"] == "verified" and abs(mp.mpmathify(res["values"]["I2"]) - 1) < 1e-20
    assert res["normalisation"] == {"all lines": both(r)}


@pytest.mark.parametrize("r,dlog", [FACTORS[0], FACTORS[1], FACTORS[7]])
def test_without_the_declaration_the_solution_is_lost(r, dlog):
    res = run(spec(toy(dlog), {"1": FIN}, {"I1": "1", "F3": "1"}))
    assert res["status"] in ("failed", "incomplete") and "values" not in res
    assert res["points"][0]["conditions"]["exponent_no_pole"] == 2                # both I1 and I2 are removed
    assert any("declare it" in x for x in res["warnings"])


def test_square_root_of_a_quadratic_in_the_kinematics():
    """r = sqrt(s (s-4)) on the line s = -1 + t; singular points t = 1 and t = 5."""
    r = "1/2/s+1/2/(s-4)"
    de = {"vars": ["s"], "masters": ["I1", "I2", "F3"],
          "A": {"s": [[r, "0", "0"], ["2/s", f"{r}-2/s", "0"], ["0", "0", "0"]]}}
    s = spec(de, {"1": FIN, "5": FIN}, {"I1": "1", "F3": "1"}, real=True)
    s["lines"][0]["line"] = {"x0": {"s": "-1"}, "dir": {"s": "1"}}
    s["lines"][0]["normalisation"] = both("sqrt(s*(s-4))")                  # per line
    res = run(s)
    assert [p["conditions"]["exponent_no_pole"] for p in res["points"]] == [1, 0]
    assert res["status"] == "verified" and abs(mp.mpmathify(res["values"]["I2"]) - 1) < 1e-20


def test_infinity():
    """F2 = F1 + c (t-1)^2 has a pole at infinity; I = sqrt(t-1) F."""
    points = {"inf": NUF}
    known = {"I1": "1", "F3": "1"}
    res = run(spec(toy("1/2/(t-1)", "-1"), points, known, normalisation=both("sqrt(t-1)")))
    assert res["status"] == "verified" and abs(mp.mpmathify(res["values"]["I2"]) - 1) < 1e-20
    assert "values" not in run(spec(toy("1/2/(t-1)", "-1"), points, known))


def test_a_constant_factor_does_not_matter():
    values = [run(spec(toy("1/2/(t-1)"), {"1": FIN}, {"I1": "1", "F3": "1"}, normalisation=both(r)))["values"]["I2"]
              for r in ("sqrt(t-1)", "sqrt(1-t)", "-7*sqrt(3-3*t)")]
    assert max(abs(mp.mpmathify(v) - 1) for v in values) < 1e-20


@pytest.mark.parametrize("r,text", [("sqrt(t-101/100)", "inside or close to the loop"), ("0*t", "vanishes"),
                                    ("1+sqrt(t)", "not a rational function"), ("sqrt(x)", "no value for x"),
                                    ("(t-1)**t", "not a rational number"), ("log(t)", "not a rational function"),
                                    ("sqrt((", "cannot read")])
def test_refused(r, text):
    with pytest.raises(NormalisationError, match=text):
        run(spec(toy("1/2/(t-1)"), {"1": FIN}, {"I1": "1"}, normalisation=both(r)))


def test_unknown_master():
    with pytest.raises(ValueError, match="no master 'I7'"):
        run(spec(toy("0"), {"1": FIN}, {"I1": "1"}, normalisation={"I7": "sqrt(t-1)"}))


def test_parse_factor():
    f = parse_factor("(4*t-4)**(1/2)*(t-1)/sqrt(t*t+1)", {"t": sp.Symbol("_t")})
    assert dict(f.powers) == {("-1", "1"): Fraction(3, 2), ("1", "0", "1"): Fraction(-1, 2)}


def test_the_same_conditions_as_for_the_equation_of_F():
    """Row spaces: conditions from I = r F with the declaration, and from the equation of F."""
    from unica.blocks import residuals
    a = build_pass(spec(toy("1/3/(t-1)"), {"1": FIN}, {}, normalisation=both("(t-1)**(1/3)")), 1, log=quiet)
    b = build_pass(spec(toy("0"), {"1": FIN}, {}), 1, log=quiet)
    assert [x.rank for x in a.blocks] == [x.rank for x in b.blocks] == [1]
    for blocks in (a, b):
        assert residuals(blocks, [1, 1, 5])[0]["digits"] > 25 and residuals(blocks, [1, 2, 5])[0]["digits"] < 2
