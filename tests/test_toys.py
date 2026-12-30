"""Toy systems with exact answers: Euler integrals of Gauss type,

    F(z) = int_0^1 x^(b-1) (1-x)^(c-b-1) (1-z x)^(-a) dx = B(b, c-b) 2F1(a, b; c; z),

masters (F, z F').  Exponents: 0, 1-c at z = 0;  0, c-a-b at z = 1;  a, b at z = infinity.
F is holomorphic at z = 0, which is the condition imposed; everything else is checked.
Run with:  python -m pytest -q tests
"""
from fractions import Fraction

import mpmath as mp
from flint import acb, acb_mat

from unica.classes import census
from unica.io import line_de_from_dict
from unica.paths import route_to
from unica.run import run_spec
from unica.transport import Transporter, precision, maxabs


def gauss_de(a, b, c, z0="-1", direction="1"):
    """Line z = z0 + direction * t for the Gauss system with sympy-string parameters."""
    z = f"(({z0}) + ({direction})*t)"
    A = [["0", f"({direction})/{z}"],
         [f"({direction})*({a})*({b})/(1-{z})",
          f"({direction})*(1-({c}) + (({a})+({b}))*{z})/({z}*(1-{z}))"]]
    return {"masters": ["F", "zdF"], "var": "t", "A": A}


def gauss_values(a, b, c, z, eps):
    with mp.workdps(80):
        a, b, c = (mp.mpmathify(_ev(v, eps)) for v in (a, b, c))
        pre = mp.beta(b, c - b)
        F = pre * mp.hyp2f1(a, b, c, z)
        G = z * pre * a * b / c * mp.hyp2f1(a + 1, b + 1, c + 1, z)
        return F, G


def _ev(s, eps):
    import sympy as sp
    return str(sp.N(sp.sympify(s).subs(sp.Symbol("eps"), sp.Rational(str(eps))), 60))


def spec_for(a, b, c, conditions, eps="-1/1000", z0="-1", direction="1", dps=40, extra_points=()):
    de = gauss_de(a, b, c, z0, direction)
    t_zero = str((Fraction(0) - Fraction(z0)) / Fraction(direction))   # z = 0
    zq = Fraction(z0)
    F, G = gauss_values(a, b, c, mp.mpf(zq.numerator) / zq.denominator, eps)
    return {"eps": eps, "dps": dps,
            "lines": [{"name": "L", "de": de,
                       "points": [{"t": t_zero, "conditions": conditions}, *extra_points]}],
            "known": {"F": mp.nstr(F, 70)}, "checks": {"zdF": mp.nstr(G, 70)}}


QUIET = lambda s: None


def test_positive_exponents_are_forbidden():
    r = run_spec(spec_for("1+eps", "-eps", "1-2*eps", ["P"]), log=QUIET)
    assert r["null_space"]["null_dim"] == 1
    assert r["points"][0]["classes"] == [{"a": 0, "f": "0", "mult": 1, "logs": 0},
                                         {"a": 2, "f": "0", "mult": 1, "logs": 0}]
    assert r["checks"]["zdF"] > 35
    assert r["verify"]["digits_min"] > 30


def test_logarithms_and_single_valuedness():
    # c = 1: exponents 0, 0 at z = 0 -> a logarithm; F is holomorphic, so no log.
    for conditions in (["L"], ["R"], [{"nolog": "a == 0 and f == 0"}]):
        r = run_spec(spec_for("1/2+eps", "1/2", "1", conditions), log=QUIET)
        cl = r["points"][0]["classes"]
        assert cl == [{"a": 0, "f": "0", "mult": 2, "logs": 1}]
        assert r["null_space"]["null_dim"] == 1
        assert r["checks"]["zdF"] > 35, conditions


def test_negative_direction():
    r = run_spec(spec_for("1+eps", "-eps", "1-2*eps", ["P"], direction="-1"), log=QUIET)
    assert r["checks"]["zdF"] > 35


def test_half_integer_classes_at_infinity():
    # exponents at infinity (in 1/z): a = 1/2 + eps, b = 1/2  ->  (a=1, f=1/2), (a=0, f=1/2)
    r = run_spec(spec_for("1/2+eps", "1/2", "1", ["R"],
                          extra_points=[{"t": "inf", "conditions": []}, {"t": "2", "conditions": []}]), log=QUIET)
    inf = [p for p in r["points"] if p["t"] == "inf"][0]
    assert {(c["a"], c["f"]) for c in inf["classes"]} == {(1, "1/2"), (0, "1/2")}
    one = [p for p in r["points"] if p["t"] == "2"][0]       # z = 1: exponents 0 and -eps
    assert {(c["a"], c["f"]) for c in one["classes"]} == {(0, "0"), (-1, "0")}


def test_contractible_loop_is_identity():
    de = line_de_from_dict(gauss_de("1+eps", "-eps", "1-2*eps"), params={"eps": "-1/1000"})
    with precision(40):
        tr = Transporter(de)
        loop = [0, 0.3j, 0.5, -0.3j, 0]          # encloses no singular point (they are at 1, 2)
        Y = tr.fundamental(loop)
        I = acb_mat([[acb(1), acb(0)], [acb(0), acb(1)]])
        assert maxabs(Y - I) < 1e-35


def test_eps_resonance_is_refused():
    from unica.classes import candidate_classes
    _, sep = candidate_classes(Fraction(1, 2), amax=8, dmax=2)
    assert sep < 1e-6


def test_mathematica_association():
    from unica.expr import parse_file_text
    from unica.io import _system_from_tree
    de = _system_from_tree(parse_file_text('(* c *) <|x -> {{eps/x, 0}, {0, 0}}, "y" -> {{0, 0}, {0, 1/y}}|>'))
    assert de.vars == ["x", "y"] and de.n == 2


def test_half_integer_class():
    """x^(eps/2) and x^(1/2 + eps/2): classes with half-integer a are found."""
    import cmath, math
    from fractions import Fraction
    import flint
    from flint import acb_mat
    from unica.classes import census, CensusError
    flint.ctx.prec = 200
    eps = Fraction(-1, 1000)
    lam = [cmath.exp(2j * math.pi * th) for th in (float(eps) / 2, 0.5 + float(eps) / 2, 0.0)]
    S = [[1, 2, 0], [0, 1, 3], [1, 0, 1]]
    import numpy as np
    Mn = np.array(S, dtype=complex) @ np.diag(lam) @ np.linalg.inv(np.array(S, dtype=complex))
    M = acb_mat([[flint.acb(z.real, z.imag) for z in row] for row in Mn.tolist()])
    tab = {(str(c["a"]), c["f"]): c["mult"] for c in census(M, eps, dps=12).table()}
    assert tab == {("1/2", "0"): 1, ("1/2", "1/2"): 1, ("0", "0"): 1}
    try:
        census(M, eps, dps=12, adenom=1)
        assert False
    except CensusError as e:
        assert "Unexplained" in str(e)


def test_step_with_huge_taylor_coefficients():
    """Step control must survive Taylor coefficients beyond the double range."""
    import flint
    from flint import acb, acb_mat
    from unica.transport import maxabs_arb
    flint.ctx.prec = 200
    big = acb(10) ** 400
    M = acb_mat([[big, acb(1)], [acb(0), -2 * big]])
    r = maxabs_arb(M) * abs((acb(10) ** -400))
    assert abs(float(r.mid()) - 2.0) < 1e-12


def _pole_de():
    """Two decoupled functions in u = t - 2:  g = u^(-1) (class a = 0, f = 0 with a pole) and
    h = u^(eps) (class a = 1); plus F = 1 (analytic).  Masters (F, g, h) mixed by a constant
    matrix so that no master is aligned with a class."""
    return {"var": "t", "masters": ["m1", "m2", "m3"],
            "A": [["0", "0", "0"], ["0", "-1/(t-2)", "0"], ["0", "0", "eps/(t-2)"]]}


def test_exponent_condition_forbids_pole_and_positive_exponent():
    """The exponent condition at t = 2 forbids u^eps (a > 0) and the pole u^-1; leaves the constant."""
    import json, tempfile, os
    d = tempfile.mkdtemp()
    json.dump(_pole_de(), open(os.path.join(d, "de.json"), "w"))
    spec = {"eps": "-1/1000", "dps": 30, "lines": [{"name": "L", "de": os.path.join(d, "de.json"),
            "points": [{"t": "2", "conditions": ["exponent_no_pole"]}]}], "known": {"m1": "1"}}
    r = run_spec(spec, log=QUIET)
    assert r["null_space"]["conditions"] == 2 and r["null_space"]["null_dim"] == 1
    v = r["values"]
    z = lambda x: complex(mp.mpmathify(x if isinstance(x, str) else x[0]))
    assert abs(z(v["m1"]) - 1) < 1e-20 and abs(z(v["m2"])) < 1e-20 and abs(z(v["m3"])) < 1e-20, v


def test_unconstrained_master_is_reported_free():
    """A master that no condition touches must count as free (not be fixed by rounding noise)."""
    from unica.conditions import ConditionBlock
    from unica.solve import null_space
    matrix = acb_mat([[acb("1e-40"), acb(1), acb(-1)], [acb("-3e-41"), acb(2), acb(1)]])
    ns = null_space([ConditionBlock("x", "custom", 2, matrix)], 3, 30)
    v = ns.basis[0]
    assert ns.dim == 1 and abs(v[1]) < 1e-10 * abs(v[0]) and abs(v[2]) < 1e-10 * abs(v[0])
