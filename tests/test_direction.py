"""Direction test: U and F of integral families, sign of d.grad_x F, choice of the side."""
import itertools

import mpmath as mp
import pytest

from unica.direction import choose_side, symanzik_from_config, symanzik_from_family, symanzik_from_text
from unica.evaluate import evaluate_at, parse_complex
from unica.expr import evaluate, parse
from unica.io import de_from_dict
from unica.plan import make_spec, plan_from_config
from unica.run import build_pass

MASSLESS = {"p1^2": "0", "p2^2": "0", "p3^2": "0", "(p1+p2)^2": "s", "(p2+p3)^2": "t", "(p1+p2+p3)^2": "0"}
BOX = {"loop_momenta": ["k"], "external": ["p1", "p2", "p3"], "kinematics": MASSLESS,
       "propagators": ["k^2 - m2", "(k+p1)^2 - m2", "(k+p1+p2)^2 - m2", "(k+p1+p2+p3)^2 - m2"]}
PLANAR = {"loop_momenta": ["k", "l"], "external": ["p1", "p2", "p3"], "kinematics": MASSLESS,
          "propagators": ["k^2", "(k+p1)^2", "(k+p1+p2)^2", "l^2", "(l+p1+p2)^2", "(l+p1+p2+p3)^2", "(k-l)^2"]}
CROSSED = {"loop_momenta": ["k", "l"], "external": ["p1", "p2", "p3"], "kinematics": MASSLESS,
           "propagators": ["k^2", "(k+p1)^2", "(k+p1+p2)^2", "l^2", "(l-p3)^2", "(k-l)^2", "(k-l+p1+p2+p3)^2"]}
ZERO = {"s": 0, "t": 0}


def _same(text, expected, names):
    """Equality of two polynomials at a few integer points."""
    a, b = parse(text), parse(expected)
    from flint import fmpq
    for seed in range(4):
        env = {n: fmpq(3 + (7 * k + 5 * seed * k * k + seed) % 23) for k, n in enumerate(names)}
        assert evaluate(a, env) == evaluate(b, env)


def _dir(sy, s, t, x0=None, **params):
    return sy.direction({"x0": x0 or {"s": -1, "t": -2}, "dir": {"s": s, "t": t}}, params)


def test_known_symanzik_polynomials():
    a = ["a1", "a2", "a3", "a4", "s", "t", "m2"]
    sy = symanzik_from_family(**BOX, scalars=["s", "t", "m2"])
    _same(sy.text("U"), "a1+a2+a3+a4", a)
    _same(sy.text("F"), "-s*a1*a3 - t*a2*a4 + m2*(a1+a2+a3+a4)^2", a)
    sun = symanzik_from_family(["k", "l"], ["p"], ["k^2-m1", "m2-l^2", "(k+l+p)^2-m3"], {"p^2": "s"},
                               ["s", "m1", "m2", "m3"])
    b = ["a1", "a2", "a3", "s", "m1", "m2", "m3"]
    _same(sun.text("U"), "a1*a2+a1*a3+a2*a3", b)
    _same(sun.text("F"), "-s*a1*a2*a3 + (m1*a1+m2*a2+m3*a3)*(a1*a2+a1*a3+a2*a3)", b)
    assert sun.loops == 2 and sy.loops == 1


def test_metric_does_not_matter():
    plus = dict(BOX, metric="mostly plus", propagators=[p.replace("-", "+") for p in BOX["propagators"]],
                kinematics={k: ("-" + v if v != "0" else v) for k, v in MASSLESS.items()})
    assert symanzik_from_family(**plus, scalars=["s", "t", "m2"]).F == symanzik_from_family(**BOX, scalars=["s", "t", "m2"]).F
    with pytest.raises(ValueError, match="wrong sign for metric"):
        symanzik_from_family(**dict(BOX, metric="mostly plus"), scalars=["s", "t", "m2"])


def test_bubble_direction():
    F = "-s*x*y + m2*(x+y)^2"
    sy = symanzik_from_text(F, ["s", "m2"])
    line = lambda s, m: {"x0": {"s": -1, "m2": 1}, "dir": {"s": s, "m2": m}}
    up, down, mass = (sy.direction(line(*d)) for d in ((1, 0), (-1, 0), (0, -1)))
    assert (up.status, up.side) == ("definite -", 1)             # s + i0
    assert (down.status, down.side) == ("definite +", -1)
    assert (mass.status, mass.side) == ("definite -", 1)         # -m2 + i0, i.e. m2 - i0
    # s and m2 together: G = -x y + (x+y)^2 has one sign, G = -5 x y + (x+y)^2 has two
    assert sy.direction(line(1, 1)).status == "definite +"
    mixed = sy.direction(line(5, 1))
    assert mixed.status == "indefinite" and mixed.side is None and mixed.takes_both_signs
    # G = -3 x y + (x+y)^2 = x^2 - x y + y^2 > 0: the coefficient test does not decide, and says so
    open_ = sy.direction(line(3, 1))
    assert open_.status == "indefinite" and open_.takes_both_signs is None
    # opposite overall sign of F
    assert symanzik_from_text("s*x*y - m2*(x+y)^2", ["s", "m2"], convention="F + i0").direction(line(1, 0)).side == 1


def test_box_directions():
    sy = symanzik_from_family(**BOX, scalars=["s", "t", "m2"])
    assert [_dir(sy, *d, m2=1).side for d in ((1, 1), (1, 0), (0, 1), (-1, -2))] == [1, 1, 1, -1]
    assert _dir(sy, 2, -1, m2=1).status == "indefinite"
    assert _dir(sy, 1, 1, m2=1).base == "positive"
    # subsectors: the s bubble does not depend on t; a dotted sector counts as present
    sub = symanzik_from_family(**BOX, scalars=["s", "t", "m2"], sectors=["1010", [2, -1, 1, 0]])
    assert _dir(sub, 0, 1, m2=1).status == "constant" and _dir(sub, 2, -1, m2=1).side == 1


def test_box_in_the_crossed_channel():
    """The box with channels t and u = -s-t: at fixed t, raising s lowers u, so the side is -1
    although the variable s increases."""
    kin = {"p1^2": "0", "p2^2": "0", "p3^2": "0", "(p1+p2)^2": "-s-t", "(p2+p3)^2": "t", "(p1+p2+p3)^2": "0"}
    sy = symanzik_from_family(**dict(BOX, kinematics=kin), scalars=["s", "t", "m2"])
    r = _dir(sy, 1, 0, m2=1)
    assert (r.status, r.side) == ("definite +", -1)
    side, reason, detail = choose_side({"s": 1}, {"s": 1}, r)
    assert side is None and reason == "conflict" and "direction test" in detail


def test_double_boxes():
    planar, crossed = (symanzik_from_family(**f, scalars=["s", "t"]) for f in (PLANAR, CROSSED))
    assert planar.loops == crossed.loops == 2
    assert all(_dir(planar, *d).side == 1 for d in ((1, 1), (1, 0), (0, 1)))
    # crossed: s, t and u = -s-t all occur, each with a negative sign, so ds + dt + du = 0 leaves
    # no direction with one sign
    coeffs = {tuple(sorted((e, int(c.p)) for e, c in cs.items())) for cs in crossed.F.values()}
    assert coeffs == {(((1, 0), -1),), (((0, 1), -1),), (((0, 1), 1), ((1, 0), 1))}
    for d in itertools.product(range(-3, 4), repeat=2):
        if d != (0, 0):
            r = _dir(crossed, *d)
            assert r.status == "indefinite" and r.takes_both_signs
    with pytest.raises(ValueError, match="U = 0"):
        symanzik_from_family(**CROSSED, scalars=["s", "t"], sectors=["1110000"])


def test_refusals():
    with pytest.raises(ValueError, match="homogeneous"):
        symanzik_from_text("-s*x*y + mm*(x+y)^2", ["s", "m2"])       # misspelt parameter
    with pytest.raises(ValueError, match="not linear"):
        symanzik_from_text("-s*x*y + m^2*(x+y)^2", ["s", "m"]).direction({"x0": {"s": 0, "m": 1}, "dir": {"m": 1}})
    with pytest.raises(ValueError, match="do not fix"):
        symanzik_from_family(**dict(BOX, kinematics={"p1^2": "0"}), scalars=["s", "t", "m2"])
    with pytest.raises(ValueError, match="contradict"):
        symanzik_from_family(**dict(BOX, kinematics={**MASSLESS, "2*p1*p2": "2*s"}), scalars=["s", "t", "m2"])
    with pytest.raises(ValueError, match="numerators"):
        symanzik_from_family(**dict(BOX, propagators=BOX["propagators"][:3] + ["k*p3"]), scalars=["s", "t", "m2"])
    with pytest.raises(ValueError, match="loops"):
        symanzik_from_config({"family": BOX, "loops": 2}, ["s", "t", "m2"])
    with pytest.raises(ValueError, match="unknown keys"):
        symanzik_from_config({"family": {**BOX, "sector": "1111"}}, ["s", "t", "m2"])
    assert symanzik_from_config({}, ["s"]) is None


def test_choose_side():
    up = symanzik_from_text("-s*x*y", ["s"]).direction({"x0": {"s": -1}, "dir": {"s": 1}})
    assert choose_side({"s": 1}, None, up)[:2] == (1, "direction test")
    assert choose_side({"s": 1}, {"s": 1}, up)[:2] == (1, "prescription")
    assert choose_side({"s": 1}, {"s": -1}, up)[1] == "conflict"
    assert choose_side({"s": 1}, None, up, given=-1)[1] == "conflict"
    assert choose_side({"s": 1}, {"s": 1}, None, given=-1)[1] == "conflict"
    assert choose_side({"s": 1}, None, None) == (1, "default", "the direction was not tested")
    assert choose_side({"s": 1, "t": -1}, {"s": 1, "t": 1})[0] is None


# --------------------------------------------------------- bubble with two equal masses
# B(s) = int_0^1 dx (m2 - s x (1-x) - i0)^(-eps); second master 1.
BUBBLE = {"vars": ["s", "m2"], "masters": ["B", "one"],
          "A": {"s": [["(2*m2 - eps*s)/(s*(s-4*m2))", "-2*m2*c/(s*(s-4*m2))"], ["0", "0"]],
                "m2": [["0", "0"], ["0", "0"]]}}


def test_side_from_first_principles():
    """Threshold of the bubble: the side chosen by the test gives the integral with m2 - i0."""
    de, eps = de_from_dict(BUBBLE), "-1/10"
    sy = symanzik_from_text("-s*x*y + m2*(x+y)^2", ["s", "m2"])
    with mp.workdps(30):
        def B(s, side):                       # side: sign of Im s; the cuts are x (1-x) = 1/s
            f = lambda x: mp.power(abs(1 - s * x * (1 - x)), mp.mpf(1) / 10) * (
                1 if s * x * (1 - x) < 1 else mp.expj(-side * mp.pi / 10))
            r = mp.sqrt(1 - mp.mpf(4) / s) / 2 if s > 4 else None
            return mp.quad(f, [0, 0.5 - r, 0.5, 0.5 + r, 1] if r else [0, 1])
        v0 = [mp.nstr(B(mp.mpf(-1), 1), 28), "1"]
        out = evaluate_at(de, v0, {"s": "-1", "m2": "1"}, [{"point": {"s": "6"}}], eps, {"c": "1"},
                          dps=25, verify=False, log=lambda s: None, symanzik=sy)["targets"][0]
        got = mp.mpc(*parse_complex(out["values"]["B"]))
        # (1 - s x(1-x) - i0)^(+1/10): the phase of the negative base is e^(-i pi/10), i.e. s + i0
        assert abs(got - B(mp.mpf(6), 1)) < 1e-10 < abs(got - B(mp.mpf(6), -1))
    seg = out["segments"][0]
    assert seg["side"] == 1 and seg["side_reason"] == "direction test" and seg["passed"] == ["1/7", "5/7"]     # s = 0, 4
    with pytest.raises(ValueError, match="neither a prescription nor a side"):
        evaluate_at(de, v0, {"s": "-1", "m2": "1"}, [{"point": {"s": "6"}}], eps, {"c": "1"}, log=lambda s: None)


# ------------------------------------------------------------------------------ planner
TOY = {"vars": ["s", "t"], "masters": ["f"],
       "A": {"s": [["eps/s - eps/(s-3) + eps/(s+t)"]], "t": [["eps/t + eps/(s+t)"]]}}
CFG = {"de": TOY, "eps": "-1/1000", "base": {"s": "-1", "t": "-2"}, "lines": [{"dir": {"s": 1}}],
       "rules": {"s-3": {"conditions": ["exponent_no_pole"], "reason": "threshold"}, "s": ["exponent_no_pole"]}}


def test_plan_records_side_and_reason():
    box = "-s*x1*x3 - t*x2*x4 + 3/4*(x1+x2+x3+x4)^2"
    L = lambda cfg: plan_from_config(cfg)["spec"]["lines"][0]
    pt = {p["t"]: p for p in L({**CFG, "F": box})["points"]}
    assert pt["1"]["adjacent"] and pt["1"]["passes"] == []
    assert not pt["4"]["adjacent"] and pt["4"]["side_reason"] == "direction test" and pt["4"]["side"] == 1
    assert pt["4"]["passes"] == [{"t": "1", "side": 1, "reason": "direction test"},
                                 {"t": "3", "side": 1, "reason": "direction test"}]
    assert "side_is_a_choice" not in pt["4"]
    # without F: said so, and the side is marked as a choice
    spec = plan_from_config(CFG)["spec"]
    assert spec["lines"][0]["direction_test"]["status"] == "not tested" and "not tested" in spec["notes"][0]
    assert spec["lines"][0]["points"][1]["side_is_a_choice"] and spec["lines"][0]["side_reason"] == "default"
    assert L({**CFG, "prescription": {"s": 1}})["points"][1]["side_reason"] == "prescription"


def test_plan_sides_behind_the_base_point():
    """Without a prescription and a definite direction: +1 beyond the base point, -1 behind it.
    With F > 0 at the base point this is m^2 - i0; without F it is a default and marked as a choice."""
    box = "-s*x1*x3 - t*x2*x4 + 3/4*(x1+x2+x3+x4)^2"
    cfg = {**CFG, "lines": [{"dir": {"s": -1, "t": 1}}], "rules": {"s-3": ["exponent_no_pole"], "s": ["exponent_no_pole"], "t": ["exponent_no_pole"]}}
    for extra, reason in (({"F": box}, "Euclidean base point"), ({}, "default")):
        spec = plan_from_config({**cfg, **extra})["spec"]
        line = spec["lines"][0]
        pt = {p["t"]: p for p in line["points"]}                       # s = 0, 3 at t = -1, -4;  t = 0 at t = 2
        assert line["side"] == 1 and line["side_reason"] == reason
        assert line["direction_test"]["status"] == ("indefinite" if extra else "not tested")
        assert pt["2"]["side"] == 1 and pt["-1"]["side"] == -1 and pt["-1"]["passes"] == []
        assert pt["-4"]["side"] == -1 and pt["-4"]["passes"] == [{"t": "-1", "side": -1, "reason": reason}]
        assert ("side_is_a_choice" in pt["-4"]) == (not extra)
        B = build_pass(spec, 1, log=lambda s: None)
        got = {p["t"]: p["path"] for p in B.points}
        assert [q["side"] for q in got["-4"]["passed"]] == [-1] and got["-4"]["side_reason"] == reason
    # a prescription or a side given by hand holds on both sides of the base point
    for extra, reason in (({"prescription": {"s": -1}}, "prescription"), ({"lines": [{"dir": {"s": -1, "t": 1}, "side": 1}]}, "configuration")):
        pt = {p["t"]: p for p in plan_from_config({**cfg, **extra})["spec"]["lines"][0]["points"]}
        assert pt["-4"]["side"] == 1 and pt["-4"]["passes"] == [{"t": "-1", "side": 1, "reason": reason}]


def test_plan_sides_by_hand_and_conflicts():
    cfg = {**CFG, "lines": [{"dir": {"s": 1}, "side": 1, "sides": {"3": -1}}]}
    p = plan_from_config(cfg)["spec"]["lines"][0]["points"][1]
    assert p["sides"] == {"1": -1} and [q["side"] for q in p["passes"]] == [1, -1]
    box = "-s*x1*x3 - t*x2*x4 + 3/4*(x1+x2+x3+x4)^2"
    with pytest.raises(ValueError, match="contradicts the direction test"):
        plan_from_config({**cfg, "F": box})
    with pytest.raises(ValueError, match="no admissible side"):
        plan_from_config({**CFG, "F": box, "prescription": {"s": -1}})
    with pytest.raises(ValueError, match="not real singular points"):
        plan_from_config({**CFG, "lines": [{"dir": {"s": 1}, "sides": {"7": 1}}]})
    # proposed lines: definite directions first
    got = plan_from_config({**CFG, "F": box, "lines": 2})["geometry"]["lines"]
    assert all(g["direction_test"]["side"] == 1 for g in got)


def test_rules_wording_and_infinity():
    de = de_from_dict(TOY)
    mk = lambda rules: make_spec(de, TOY, [{"x0": CFG["base"], "dir": {"s": 1}}], rules, "-1/1000")
    for r in (["exponent_no_pole"], {"rows": ["F"]}):
        with pytest.raises(ValueError, match="does not hold at infinity"):
            mk({"inf": r})
    with pytest.raises(ValueError, match="cannot be a default"):
        mk({"default": ["analyticity"]})
    spec = mk({"default": {"rows": ["exponent_no_pole"]}})                  # alternative key; not applied at infinity
    assert [p["t"] for p in spec["lines"][0]["points"]] == ["1", "3", "4"]
    assert all(p["conditions"] == ["exponent_no_pole"] and "rows" not in p for p in spec["lines"][0]["points"])
