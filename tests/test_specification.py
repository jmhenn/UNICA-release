"""Input that must be refused, or read in one definite way."""
import copy

import pytest

from toys import EPS, FIN, POLE, line_de, quiet, run, spec
from unica.run import build_pass, load_lines, point_labels
from unica.specification import master_index

THIRD = line_de(("1/3/(t-1)", "0"), ("0", "0"), masters=["a", "b"])
G = line_de(("eps/(t-1)", "0"), ("1/(t-2)", "-1/(t-2)"), masters=["g", "h"])         # points 1 and 2
WINDOW = {"amax": 3, "dmax": 1, "adenom": 1}


def refused(s, text, **keys):
    with pytest.raises(ValueError, match=text):
        run(s, **keys)


# --------------------------------------------------------------------------------- keys
@pytest.mark.parametrize("where,key", [((), "knwon"), (("lines", 0), "defualt_conditions"),
                                       (("lines", 0, "points", 0), "condition"), (("lines", 0, "points", 0), "Side"),
                                       (("lines", 0, "de"), "mastres")])
def test_unknown_keys(where, key):
    s = copy.deepcopy(spec(POLE, {"1": FIN}, {"I1": "1"}))
    d = s
    for k in where:
        d = d[k]
    d[key] = 1
    refused(s, f"unknown key '{key}'")


def test_unknown_keys_of_the_small_objects():
    s = spec(POLE, {"1": FIN}, {"I1": "1"})
    refused(s, "unknown key 'digits'", verify={"digits": 50})
    refused(s, "unknown key 'max'", classes={"max": 3})
    refused(spec(THIRD, {"1": [{"forbidden": "f != 0"}]}, {"b": "1"}), "forbidden")


def test_notes_are_allowed():
    s = spec(POLE, [{"t": "1", "conditions": FIN, "reason": "a", "letters": ["t-1"], "_x": 1}], {"I1": "1"},
             comment="b", _private=2, notes=["side is a choice"])
    r = run(s)
    assert r["status"] == "verified" and "side is a choice" in r["warnings"]


def test_specification_of_the_planner_is_accepted(root):
    import json
    from unica.plan import plan_from_config
    folder = root / "examples" / "box"
    planned = plan_from_config(json.loads((folder / "plan.json").read_text()), folder, log=quiet)["spec"]
    labels = point_labels(dict(planned, _dir=str(folder)))
    assert len(labels) == sum(len(L["points"]) for L in planned["lines"]) > 0


# ------------------------------------------------------------------------------- masters
def test_master_names_that_look_like_numbers():
    de = line_de(("0", "0"), ("3/(t-1)", "-2/(t-1)"), masters=["1", "2"])            # second = 3/2 first
    r = run(spec(de, {"1": FIN}, {"1": "1"}))
    assert r["values"]["2"].lstrip("(").startswith(("1.5", "1.49999999"))
    refused(spec(de, {"1": FIN}, {"0": "1"}), "no master '0'")
    assert master_index("1", ["a", "b"]) == 1 and master_index("1", ["2", "1"]) == 1


def test_master_given_twice_or_duplicate_names():
    refused(spec(THIRD, {"1": FIN}, {"b": "1", "1": "2"}), "given twice")
    refused(spec(line_de(("0", "0"), ("0", "eps/(t-1)"), masters=["m", "m"]), {"1": FIN}, {"0": "1"}), "same name")
    refused(spec(THIRD, {"1": FIN}, {"b": "1"}, checks={"b": "1"}), "held out")


def test_complex_value_for_a_real_master():
    refused(spec(THIRD, {"1": FIN}, {"b": ["1", "1"]}), "is complex", real=True)


# --------------------------------------------------------------------------------- lines
XY = {"vars": ["x"], "masters": ["f", "g", "h"],
      "A": {"x": [["-1/x", "1/x+1", "0"], ["0", "0", "0"], ["0", "1/(x-5)+1", "-1/(x-5)"]]}}


def line(x0, t, direction, de=XY):
    return {"de": de, "line": {"x0": {"x": x0}, "dir": {"x": direction}}, "points": [{"t": t, "conditions": FIN}]}


def test_lines_must_share_the_base_point():
    two = lambda other: {"eps": EPS, "dps": 30, "lines": [line("2", "2", "-1"), other], "known": {"g": "1"}}
    r = run(two(line("2", "3", "1")))                                               # exact: f = 2, h = -1/2
    assert r["status"] == "verified" and r["base"] == {"x": "2"}
    refused(two(line("3", "2", "1")), "different base points")
    exchanged = {"vars": ["x"], "masters": ["h", "g", "f"],
                 "A": {"x": [["-1/(x-5)", "1/(x-5)+1", "0"], ["0", "0", "0"], ["0", "1/x+1", "-1/x"]]}}
    refused(two(line("2", "3", "1", exchanged)), "same masters in the same order")


def test_line_des_without_a_base_point():
    s = spec(POLE, {"1": FIN}, {"I1": "1"})
    s["lines"].append(copy.deepcopy(s["lines"][0]))
    assert any("base point not declared" in x for x in run(s)["warnings"])
    s["lines"][0]["base"], s["lines"][1]["base"] = {"x": "1"}, {"x": "2/2"}
    r = run(s)
    assert r["base"] == {"x": "1"} and not any("base point" in x for x in r["warnings"])
    s["lines"][1]["base"] = {"x": "2"}
    refused(s, "different base points")


def test_integrability():
    de = {"vars": ["x", "y"], "masters": ["f", "g"],
          "A": {"x": [["1/(x-1)", "0"], ["1", "0"]], "y": [["0", "y"], ["0", "0"]]}}
    s = {"eps": EPS, "lines": [{"de": de, "line": {"x0": {"x": "0", "y": "1"}, "dir": {"x": "1"}}}]}
    with pytest.raises(ValueError, match="not integrable"):
        load_lines(s)
    assert any("not checked" in x for x in load_lines(dict(s, check_integrability=False))[1])


def test_eps_and_d_must_agree():
    de = line_de(("(4-d)/2/(t-1)", "0"), ("0", "0"))
    s = spec(de, {"1": FIN}, {"m1": "1"}, verify=False)
    assert run(s)["points"][0]["classes"] == run(s, params={"d": "2001/500"})["points"][0]["classes"]
    refused(s, "contradict", params={"d": "4"})
    refused(s, "params give eps", params={"eps": "1/7"})
    fixed = line_de(("-1/1000/(t-1)", "0"), ("0", "0"))
    assert any("neither eps nor d" in x for x in run(spec(fixed, {"1": FIN}, {"m1": "1"}))["warnings"])
    refused(spec(dict(fixed, eps="1/1000"), {"1": FIN}, {"m1": "1"}), "given at eps")


# -------------------------------------------------------------------------------- points
def test_points_are_matched_exactly():
    refused(spec(THIRD, {"1000000001/1000000000": FIN}, {"b": "1"}), "not a singular point")
    refused(spec(THIRD, {"1.0000000001": FIN}, {"b": "1"}), "not a singular point")
    root = line_de(("eps*2*t/(t^2-2)", "0"), ("0", "0"))
    for t in ("sqrt(2)", "1.41421356237"):
        assert run(spec(root, {t: FIN}, {"m1": "1"}, verify=False))["points"][0]["conditions"] == {"exponent_no_pole": 1}
    for t in ("1.4142", "sqrt(2)+10**(-15)"):
        refused(spec(root, {t: FIN}, {"m1": "1"}), "not a singular point")


@pytest.mark.parametrize("d", ["1/10^20", "1/10^12"])
def test_points_too_close_to_separate(d):
    refused(spec(line_de((f"eps/(t-1)-2*eps/(t-1-{d})", "0"), ("0", "0")), {"1": FIN}, {"m1": "1"}), "too close")


def test_side_conventions():
    s = lambda **p: spec(G, [dict({"t": "2", "conditions": FIN}, **p)], {"g": "1"}, eps="-1/100", classes=WINDOW,
                         verify=False)
    up, down = run(s(side=1)), run(s(side=-1, side_reason="a choice"))
    assert up["values"]["h"] != down["values"]["h"]
    assert run(s(sides={"0": -1}))["values"] == down["values"]
    path = down["points"][0]["path"]
    assert [q["side"] for q in path["passed"]] == [-1] and path["side_reason"] == "a choice"
    refused(s(sides={"1": -1}), "sides")
    refused(s(sides={"0": -1}, path=["0", "1/2+I", "3/2"]), "sides")
    for bad in (0, 2, "up", True):
        refused(s(side=bad), "side")


def test_path_at_infinity_starts_at_the_base_point():
    s = lambda p: spec(G, [{"t": "inf", "conditions": [{"forbid": "a > 1"}], "path": p}], {"g": "1"}, verify=False)
    refused(s(["1/2+I", "4"]), "start")
    assert run(s(["0", "1/2+I", "4"]))["status"] == "incomplete"


@pytest.mark.parametrize("rho", ["1", "3/2", "0", "-1/3"])
def test_loop_radius(rho):
    refused(spec(POLE, {"1": FIN}, {"I1": "1"}, rho=rho), "rho")


def test_second_pass_must_differ():
    s = spec(POLE, {"1": FIN}, {"I1": "1"})
    refused(s, "second pass", verify={"dps": 30, "rho": "1/6"})
    refused(s, "second pass", verify={"dps": 50, "rho": "1/3"})
    assert run(s, verify=True)["status"] == run(s, verify=None)["status"] == "verified"


# ---------------------------------------------------------------------------- conditions
def test_exponent_condition_is_refused_where_it_does_not_hold():
    refused(spec(POLE, {"inf": FIN}, {"I1": "1"}), "not valid at infinity")
    refused(spec(POLE, {"1": FIN}, {"I1": "1"}, eps="1/1000"), "eps < 0")


def test_exponent_condition_at_complex_points():
    de = line_de(("eps*(2*t-2)/(t^2-2*t+2)", "0"), ("0", "eps/(t-3)"))
    s = {"eps": EPS, "dps": 30, "verify": False, "known": {"m0": "1"}, "lines": [{"de": de, "default_conditions": FIN}]}
    r = run(s)
    assert [p["t"] for p in r["points"]] == ["3"] and len(r["skipped_points"]) == 2
    r = run(spec(de, {"1+I": FIN}, {"m1": "1"}))                                   # on request, with a remark
    assert r["points"][0]["conditions"] == {"exponent_no_pole": 1} and any("complex point" in x for x in r["warnings"])


def test_apparent_singularity_gives_no_condition():
    de = line_de(("2/(t-1)", "0"), ("0", "1/(t-7)"), masters=["u", "v"])
    for pmax in (6, 12):
        r = run(spec(de, {"1": FIN}, {"u": "1", "v": "1"}, classes={"pmax": pmax}))
        assert r["points"][0]["conditions"] == {"exponent_no_pole": 0} and r["status"] == "verified"


def test_labels_and_old_spelling():
    new = spec(POLE, {"1": ["exponent"], "inf": ["P", "R"]}, {"I1": "1"})
    old = spec(POLE, [{"t": "1", "rows": ["F"]}, {"t": "inf", "rows": ["P", "R"]}], {"I1": "1"})
    assert point_labels(new) == ["L1:t=1", "L1:t=inf"]
    a, b = build_pass(new, 1, log=quiet), build_pass(old, 1, log=quiet)
    assert [x.rank for x in a.blocks] == [x.rank for x in b.blocks]
    refused(spec(POLE, [{"t": "1", "rows": ["F"], "conditions": ["exponent"]}], {"I1": "1"}), "conditions")


# ------------------------------------------------------------------- default side
MIRROR = line_de(("eps/(t+1)", "0"), ("1/(t+2)", "-1/(t+2)"), masters=["g", "h"])     # G with t -> -t: points -1 and -2


def test_default_side_follows_the_base_point():
    """No side given: above the real axis beyond the base point, below it behind (m^2 - i0 for a
    Euclidean base point).  MIRROR is G with t -> -t, which turns the path above into the path below."""
    from unica.evaluate import parse_complex
    from unica.paths import DEFAULT_SIDE_REASON, default_side
    assert [default_side(z) for z in (2, -2, "inf", complex(-1, 1), complex(-1, -1))] == [1, -1, 1, 1, 1]
    keys = dict(eps="-1/100", classes=WINDOW, verify=False)
    s = lambda de, t, **p: spec(de, [dict({"t": t, "conditions": FIN}, **p)], {"g": "1"}, **keys)
    h = lambda r: complex(*map(float, parse_complex(r["values"]["h"])))
    front, behind = run(s(G, "2")), run(s(MIRROR, "-2"))
    for r, side in ((front, 1), (behind, -1)):
        path = r["points"][0]["path"]
        assert path["side"] == side and [q["side"] for q in path["passed"]] == [side]
        assert path["side_reason"] == DEFAULT_SIDE_REASON
    assert abs(h(front) - h(behind)) < 1e-20 < abs(h(front).imag)
    # a side that is given is taken as it is, for the point or for the line
    above = run(s(MIRROR, "-2", side=1))
    path = above["points"][0]["path"]
    assert [q["side"] for q in path["passed"]] == [1] and path["side_reason"] == "not stated"
    assert abs(h(above) - h(behind).conjugate()) < 1e-20
    line = s(MIRROR, "-2")
    line["lines"][0]["side"] = 1
    assert run(line)["values"] == above["values"]
    line["lines"][0]["points"][0]["side"] = -1
    assert run(line)["values"] == behind["values"]


def test_opposite_sides_give_conjugate_conditions():
    """The DE is real on the real axis: the conditions from the path below are the complex
    conjugates of those from the path above, and real unknowns have the same solutions."""
    import mpmath as mp
    from unica.blocks import solve_blocks
    from unica.linalg import acb_to_mpc
    de = line_de(("(1/3)/(t+1)", "1/(t+1)", "0"), ("(1/2)/(t+1)", "-(1/3)/(t+1) - (1/500)/(t+2)", "(1/5)/(t+1)"),
                 ("1/(t+1)", "0", "(1/4)/(t+1)"))
    with mp.workdps(45):                          # the default of mpmath is 15 digits
        rows, sols = {}, {}
        for side in (None, 1):
            point = {"t": "-2", "conditions": FIN, **({} if side is None else {"side": side})}
            B = build_pass(dict(spec(de, [point], {}, dps=40, verify=False), real=True), 1, log=quiet)
            assert [q["side"] for q in B.points[0]["path"]["passed"]] == [side or -1]
            rows[side] = [acb_to_mpc(x) for x in B.blocks[0].matrix.tolist()[0]]
            ns = solve_blocks(B, real=True)
            assert ns.dim == 1                        # one complex condition is two real ones
            sols[side] = [mp.re(x if isinstance(x, (mp.mpf, mp.mpc)) else acb_to_mpc(x)) for x in ns.basis[0]]
        minors = lambda a, b: max(abs(a[i] * b[j] - a[j] * b[i]) for i in range(3) for j in range(3))
        below, above = rows[None], rows[1]
        assert minors(below, [mp.conj(x) for x in above]) < 1e-30 < minors(below, above)
        assert minors(sols[None], sols[1]) < 1e-30 < max(abs(x) for x in sols[1])
