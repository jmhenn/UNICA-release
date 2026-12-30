"""Warning for a base point that is not Euclidean: test of F at the base point, wording, planner and run."""
import json
from fractions import Fraction
from pathlib import Path

import pytest

from unica.direction import base_point_messages, base_point_test
from unica.plan import plan_from_config
from unica.run import load_spec, run_spec

BOX = Path(__file__).resolve().parents[1] / "examples" / "box"
FAMILY = {"family": json.loads((BOX / "spec.json").read_text())["family"]}
F_BOX = "-s*a1*a3 - t*a2*a4 + m2*(a1+a2+a3+a4)^2"
BUBBLE = "-s*a1*a2 + (a1+a2)*(m1*a1 + m2*a2)"


def region(cfg, params=None, **base):
    return base_point_test(cfg, {k: str(v) for k, v in base.items()}, params)


def check_witness(test, F):
    """The recorded alpha are positive, and F has the recorded negative value there (plain Fractions, no code of UNICA)."""
    env = {k: Fraction(v) for d in (test["alpha"], test["point"]) for k, v in d.items()}
    assert all(Fraction(v) > 0 for v in test["alpha"].values())
    assert eval(F.replace("^", "**"), {}, env) == Fraction(test["F"]) < 0


def test_euclidean_points():
    for cfg in ({"F": F_BOX}, FAMILY):
        test = region(cfg, s=-1, t=-2, m2=1)
        assert test["status"] == "Euclidean" and test["vanishing"] == 0
        assert base_point_messages(test, True) == ([], [])
    # on the boundary (s = 0), and with massless lines: no warning
    assert region({"F": F_BOX}, s=0, t=-2, m2=0) == {"status": "Euclidean", "vanishing": 9, "point": {"s": "0", "t": "-2", "m2": "0"}}
    assert region({"F": F_BOX}, s=-1, t=-2, params={"m2": "1", "eps": "-1/1000"})["status"] == "Euclidean"


@pytest.mark.parametrize("s, m1, m2", [("5", "1", "1"), ("4001/1000", "1", "1"), ("901/100", "1", "4"), ("12200/10000", "1/100", "1")])
def test_above_threshold(s, m1, m2):
    """F < 0 is found just above s = (sqrt(m1) + sqrt(m2))^2, also for unequal masses."""
    test = region({"F": BUBBLE}, s=s, m1=m1, m2=m2)
    assert test["status"] == "not Euclidean"
    check_witness(test, BUBBLE)


def test_box_above_threshold():
    for cfg in ({"F": F_BOX}, FAMILY):
        test = region(cfg, s=5, t=-2, m2=1)
        assert test["status"] == "not Euclidean"
        check_witness(test, F_BOX)
        (text,), notices = base_point_messages(test)
        assert "is not in the Euclidean region: F = -" in text and "must be given" in text and not notices
        assert 'so "real": true would be wrong' in text and "contradicts" not in text
        assert 'contradicts "real": true' in base_point_messages(test, real=True)[0][0]


def test_zero_and_reversed_sign():
    test = region({"F": F_BOX}, s=0, t=0, m2=0)
    assert test["status"] == "not Euclidean" and "vanishes" in base_point_messages(test)[0][0]
    test = region({"F": f"-({F_BOX})"}, s=-1, t=-2, m2=1)
    assert test["status"] == "not Euclidean" and "opposite sign" in base_point_messages(test)[0][0]
    assert region({"F": {"F": f"-({F_BOX})", "convention": "F + i0"}}, s=-1, t=-2, m2=1)["status"] == "Euclidean"


def test_undecided():
    """0 < s < 4 m^2: F has a negative coefficient but is positive.  At s = 4 m^2 it is zero for a1 = a2."""
    for s in (3, 4):
        test = region({"F": BUBBLE}, s=s, m1=1, m2=1)
        assert test["status"] == "undecided" and test["coefficients"] == {"positive": 2, "negative": 1}
        (text,), _ = base_point_messages(test)
        assert "could not be shown to lie in the Euclidean region" in text and "is not in the" not in text


def test_sectors_are_tested_one_by_one():
    """Only the given sectors count: without the lines a1 or a3 the box does not depend on s."""
    sub = {"F": {"F": F_BOX, "parameters": ["a1", "a2", "a3", "a4"], "sectors": ["0111", "1101"]}}
    assert region(sub, s=5, t=-2, m2=1)["status"] == "Euclidean"
    sub["F"]["sectors"] = ["0111", "1010"]
    test = region(sub, s=5, t=-2, m2=1)
    assert test["status"] == "not Euclidean" and set(test["alpha"]) == {"a1", "a3"}


def test_not_tested():
    warnings, (notice,) = base_point_messages(region({}, s=5), True)
    assert not warnings and "not tested" in notice and '"family"' in notice and "\n" not in notice
    assert "not known" in base_point_messages(base_point_test({"F": F_BOX}, None))[1][0]


def box_run(base, extra, **change):
    """The first line of the box example in direction s, exponent condition at s = 0."""
    spec = {k: v for k, v in load_spec(BOX / "spec.json").items() if k not in ("family", "known", "checks", "comment")}
    t = str(-Fraction(base["s"]))
    spec.update(lines=[{"name": "L", "de": "de.json", "line": {"x0": base, "dir": {"s": "1", "t": "0", "m2": "0"}},
                        "side": 1, "points": [{"t": t, "conditions": ["exponent"]}]}], verify=False, **extra, **change)
    out = []
    return run_spec(spec, log=out.append), out


def test_run_reports_and_numbers_do_not_change():
    base = {"s": "5", "t": "-2", "m2": "1"}
    plain, log = box_run(base, {})
    assert sum("not tested whether the base point" in x for x in log) == 1
    assert plain["base_point_test"]["status"] == "not tested" and not any("base point" in x for x in plain["warnings"])
    found, log = box_run(base, FAMILY)
    assert sum(x.startswith("warning: the base point (s = 5") for x in log) == 1
    (text,) = [x for x in found["warnings"] if "not in the Euclidean region" in x]
    assert 'contradicts "real": true' in text and found["base_point_test"]["status"] == "not Euclidean"
    untimed = [[{k: v for k, v in x.items() if k != "seconds"} for x in r["points"]] for r in (found, plain)]
    assert untimed[0] == untimed[1] and found["null_space"] == plain["null_space"] and found["sha256"] == plain["sha256"]
    complex_, _ = box_run(base, FAMILY, real=False)
    assert any("not in the Euclidean region" in x and "contradicts" not in x for x in complex_["warnings"])
    good, log = box_run({**base, "s": "-1"}, FAMILY)
    assert good["base_point_test"]["status"] == "Euclidean" and not any("base point" in x for x in [*log, *good["warnings"]])


def test_plan_reports_and_copies_the_family():
    cfg = {k: v for k, v in json.loads((BOX / "plan.json").read_text()).items() if k not in ("known", "checks")}
    log = []
    res = plan_from_config({**cfg, **FAMILY}, BOX, log=log.append)
    assert res["spec"]["family"] == FAMILY["family"] and res["warnings"] == [] and not log
    res = plan_from_config(cfg, BOX, log=log.append)
    assert "family" not in res["spec"] and res["warnings"] == [] and len(log) == 1 and "not tested" in log[0]
    log.clear()
    res = plan_from_config({**cfg, "F": F_BOX, "base": {"s": "5", "t": "-2", "m2": "1"}, "rules": {}}, BOX, log=log.append)
    assert res["spec"]["F"] == F_BOX and len(res["warnings"]) == 1 and 'contradicts "real": true' in log[0]
