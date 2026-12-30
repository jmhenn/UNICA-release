"""Evaluation at target points on the toy f = x^a y^b (x+y)^c, a = eps, b = -eps, c = 2 eps."""
import json

import mpmath as mp
import pytest

from unica.evaluate import eval_from_config, evaluate_at, parse_complex
from unica.io import de_from_dict

from test_plan import DE, EPS, BASE


def _f(x, y, sx=1, sy=1, sxy=1):
    """Branch reached from the base point (x, y < 0) with x -> x + i0 sx etc."""
    e = mp.mpf(-1) / 1000
    pw = lambda z, s, a: mp.exp(a * (mp.log(abs(z)) + (0 if z < 0 else -1j * mp.pi * s)))
    return pw(mp.mpf(x), sx, e) * pw(mp.mpf(y), sy, -e) * pw(mp.mpf(x) + mp.mpf(y), sxy, 2 * e)


def test_parse():
    assert parse_complex("(1.0 + 2.5e-3j)") == ("1.0", "+2.5e-3")
    assert parse_complex("-0.25") == ("-0.25", "0")


def test_euclidean_and_crossing():
    de = de_from_dict(DE)
    mp.mp.dps = 40
    f0 = _f(-1, -2)
    vals = [mp.nstr(f0, 35), "1"]
    tg = [{"name": "eucl", "point": {"x": "-3", "y": "-1/2"}},
          {"name": "cross", "point": {"x": "2", "y": "-1"}}]
    res = evaluate_at(de, vals, BASE, tg, EPS, prescription={"x": 1, "y": 1}, dps=30, log=lambda s: None)
    got = [mp.mpc(*parse_complex(t["values"]["f"])) for t in res["targets"]]
    assert abs(got[0] - _f(-3, "-1/2")) < mp.mpf(10) ** -28
    # x -> x + i0: (x)^eps = |x|^eps e^{-i pi eps} relative to the Euclidean branch (-x)^eps... the
    # reference is the continuation of (x)^a from x < 0 through the upper half plane.
    e = mp.mpf(-1) / 1000
    ratio = got[1] / f0
    exact = mp.exp(e * (mp.log(2) - 1j * mp.pi)) * mp.exp(-e * mp.log(mp.mpf(1) / 2)) \
        * mp.exp(2 * e * (mp.log(mp.mpf(1) / 3) - 1j * mp.pi))
    assert abs(ratio - exact) < mp.mpf(10) ** -28
    assert res["targets"][1]["digits_min"] > 25
    assert res["targets"][1]["segments"][0]["side"] == 1


# ------------------------------------------------ the boundary vector must belong to the evaluation
TWO = {"vars": ["x"], "masters": ["a", "b"], "A": {"x": [["0", "0"], ["0", "eps/(x-9)"]]}}
RESULT = {"status": "verified", "eps": "-1/1000", "base": {"x": "-1"}, "params": {},
          "masters": ["b", "a"], "values": {"b": "2.0", "a": "1.0"}}
quiet = lambda s: None


def _from_file(tmp_path, change=None, log=quiet, **cfg):
    r = {k: v for k, v in dict(RESULT, **(change or {})).items() if v is not None}
    (tmp_path / "r.json").write_text(json.dumps(r))
    c = {"de": TWO, "eps": "-1/1000", "base": {"x": "-1"}, "values": "r.json", "targets": [{"point": {"x": "-2"}}], **cfg}
    return eval_from_config(c, tmp_path, log=log)["targets"][0]["values"]


def test_result_matched_by_name(tmp_path):
    v = _from_file(tmp_path)
    exact = 2 * mp.exp(mp.mpf(-1) / 1000 * mp.log(mp.mpf(11) / 10))
    assert abs(mp.mpc(*parse_complex(v["a"])) - 1) < 1e-28
    assert abs(mp.mpc(*parse_complex(v["b"])) - exact) < 1e-28


@pytest.mark.parametrize("change, message", [
    ({"eps": "-1/7"}, "belong to eps"),
    ({"eps": None}, "does not give eps"),
    ({"base": {"x": "-3"}}, "belong to x = -3"),
    ({"params": {"m": "1"}}, "only on one side"),
    ({"masters": ["a", "c"], "values": {"a": "1", "c": "2"}}, "do not match the masters"),
    ({"masters": ["a", "b"], "values": {"a": "1"}}, "inconsistent"),
    ({"status": "failed", "status_reasons": ["ranks differ"]}, "ranks differ"),
    ({"status": "incomplete"}, "status 'incomplete'"),
    ({"status": "something new"}, "status 'something new'"),
])
def test_result_refused(tmp_path, change, message):
    with pytest.raises(ValueError, match=message):
        _from_file(tmp_path, change)


def test_result_with_warnings(tmp_path):
    for change, cfg, word in (({"status": None}, {}, "no status"), ({"status": "unverified"}, {}, "not verified"),
                              ({"base": None}, {}, "'base'"), ({"status": "failed"}, {"force": True}, "'failed'")):
        lines = []
        _from_file(tmp_path, change, lines.append, **cfg)
        assert any("warning" in x and word in x for x in lines)
    with pytest.raises(ValueError, match="belong to eps"):          # force does not switch off the other checks
        _from_file(tmp_path, {"status": "failed", "eps": "-1/7"}, force=True)


def test_values_by_index_and_unknown_variables():
    de = de_from_dict(TWO)
    ev = lambda values, point: evaluate_at(de, values, {"x": "-1"}, [{"point": point}], EPS, log=quiet)
    assert ev({"0": "1", "1": "2"}, {"x": "-2"})["targets"][0]["values"]["a"].startswith("(1.0")
    with pytest.raises(ValueError, match="do not match"):
        ev({"a": "1", "1": "2"}, {"x": "-2"})
    with pytest.raises(ValueError, match="not variables"):
        ev(["1", "2"], {"X": "-2"})


def test_segment_without_singular_point():
    """dI/dx = eps I: the DE has no finite singular point (review, L14)."""
    de = de_from_dict({"vars": ["x"], "masters": ["f"], "A": {"x": [["eps*1000"]]}})
    r = evaluate_at(de, ["1"], {"x": "0"}, [{"point": {"x": "3"}}], EPS, dps=30, log=quiet)["targets"][0]
    assert abs(mp.mpc(*parse_complex(r["values"]["f"])) - mp.exp(-3)) < 1e-28 and r["digits_min"] > 28


def test_side_must_be_fixed():
    """f = sqrt(x y): crossing x = 0 needs a side (review, S7)."""
    de = de_from_dict({"vars": ["x", "y"], "masters": ["f"], "A": {"x": [["1/2/x"]], "y": [["1/2/y"]]}})
    ev = lambda **k: evaluate_at(de, ["1"], {"x": "-1", "y": "-1"}, [{"point": {"x": "2"}, **k.pop("tg", {})}], EPS, log=quiet, **k)
    for k in ({}, {"prescription": {"y": 1}}):
        with pytest.raises(ValueError, match="passes singular points"):
            ev(**k)
    im = [mp.mpc(*parse_complex(ev(**k)["targets"][0]["values"]["f"])).imag
          for k in ({"prescription": {"x": 1}}, {"prescription": {"x": -1}}, {"tg": {"side": 1}})]
    assert abs(im[0] + mp.sqrt(2)) < 1e-28 and abs(im[1] - mp.sqrt(2)) < 1e-28 and im[2] == im[0]
