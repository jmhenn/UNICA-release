"""Poles: integer exponents are invisible to loop matrices and are read off Laurent sums."""

import mpmath as mp
import pytest

from unica.run import run_spec

# I1' = 0, I2' = -(2/t') I2 + I1/t'^2-like coupling, written at t' = t - 1:
#   I1 = c1,  I2 = c2/(t-1)^2 + c1  solves  I2' = -2/(t-1) (I2 - I1).
# "analyticity" at t = 1 must give c2 = 0, i.e. I2(0) = I1(0); R sees nothing (integer exponent).
DE = {"var": "t", "A": [["0", "0"], ["2/(t-1)", "-2/(t-1)"]], "masters": ["I1", "I2"]}


def _run(conditions):
    spec = {"eps": "-1/1000", "dps": 30, "verify": False,
            "lines": [{"de": DE, "points": [{"t": "1", "conditions": conditions}]}],
            "known": {"I1": "1"}}
    return run_spec(spec, log=lambda s: None)


def test_R_blind_to_pole():
    res = _run(["R"])
    assert res["null_space"]["null_dim"] == 2


def test_analyticity_removes_pole():
    res = _run(["analyticity"])
    assert res["null_space"]["null_dim"] == 1
    v = complex(res["values"]["I2"].replace(" ", "").strip("()"))
    assert abs(v - 1) < 1e-25
    assert res["points"][0]["conditions"] == {"analyticity": 1}


@pytest.mark.parametrize("point,q,dps", [("sqrt(2)", "t^2-2", 60), ("sqrt(2)", "t^2-2", 200), ("1/3", "t-1/3", 120)])
def test_pole_order_does_not_grow_with_the_precision(point, q, dps):
    """F2 = F1 + c/q(t) has a simple pole.  With the singular point known in double precision
    only, higher Laurent coefficients of size 1e-16, 1e-32, ... would count as poles."""
    dlog = f"({'2*t' if '^2' in q else '1'})/({q})"
    de = {"var": "t", "masters": ["F1", "F2"], "A": [["0", "0"], [dlog, f"-{dlog}"]]}
    r = run_spec({"eps": "-1/1000", "dps": dps, "verify": {"dps": dps + 10, "rho": "1/6"}, "known": {"F1": "1"},
                  "lines": [{"de": de, "points": [{"t": point, "conditions": ["exponent_no_pole"]}]}]}, log=lambda s: None)
    assert r["points"][0]["poles"]["exponent_no_pole"]["order"] == 1
    assert r["status"] == "verified" and abs(mp.mpmathify(r["values"]["F2"]) - 1) < 1e-25
