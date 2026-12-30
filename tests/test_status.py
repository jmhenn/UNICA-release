"""The overall status: what counts as verified, and that nothing else looks like success."""
import mpmath as mp
import pytest

from toys import EPS, FIN, POLE, line_de, reasons, run, spec
from unica.results import given_digits


def test_verified():
    r = run(spec(POLE, {"1": FIN}, {"I1": "1"}, checks={"I2": "1"}))
    assert r["status"] == "verified" and r["status_reasons"] == []
    assert set(r["values"]) == {"I1", "I2"} and r["checks"]["I2"] > 25
    assert r["redundancy"] == {"redundant_blocks": [], "extra_inputs": 0, "checks": 1}
    assert r["schema"] == "unica-result/1" and r["unica_version"]


def test_verified_without_redundancy_says_so():
    r = run(spec(POLE, {"1": FIN}, {"I1": "1"}))
    assert r["status"] == "verified" and "no redundancy" in reasons(r)


def test_single_pass_is_unverified():
    r = run(spec(POLE, {"1": FIN}, {"I1": "1"}, verify=False))
    assert r["status"] == "unverified" and "single pass" in reasons(r) and "values" in r and "verify" not in r


def test_free_constants_left():
    r = run(spec(POLE, {}, {"I1": "1"}))
    assert r["status"] == "incomplete" and "2 free constants, 1 known" in reasons(r)
    assert "values" not in r and "rejected_values" not in r


def test_contradictory_inputs_fail():
    r = run(spec(POLE, {"1": FIN}, {"I1": "1", "I2": "3"}))         # exact: I2 = I1
    assert r["status"] == "failed" and "known values contradict" in reasons(r) and "values" not in r


def test_extra_input_is_redundancy():
    r = run(spec(POLE, {"1": FIN}, {"I1": "1", "I2": "1"}))
    assert r["status"] == "verified" and r["redundancy"]["extra_inputs"] == 1


def test_known_master_forced_to_zero_fails():
    de = line_de(("0", "0"), ("1/(t-1)", "0"), masters=["I1", "I2"])      # no logarithm: I1 = 0
    for dps in (30, 50):
        r = run(spec(de, {"1": FIN}, {"I1": "1"}, dps=dps))
        assert r["status"] == "failed" and "values" not in r


def test_failed_check():
    r = run(spec(POLE, {"1": FIN}, {"I1": "1"}, checks={"I2": "7"}))
    assert r["status"] == "failed" and "check of master I2" in reasons(r) and "values" not in r


def test_check_given_to_few_digits():
    good = run(spec(POLE, {"1": FIN}, {"I1": "1/3"}, checks={"I2": "0.33333"}))
    bad = run(spec(POLE, {"1": FIN}, {"I1": "1/3"}, checks={"I2": "0.33433"}))
    assert good["status"] == "verified" and bad["status"] == "failed"
    assert (given_digits("0.33333"), given_digits("-12.50e3"), given_digits("1/3")) == (5, 4, float("inf"))


def test_required_digits_can_be_set():
    r = run(spec(POLE, {"1": FIN}, {"I1": "1"}, min_digits=100))
    assert r["status"] == "failed" and "required: 100" in reasons(r)


def test_no_solution_fails():
    r = run(spec(line_de(("-1/(t-1)",)), {"1": FIN}, {}))                 # a pure pole
    assert r["status"] == "failed" and "null dimension 0" in reasons(r)


def hidden_pole(scale, dps):
    """x ~ (1-t)^(-eps), y is driven by x with a large factor, g has a pole that must be seen."""
    de = line_de(("-eps/(t-1)", "0", "0"), (f"{scale}/(t-1)", "eps/(t-1)", "0"), ("0", "0", "-1/(t-1)"),
                 masters=["x", "y", "g"])
    return spec(de, {"1": FIN}, {"g": "1"}, dps=dps)


@pytest.mark.parametrize("scale,dps", [("1", 30), ("10**14", 30), ("10**20", 30), ("10**30", 50)])
def test_pole_next_to_a_large_master_is_found(scale, dps):
    r = run(hidden_pole(scale, dps))
    assert r["points"][0]["poles"]["exponent_no_pole"]["order"] == 1
    assert r["status"] == "failed" and "contradict" in reasons(r) and "values" not in r      # exact: g = 0


def test_passes_that_disagree_fail(monkeypatch):
    """The first pass misses a condition: the values of neither pass are values."""
    import unica.points as points
    full = points.condition_blocks

    def lossy(cen, T, conditions, label, **keys):
        return full(cen, T, conditions if keys["dps"] > 30 else [{"forbid": "a > 5", "name": "c"}], label, **keys)
    monkeypatch.setattr(points, "condition_blocks", lossy)
    r = run(spec(POLE, {"1": [{"forbid": "a > 0", "nopole": True, "name": "c"}]}, {"I1": "1", "I2": "1"}, jobs=1, speed="local=0"))
    assert r["status"] == "failed" and "null dimensions 2 and 1" in reasons(r) and "values" not in r
    assert r["verify"]["null_dim_agree"] is False


def test_error_estimates_are_recorded():
    for speed, names in (("local=0", {"transport", "loop", "eigenvalues", "projectors", "traces", "determinant"}),
                         ("local=1", {"transport", "local series"})):
        r = run(spec(POLE, {"1": FIN}, {"I1": "1"}, speed=speed))
        for p, size in ((r["points"][0], 1e-27), (r["verify"]["points"][0], 1e-47)):
            assert set(p["errors"]) == names
            assert all(0 <= float(x) < size for x in p["errors"].values())


def test_two_almost_parallel_conditions():
    tilted = line_de(("0", "0"), ("2/(t-1)*(1+1/10^16)", "-2/(t-1)"), masters=["I1", "I2"])
    s = spec(POLE, {"1": FIN}, {"I1": "1"})
    s["lines"].append({"de": tilted, "points": [{"t": "1", "conditions": FIN}]})
    r = run(s)                                                            # exact: only zero
    assert r["status"] == "failed" and "values" not in r


def test_master_that_vanishes_is_not_an_error():
    de = line_de(("0", "0", "0"), ("1/(t-1)", "-1/(t-1)", "0"), ("0", "1/(t-1)", "0"), masters=["g", "f", "h"])
    r = run(spec(de, {"1": FIN}, {"h": "1"}))                             # exact: f = g = 0
    assert r["status"] == "verified" and r["verify"]["digits_min"] > 20 and set(r["zero_masters"]) == {"g", "f"}


def test_fractional_powers_removed_by_the_exponent_condition_are_listed():
    r = run(spec(line_de(("1/2/(t-1)", "0"), ("0", "0")), {"1": FIN}, {"m1": "1"}))
    p = r["points"][0]
    assert p["conditions"] == {"exponent_no_pole": 1} and [c["f"] for c in p["excluded_fractional"]] == ["1/2"]
    assert any("fractional powers" in x for x in r["warnings"])
    assert abs(mp.mpmathify(r["values"]["m0"])) < 1e-25


def test_origin_is_recorded():
    r = run(spec(POLE, {"1": FIN}, {"I1": "1"}, params={"m2": "3"}))
    assert r["eps"] == EPS and r["params"] == {"m2": "3"} and r["base"] is None and set(r["sha256"]) >= {"lines", "systems"}


def test_unreliable_null_space_is_a_failure(monkeypatch):
    from unica import results
    solve = results.solve_blocks

    def flagged(blocks):
        ns = solve(blocks)
        ns.flags = ["singular values close to the threshold"]
        return ns
    monkeypatch.setattr(results, "solve_blocks", flagged)
    r = run(spec(POLE, {"1": FIN}, {"I1": "1"}))
    assert r["status"] == "failed" and "cannot be trusted" in reasons(r) and "values" not in r
