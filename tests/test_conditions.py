"""The two named conditions, the diagnostics, custom predicates."""
from fractions import Fraction

import pytest
from flint import acb, acb_mat, fmpq

from toys import FIN, POLE, line_de, run, spec
from unica.classes import census
from unica.conditions import ALIASES, CONDITIONS, DIAGNOSTICS, condition_blocks, current_label, requested_conditions, resolve
from unica.solve import null_space
from unica.transport import precision


def test_names():
    assert set(CONDITIONS) == {"exponent", "analyticity"}
    assert set(DIAGNOSTICS) == {"exponent_no_pole", "P", "L", "R", "N"} and ALIASES == {
        "F": "exponent", "A": "analyticity"}
    assert resolve("F") is CONDITIONS["exponent"] and resolve("A").name == "analyticity"
    assert current_label("L1:*:F") == "L1:*:exponent" and current_label("L1:t=1:x") == "L1:t=1:x"
    for bad in ("X", "threshold", {"nolog": "f != 0", "typo": 1}, {"forbid": "b > 0"}, {"forbid": "a + 1"},
                {"forbid": "__import__('os')"}, {"name": "empty"}):
        with pytest.raises(ValueError):
            resolve(bad)


def test_old_and_new_key():
    assert requested_conditions({"rows": ["F"]}) == requested_conditions({"conditions": ["F"]}) == ["F"]
    with pytest.raises(ValueError):
        requested_conditions({"rows": ["F"], "conditions": ["P"]})


@pytest.mark.parametrize("text,yes,no", [
    ("f == 1/3", (0, "1/3"), (0, "2/3")), ("f > 1/3", (0, "1/2"), (0, "1/3")), ("f == 0.25", (0, "1/4"), (0, "1/3")),
    ("a > 0 or f != 0", (1, "0"), (0, "0")), ("not a <= -1/2", (0, "0"), ("-1/2", "0")), ("0 < f < 1/2", (0, "1/3"), (0, "1/2")),
    ("a == -1/2 and f == 3/4", ("-1/2", "3/4"), ("-1/2", "1/4")), ("a > f/2", (1, "1/2"), (0, "1/2"))])
def test_predicates_are_exact(text, yes, no):
    forbid = resolve({"forbid": text}).forbid
    assert forbid(Fraction(yes[0]), Fraction(yes[1])) is True and forbid(Fraction(no[0]), Fraction(no[1])) is False


def test_exact_fraction_in_a_run():
    third = line_de(("1/3/(t-1)", "0"), ("0", "0"), masters=["a", "b"])
    count = lambda text: run(spec(third, {"1": [{"forbid": text, "name": "c"}]}, {"b": "1"}))["points"][0]["conditions"]
    assert count("f == 1/3") == {"c": 1} and count("f > 1/3") == {"c": 0}


def test_several_custom_conditions_at_one_point():
    de = line_de(("eps/(t-1)", "0"), ("0", "-eps/(t-1)"))
    r = run(spec(de, {"1": [{"forbid": "a > 0"}, {"forbid": "a > 2 and a < 5"}]}, {"m1": "1"}))
    found = r["points"][0]["conditions"]
    assert sorted(found.values()) == [0, 1] and len(found) == 2


def test_exponent_condition_and_its_parts():
    r = run(spec(POLE, {"1": FIN + ["P", "L", "R", "N", {"forbid": "a > 0", "nopole": True, "name": "same"}]}, {"I1": "1"}))
    assert r["points"][0]["conditions"] == {"exponent_no_pole": 1, "P": 0, "L": 0, "R": 0, "N": 0, "same": 1}
    assert r["points"][0]["poles"]["same"]["order"] == 2


@pytest.mark.parametrize("size", ["1", "1/10**8", "1/10**12"])
def test_every_logarithm_counts(size):
    """Two independent logarithms i1 ~ i2 log(t-1), i3 ~ size i4 log(t-1): two conditions, i2 = i4 = 0,
    whatever the relative size of the masters."""
    de = line_de(("0", "1/(t-1)", "0", "0"), ("0",) * 4, ("0", "0", "0", f"{size}/(t-1)"), ("0",) * 4)
    for condition in ("L", "exponent_no_pole"):
        r = run(spec(de, {"1": [condition]}, {"m0": "1", "m2": "1"}, dps=40))
        assert set(r["points"][0]["conditions"].values()) == {2} and r["null_space"]["null_dim"] == 2


@pytest.mark.parametrize("digits", [0, 8, 15, 18, 20, 25])
def test_selected_rows_are_independent_for_masters_of_any_size(digits):
    """M = 1 + (mu - 1) P with a projector P of rank 2 whose rows are v w and (0, 0, 0, 1);
    w has entries of very different size.  Two independent conditions leave two constants."""
    with precision(40):
        w = [fmpq(1), fmpq(1, 3), fmpq(10) ** digits]
        v = [fmpq(1, 7), fmpq(3, 7)]
        v.append((1 - v[0] * w[0] - v[1] * w[1]) / w[2])
        P = [[x * y for y in w] + [fmpq(0)] for x in v] + [[fmpq(0)] * 3 + [fmpq(1)]]
        mu = acb(fmpq(-1, 500)).exp_pi_i()
        M = acb_mat([[acb(int(i == j)) + (mu - 1) * acb(P[i][j]) for j in range(4)] for i in range(4)])
        one = acb_mat([[acb(int(i == j)) for j in range(4)] for i in range(4)])
        blocks = condition_blocks(census(M, Fraction(-1, 1000), dps=40), one, ["P"], "x")
        assert blocks[0].rank == 2 and null_space(blocks, 4, 40).dim == 2
