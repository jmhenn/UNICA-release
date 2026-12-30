"""Exact test for regular singular points (unica.regularity).  The answers are known: a
rational change of basis of a Fuchsian system is regular, exp(1/(t-1)^k) is not."""
import json
import random

import pytest
from flint import fmpq

from toys import FIN, POLE, line_de, quiet, run, spec
from unica.__main__ import main
from unica.de import line_de_from_rat
from unica.expr import Rat
from unica.points import prepare_points
from unica.regularity import IrregularPoint, check_points, describe, regularity
from unica.run import build_pass, load_lines, pass_settings

T = Rat.t()


def q(a, b=1):
    return Rat.const(fmpq(a, b))


ZERO, ONE = q(0), q(1)
POLES = [ONE / (T - q(1)), ONE / ((T - q(1)) * (T - q(1))), ONE / (T - q(2)), ONE / (T * T - q(2)), T * T]


def _mul(A, B):
    n = len(A)
    out = [[ZERO] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            for k in range(n):
                out[i][j] = out[i][j] + A[i][k] * B[k][j]
    return out


def _add(A, B):
    return [[x + y for x, y in zip(a, b)] for a, b in zip(A, B)]


def _unit(n):
    return [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]


def gauged(A, rng, steps, factors=POLES):
    """I -> T I with T a product of elementary matrices 1 + g E_ij, g with poles."""
    n = len(A)
    for _ in range(steps):
        i, j = rng.sample(range(n), 2)
        g = q(rng.randint(1, 5)) * rng.choice(factors)
        M, Mi, dM = _unit(n), _unit(n), [[ZERO] * n for _ in range(n)]
        M[i][j], Mi[i][j], dM[i][j] = g, ZERO - g, g.diff()
        A = _mul(_add(dM, _mul(M, A)), Mi)
    return A


def fuchsian(n, rng):
    """Simple poles at 1, 2, +-sqrt(2) and infinity with random rational residues."""
    A = [[ZERO] * n for _ in range(n)]
    for w in (ONE / (T - q(1)), ONE / (T - q(2)), T / (T * T - q(2))):
        A = _add(A, [[w * q(rng.randint(-3, 3), rng.randint(1, 4)) for _ in range(n)] for _ in range(n)])
    return A


def companion(n, w):
    """y^(n) = w y as a first-order system."""
    return [[ONE if j == i + 1 else ZERO for j in range(n)] for i in range(n - 1)] + [[w] + [ZERO] * (n - 1)]


def verdicts(A, **keys):
    """{"1": True, "inf": False, "sqrt": ...} for the matrix A of rational functions."""
    out = {}
    for rec in regularity(line_de_from_rat(A), **keys):
        out["sqrt" if len(rec["points"]) > 1 else rec["points"][0]] = rec["regular"]
    return out


# ------------------------------------------------------------------------------- scalars
def test_simple_pole_is_regular():
    recs = regularity(line_de_from_rat([[q(-1, 3) / (T - q(1))]]))
    assert [(r["points"], r["pole_order"], r["regular"], r["blocks"]) for r in recs] == [
        (["1"], 1, True, []), (["inf"], 1, True, [])]


@pytest.mark.parametrize("k", [1, 2, 4])
def test_exponential_of_a_pole_is_irregular(k):
    # I = exp(c/(t-1)^k), as in the counterexample of the letter: I' = -k c (t-1)^(-k-1) I
    A = [[q(k, 1000) / (T - q(1)) ** (k + 1)]]
    assert verdicts(A) == {"1": False, "inf": True}
    rec = regularity(line_de_from_rat(A), points=None)[0]
    assert rec["pole_order"] == k + 1 and rec["blocks"][0]["size"] == 1
    assert "irregular" in describe(rec)


def test_infinity():
    assert verdicts([[ONE]]) == {"inf": False}                          # I = exp(t)
    assert verdicts([[T / (T * T - q(2))]]) == {"sqrt": True, "inf": True}
    assert verdicts(companion(2, T + q(1))) == {"inf": False}           # Airy


# ------------------------------------------------------------------------------- systems
@pytest.mark.parametrize("n, steps", [(2, 3), (3, 3), (4, 3), (6, 4)])
def test_gauged_fuchsian_system_is_regular(n, steps):
    rng = random.Random(7 + n)
    de = line_de_from_rat(gauged(fuchsian(n, rng), rng, steps))
    recs = regularity(de, cross_check=3)
    assert all(r["regular"] is True for r in recs)
    tested = [b for r in recs for b in r["blocks"]]
    assert tested and max(r["pole_order"] for r in recs) > 1            # the pole order does not show it
    assert all(b["certified"] is True for b in tested if b["steps"])
    assert all(b["cross_check"] is True for b in tested if b["size"] <= 3)


def test_triangular_system_with_simple_poles_on_the_diagonal():
    A = [[q(1, 2) / (T - q(1)), ONE / (T - q(1)) ** 3], [ZERO, q(2) / (T - q(1))]]
    rec = regularity(line_de_from_rat(A))[0]
    assert (rec["pole_order"], rec["pole_order_blocks"], rec["regular"], rec["blocks"]) == (3, 1, True, [])


def test_irregular_block_is_found_after_a_change_of_basis():
    rng = random.Random(3)
    bad = [[ONE / (T - q(1)) ** 2, ONE / (T - q(1))], [ZERO, q(1, 3) / (T - q(1))]]
    assert verdicts(bad)["1"] is False
    mixed = gauged(gauged(bad, rng, 3, [ONE]), rng, 2)                  # one full 2 x 2 block
    found = verdicts(mixed, cross_check=2)
    assert found.pop("1") is False and all(v is True for v in found.values())
    # next to a Fuchsian block
    A = fuchsian(3, rng)
    big = [a + [q(rng.randint(-2, 2)) / (T - q(1)) for _ in range(2)] for a in A] + [[ZERO] * 3 + b for b in bad]
    found = verdicts(gauged(big, rng, 3), cross_check=2)
    assert found.pop("1") is False and all(v is True for v in found.values())


@pytest.mark.parametrize("n", [2, 5, 9])
def test_companion_systems(n):
    # y^(n) = (t-1)^(-n) y is of Euler type; with (t-1)^(-n-1) the slope is 1/n
    assert verdicts(companion(n, ONE / (T - q(1)) ** n), cross_check=5) == {"1": True, "inf": True}
    assert verdicts(companion(n, ONE / (T - q(1)) ** (n + 1)), cross_check=5)["1"] is False


def test_irregular_at_the_roots_of_a_quadratic_factor():
    rng = random.Random(5)
    A = gauged([[T / (T * T - q(2)) ** 2, ONE], [ZERO, ONE / (T - q(1))]], rng, 2)
    recs = regularity(line_de_from_rat(A))
    bad = [r for r in recs if r["regular"] is False]
    assert len(bad) == 1 and len(bad[0]["points"]) == 2 and "t^2" in bad[0]["factor"]


# ------------------------------------------------------------------------------ interface
def test_block_without_constant_cyclic_vector():
    """All entries 1/(t-1)^2: the matrix of ones has the eigenvalues 3, 0, 0, so the point is irregular and
    no constant vector is cyclic.  The cross-check must not stop the test."""
    x = ONE / ((T - q(1)) * (T - q(1)))
    de = line_de_from_rat([[x] * 3 for _ in range(3)])
    rec = [r for r in regularity(de, cross_check=3) if "1" in r["points"]][0]
    assert rec["regular"] is False and rec["blocks"][0]["cross_check"] in (False, None)
    assert [r for r in regularity(de) if "1" in r["points"]][0]["regular"] is False


def test_sign_and_transposition_matter():
    """A regular system whose negative and whose transpose are irregular (x = t - 1)."""
    x = T - q(1)
    x4, x7 = x * x * x * x, x * x * x * x * x * x * x
    A = [[ZERO - ONE / x4, q(3) / x4 - ONE / x7], [ONE / x, ONE / x4]]
    minus = [[ZERO - a for a in row] for row in A]
    transposed = [[A[j][i] for j in range(2)] for i in range(2)]

    def at_one(M):
        return {p: r["regular"] for r in regularity(line_de_from_rat(M), cross_check=2) for p in r["points"]}["1"]

    assert at_one(A) is True and at_one(minus) is False and at_one(transposed) is False


def test_points_time_limit_and_certificates():
    rng = random.Random(11)
    de = line_de_from_rat(gauged(fuchsian(3, rng), rng, 3))
    singular = de.singular_points()
    one = next(p for p in singular if p.label() == "1")
    recs = regularity(de, points=[one, "inf", one], certificates=True)
    assert [r["points"] for r in recs] == [["1"], ["inf"]]
    cert = [b["certificate"] for r in recs for b in r["blocks"] if "certificate" in b]
    assert cert and all(len(c["numerator"]) == 3 for c in cert)
    json.dumps(recs)
    undecided = regularity(de, points=[one], time_limit=-1.0)[0]
    assert undecided["blocks"] and undecided["regular"] is None and "undecided" in describe(undecided)
    with pytest.raises(ValueError, match="neither"):
        regularity(de, points=["1"])


def test_run_records_the_verdict():
    point = run(spec(POLE, {"1": FIN}, {"I1": "1"}))["points"][0]
    assert point["regular"] is True and point["matrix_pole_order"] == 1
    skipped = spec(POLE, {"1": FIN}, {"I1": "1"}, check_regular=False)
    blocks = build_pass(skipped, 1, log=quiet)
    assert "regular" not in blocks.points[0] and any("not tested" in x for x in blocks.header["notes"])
    assert blocks.header["sha256"]["conditions"] == build_pass(spec(POLE, {"1": FIN}, {"I1": "1"}), 1, log=quiet).header[
        "sha256"]["conditions"]


def test_condition_at_an_irregular_point_is_an_error():
    # I2 = exp(-eps/(t-1)) I1 has every exponent class and none: the conditions say nothing here
    de = line_de(("0", "0"), ("0", "eps/(t-1)^2"), masters=["I1", "I2"])
    with pytest.raises(IrregularPoint, match="irregular singular point"):
        build_pass(spec(de, {"1": FIN}, {"I1": "1"}), 1, log=quiet)
    s = spec(de, [{"t": "1", "conditions": []}], {"I1": "1"})         # without a condition: recorded
    lines, _ = load_lines(s)
    tasks, _ = prepare_points(s, lines, pass_settings(s)[0])
    assert check_points(lines, tasks) == {0: {"matrix_pole_order": 2, "regular": False}}


def test_command(tmp_path, root, capsys):
    out = tmp_path / "report.json"
    assert main(["regular", str(root / "examples/box/spec.json"), "-o", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["regular"] is True and report["lines"][0]["points"]
    assert any(p["conditions"] for p in report["lines"][0]["points"])
    assert "all tested points are regular" in capsys.readouterr().err
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(spec(line_de(("1/(t-1)^3",)), {"1": FIN}, {"m0": "1"})))
    assert main(["regular", str(bad), "--conditions-only", "-o", str(out)]) == 3
    report = json.loads(out.read_text())
    assert report["regular"] is False and [p["points"] for p in report["lines"][0]["points"]] == [["1"]]
    assert main(["run", str(bad), "-o", str(out)]) == 1                 # the run refuses the point
