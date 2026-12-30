"""The a = 0 clause of the exponent condition (no logarithm, no pole) on small exact systems.

All are written in x = t - 1 and have integer exponents only, so every solution
lies in the class a = 0, f = 0.  The systems include local forms that are not Fuchsian (T4, T5, T7:
poles of order two and three in A at a regular singular point), a Jordan block at exponent -1 (T6),
a pole below the leading one (T8) and a logarithm that multiplies a pole (T9).

For each system the general solution is in the comment.  `logs` is the number of conditions that
remove the logarithms; `both` is the number that remove logarithms and poles."""
import pytest

from toys import line_de, run, spec

X = "(t-1)"
TOYS = {
    # G = (c1/x, c2)
    "T1": ([[f"-1/{X}", "0"], ["0", "0"]], 0, 1),
    # G = (c1, c1 L + c2)
    "T2": ([["0", "0"], [f"1/{X}", "0"]], 1, 1),
    # G = (c1/x, c1 L + c2): the pole and the logarithm come with the same constant
    "T3": ([[f"-1/{X}", "0"], ["1", "0"]], 1, 1),
    # G = (c1, -c1/x + c2): double pole in A
    "T4": ([["0", "0"], [f"1/{X}^2", "0"]], 0, 1),
    # G = (c1 + c2/x, c2 x): triple pole in A
    "T5": ([["0", f"-1/{X}^3"], ["0", f"1/{X}"]], 0, 1),
    # G = (c1, c1 L + c2)/x: Jordan block at exponent -1
    "T6": ([[f"-1/{X}", "0"], [f"1/{X}", f"-1/{X}"]], 1, 2),
    # G = (c1 + c2/x, c2 x, c1 L - c2/x + c3)
    "T7": ([["0", f"-1/{X}^3", "0"], ["0", f"1/{X}", "0"], [f"1/{X}", "0", "0"]], 1, 2),
    # G = (c1/x, c2/x^2 + c1/x): the simple pole of c1 lies below the leading pole
    "T8": ([[f"-1/{X}", "0"], [f"1/{X}", f"-2/{X}"]], 0, 2),
    # G = (c1/x^2, c1 L/x + c2/x): a logarithm times a pole, below the leading pole
    "T9": ([[f"-2/{X}", "0"], ["1", f"-1/{X}"]], 1, 2),
}
LOGS = {"forbid": "a > 0", "nolog": "a == 0", "name": "logs"}


@pytest.mark.parametrize("name", sorted(TOYS))
def test_no_logarithm_and_no_pole(name):
    rows, logs, both = TOYS[name]
    r = run(spec(line_de(*rows), {"1": ["exponent", "exponent_no_pole", LOGS]}, {}, verify=False))
    assert r["points"][0]["conditions"] == {"exponent": logs, "exponent_no_pole": both, "logs": logs}


@pytest.mark.parametrize("name", ["T5", "T7", "T9"])
def test_the_count_does_not_depend_on_the_basis(name):
    """The same systems after a constant change of basis that mixes all masters."""
    rows, logs, both = TOYS[name]
    n = len(rows)
    S = [[1 if i == j else (j + 2 if j > i else 0) for j in range(n)] for i in range(n)]      # unit upper triangular
    Si = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    for i in range(n - 1, -1, -1):                                                         # inverse by back substitution
        for j in range(i + 1, n):
            Si[i][j] = -sum(S[i][k] * Si[k][j] for k in range(i + 1, j + 1))
    term = lambda c, a: f"({c})*({a})"
    mixed = [[" + ".join(term(S[i][k] * Si[l][j], rows[k][l]) for k in range(n) for l in range(n)
                         if S[i][k] * Si[l][j] and rows[k][l] != "0") or "0" for j in range(n)] for i in range(n)]
    r = run(spec(line_de(*mixed), {"1": ["exponent", "exponent_no_pole", LOGS]}, {}, verify=False))
    assert r["points"][0]["conditions"] == {"exponent": logs, "exponent_no_pole": both, "logs": logs}
