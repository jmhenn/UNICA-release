"""Small specifications for the tests; the exact answers are in the comments of the tests."""
import copy

from unica.run import run_spec

EPS = "-1/1000"
FIN = ["exponent_no_pole"]


def quiet(message):
    pass


def line_de(*rows, masters=None):
    """Line DE dI/dt = A I from the rows of A."""
    return {"var": "t", "A": [list(r) for r in rows], "masters": list(masters or [f"m{i}" for i in range(len(rows))])}


def spec(de, points, known, **keys):
    """points: {t: conditions} or a list of point entries."""
    if isinstance(points, dict):
        points = [{"t": t, "conditions": c} for t, c in points.items()]
    out = {"eps": EPS, "dps": 30, "lines": [{"de": de, "points": points}], "known": known}
    out.update(keys)
    return out


def run(s, **keys):
    """Result of a specification, which must not be changed by the run."""
    s = dict(s, **keys)
    before = copy.deepcopy(s)
    result = run_spec(s, log=quiet)
    assert s == before
    return result


def reasons(result):
    return " | ".join(result["status_reasons"])


# I2' = 2 (I1 - I2)/(t-1): no pole at t = 1 means I2 = I1
POLE = line_de(("0", "0"), ("2/(t-1)", "-2/(t-1)"), masters=["I1", "I2"])
