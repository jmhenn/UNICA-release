"""Tests on the one-loop box with internal mass: its DE against the derivation, the values against
direct integration, the number of conditions and of free constants, and the command line."""
import json
import os
import subprocess
import sys
from pathlib import Path

import mpmath as mp
import pytest
import sympy as sp

import unica
from unica.io import load_de
from unica.plan import plan_from_config
from unica.run import load_spec, run_spec

QUIET = lambda s: None


def _number(v):
    if isinstance(v, (list, tuple)):
        return mp.mpc(mp.mpf(str(v[0])), mp.mpf(str(v[1])))
    return mp.mpc(mp.mpmathify(str(v)))


def _digits(x, y):
    err = abs(x - y) / abs(y)
    return float(-mp.log10(err)) if err else 99.0


def _values(result):
    with mp.workdps(80):                    # all printed digits, whatever the current precision
        return {k: _number(v) for k, v in result["values"].items()}


@pytest.fixture(scope="module")
def box_run(root):
    return run_spec(load_spec(root / "examples/box/spec.json"), log=QUIET)


# ------------------------------------------------------------------- the DE
def _same_matrix(stored, derived, env):
    """Exact comparison at one rational point of load_de's matrix with sympy field elements."""
    for i, row in enumerate(derived):
        for j, x in enumerate(row):
            y = sp.sympify(x.as_expr() if hasattr(x, "as_expr") else x).subs(env)
            z = stored[i, j]
            assert sp.Rational(int(z.p), int(z.q)) == y, (i, j)


def test_box_de(root, box):
    de = load_de(root / "examples" / "box" / "de.json")
    assert de.masters == box.NAMES
    assert de.check_flat({"eps": "-3/17"})["flat"]
    A = box.derive()
    assert box.check_flat(A) and box.check_scaling(A)
    at = de.at({"s": "-3/7", "t": "-5/3", "m2": "11/4"}, {"eps": "-3/17"})
    env = {"s": sp.Rational(-3, 7), "t": sp.Rational(-5, 3), "m2": sp.Rational(11, 4), "d": 4 + sp.Rational(6, 17)}
    for v in A:
        _same_matrix(at[v], A[v], env)


# ------------------------------------------------------- counts, free constants, two passes
def test_box_result(box_run):
    assert box_run["status"] == "verified" and box_run["null_space"]["null_dim"] == 1
    assert [sum(p["conditions"].values()) for p in box_run["points"]] == [3, 3, 3, 2]
    assert min(box_run["checks"].values()) > 28 and box_run["verify"]["digits_min"] > 28
    assert box_run["redundancy"]["redundant_blocks"]


def test_stored_result(root, box_run):
    stored = _values(json.loads((root / "examples/box/result.json").read_text()))
    with mp.workdps(40):
        assert all(_digits(x, stored[k]) > 28 for k, x in _values(box_run).items())


def test_planned_specification(root):
    """The planner writes a specification that gives the same values."""
    cfg = json.loads((root / "examples/box/plan.json").read_text())
    planned = plan_from_config(cfg, root / "examples/box", log=QUIET)["spec"]
    res = run_spec(dict(planned, _dir=str(root / "examples/box")), log=QUIET)
    assert res["status"] == "verified" and res["null_space"]["null_dim"] == 1


# -------------------------------------------------------------------- values, independently
def test_box_values_direct(box, box_run):
    """All six masters against their parameter integrals (Gauss-Legendre, 24 nodes)."""
    got = _values(box_run)
    with mp.workdps(35):
        for name, x in zip(box.NAMES, box.direct({"s": -1, "t": -2, "m2": 1}, "-1/1000")):
            assert _digits(got[name], x) > 24, name


def test_box_other_basis(box_run):
    """The box in another basis (box over tadpole with three equal
    propagators, opposite overall sign): -0.2551010696556883747..."""
    with mp.workdps(35):
        x = -_values(box_run)["D"] / (mp.gamma(1 - mp.mpf(1) / 1000) / 2)
        assert _digits(x, mp.mpf("-0.255101069655688374754721763132")) > 28


# ------------------------------------------------------------------------- the command line
def _unica(args, cwd):
    env = dict(os.environ, PYTHONPATH=str(Path(unica.__file__).resolve().parents[1]))
    p = subprocess.run([sys.executable, "-m", "unica", *map(str, args)], cwd=cwd, env=env,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_command_line_from_another_directory(root, tmp_path):
    _unica(["run", root / "examples/box/spec.json", "-o", tmp_path / "r.json"], tmp_path)
    assert json.loads((tmp_path / "r.json").read_text())["status"] == "verified"


def test_box_above_threshold(root, box_run, tmp_path):
    """s = 5 + i0, t = -2: the s bubble against Gamma(eps) int dx (1 - s x (1-x) - i0)^(-eps)."""
    ex = root / "examples" / "box"
    cfg = json.loads((ex / "eval.json").read_text())
    cfg.update(de=str(ex / "de.json"), values=box_run["values"], targets=cfg["targets"][1:])
    (tmp_path / "eval.json").write_text(json.dumps(cfg))
    _unica(["eval", tmp_path / "eval.json", "-o", tmp_path / "v.json"], tmp_path)
    v = json.loads((tmp_path / "v.json").read_text())["targets"][0]["values"]
    with mp.workdps(35):
        e, r = mp.mpf(-1) / 1000, mp.sqrt(mp.mpf(1) / 5)                # 1 - 5 x (1-x) = 0 at (1 +- r)/2

        def f(x):
            F = 1 - 5 * x * (1 - x)
            return mp.exp(-e * (mp.log(abs(F)) - (1j * mp.pi if F < 0 else 0)))      # F - i0
        exact = mp.gamma(e) * mp.quad(f, [0, (1 - r) / 2, mp.mpf(1) / 2, (1 + r) / 2, 1])
        assert _digits(_number(v["Bs"]), exact) > 25
        # the box: value in the other basis, see test_box_other_basis
        old = mp.mpc("-0.521690430741643883041991570128", "-0.526169657089283090441187293922")
        assert _digits(-_number(v["D"]) / (mp.gamma(1 + e) / 2), old) > 25
