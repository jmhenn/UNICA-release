"""Condition blocks as files, separate jobs, parallel points, command line."""
import json
import subprocess
import sys

import pytest

from toys import FIN, POLE, line_de, quiet, spec
from unica import parallel
from unica.blocks import group_passes, load_blocks, load_reference, merge_blocks, residuals, save_blocks
from unica.classes import CensusError
from unica.normalisation import NormalisationError
from unica.results import add_reference, analyse
from unica.run import build_pass, build_passes, run_spec

NUF = ["analyticity"]


def hyp():
    """Gauss equation of 2F1(-eps, 1+eps; 1-2 eps; t) at the shifted base point, and POLE."""
    de = {"var": "t", "masters": ["F", "z"],
          "A": [["0", "1/(t-1)"], ["(1+eps)*(-eps)/(2-t)", "(1-(1-2*eps)+t-1)/((t-1)*(2-t))"]]}
    s = spec(de, {"1": FIN, "2": FIN, "inf": ["P"]}, {"F": "1"}, dps=30)
    s["lines"].append({"name": "second", "de": de, "side": -1, "points": [{"t": "2", "conditions": FIN + NUF}]})
    return s


def without_times(result):
    text = json.dumps({k: v for k, v in result.items() if k != "seconds"}, sort_keys=True)
    data = json.loads(text)
    for p in data["points"] + data.get("verify", {}).get("points", []):
        p.pop("seconds")
    return data


def test_file_is_exact(tmp_path):
    a = build_pass(hyp(), 1, log=quiet)
    save_blocks(tmp_path / "a.json", a)
    b = load_blocks(tmp_path / "a.json")
    assert b.header == a.header and b.points == a.points and [x.label for x in a.blocks] == [x.label for x in b.blocks]
    for x, y in zip(a.blocks, b.blocks):
        assert (x.kind, x.rank, x.meta) == (y.kind, y.rank, y.meta)
        for p, q in zip(x.matrix.entries(), y.matrix.entries()):
            assert p.real.mid().man_exp() == q.real.mid().man_exp() and p.imag.mid().man_exp() == q.imag.mid().man_exp()
    entries = sum(x.rank * a.n for x in a.blocks)
    size = len(json.dumps(json.loads((tmp_path / "a.json").read_text())["blocks"]))
    assert size < 3000 + entries * 200                          # 30 digits need about 2 x 40 characters
    assert not list(tmp_path.glob("*.tmp*"))


def test_wrong_files(tmp_path):
    a = build_pass(hyp(), 1, log=quiet)
    save_blocks(tmp_path / "a.json", a)
    data = json.loads((tmp_path / "a.json").read_text())
    for change, text in (({"schema": "unica-blocks/99"}, "version"), ({"N": 3}, "columns")):
        (tmp_path / "b.json").write_text(json.dumps({**data, **change}))
        with pytest.raises(ValueError, match=text):
            load_blocks(tmp_path / "b.json")
    data["blocks"][0]["count"] += 1
    (tmp_path / "b.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="stated size"):
        load_blocks(tmp_path / "b.json")


def test_separate_jobs_give_the_result_of_one_run(tmp_path):
    s = hyp()
    parts = [build_pass(s, 2, ["second:*", "L1:t=1"], log=quiet), build_pass(s, 1, ["*:t=2"], log=quiet),
             build_pass(s, 1, ["L1:t=[1i]*"], log=quiet), build_pass(s, 2, ["L1:t=2", "L1:t=inf"], log=quiet)]
    for k, p in enumerate(parts):
        save_blocks(tmp_path / f"{k}.json", p)
    passes = group_passes([load_blocks(tmp_path / f"{k}.json") for k in range(4)])
    assert [p.missing_points() for p in passes] == [[], []]
    assert without_times(analyse(passes)) == without_times(run_spec(s, log=quiet))


def test_merge_refuses_what_does_not_belong_together():
    s = hyp()
    one, two = build_pass(s, 1, ["L1:t=1"], log=quiet), build_pass(s, 1, ["L1:t=2"], log=quiet)
    assert merge_blocks([two, one]).points[0]["t"] == "1"
    assert merge_blocks([one]).missing_points() == ["L1:t=2", "L1:t=inf", "second:t=2"]
    with pytest.raises(ValueError, match="more than once"):
        merge_blocks([one, one])
    with pytest.raises(ValueError, match="different passes"):
        merge_blocks([one, build_pass(s, 2, ["L1:t=2"], log=quiet)])
    with pytest.raises(ValueError, match="different eps"):
        merge_blocks([one, build_pass(dict(s, eps="-1/1001"), 1, ["L1:t=2"], log=quiet)])
    with pytest.raises(ValueError, match="'known'"):
        merge_blocks([one, build_pass(dict(s, known={"F": "2"}), 1, ["L1:t=2"], log=quiet)])
    changed = hyp()
    changed["lines"][1]["side"] = 1
    with pytest.raises(ValueError, match="sha256"):
        merge_blocks([one, build_pass(changed, 1, ["L1:t=2"], log=quiet)])
    with pytest.raises(ValueError, match="no point matches"):
        build_pass(s, 1, ["L7:*"], log=quiet)
    with pytest.raises(ValueError, match="no pass 3"):
        build_passes(s, [3], log=quiet)


def test_incomplete_set_is_reported():
    s = hyp()
    r = analyse([build_pass(s, k, ["L1:t=1", "L1:t=2"], log=quiet) for k in (1, 2)])
    assert any("points not computed" in x for x in r["warnings"])


def test_select_count_and_reference(tmp_path):
    s = spec(POLE, {"1": FIN + [{"forbid": "a == 0 and f == 0", "name": "wrong"}]}, {"I1": "1"})
    passes = build_passes(s, log=quiet)
    assert analyse(passes)["status"] == "failed"
    good = [p.select("*:exponent_no_pole") for p in passes]
    r = analyse(good)
    assert r["status"] == "verified" and r["selection"] == ["L1:t=1:exponent_no_pole"] and any("selection" in x for x in r["warnings"])
    assert [b.label for b in passes[0].select(drop="*:wrong").blocks] == ["L1:t=1:exponent_no_pole"]
    with pytest.raises(ValueError, match="no condition block matches"):
        passes[0].select("*:typo")
    (tmp_path / "ref.json").write_text(json.dumps({"I1": "2", "I2": "2.0"}))
    ref = load_reference(tmp_path / "ref.json", passes[0].masters)
    digits = {x["condition"]: x["digits"] for x in residuals(passes[0], ref)}
    assert digits["exponent_no_pole"] > 25 and digits["wrong"] < 1
    add_reference(r, good[1], [1, 1])
    assert r["reference"]["digits_min"] > 25
    (tmp_path / "ref.csv").write_text("k,x,y\n1,2,5\n2,2,6\n")
    assert load_reference(tmp_path / "ref.csv", ["a", "b"], "x") == [2, 2]
    assert load_reference(tmp_path / "ref.csv", ["a", "b"]) == [5, 6]
    with pytest.raises(ValueError, match="2 values for 3"):
        load_reference(tmp_path / "ref.csv", ["a", "b", "c"])


# ------------------------------------------------------------------------------- parallel
def test_parallel_is_identical_to_serial():
    s = hyp()
    s["lines"][0]["normalisation"] = dict.fromkeys("Fz", "(t-2)**(1/2)")     # also travels to the worker
    s["lines"][0]["points"][1] = {"t": "2", "conditions": ["P"], "path": ["0", "1+I/2", "7/4"]}
    a, b = (build_passes(dict(s, jobs=j), log=quiet) for j in (1, 3))
    for x, y in zip(a, b):
        assert [[str(e.real.mid().man_exp()) + str(e.imag.mid().man_exp()) for e in k.matrix.entries()] for k in x.blocks] \
            == [[str(e.real.mid().man_exp()) + str(e.imag.mid().man_exp()) for e in k.matrix.entries()] for k in y.blocks]
        strip = lambda points: [{k: v for k, v in p.items() if k != "seconds"} for p in points]
        assert strip(x.points) == strip(y.points)


def test_parallel_at_irrational_and_complex_points():
    de = line_de(("0", "0"), ("2*t/(t^2-2)", "-2*t/(t^2-2)-2*t/(t^2+3)"))
    s = spec(de, {t: NUF for t in ("sqrt(2)", "-sqrt(2)", "sqrt(3)*I", "-sqrt(3)*I")}, {"m0": "1"})
    a, b = (run_spec(dict(s, jobs=j), log=quiet) for j in (1, 4))
    assert without_times(a) == without_times(b) and a["points"][2]["conditions"] == {"analyticity": 1}


def test_errors_of_a_worker_reach_the_caller():
    many = spec(line_de(("17*eps/(t-1)",)), {"1": FIN, "inf": ["P"]}, {}, jobs=2)
    with pytest.raises(CensusError):
        run_spec(many, log=quiet)
    bad = spec(line_de(("1/2/(t-1)",)), {"1": FIN, "inf": ["P"]}, {}, jobs=2, normalisation={"m0": "sqrt(t-11/10)"})
    with pytest.raises(NormalisationError):
        run_spec(bad, log=quiet)


def test_number_of_jobs(monkeypatch):
    monkeypatch.setattr(parallel, "available_cpus", lambda: 16)
    monkeypatch.setattr(parallel.os, "getloadavg", lambda: (1.5, 0, 0))
    monkeypatch.delenv("UNICA_JOBS", raising=False)
    jobs = parallel.number_of_jobs
    assert (jobs({}, 14, 50), jobs({}, 3, 50), jobs({}, 14, 5)) == (4, 3, 1)       # cap, points, small system
    monkeypatch.setattr(parallel.os, "getloadavg", lambda: (14.2, 0, 0))
    assert jobs({}, 14, 50) == 1
    monkeypatch.setenv("UNICA_JOBS", "7")
    assert (jobs({}, 14, 5), jobs({}, 3, 50), jobs({"jobs": 2}, 14, 50), jobs({"jobs": 99}, 40, 50)) == (7, 3, 2, 16)
    with pytest.raises(ValueError):
        jobs({"jobs": 0}, 3, 3)


# --------------------------------------------------------------------------- command line
def command(folder, *args):
    from pathlib import Path
    import os
    import unica
    env = dict(os.environ, PYTHONPATH=str(Path(unica.__file__).resolve().parents[1]))
    p = subprocess.run([sys.executable, "-m", "unica", *args], cwd=folder, env=env, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def test_command_line(tmp_path):
    good = spec(POLE, {"1": FIN, "inf": [{"forbid": "a > 0", "name": "c"}]}, {"I1": "1"}, checks={"I2": "1"})
    write = lambda name, s: (tmp_path / name).write_text(json.dumps(s))
    write("good.json", good)
    code, out, _ = command(tmp_path, "good.json")
    whole = json.loads(out)
    assert code == 0 and whole["status"] == "verified"
    assert command(tmp_path, "run", "good.json", "--no-verify", "-o", "u.json")[0] == 0
    assert json.loads((tmp_path / "u.json").read_text())["status"] == "unverified"

    assert command(tmp_path, "build", "good.json", "--list")[1].split() == ["L1:t=1", "L1:t=inf"]
    assert command(tmp_path, "build", "good.json", "-o", "a", "--pass", "1")[0] == 0
    assert command(tmp_path, "build", "good.json", "-o", "b", "--pass", "2", "--point", "L1:t=1")[0] == 0
    assert command(tmp_path, "build", "good.json", "-o", "c", "--pass", "2", "--point", "*inf")[0] == 0
    assert sorted(p.name for p in tmp_path.glob("*.pass?.json")) == ["a.pass1.json", "b.pass2.json", "c.pass2.json"]
    write("ref.json", ["1", "1"])
    code, out, err = command(tmp_path, "analyse", "c.pass2.json", "a.pass1.json", "b.pass2.json", "--reference", "ref.json")
    joined = json.loads(out)
    assert code == 0 and joined.pop("reference")["digits_min"] > 25 and "residual" in err
    assert without_times(joined) == without_times(whole)
    assert command(tmp_path, "analyse", "a.pass1.json", "--drop", "*:exponent_no_pole")[0] == 2

    write("free.json", dict(good, known={}, checks={}))
    write("bad.json", dict(good, checks={"I2": "3"}))
    write("typo.json", dict(good, knwon={}))
    assert command(tmp_path, "run", "free.json")[0] == 2 and command(tmp_path, "run", "bad.json")[0] == 3
    code, out, err = command(tmp_path, "run", "typo.json")
    assert code == 1 and "unknown key 'knwon'" in err and "Traceback" not in err and out == ""
    assert command(tmp_path, "run")[0] == 1 and command(tmp_path, "analyse", "typo.json")[0] == 1
