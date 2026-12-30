"""Processes that share their set-up (unica.forks): the same results, bit by bit, and nothing left behind."""
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from test_speed import FAMILY, same
from toys import FIN, POLE, line_de, quiet, run, spec
from unica import forks
from unica.expr import ZeroDenominator
from unica.io import de_from_dict
from unica.parallel import compute_points
from unica.specification import load_lines, system_hash

pytestmark = pytest.mark.skipif(not forks.available(), reason="no fork")
CONNECTION = {"vars": ["x", "y"], "masters": ["a", "b"], "eps": "-3/53",
              "A": {"x": [["eps/x", "0"], ["y/(x*(x-y))", "eps/(x-y)+(d-4)/x"]], "y": [["0", "0"], ["-1/(x-y)", "-eps/(x-y)"]]}}
POINT = {"x": "1/3", "y": "2/5"}


@pytest.fixture
def split(monkeypatch):
    monkeypatch.setattr(forks, "LARGE", 0)
    systems = []

    def make(d, jobs=3, **kw):
        systems.append(de_from_dict(d, jobs=jobs, **kw))
        assert isinstance(systems[-1], forks.SplitSystem)
        return systems[-1]
    yield make
    for s in systems:
        s.close()


def test_split_system_is_the_same(split):
    a, b = de_from_dict(CONNECTION), split(CONNECTION)
    assert system_hash(a) == system_hash(b) and a.free_symbols() == b.free_symbols() == {"x", "y", "eps", "d"}
    params = {"eps": "-3/53"}
    assert a.check_flat(params) == b.check_flat(params)
    line = {"x0": POINT, "dir": {"x": "1", "y": "2/7"}}
    p, q = a.restrict(line, params), b.restrict(line, params)
    assert p.q == q.q and p.P == q.P and p.meta == q.meta and p.masters == q.masters
    assert split(CONNECTION, vars=["y"]).vars == ["y"]


def test_split_system_errors(split):
    a, b = de_from_dict(CONNECTION), split(CONNECTION)
    for s in (a, b):
        with pytest.raises(ValueError, match=r"entry \(2, 1\) of the matrix for x"):
            s.check_regular({"x": "1", "y": "1"}, {"eps": "-3/53"})
        with pytest.raises(ZeroDenominator):
            s._with_derivatives({"x": forks.fmpq(1), "y": forks.fmpq(1)}, {"eps": "-3/53"})
        with pytest.raises(ValueError, match="contradict"):
            s.restrict({"x0": POINT, "dir": {"x": "1"}}, {"eps": "-3/53", "d": "4"})
    bad = json.loads(json.dumps(CONNECTION))
    bad["A"]["x"][1][1] = "eps/(x-y"
    for jobs in (1, 3):
        with pytest.raises(ValueError):
            de_from_dict(bad, jobs=jobs)


def test_run_from_a_split_system(monkeypatch):
    monkeypatch.setattr(forks, "LARGE", 0)
    s = spec(FAMILY, {t: FIN for t in ("1", "2", "3")}, {}, jobs=3, check_integrability=False)
    old, new = same(s, "split=0,fork=0", "split=1,fork=1")
    assert old.header["sha256"] == new.header["sha256"] if "sha256" in old.header else True
    for a, b in zip(old.points, new.points):
        assert {k: v for k, v in a.items() if k != "seconds"} == {k: v for k, v in b.items() if k != "seconds"}


def test_spare_processors(monkeypatch):
    """One point and three processes: the kernels run with three threads and give the same numbers."""
    from unica import compiled
    monkeypatch.setattr(compiled, "spare", bytearray([3]))
    assert compiled.threads() == 3
    monkeypatch.undo()
    assert compiled.threads() == 1
    s = spec(FAMILY, {t: FIN for t in ("1", "2")}, {}, jobs=3)
    old, new = same(s, "fork=1,spare=0", "fork=1,spare=1")
    for a, b in zip(old.points, new.points):
        assert {k: v for k, v in a.items() if k != "seconds"} == {k: v for k, v in b.items() if k != "seconds"}


def _children():
    me = os.getpid()
    return [p for p in map(int, filter(str.isdigit, os.listdir("/proc"))) if p != me and _parent(p) == me]


def _parent(p):
    try:
        return int(open(f"/proc/{p}/stat").read().rsplit(")", 1)[1].split()[1])
    except OSError:
        return None


def test_errors_and_early_end():
    s = spec(FAMILY, {t: FIN for t in ("1", "2", "3")}, {}, jobs=3)
    from unica.points import prepare_points
    from unica.run import pass_settings
    lines, _ = load_lines(s)
    settings = pass_settings(dict(s, verify=False))[0]
    items = [(t, settings) for t in prepare_points(s, lines, settings)[0]]
    before = _children()
    g = forks.compute_points(items, lines, 2)
    assert next(g).record["t"] == "1"
    g.close()                                           # the caller has enough
    assert _children() == before
    many = spec(line_de(("17*eps/(t-1)",)), {"1": FIN, "inf": ["P"]}, {}, jobs=2, speed="local=0,exact=0")
    with pytest.raises(Exception, match="17|class|window|exponent"):
        run(many)
    assert _children() == before


def test_nothing_is_left_when_the_caller_is_killed(tmp_path):
    code = f"""
import os, sys, time
from unica import parallel, forks
from unica.points import prepare_points
from unica.run import pass_settings
from unica.specification import load_lines
def slow(*a):
    open({str(tmp_path)!r} + "/" + str(os.getpid()), "w").close(); time.sleep(600)
s = {spec(POLE, {"1": FIN, "inf": ["P"]}, {})!r}
"""
    script = tmp_path / "run.py"
    script.write_text(code + '''
import subprocess
real = subprocess.Popen
def popen(args, **kw):                                  # the helper with a computation that never ends
    return real([sys.executable, "-c", "import sys, signal; sys.argv = ['x', *%r]; from unica import parallel, forks; "
                 "import os, time\\ndef slow(*a): open(%r + '/' + str(os.getpid()), 'w').close(); time.sleep(600)\\n"
                 "parallel._compute = slow; forks._serve_points(sys.argv[2])" % (args[3:], os.path.dirname(__file__))], **kw)
subprocess.Popen = popen
lines, _ = load_lines(s)
settings = pass_settings(dict(s, verify=False))[0]
list(forks.compute_points([(t, settings) for t in prepare_points(s, lines, settings)[0]], lines, 2))
''')
    p = subprocess.Popen([sys.executable, str(script)], env=dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path)))
    pids = []
    for _ in range(300):
        pids = [int(x) for x in os.listdir(tmp_path) if x.isdigit()]
        if len(pids) == 2:
            break
        time.sleep(0.1)
    assert len(pids) == 2
    p.send_signal(signal.SIGKILL)
    p.wait()
    for _ in range(100):
        if not any(os.path.exists(f"/proc/{x}") for x in pids):
            break
        time.sleep(0.1)
    assert not any(os.path.exists(f"/proc/{x}") for x in pids)
