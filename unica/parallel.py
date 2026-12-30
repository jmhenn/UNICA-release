"""Computing singular points in parallel.

The points are independent.  They run on children of one helper process that has prepared the equation
(unica.forks, option fork).  Without it they run on processes that live for the whole run and read the equation
once each (`serve`), or, with the option workers=0 (unica.speed), every point in a fresh Python process (this
module as a script) that reads the line DE, the task and the settings as JSON on standard input and
writes the result on standard output.  A fresh process, rather than a fork, is safe
together with threads and on macOS, does not import the caller's main script again, and can
fix the number of BLAS threads before numpy is loaded.  Numbers are exchanged exactly
(rationals as p/q, floating-point numbers as mantissa and exponent), so the result is
bitwise that of the serial computation.
"""
from __future__ import annotations

import json
from fractions import Fraction
import os
import queue
import subprocess
import sys
import tempfile
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

from flint import fmpq, fmpq_poly

from . import compiled, forks
from .blocks import block_from_json, block_to_json
from .classes import CensusError, UndecidedError
from .de import LineDE, _frac
from .linalg import RankError
from .normalisation import Factor, NormalisationError
from .speed import active, options
from .points import LineContext, PassSettings, PointResult, PointTask, compute_point
from .transport import precision

__all__ = ["compute_points", "number_of_jobs"]

DEFAULT_CAP = 4                 # processes, unless the user asks for a number
MORE_DIGITS = 14                # added when the digits do not decide a rank
SMALL_SYSTEM = 10               # fewer masters: a process would cost more than it saves
THREAD_VARIABLES = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
_ERRORS = {c.__name__: c for c in (CensusError, UndecidedError, NormalisationError, ValueError, RuntimeError, ZeroDivisionError,
                                   NotImplementedError, RankError)}


# ------------------------------------------------------------------- number of processes
def available_cpus() -> int:
    """CPUs this process may use."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:                              # not on macOS
        return os.cpu_count() or 1


def number_of_jobs(spec: dict, n_points: int, n_masters: int) -> int:
    """Processes for n_points points.  A number given as "jobs" in the specification, or
    else in the environment variable UNICA_JOBS, is used as it is; without one the default
    is at most DEFAULT_CAP and at most the number of idle CPUs (load average).  Never more
    than the number of points or of CPUs available to the process."""
    asked = spec.get("jobs", os.environ.get("UNICA_JOBS") or None)
    limit = min(n_points, available_cpus())
    if asked is not None:
        if int(asked) < 1:
            raise ValueError(f"jobs = {asked}: must be at least 1")
        return max(1, min(int(asked), limit))
    if n_masters < SMALL_SYSTEM:
        return 1
    try:
        idle = int(available_cpus() - os.getloadavg()[0])
    except OSError:
        idle = 1
    return max(1, min(DEFAULT_CAP, limit, idle))


# ----------------------------------------------------------------------------- the work
def compute_points(items, lines, jobs: int = 1):
    """Yield the PointResult of every (PointTask, PassSettings) of `items`, in order.
    lines: [(line entry, LineDE)]."""
    items = list(items)
    if jobs <= 1 or len(items) <= 1:
        contexts = {}
        for task, settings in items:
            key = (task.line_index, settings)
            yield _compute(task, settings, lines[task.line_index][1], contexts, [t for t, s in items if (t.line_index, s) == key])
        return
    if options.fork and forks.available():
        yield from forks.compute_points(items, lines, min(jobs, len(items)), keep_order=options.adaptive > 0 or options.enough > 0)
        return
    if options.workers:
        yield from _compute_with_servers(items, lines, min(jobs, len(items)))
        return
    line_data = {k: _line_to_json(lines[k][1]) for k in {task.line_index for task, _ in items}}
    running, lock, stop = set(), threading.Lock(), threading.Event()

    def one(item):
        task, settings = item
        return _run_worker({"line": line_data[task.line_index], "task": _task_to_json(task),
                            "settings": _settings_to_json(settings)}, task.label, running, lock, stop)

    pool = ThreadPoolExecutor(min(jobs, len(items)))
    try:
        yield from pool.map(one, items)
    finally:                                            # also after an error or an interrupt
        stop.set()
        pool.shutdown(wait=False, cancel_futures=True)
        with lock:
            for process in running:
                process.terminate()


def _context(de, settings, tasks) -> LineContext:
    context = LineContext(de, settings.dps)
    if options.adjoint:
        context.announce(tasks, settings.rho)
    return context


def _compute(task, settings, de, contexts: dict, tasks) -> PointResult:
    """One point.  contexts: {(line, settings): LineContext}, extended here.  With the option `tuned` the digit goal
    is also the first choice of the working precision; a point where it does not decide a rank is repeated with
    more digits."""
    for k in range(4 if options.tuned else 1):
        s = replace(settings, dps=settings.dps + k * MORE_DIGITS)
        key = (task.line_index, s)
        with precision(s.dps):
            if key not in contexts:
                if not options.adaptive:                    # the points come line by line, pass by pass
                    for old in [x for x in contexts if x[0] != key[0] or k == 0]:
                        del contexts[old]
                contexts[key] = _context(de, s, tasks)
            try:
                result = compute_point(task, contexts[key], s)
            except (RankError, *((UndecidedError,) if options.noise else ())) as e:
                if k == 3 or not options.tuned:
                    raise
                why = str(e)
                continue
        if k:
            result.record["working_digits"] = s.dps
            result.record.setdefault("notes", []).append(f"computed with {s.dps} working digits ({why[:160]})")
        return result


def _environment() -> dict:
    env = dict(os.environ, **{v: "1" for v in THREAD_VARIABLES})
    env.setdefault("OMP_WAIT_POLICY", "passive")         # threads without work do not use the processor
    root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join([root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    return dict(env, UNICA_SPEED=",".join(f"{k}={v}" for k, v in active().items()))


def _error(e: Exception) -> dict:
    return {"error": {"type": type(e).__name__, "message": str(e), "traceback": traceback.format_exc()}}


def _failure(answer, label):
    e = answer["error"]
    kind = _ERRORS.get(e["type"])
    return kind(e["message"]) if kind else RuntimeError(f"{label}: {e['type']}: {e['message']}\n{e['traceback']}")


def _compute_with_servers(items, lines, jobs: int):
    """The points on `jobs` processes that live for the whole run: each reads the equations once (from one
    temporary file) and keeps what it has prepared for a line.  With the option `share` the steps of the
    paths are exchanged through files in a temporary folder."""
    folder = tempfile.TemporaryDirectory(prefix="unica_")
    data = Path(folder.name) / "lines.json"
    content = {k: _line_to_json(lines[k][1]) for k in {task.line_index for task, _ in items}}
    content["tasks"] = [_task_to_json(t) for t in {t.index: t for t, _ in items}.values()]
    data.write_text(json.dumps(content))
    if options.compiled:
        compiled.library("_ckern")                      # built once, not by every server
        compiled.library("_local")
    env = _environment()
    if options.share and "UNICA_STEP_STORE" not in env:
        env["UNICA_STEP_STORE"] = str(Path(folder.name) / "steps")
    servers, idle, stop = [], queue.SimpleQueue(), threading.Event()
    for _ in range(jobs):
        log = tempfile.TemporaryFile("w+")
        p = subprocess.Popen([sys.executable, "-m", "unica.parallel", "--serve", str(data)], env=env, text=True,
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log)
        p.log = log
        servers.append(p)
        idle.put(p)

    def one(item):
        task, settings = item
        p = idle.get()
        if stop.is_set():
            idle.put(p)
            raise RuntimeError("stopped")
        try:
            p.stdin.write(json.dumps({"task": _task_to_json(task), "settings": _settings_to_json(settings)}) + "\n")
            p.stdin.flush()
            out = p.stdout.readline()
        except (BrokenPipeError, ValueError):
            out = ""
        finally:
            idle.put(p)
        if not out:
            code = p.wait()
            p.log.seek(0)
            raise RuntimeError(f"{task.label}: the worker process failed with exit code {code}\n{p.log.read()[-4000:]}")
        answer = json.loads(out)
        if "error" in answer:
            raise _failure(answer, task.label)
        return PointResult([block_from_json(b) for b in answer["blocks"]], answer["record"])

    pool = ThreadPoolExecutor(jobs)
    try:
        yield from pool.map(one, items)
        for p in servers:
            p.stdin.close()                             # end of input: the server leaves
        for p in servers:
            p.wait()
    finally:                                            # also after an error or an interrupt
        stop.set()
        for p in servers:
            if p.poll() is None:
                p.terminate()
        pool.shutdown(wait=True, cancel_futures=True)
        for p in servers:
            p.wait()
            p.stdout.close()
            p.log.close()
        folder.cleanup()


def serve(path):
    """Worker for many points: one JSON object per line on standard input and output."""
    out, sys.stdout = sys.stdout, sys.stderr
    data, contexts, lines = json.loads(Path(path).read_text()), {}, {}
    tasks = [_task_from_json(t) for t in data["tasks"]]
    for text in sys.stdin:
        d = json.loads(text)
        try:
            settings, task = _settings_from_json(d["settings"]), _task_from_json(d["task"])
            k = task.line_index
            if k not in lines:
                lines[k] = _line_from_json(data[str(k)])
            result = _compute(task, settings, lines[k], contexts, [t for t in tasks if t.line_index == k])
            with precision(settings.dps):
                answer = {"blocks": [block_to_json(b) for b in result.blocks], "record": result.record}
        except Exception as e:
            answer = _error(e)
        out.write(json.dumps(answer) + "\n")
        out.flush()


def _run_worker(payload, label, running, lock, stop) -> PointResult:
    env = _environment()
    with lock:
        if stop.is_set():
            raise RuntimeError("stopped")
        process = subprocess.Popen([sys.executable, "-m", "unica.parallel"], env=env, text=True,
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        running.add(process)
    try:
        out, err = process.communicate(json.dumps(payload))
    finally:
        with lock:
            running.discard(process)
    if process.returncode != 0:
        raise RuntimeError(f"{label}: the worker process failed with exit code {process.returncode}\n{err[-4000:]}")
    answer = json.loads(out)
    if "error" in answer:
        raise _failure(answer, label)
    return PointResult([block_from_json(b) for b in answer["blocks"]], answer["record"])


def main():
    """Worker: one point, JSON on standard input and output."""
    data = json.load(sys.stdin)
    try:
        settings = _settings_from_json(data["settings"])
        task = _task_from_json(data["task"])
        result = _compute(task, settings, _line_from_json(data["line"]), {}, [task])
        with precision(settings.dps):
            answer = {"blocks": [block_to_json(b) for b in result.blocks], "record": result.record}
    except Exception as e:
        answer = _error(e)
    json.dump(answer, sys.stdout)


# ------------------------------------------------------------------------ JSON forms
def _line_to_json(de: LineDE) -> dict:
    out = {"n": de.n, "q": [str(c) for c in de.q.coeffs()], "degree": de.degP,
           "P": [[k, i, j, str(x)] for k, Pk in enumerate(de.P) for i, row in enumerate(Pk)
                 for j, x in enumerate(row) if x != 0]}
    if "_generic" in de.meta:                               # the equation at the second eps (option labels, unica.exact)
        out["generic"] = [str(de.meta["_generic"][0]), _line_to_json(de.meta["_generic"][1])]
    return out


def _line_from_json(d: dict) -> LineDE:
    n, zero = d["n"], fmpq(0)
    P = [[[zero] * n for _ in range(n)] for _ in range(d["degree"] + 1)]
    for k, i, j, x in d["P"]:
        P[k][i][j] = fmpq(x)
    de = LineDE(n=n, q=fmpq_poly([fmpq(c) for c in d["q"]]), P=P)
    if "generic" in d:
        de.meta["_generic"] = (Fraction(d["generic"][0]), _line_from_json(d["generic"][1]))
    return de


def _settings_to_json(s: PassSettings) -> dict:
    return dict(asdict(s), eps=str(s.eps), rho=str(s.rho))


def _settings_from_json(d: dict) -> PassSettings:
    return PassSettings(**dict(d, eps=_frac(d["eps"]), rho=_frac(d["rho"])))


def _task_to_json(t: PointTask) -> dict:
    pair = lambda z: [z.real, z.imag]
    return {"index": t.index, "line": t.line, "line_index": t.line_index, "t": t.t, "side": t.side, "side_reason": t.side_reason,
            "target": t.target if t.target == "inf" else pair(t.target), "sides": sorted(t.sides.items()),
            "path": None if t.path is None else [pair(z) for z in t.path], "conditions": list(t.conditions),
            "factors": [[i, [[list(c), str(e)] for c, e in f.powers]] for i, f in t.factors.items()]}


def _task_from_json(d: dict) -> PointTask:
    return PointTask(**dict(
        d, target=d["target"] if d["target"] == "inf" else complex(*d["target"]),
        sides={k: v for k, v in d["sides"]}, path=None if d["path"] is None else tuple(complex(*z) for z in d["path"]),
        conditions=tuple(d["conditions"]),
        factors={i: Factor(tuple((tuple(c), _frac(e)) for c, e in powers)) for i, powers in d["factors"]}))


if __name__ == "__main__":
    serve(sys.argv[2]) if sys.argv[1:2] == ["--serve"] else main()
