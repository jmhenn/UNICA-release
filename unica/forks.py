"""Work on several processes that share their set-up (option `fork`).

A helper process is started once.  It imports unica, reads the equations and prepares them; then it forks: a child
sees everything that was prepared before without computing, reading or storing it again.  The caller itself is never
forked, it may have threads.

  compute_points   one child per singular point, at most `jobs` at a time, the most expensive points first; steps
                   of paths that several points need are exchanged through files in a temporary folder; at the end, when
                   fewer points than processes are left, the kernels of the last points use several threads (`spare`)
  SplitSystem      reading a large differential equation: every child parses and evaluates a part of the entries

The helper leaves, and stops its children, when its standard input is closed, so nothing stays behind when the
caller is killed.  Without os.fork, and on macOS, `available` is False and the other routines are used."""
from __future__ import annotations

import gc
import json
import mmap
import os
import pickle
import selectors
import signal
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

from flint import fmpq, fmpq_mat, fmpq_poly

from . import compiled
from .expr import Rat, parse, symbols
from .io import DESystem

__all__ = ["available", "compute_points", "SplitSystem", "LARGE"]

LARGE = 700_000                 # characters of a system from which reading it in parts pays
STEP_WAIT = 0.03                # seconds between two looks at a step that another child computes


def available() -> bool:
    return hasattr(os, "fork") and sys.platform != "darwin"


class _Helper:
    """The helper process, seen from the caller.  `data` is what it starts with."""

    def __init__(self, kind: str, data: bytes):
        from .parallel import _environment
        self.folder = tempfile.TemporaryDirectory(prefix="unica_")
        (Path(self.folder.name) / "data").write_bytes(data)
        self.log = tempfile.TemporaryFile("w+")
        self.process = subprocess.Popen([sys.executable, "-m", "unica.forks", kind, self.folder.name], env=_environment(),
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)

    def failed(self, what: str) -> RuntimeError:
        code = self.process.wait()
        self.log.seek(0)
        return RuntimeError(f"{what}: the worker process failed with exit code {code}\n{self.log.read()[-4000:]}")

    def close(self) -> None:
        p = self.process
        try:
            p.stdin.close()                             # it stops its children and leaves
        except OSError:
            pass
        p.stdout.close()
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
        self.log.close()
        self.folder.cleanup()


# ---------------------------------------------------------------------------- the points
def compute_points(items, lines, jobs: int, keep_order: bool = False):
    """As parallel.compute_points.  keep_order: start the points in the given order (they are results in that order anyway)."""
    from . import parallel as par
    data = {"lines": {k: par._line_to_json(lines[k][1]) for k in {t.line_index for t, _ in items}}, "jobs": jobs, "keep_order": keep_order,
            "items": [(par._task_to_json(t), par._settings_to_json(s)) for t, s in items]}
    helper = _Helper("points", json.dumps(data).encode())
    waiting = {}
    try:
        for k, (task, _) in enumerate(items):
            while k not in waiting:
                text = helper.process.stdout.readline()
                if not text:
                    raise helper.failed(task.label)
                i, answer = json.loads(text)
                waiting[i] = answer
            answer = waiting.pop(k)
            if "error" in answer:
                raise par._failure(answer, task.label)
            yield par.PointResult([par.block_from_json(b) for b in answer["blocks"]], answer["record"])
    finally:                                            # also after an error or an interrupt
        helper.close()


class _Children:
    """Forked processes that send one answer each."""

    def __init__(self):
        self.select, self.running = selectors.DefaultSelector(), {}
        self.select.register(0, selectors.EVENT_READ)

    def start(self, name, work) -> None:
        r, w = os.pipe()
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            code = 1
            try:
                self.select.close()
                os.close(r)
                for f in self.running:
                    os.close(f)
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                with os.fdopen(w, "wb") as f:
                    f.write(work())
                code = 0
            except BaseException:
                traceback.print_exc()
            finally:
                sys.stderr.flush()
                os._exit(code)
        os.close(w)
        self.running[r] = [name, pid, []]
        self.select.register(r, selectors.EVENT_READ)

    def finished(self, timeout=None) -> list:
        """[(name, answer or None)] of the children that have ended; leaves if the caller is gone."""
        out = []
        for key, _ in self.select.select(timeout):
            if key.fd == 0:
                if not os.read(0, 1):
                    self.stop()
                    os._exit(0)
                continue
            name, pid, parts = self.running[key.fd]
            x = os.read(key.fd, 1 << 20)
            if x:
                parts.append(x)
                continue
            self.select.unregister(key.fd)
            os.close(key.fd)
            del self.running[key.fd]
            _, status = os.waitpid(pid, 0)
            out.append((name, b"".join(parts) if status == 0 else None))
        return out

    def stop(self) -> None:
        for _, pid, _ in self.running.values():
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def _cost(task, context, settings) -> float:
    """Rough work of a point: the steps of its path that no other point needs, and the local series."""
    from .points import _obstacles, _route
    tr = context.transporter
    try:
        path = _route(task, _obstacles(task, context), float(settings.rho)).path
        return tr.work(path) + 0.1 * float(tr.n) ** 2 * (1 if path[-1].imag == 0 else 2)
    except ValueError:                                  # reported when the point is computed
        return 0.0


def _serve_points(folder: str) -> None:
    from . import parallel as par
    from .speed import options
    from .transport import precision
    data = json.loads((Path(folder) / "data").read_bytes())
    if options.share and "UNICA_STEP_STORE" not in os.environ:
        os.environ.update(UNICA_STEP_STORE=str(Path(folder) / "steps"), UNICA_STEP_WAIT=str(STEP_WAIT))
    if options.compiled:
        for name in ("_ckern", "_local"):               # built and loaded once, not by every child
            compiled.library(name)
    lines = {int(k): par._line_from_json(x) for k, x in data["lines"].items()}
    items = [(par._task_from_json(t), par._settings_from_json(s)) for t, s in data["items"]]
    groups = {}
    for k, (t, s) in enumerate(items):
        groups.setdefault((t.line_index, s), []).append(k)
    contexts, ready, children, jobs = {}, [], _Children(), data["jobs"]
    todo = list(groups)

    def work(k):
        task, s = items[k]
        key = (task.line_index, s)
        try:
            result = par._compute(task, s, lines[key[0]], {key: contexts[key]}, [items[i][0] for i in groups[key]])
            with precision(s.dps):
                answer = {"blocks": [par.block_to_json(b) for b in result.blocks], "record": result.record}
        except Exception as e:
            answer = par._error(e)
        return json.dumps(answer).encode()

    def deliver(timeout):
        for k, answer in children.finished(timeout):
            text = answer.decode() if answer else json.dumps(
                {"error": {"type": "RuntimeError", "message": f"{items[k][0].label}: the worker process failed", "traceback": ""}})
            sys.stdout.write(f"[{k}, {text}]\n")
            sys.stdout.flush()

    def prepare(key):
        s = key[1]
        with precision(s.dps):
            c = contexts[key] = par._context(lines[key[0]], s, [items[i][0] for i in groups[key]])
            if options.adjoint or options.local:
                c.rows                                  # made here, for all children
            c.prepare(s)
            ready.extend((0.0 if data["keep_order"] else -_cost(items[i][0], c, s) * (s.dps + 20), i) for i in groups[key])
        ready.sort()

    shared = compiled.spare = mmap.mmap(-1, 1)          # one byte, read by the children at every call of a kernel
    shared[0] = 1
    try:
        while todo or ready or children.running:
            while ready and len(children.running) < jobs:
                k = ready.pop(0)[1]
                children.start(k, lambda: work(k))
            if options.spare and not todo and not ready and children.running:
                shared[0] = min(255, max(1, jobs // len(children.running)))
            if todo:
                prepare(todo.pop(0))                    # the next line is prepared while the children work
                gc.collect()
                gc.freeze()                             # the collector does not write to the shared pages
                deliver(0)
            else:
                deliver(None)
            left = {(items[k][0].line_index, items[k][1]) for _, k in ready}
            for key in [x for x in contexts if x not in left]:
                del contexts[key]
    finally:
        children.stop()


# ------------------------------------------------------------------------- the equations
class SplitSystem(DESystem):
    """A system in connection form whose entries are held by several processes, for reading and restricting it.
    The results are exactly those of DESystem."""

    def __init__(self, matrices: dict, vars: list, jobs: int, masters, meta):
        n = {len(M) for M in matrices.values()} | {len(r) for M in matrices.values() for r in M}
        if len(n) != 1:
            raise ValueError(f"matrices of different sizes or not square: {sorted(n)}")
        super().__init__(vars=vars, n=n.pop(), masters=masters, meta=meta)
        self.helper = _Helper("entries", pickle.dumps((vars, self.n, [matrices[v] for v in vars], jobs)))
        found = self.ask("start")
        self.known_symbols = frozenset().union(*(s for s, _ in found))
        self.texts = {k: x for _, part in found for k, x in part.items()}
        self.ask("symbols", self.known_symbols)

    def ask(self, *message) -> list:
        """The answers of all parts."""
        p = self.helper.process
        try:
            pickle.dump(message, p.stdin)
            p.stdin.flush()
            answers = pickle.load(p.stdout)
        except (EOFError, BrokenPipeError, pickle.UnpicklingError):
            raise self.helper.failed("reading the differential equation") from None
        errors = sorted((x[1:] for x in answers if x[0] == "error"), key=lambda x: x[0])
        if errors:                                      # the first one in the order of the entries
            _, name, text = errors[0]
            raise {"ValueError": ValueError, "ZeroDivisionError": ZeroDivisionError}.get(name, _error_class(name))(text)
        return [x[1] for x in answers]

    def close(self) -> None:
        self.helper.close()

    def content(self) -> str:
        n = self.n
        rows = lambda v: "[" + ", ".join("[" + ", ".join(self.texts[v, i, j] for j in range(n)) + "]" for i in range(n)) + "]"
        A = "{" + ", ".join(f"{x!r}: {rows(v)}" for v, x in enumerate(self.vars)) + "}"
        return f"({self.vars!r}, {self.masters!r}, {n!r}, {A}, None, None, None)"

    def on_line(self, line=None, params=None) -> list:
        self._line(line)
        self._env(params)                               # errors of the input are raised here
        out = [[fmpq(0)] * self.n for _ in range(self.n)]
        for part in self.ask("on_line", line, params):
            for i, j, num, den in part:
                x = fmpq(num) if den is None else Rat(_poly(num), _poly(den))
                out[i][j] = out[i][j] + x               # the matrices of several variables contribute
        return out

    def check_regular(self, point: dict, params=None) -> None:
        self.ask("check_regular", {k: str(v) for k, v in point.items()}, params)

    def _with_derivatives(self, pt: dict, params):
        self._env(params)
        A, dA = {}, {}
        for part in self.ask("derivatives", {k: str(v) for k, v in pt.items()}, params):
            for D, new in ((A, part[0]), (dA, part[1])):
                for key, entries in new.items():
                    M = D.setdefault(key, fmpq_mat(self.n, self.n))
                    for i, j, x in entries:
                        M[i, j] = fmpq(x)
        return A, dA


def _error_class(name: str):
    from . import expr
    return getattr(expr, name, RuntimeError)


def _poly(coefficients) -> fmpq_poly:
    return fmpq_poly([fmpq(x) for x in coefficients])


def _mine(matrices, n: int, part: int, jobs: int) -> set:
    """The entries of one part: the longest entries are dealt out first, each to the part with the least text."""
    size = sorted(((len(str(M[i][j])), v, i, j) for v, M in enumerate(matrices) for i in range(n) for j in range(n)), reverse=True)
    load, out = [0] * jobs, set()
    for s, v, i, j in size:
        k = min(range(jobs), key=load.__getitem__)
        load[k] += s + 20
        if k == part:
            out.add((v, i, j))
    return out


class _Part:
    """The work of one child."""

    def __init__(self, vars, n, matrices, part, jobs):
        self.vars, self.n, self.raw, self.mine = vars, n, matrices, _mine(matrices, n, part, jobs)

    def start(self):
        zero = parse("0")
        A = [[[zero] * self.n for _ in range(self.n)] for _ in self.vars]
        acc, texts = set(), {}
        for v, i, j in sorted(self.mine):
            tree = A[v][i][j] = parse(str(self.raw[v][i][j]))
            symbols(tree, acc)
            texts[v, i, j] = repr(tree)
        self.system = DESystem(vars=self.vars, n=self.n, A=dict(zip(self.vars, A)))
        del self.raw
        return acc, texts

    def symbols(self, known):
        self.system.known_symbols = known

    def on_line(self, line, params):
        out = []
        for i, row in enumerate(self.system.on_line(line, params)):
            for j, x in enumerate(row):
                if isinstance(x, Rat):
                    if not x.is_zero():
                        out.append((i, j, [str(c) for c in x.num.coeffs()], [str(c) for c in x.den.coeffs()]))
                elif x != 0:
                    out.append((i, j, str(x), None))
        return out

    def check_regular(self, point, params):
        self.system.check_regular(point, params)

    def derivatives(self, pt, params):
        A, dA = self.system._with_derivatives({k: fmpq(v) for k, v in pt.items()}, params)
        short = lambda M: [(i, j, str(M[i, j])) for i in range(self.n) for j in range(self.n) if M[i, j] != 0]
        return {k: short(M) for k, M in A.items()}, {k: short(M) for k, M in dA.items()}


def _serve_entries(folder: str) -> None:
    from multiprocessing import Pipe
    vars, n, matrices, jobs = pickle.loads((Path(folder) / "data").read_bytes())
    ends, pids = [], []
    for part in range(jobs):
        here, there = Pipe()
        pid = os.fork()
        if pid == 0:
            try:
                here.close()
                for e in ends:
                    e.close()
                p = _Part(vars, n, matrices, part, jobs)
                while True:
                    name, *args = there.recv()
                    try:
                        answer = ("done", getattr(p, name)(*args))
                    except Exception as e:
                        answer = ("error", getattr(e, "entry", (-1,)), type(e).__name__, str(e))
                    there.send(answer)
            except EOFError:                            # the helper is gone
                pass
            except BaseException:
                traceback.print_exc()
            finally:
                sys.stderr.flush()
                os._exit(0)
        there.close()
        ends.append(here)
        pids.append(pid)
    del matrices
    while True:
        try:
            message = pickle.load(sys.stdin.buffer)
        except EOFError:
            break
        for e in ends:
            e.send(message)
        pickle.dump([e.recv() for e in ends], sys.stdout.buffer)
        sys.stdout.buffer.flush()
    for e in ends:
        e.close()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # the caller ends the run
    from unica.speed import configure
    configure()
    {"points": _serve_points, "entries": _serve_entries}[sys.argv[1]](sys.argv[2])
