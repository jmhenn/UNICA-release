"""Scout: which points of which lines are worth computing (specification key `scout`, command `unica scout`).

Before the high-precision work, the equation is solved in double precision along every line, and the conditions
of the real singular points are read off from the loop matrices.  That takes seconds.  It tells

  - how many constants the lines leave free, for the first line, the first two lines, and so on;
  - which points are needed to reach this number at the least expected cost.

Only these points are then computed at full precision, by the unchanged algorithm.  The scout has no error
bounds, so its answers are used for the choice only:

  - every line is done twice, with different radii and step sizes; a point counts only if both agree on the space of
    conditions, and if their number is the exact one (unica.exact) where that is known;
  - a point that stays undecided is computed at full precision whenever constants are left free without it;
  - after the full computation the number of free constants is determined again (unica.run).  If it is not the number
    expected here, the points that were left out are computed as well.

The boundary vector has to be real, and the conditions the exponent condition at real points with all intermediate
points passed on one side; otherwise `applies` gives the reason why the scout is not used.

A smaller set of points holds fewer conditions that test each other."""
from __future__ import annotations

import ctypes
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

import numpy as np
import scipy.linalg as sl
from flint import acb, acb_mat
from scipy.integrate._ivp import dop853_coefficients as _RK
from scipy.sparse.csgraph import connected_components

from . import compiled
from .conditions import resolve
from .de import rescaled, rescaling
from .transport import precision

__all__ = ["applies", "scout", "Scouted"]

STAGES = 12
_A, _B, _C = np.ascontiguousarray(_RK.A[:STAGES, :STAGES]).copy(), np.array(_RK.B[:STAGES]), np.array(_RK.C[:STAGES])
PASSES = ((.5, .05), (.4, .035), (.3, .04), (.6, .03))      # (radius of the half circles, step), relative to the distances
AGREE = 1e-4                                                # largest sine of the angles between the row spaces of two passes
EIGENVALUE = 2e-3                                           # largest distance of an eigenvalue from exp(2 pi i (f + a eps))
WEAKER = 0.1                                                # a choice may lower the smallest singular value by this factor
_FLAGS = ("-fno-math-errno", "-fno-trapping-math", "-fno-signed-zeros", "-fassociative-math", "-freciprocal-math", "-lm")


def _ref(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def applies(tasks, real: bool) -> str | None:
    """None if the scout can be used for these points, otherwise the reason why not."""
    if not real:
        return "the boundary vector is not real"
    for t in tasks:
        if t.target == "inf" or complex(t.target).imag != 0:
            return f"{t.label} is not a real point"
        if t.factors:
            return "normalised masters"
        if t.sides or t.path is not None:
            return f"{t.label} has its own path"
        if len(t.conditions) != 1 or t.conditions[0] != "exponent" or resolve(t.conditions[0]).nopole:
            return f"{t.label}: conditions other than `exponent`"
    sides = {}
    for t in tasks:                     # behind the base point and beyond it may differ: the vector is real
        if sides.setdefault((t.line_index, t.target.real > 0), t.side) != t.side:
            return f"the points of line {t.line} are passed on different sides"
    return None if compiled.library("_scout", _FLAGS) is not None else "no C compiler"


# ------------------------------------------------------------------------------- one line in double precision
class _Line:
    """The equation of a line in partial fractions, sorted into blocks."""

    def __init__(self, de, digits: int = 120):
        q, P, n = de.q, de.P, de.n
        self.n, ent, sup = n, {}, np.zeros((n, n), bool)
        for m, M in enumerate(P):
            for i, row in enumerate(M):
                for j, x in enumerate(row):
                    if x != 0:
                        sup[i, j] = True
                        ent.setdefault((i, j), []).append((m, x))
        nb, lab = connected_components(sup, directed=True, connection="strong")
        dep = [set() for _ in range(nb)]
        for i, j in zip(*np.nonzero(sup)):
            if lab[i] != lab[j]:
                dep[lab[i]].add(lab[j])
        done, order = set(), []
        while len(order) < nb:                              # lower integrals first
            for b in range(nb):
                if b not in done and dep[b] <= done:
                    done.add(b)
                    order.append(b)
        self.perm = np.array([i for b in order for i in np.flatnonzero(lab == b)])
        inv, hi, k = np.argsort(self.perm), [], 0
        for b in order:
            s = int((lab == b).sum())
            k += s
            hi += [k] * s
        self.hi = np.array(hi, np.int32)
        with precision(digits):
            self._fractions(q, P, ent, inv)

    def _fractions(self, q, P, ent, inv) -> None:
        n, pol, self.real = self.n, [], []
        for f, m in q.factor()[1]:
            roots = [acb(-f[0] / f[1])] if f.degree() == 1 else [r for r, _ in f.complex_roots()]
            for r in roots:
                real = f.degree() == 1 or r.imag == 0
                pol.append((acb(r.real.mid()) if real else acb(r.real.mid(), r.imag.mid()), int(m), complex(r)))
                if real:
                    self.real.append(complex(r).real)
        self.real.sort()
        K = max(len(P), q.degree())
        self.extra = K - q.degree()                         # monomials
        self.S = max([1.0] + [abs(z) for _, _, z in pol])
        qa, cols = [acb(c) for c in q.coeffs()], []
        for a, m, _ in pol:
            c = qa
            for _ in range(m):                              # divide by t - a
                d, s = [acb(0)] * (len(c) - 1), acb(0)
                for k in range(len(c) - 1, 0, -1):
                    s = c[k] + a * s
                    d[k - 1] = s.mid()
                c = d
                cols.append(c + [acb(0)] * (K - len(c)))
        for k in range(self.extra):
            cols.append([acb(0)] * k + [x / acb(self.S) ** k for x in qa] + [acb(0)] * (K - k - len(qa)))
        keys = sorted(ent, key=lambda e: (inv[e[0]], inv[e[1]]))
        R = [[acb(0)] * len(keys) for _ in range(K)]
        for z, e in enumerate(keys):
            for m, x in ent[e]:
                R[m][z] = acb(x)
        X = (acb_mat(cols).transpose().mid().inv().mid() * acb_mat(R)).mid()
        X = np.array([[complex(v) for v in r] for r in X.tolist()])
        if not np.isfinite(X).all():
            raise ArithmeticError("partial fractions in double precision")
        self.nb, self.mm = K, np.array([m for _, m, _ in pol], np.int32)
        self.pr, self.pi = np.array([z.real for *_, z in pol]), np.array([z.imag for *_, z in pol])
        self.rp = np.zeros(n + 1, np.int32)
        for e in keys:
            self.rp[inv[e[0]] + 1] += 1
        self.rp = np.cumsum(self.rp).astype(np.int32)
        self.ci = np.array([inv[e[1]] for e in keys], np.int32)
        keep = np.abs(X) > 1e-40 * (np.abs(X).max(axis=0) + 1e-300)
        self.ep = np.concatenate([[0], np.cumsum(keep.sum(axis=0))]).astype(np.int32)
        z_, b_ = np.nonzero(keep.T)
        self.eb, self.er, self.ei = b_.astype(np.int32), X[b_, z_].real.copy(), X[b_, z_].imag.copy()

    def move(self, kind: int, a: complex, b: complex, angle: float, c: float):
        """(the solution matrix at the end of a piece that is 1 at its start, number of steps)"""
        Yr, Yi = np.eye(self.n), np.zeros((self.n, self.n))
        g = np.array([a.real, a.imag, b.real, b.imag, angle])
        steps = compiled.library("_scout", _FLAGS).unica_scout(
            self.n, _ref(self.rp), _ref(self.ci), _ref(self.hi), _ref(self.ep), _ref(self.eb), _ref(self.er), _ref(self.ei),
            self.nb, len(self.mm), _ref(self.pr), _ref(self.pi), _ref(self.mm), self.extra, ctypes.c_double(self.S), kind, _ref(g),
            ctypes.c_double(c), STAGES, _ref(_A), _ref(_B), _ref(_C), _ref(Yr), _ref(Yi))
        if steps < 0:
            raise MemoryError("unica.scout")
        return Yr + 1j * Yi, steps

    def pieces(self, reach, rho: float) -> list:
        """[(sign, point, straight piece, half circle above the point)]; reach: farthest points needed (behind, beyond)."""
        out, poles = [], self.pr + 1j * self.pi
        for sg, end in ((1, reach[1]), (-1, reach[0])):
            at = 0j
            for s in sorted([x for x in self.real if x * sg > 0 and abs(x) <= abs(end) * (1 + 1e-9)], key=abs):
                other = np.abs(poles - s)
                other = other[other > 1e-12 * max(1, abs(s))]
                r = rho * min(other.min() if len(other) else np.inf, abs(s))
                out.append((sg, s, (0, at, complex(s - sg * r), 0.0), (1, complex(s - sg * r), complex(s), -np.pi * sg)))
                at = complex(s + sg * r)
        return out


def _in_threads(calls, jobs: int) -> list:
    with ThreadPoolExecutor(max(1, jobs)) as pool:          # the kernel runs without the interpreter lock
        return [f.result() for f in [pool.submit(c) for c in calls]]


def _conditions(line: _Line, eps: float, amax: int, rho: float, c: float, reach, jobs: int) -> dict:
    """{point: (orthonormal rows on I(0), error of the eigenvalues, steps from the base point, steps of the circle)}"""
    parts = line.pieces(reach, rho)
    moved = iter(_in_threads([lambda x=x: line.move(*x, c) for _, _, a, b in parts for x in (a, b)], jobs))
    out, T, before, way = {}, None, None, 0
    for sg, s, _, _ in parts:
        if sg != before:
            T, before, way = np.eye(line.n, dtype=complex), sg, 0
        (G, k0), (U, k1) = next(moved), next(moved)
        with np.errstate(all="ignore"):
            T = G @ T
        if not (np.isfinite(T).all() and np.isfinite(U).all()):         # lost on the way: undecided, like all points behind it
            T = np.full_like(T, np.nan)
            out[s] = (np.zeros((0, line.n), complex), np.inf, way + k0, k1)
            way += k0 + k1
            continue
        try:
            M = np.linalg.solve(U, U.conj()) if sg > 0 else np.linalg.solve(U.conj(), U)    # counterclockwise loop
            W, error = _local_rows(M, eps, amax)
        except (np.linalg.LinAlgError, ValueError):
            W, error = np.zeros((0, line.n), complex), np.inf
        rows = np.zeros((0, line.n), complex)
        if len(W):
            rows = _orthonormal(W @ T) if np.isfinite(W @ T).all() else rows
            back = np.zeros_like(rows)
            back[:, line.perm] = rows
            rows = back
        out[s] = (rows, error, way + k0, k1)
        with np.errstate(all="ignore"):
            T = U @ T
        way += k0 + k1
    return out


def _orthonormal(R):
    R = R / np.linalg.norm(R, axis=1)[:, None]
    _, s, v = np.linalg.svd(R, full_matrices=False)
    return v[s > 1e-12 * s[0]]


def _local_rows(M, eps: float, amax: int):
    """Rows W with W y = 0 at the approach point: exponents f + a eps with a > 0, or a = 0 and f not integer, and
    logarithms with a = 0, f = 0."""
    n = len(M)
    Mb, D = sl.matrix_balance(M, permute=False)
    cand = [(a / 2, f) for a in range(-2 * amax, 2 * amax + 1) for f in (0, .5, .25, .75, 1 / 3, 2 / 3)]
    mu = np.array([np.exp(2j * np.pi * (f + a * eps)) for a, f in cand])
    bad = np.array([a > 0 or (a == 0 and f != 0) for a, f in cand])
    zero = np.array([a == 0 and f == 0 for a, f in cand])
    unusual = np.array([1e-9 * abs(a) + 1e-3 * (f not in (0, .5)) + 1e-3 * (a != int(a)) for a, f in cand])

    def near(x):
        return int(np.argmin(np.abs(mu - np.conj(x)) + unusual))

    S, Z, k = sl.schur(Mb.conj().T, output="complex", sort=lambda x: bool(bad[near(x)]))
    ev = np.conj(np.diag(S))
    error = max(abs(mu[near(np.conj(e))] - e) for e in ev)
    W = Z[:, :k].conj().T
    S0, Z0, k0 = sl.schur(Mb.conj().T, output="complex", sort=lambda x: bool(zero[near(x)]))
    if k0:
        _, sv, v = np.linalg.svd(S0[:k0, :k0].conj().T - np.eye(k0))
        W = np.vstack([W, v[:_gap(sv, 1e-6, 1e-4)] @ Z0[:, :k0].conj().T])
    return W / np.diag(D)[None, :], float(error)


def _gap(sv, lo: float, hi: float) -> int:
    """Rank from singular values: above hi kept, below lo dropped, between them the widest gap decides."""
    s = np.asarray(sv, float)
    n1, n2 = int((s > hi).sum()), int((s > lo).sum())
    e = np.concatenate([[1.0], np.maximum(s, lo), [lo]])
    return n1 + int(np.argmax([e[k] / e[k + 1] for k in range(n1, n2 + 1)]))


def _distance(A, B) -> float:
    return float(np.linalg.norm(A - A @ B.conj().T @ B, 2)) if len(A) else 0.0


# ------------------------------------------------------------------------------------------- counting and choosing
class _Point:
    """One singular point: rows (n columns) or None (undecided), their error, and the expected cost."""

    def __init__(self, task, rows, error, way, circle):
        self.task, self.rows, self.error, self.way, self.circle = task, rows, error, way, circle
        self.group = (task.line_index, task.target.real > 0)


def _read(line: _Line, tasks, exact, eps: float, amax: int, jobs: int) -> list:
    """The points of one line; exact: {task index: number of conditions or None}."""
    wanted = [t for t in tasks if exact.get(t.index) != 0]
    if not wanted:
        return []
    at = {t.index: min(line.real, key=lambda s: abs(s - t.target.real)) for t in wanted}
    reach = (min([0.0, *at.values()]), max([0.0, *at.values()]))
    runs, found = [], {}
    for k, (rho, c) in enumerate(PASSES):
        runs.append(_conditions(line, eps, amax, rho, c, reach, jobs))
        for t in wanted if k else ():
            if t.index in found:
                continue
            seen = [r[at[t.index]] for r in runs]
            pairs = [(_distance(a[0], b[0]), j) for j, b in enumerate(seen) for a in seen[:j]
                     if len(a[0]) == len(b[0]) and max(a[1], b[1]) < EIGENVALUE and exact.get(t.index) in (None, len(a[0]))]
            if pairs and min(pairs)[0] < AGREE:
                e, j = min(pairs)
                found[t.index] = _Point(t, seen[j][0], e, *seen[0][2:])
        if len(found) == len(wanted) and k:
            break
    return [found.get(t.index) or _Point(t, None, 1.0, *runs[0][at[t.index]][2:]) for t in wanted]


def _free(points, n: int) -> tuple[int, float]:
    """(free real constants, smallest singular value that counts).  A singular value counts if it is larger than ten times
    its first-order change under the errors of the rows."""
    points = [p for p in points if p.rows is not None and len(p.rows)]
    if not points:
        return n, 1.0
    M = np.vstack([np.vstack([p.rows.real, p.rows.imag]) for p in points])
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    e, k = np.zeros(len(s)), 0
    for p in points:
        m = 2 * len(p.rows)
        e += np.linalg.norm(u[k:k + m], axis=0) * max(p.error, 1e-11)
        k += m
    r = int((s > np.maximum(1e-9, 10 * e)).sum())
    return n - r, float(s[r - 1]) if r else 1.0


def _cost(points, n: int) -> float:
    """Steps of the paths (shared by the points of one side) and around the points, and the transport of the rows."""
    far = {}
    for p in points:
        far[p.group] = max(far.get(p.group, 0), p.way)
    return sum(far.values()) + sum(p.circle + p.way * (n if p.rows is None else len(p.rows)) / n for p in points)


def _choose(points, n: int) -> tuple[list, float]:
    """A cheap subset with the same number of free constants: points are dropped one by one, the largest saving first."""
    free, weakest = _free(points, n)
    chosen, refused = list(points), set()
    while True:
        total = _cost(chosen, n)
        left = [p for p in chosen if id(p) not in refused]
        if not left:
            return chosen, _free(chosen, n)[1]
        p = max(left, key=lambda p: total - _cost([x for x in chosen if x is not p], n))
        rest = [x for x in chosen if x is not p]
        k, s = _free(rest, n)
        if k == free and s >= WEAKER * weakest:
            chosen = rest
        else:
            refused.add(id(p))


class Scouted:
    """free: free constants with all points; per_line: after each line; chosen, left_out: PointTask; undecided: labels."""

    def __init__(self, n, points, per_line, seconds, start):
        decided = [p for p in points if p.rows is not None]
        self.n, self.points, self.per_line = n, points, per_line
        self.free, self.weakest_all = _free(decided, n)
        self.undecided = [p for p in points if p.rows is None]
        chosen, self.weakest = _choose(decided, n)
        if self.free > 1:                                   # an undecided point could fix more
            chosen = chosen + self.undecided
        keep = {p.task.index for p in chosen}
        self.chosen = [p.task for p in points if p.task.index in keep]
        self.left_out = [p.task for p in points if p.task.index not in keep]
        self.cost, self.cost_all = _cost(chosen, n), _cost(points, n)
        self.seconds_lines, self.seconds = seconds, time.time() - start

    def record(self) -> dict:
        rows = {p.task.index: None if p.rows is None else len(p.rows) for p in self.points}
        return {"free": self.free, "free_after_line": self.per_line, "chosen": [t.label for t in self.chosen],
                "left_out": [t.label for t in self.left_out], "undecided": [p.task.label for p in self.undecided],
                "conditions": sum(rows[t.index] or 0 for t in self.chosen), "conditions_all": sum(x or 0 for x in rows.values()),
                "smallest_singular_value": [self.weakest, self.weakest_all], "expected_cost": round(self.cost / max(1e-9, self.cost_all), 3),
                "seconds": round(self.seconds, 2)}

    def message(self) -> str:
        r = self.record()
        return (f"scout: {self.free} free constants expected (after each line: {', '.join(map(str, self.per_line.values()))}); "
                f"{len(self.chosen)} of {len(self.points)} points chosen, {r['conditions']} of {r['conditions_all']} conditions, "
                f"expected cost {100 * r['expected_cost']:.0f}%" + (f"; undecided: {', '.join(r['undecided'])}" if self.undecided else "")
                + f"  ({r['seconds']} s)")


def scout(tasks, lines, eps: Fraction, amax: int = 8, exact: dict | None = None, jobs: int = 1) -> Scouted:
    """tasks: PointTask for which `applies` gives None; lines: [(entry, LineDE)]; exact: {index: number of conditions}."""
    start, exact, points, per_line, seconds, frame = time.time(), exact or {}, [], {}, {}, None
    for k in sorted({t.line_index for t in tasks}):
        begin, de = time.time(), lines[k][1]
        if frame is None:                                   # one scale of the integrals for all lines
            frame = rescaling(de)
        here = [t for t in tasks if t.line_index == k]
        points += _read(_Line(rescaled(de, frame) if any(frame) else de), here, exact, float(eps), amax, jobs)
        per_line[here[0].line] = _free([p for p in points if p.rows is not None], de.n)[0]
        seconds[here[0].line] = round(time.time() - begin, 2)
    return Scouted(lines[0][1].n, points, per_line, seconds, start)
