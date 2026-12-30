"""Which points are computed first, and when enough of them have been computed (option `adaptive`).

The conditions of a family are usually much more than needed.  With adaptive = k > 0

  - points where every solution is analytic cost nothing and are always recorded;
  - the others are ordered by (expected number of conditions) / (expected cost).  Both are estimates in double
    precision from the equation alone: the exponents of the residue matrix (rank of the coefficients at a
    higher pole), and the number of new series steps on the path and around the point;
  - after every point the number of free constants is determined.  The run stops when k points in a row have
    added nothing, but not while there are more free constants than known values in the specification (if it has any).

The order and the estimates influence the cost only.  A later point could still give a
new condition.  The result says which points were not computed, and the first pass decides for all
passes, so that they hold the same conditions."""
from __future__ import annotations

import math

import numpy as np
from flint import acb_mat

from .points import LineContext, _is_at, _obstacles, _route
from .conditions import ConditionBlock
from .solve import free_constants
from .speed import options
from .transport import _key, precision

__all__ = ["order_points", "Monitor"]

LOOP_STEPS = 10             # cost of a loop with census, in steps of a path


def _matrix(lev: dict, n: int) -> np.ndarray:
    A = np.zeros((n, n), dtype=complex)
    for (i, l), v in lev.items():
        A[i, l] = complex(v)
    return A


def expected_conditions(kernel, target, eps: float) -> float:
    """Rough number of conditions at a singular point (complex number or "inf")."""
    n = kernel.n
    if target == "inf":
        if kernel.poly:
            return n / 4
        levels = [-sum((_matrix(p.levels[0], n) for p in kernel.poles), np.zeros((n, n), dtype=complex))]
    else:
        pole = min(kernel.poles, key=lambda p: abs(p.sd - target), default=None)
        if pole is None or pole.apparent:
            return 0.0
        levels = [_matrix(lev, n) for lev in pole.levels]
    if len(levels) > 1 or not all(np.isfinite(A).all() for A in levels):
        return sum(np.linalg.matrix_rank(A) for A in levels if np.isfinite(A).all()) / 2
    count = 0
    for z in np.linalg.eigvals(levels[0]):
        for a in sorted((k / 2 for k in range(-16, 17)), key=abs):
            f = (z - a * eps).real
            if abs(2 * f - round(2 * f)) < 1e-5 and abs(z.imag) < 1e-5:
                count += a > 0 or a == 0 and (round(2 * f) % 2 == 1 or round(2 * f) < 0)
                break
    return float(count)


def order_points(items, lines, eps, structures=None) -> tuple[list, list]:
    """The (task, settings) of one pass as (points without cost, other points in the order of computation).
    structures: {index of the point: exact local structure or None}; its number of conditions replaces the estimate."""
    structures = structures or {}
    free, rest, contexts = [], [], {}
    for task, s in items:
        with precision(s.dps):
            if task.line_index not in contexts:
                contexts[task.line_index] = LineContext(lines[task.line_index][1], s.dps)
            c = contexts[task.line_index]
            if options.apparent and task.target != "inf" and not task.factors and _is_at(task.target, c.transporter.apparent):
                free.append((task, s))
                continue
            x = structures.get(task.index)
            x = x.ranks(task.conditions) if x is not None else None
            expected = expected_conditions(c.transporter.kernel, task.target, float(eps)) if x is None else sum(x)
            try:
                steps = {(task.line_index, _key(a), _key(h))
                         for a, h in c.transporter._all_steps(_route(task, _obstacles(task, c), float(s.rho)).path)}
            except ValueError:                              # reported when the point is computed
                steps = set()
            rest.append([task, s, expected + 0.1, steps, float(c.transporter.n)])
    known, out = set(), []
    while rest:
        k = max(range(len(rest)), key=lambda i: rest[i][2] / (LOOP_STEPS + len(rest[i][3] - known)))
        task, s, _, steps, _ = rest.pop(k)
        known |= steps
        out.append((task, s))
    return free, out


class Monitor:
    """Follows the number of free constants."""

    def __init__(self, n: int, dps: int, real: bool, patience: int, wanted: int, known=None):
        self.n, self.dps, self.real, self.patience, self.wanted = n, dps, real, patience, wanted
        self.blocks, self.free, self.useless = [], n, 0
        self.history, self.known, self.clear = [], known, True           # known: indices of known masters (option enough) or None

    def add(self, result) -> bool:
        """Take the conditions of one more point; True: enough."""
        self.blocks += result.blocks
        free = self.free
        if self.known is not None and sum(b.rank for b in self.blocks) + max(1, len(self.known)) < self.n:
            return False                                    # cannot be enough yet
        if any(b.rank for b in result.blocks):
            free, clear = free_constants(self.blocks, self.n, self.dps, real=self.real)
            self.clear = clear
            if not clear:                                   # a doubtful rank is no reason to stop
                self.useless = -1
        self.useless = self.useless + 1 if free >= self.free else 0
        self.free = free
        self.history.append((result.record["line"], result.record["t"], free))
        if self.known is not None and clear_enough(self):
            return True
        return self.patience > 0 and self.useless >= self.patience and self.free <= self.wanted

    def note(self, left: int) -> str:
        if self.known is not None:
            return (f"option enough: {left} points were not computed; {self.free} free constants are left, "
                    + ("and the known values fix them" if self.known else "and there must be one") + ", so that a further "
                    "condition cannot change the values")
        return (f"adaptive choice of points: stopped at {self.free} free constants after {self.useless} further points "
                f"without a new condition; {left} points were not computed")


def clear_enough(m: Monitor) -> bool:
    """No further condition can change the values: one free constant is left (the integrals are a solution of all
    conditions, so there cannot be fewer), or the known masters fix all others."""
    if m.free == 1 and m.clear:
        return True
    if not m.known or m.free > len(m.known):
        return False
    E = acb_mat([[int(j == i) for j in range(m.n)] for i in sorted(m.known)])
    free, clear = free_constants(m.blocks + [ConditionBlock("known", "known", len(m.known), E, {})], m.n, m.dps, real=m.real)
    return clear and free == 0
