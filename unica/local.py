"""Conditions of a singular point from the local series of the adjoint equation (option `local`).

The rows x of the conditions x . I(p) = 0, p a point near the singular point t_k, are values of solutions of the
adjoint equation y' = -A^T y, because y . I is constant.  With u = t - t_k and exponent classes modulo integers:

  the class nu does not occur in I     <=>  y . I = 0 for all solutions y of the class -nu;
  it occurs without logarithm          <=>  y . I = 0 for the solutions y = N z of that class, N the nilpotent part of
                                            the monodromy (the derivative with respect to log u);
  nu = 0 occurs as a power series      <=>  y . I = 0 for the solutions y that are orthogonal to all analytic solutions,
                                            the constant y . I being the term u^0 log(u)^0 of the product.

So there are exactly as many series to sum as there are conditions, no loop, no projectors, and no rank decision:
which elements vanish is decided modulo a prime of 62 bits (unica.exact), the numbers are balls.  The first orders,
where logarithms and free parameters arise, are computed here order by order, block by block; the higher orders by
unica/_local.c.  The series is summed at p, rho times the distance to the nearest other pole away from t_k, and the rows
are carried to the base point by transport.RowTransporter.

`local_rows` returns None if it does not apply; the loop is computed then."""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass, replace
from fractions import Fraction

import flint
import numpy as np
from flint import acb, acb_mat, arb, fmpq, fmpq_mat, fmpq_poly, fmpz, nmod_mat

from . import compiled
from .conditions import ConditionBlock, resolve
from .de import LineDE, SingularPoint
from .exact import LocalAnalysis
from .kernel import SeriesKernel, _poly_at
from .linalg import extra_precision
from .regularity import _components

__all__ = ["local_rows", "LocalError"]

RATIOS = 0.1, 0.6           # limits for |p - t_k| / distance to the nearest other pole, otherwise rho
EXTRA = 192, 640, 1920      # bits of the first orders beyond the working precision; the next one if digits were lost
ZERO = (0, Fraction(0))


class LocalError(RuntimeError):
    pass


class LostDigits(LocalError):
    """The first orders are not known precisely enough (or not at all: a ball without finite radius)."""


def _known(v, bits: float) -> bool:
    """Whether the number v, a ball, has a relative error below 2^-bits.  False if it is not finite."""
    v = acb(v)
    if not v.is_finite():
        return False
    radius = (v - v.mid()).abs_upper()
    return bool(radius == 0) or bool(radius <= v.mid().abs_lower() * arb(2) ** (-bits))


# --------------------------------------------------------------- first orders: numbers with a residue modulo p
class _Row:
    """A row of numbers, each with its residue: r[j] = 0 means that the number is zero."""
    __slots__ = ("r", "b")

    def __init__(self, r=None, b=None):
        self.r, self.b = r or [], b or []

    def add(self, c, x: "_Row", p: int):
        """self += c x, c = (residue, number)."""
        k = len(x.r)
        if len(self.r) < k:
            self.r += [0] * (k - len(self.r))
            self.b += [0] * (k - len(self.b))
        cr, cb = c
        for j in range(k):
            if x.r[j]:
                self.r[j] = (self.r[j] + cr * x.r[j]) % p
                self.b[j] = self.b[j] + cb * x.b[j]

    def clean(self):
        self.b = [b if r else 0 for r, b in zip(self.r, self.b)]
        return self

    def any(self) -> bool:
        return any(self.r)


def _solve_singular(N, g, levels: int, p: int, d: int):
    """General solution of N u[l] + (l + 1) u[l + 1] = g[l], l < levels: ({(l, a): row}, number of new parameters).  The
    new parameters are appended to the rows."""
    k = len(N)
    size = k * levels
    M = []
    for l in range(levels):
        for a in range(k):
            row = {}
            for c in range(k):
                if N[a][c][0]:
                    row[l * k + c] = N[a][c]
            if l + 1 < levels:
                row[(l + 1) * k + a] = (l + 1, arb(l + 1))
            M.append((row, _Row(list(g[l][a].r), list(g[l][a].b)) if l < len(g) else _Row()))
    pivots, used = {}, 0
    for c in range(size):
        best = max((i for i in range(used, size) if c in M[i][0]), key=lambda i: abs(complex(M[i][0][c][1])), default=None)
        if best is None:
            continue
        M[used], M[best] = M[best], M[used]
        row, rhs = M[used]
        ir, ib = pow(row[c][0], -1, p), 1 / row[c][1]
        row = {j: (v[0] * ir % p, v[1] * ib) for j, v in row.items()}
        new = _Row()
        new.add((ir, ib), rhs, p)
        M[used] = (row, new.clean())
        for i in range(size):
            if i != used and c in M[i][0]:
                f = M[i][0].pop(c)
                minus = (-f[0] % p, -f[1])
                for j, v in row.items():
                    if j != c:
                        o = M[i][0].get(j, (0, 0))
                        x = ((o[0] + minus[0] * v[0]) % p, o[1] + minus[1] * v[1])
                        if x[0]:
                            M[i][0][j] = x
                        else:
                            M[i][0].pop(j, None)
                M[i][1].add(minus, M[used][1], p)
                M[i][1].clean()
        pivots[c] = used
        used += 1
    if any(M[i][1].any() for i in range(used, size)):
        raise LocalError("inconsistent first orders")
    free = [c for c in range(size) if c not in pivots]
    out = {}
    for c in range(size):
        pad = lambda row: _Row(row.r + [0] * (d - len(row.r)) + [0] * len(free), row.b + [0] * (d - len(row.b)) + [0] * len(free))
        if c in pivots:
            row, rhs = M[pivots[c]]
            x = pad(rhs)
            for q, j in enumerate(free):
                if j in row:
                    x.r[d + q], x.b[d + q] = -row[j][0] % p, -row[j][1]
        else:
            x = pad(_Row())
            x.r[d + free.index(c)], x.b[d + free.index(c)] = 1, arb(1)
        out[divmod(c, k)] = x
    return out, len(free)


def _first_orders(n: int, p: int, R, B, blocks, x, count: int):
    """All solutions u^x sum_(M, l) W[M][l] u^M log(u)^l of  u W' = (R + B_1 u + ...) W  for M < count, if x + M is no
    eigenvalue of R for M < 0.  R, B[k]: rows [(j, (residue, number))]; x: (residue, number).
    Returns (W, number of solutions); W[M][l][i] is a _Row over the solutions."""
    W, d, levels = [], 0, 1
    for M in range(count):
        cur = [[_Row() for _ in range(n)] for _ in range(levels)]
        xm = ((x[0] + M) % p, x[1] + M)
        for b in blocks:
            g = []
            for l in range(levels):
                rows = []
                for i in b:
                    y = _Row()
                    for k in range(1, M + 1):
                        if l < len(W[M - k]):
                            for j, c in B[k][i]:
                                if W[M - k][l][j].r:
                                    y.add(c, W[M - k][l][j], p)
                    for j, c in R[i]:
                        if j not in b and cur[l][j].r:
                            y.add(c, cur[l][j], p)
                    rows.append(y.clean())
                g.append(rows)
            N = [[(0, arb(0))] * len(b) for _ in b]
            for a, i in enumerate(b):
                N[a][a] = xm
                for j, c in R[i]:
                    if j in b:
                        q = b.index(j)
                        o = N[a][q]
                        N[a][q] = ((o[0] - c[0]) % p, o[1] - c[1])
            k = len(b)
            singular = nmod_mat(k, k, [y[0] for row in N for y in row], p).rank() < k
            if not singular and not any(y.any() for rows in g for y in rows):
                continue
            if singular:
                sol, new = _solve_singular(N, g, levels + k, p, d)
                d += new
                while levels < max((l + 1 for (l, a), y in sol.items() if y.any()), default=0):
                    cur.append([_Row() for _ in range(n)])
                    levels += 1
                for (l, a), y in sol.items():
                    if l < levels:
                        cur[l][b[a]] = y
                continue
            if k == 1:
                inv = [[(pow(N[0][0][0], -1, p), 1 / N[0][0][1])]]
            else:
                ir = nmod_mat(k, k, [y[0] for row in N for y in row], p).inv().tolist()
                ib = acb_mat([[acb(y[1]) for y in row] for row in N]).inv().tolist()
                inv = [[(int(u), v) for u, v in zip(q, w)] for q, w in zip(ir, ib)]
            for l in range(levels - 1, -1, -1):
                if l + 1 < levels:
                    for a, i in enumerate(b):
                        if cur[l + 1][i].r:
                            g[l][a].add((-(l + 1) % p, arb(-(l + 1))), cur[l + 1][i], p)
                for a, i in enumerate(b):
                    y = _Row()
                    for c in range(k):
                        if inv[a][c][0]:
                            y.add(inv[a][c], g[l][c], p)
                    cur[l][i] = y.clean()
        W.append(cur)
    for Wm in W:
        while len(Wm) < levels:
            Wm.append([_Row() for _ in range(n)])
        for rows in Wm:
            for y in rows:
                y.r += [0] * (d - len(y.r))
                y.b += [0] * (d - len(y.b))
    return W, d


def _mat(rows) -> acb_mat:
    return acb_mat([[acb(x) for x in r] for r in rows])


def _pivot_columns(rows, m: int, p: int) -> list:
    """Indices of the first independent columns of a matrix of residues with m columns."""
    if not rows or not m:
        return []
    X, rank = nmod_mat(len(rows), m, [x for r in rows for x in r], p).rref()
    X, out, c = X.tolist(), [], 0
    for i in range(rank):
        while not int(X[i][c]):
            c += 1
        out.append(c)
    return out


def _null(rows, m: int, p: int):
    """Null space of a matrix (list of _Row with m columns): (residues, numbers), each m rows with one column per solution."""
    rows = [r for r in rows if r.any()]
    if not rows:
        one = [[int(i == j) for j in range(m)] for i in range(m)]
        return one, one
    cols = _pivot_columns([r.r for r in rows], m, p)
    pick = _pivot_columns([list(x) for x in zip(*[[r.r[c] for c in cols] for r in rows])], len(rows), p)
    rest, k = [j for j in range(m) if j not in cols], len(cols)
    outr, outb = [[0] * len(rest) for _ in range(m)], [[0] * len(rest) for _ in range(m)]
    if rest:
        Sr = nmod_mat(k, k, [rows[i].r[c] for i in pick for c in cols], p).solve(
            nmod_mat(k, len(rest), [-rows[i].r[c] % p for i in pick for c in rest], p)).tolist()
        Sb = _mat([[rows[i].b[c] for c in cols] for i in pick]).solve(_mat([[-rows[i].b[c] for c in rest] for i in pick])).tolist()
        for a, c in enumerate(cols):
            outr[c] = [int(x) for x in Sr[a]]
            outb[c] = [y if int(x) else 0 for x, y in zip(Sr[a], Sb[a])]
        for a, c in enumerate(rest):
            outr[c][a] = outb[c][a] = 1
    return outr, outb


def _combine(W, K, p: int):
    """The solutions W K (K = (residues, numbers))."""
    Kr, Kb = K
    m = len(Kr[0]) if Kr else 0
    rows = [_Row(list(a), list(b)) for a, b in zip(Kr, Kb)]
    out = []
    for Wm in W:
        new = []
        for level in Wm:
            cur = []
            for y in level:
                x = _Row([0] * m, [0] * m)
                for j, r in enumerate(y.r):
                    if r:
                        x.add((r, y.b[j]), rows[j], p)
                cur.append(x.clean())
            new.append(cur)
        out.append(new)
    return out


# --------------------------------------------------------------- the equation at the point
def inverted(de: LineDE) -> LineDE:
    """The equation in 1/t (the point t = infinity becomes 0)."""
    N, zero = max(de.q.degree(), de.degP + 2), fmpq(0)
    q = fmpq_poly([0] * (N - de.q.degree()) + list(reversed(de.q.coeffs())))
    lead, k0 = q.leading_coefficient(), N - 2 - de.degP
    P = [[[zero] * de.n for _ in range(de.n)] for _ in range(k0)] + [[[-x / lead if x else zero for x in row] for row in Pk]
                                                                    for Pk in reversed(de.P)]
    return LineDE(n=de.n, q=q / lead, P=P)


def _numbers(an: LocalAnalysis, z, e: int, K: int, residues):
    """The coefficients that _Reduced.at gives modulo p, as balls around the exact numbers at the point z."""
    keys, w = list(an.entries), max(x.degree() for x in an.entries.values()) + 1
    C = fmpq_mat([[*x.coeffs(), *[0] * (w - len(x.coeffs()))] for x in an.entries.values()])
    pw = [acb(1)]
    for _ in range(max(w, an.de.q.degree() + 1)):
        pw.append(pw[-1] * z)
    T = acb_mat([[pw[a - b] * math.comb(a, b) if b <= a else acb(0) for b in range(K)] for a in range(w)])
    qc = an.de.q.coeffs()
    g = [sum((acb(qc[a]) * pw[a - b] * math.comb(a, b) for a in range(b, len(qc))), acb(0)) for b in range(e, min(e + K, len(qc)))]
    g += [acb(0)] * (K - len(g))
    gi = [1 / g[0]]
    for k in range(1, K):
        gi.append(-sum((g[j] * gi[k - j] for j in range(1, k + 1)), acb(0)) * gi[0])
    G = acb_mat([[gi[b - a] if b >= a else acb(0) for b in range(K)] for a in range(K)])
    M = (acb_mat(C) * (T * G)).tolist()
    return keys, [[(int(r), x) if r else None for r, x in zip(rr, row)] for rr, row in zip(residues, M)]


def _taylor_frame(frame: dict, z, r: int, p: int, K: int) -> dict:
    """{(i, j): [(residue, number)] } of the first K Taylor coefficients of polynomials at the point."""
    out = {}
    for key, f in frame.items():
        c, row = f.coeffs(), []
        for b in range(min(K, len(c))):
            v = sum(int(x.p) * pow(int(x.q), -1, p) * math.comb(a, b) * pow(r, a - b, p) for a, x in enumerate(c) if a >= b and x) % p
            row.append((v, sum((acb(x) * z ** (a - b) * math.comb(a, b) for a, x in enumerate(c) if a >= b and x), acb(0)) if v else 0))
        out[key] = row
    return out


@dataclass
class _Center:
    """What is known at one singular point: the analysis (of the equation in the frame that has an integer shear), the
    point in it, its data modulo p, and the adjoint kernel."""
    an: LocalAnalysis
    structure: object
    index: int                              # the pole in kernel.poles
    kernel: SeriesKernel
    point: SingularPoint                    # this root; structure.data is shared by the conjugate roots


def _center(context, task, settings) -> _Center | None:
    cache = context.__dict__.setdefault("local_centers", {})
    key = str(task.target)
    if key not in cache:
        cache[key] = None
        de, tr = context.transporter.de, context.transporter
        window = (settings.eps, settings.amax, settings.dmax, settings.adenom)
        inf = task.target == "inf"
        if inf:
            de = inverted(de)
            if de.q[0] != 0:
                return None
            v = next(k for k, c in enumerate(de.q.coeffs()) if c != 0)
            point, labels = SingularPoint(0j, Fraction(0), fmpq_poly([0, 1]), v), None
            # the classes at the second eps come from the equation in t, which knows its form there
            labels, why = LocalAnalysis(tr.de, *window)._classes_at("inf", "inf")
            if why:
                return None                                        # undecided: the loop is computed
            an = LocalAnalysis(de, *window, labels={str(point.factor): labels} if labels else None)
        else:
            if not hasattr(context, "local_analysis"):
                context.local_analysis = LocalAnalysis(de, *window)
            an, point = context.local_analysis, min(de.singular_points(), key=lambda q: abs(q.value - task.target))
        x = an.at(point)
        if x.decided and x.data is not None:
            sub = x.data.analysis
            if sub.de is tr.de and context.rows is not None:
                kernel = context.rows.kernel
            else:
                kernel = SeriesKernel(sub.de, tr.prec + 10, dual_of=SeriesKernel(sub.de, tr.prec + 10))
            index = min(range(len(kernel.poles)), key=lambda i: abs(kernel.poles[i].sd - point.value), default=None)
            if index is not None and abs(kernel.poles[index].sd - point.value) <= 1e-12 * max(1, abs(point.value)):
                cache[key] = _Center(sub, x, index, kernel, point)
    return cache[key]


# --------------------------------------------------------------- the wanted solutions
class _Solutions:
    """First orders of the adjoint solutions that are the conditions of one class of exponents."""

    def __init__(self, c: _Center, prec: int):
        self.c, d = c, c.structure.data
        an, self.p, self.s, n = c.an, d.red.p, d.s, c.an.n
        self.top = max((max(v) - min(v) for v in d.ints.values()), default=0)
        K = d.e + int(self.s.max()) + max(self.top, d.reach) + 2
        with extra_precision(prec):
            z = _exact(c.point)
            keys, A = _numbers(an, z, d.e, K, d.red.at(d.r, d.e, K))
            self.R, self.B = [[] for _ in range(n)], [None] + [[[] for _ in range(n)] for _ in range(max(self.top, d.reach) + 1)]
            diag = {}
            for (i, j), row in zip(keys, A):
                k0 = d.e - 1 - int(self.s[i]) + int(self.s[j])
                for k in range(len(self.B)):
                    if 0 <= k0 + k < K and row[k0 + k]:
                        if k:
                            self.B[k][i].append((j, row[k0 + k]))
                        elif i == j:
                            diag[i] = row[k0]
                        else:
                            self.R[i].append((j, row[k0]))
            for i in range(n):
                r, x = diag.get(i, (0, acb(0)))
                r = (r + int(self.s[i])) % self.p
                if r:
                    self.R[i].append((i, (r, x + int(self.s[i]))))
            minus = lambda v: (-v[0] % self.p, -v[1])
            self.Rt, self.Bt = [[] for _ in range(n)], [None] + [[[] for _ in range(n)] for _ in self.B[1:]]
            for new, old in zip([self.Rt, *self.Bt[1:]], [self.R, *self.B[1:]]):
                for i, row in enumerate(old):
                    for j, v in row:
                        new[j].append((i, minus(v)))
        self.blocks = _components(n, [[j for j, _ in row] for row in self.R])
        self.blocks_t = self.blocks[::-1]
        self.found = {}

    def _exponent(self, a, f, b, sign):
        """sign (f + a eps + b) as an exact number, and as (residue, number)."""
        x = sign * (Fraction(f) + Fraction(a) * self.c.structure.data.eps + b)
        return x, (x.numerator * pow(x.denominator, -1, self.p) % self.p, arb(fmpq(x.numerator, x.denominator)))

    def rows(self, cls, kind: str, prec: int):
        """(first orders of the solutions, exponent x) for the class cls = (a, f); kind: "forbid", "nolog", "power"."""
        if (cls, kind) in self.found:
            return self.found[cls, kind]
        c, p, n = self.c, self.p, self.c.an.n
        st, ints = c.structure, c.structure.data.ints[cls]
        lo, hi, mult = min(ints), max(ints), st.classes[cls]
        want = {"forbid": mult, "nolog": mult - st.nolog[cls], "power": mult - st.analytic}[kind]
        if kind == "power" and st.analytic == st.nolog[cls]:
            kind = "nolog"
        with extra_precision(prec):
            x, pair = self._exponent(*cls, hi, -1)
            if (cls, "all") not in self.found:
                W, d = _first_orders(n, p, self.Rt, self.Bt, self.blocks_t, pair, hi - lo + 1)
                if d != mult:
                    raise LocalError(f"{d} solutions of a class with multiplicity {mult}")
                self.found[cls, "all"] = W, x
            W = self.found[cls, "all"][0]
            if kind == "nolog":                                # N W: the derivative with respect to the logarithm
                out = []
                for Wm in W:
                    lev = []
                    for l, rows in enumerate(Wm[1:], start=1):
                        lev.append([_Row([l * r % p for r in y.r], [l * b for b in y.b]) for y in rows])
                    out.append(lev or [[_Row([0] * mult, [0] * mult) for _ in range(n)]])
                cols = _pivot_columns([y.r for Wm in out for rows in Wm for y in rows if y.any()], mult, p)
                W = [[[_Row([y.r[c] for c in cols], [y.b[c] for c in cols]) for y in rows] for rows in Wm] for Wm in out]
            elif kind == "power":
                W = _combine(W, self._orthogonal(W, lo, hi, mult), p)
            got = len(W[0][0][0].r)
            if got != want:
                raise LocalError(f"{got} rows instead of {want}")
            while len(W[0]) > 1 and not any(y.any() for Wm in W for y in Wm[-1]):
                W = [Wm[:-1] for Wm in W]
        self.found[cls, kind] = W, x
        return W, x

    def _orthogonal(self, Y, lo: int, hi: int, mult: int):
        """Combinations of the adjoint solutions Y of the class (0, 0) that are orthogonal to all analytic solutions."""
        p, n, d = self.p, self.c.an.n, self.c.structure.data
        _, pair = self._exponent(0, 0, lo, 1)
        top = max(hi, d.reach + lo - 1)
        W, m = _first_orders(n, p, self.R, self.B, self.blocks, pair, top - lo + 1)
        if m != mult:
            raise LocalError(f"{m} solutions of a class with multiplicity {mult}")
        rows = [y for Wm in W for lev in Wm[1:] for y in lev]          # no logarithm
        low = lo - int(self.s.max())
        if d.frame is None:                                            # no pole: W_i(b) = 0 for b < s_i
            rows += [W[b - lo][0][i] for i in range(n) for b in range(lo, min(top + 1, int(self.s[i])))]
        else:                                                          # I = G(u) u^(-s) W
            z = _exact(self.c.point)
            G = _taylor_frame(d.frame, z, d.r, p, -low + 1)
            for i in range(n):
                for order in range(low, 0):
                    y = _Row([0] * m, [0] * m)
                    for (a, j), g in G.items():
                        if a == i:
                            for k, c in enumerate(g):
                                b = order - k + int(self.s[j])
                                if c[0] and lo <= b <= top:
                                    y.add(c, W[b - lo][0][j], p)
                    rows.append(y.clean())
        K = _null(rows, m, p)
        g = _combine([Wm[:1] for Wm in W[:hi - lo + 1]], K, p)
        k = len(K[0][0]) if K[0] else 0
        if k != self.c.structure.analytic:
            raise LocalError(f"{k} analytic solutions instead of {self.c.structure.analytic}")
        # Y has the orders -hi ... -lo, g the orders lo ... hi; rows of S: analytic solutions, columns: Y
        S = [_Row([0] * mult, [0] * mult) for _ in range(k)]
        for M, Ym in enumerate(Y):
            for i, y in enumerate(Ym[0]):
                if y.any():
                    for a, (r, b) in enumerate(zip(g[hi - M - lo][0][i].r, g[hi - M - lo][0][i].b)):
                        if r:
                            S[a].add((r, b), y, p)
        return _null([x.clean() for x in S], mult, p)


def _exact(point) -> acb:
    """The position of the point at the present precision."""
    if point.exact is not None:
        return acb(fmpq(point.exact.numerator, point.exact.denominator))
    return point.center()


# --------------------------------------------------------------- the long series
class _Job(ctypes.Structure):
    _fields_ = [(x, ctypes.c_int) for x in "n m nl L kmax m0 ns np nb cplx force".split()] + [("prec", ctypes.c_double)] + [
        (x, ctypes.c_void_p) for x in "s zp zl zr zi up pole S ir ii mr mi cr ci hr hi op oq ok vr vi wp wj wd ar ai bp bi bn bd tp tr ti "
        "y0r y0i or oi big order ops".split()]


def _words(vals, L: int) -> np.ndarray:
    """The midpoints of real numbers in the format of _local.c: sign, exponent, L limbs."""
    out, zero = bytearray(), (2).to_bytes(8, "little") + bytes(8 * L + 8)
    for v in vals:
        v = arb(v)
        if not v.is_finite():                                  # never as zero: v != 0 is False for such a ball
            raise LostDigits("a number of the local series is not finite")
        m, e = v.mid().man_exp()
        m, e = int(m), int(e)
        if not m:
            out += zero
            continue
        a = abs(m)
        x = -((-(a.bit_length() + e)) // 64)
        sh = e - 64 * (x - L)
        a = a << sh if sh >= 0 else a >> -sh
        out += (1 if m < 0 else 0).to_bytes(8, "little") + x.to_bytes(8, "little", signed=True) + a.to_bytes(8 * L, "little")
    return np.frombuffer(bytes(out) or zero, dtype=np.uint64)


def _numbers_from(raw: np.ndarray, L: int) -> list:
    out, b, w = [], raw.tobytes(), 8 * (L + 2)
    for a in range(0, len(b), w):
        s = int.from_bytes(b[a:a + 8], "little")
        if s & 2:
            out.append(arb(0))
            continue
        e = int.from_bytes(b[a + 8:a + 16], "little", signed=True)
        m = int.from_bytes(b[a + 16:a + w], "little")
        out.append(arb((fmpz(-m if s else m), fmpz(64 * (e - L)))))
    return out


class _Series:
    """The recurrence of _local.c at one point for one step h = p - t_k."""

    def __init__(self, sol: _Solutions, h: acb, prec: int):
        self.sol, self.h, self.prec, self.keep = sol, h, prec, []
        kernel, c0, s = sol.c.kernel, sol.c.index, sol.s
        poles, n = kernel.poles, sol.c.an.n
        self.real = bool(h.imag == 0) and poles[c0].real
        others = [i for i in range(len(poles)) if i != c0]
        self.complex = not self.real or any(not poles[i].real for i in others)
        center = poles[c0].s
        states, self.outs = [], [[] for _ in range(n)]          # state: (pole or -1, state above, {row: coefficient}, largest s it feeds)
        for q, i in enumerate(others):
            P = poles[i]
            if P.skeleton:
                col, row = P.skeleton
                states.append((q, -1, row, max(int(s[k]) for k in col)))
                for k, v in col.items():
                    self.outs[k].append((len(states) - 1, v))
            else:
                self._chain(states, P.levels, q, s)
        self._chain(states, kernel.poly, -1, s)
        self.states, self.inverse = states, [1 / (center - poles[i].s) for i in others]
        self.center = center
        # the pole at the point itself: entry (i, j) of its level m belongs to the order M - wd, wd = s_j - s_i - m + 1
        self.own, self.inner = [[] for _ in range(n)], {}
        where = {i: b for b, x in enumerate(sol.blocks_t) for i in x}
        for m, lev in enumerate(poles[c0].levels, start=1):
            for (i, j), v in lev.items():
                wd = int(s[j]) - int(s[i]) - m + 1
                if wd < 0:
                    raise LocalError("the shear does not remove the pole")
                v = (v * h ** (1 - m)).mid()
                if wd == 0 and where[i] == where[j]:
                    self.inner[i, j] = v
                else:
                    self.own[i].append((j, wd, v))

    def _chain(self, states, levels, q, s):
        above = {}
        for m in range(len(levels), 0, -1):
            rows = {}
            for (i, j), v in levels[m - 1].items():
                rows.setdefault(i, {})[j] = v
            for i in sorted(set(rows) | set(above)):
                states.append((q, above.get(i, -1), rows.get(i, {}), int(s[i])))
                above[i] = len(states) - 1
        for i, k in above.items():
            self.outs[i].append((k, None))

    def _ref(self, a, t=np.int32):
        a = np.ascontiguousarray(a, dtype=t) if t else a
        a = a if a.size else np.zeros(1, a.dtype)
        self.keep.append(a)
        return a.ctypes.data

    def run(self, W, x: Fraction, ratio: float, limbs: int):
        """Values at p of the solutions with the first orders W and the exponent x: (rows, estimated relative errors)."""
        lib = compiled.library("_local")
        if lib is None:
            raise LocalError("no compiler")
        sol, s, n, h, L = self.sol, self.sol.s, self.sol.c.an.n, self.h, limbs
        m0, nl, m = len(W), len(W[0]), len(W[0][0][0].r)
        kmax = int(1.3 * self.prec / -math.log2(ratio)) + 3 * int(s.max()) + m0 + 80
        J = _Job(n=n, m=m, nl=nl, L=L, kmax=kmax, m0=m0, ns=len(self.states), np=len(self.inverse), nb=len(sol.blocks_t),
                 cplx=int(self.complex), force=int(self.real), prec=float(self.prec))

        def put(name, vals):
            vals = [acb(v) for v in vals]
            setattr(J, name + ("r" if name != "y0" else "r"), self._ref(_words([v.real for v in vals], L), None))
            setattr(J, name + "i", self._ref(_words([v.imag for v in vals], L), None))
        J.s = self._ref(s)
        J.zp = self._ref(np.cumsum([0] + [len(q[2]) for q in self.states]))
        J.zl = self._ref([j for q in self.states for j in q[2]])
        put("z", [v for q in self.states for v in q[2].values()])
        J.up, J.pole, J.S = self._ref([q[1] for q in self.states]), self._ref([q[0] for q in self.states]), self._ref([q[3] for q in self.states])
        put("i", self.inverse)
        put("m", [-h])
        put("c", [self.center])
        put("h", [h])
        J.op = self._ref(np.cumsum([0] + [len(o) for o in self.outs]))
        J.oq = self._ref([q for o in self.outs for q, _ in o])
        J.ok = self._ref([int(v is not None) for o in self.outs for _, v in o])
        put("v", [0 if v is None else v for o in self.outs for _, v in o])
        J.wp = self._ref(np.cumsum([0] + [len(o) for o in self.own]))
        J.wj, J.wd = self._ref([j for o in self.own for j, _, _ in o]), self._ref([d for o in self.own for _, d, _ in o])
        put("a", [v for o in self.own for _, _, v in o])
        blocks, exact = sol.blocks_t, sol.c.structure.data.diagonal
        J.bp, J.bi = self._ref(np.cumsum([0] + [len(b) for b in blocks])), self._ref([i for b in blocks for i in b])
        num, den, offs, inv = [], [], [], []
        X = arb(fmpq(x.numerator, x.denominator))
        for b in blocks:
            offs.append(len(inv))
            if len(b) == 1:
                v = x + exact[b[0]]                               # x + M - (-R)_ii
                num.append(v.numerator)
                den.append(v.denominator)
                continue
            num.append(0)
            den.append(1)
            for M in range(m0, kmax):
                N = acb_mat([[(X + M + int(s[i]) if i == j else acb(0)) - self.inner.get((i, j), 0) for j in b] for i in b])
                new = [v for row in N.inv().tolist() for v in row]
                size = max((v.mid().abs_upper() for v in new), key=float, default=arb(0))
                if not all(v.is_finite() and (v - v.mid()).abs_upper() <= size * arb(2) ** (-self.prec) for v in new):
                    raise LostDigits("an inverse of the recurrence lost its digits")
                inv += new
        J.bn, J.bd, J.tp = self._ref(num, np.int64), self._ref(den, np.int64), self._ref(offs)
        put("t", inv)
        pw = [acb(1)]
        for _ in range(m0 + int(s.max())):
            pw.append(pw[-1] * h)
        first = [acb(v) * pw[M + int(s[i])] if r else 0 for M, Wm in enumerate(W) for lev in Wm for i, y in enumerate(lev) for r, v in zip(y.r, y.b)]
        if not all(isinstance(v, int) or _known(v, self.prec + 20) for v in first):
            raise LostDigits("the first orders lost their digits")
        put("y0", first)
        outr, outi = np.zeros((n, m, L + 2), np.uint64), np.zeros((n, m, L + 2), np.uint64)
        big, order, ops = np.zeros((n, m)), np.zeros(m, np.int32), np.zeros(m, np.int64)
        for name, v in (("or", outr), ("oi", outi), ("big", big), ("order", order), ("ops", ops)):
            setattr(J, name, self._ref(v, None))
        code = lib.unica_local(ctypes.byref(J), compiled.threads())
        self.keep.clear()
        if code < 0:
            raise LocalError("the local series does not converge")
        re, im = _numbers_from(outr, L), _numbers_from(outi, L)
        Y = [[acb(re[i * m + j], im[i * m + j]) for i in range(n)] for j in range(m)]
        err = []
        for j, row in enumerate(Y):
            size = max(float(abs(v).log()) / math.log(2) if v != 0 else -math.inf for v in row)
            top = max(big[:, j].max(), size)
            err.append(2.0 ** min(0.0, max(top - 64 * (L - 1) + 8, top - self.prec) - size) if size > -math.inf else 1.0)
        return Y, max(err, default=0.0), int(order.max(initial=0))


# --------------------------------------------------------------- one point
def _approach(center: complex, distance: float, path: list) -> list:
    """The path 0 -> p with its end moved along the direction p - t_k to the given distance from t_k."""
    p, before = complex(path[-1]), complex(path[-2]) if len(path) > 1 else None
    u = (p - center) / abs(p - center)
    new = center + distance * u
    if abs(new - center) <= abs(p - center):
        return [*path, new] if new != p else list(path)
    v = p - before if before is not None else 0
    if v and abs(((new - p) / v).imag) < 1e-12 and 0 <= ((p - new) / v).real < 0.95:
        return [*path[:-1], new]                              # on the last segment
    return list(path)


def _values(c, sol, tr, p, ratio, parts, bits, extra, settings, inf):
    """({(class, kind): rows at p}, estimated relative error, orders)."""
    values, worst, orders = {}, 0.0, 0
    with extra_precision(bits + extra):
        z = _exact(c.point)
        h = ((1 / acb(p) if inf else acb(p)) - z).mid()
        if c.point.is_real and p.imag == 0:
            h = acb(h.real)
        series = _Series(sol, h, bits)
        for cls, kind in dict.fromkeys(x for todo in parts for x in todo):
            W, x = sol.rows(cls, kind, bits + extra)
            for limbs in (-(-(bits + 72) // 64), -(-(bits + 72) // 64) + 2, -(-(bits + 72) // 64) + 6):
                Y, err, k = series.run(W, x, ratio, limbs)
                if err < 10.0 ** (-settings.dps - 3):
                    break
            else:
                raise LocalError(f"local series: relative error {err:.1e}")
            values[cls, kind], worst, orders = Y, max(worst, err), max(orders, k)
        gauge = c.structure.data.gauge
        if gauge is not None:                                  # y . J = (y T) . I
            T = [[acb(0)] * tr.n for _ in range(tr.n)]
            for (i, j), f in gauge.items():
                T[i][j] = _poly_at(f.num, acb(p)).mid() / _poly_at(f.den, acb(p)).mid()
            T = acb_mat(T)
            values = {k: (acb_mat(Y) * T).tolist() if Y else Y for k, Y in values.items()}
    return values, worst, orders


def local_rows(task, context, route, settings):
    """(condition blocks on I(p), path from the base point to p, record entries), or None."""
    if task.factors or context.rows is None or compiled.library("_local") is None:
        return None
    c = _center(context, task, settings)
    if c is None:
        return None
    ranks = c.structure.ranks(task.conditions)
    tr, inf = context.transporter, task.target == "inf"
    sing = c.kernel.poles
    here = sing[c.index].sd
    near = min(max(float(settings.rho), RATIOS[0]), RATIOS[1])
    radius = min([abs(q.sd - here) for i, q in enumerate(sing) if i != c.index], default=math.inf)
    if inf:
        p = complex(route.path[-1])
        new = max(1 / near / radius if radius < math.inf else 0, abs(p))
        path = [*route.path] if new <= abs(p) else [*route.path, p / abs(p) * new]
    else:
        radius = min(radius, 4 * (1 + abs(here)))
        path = _approach(here, near * radius, list(route.path))
    p, bits, classes = complex(path[-1]), tr.prec + 40, c.structure.classes
    parts = []                                                 # per condition: [(class, kind)]
    for cond in map(resolve, task.conditions):
        todo = []
        for cls in sorted(classes, key=lambda v: (v[1], v[0])):
            if cond.forbid(*cls):
                todo.append((cls, "forbid"))
            elif cls == ZERO and cond.nopole and cond.nolog(*cls):
                if classes[cls] > c.structure.analytic:
                    todo.append((cls, "power"))
            elif cond.nolog(*cls) and classes[cls] > c.structure.nolog[cls]:
                todo.append((cls, "nolog"))
        parts.append(todo)
    ratio = abs((1 / p if inf else p) - complex(_exact(c.point))) / radius if radius < math.inf else 0.25
    if ratio > 0.8:
        return None
    store, key = context.__dict__.setdefault("local_solutions", {}), str(task.target)
    for extra in EXTRA:
        if key in store and store[key][0] > extra:
            continue                                           # this precision is known to be too low
        if key not in store or store[key][0] < extra:
            store[key] = extra, _Solutions(c, bits + extra)
        try:
            values, worst, orders = _values(c, store[key][1], tr, p, ratio, parts, bits, extra, settings, inf)
            break
        except (LostDigits, ZeroDivisionError):                # ZeroDivisionError: a matrix that flint cannot invert
            if extra == EXTRA[-1]:
                raise
    blocks, names = [], []
    for cond, todo, rank in zip(map(resolve, task.conditions), parts, ranks):
        names.append(cond.name)
        name = cond.name if names.count(cond.name) == 1 else f"{cond.name}#{names.count(cond.name)}"
        rows = [y for x in todo for y in values[x]]
        if len(rows) != rank:
            raise LocalError(f"{len(rows)} rows instead of {rank}")
        info = {"point": task.index, "line": task.line, "t": task.t, "meaning": cond.meaning}
        if cond.nopole:
            info["pole_order"] = c.structure.pole_order
        blocks.append(ConditionBlock(f"{task.label}:{name}", cond.name, rank, acb_mat(rows) if rows else acb_mat(0, tr.n), info))
    return blocks, path, {"classes": c.structure.table(), "error": worst, "orders": orders}
