"""Analytic continuation of the fundamental matrix of dY/dt = P(t)/q(t) Y along polygonal paths.

Taylor method (unica.kernel) at working precision.  One step covers the segment [c - h, c + h]:
from the series S at the midpoint c with S(c) = 1 the propagator is

    T(c + h <- c - h) = S(c + h) S(c - h)^(-1),

which needs half as many series as steps from end to end.  |h| <= step_ratio * R(c), where R(c) is
the distance from c to the nearest singular point of the solutions.  Roots of q where all
solutions are analytic (apparent singularities, decided by the exact test
unica.kernel.is_apparent) do not limit the step; only the rounding errors grow when a step
passes close to them, and the kernel adds the bits this costs.

The path given by the caller fixes the homotopy class only.  `fundamental` first deforms it to a
cheaper one (`simplify`): a vertex is dropped or moved only if no singular point of the
solutions lies in, or close to, the triangles swept.  Propagators of single steps are cached
with their exact end points, so that paths which share their beginning share the work.

Loops: `loop(center, start, nmoments)` gives the loop matrix and the Laurent moments from the same
series; the moments are integrals of the Taylor polynomials, no extra steps are needed.  Rows can
be divided by powers of linear factors (normalised masters, unica.normalisation).  For a real
centre and start only half of the loop is computed, the rest follows from complex conjugation.

Error estimate.  `propagate` and `loop` return, besides the matrices, an estimate of the absolute
error of every entry: the truncation and rounding errors of all steps, propagated through the
other steps to first order (random signs, three samples, times three).  This is an estimate,
NOT a bound: it assumes that the last computed Taylor terms are representative of the rest, that
errors are independent, and that the code is right.  `det_error` is an independent check: it compares
det T with exp(int tr A), which is known in closed form; it does not see errors that leave the
determinant unchanged.  The final test remains the second run with other digits and radii (unica.run).
"""
from __future__ import annotations

import cmath
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import os
import pickle
import socket
import time
from functools import lru_cache
from pathlib import Path

import flint
import numpy as np
from flint import acb, acb_mat

from .de import LineDE
from .kernel import KernelError, SeriesKernel
from .linalg import extra_precision, identity, to_numpy
from .speed import options

__all__ = ["Transporter", "RowTransporter", "Propagator", "Loop", "precision", "STEP_RATIO"]

STEP_RATIO = 0.375          # |h| / R(c); minimises (Taylor order)/(step length)
ROW_STEP_RATIO = 0.4        # the same for the transport of rows, whose steps start at the expansion point
ROW_COST = 2.0              # measured cost of one operation on rows (more digits, more terms) against one of `propagate`
ROW_BITS = 64               # extra bits for rows: their entries are of very different size
APPARENT_RATIO = 1.6        # largest |h| / |c - s| for an apparent singularity s
APPARENT_END = 0.15         # no step ends closer than this * |h| to an apparent singularity
MIN_SEPARATION = 1e-9       # positions and vertices are doubles: closer singular points are refused
EXTRA = 160                 # extra bits for products and inverses of propagators
TUNED_EXTRA = 64            # the same with the option `tuned`
STEP_ORDERS = 60            # work of a step besides the series (products, inverse, start), in orders of the series
MAX_STEP_RATIO = 0.5        # larger steps lose digits to the cancellation between the terms
MIN_ELLIPSE = 1.6           # smallest Bernstein ellipse for the quadrature of row factors
_SAMPLES = 3


def _extra() -> int:
    return TUNED_EXTRA if options.tuned else EXTRA


@lru_cache(maxsize=None)
def _step_ratio(bits: int, one_sided: bool) -> float:
    """The ratio r = |h| / R(c) with the least work on a path towards or away from a singular point: a step takes
    bits / log2(1/r) orders and a fixed amount, and changes the distance by the factor (1 + r) / (1 - r), or 1 - r if
    it starts at the expansion point."""
    def work(r):
        fixed = 20 if one_sided else STEP_ORDERS
        return (bits / math.log2(1 / r) + fixed) / (-math.log(1 - r) + (0 if one_sided else math.log(1 + r)))
    return min((k / 100 for k in range(30, int(100 * MAX_STEP_RATIO) + 1)), key=work)


@contextmanager
def precision(dps: int):
    """Set the flint working precision to dps decimal digits plus guard bits."""
    old = flint.ctx.prec
    flint.ctx.prec = int(dps * 3.3219280948873626) + 32
    try:
        yield flint.ctx.prec
    finally:
        flint.ctx.prec = old


def _acb(z) -> acb:
    if isinstance(z, acb):
        return z.mid()
    z = complex(z)
    return acb(z.real, z.imag)


def _is_real(c: acb, h: acb) -> bool:
    return bool(c.imag == 0) and bool(h.imag == 0)


def _key(z: acb):
    return tuple((int(m), int(e)) for m, e in (z.real.man_exp(), z.imag.man_exp()))


def maxabs_arb(M: acb_mat):
    """Largest |entry| of a matrix as an arb (entries may exceed the double range)."""
    best = flint.arb(0)
    for e in M.entries():
        v = abs(e.mid())
        if v.mid() > best:
            best = v.mid()
    return best


def maxabs(M: acb_mat) -> float:
    """Largest |entry| of a matrix (double precision estimate)."""
    best = 0.0
    for e in M.entries():
        a = abs(complex(e.mid()))
        if a > best:
            best = a
    return best


@dataclass
class Propagator:
    T: acb_mat = field(repr=False)          # maps I(start) to I(end)
    err: np.ndarray = field(repr=False)     # estimated absolute error of the entries (not a bound)
    path: list = field(repr=False)          # the vertices actually used
    steps: int = 0

    @property
    def error(self) -> float:
        """Largest estimated error relative to the largest entry of the same row."""
        A = np.abs(to_numpy(self.T)).max(axis=1)
        return float((self.err.max(axis=1) / np.where(A > 0, A, 1)).max())


@dataclass
class Loop:
    """Result of Transporter.loop; `M, L = tr.loop(...)` also works."""
    M: acb_mat = field(repr=False)          # I(start) -> its continuation around the loop
    moments: list = field(repr=False)       # L_n, n = 1 ... nmoments
    err: np.ndarray = field(repr=False)     # estimated absolute errors of M ...
    moment_err: list = field(repr=False)    # ... and of the moments (not bounds)
    steps: int = 0

    def __iter__(self):
        return iter((self.M, self.moments))


@dataclass
class _Step:
    """One series on [c - h, c + h]: Q = S(1) S(-1)^-1, and what the error estimate needs."""
    Q: acb_mat
    Sinv: acb_mat                 # S(-1)^-1
    sums: list
    q: np.ndarray                 # double-precision copies
    sinv: np.ndarray
    s: list
    err: np.ndarray               # error of S(+-1) and of the sums


class Transporter:
    """Taylor transport for one LineDE at the current flint precision.

    Create it inside a `precision(dps)` block and use it only there.
    """

    def __init__(self, de: LineDE, singular=None, step_ratio: float | None = None):
        self.de = de
        self.n = de.n
        self.step_ratio = step_ratio or (_step_ratio(flint.ctx.prec, False) if options.tuned else STEP_RATIO)
        self.sing = [p.value for p in (singular if singular is not None else de.singular_points())]
        self.prec = flint.ctx.prec
        self.kernel = SeriesKernel(de, self.prec)
        self.apparent = [p.sd for p in self.kernel.poles if p.apparent]       # solutions analytic there
        self.true = [p.sd for p in self.kernel.poles if not p.apparent]
        self._check_separation()
        self.nsteps = 0
        self._cache = {}
        self._plans, self._costs, self._simple = {}, {}, {}
        self.users = {}
        self.store = _StepStore(os.environ["UNICA_STEP_STORE"], de, self) if os.environ.get("UNICA_STEP_STORE") else None

    def _check_separation(self):
        ps = [p.s for p in self.kernel.poles]
        with extra_precision(self.kernel.data_bits):
            for i, a in enumerate(ps):
                for b in ps[i + 1:]:
                    d = abs(complex((a - b).mid()))
                    if d < MIN_SEPARATION * max(1.0, abs(complex(a))):
                        raise ValueError(f"the singular points near t = {complex(a):.17g} are only {d:.2e} apart: they cannot be "
                                         "separated with double-precision paths; choose another line")

    # ------------------------------------------------------------- geometry
    def radius(self, c: complex) -> float:
        """Distance from c to the nearest finite singular point of the solutions."""
        return min((abs(c - s) for s in self.true), default=math.inf)

    def _limit(self, c: complex) -> float:
        """Radius used for step control (finite also if there is no singular point)."""
        return min(self.radius(c), 4 * (1 + abs(c)))

    def _largest(self, a: complex, u: complex) -> float:
        """The largest h with h <= step_ratio * |a + h u - s| for all singular points s (option geometry): the smallest
        positive root of a quadratic equation for each s.  0 if the other bound of _limit is the smaller one."""
        r2, v, best = self.step_ratio ** 2, u.conjugate(), math.inf
        for s in self.true:
            w = (s - a) * v
            x = r2 * w.real
            h = (math.sqrt(x * x + (1 - r2) * r2 * (w.real * w.real + w.imag * w.imag)) - x) / (1 - r2)
            if h < best:
                best = h
        return best if best <= 4 * self.step_ratio * (1 + abs(a + best * u)) else 0.0

    def _allowed(self, c: complex, h: float, ends) -> bool:
        return all(h <= APPARENT_RATIO * abs(c - s) and all(abs(e - s) >= APPARENT_END * h for e in ends)
                   for s in self.apparent)

    def _plan(self, a: acb, b: acb) -> list:
        """Steps [(c, h)] from a to b; all numbers are exact sums of doubles."""
        key = (_key(a), _key(b))
        if key in self._plans:
            return self._plans[key]
        out = []
        while True:
            rem = (b - a).mid()
            rd, ad = complex(rem), complex(a)
            L = abs(rd)
            if L == 0:
                break
            u = rd / L
            if self.radius(ad) < 1e-13 * max(1.0, abs(ad)):
                raise ValueError(f"path runs into a singular point near {ad}")
            lo, hi = 0.0, self.step_ratio * self._limit(ad) / (1 - self.step_ratio)
            exact = self._largest(ad, u) if options.geometry and self.true else 0.0
            if exact:
                lo = exact
            for _ in range(0 if exact else 40):        # largest h with h <= ratio * R(a + h u)
                m = 0.5 * (lo + hi)
                lo, hi = (m, hi) if m <= self.step_ratio * self._limit(ad + m * u) else (lo, m)
            if lo < 1e-13 * max(1.0, abs(ad)):
                raise ValueError(f"path runs into a singular point near {ad}")
            if L <= 2.05 * lo and self._allowed(ad + rd / 2, L / 2, ()):
                h = (rem / 2).mid()
                out.append(((a + h).mid(), h))
                break
            h = min(lo, 0.5 * L)
            while not self._allowed(ad + h * u, h, (ad + 2 * h * u,)):
                h *= 0.94
                if h < 1e-13 * max(1.0, abs(ad)):
                    raise ValueError(f"path runs into an apparent singularity near {ad}")
            h = _acb(h * u)
            c = (a + h).mid()
            out.append((c, h))
            a = (c + h).mid()
            if len(out) > 10000:
                raise ValueError("too many steps: the path comes too close to a singular point")
        self._plans[key] = out
        return out

    def _cost(self, a: complex, b: complex) -> float:
        if options.geometry:
            if (a, b) not in self._costs:
                self._costs[a, b] = self._cost_of(a, b)
            return self._costs[a, b]
        return self._cost_of(a, b)

    def _cost_of(self, a: complex, b: complex) -> float:
        try:
            pl = self._plan(_acb(a), _acb(b))
        except ValueError:
            return math.inf
        cost = 0.0
        for c, h in pl:
            r = min(0.9, max(1e-6, abs(complex(h)) / self._limit(complex(c))))
            cost += (1.0 if c.imag == 0 and h.imag == 0 else 2.4) * (1 / math.log2(1 / r) + 0.15)
        return cost

    def _free(self, *tri) -> bool:
        """No singular point of the solutions in the closed triangle, or close to it."""
        size = max(abs(tri[i] - tri[j]) for i in range(3) for j in range(i))
        return all(_triangle_dist(tri, s) > 1e-6 * size + 1e-12 * abs(s) for s in self.true)

    def simplify(self, vertices) -> list:
        """A cheaper polygon homotopic to the given one, relative to the singular points of the
        solutions, with the same end points."""
        if options.geometry:
            key = tuple(map(complex, vertices))
            if key not in self._simple:
                self._simple[key] = self._simplify(key)
            return list(self._simple[key])
        return self._simplify(vertices)

    def _simplify(self, vertices) -> list:
        vs = []
        for v in vertices:
            v = complex(v)
            if not vs or v != vs[-1]:
                vs.append(v)
        if len(vs) >= 3 and vs[0] == vs[-1] or any(math.isinf(self._cost(a, b)) for a, b in zip(vs, vs[1:])):
            return self._off_apparent(vs)
        for _ in range(20 * len(vs)):
            best, new = 1e-9, None
            for i in range(1, len(vs) - 1):
                a, v, b = vs[i - 1:i + 2]
                old = self._cost(a, v) + self._cost(v, b)
                if old - self._cost(a, b) > best and self._free(a, v, b):
                    best, new = old - self._cost(a, b), vs[:i] + vs[i + 1:]
                if self.true:
                    s = min(self.true, key=lambda s: abs(s - v))
                    for lam in (0.6, 1.5, 2.2):
                        w = s + lam * (v - s)
                        gain = old - self._cost(a, w) - self._cost(w, b)
                        if gain > max(best, 0.02 * old) and self._free(a, v, w) and self._free(v, w, b):
                            best, new = gain, vs[:i] + [w] + vs[i + 1:]
            if new is None:
                break
            vs = [v for k, v in enumerate(new) if k == 0 or v != new[k - 1]]
        return self._off_apparent(vs)

    # ------------------------------------------------------------- one step
    def _off_apparent(self, vs: list) -> list:
        """The polygon with the inner vertices moved away from apparent singular points: a step must not end there."""
        for k in range(1, len(vs) - 1) if options.tuned else ():
            r = self._limit(vs[k])
            if any(abs(vs[k] - s) < 0.03 * r for s in self.apparent):
                vs[k] += 0.1j * r
        return vs

    def _series(self, c: acb, h: acb, weights=None, groups=None):
        s = self.kernel.run(c, h, weights, radius=self._limit(complex(c)), groups=groups)
        self.nsteps += 1
        return s

    def _step(self, c: acb, h: acb, weights=None, groups=None) -> _Step:
        key = (_key(c), _key(h)) if weights is None else None
        if key in self._cache:
            return self._cache[key]
        s = self._series(c, h, weights, groups)
        with extra_precision(self.prec + _extra()):
            Sinv = self.kernel.inverse(s.minus)
            Q = (s.plus * Sinv).mid()
        st = _Step(Q, Sinv, s.sums, to_numpy(Q), to_numpy(Sinv), [to_numpy(x) for x in s.sums], s.err)
        if key is not None:
            self._cache[key] = st
        return st

    def step(self, Y: acb_mat, c: acb, h: acb) -> acb_mat:
        """Continue Y from t = c to t = c + h (|h| < R(c)); c, h exact at working precision."""
        c, h = _acb(c), _acb(h)
        cd, hd = complex(c), complex(h)
        R = self.radius(cd)
        if abs(hd) >= 0.95 * R:
            raise ValueError(f"step {hd} from {cd} too long for convergence radius {R}")
        if hd == 0:
            return Y
        with extra_precision(self.prec + _extra()):
            return (self._series(c, h).plus * Y).mid()

    # ------------------------------------------------------------- paths
    def _steps(self, a: acb, b: acb, depth: int = 0):
        for c, h in self._plan(a, b):
            yield from self._split(c, h, 0)

    def _split(self, c, h, depth):
        """The step (c, h), cut into halves where the kernel refuses it (e.g. very large terms)."""
        try:
            yield self._step(c, h)
        except KernelError:
            if depth >= 6:
                raise
            q = (h / 2).mid()
            yield from self._split((c - q).mid(), q, depth + 1)
            yield from self._split((c + q).mid(), q, depth + 1)

    def propagate(self, vertices, simplify: bool = True) -> Propagator:
        """Transport matrix along a path with an error estimate (see the module text)."""
        vs = list(vertices)
        if simplify and not any(isinstance(v, acb) for v in vs):
            vs = self.simplify(vs)
        pts = [_acb(v) for v in vs]
        n = self.n
        T, k = identity(n), 0
        if self.store:
            with extra_precision(self.prec + _extra()):
                self.store.fill(self, [x for a, b in zip(pts[:-1], pts[1:]) for x in self._plan(a, b)])
        t = np.eye(n, dtype=complex)
        D = [np.zeros((n, n), complex) for _ in range(_SAMPLES)]
        rng = np.random.default_rng(1)
        with extra_precision(self.prec + _extra()):
            for a, b in zip(pts[:-1], pts[1:]):
                for st in self._steps(a, b):
                    D = [st.q @ d + _noise_q(st, rng) @ t for d in D]
                    T = (st.Q * T).mid()
                    t = to_numpy(T)
                    k += 1
        return Propagator(T, _spread(D), vs, k)

    def plan_for(self, paths) -> None:
        """The paths that will be asked for: a step is shared by the paths that contain it (used by `work` only)."""
        self.users = {}
        for vertices in paths:
            for key in {(_key(c), _key(h)) for c, h in self._all_steps(vertices)}:
                self.users[key] = self.users.get(key, 0) + 1

    def _all_steps(self, vertices) -> list:
        pts = [_acb(v) for v in self.simplify(vertices)]
        return [x for a, b in zip(pts[:-1], pts[1:]) for x in self._plan(a, b)]

    def work(self, vertices) -> float:
        """Estimated work of `propagate`: multiplications per order of the series, for the steps that are not yet
        known; a step that other paths need, too, is charged in equal parts."""
        load = float(self.kernel.uses @ self.kernel.support.sum(axis=1)) + 2 * self.n ** 2
        return sum((1 if _is_real(c, h) else 4) * load / self.users.get((_key(c), _key(h)), 1)
                   for c, h in self._all_steps(vertices) if (_key(c), _key(h)) not in self._cache)

    def along(self, Y: acb_mat, vertices) -> acb_mat:
        """Continue Y along the polygon vertices[0] -> vertices[1] -> ..."""
        T = self.propagate(vertices).T
        with extra_precision(self.prec + _extra()):
            return (T * Y).mid()

    def segment(self, Y: acb_mat, a: acb, b: acb) -> acb_mat:
        """Continue Y along the straight segment from a to b."""
        with extra_precision(self.prec + _extra()):
            for st in self._steps(_acb(a), _acb(b)):
                Y = (st.Q * Y).mid()
        return Y

    def fundamental(self, vertices) -> acb_mat:
        """Transport matrix along a path: maps I(vertices[0]) to I(vertices[-1])."""
        return self.propagate(vertices).T

    # ------------------------------------------------------------- loops
    def loop(self, center, start, nmoments: int = 0, factors: dict | None = None) -> Loop:
        """Loop around `center` (a finite point, counterclockwise; or "inf", then clockwise around all
        finite singular points) starting and ending at `start`: a regular polygon through `start`.

        Returns Loop(M, moments, ...): M maps I(start) to its continuation around the loop, and

            L_n = 1/(2 pi i) oint D(t)^(-1) Y(t) u^(n-1) du,   n = 1 ... nmoments,   Y(start) = 1,

        u = (t - center)/(start - center), at infinity u = start/t.  If D^(-1) I = sum_m c_m u^m
        is single-valued on the loop, then c_{-n} = L_n I(start).  On other solutions L_n has no
        meaning.  A centre that agrees with a singular point to double precision is replaced by
        the exact position.

        factors: {row i: [(z, e), ...]}: D is diagonal with D_i = prod ((t - z)/(start - z))^e,
        continued along the loop from D(start) = 1; other rows have D_i = 1.  M is the loop matrix
        without D."""
        inf = isinstance(center, str)
        p = _acb(start)
        pd = complex(p)
        if inf:
            tk = acb(0)
            bad = [s for s in self.true if abs(s) > 0.95 * abs(pd)]
        else:
            tk = self._exact_position(_acb(center))
            td = complex(tk)
            bad = [s for s in self.true if 1e-14 * max(1.0, abs(td)) < abs(s - td) < 1.05 * abs(pd - td)]
        if bad:
            raise ValueError(f"the loop around {center} through {pd} does not separate it from the singular point(s) {bad[:3]}")
        td = complex(tk)
        w0 = pd - td
        if w0 == 0:
            raise ValueError("the loop has radius zero")
        D = _RowFactors(self, factors if nmoments else None, p)
        sym = tk.imag == 0 and p.imag == 0 and D.real
        m = self._polygon(td, w0, inf, D.points)
        sgn = -1 if inf else 1
        if sym:
            # upper half only, from p to the opposite vertex
            up = 1 if pd.real > td.real else -1
            nv = m // 2 + 1
            vs = [_acb(td + w0 * cmath.exp(2j * math.pi * up * j / m)) for j in range(nv)]
            vs[-1] = _acb((td - w0).real)
        else:
            nv = m + 1
            vs = [_acb(td + w0 * cmath.exp(2j * math.pi * sgn * j / m)) for j in range(nv)]
            vs[-1] = p
        vs[0] = p
        n = self.n
        T, t = identity(n), np.eye(n, dtype=complex)
        J = [acb_mat(n, n) for _ in range(nmoments)]
        rng = np.random.default_rng(2)
        E = [np.zeros((n, n), complex) for _ in range(_SAMPLES)]
        EJ = [[np.zeros((n, n), complex) for _ in range(_SAMPLES)] for _ in J]
        steps = 0
        with extra_precision(self.prec + _extra()):
            w0x = (p - tk).mid()
            for a, b in zip(vs[:-1], vs[1:]):
                h = ((b - a) / 2).mid()
                for c, h, st, size in self._loop_steps((a + h).mid(), h, tk, w0x, inf, nmoments, D):
                    if nmoments:
                        R = (st.Sinv * T).mid()
                        r = to_numpy(R)
                        for i in range(nmoments):
                            J[i] = (J[i] + st.sums[i] * R).mid()
                            es = st.err * size[i][:, None]
                            for d, dj in zip(E, EJ[i]):
                                dj += st.s[i] @ (st.sinv @ (d - _signs(st.err, rng) @ r)) + _signs(es, rng) @ r
                    E = [st.q @ d + _noise_q(st, rng) @ t for d in E]
                    T = (st.Q * T).mid()
                    t = to_numpy(T)
                    steps += 1
            tpi = 1 / acb(0, 2 * flint.arb.pi())
            if not sym:
                return Loop(T, [(x * tpi).mid() for x in J], _spread(E),
                            [_spread(dx) / (2 * math.pi) for dx in EJ], steps)
            # U: upper half.  Orientation: first half of the loop above (M = conj(U)^-1 U) or below.
            # On the second half Y(t) = conj(Y(conj t)) M and D(t) = conj(D(conj t)) S, S = D after the loop
            U, uj = T, T.conjugate()
            above = (up == 1) != inf
            A, B = (U, uj) if above else (uj, U)
            Bi = self.kernel.inverse(B)
            M = (Bi * A).mid()
            bi, mm = to_numpy(Bi), to_numpy(M)
            sinv = [(x.conjugate() / x if above else x / x.conjugate()).mid() for x in D.values()]
            sd = np.array([complex(x) for x in sinv])[:, None]
            Em, Ls, El = [], [], []
            for d in E:
                da, db = (d, d.conj()) if above else (d.conj(), d)
                Em.append(bi @ (da - db @ mm))
            for x, dx in zip(J, EJ):
                ja, jb = (x, x.conjugate()) if above else (x.conjugate(), x)
                jb = acb_mat([[y * s for y in row] for s, row in zip(sinv, jb.tolist())])
                Ls.append(((ja - jb * M) * tpi).mid())
                xb = to_numpy(jb)
                one = []
                for e, dm in zip(dx, Em):
                    ea, eb = (e, e.conj()) if above else (e.conj(), e)
                    one.append((ea - sd * (eb @ mm) - xb @ dm) / (2 * math.pi))
                El.append(_spread(one))
            return Loop(M, Ls, _spread(Em), El, steps)

    def _exact_position(self, z: acb) -> acb:
        """z, or the singular point of the equation that agrees with it to double precision."""
        zd = complex(z)
        for q in self.kernel.poles:
            if abs(q.sd - zd) <= 1e-14 * max(1.0, abs(zd)):
                return q.s
        return z

    def _loop_steps(self, c, h, tk, w0, inf, nm, D, depth=0):
        """The step (c, h) of a loop with its moments, cut into halves where the kernel refuses it.
        Yields (c, h, _Step, sizes): sizes[n][i] >= 1 is the largest weight in row i of moment n."""
        if not nm:
            for st in self._split(c, h, 0):
                yield c, h, st, None
            return
        shift = np.zeros((nm, len(D.groups)), int)

        def weights(K):
            """Moments of the Taylor polynomials, scaled by 2^-shift to at most one."""
            per = self._weights(K, c, h, tk, w0, inf, nm)
            out = [[ws] + [None] * (len(D.groups) - 1) for ws in per]
            for g in range(1, len(D.groups)):
                for k, ws in enumerate(D.weights(g, K, c, h, tk, w0, inf, nm)):
                    out[k][g] = ws
            for k, per in enumerate(out):
                for g, ws in enumerate(per):
                    top = max(abs(complex(x)) for x in ws)
                    if top > 1:
                        shift[k, g] = s = math.ceil(math.log2(top))
                        per[g] = [x * acb(2) ** (-s) for x in ws]
            return out
        try:
            st = self._step(c, h, weights, D.group)
        except KernelError:
            if depth >= 6:
                raise
            q = (h / 2).mid()
            yield from self._loop_steps((c - q).mid(), q, tk, w0, inf, nm, D, depth + 1)
            yield from self._loop_steps((c + q).mid(), q, tk, w0, inf, nm, D, depth + 1)
            return
        size = np.exp2(shift[:, D.group].astype(float))
        if shift.any():
            st.sums = [acb_mat([[x * acb(2) ** int(shift[k, g]) for x in row] for g, row in zip(D.group, X.tolist())])
                       for k, X in enumerate(st.sums)]
            st.s = [to_numpy(X) for X in st.sums]
        D.advance((c - h).mid(), (c + h).mid())
        yield c, h, st, size

    def _polygon(self, td: complex, w0: complex, inf: bool, points=()) -> int:
        """Number of edges (even) of the cheapest admissible polygon.  points: zeros and singular
        points of the row factors, which must keep some distance from every edge."""
        best, arg = math.inf, None
        extra = STEP_ORDERS / self.prec if options.tuned else 0.15
        for m in range(6, 82, 2):
            v = [td + w0 * cmath.exp(2j * math.pi * j / m) for j in range(m + 1)]
            cost = 0.0
            for a, b in zip(v[:-1], v[1:]):
                c, h = (a + b) / 2, abs(b - a) / 2
                r = h / self._limit(c)
                if r > 0.6 or not self._allowed(c, h, (b,) if b != v[-1] else ()) \
                        or any(_ellipse((z - c) / ((b - a) / 2)) < MIN_ELLIPSE for z in points):
                    cost = math.inf
                    break
                cost += 1 / math.log2(1 / r) + extra
            if cost < best:
                best, arg = cost, m
            elif arg and m > arg + 8:
                break
        if arg is None:
            raise ValueError(f"no admissible loop polygon around {td} with radius {abs(w0):.3g}: other singular points are too close")
        return arg

    def _weights(self, K: int, c: acb, h: acb, tk: acb, w0: acb, inf: bool, nm: int) -> list:
        """int_{-1}^{1} v^k u^(n-1) (du/dv) dv for k < K, n = 1 ... nm, with t = c + h v."""
        out = []
        if not inf:
            a, b = ((c - tk) / w0).mid(), (h / w0).mid()             # u = a + b v
            pol = [b]                                                # b (a + b v)^(n-1)
            for _ in range(nm):
                out.append([sum((x * 2 / (k + j + 1) for j, x in enumerate(pol) if (k + j) % 2 == 0), acb(0)).mid()
                            for k in range(K)])
                new = [acb(0)] * (len(pol) + 1)
                for j, x in enumerate(pol):
                    new[j] += a * x
                    new[j + 1] += b * x
                pol = [x.mid() for x in new]
            return out
        beta = (h / c).mid()
        size = abs(complex(beta))
        for n in range(1, nm + 1):
            # u^(n-1) du = - w0^n h (c + h v)^(-n-1) dv, expanded in v
            pol, x, j = [], (-(w0 / c) ** n * beta).mid(), 0
            while len(pol) < 8 or abs(complex(pol[-1])) > 2.0 ** (-flint.ctx.prec) * size:
                pol.append(x)
                x = (x * beta * (-(n + 1 + j)) / (j + 1)).mid()
                j += 1
            inv = [2 / acb(i + 1) if i % 2 == 0 else None for i in range(K + len(pol))]
            out.append([sum((x * inv[k + j] for j, x in enumerate(pol) if (k + j) % 2 == 0), acb(0)).mid()
                        for k in range(K)])
        return out

    # ------------------------------------------------------------- independent check
    def det_error(self, vertices, T: acb_mat) -> float:
        """|det T exp(-int tr A) - 1| for a transport matrix T along the polygon: the trace of A is
        integrated in closed form.  Large values prove an error; small ones do not exclude it."""
        pts = [_acb(v) for v in vertices]
        with extra_precision(self.prec + _extra()):
            ex = acb(0)
            for p in self.kernel.poles:
                for m, lev in enumerate(p.levels, 1):
                    tr = sum((v for (i, l), v in lev.items() if i == l), acb(0))
                    if tr == 0:
                        continue
                    for a, b in zip(pts[:-1], pts[1:]):
                        x, y = a - p.s, b - p.s
                        ex += tr * ((y / x).log() if m == 1 else (x ** (1 - m) - y ** (1 - m)) / (m - 1))
            for j, lev in enumerate(self.kernel.poly):
                tr = sum((v for (i, l), v in lev.items() if i == l), acb(0))
                ex += tr * (pts[-1] ** (j + 1) - pts[0] ** (j + 1)) / (j + 1)
            return abs(complex(T.det().mid() * (-ex).exp() - 1))


class RowTransporter(Transporter):
    """Transport of rows x (linear conditions x . Y(b) = 0) from b back to a: x T(b <- a), T the propagator of the
    equation, without T.  The columns of X = x^T obey the adjoint equation dX/dt = -A^T X; one series with as many
    columns as there are conditions gives one step from the expansion point, and only masters on which a row
    can depend are computed.  All singular points of the equation, also the apparent ones, limit the steps."""

    def __init__(self, tr: Transporter, step_ratio: float | None = None):
        self.de, self.n, self.prec = tr.de, tr.n, tr.prec + ROW_BITS
        self.step_ratio = step_ratio or (_step_ratio(self.prec, True) if options.tuned else ROW_STEP_RATIO)
        self.kernel = SeriesKernel(tr.de, self.prec, dual_of=tr.kernel)
        self.true, self.apparent = [p.sd for p in self.kernel.poles], []
        self.nsteps, self._plans, self._costs, self._simple, self.store, self._cache = 0, {}, {}, {}, None, {}

    def _plan(self, a: acb, b: acb) -> list:
        """Steps [(c, h)], each from the centre c to c + h."""
        key = (_key(a), _key(b))
        if key not in self._plans:
            out = []
            while True:
                rem = (b - a).mid()
                rd, ad = complex(rem), complex(a)
                L = abs(rd)
                if L == 0:
                    break
                lim = self.step_ratio * self._limit(ad)
                if lim < 1e-13 * max(1.0, abs(ad)) or len(out) > 10000:
                    raise ValueError(f"path runs into a singular point near {ad}")
                h = rem if L <= 1.1 * lim else _acb(rd / L * min(lim, 0.5 * L if L < 2 * lim else lim))
                out.append((a, h))
                a = b if h is rem else (a + h).mid()
            self._plans[key] = out
        return self._plans[key]

    def work(self, C: acb_mat, vertices) -> float:
        """Estimated work of `rows`, in the units of Transporter.work."""
        zero = np.array([[bool(x == 0) for x in col] for col in C.transpose().tolist()])
        support = (self.kernel.support.astype(np.int64) @ (~zero).astype(np.int64)) > 0
        load = float(self.kernel.uses @ support.sum(axis=1))
        pts = [_acb(v) for v in self.simplify(vertices)][::-1]
        return ROW_COST * sum((2 if _is_real(c, h) else 4) * load for a, b in zip(pts[:-1], pts[1:]) for c, h in self._plan(a, b))

    def rows(self, C: acb_mat, vertices) -> tuple:
        """(C T, estimated error relative to the size of the row, steps), T the propagator along the path `vertices`.
        None without the compiled kernel."""
        pts = [_acb(v) for v in self.simplify(vertices)][::-1]
        X, scale, err, k = C.transpose(), [0] * C.nrows(), 0.0, 0
        for a, b in zip(pts[:-1], pts[1:]):
            todo = list(self._plan(a, b))[::-1]
            depth = {}
            while todo:
                c, h = todo.pop()
                X, shift = _unit_columns(X)
                scale = [x + y for x, y in zip(scale, shift)]
                try:
                    r = self.kernel.run_on(X, c, h, self._limit(complex(c)))
                except KernelError:
                    d = depth.get(_key(c), 0) + 1
                    if d > 6:
                        raise
                    q = (h / 2).mid()
                    m = (c + q).mid()
                    depth[_key(c)] = depth[_key(m)] = d
                    todo += [(m, (h - q).mid()), (c, q)]
                    continue
                if r is None:
                    return None
                X, e = r
                self.nsteps += 1
                k += 1
                size = np.abs(to_numpy(X)).max(axis=0)
                err += float((e.max(axis=0) / np.where(size > 0, size, 1)).max())
        with extra_precision(self.prec + _extra()):
            out = acb_mat([[x * acb(2) ** s for x in col] for s, col in zip(scale, X.transpose().tolist())])
        return out, err, k


def _unit_columns(X: acb_mat):
    """X with every column divided by the power of two next to its largest entry, and the exponents."""
    cols, shift = X.transpose().tolist(), []
    for j, col in enumerate(cols):
        top = max((abs(x).mid() for x in col), default=flint.arb(0), key=lambda v: float(v.log()) if v > 0 else -math.inf)
        s = int(round(float(top.log()) / math.log(2))) if top > 0 else 0
        shift.append(s)
        cols[j] = [x * acb(2) ** (-s) for x in col] if s else col
    return acb_mat(cols).transpose(), shift


class _StepStore:
    """Path steps as files, shared by all points and by a later run after a stop.

    Every point first asks for all steps of its path; a step that no other process has claimed is
    computed, in any order, so the processes divide the distinct steps of all paths among them."""

    def __init__(self, folder, de: LineDE, tr):
        h = hashlib.sha256(repr((de.n, de.q.coeffs(), tr.prec, tr.step_ratio, flint.__version__)).encode())
        for k, Pk in enumerate(de.P):
            for i, row in enumerate(Pk):
                for j, x in enumerate(row):
                    if x != 0:
                        h.update(f"{k},{i},{j}:{x};".encode())
        self.folder = Path(folder) / h.hexdigest()[:20]
        self.folder.mkdir(parents=True, exist_ok=True)
        self.wait = float(os.environ.get("UNICA_STEP_WAIT") or 0)      # on a local disk, between forked processes

    def _file(self, key) -> Path:
        return self.folder / (hashlib.sha256(repr(key).encode()).hexdigest()[:24] + ".step")

    def load(self, key):
        try:
            data = self._file(key).read_bytes()
        except FileNotFoundError:
            return None
        Q, Sinv, err = pickle.loads(data)
        Q, Sinv = (_matrix_from_text(X) for X in (Q, Sinv))
        return _Step(Q, Sinv, [], to_numpy(Q), to_numpy(Sinv), [], err)

    def save(self, key, st: _Step) -> None:
        f = self._file(key)
        tmp = f.with_name(f.name + f".tmp{os.getpid()}")
        tmp.write_bytes(pickle.dumps((_matrix_to_text(st.Q), _matrix_to_text(st.Sinv), st.err), protocol=4))
        os.replace(tmp, f)

    def _claim(self, key) -> bool:
        lock = self._file(key).with_suffix(".lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                host, pid = lock.read_text().split()
                if host == socket.gethostname():
                    os.kill(int(pid), 0)
            except ProcessLookupError:                      # left by a process that is gone
                lock.unlink(missing_ok=True)
            except (ValueError, FileNotFoundError, PermissionError):
                pass
            return False
        os.write(fd, self.me.encode())
        os.close(fd)
        return True

    @property
    def me(self) -> str:                                # asked each time, the process may have been forked
        return f"{socket.gethostname()} {os.getpid()}"

    def fill(self, tr, steps) -> None:
        todo = [(c, h) for c, h in steps if (_key(c), _key(h)) not in tr._cache]
        if self.wait:                                   # steps that no other path needs are left to the caller
            todo = [(c, h) for c, h in todo if tr.users.get((_key(c), _key(h)), 2) > 1]
        wait = 0.2
        while todo:
            left, worked = [], False
            for c, h in todo:
                key = (_key(c), _key(h))
                st = self.load(key)
                if st is None and self._claim(key):
                    worked = True
                    try:
                        st = self.load(key) or tr._step(c, h)
                        self.save(key, st)
                    except KernelError:                     # the ordinary code cuts this step into halves
                        continue
                    finally:
                        self._file(key).with_suffix(".lock").unlink(missing_ok=True)
                if st is None:
                    left.append((c, h))
                else:
                    tr._cache[key] = st
            todo = left
            wait = 0.2 if worked else min(1.5 * wait, 10.0)     # few file operations on a shared disk
            if todo and not worked:
                time.sleep(self.wait or wait)


def _matrix_to_text(M: acb_mat) -> list:
    f = lambda x: tuple(int(v) for v in x.mid().man_exp()) if x != 0 else (0, 0)
    return [[(f(x.real), f(x.imag)) for x in row] for row in M.tolist()]


def _matrix_from_text(X: list) -> acb_mat:
    g = lambda m, e: flint.arb((flint.fmpz(m), flint.fmpz(e))) if m else flint.arb(0)
    return acb_mat([[acb(g(*re), g(*im)) for re, im in row] for row in X])


class _RowFactors:
    """Row factors D_i(t) = prod ((t - z)/(p - z))^e along a loop, continued from D(p) = 1.
    Rows with the same factor form a group; group 0 holds the rows without a factor."""

    def __init__(self, tr: Transporter, factors, p: acb):
        self.group, self.groups, self._logs, keys = [0] * tr.n, [[]], [[]], {}
        self.prec = tr.prec
        for i, roots in (factors or {}).items():
            roots = [(tr._exact_position(z), Fraction(e)) for z, e in roots if e]
            if not roots:
                continue
            key = tuple(sorted((_key(z), e) for z, e in roots))
            if key not in keys:
                keys[key] = len(self.groups)
                self.groups.append(roots)
                self._logs.append([acb(0)] * len(roots))
            self.group[i] = keys[key]
        self.points = [complex(z) for g in self.groups for z, _ in g]
        # real on the real axis: the zeros are closed under complex conjugation
        self.real = all(sum(f for w, f in g if abs(complex(w) - complex(z).conjugate()) <= 1e-12 * max(1, abs(complex(z))))
                        == sum(f for w, f in g if abs(complex(w) - complex(z)) <= 1e-12 * max(1, abs(complex(z))))
                        for g in self.groups for z, _ in g)

    def advance(self, a: acb, b: acb):
        """Continue the logarithms along the segment from a to b."""
        self._logs = [[(L + ((b - z) / (a - z)).log()).mid() for L, (z, _) in zip(logs, g)]
                      for logs, g in zip(self._logs, self.groups)]

    def values(self) -> list:
        """D_i at the present end of the path."""
        d = [sum((L * _fmpq(e) for L, (_, e) in zip(logs, g)), acb(0)).exp().mid() for logs, g in zip(self._logs, self.groups)]
        return [d[g] for g in self.group]

    def weights(self, g: int, K: int, c: acb, h: acb, tk: acb, w0: acb, inf: bool, nm: int) -> list:
        """int_{-1}^{1} v^k D(t)^(-1) u^(n-1) (du/dv) dv for k < K, n = 1 ... nm, t = c + h v: Gauss
        quadrature with Q nodes, error about rho^(k - 2 Q), rho the largest ellipse without a zero of
        D (at infinity: or the point t = 0)."""
        roots, a = self.groups[g], (c - h).mid()
        zs = [z for z, _ in roots] + ([acb(0)] if inf else [])
        rho = min(_ellipse(complex((z - c) / h)) for z in zs)
        Q = int(math.ceil((K + (self.prec + 40) / math.log2(rho)) / 2)) + 4
        nodes, powers = _gauss(_rounded(Q), _rounded(K), flint.ctx.prec)
        F = []
        for v, w in nodes:
            t = c + h * v
            x = sum(((L + ((t - z) / (a - z)).log()) * _fmpq(e) for L, (z, e) in zip(self._logs[g], roots)), acb(0))
            u, du = (w0 / t, -w0 * h / (t * t)) if inf else ((t - tk) / w0, h / w0)
            y = (-x).exp() * du * w
            row = []
            for _ in range(nm):
                row.append(y.mid())
                y = y * u
            F.append(row)
        re, im = (powers * flint.arb_mat([[getattr(x, part) for x in row] for row in F]) for part in ("real", "imag"))
        return [[acb(re[k, j], im[k, j]).mid() for k in range(K)] for j in range(nm)]


def _rounded(n: int) -> int:
    return 32 * ((n + 31) // 32)


@lru_cache(maxsize=8)
def _gauss(n: int, K: int, prec: int):
    """Gauss-Legendre rule on [-1, 1] with n nodes at the present precision `prec`: the list of
    (node, weight) and the matrix of the powers node^k, k < K."""
    nodes = [(x.mid(), w.mid()) for x, w in (flint.arb.legendre_p_root(n, k, weight=True) for k in range(n))]
    rows, x = [], [flint.arb(1)] * n
    for _ in range(K):
        rows.append(x)
        x = [(y * v).mid() for y, (v, _) in zip(x, nodes)]
    return nodes, flint.arb_mat(rows)


def _ellipse(v: complex) -> float:
    """Sum of the semi-axes of the ellipse with foci -1 and 1 through v."""
    r = cmath.sqrt(v * v - 1)
    return max(abs(v + r), abs(v - r))


def _fmpq(x: Fraction) -> flint.fmpq:
    return flint.fmpq(x.numerator, x.denominator)


def _signs(err: np.ndarray, rng) -> np.ndarray:
    return err * np.exp(2j * math.pi * rng.random(err.shape))


def _noise_q(st: _Step, rng) -> np.ndarray:
    """A random error of Q = S(1) S(-1)^-1 of the estimated size."""
    return (_signs(st.err, rng) - st.q @ _signs(st.err, rng)) @ st.sinv


def _spread(samples) -> np.ndarray:
    return 3 * np.sqrt(sum(np.abs(d) ** 2 for d in samples) / len(samples))


def _triangle_dist(tri, z: complex) -> float:
    """Distance from z to a closed triangle (0 inside)."""
    a, b, c = tri
    cr = [((q - p).conjugate() * (z - p)).imag for p, q in ((a, b), (b, c), (c, a))]
    area = ((b - a).conjugate() * (c - a)).imag
    if area != 0 and (all(x >= 0 for x in cr) or all(x <= 0 for x in cr)):
        return 0.0
    best = math.inf
    for p, q in ((a, b), (b, c), (c, a)):
        d = q - p
        u = 0.0 if d == 0 else min(1.0, max(0.0, ((z - p) * d.conjugate()).real / abs(d) ** 2))
        best = min(best, abs(p + u * d - z))
    return best
